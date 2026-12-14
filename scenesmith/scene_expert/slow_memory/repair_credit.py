"""Decision-level evidence accounting, separate from source approval and training."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from scenesmith.scene_expert.memory.native_placement import native_projection
from scenesmith.scene_expert.memory.evidence import selected_pair
from scenesmith.scene_expert.prospective_sources import verified_bytes

from .repair_edits import _digest
from .repair_event import read_event, _require
from .repair_group import supported_group

PHASES = ("before", "runner", "adopted", "returned", "keep")


def _matches_edit(frames: dict, edit: dict) -> bool:
    """Tie the journal's actual tool transform to the two independent boundaries."""
    row = edit["witness"]
    oid = row["object_id"]
    before = frames["before"]["state"]["objects"]
    after = frames["runner"]["state"]["objects"]
    if frames["before"]["assets"] != frames["runner"]["assets"]:
        return False
    if any(
        frames["before"]["state"].get(k) != frames["runner"]["state"].get(k)
        for k in ("room_geometry", "text_description", "metadata")
    ):
        return False
    if before.keys() != after.keys() or any(
        before[k] != after[k] for k in before if k != oid
    ):
        return False
    for objects, key in ((before, "before"), (after, "after")):
        obj = objects[oid]
        transform = obj["transform"]
        expected = np.eye(4)
        expected[:3, 3] = transform["translation"]
        w, x, y, z = transform["rotation_wxyz"]
        if not np.isclose(w * w + x * x + y * y + z * z, 1, rtol=0, atol=1e-10):
            return False
        # Unit quaternion action R = I + 2 w [v]x + 2 [v]x^2, Drake stores w first.
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        expected[:3, :3] += 2 * (w * skew + skew @ skew)
        actual = np.asarray(row[key]["pose"])
        if (
            actual.shape != (4, 4)
            or not np.allclose(actual, expected, rtol=0, atol=1e-10)
            or obj["scale_factor"] != row[key]["scale"]
        ):
            return False
    return True


def _verdict(
    report: dict, cid: str, pair: tuple[str, str], kind: str
) -> tuple[int, str, str]:
    """Read the entire report, preserving any contrary native verdict."""
    eligible, _, raw, index = native_projection(report)
    _require(cid in eligible, "no eligible unique constraint")
    constraint = eligible[cid]
    # The projection intentionally omits a selected target whose verdict
    # disagrees with the aggregate. Preserve that veto, even beside a valid row.
    for check in raw:
        if check["constraint_id"] != cid or selected_pair(check) is not None:
            continue
        observations = check["observations"]
        if len(observations["related_objects"]) > 1:
            raise ValueError("multiple native instance verdicts")
        raise ValueError("conflicting or degraded native evidence")
    rows = [
        (p, r)
        for p, checks in index.items()
        for r in checks
        if r["constraint"]["constraint_id"] == cid
    ]
    _require(rows, "zero native pair matches")
    _require(len(rows) == 1, "multiple native instance verdicts")
    p, row = rows[0]
    _require(p == pair, "different native instance pair")
    _require(
        row["status"] in ("verified_pass", "verified_fail"),
        "conflicting or degraded native evidence",
    )
    _require(
        kind == "furniture" or constraint["relation"] in ("near", "next_to"),
        "unsupported opening relation",
    )
    return (
        {"verified_pass": 1, "verified_fail": 0}[row["status"]],
        _digest(constraint),
        constraint["relation"],
    )


MEASURER = "native.furniture.functional_dependency.v1"


def native_report(event: dict, phase: str) -> dict:
    """Run the complete native rule pipeline without its live timing-log writer."""
    from .repair_fork import restore
    from scenesmith.scenebenchmark_critic.api import (
        room_scene_to_case_pack,
        run_case_pack_checks,
        build_evaluation_payload,
    )
    from scenesmith.scenebenchmark_critic.config import CriticConfig

    scene = restore(event, phase)
    config = CriticConfig(enabled=True, metrics=("functional_dependency",))
    pack = room_scene_to_case_pack(
        scene, stage="furniture", metrics=list(config.metrics)
    )
    results = run_case_pack_checks(pack, config=config, timing={})
    return build_evaluation_payload(
        case_pack=pack,
        results=results,
        stage="furniture",
        scope=f"room:{scene.room_id}",
        config=config,
    )


def _report_hash(report: dict) -> str:
    return _digest([report[k] for k in ("case_pack", "results")])


def _stamp(event: dict, frame: dict, cid: str, pair: tuple) -> str:
    # The cache is created inside one inspect call and never persisted or shared
    # across evaluator processes. Recheck the asset manifest before entering it.
    first = event["frames"]["before"]
    return _digest(
        [
            MEASURER,
            cid,
            *pair,
            first.get("room_id"),
            first.get("room_type"),
            frame["state"],
            frame["assets"],
        ]
    )


def _prior_veto(sample: dict, cid: str, cache: dict) -> str | None:
    """Earlier verified successes veto net credit. Unknowns cannot prove gain."""
    pair = sample["pairs"][cid]
    kind = sample["spec"]["constraints"][cid]
    for key in sample["prior"]:
        frame = sample["frames"][key]
        if pair[0] not in frame["state"]["objects"]:
            continue  # first_pair has already rejected disappearance/reappearance
        stamp = _stamp(sample, frame, cid, pair)
        if stamp not in cache:
            cache[stamp] = native_report(sample, key)
        try:
            value, _, _ = _verdict(cache[stamp], cid, pair, kind)
        except ValueError:
            return "prior_unknown"
        if value:
            return "restored_prior_success"
    return None


def _measure(event: dict, review: dict, cid: str, cache: dict | None = None) -> dict:
    spec = event["spec"]
    kind = spec["constraints"][cid]
    _require(
        review["event_id"] == event["event_id"]
        and review["constraint_id"] == cid
        and review["keep_start"] == event["hashes"]["before"]
        and review["keep_no_edit"] is True
        and review["matched_budget"] is True,
        "unmatched review",
    )
    subject, anchor = review["pair"]
    _require(subject and anchor and subject != anchor, "ambiguous pair")
    frames = event["frames"]
    signatures = set()
    identities = set()
    values = {}
    damage = []
    native = event["source"] in {"natural", "development"}
    if native:
        _require(
            event.get("pairs", {}).get(cid) == (subject, anchor),
            "missing or changed bound instance",
        )
    if cache is None:
        cache = {}
    references = {}
    phases = PHASES + tuple(event.get("subsequent", []))
    for phase in phases:
        key = "before" if phase == "keep" else phase
        frame = frames[key]
        state = frame["state"]
        m = review["measurements"][phase]
        _require(
            m["phase"] == phase
            and m["state_sha256"] == event["hashes"][key]
            and _digest(state) == event["hashes"][key],
            "wrong measurement state",
        )
        ids = []
        for obj in (subject, anchor) if kind == "furniture" else (subject,):
            item = state["objects"][obj]
            _require(
                item["object_id"] == obj and item["geometry_path"], "missing object"
            )
            ids.append(
                (
                    obj,
                    item["object_type"],
                    item.get("name"),
                    _digest(item.get("scale_factor")),
                    item["geometry_path"],
                    frame["assets"][item["geometry_path"]],
                    frame["assets"][item["sdf_path"]] if item.get("sdf_path") else None,
                )
            )
        if kind == "opening":
            # Structural openings are not ordinary movable objects.
            opening = m["opening"]
            (bound,) = [
                o
                for o in state["room_geometry"]["openings"]
                if o["opening_id"] == anchor
            ]
            _require(
                opening["id"] == anchor
                and opening["bound"] is True
                and opening["opening_sha256"] == _digest(bound)
                and opening["geometry_sha256"]
                == frame["assets"][state["room_geometry"]["sdf_path"]],
                "unverified opening",
            )
            ids.append((anchor, opening["geometry_sha256"], _digest(bound)))
        identities.add(tuple(ids))
        stamp = _stamp(event, frame, cid, (subject, anchor))
        if stamp not in cache:
            cache[stamp] = native_report(event, key) if native else m["report"]
        report = cache[stamp]
        actual = _report_hash(report)
        supplied = _report_hash(m["report"])
        _require(actual == supplied, f"{phase}: report conflict {actual} vs {supplied}")
        value, signature, relation = _verdict(report, cid, (subject, anchor), kind)
        references[phase] = dict(
            input_sha256=stamp,
            native_sha256=actual,
            independent=m["independent_label"],
            native=value,
        )
        signatures.add(signature)
        _require(
            m["independent_label"] == ("pass" if value else "fail"),
            f"{phase}: independent {m['independent_label']} disagrees with native {value} ({actual})",
        )
        values[phase] = value
        for name in spec["protections"]:
            label = m["protections"][name]
            _require(label in ("pass", "fail"), "unmeasured protection")
            if label == "fail":
                damage.append([phase, name])
    _require(len(signatures) == len(identities) == 1, "relation or object drift")
    start, model, adopted, returned, keep = (values[p] for p in PHASES)
    edits = event["edits"]
    single = (
        len(edits) == 1
        and (
            not event.get("turns")
            or (len(event["calls"]) == 1 and len(event["calls"][0]["actions"]) == 1)
        )
        and edits[0]["status"] == "verified_edit"
        and edits[0]["action"]["name"] == "move_furniture_tool"
        and edits[0]["action"]["arguments"]["object_id"] in (subject, anchor)
        and _matches_edit(frames, edits[0])
    )
    if (
        any(not values[k] for k in event.get("subsequent", []))
        and model
        or frames["adopted"]["rollbacks"]
        or event.get("later_rollback")
        or (model or adopted)
        and not (adopted and returned)
    ):
        status = "not_retained"
    elif damage:
        status = "protection_failed"
    elif start or keep:
        status = "already_good" if start else "keep_passes"
    elif not model:
        status = "controller_only" if adopted else "no_tool_gain"
    elif not single and not (
        len(edits) > 1 and supported_group(event, (subject, anchor))
    ):
        status = "unresolved_group"
    else:
        status = "retained_tool_change"
    return dict(
        status=status,
        values=values,
        measurements=references,
        measurer=MEASURER if native else "fixture",
        tool_delta=model - start,
        controller_delta=adopted - model,
        total_delta=adopted - start,
        delivery_delta=returned - adopted,
        protection_failures=damage,
        relation=relation,
        anchor_kind=kind,
    )


def timeline(run: Path, terminal_sha256: str, event: dict) -> dict:
    """Join every sealed repair for this parent in Worker order before grading."""
    order = event["decision_order"]
    selected = order.index(event["decision_id"])
    frames = event["frames"].copy()
    subsequent = []
    prior = []
    previous = None
    rollback = False
    for i, did in enumerate(order):
        current = event if i == selected else read_event(run, terminal_sha256, did)
        start = current["frames"]["before"]
        _require(
            current["decision_id"] == did
            and all(
                current[k] == event[k]
                for k in ("decision_order", "room", "bindings", "pairs", "spec")
            )
            and current["hashes"]["returned"] == event["hashes"]["returned"],
            "inconsistent repair chain",
        )
        if previous is not None:
            _require(
                previous["observed_ns"] < start["observed_ns"], "overlapping decisions"
            )
        previous = current["frames"]["adopted"]
        if i == selected:
            continue
        if i > selected:
            rollback |= previous["rollbacks"] != 0
        cuts = [("before", start)]
        cuts.extend((t["call"]["request_id"], t["runner"]) for t in current["turns"])
        cuts.append(("adopted", previous))
        for suffix, frame in cuts:
            key = f"{'next' if i > selected else 'prior'}_{did}_{suffix}"
            _require(key not in frames, "duplicate retention boundary")
            frames[key] = frame
            (subsequent if i > selected else prior).append(key)
    return dict(
        event,
        frames=frames,
        subsequent=subsequent,
        prior=prior,
        later_rollback=rollback,
        hashes={k: _digest(f["state"]) for k, f in frames.items()},
    )


def _absent_at_start(event: dict) -> None:
    """Only a provably later first appearance permits a noncomparable invocation."""
    constraints = event["spec"]["constraints"]
    _require(
        len(constraints) == 1 and event["source"] in {"natural", "development"}, "ambiguous absence"
    )
    (cid,) = constraints
    subject, anchor = event["pairs"][cid]
    state = event["frames"]["before"]["state"]
    _require(
        constraints[cid] == "opening"
        and subject not in state["objects"]
        and sum(o["opening_id"] == anchor for o in state["room_geometry"]["openings"])
        == 1
        and any(subject in t["before"]["state"]["objects"] for t in event["turns"]),
        "false structural absence",
    )


def reply_event(event: dict, ordinal: int) -> dict:
    """Preserve original context, full parallel group and all subsequent endpoints."""
    turn = event["turns"][ordinal]
    frames = event["frames"].copy()
    prior = list(event.get("prior", []))
    for t in event["turns"][:ordinal]:
        key = "prior_" + t["call"]["request_id"]
        frames[key] = t["before"]
        prior.append(key)
    for key in ("before", "runner"):
        frames[key] = dict(frames["before"], **turn[key])
    later = []
    for t in event["turns"][ordinal + 1 :]:
        key = "after_" + t["call"]["request_id"]
        later.append(key)
        frames[key] = t["runner"]
    return dict(
        event,
        frames=frames,
        hashes={k: _digest(f["state"]) for k, f in frames.items()},
        subsequent=later + event.get("subsequent", []),
        prior=prior,
        edits=turn["edits"],
        completed=turn.get("completed"),
        overlap=turn.get("overlap"),
        calls=[turn["call"]],
        event_id=_digest([event["event_id"], ordinal, turn["call"]["request_id"]]),
    )


def inspect(
    run: Path,
    terminal_sha256: str,
    decision_id: str,
    review: Path | None = None,
    review_sha256: str | None = None,
) -> dict:
    """Use independent review pins. Even retained changes confer no write authority."""
    summary = dict(
        status="missing_evidence", training_authorized=False, bank_write=False
    )
    try:
        event = read_event(run, terminal_sha256, decision_id)
        if event.get("bindings"):
            event = timeline(run, terminal_sha256, event)
        summary.update(
            event_id=event["event_id"],
            hashes=event["hashes"],
            fast=event["fast"],
            bindings=event.get("bindings"),
            pairs=event.get("pairs"),
            parent=event["target"],
            terminal_sha256=terminal_sha256,
            reply_index=[
                dict(
                    event_id=reply_event(event, i)["event_id"],
                    request_id=t["call"]["request_id"],
                    before=_digest(t["before"]["state"]),
                    runner=_digest(t["runner"]["state"]),
                    writes=len(t["edits"]),
                )
                for i, t in enumerate(event.get("turns", []))
            ],
            requests=[
                {k: c[k] for k in ("request_id", "request_sha256", "response_sha256")}
                for c in event["calls"]
            ],
            tool_groups=[[a["id"] for a in c["actions"]] for c in event["calls"]],
            edits=[e["status"] for e in event["edits"]],
        )
        if review is None:
            summary["reason"] = "independent review absent"
            return summary
        verdict = json.loads(verified_bytes(review, review_sha256))
        summary["review_sha256"] = review_sha256
        constraints = event["spec"]["constraints"]
        if event["source"] in {"natural", "development"}:
            _require(
                constraints
                and len(constraints) == len(event["bindings"])
                and all(event["bindings"].values()),
                "unbound semantic target",
            )
        cache = {}

        def grade(sample: dict, rows: dict) -> dict:
            _require(set(rows) == set(constraints), "partial relation inventory")
            return {k: _measure(sample, v, k, cache) for k, v in rows.items()}

        indexed = "invocation" in verdict and "replies" in verdict
        if indexed and verdict["invocation"] == {"status": "subject_not_yet_present"}:
            _absent_at_start(event)
            summary.update(invocation_status="subject_not_yet_present", relations={})
        else:
            summary["relations"] = grade(
                event, verdict["invocation"] if indexed else verdict
            )
        summary["replies"] = []
        summary["review_candidates"] = []
        if indexed:
            ids = [t["call"]["request_id"] for t in event["turns"]]
            _require(
                ids
                and len(set(ids)) == len(ids)
                and ids == [c["request_id"] for c in event["calls"]]
                and set(ids) == set(verdict["replies"]),
                "partial reply inventory",
            )
            for i, rid in enumerate(ids):
                sample = reply_event(event, i)
                rows = verdict["replies"][rid]
                if rows is None:
                    summary["replies"].append(dict(request_id=rid, status="unreviewed"))
                    continue
                measures = grade(sample, rows)
                summary["replies"].append(dict(request_id=rid, relations=measures))
                if (
                    event["source"] == "natural"
                    and sample["edits"]
                    and all(
                        not m["protection_failures"]
                        and min(m["tool_delta"], m["total_delta"], m["delivery_delta"])
                        >= 0
                        for m in measures.values()
                    )
                ):
                    eligible = {}
                    for cid, m in measures.items():
                        if m["status"] != "retained_tool_change":
                            continue
                        veto = _prior_veto(sample, cid, cache)
                        if veto:
                            m["net_credit_veto"] = veto
                            continue
                        eligible[cid] = m["measurements"]
                    if eligible:
                        cid = min(eligible)
                        summary["review_candidates"].append(
                            dict(
                                event_id=sample["event_id"],
                                parent_event_id=event["event_id"],
                                terminal_sha256=terminal_sha256,
                                decision_id=decision_id,
                                constraint_id=cid,
                                review_sha256=review_sha256,
                                execution_sha256=_digest(sample["edits"]),
                                reports=eligible[cid],
                                constraint_reports=eligible,
                                wire=summary["requests"][i],
                                bank_status="requires_writer_and_certification",
                                fast_text=None,
                                training_authorized=False,
                            )
                        )
        summary["status"] = "reviewed"
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
        RuntimeError,
        ImportError,
    ) as exc:
        summary["status"] = "missing_evidence"
        summary.pop("review_candidates", None)
        summary["reason"] = (
            str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        )
    return summary
