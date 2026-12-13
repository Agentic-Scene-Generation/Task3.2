"""Decision-level evidence accounting, separate from source approval and training."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from scenesmith.scene_expert.memory.native_placement import native_projection
from scenesmith.scene_expert.prospective_sources import verified_bytes

from .repair_edits import _digest
from .repair_event import read_event, _require

PHASES = ("before", "runner", "adopted", "returned", "keep")


def _matches_edit(frames: dict, edit: dict) -> bool:
    """Tie the journal's actual tool transform to the two independent boundaries."""
    row = edit["witness"]
    oid = row["object_id"]
    before = frames["before"]["state"]["objects"]
    after = frames["runner"]["state"]["objects"]
    if before.keys() != after.keys() or any(
        before[k]["transform"] != after[k]["transform"]
        or before[k]["scale_factor"] != after[k]["scale_factor"]
        for k in before
        if k != oid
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
    eligible, _, _, index = native_projection(report)
    constraint = eligible[cid]
    _require(
        sum(
            r["constraint"]["constraint_id"] == cid
            for rows in index.values()
            for r in rows
        )
        == 1,
        "multiple instance verdicts require separate review",
    )
    (row,) = [r for r in index.get(pair, []) if r["constraint"]["constraint_id"] == cid]
    _require(
        kind == "furniture" or constraint["relation"] in ("near", "next_to"),
        "unsupported opening relation",
    )
    return (
        {"verified_pass": 1, "verified_fail": 0}[row["status"]],
        _digest(constraint),
        constraint["relation"],
    )


def _measure(event: dict, review: dict, cid: str) -> dict:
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
    for phase in PHASES:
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
                (obj, item["object_type"], frame["assets"][item["geometry_path"]])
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
        value, signature, relation = _verdict(m["report"], cid, (subject, anchor), kind)
        signatures.add(signature)
        _require(
            m["independent_label"] == ("pass" if value else "fail"),
            "no independent agreement",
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
        and edits[0]["status"] == "verified_edit"
        and edits[0]["action"]["name"] == "move_furniture_tool"
        and edits[0]["action"]["arguments"]["object_id"] in (subject, anchor)
        and _matches_edit(frames, edits[0])
    )
    if (
        frames["adopted"]["rollbacks"]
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
    elif not single:
        status = "unresolved_group"
    else:
        status = "retained_tool_change"
    return dict(
        status=status,
        values=values,
        tool_delta=model - start,
        controller_delta=adopted - model,
        total_delta=adopted - start,
        delivery_delta=returned - adopted,
        protection_failures=damage,
        relation=relation,
        anchor_kind=kind,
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
        summary.update(
            event_id=event["event_id"],
            hashes=event["hashes"],
            fast=event["fast"],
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
        _require(
            set(verdict) == set(event["spec"]["constraints"]),
            "partial relation inventory",
        )
        measures = {k: _measure(event, v, k) for k, v in verdict.items()}
        summary.update(status="reviewed", relations=measures)
        # An internal review index only. Never pass these provenance IDs to the student.
        if (
            event["source"] == "natural"
            and len(event["edits"]) == 1
            and all(
                not x["protection_failures"]
                and min(x["tool_delta"], x["total_delta"], x["delivery_delta"]) >= 0
                for x in measures.values()
            )
        ):
            action_id = event["edits"][0]["action"]["id"]
            (turn,) = [
                c
                for c in event["calls"]
                if any(a["id"] == action_id for a in c["actions"])
            ]
            summary["review_candidates"] = [
                dict(
                    evidence=[event["event_id"], cid, review_sha256],
                    fast=dict(
                        relation=m["relation"],
                        anchor_kind=m["anchor_kind"],
                        procedure=[
                            "query_current_pair",
                            "move_relative_to_current_anchor",
                            "recheck_relation_and_access",
                        ],
                    ),
                    slow={
                        k: turn[k]
                        for k in ("request_id", "request_sha256", "response_sha256")
                    },
                )
                for cid, m in measures.items()
                if m["status"] == "retained_tool_change"
                and m["relation"] in {"near", "next_to"}
            ]
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
    ) as exc:
        summary["status"] = "missing_evidence"
        summary["reason"] = type(exc).__name__
    return summary
