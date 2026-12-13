"""Decision-level evidence accounting, separate from source approval and training."""

from __future__ import annotations

import json
from pathlib import Path

from scenesmith.scene_expert.memory.native_placement import native_projection
from scenesmith.scene_expert.prospective_sources import verified_bytes

from .repair_edits import _digest
from .repair_event import read_event, _require

PHASES = ("before", "runner", "adopted", "returned", "keep")


def _verdict(
    report: dict, cid: str, pair: tuple[str, str], kind: str
) -> tuple[int, str, str]:
    """Read the entire report, preserving any contrary native verdict."""
    eligible, _, _, index = native_projection(report)
    constraint = eligible[cid]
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
            _require(
                opening["id"] == anchor
                and opening["bound"] is True
                and opening["geometry_sha256"]
                == frame["assets"][state["room_geometry"]["sdf_path"]],
                "unverified opening",
            )
            ids.append((anchor, opening["geometry_sha256"]))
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
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
    ) as exc:
        summary["reason"] = type(exc).__name__
    return summary
