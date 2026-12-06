"""Publish an immutable, audited group-memory revision from native TRAIN windows."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from scenesmith.scene_expert.group_evidence import read_experience
from scenesmith.scene_expert.group_trial import BATCH, batch
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import read_json


def _attributed_moves(window: dict) -> bool:
    """Require a matched service action for every move explaining a changed pose."""
    moved = set(window["explained_ids"])
    moves = [
        a
        for a in window["actions"]
        if a["tool"] == "move_furniture_tool" and moved.intersection(a["objects"])
    ]
    matched = {
        a["call_id"]
        for a in window["designer_service_attribution"]
        if a["status"] == "matched"
    }
    explained = {obj for a in moves for obj in a["objects"]}
    return (
        bool(moved)
        and moved <= explained
        and all(a["call_id"] in matched for a in moves)
    )


def freeze(
    root: Path, batch_path: Path, destination: Path, *, outcomes: Path | None = None
) -> dict:
    """Repeated publication of identical bytes is idempotent; existing revisions are immutable."""
    manifest = read_json(batch_path)
    if manifest.get("schema_version") != BATCH or manifest.get("kind") != "source":
        raise ValueError("group bank requires the signed source batch")
    audit = batch(root, batch_path)
    if not audit["ready"]:
        raise ValueError("source inventory is incomplete")
    entries, windows, keys = [], [], set()
    policies = (
        bound_json(root, manifest["use_policies"], "frozen source use policies")
        if "use_policies" in manifest
        else {}
    )
    from scenesmith.scene_expert.group_capture import reference
    from scenesmith.scene_expert.group_guard import MODE, outcome_reviews

    annex = (
        {
            "batch": reference(root, batch_path),
            "outcome_annex": reference(root, outcomes),
        }
        if outcomes
        else None
    )
    service_ledgers = (
        bound_json(root, annex["outcome_annex"], "outcome annex").get(
            "service_ledgers", {}
        )
        if annex
        else {}
    )
    if set(service_ledgers) - {ref["sha256"] for ref in manifest["plans"]}:
        raise ValueError("service ledger outside the frozen roster")
    declared, reviewed = set(), set()
    counts = {}
    for ref in manifest["plans"]:
        plan = bound_json(root, ref, "source bank member")
        arm = audit["plans"][plan["pair_id"]]["arms"]["collect"]
        mesh = plan["spec"].get("use_mode") == MODE
        if mesh:
            if policies.get(plan["task"]["family"]) is not None:
                raise ValueError(
                    "mesh outcomes must be separate from the parent roster"
                )
            if annex:
                declared.update(outcome_reviews(root, annex, ref["sha256"]))
            counts[plan["pair_id"]] = dict(
                arm.get("counts", {}),
                determinate=0,
                safe_repaired=0,
                damage=0,
                positive_windows=0,
                service_attributed_positive=0,
                service_unknown_positive=0,
            )
            if outcomes:
                service_ref = service_ledgers.get(ref["sha256"])
                if service_ref:
                    from scenesmith.scene_expert.group_accounting import service_time

                    receipt = bound_json(root, service_ref, "model service duration")
                    counts[plan["pair_id"]]["service_seconds"] = service_time(
                        receipt, arm["terminal"]
                    )
        for window in arm["windows"]:
            criteria = policies.get(plan["task"]["family"])
            if mesh:
                criteria = annex
                reviewed.add(window["source"]["sha256"])
            if criteria is not None:
                window = read_experience(
                    root,
                    window["source"],
                    plan["spec"],
                    plan["task"],
                    criteria=criteria,
                )
            windows.append(
                dict(
                    source=window["source"], key=window["key"], status=window["status"]
                )
            )
            if mesh:
                count = counts[plan["pair_id"]]
                status = window["status"]
                count["determinate"] |= int(status != "unknown")
                count["safe_repaired"] |= int(status == "positive")
                count["damage"] |= int(status == "damage")
                windows[-1].update(
                    before=window["before"],
                    after=window["after"],
                    explained_ids=window["explained_ids"],
                    actions=window["actions"],
                    designer_service_attribution=window["designer_service_attribution"],
                )
                if status != "positive":
                    continue
                attributed = _attributed_moves(window)
                windows[-1]["positive_service_attribution"] = (
                    "matched" if attributed else "unknown"
                )
                count["positive_windows"] += 1
                count[
                    (
                        "service_attributed_positive"
                        if attributed
                        else "service_unknown_positive"
                    )
                ] += 1
            if window["key"] in keys:
                continue
            keys.add(window["key"])
            entries.append(
                dict(
                    task=plan["task"],
                    spec=plan["spec"],
                    window=window["source"],
                    criteria=criteria,
                )
            )
    if annex and (not counts or declared - reviewed):
        raise ValueError("outcome annex contains a window outside the mesh roster")
    value = dict(
        schema_version="sceneexpert.group_bank.v1",
        cohort=manifest["cohort"],
        entries=entries,
        windows=windows,
        use_policies=manifest.get("use_policies"),
    )
    if counts:
        value.update(counts=counts, outcome_annex=annex)
    data = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(temp, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != data:
                raise ValueError(
                    "bank revision already contains different bytes"
                ) from None
    finally:
        temp.unlink()
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            freeze(
                Path.cwd().resolve(), args.batch, args.output, outcomes=args.outcomes
            ),
            ensure_ascii=False,
        )
    )
