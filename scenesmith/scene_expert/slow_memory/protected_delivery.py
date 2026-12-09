"""Adjudicate an allocated room from independently measured, artifact-bound checks."""

from __future__ import annotations

import json
from pathlib import Path

from scenesmith.scene_expert.prospective_sources import verified_bytes


def _bound(root: Path, item: dict) -> None:
    path = (root / item["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("measurement original outside this assignment")
    verified_bytes(path, item["sha256"])


def protected_delivery(
    root: Path, contract: dict, measurement: dict | None, *, expected: dict
) -> tuple[str, list[str]]:
    """Apply a frozen per-task contract. Inputs are assessor-side, never model-visible.

    The caller supplies the preallocated contract and independent assessor's report.
    The two observed states may differ after rollback, fusion and post-processing.
    A changed or cross-trajectory original invalidates the evidence.
    """
    stages = ("returned", "final")
    required = contract["checks"]
    if set(required) != set(stages) or any(
        not isinstance(required[s], list)
        or not required[s]
        or any(not isinstance(k, str) or not k for k in required[s])
        or len(required[s]) != len(set(required[s]))
        for s in stages
    ):
        raise ValueError(
            "expected independent, non-empty returned and final check inventories"
        )
    if measurement is None:
        return "unknown", ["missing independent delivery measurement"]
    for field in ("assignment_id", "attempt_id", "raw_row_sha256", "assessor_sha256"):
        if not contract.get(field) or measurement.get(field) != contract[field]:
            raise ValueError(f"wrong delivery binding: {field}")
    missing, failed = [], []
    for stage in stages:
        state = measurement.get(stage)
        if not state or stage not in expected:
            missing.append(stage)
            continue
        if state["artifact"] != expected[stage]:
            raise ValueError(f"assessor measured another Worker state: {stage}")
        _bound(root, state["artifact"])
        checks = state["checks"]
        foreign = set(checks) - set(required[stage])
        if foreign:
            raise ValueError(f"unexpected {stage} checks: {sorted(foreign)}")
        for key in required[stage]:
            item = checks.get(key)
            name = f"{stage}/{key}"
            if item is None or item.get("outcome") == "unknown":
                missing.append(name)
                continue
            if item.get("state_sha256") != state["artifact"]["sha256"]:
                raise ValueError(f"check measured another state: {name}")
            _bound(root, item["evidence"])
            if item["evidence"] == state["artifact"]:
                raise ValueError(f"missing independent measurement: {name}")
            raw = json.loads((root / item["evidence"]["path"]).read_bytes())
            if (
                raw.get("artifact") != expected[stage]
                or raw.get("stage") != stage
                or raw.get("checks", {}).get(key) != item["outcome"]
            ):
                raise ValueError(f"unbound original measurement: {name}")
            if item["outcome"] == "fail":
                failed.append(name)
            elif item["outcome"] != "pass":
                raise ValueError(f"invalid check outcome: {name}")
    if failed:
        return "failure", failed + missing
    return ("unknown", missing) if missing else ("success", [])
