"""Adjudicate an allocated room from independently measured, artifact-bound checks."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from scenesmith.scene_expert.native_completion import inspect_final_views
from scenesmith.scene_expert.prospective_sources import verified_bytes
from scenesmith.scene_expert.slow_memory.visit_receipts import SUFFIX


def _bound(root: Path, item: dict) -> bytes:
    path = (root / item["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("measurement original outside this assignment")
    return verified_bytes(path, item["sha256"])


def _render_digest(root: Path, stage: str, artifact: dict, sealed_blend: str | None) -> str:
    """Reopen both fixed views beside the specific Worker-sealed state."""
    if not sealed_blend:
        raise ValueError("missing blend digest at Worker checkpoint publication")
    state = (root / artifact["path"]).resolve()
    if not state.is_relative_to(root.resolve()) or not state.match(SUFFIX[stage].as_posix()):
        raise ValueError("unexpected native state path")
    blend = state.with_name("scene.blend" if stage == "returned" else "house.blend")
    if blend.resolve() != blend:
        raise ValueError("render input does not belong to this checkpoint")
    views = inspect_final_views(
        blend, output=state.parent.parent, project_root=root.resolve(),
        resolution=1536, samples=4, engine="eevee", side="production_default_corner",
    )
    if views["house_sha256"] != sealed_blend:
        raise ValueError("render input differs from the blend sealed by the Worker")
    return views["manifest_sha256"]


def protected_delivery(
    root: Path, contract: dict, measurement: dict | None, *, expected: dict, sealed_blends: dict | None = None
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
    if not isinstance(measurement, dict):
        raise ValueError("invalid independent delivery measurement")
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
        if not isinstance(checks, dict) or any(item is not None and not isinstance(item, dict)
                                                for item in checks.values()):
            raise ValueError(f"invalid {stage} check records")
        foreign = set(checks) - set(required[stage])
        if foreign:
            raise ValueError(f"unexpected {stage} checks: {sorted(foreign)}")
        render_sha = None
        if any(item and item.get("outcome") == "pass" for item in checks.values()):
            try:
                render_sha = _render_digest(root, stage, expected[stage], (sealed_blends or {}).get(stage))
            except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
                missing.append(f"{stage}/views: {exc}")
        for key in required[stage]:
            item = checks.get(key)
            name = f"{stage}/{key}"
            if item is None or item.get("outcome") == "unknown":
                missing.append(name)
                continue
            if item.get("state_sha256") != state["artifact"]["sha256"]:
                raise ValueError(f"check measured another state: {name}")
            if item["evidence"] == state["artifact"]:
                raise ValueError(f"missing independent measurement: {name}")
            raw = json.loads(_bound(root, item["evidence"]))
            if (
                not isinstance(raw, dict)
                or raw.get("artifact") != expected[stage]
                or raw.get("stage") != stage
                or not isinstance(raw.get("checks"), dict)
                or raw["checks"].get(key) != item["outcome"]
            ):
                raise ValueError(f"unbound original measurement: {name}")
            if item["outcome"] == "fail":
                failed.append(name)
            elif item["outcome"] != "pass":
                raise ValueError(f"invalid check outcome: {name}")
            elif render_sha and raw.get("render_manifest_sha256") != render_sha:
                missing.append(f"{name}: assessor did not bind the verified render manifest")
    if failed:
        return "failure", failed + missing
    return ("unknown", missing) if missing else ("success", [])
