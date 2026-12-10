"""Execution-owned observations for a single preassigned native room visit."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

IDENTITY = ("assignment_id", "attempt_id", "plan_sha256", "job_uid", "worker_uid")
SUFFIX = {
    "returned": Path("scene_states/scene_after_furniture/scene_state.json"),
    "final": Path("combined_house/house_state.json"),
}


def identity(launch: dict) -> dict:
    fields = {key: launch[key] for key in IDENTITY}
    if not all(isinstance(v, str) and v.strip() for v in fields.values()):
        raise ValueError("missing execution identity")
    return fields


def state_path(run: Path, launch: dict, stage: str, path: Path) -> Path:
    scene = (run / launch["native_scene"]).resolve()
    path = path.resolve()
    if not scene.is_relative_to(run.resolve()) or not path.is_relative_to(scene):
        raise ValueError("native state outside assigned visit")
    relative = path.relative_to(scene)
    if relative.parts[-len(SUFFIX[stage].parts) :] != SUFFIX[stage].parts:
        raise ValueError("wrong native state for stage")
    if stage == "final" and relative != SUFFIX[stage]:
        raise ValueError("wrong final house")
    return path


def seal_native_state(stage: str, path: Path) -> None:
    """Called immediately after the native checkpoint writer and final house writer."""
    capture = os.getenv("SCENEEXPERT_NATURAL_VISIT_ROOT")
    if not capture:
        return
    run = Path(capture).resolve()
    launch = json.loads((run / "policy_run_receipt.json").read_bytes())
    artifact = state_path(run, launch, stage, path)
    seal = dict(
        **identity(launch),
        stage=stage,
        path=artifact.relative_to(run).as_posix(),
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
    )
    if stage == "final" and launch.get("target", {}).get("geometry_source") == "fresh_text":
        from scenesmith.scene_expert.geometry_lineage import SHELL_VERSION, geometry_digest
        seal["geometry_version"] = SHELL_VERSION
        try:
            seal["generated_geometry_sha256"] = geometry_digest(json.loads(artifact.read_bytes()))
        except (ValueError, KeyError, TypeError):
            seal["generated_geometry_sha256"] = None
    directory = run / "worker_states"
    directory.mkdir(exist_ok=True)
    with (directory / f"{stage}.json").open("x", encoding="utf8") as out:
        json.dump(seal, out, sort_keys=True)


def expected_states(root: Path, run: Path, launch: dict) -> dict:
    """Resolve seals from the execution directory, independently of assessor paths."""
    expected = {}
    for stage in SUFFIX:
        receipt = run / "worker_states" / f"{stage}.json"
        if not receipt.is_file():
            continue
        seal = json.loads(receipt.read_bytes())
        if identity(seal) != identity(launch) or seal["stage"] != stage:
            raise ValueError("foreign execution seal")
        artifact = state_path(run, launch, stage, run / seal["path"])
        expected[stage] = dict(
            path=artifact.relative_to(root.resolve()).as_posix(), sha256=seal["sha256"]
        )
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != seal["sha256"]:
            raise ValueError("native artifact changed after Worker seal")
    return expected
