"""Execution-owned observations for a single preassigned native room visit."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

CHECKPOINT_SCHEMA = "sceneexpert.visit_checkpoint.v2"
BLEND = {"returned": "scene.blend", "final": "house.blend"}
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


def reserve_native_checkpoint(stage: str, path: Path, *, rejected_attempt: int = 0) -> None:
    """Claim the writer directory before either native file is opened for writing."""
    capture = os.getenv("SCENEEXPERT_NATURAL_VISIT_ROOT")
    if capture:
        run = Path(capture).resolve()
        launch = json.loads((run / "policy_run_receipt.json").read_bytes())
        state = state_path(run, launch, stage, path)
        if (run / "worker_states" / f"{stage}.json").exists():
            raise FileExistsError(f"stage already sealed: {stage}")
        if rejected_attempt:
            # The native retry already restored this unsealed candidate before running the designer.
            archive = state.parent.with_name(f"{state.parent.name}.rejected_{rejected_attempt}")
            archive.mkdir()
            state.parent.rename(archive / state.parent.name)
        state.parent.mkdir(parents=True, exist_ok=False)


def seal_native_state(stage: str, path: Path) -> None:
    """Called immediately after the native checkpoint writer and final house writer."""
    capture = os.getenv("SCENEEXPERT_NATURAL_VISIT_ROOT")
    if not capture:
        return
    run = Path(capture).resolve()
    launch = json.loads((run / "policy_run_receipt.json").read_bytes())
    artifact = state_path(run, launch, stage, path)
    data = artifact.read_bytes()
    blend = artifact.with_name(BLEND[stage])
    seal = dict(
        schema=CHECKPOINT_SCHEMA,
        **identity(launch),
        stage=stage,
        path=artifact.relative_to(run).as_posix(),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    if stage == "returned" and "repair_observation" in launch:
        from .repair_boundaries import asset_hashes

        try:
            seal["assets"] = asset_hashes(artifact.parents[2], json.loads(data))
        except Exception as exc:
            # Loss of attribution must not turn a native delivery into a retry.
            seal["asset_error"] = type(exc).__name__
    if blend.is_file() and not blend.is_symlink() and blend.stat().st_size:
        with blend.open("rb") as stream:
            seal["blend"] = dict(path=blend.relative_to(run).as_posix(),
                                 sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    else:
        seal["blend"] = None
        seal["blend_issue"] = "missing, empty or indirect blend at checkpoint publication"
    if stage == "final" and launch.get("target", {}).get("geometry_source") == "fresh_text":
        from scenesmith.scene_expert.geometry_lineage import SHELL_VERSION, geometry_digest
        seal["geometry_version"] = SHELL_VERSION
        try:
            seal["generated_geometry_sha256"] = geometry_digest(json.loads(data))
        except (ValueError, KeyError, TypeError):
            seal["generated_geometry_sha256"] = None
    directory = run / "worker_states"
    directory.mkdir(exist_ok=True)
    out = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    pending = Path(out.name)
    try:
        with out:
            out.write(json.dumps(seal, sort_keys=True).encode())
            out.flush()
            os.fsync(out.fileno())
        os.link(pending, directory / f"{stage}.json")
    finally:
        pending.unlink()


def checkpoint_evidence(root: Path, run: Path, launch: dict) -> tuple[dict, dict]:
    """Read state and render-input references from the same execution receipts."""
    expected, blends = {}, {}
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
        if seal.get("schema") == CHECKPOINT_SCHEMA and seal.get("blend"):
            ref = seal["blend"]
            blend = artifact.with_name(BLEND[stage])
            if ref["path"] != blend.relative_to(run).as_posix():
                raise ValueError("foreign blend path in checkpoint seal")
            blends[stage] = ref["sha256"]
    return expected, blends


def expected_states(root: Path, run: Path, launch: dict) -> dict:
    """Return the original JSON references, including those from legacy receipts."""
    return checkpoint_evidence(root, run, launch)[0]
