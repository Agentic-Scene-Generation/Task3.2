"""Freeze and restore one named native furniture checkpoint for a TRAIN source."""

from __future__ import annotations

from contextlib import ExitStack
import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

import yaml

from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.group_census import SOURCE, census
from scenesmith.scene_expert.replay_provenance import bound_file
from scenesmith.scene_expert.slow_memory.paired import (
    EXPECTED_MODEL,
    digest,
    read_json,
    write_json,
)


class _HistoricalConfig(yaml.SafeLoader):
    """The resolved Hydra YAML also serializes ordinary Python tuples."""


_HistoricalConfig.add_constructor(
    "tag:yaml.org,2002:python/tuple", yaml.SafeLoader.construct_sequence
)


_HistoricalConfig.add_constructor(
    "tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
    lambda loader, node: str(Path(*loader.construct_sequence(node))),
)


def _absolutize(value, directory, previews=None):
    """Resolve native asset fields before moving a restored room to its own output."""
    paths = set()
    if isinstance(value, list):
        for item in value:
            paths.update(_absolutize(item, directory, previews))
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"sdf_path", "geometry_path", "image_path"} and item:
                path = (directory / item).resolve()
                value[key] = str(path)
                paths.add(path)
                if key == "image_path" and previews is not None:
                    previews.add(path)
            elif key != "metadata":
                paths.update(_absolutize(item, directory, previews))
    return paths


def _asset_manifest(root, files):
    """Follow the SDF and glTF dependency graph, including collision meshes and textures."""
    pending = set(files)
    manifest = {}
    while pending:
        path = pending.pop()
        key = path.relative_to(root).as_posix()
        if key in manifest:
            continue
        with path.open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        manifest[key] = checksum.hexdigest()
        uris = []
        if path.suffix.lower() == ".sdf":
            uris = [e.text for e in ElementTree.parse(path).iter("uri")]
        elif path.suffix.lower() == ".gltf":
            model = read_json(path)
            uris = [
                r["uri"]
                for k in ("buffers", "images")
                for r in model.get(k, [])
                if "uri" in r
            ]
        for uri in uris:
            if not uri:
                raise ValueError("empty native asset URI")
            if uri.startswith("data:"):
                continue
            parsed = urlsplit(uri)
            if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
                raise ValueError("unsupported external native asset URI")
            pending.add((path.parent / unquote(parsed.path)).resolve())
    if not manifest:
        raise ValueError("checkpoint contains no native assets")
    return manifest


def scene_identity(scene) -> str:
    """Hash everything serialized by the native room, with portable asset references resolved."""
    state = scene.to_state_dict()
    _absolutize(state, scene.scene_dir)
    return digest(state)


def prepare(root: Path, state_path: Path, task: dict, work: Path):
    """Read historical bytes, resolve inputs and restore into a separate native room."""
    from scenesmith.agent_utils.room import RoomScene

    state_path = state_path.resolve()
    room = state_path.parents[3]
    scene_dir = room.parent
    hydra = scene_dir.parent
    if (
        not state_path.is_relative_to((root / "outputs").resolve())
        or state_path.name != "scene_state.json"
        or not re.fullmatch(r"renders_[0-9]+", state_path.parent.name)
        or state_path.parents[1] != room / "scene_renders/furniture"
        or not room.name.startswith("room_")
        or scene_dir.name != "scene_" + str(task["task_id"])
        or hydra.name != "hydra"
        or work.resolve().is_relative_to(hydra)
    ):
        raise ValueError("checkpoint path or destination differs from assigned scene")
    row = next(
        (
            r
            for r in census(root / SOURCE)["candidates"]
            if r["task_id"] == task["task_id"]
        ),
        None,
    )
    if (
        task["namespace"] != "sceneeval500"
        or task["split"] != "train"
        or not row
        or row["description"] != task["prompt"]
        or row["raw_row_sha256"] != task["raw_row_sha256"]
    ):
        raise ValueError("checkpoint is not assigned to this official TRAIN row")
    data = state_path.read_bytes()
    state = json.loads(data)
    if (
        state["text_description"].partition("=== SceneExpert")[0].strip()
        != task["prompt"].strip()
    ):
        raise ValueError("checkpoint prompt differs from official row")
    contract = state["metadata"]["scenebenchmark_intent_contract"]
    config_path = hydra / "resolved_config.yaml"
    config_bytes = config_path.read_bytes()
    cfg = yaml.load(config_bytes, Loader=_HistoricalConfig)
    furniture = cfg["furniture_agent"]
    model = furniture["openai"]["model"]
    if model != EXPECTED_MODEL:
        raise ValueError("checkpoint model differs from allocated source backbone")
    previews = set()
    paths = _absolutize(state, room, previews)
    missing_previews = {p for p in previews if not p.exists()}
    # Source thumbnails are historical generation inputs. SDFs, meshes, images
    # referenced by glTF and collision dependencies must always exist.
    assets = _asset_manifest(root, paths - missing_previews)
    room_id = room.name.removeprefix("room_")
    native = RoomScene(
        room_geometry=None, scene_dir=work.resolve(), room_id=room_id, room_type=room_id
    )
    native.restore_from_state_dict(state)
    binding = dict(
        mode="exact_snapshot",
        state=dict(
            path=state_path.relative_to(root).as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
        ),
        config=dict(
            path=config_path.relative_to(root).as_posix(),
            sha256=hashlib.sha256(config_bytes).hexdigest(),
        ),
        task_sha256=digest(task),
        assets=assets,
        missing_source_previews=sorted(
            p.relative_to(root).as_posix() for p in missing_previews
        ),
        contract_sha256=digest(contract),
        model=model,
        physics_sha256=digest(furniture["physics_validation"]),
        restored_sha256=scene_identity(native),
    )
    return binding, native, cfg


def source_mode(plan, *, archived=False):
    if "snapshot" in plan:
        raise ValueError(
            "ambiguous source snapshot; declare start.mode and its binding"
        )
    start = plan.get("start")
    if archived and start is None:
        return "text"
    if start == {"mode": "text"}:
        return "text"
    if isinstance(start, dict) and start.get("mode") == "exact_snapshot":
        return "exact_snapshot"
    raise ValueError("source requires an explicit text or exact_snapshot start")


def restore(root, plan, work):
    """Compare the entire frozen binding before constructing a model client."""
    start = plan["start"]
    path = bound_file(root, start["state"], "source checkpoint")
    binding, scene, cfg = prepare(root, path, plan["task"], work)
    if binding != start or binding["model"] != plan["backbone"]["base_model_alias"]:
        raise ValueError(
            "restored checkpoint, assets, contract, model or physics differ from plan"
        )
    reconstruction = plan.get("contract_reconstruction")
    if reconstruction is not None:
        if plan["task"]["task_id"] != "477":
            raise ValueError(
                "contract reconstruction applies only to the reviewed TRAIN family"
            )
        reference_path = bound_file(
            root, reconstruction["same_task_checkpoint"], "same-task contract"
        )
        historical = read_json(reference_path)
        if (
            reference_path.parents[4].name != path.parents[4].name
            or reference_path.parents[5].name != "hydra"
        ):
            raise ValueError("reconstruction contract belongs to a different scene")
        rule = plan["spec"]["constraint"]
        source_rules = historical["metadata"]["scenebenchmark_intent_contract"][
            "constraints"
        ]
        current = scene.metadata["scenebenchmark_intent_contract"]["constraints"]
        if (
            not reference_path.is_relative_to(root / "outputs")
            or reference_path.parents[1].name != "furniture"
            or reference_path.name != "scene_state.json"
            or historical["text_description"].partition("=== SceneExpert")[0].strip()
            != plan["task"]["prompt"].strip()
            or sum(item == rule for item in source_rules) != 1
            or rule.get("source") != "explicit_prompt"
            or rule.get("relation") != "surround"
            or not rule.get("evidence_span")
            or rule["evidence_span"] not in plan["task"]["prompt"]
            or any(item["constraint_id"] == rule["constraint_id"] for item in current)
        ):
            raise ValueError(
                "cannot reconstruct this single explicit rule from the same official task"
            )
        current.append(dict(rule))
        if scene_identity(scene) != reconstruction["effective_state_sha256"]:
            raise ValueError(
                "reconstructed native baseline differs from frozen prestate"
            )
    if "executable_start" in plan:
        actual = refresh_execution_state(plan, scene, cfg)
        if actual != plan["executable_start"]:
            raise ValueError("executable 477 state differs from the frozen preparation")
    return scene, cfg


def refresh_execution_state(plan, scene, cfg):
    """Initialize the native critique cache, checking two complete serializations."""
    from omegaconf import OmegaConf
    from scenesmith.agent_utils.physics_tools import check_physics_violations
    from scenesmith.agent_utils.room import AgentType

    if (
        plan["task"]["namespace"],
        plan["task"]["split"],
        plan["task"]["task_id"],
        plan["start"]["mode"],
        plan["spec"].get("use_mode"),
    ) != ("sceneeval500", "train", "477", "exact_snapshot", "477_mesh.v1"):
        raise ValueError("execution preparation requires the exact 477 TRAIN source")
    runtime = OmegaConf.create(
        dict(
            cfg["furniture_agent"],
            scenebenchmark_critic=cfg["experiment"]["scenebenchmark_critic"],
        )
    )

    def refresh():
        check_physics_violations(scene, runtime, agent_type=AgentType.FURNITURE)

    return _bind_refreshed_state(plan, scene, refresh)


def _bind_refreshed_state(plan, scene, refresh):
    """Require a full-state fixed point after updating one existing cache key."""
    from copy import deepcopy

    before = deepcopy(scene.to_state_dict())
    reconstructed = digest(before)
    if reconstructed != plan["contract_reconstruction"]["effective_state_sha256"]:
        raise ValueError("incorrect reconstructed state before physics preparation")
    refresh()
    prepared = deepcopy(scene.to_state_dict())

    def evidence(state):
        return state["metadata"]["scenebenchmark_physics_evidence"]

    current = evidence(prepared)
    if (
        current.get("available") is not True
        or current.get("collisions") != []
        or current.get("scene_hash") != scene.content_hash()
    ):
        raise ValueError("unavailable, unsafe or stale executable-state physics")
    if not re.fullmatch(r"[a-f0-9]{64}", evidence(before).get("scene_hash") or ""):
        raise ValueError("missing original physics cache identity")
    evidence(before)["scene_hash"] = current["scene_hash"]
    if digest(before) != digest(prepared):
        raise ValueError(
            "physics preparation changed fields outside the content-hash cache"
        )
    refresh()
    if digest(scene.to_state_dict()) != digest(prepared):
        raise ValueError("physics preparation is not idempotent")
    return dict(
        schema_version="sceneexpert.477_executable_start.v1",
        source=plan["start"]["state"],
        reconstructed_sha256=reconstructed,
        executable_sha256=digest(prepared),
    )


def prepare_execution(root, plan, out):
    """Prepare unsigned state and measurements for an independent prestate review."""
    from scenesmith.scene_expert.group_guard import packet

    if "executable_start" in plan or "prestate_review" in plan:
        raise ValueError("prepare from the unsigned reconstructed source plan")
    out.mkdir(parents=True, exist_ok=False)
    scene, cfg = restore(root, plan, out / "native")
    binding = refresh_execution_state(plan, scene, cfg)
    raw = scene.to_state_dict()
    write_json(out / "executable_state.json", raw)
    write_json(out / "executable_start.json", binding)
    write_json(out / "measurement.json", packet(root, plan, raw))


def effective_identity(plan):
    """Return the PI-bound native prestate for original and reconstructed starts."""
    if "executable_start" in plan:
        start = plan["executable_start"]
        if (
            start.get("schema_version") != "sceneexpert.477_executable_start.v1"
            or start.get("source") != plan["start"]["state"]
            or start.get("reconstructed_sha256")
            != plan["contract_reconstruction"]["effective_state_sha256"]
            or not re.fullmatch(r"[a-f0-9]{64}", start.get("executable_sha256") or "")
        ):
            raise ValueError("invalid executable-state binding")
        return start["executable_sha256"]
    if "contract_reconstruction" in plan:
        return plan["contract_reconstruction"]["effective_state_sha256"]
    return plan["start"]["restored_sha256"]


def verify_prestate_review(root, plan, *, archived=False):
    """Bind the independent TRAIN-only use and protection review to this failure."""
    from scenesmith.scene_expert.replay_provenance import bound_json

    review = bound_json(root, plan["prestate_review"], "independent prestate review")
    if not archived or "reader_roster" in plan:
        from scenesmith.scene_expert.group_calibration import eligible_reader

        eligible_reader(root, plan.get("reader_roster"), review.get("reviewer"))
        if review.get("reader_roster") != plan["reader_roster"]:
            raise ValueError("prestate review names another reader roster")
    start = plan["start"]
    if (
        review.get("schema_version") != "sceneexpert.group_prestate_review.v2"
        or review.get("task") != plan["task"]
        or review.get("start_sha256") != digest(start)
        or review.get("contract_reconstruction") != plan.get("contract_reconstruction")
        or review.get("executable_start") != plan.get("executable_start")
        or review.get("effective_state_sha256") != effective_identity(plan)
        or review.get("spec_sha256") != digest(plan["spec"])
        or review.get("prestate_only") is not True
        or review.get("outcomes_unseen") is not True
        or not review.get("reviewer")
        or review.get("geometry") != "fail"
        or review.get("rubric") != plan["spec"].get("mesh_rubric")
        or review.get("eligible") is not True
    ):
        raise ValueError(
            "missing independent review of this exact failing TRAIN prestate"
        )
    from scenesmith.scene_expert.group_guard import load_rubric

    load_rubric(root, plan["spec"])
    return review


def require_eligible(result):
    if (
        result["native_angle"] != "fail"
        or result["use_distance"] != "pass"
        or result["physics"] != "pass"
        or any(
            v != "pass"
            for v in [
                *result["protected"].values(),
                *result.get("safeguards", {}).values(),
            ]
        )
    ):
        raise ValueError(
            "source lacks a certified failing angle with passing safeguards"
        )


def verify_first_request(owner, output):
    """Recheck the live room at the native planner boundary, before any model request."""
    expected = getattr(owner, "_exact_source_receipt", None)
    if expected is None:
        return
    if scene_identity(owner.scene) != expected["restored_sha256"]:
        raise ValueError("native first request would start from a different room")
    write_json(output / "first_state.json", expected)
    del owner._exact_source_receipt


def observe_start(root, plan, plan_sha, out):
    """Measure and persist the restored scene before model or service startup."""
    from omegaconf import OmegaConf
    from scenesmith.scene_expert.group_evidence import endpoint
    from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

    if plan["kind"] != "source" or source_mode(plan) != "exact_snapshot":
        raise ValueError("a bound exact source plan is required")
    work = out / "native"
    work.mkdir(exist_ok=False)
    scene, cfg = restore(root, plan, work)
    critic_cfg = dict(
        cfg["furniture_agent"],
        scenebenchmark_critic=cfg["experiment"]["scenebenchmark_critic"],
    )
    report, proof = score_raw_candidate(scene, OmegaConf.create(critic_cfg))
    raw = scene.to_state_dict()
    if proof["raw_state_sha256"] != digest(raw):
        raise ValueError("source changed during initial evaluation")
    result = endpoint(report, raw, plan["spec"])
    if plan["spec"].get("use_mode") == "477_mesh.v1":
        from scenesmith.scene_expert.group_guard import load_rubric, safeguards

        review = verify_prestate_review(root, plan)
        rule = load_rubric(root, plan["spec"])
        if scene_identity(scene) != effective_identity(plan):
            raise ValueError("changed prestate at safeguard review")
        result["safeguards"] = safeguards(
            root,
            plan,
            raw,
            result,
            review,
            raw["objects"][rule["altar_id"]]["transform"],
        )
        result["use_distance"] = result["safeguards"]["use_region"]
        result["target"] = result["native_angle"]
    for name, value in (("state", raw), ("report", report), ("proof", proof)):
        write_json(out / f"initial_{name}.json", value)
    receipt = dict(
        plan_sha256=plan_sha,
        start_sha256=digest(plan["start"]),
        restored_sha256=scene_identity(scene),
        state=plan["start"]["state"],
    )
    write_json(out / "restored_state.json", receipt)
    write_json(out / "initial_verdict.json", result)
    return scene, cfg, result, receipt


def inspect_start(root: Path, plan_path: Path, out: Path):
    """Record the same original-state measurement as the Worker in a new CPU audit directory."""
    if not out.resolve().is_relative_to((root / "tmp/sceneexpert_loop").resolve()):
        raise ValueError("offline inspection requires a new control directory")
    data = plan_path.read_bytes()
    out.mkdir(exist_ok=False, parents=True)
    observe_start(root, json.loads(data), hashlib.sha256(data).hexdigest(), out)


def run_worker(plan_path: Path) -> None:
    """Start the existing furniture planner in review-existing mode on the bound room."""
    from omegaconf import OmegaConf
    from scenesmith.experiments.base_experiment import BaseExperiment
    from scenesmith.experiments.indoor_scene_generation import (
        IndoorSceneGenerationExperiment,
        _configure_reasoning_persistence_for_worker,
    )
    from scenesmith.utils.logging import ConsoleLogger

    root = Path(os.environ["PROJECT_ROOT"]).resolve()
    out = Path(os.environ["SCENEEXPERT_GROUP_OUTPUT"]).resolve()
    plan = read_json(plan_path)
    launch = read_json(out / "launch.json")
    if (
        plan_path.resolve() != out / "plan.json"
        or plan["kind"] != "source"
        or source_mode(plan) != "exact_snapshot"
        or reference(root, plan_path)["sha256"] != launch["plan_sha256"]
    ):
        raise ValueError("exact source differs from frozen launch")
    from scenesmith.scene_expert.group_trial import (
        validate_launch,
        model_load,
        output_dir,
    )

    if out != output_dir(root, plan, "collect") or launch["run_id"] != out.name:
        raise ValueError("source Worker is outside its assigned run")

    allocation = read_json(out / "allocation.json")
    validate_launch(
        plan,
        launch["plan_sha256"],
        "collect",
        read_json(out / "approval.json"),
        allocation,
    )
    model_load(root, plan, launch["plan_sha256"], "collect", allocation)
    if plan["task"]["task_id"] == "477":
        if "executable_start" not in plan:
            raise ValueError("477 Worker requires a signed executable state")
        from scenesmith.scene_expert.group_calibration import require_coverage

        require_coverage(root, plan)
        verify_prestate_review(root, plan)
    work = out / "native"
    scene, cfg, result, receipt = observe_start(root, plan, launch["plan_sha256"], out)
    require_eligible(result)
    _configure_reasoning_persistence_for_worker(cfg)
    cfg["experiment"]["output_dir"] = str(work)
    experiment = IndoorSceneGenerationExperiment(OmegaConf.create(cfg))
    with ExitStack() as resources:
        for start_service, stop_service in (
            (experiment._start_geometry_server, experiment._stop_geometry_server),
            (experiment._start_hssd_server, experiment._stop_hssd_server),
            (experiment._start_objaverse_server, experiment._stop_objaverse_server),
            (experiment._start_articulated_server, experiment._stop_articulated_server),
            (experiment._start_materials_server, experiment._stop_materials_server),
        ):
            resources.callback(stop_service)
            start_service()
        agent = BaseExperiment.build_furniture_agent(
            cfg, experiment.compatible_furniture_agents, ConsoleLogger(work)
        )
        resources.callback(agent.cleanup)
        agent._exact_source_receipt = receipt
        asyncio.run(agent.add_furniture(scene=scene, review_existing=True))
        from scenesmith.scene_expert.group_capture import has_planner_wire

        if not (out / "first_state.json").is_file() or (
            plan["spec"].get("use_mode") == "477_mesh.v1"
            and not has_planner_wire(out, plan, launch)
        ):
            raise ValueError(
                "exact source ended before its first native planner request"
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-execution", type=Path, metavar="NEW_DIRECTORY")
    modes.add_argument("--inspect-start", type=Path, metavar="NEW_AUDIT_DIR")
    args = parser.parse_args()
    if args.prepare_execution:
        prepare_execution(
            Path(os.environ["PROJECT_ROOT"]).resolve(),
            read_json(args.plan),
            args.prepare_execution,
        )
    elif args.inspect_start:
        inspect_start(
            Path(os.environ["PROJECT_ROOT"]).resolve(), args.plan, args.inspect_start
        )
    else:
        run_worker(args.plan)
