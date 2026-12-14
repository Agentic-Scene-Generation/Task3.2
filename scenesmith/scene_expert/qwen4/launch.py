"""Generation-only SceneRSI Q8 entry point. Freeze, inspect, run and pack are separate."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from scenesmith.scene_expert.bank_admission import (
    certified_plan_bytes,
    verify_bank_bytes,
)
from scenesmith.scene_expert.natural_visit import baseline_stage_budget
from scenesmith.scene_expert.policy_pair import (
    _assigned_cases,
    _command,
    _safe_id,
    _verified_file,
)
from scenesmith.scene_expert.routing_dispatch import CAPTURE_SCHEMA

from .audit import reconcile
from .contract import (
    ALIAS,
    BASE,
    PROJECT,
    ROOT,
    SCHEMA,
    bundle,
    check_files,
    digest,
    file_sha,
    identity,
    profile,
    require,
    sha,
)
from .probe import images, sdk_loop
from .service import dependencies, environment, gateway, owned_service, record

TREE = Path(__file__).resolve().parents[3]
SCOPE = {"calibration": "q8_service_only", "scene": "q8_one_development_scene"}
HSSD = PROJECT / "tmp/hssd_runtime_qwen38"
FREE = 12 * 1024**3
PORT = 18743


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def source() -> dict:
    """Pin the complete runtime, including prompt text and the data registry."""
    paths = [TREE / "main.py", TREE / "pyproject.toml"]
    for name in ("scripts", "scenesmith", "materials", "configurations"):
        for path in (TREE / name).rglob("*"):
            if "__pycache__" in path.parts:
                continue
            require(not path.is_symlink(), f"redirected source {path}")
            if path.is_file():
                paths.append(path)
    return {p.relative_to(TREE).as_posix(): file_sha(p) for p in sorted(paths)}


def development_case(root: Path, plan: dict) -> tuple:
    """Reuse the approved four-family development cohort and native prompt registry."""
    from .use import development, development_target

    if development(plan):
        return development_target(root, plan)
    require(
        plan["schema_version"] == SCHEMA
        and plan["phase"] == "scene"
        and plan["dataset_namespace"] == "sceneeval500"
        and plan["arm_order"] == ["base"],
        "only a newly signed development scene can run",
    )
    cohort = read(_verified_file(root, plan["cohort_manifest"]))
    require(cohort["phase"] == "development", "confirmation and TRAIN excluded")
    registry, assigned = _assigned_cases(plan, root)
    require(len(assigned) == 1, "one development case per arm")
    case_id, case = next(iter(assigned.items()))
    return registry, case_id, case


def calibration_inputs(plan: dict) -> tuple:
    """Restore a PI-selected native dual-view prompt with unabridged public history."""
    from scenesmith.scene_expert.group_census import SOURCE, official_rows, row_sha256

    views = _verified_file(TREE, plan["render_manifest"])
    history = json.loads(_verified_file(TREE, plan["history"]).read_bytes())
    require(
        isinstance(history, list)
        and history
        and all(
            x["role"] in ("assistant", "user") and isinstance(x["content"], str)
            for x in history
        ),
        "expected complete reviewed public SDK input history",
    )
    row = next(x for x in official_rows(TREE / SOURCE) if x["ID"] == plan["case_id"])
    require(
        row_sha256(row) == plan["raw_row_sha256"]
        and row["Difficulty"].lower() == "hard"
        and int(row["ID"]) > 100
        and plan["split"] == "development",
        "invalid probe assignment",
    )
    return (
        images(views.parent, plan["render_manifest"]["sha256"], plan["views"]),
        history,
        row["Description"],
    )


def freeze(inputs: dict) -> dict:
    """Build a new unsigned allocation request. An older launch is never an approval."""
    phase = inputs["phase"]
    keys = (
        {"case_id", "raw_row_sha256", "split", "render_manifest", "views", "history"}
        if phase == "calibration"
        else {
            "cases",
            "original_csv",
            "registry_csv",
            "cohort_manifest",
            "dataset_namespace",
            "protocol_id",
            "memory_dir",
            "memory_sha256",
            "budget",
            "source_roster",
            "source_authorization",
            "service_acceptance",
            "assessor",
        }
    )
    require(
        phase in SCOPE
        and set(inputs) == keys | {"phase", "pair_id"}
        and _safe_id(inputs["pair_id"])
        and inputs["pair_id"].startswith("q8_"),
        "invalid inputs",
    )
    return dict(
        inputs,
        schema_version=SCHEMA,
        arm_order=["base"],
        profile=profile(),
        bundle=bundle(),
        source_sha256=digest(source()),
        stage_budget=baseline_stage_budget(),
        replicas=1,
        restarts=0,
        gpu_count=1,
        minimum_free_bytes=FREE,
        hard_limit_sec=3600 if phase == "calibration" else 14400,
        port=PORT,
    )


def check_deployment() -> None:
    """Validate external runtime assets without touching historical model inventories."""
    assets = read(Path(__file__).with_name("runtime.json"))["assets"]
    require((HSSD / "hssd-models/objects").is_dir(), "HSSD objects unavailable")
    for name, pin in assets.items():
        path = Path(name)
        require(
            path.stat().st_size == pin["bytes"] and file_sha(path) == pin["sha256"],
            f"runtime asset drift {name}",
        )
    dependencies()


def scene_command(plan: dict, plan_sha: str) -> tuple:
    """Construct the original five-stage command without inherited model or replay state."""
    registry, case_id, case = development_case(TREE, plan)
    acceptance = read(_verified_file(TREE, plan["service_acceptance"]))
    require(
        acceptance["scope"] == "q8_service_review"
        and acceptance["approved"] is True
        and acceptance["profile"] == profile()
        and acceptance["reviewer"]
        and all(
            acceptance[k] is True
            for k in ("dual_view", "long_history", "tools", "repair")
        ),
        "PI service acceptance required before five stages",
    )
    _verified_file(TREE, plan["assessor"])
    admission = certified_plan_bytes(TREE, plan, {case_id: case})
    bank = TREE / plan["memory_dir"]
    frozen = {
        "pair_id": plan["pair_id"],
        "registry": registry,
        "case_ids": [case_id],
        "arm_order": ["base"],
        "memory": bank / "manifest.json",
        "scene_rsi_release": True,
        "start_mode": "text",
        "dimension": SCHEMA,
        "base": None,
        "bank_admission": admission,
        "runtime": {
            "base_endpoint": "http://127.0.0.1:0/v1",
            "base_model_alias": ALIAS,
        },
    }
    cmd, env, output = _command(TREE, frozen, "base", plan_sha)
    env.update(
        SCENEEXPERT_MODEL_ID=ALIAS,
        SCENEEXPERT_REASONING_PROVIDER="qwen",
        SCENEEXPERT_MEMORY_DIR=str(bank.parent),
        SCENEEXPERT_CHAT_COMPLETIONS_STREAM="false",
        SCENEEXPERT_DATA_DIR=str(BASE / "data"),
        SCENEEXPERT_HSSD_DATA_DIR=str(HSSD),
        SCENEEXPERT_OPENCLIP_CHECKPOINT=str(
            BASE / "data/openclip/DFN5B-CLIP-ViT-H-14-378/open_clip_pytorch_model.bin"
        ),
        SCENEEXPERT_REQUIRE_LOCAL_OPENCLIP="1",
        HSSD_RETRIEVAL_BACKEND="clip",
        SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR="/mnt/afs/task3_2/share_model/Memory/bge-m3",
        PYTHON_BIN=str(TREE / ".venv/bin/python"),
        OPENAI_API_KEY="local",
    )
    return cmd, env, output, admission, case_id, case


def admit(plan: dict, plan_sha: str, approval: dict, allocation: dict) -> None:
    """A service receipt has no authority over a scene or another worker."""
    require(
        approval.get("approved") is True
        and approval.get("training_authorized") is False
        and approval.get("authorized_arms") == ["base"]
        and approval.get("scope") == SCOPE[plan["phase"]]
        and approval.get("reviewer")
        and approval["plan_sha256"] == plan_sha
        and approval["pair_id"] == plan["pair_id"]
        and allocation["plan_sha256"] == plan_sha
        and all(_safe_id(allocation[k]) for k in ("job_uid", "worker_uid"))
        and all(
            type(allocation[k]) is int and allocation[k] == plan[k]
            for k in ("replicas", "restarts", "gpu_count", "hard_limit_sec")
        ),
        "missing fresh PI approval or matching ACP allocation",
    )


def _space(path: Path) -> None:
    require(shutil.disk_usage(path).free >= FREE, "output reserve exhausted")


def _scene(cmd: list, env: dict, log: Path, end: float) -> None:
    with (log / "runner.log").open("xb") as out:
        proc = subprocess.Popen(
            cmd,
            cwd=TREE,
            env={**environment(), **env},
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                _space(log)
                require(time.monotonic() < end, "scene deadline")
                time.sleep(3)
            require(proc.returncode == 0, f"native scene failed {proc.returncode}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def run(plan: dict, plan_sha: str, allocation: dict, output: Path, log: Path) -> None:
    """Single session, fresh directory, no resume or model substitution."""
    started = time.monotonic()
    session = identity(uuid4().hex, plan_sha)
    terminal = {
        "identity": session,
        "status": "failed",
        "phase": plan["phase"],
        "attempts": 1,
    }
    log.mkdir(parents=True, exist_ok=False)
    try:
        record(log / "plan.json", plan)
        record(log / "allocation.json", allocation)
        output.mkdir(parents=True, exist_ok=False)
        if plan["phase"] == "scene":
            cmd, env, native, admission, case_id, case = scene_command(plan, plan_sha)
            require(
                native == output
                and not Path(env["SCENEEXPERT_EVAL_COMPILED_INPUTS_DIR"]).exists(),
                "old session data or wrong output",
            )
            with (output / "bank_admission.json").open("xb") as stream:
                stream.write(admission)
            scene = case.scene_id
        else:
            case_id, scene = "calibration", "scene_000"
            urls, history, prompt = calibration_inputs(plan)
            views = output / "q8_calibration_views"
            views.mkdir()
            for name, url in zip(("00_top.png", "01_side.png"), urls, strict=True):
                with (views / name).open("xb") as stream:
                    stream.write(base64.b64decode(url.split(",", 1)[1], validate=True))
        with (
            owned_service(log, PORT, session) as (client, verify),
            gateway(output, case_id, session, client, verify) as endpoint,
        ):
            launch = {
                "schema_version": SCHEMA,
                "arm": "base",
                "plan_sha256": plan_sha,
                "identity": session,
                "endpoint": endpoint,
                "job_uid": allocation["job_uid"],
                "worker_uid": allocation["worker_uid"],
                "stage_budget": baseline_stage_budget(),
                "dispatch_capture": {
                    "schema_version": CAPTURE_SCHEMA,
                    "cases_by_scene": {scene: case_id},
                },
            }
            record(output / "policy_run_receipt.json", launch)
            if plan["phase"] == "calibration":
                os.environ["SCENEEXPERT_ROUTING_CAPTURE_ROOT"] = str(output)
                for trial in range(4):
                    _space(log)
                    asyncio.run(
                        sdk_loop(output, endpoint, urls, history, prompt, trial)
                    )
                trials = [read(output / f"trial_{i}.json") for i in range(4)]
                durations = [t["tool_loop_seconds"] for t in trials[1:]]
                record(
                    log / "run_metrics.json",
                    {
                        "warmup_seconds": trials[0]["tool_loop_seconds"],
                        "measured_tool_loops": len(durations),
                        "raw_seconds": durations,
                        "median_seconds": sorted(durations)[1],
                        "max_seconds": max(durations),
                        "retries": sum(t["retries"] for t in trials),
                        "ttft_seconds": None,
                        "transport": "nonstreaming",
                        "comparison": "unmeasured",
                    },
                )
            else:
                env["OPENAI_BASE_URL"] = endpoint
                _scene(cmd, env, log, started + plan["hard_limit_sec"] - 60)
                verify_bank_bytes(TREE / plan["memory_dir"], plan["memory_sha256"])
                paths = case.artifacts(output)
                require(
                    all(paths[k].is_file() for k in ("status", "render", "trace")),
                    "native status, final views or trace missing",
                )
        reconcile(output, case_id, session)
        require(digest(source()) == plan["source_sha256"], "runtime source changed")
        terminal["status"] = "wire_verified_pending_review"
    finally:
        terminal["elapsed_seconds"] = time.monotonic() - started
        terminal["attempted_requests"] = len(
            list(output.glob("application_dispatch/*/*.dispatch.json"))
        )
        terminal["completed_loops"] = len(list(output.glob("trial_*.json")))
        terminal["worker_failures"] = len(
            list(output.glob("q8_private/*.failure.json"))
        )
        record(log / "exit_status.json", terminal)


def main() -> None:
    """ACP command with no dependency on repository metadata or connectivity."""
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "cpu", "preflight", "run", "pack"])
    parser.add_argument("plan", type=Path, nargs="?")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.action == "cpu":
        check_deployment()
        print(
            json.dumps(
                {
                    "source_sha256": digest(source()),
                    "profile": profile(),
                    "bundle": bundle(),
                    "verified": "runtime_only",
                    "model_started": False,
                }
            )
        )
        return
    if args.action == "freeze":
        record(args.plan, freeze(read(args.inputs)))
        print(file_sha(args.plan))
        return
    raw = args.plan.read_bytes()
    plan, plan_sha = json.loads(raw), sha(raw)
    require(
        _safe_id(plan["pair_id"]) and plan["pair_id"].startswith("q8_"),
        "invalid run ID",
    )
    run_id = plan["pair_id"] + "_base"
    output = TREE / "outputs/critic_probe" / run_id
    log = TREE / "tmp/acp_logs" / run_id
    if args.action == "pack":
        from scenesmith.scene_expert.review_package import (
            package_results,
            verify_package,
        )

        require(read(log / "plan.json") == plan, "unrelated plan")
        target = args.plan if plan["phase"] == "scene" else None
        package_results(
            project_root=TREE,
            run_id=run_id,
            output=args.archive,
            collection_root=output,
            log_root=log,
            max_file_bytes=16 << 20,
            max_total_bytes=96 << 20,
            require_final_views=bool(target),
            plan=target,
        )
        verify_package(args.archive, plan=target, project_root=TREE)
        print(file_sha(args.archive))
        return
    generated = {
        "schema_version",
        "arm_order",
        "profile",
        "bundle",
        "source_sha256",
        "stage_budget",
        "replicas",
        "restarts",
        "gpu_count",
        "minimum_free_bytes",
        "hard_limit_sec",
        "port",
    }
    require(
        digest(freeze({k: v for k, v in plan.items() if k not in generated}))
        == digest(plan),
        "frozen profile, code or data drift",
    )
    require(not output.exists() and not log.exists(), "run ID already consumed")
    _space(TREE)
    if args.action == "run":
        allocation = read(args.allocation)
        admit(plan, plan_sha, read(args.approval), allocation)
        sizes = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).split()
        require(
            len(sizes) == 1 and int(sizes[0]) >= 76000, "one 80GB-class GPU required"
        )
    if plan["phase"] == "scene":
        scene_command(plan, plan_sha)
    else:
        calibration_inputs(plan)
    check_deployment()
    if args.action == "preflight":
        check_files(ROOT, bundle())
        print(
            json.dumps(
                {"plan_sha256": plan_sha, "launch": False, "phase": plan["phase"]}
            )
        )
    else:
        run(plan, plan_sha, allocation, output, log)


if __name__ == "__main__":
    main()
