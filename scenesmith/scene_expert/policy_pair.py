"""Freeze, replay, execute one approved arm, or inspect a Fast Memory pair."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scenesmith.scene_expert.bank_admission import (
    ADMISSION_SCHEMA,
    BUDGET_ENV,
    backbone_contract,
    checked_contract,
    selection_contract,
    worker_observation,
    worker_observation_path,
)
from scenesmith.scene_expert.experiment_identity import (
    EVALUATION_PAIRS,
    SELECTION_ARMS,
    shared_base_scene_identity,
)
from scenesmith.scene_expert.memory.coverage import (
    COVERAGE_SCHEMA,
    LAYOUT_COVERAGE_SCHEMA,
    PREVIOUS_COVERAGE_SCHEMA,
    CoverCandidate,
    choose_cover,
)
from scenesmith.scene_expert.model_routing import (
    FURNITURE_INITIAL_SDK_SCOPE,
    attach_routing_review,
    is_sha256,
)
from scenesmith.scene_expert.native_completion import (
    inspect_final_views,
    safe_run_component,
)
from scenesmith.scene_expert.paired_inference import summarize_binary
from scenesmith.scene_expert.paired_metrics import compare_run_metrics
from scenesmith.scene_expert.routing_dispatch import (
    capture_files,
    frozen_dispatch_capture,
)

SCHEMA = "sceneexpert.policy_pair.v1"
H1_PROTOCOL = "sceneexpert.h1_sceneeval500.v1"
SCENEEVAL_SOURCE = "scripts/assets/annotations.csv"
SCENEEVAL_SHA256 = "1cee1fb5ee2e62b60a56de46fa2366f45d101d54668862c0a114f5200b838303"
_REQUIRED_SOURCES = (
    "main.py",
    "scripts/run_sceneexpert_policy_pair.sh",
    "scripts/run_parallel_critic_on.sh",
    "scripts/render_critic_final_views.py",
    "configurations/config.yaml",
    "configurations/experiment/ablation_5_qwen3_full.yaml",
    "configurations/scene_expert/base_scene_expert.yaml",
    "scenesmith/scene_expert/policy_pair.py",
    "scenesmith/scene_expert/hooks.py",
    "scenesmith/scene_expert/experiment_identity.py",
    "scenesmith/scene_expert/native_completion.py",
    "scenesmith/scene_expert/model_routing.py",
    "scenesmith/scene_expert/routing_dispatch.py",
    "scenesmith/scene_expert/slow_memory/paired_wire.py",
    "scenesmith/agent_utils/base_stateful_agent.py",
    "scenesmith/floor_plan_agents/stateful_floor_plan_agent.py",
    "scenesmith/scene_expert/structured_llm.py",
    "scenesmith/scene_expert/task_compiler.py",
    "scenesmith/scene_expert/global_planner.py",
    "scenesmith/scene_expert/paired_metrics.py",
    "scenesmith/scene_expert/policy_batch.py",
    "scenesmith/scene_expert/decision_batch.py",
    "scenesmith/scene_expert/decision_replay.py",
    "scenesmith/scene_expert/paired_inference.py",
    "scenesmith/scene_expert/run_metrics.py",
    "scenesmith/scene_expert/memory/adaptation.py",
    "scenesmith/scene_expert/memory/activity.py",
    "scenesmith/scene_expert/memory/coverage.py",
    "scenesmith/scene_expert/memory/contracts.py",
    "scenesmith/scene_expert/memory/store.py",
    "scenesmith/scene_expert/memory/evidence.py",
    "scenesmith/scene_expert/memory/placement.py",
    "scenesmith/scene_expert/memory/native_placement.py",
    "scenesmith/scene_expert/memory/placement_checkpoint.py",
    "scenesmith/scene_expert/replay_provenance.py",
    "scenesmith/scene_expert/bank_admission.py",
    "scenesmith/scene_expert/memory/placement_execution.py",
    "scenesmith/scene_expert/memory/placement_outcomes.py",
    "scenesmith/scene_expert/memory/selection_policy.py",
    "scenesmith/scene_expert/verifier.py",
    "scenesmith/utils/openai.py",
    "scenesmith/utils/tool_response_integrity.py",
)


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _safe_id(value: Any) -> bool:
    return safe_run_component(value) and len(value) <= 96 and value[0].isalnum()


def _path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"path must remain inside the project: {value!r}")
    return path


def _verified_file(root: Path, ref: dict[str, str]) -> Path:
    path = _path(root, ref["path"])
    if not path.is_file() or _sha(path) != ref["sha256"]:
        raise ValueError(f"frozen file missing or changed: {ref['path']}")
    return path


def _rows(path: Path) -> dict[str, dict[str, str]]:
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
    indexed = {row["ID"]: row for row in rows}
    if not rows or len(indexed) != len(rows) or not all(indexed):
        raise ValueError("case registry requires unique, nonempty ID values")
    return indexed


def _pair_arms(plan: dict[str, Any]) -> tuple[str, str, str]:
    pair_id = plan.get("pair_id")
    if plan.get("schema_version") != SCHEMA or not _safe_id(pair_id):
        raise ValueError("unsupported plan schema or invalid pair_id")
    dimension, left, right = EVALUATION_PAIRS[plan["contrast"]]
    if "adapter_intervention_scope" in plan and (
        plan["contrast"] != "C-D"
        or plan["adapter_intervention_scope"] != FURNITURE_INITIAL_SDK_SCOPE
    ):
        raise ValueError(
            "C-D implements the whole furniture initial designer SDK invocation"
        )
    if plan["arm_order"] not in ([left, right], [right, left]):
        raise ValueError("arm_order must contain the two assigned arms")
    if plan["start_mode"] not in {"text", "checkpoint"}:
        raise ValueError(
            "start_mode must select text or a separately frozen checkpoint"
        )
    return dimension, left, right


@dataclass(frozen=True)
class AssignedCase:
    scene_index: int
    prompt: str

    @property
    def batch_id(self) -> str:
        # This launcher fixes one scene per native batch. The probe retains
        # the index in the full registry even when it filters out other rows.
        return f"batch_{self.scene_index + 1:03d}"

    @property
    def scene_id(self) -> str:
        return f"scene_{self.scene_index:03d}"

    def artifacts(self, output: Path) -> dict[str, Path]:
        hydra = output / "critic_on" / self.batch_id / "hydra"
        scene = hydra / self.scene_id
        return {
            "selector": worker_observation_path(output, self.prompt),
            "status": scene / "scene_status.json",
            "trace": hydra / "traces" / f"trace_{self.scene_index:06d}.json",
            "render": scene / "critic_final_views" / "render_manifest.json",
        }


def _validate_member(
    identifier: str, raw: dict, digest: str, frozen: dict, phase: str
) -> None:
    """Check an assigned or held-out family against its original official row."""
    axes = frozen.get("complexity_axes")
    exposures = frozen.get("exposures")
    if (
        not identifier.isascii()
        or not identifier.isdecimal()
        or int(identifier) <= 100
        or raw["Difficulty"].strip().casefold() != "hard"
        or frozen.get("raw_row_sha256") != digest
        or not _safe_id(frozen.get("family"))
        or raw.get("SceneScope") != "single_room"
        or frozen.get("split") != phase
        or frozen.get("scope") != "single_room"
        or frozen.get("assets_observable") is not True
        or not isinstance(axes, list)
        or not all(isinstance(x, str) and x.strip() for x in axes)
        or len({x.strip().casefold() for x in axes}) < 2
        or not isinstance(exposures, list)
        or not all(isinstance(x, str) and x.strip() for x in exposures)
        or phase == "confirmation"
        and exposures
    ):
        raise ValueError(
            f"{identifier}: assignment violates the frozen complex cohort or exposure boundary"
        )


def _assigned_cases(
    plan: dict[str, Any], root: Path
) -> tuple[Path, dict[str, AssignedCase]]:
    """Check the frozen sources and recover the exact native scene locations."""
    source = _verified_file(root, plan["original_csv"])
    original = _rows(source)
    registry = _verified_file(root, plan["registry_csv"])
    derived = _rows(registry)
    stripped_ids: set[str] = set()
    separators = ("|", "\0", "\r", "\n")
    for identifier, row in derived.items():
        case_id = identifier.strip()
        prompt = (row.get("Description") or "").strip()
        goal = (row.get("CriticGoal") or f"custom prompt {case_id}").strip()
        if (
            not case_id
            or case_id in stripped_ids
            or not prompt
            or (row.get("SceneScope") or "").strip().casefold()
            not in {"single_room", "multi_room"}
            or (row.get("Difficulty") or "").strip().casefold()
            not in {"easy", "medium", "hard"}
            or any(
                separator in value
                for value in (case_id, prompt, goal)
                for separator in separators
            )
        ):
            raise ValueError(f"{identifier!r}: invalid row in the native registry")
        stripped_ids.add(case_id)

    cases = plan["cases"]
    case_ids = [row["id"] for row in cases]
    if (
        not case_ids
        or not all(map(_safe_id, case_ids))
        or len(set(case_ids)) != len(case_ids)
        or not _safe_id(plan["dataset_namespace"])
        or len({row["family"] for row in cases}) != len(cases)
        or not all(_safe_id(row["family"]) for row in cases)
    ):
        raise ValueError("freeze one unique case per independent family")
    official = plan["dataset_namespace"] == "sceneeval500"
    cohort = {}
    if official:
        if (
            plan.get("protocol_id") != H1_PROTOCOL
            or source != root / SCENEEVAL_SOURCE
            or hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != SCENEEVAL_SHA256
        ):
            raise ValueError(
                "SceneEval500 requires the pinned official annotation source and H1 protocol"
            )
        manifest = _load(_verified_file(root, plan["cohort_manifest"]))
        phase = manifest.get("phase")
        if (
            manifest.get("schema_version") != "sceneexpert.scientific_cohort.v1"
            or manifest.get("protocol_id") != H1_PROTOCOL
            or manifest.get("dataset_namespace") != "sceneeval500"
            or manifest.get("official_source_sha256") != SCENEEVAL_SHA256
            or phase not in {"development", "confirmation"}
            or not isinstance(manifest.get("reviewer"), str)
            or not manifest["reviewer"].strip()
        ):
            raise ValueError("invalid frozen scientific cohort")
        cohort = {entry["id"]: entry for entry in manifest["cases"]}
        if len(cohort) != len(manifest["cases"]) or len(
            {entry["family"] for entry in cohort.values()}
        ) != len(cohort):
            raise ValueError("cohort repeats a case or independent family")
    elif (
        plan["dataset_namespace"] != "synthetic" or plan.get("protocol_id") is not None
    ):
        raise ValueError(
            "policy pairs require the reviewed SceneEval500 protocol or a synthetic draft"
        )
    indices = {identifier: index for index, identifier in enumerate(derived)}
    assigned: dict[str, AssignedCase] = {}
    for case in cases:
        identifier = case["id"]
        raw = original[identifier]
        row = derived[identifier]
        description = row.get("Description") or ""
        digest = hashlib.sha256(
            json.dumps(
                raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        if (
            digest != case["raw_row_sha256"]
            or any(row.get(k) != v for k, v in raw.items())
            or row.get("SceneScope") != "single_room"
            or row.get("Difficulty", "").casefold() not in {"medium", "hard"}
            or (row.get("is_house") or "").strip().casefold() in {"true", "yes", "1"}
            or not description
            or description != description.strip()
            or any(separator in description for separator in separators)
        ):
            raise ValueError(
                f"{identifier}: raw annotation or single-room scope changed"
            )
        if official:
            frozen = cohort.get(identifier, {})
            _validate_member(identifier, raw, digest, frozen, phase)
            if frozen["family"] != case["family"]:
                raise ValueError(f"{identifier}: assignment differs from frozen family")
        assigned[identifier] = AssignedCase(indices[identifier], description)
    return registry, assigned


def _read_plan(plan: dict[str, Any], root: Path) -> dict[str, Any]:
    dimension, left, right = _pair_arms(plan)
    start_mode = plan["start_mode"]
    timeout = plan["hard_limit_sec"]
    if type(timeout) is not int or not 1 <= timeout <= 4 * 3600:
        raise ValueError("one-arm hard limit must be within four hours")
    registry, assigned = _assigned_cases(plan, root)
    memory = _path(root, plan["memory_dir"])
    if memory.name != "ablation_4c":
        raise ValueError("memory_dir must designate the exact ablation_4c bank")
    from scenesmith.scene_expert.bank_admission import (
        certified_plan_bytes,
        verify_bank_bytes,
    )

    if plan["dataset_namespace"] != "sceneeval500":
        verify_bank_bytes(memory, plan["memory_sha256"])
    base = None
    checkpoint_fingerprints = {}
    if start_mode == "checkpoint":
        checkpoint = plan["checkpoint"]
        base = _path(root, checkpoint["root"])
        checkpoint_record = _verified_file(root, checkpoint["receipt"])
        if not base.is_dir() or not checkpoint_record.is_relative_to(base):
            raise ValueError("checkpoint receipt must be inside the reused base")
        saved = _load(checkpoint_record)
        if saved.get("schema_version") != "sceneexpert.policy_checkpoint.v1":
            raise ValueError("unsupported checkpoint receipt schema")
        for identifier, case in assigned.items():
            scene_dir = base / case.batch_id
            scene_dir = (
                scene_dir / "hydra" if (scene_dir / "hydra").is_dir() else scene_dir
            )
            actual = shared_base_scene_identity(
                scene_dir, scene_index=case.scene_index
            )["fingerprint"]
            if not actual or actual != saved["case_fingerprints"].get(identifier):
                raise ValueError(
                    f"{identifier}: reused scene differs from its frozen receipt"
                )
            checkpoint_fingerprints[identifier] = actual
    elif plan.get("checkpoint") is not None:
        raise ValueError("text-start plan includes a checkpoint")
    runtime = _load(_verified_file(root, plan["runtime_receipt"]))
    if (
        runtime.get("schema_version") != "sceneexpert.policy_runtime.v1"
        or runtime.get("base_model_verified") is not True
        or not is_sha256(runtime.get("base_model_sha256"))
        or runtime.get("renderer") != "private_mesa_eevee_1536_samples4"
        or type(runtime.get("fixed_seed")) is not int
        or runtime["fixed_seed"] != 42
        or not isinstance(runtime.get("base_model_alias"), str)
        or not runtime.get("base_model_alias")
        or not re.fullmatch(
            r"http://127\.0\.0\.1:[0-9]{1,5}/v1", runtime.get("base_endpoint") or ""
        )
    ):
        raise ValueError(
            "runtime receipt must bind the base model hash, endpoint, renderer, and seed"
        )
    if plan["contrast"] == "C-D":
        _verified_file(root, plan["promotion_config"])
        route = runtime.get("adapter_route") or {}
        if (
            route.get("verified_furniture_initial_only") is not True
            or not is_sha256(route.get("adapter_sha256"))
            or not re.fullmatch(
                r"http://127\.0\.0\.1:[0-9]{1,5}/v1", route.get("endpoint") or ""
            )
            or route.get("endpoint") == runtime["base_endpoint"]
        ):
            raise ValueError(
                "C-D requires loaded adapter identity and a verified furniture-initial-only route"
            )
    retrieval = plan.get("scene_rsi_retrieval", "on")
    if retrieval not in ("off", "on") or ("scene_rsi_retrieval" in plan and "scene_rsi_release" not in plan):
        raise ValueError("retrieval stratum requires an approved SceneRSI release")
    if "scene_rsi_release" in plan:
        from scenesmith.scene_expert.joint_release import validate_release
        validate_release(root, plan, runtime)
    source_refs = plan["source_files"]
    source_paths = {_verified_file(root, ref) for ref in source_refs}
    release_sources = {
        "scenesmith/scene_expert/joint_release.py",
        "configurations/experiment/scene_rsi_community.yaml",
    } if "scene_rsi_release" in plan else set()
    if not {root / path for path in {*_REQUIRED_SOURCES, *release_sources}} <= source_paths:
        raise ValueError(
            "plan does not bind the required launcher, control, and selector sources"
        )
    admission = None
    joint_tasks = {}
    if plan["dataset_namespace"] == "sceneeval500":
        cohort = _load(_verified_file(root, plan["cohort_manifest"]))
        if cohort.get("backbone_contract") != backbone_contract(runtime):
            raise ValueError("frozen cohort backbone differs from runtime")
        admission = certified_plan_bytes(root, plan, assigned)
    if "joint_action_policy" in plan:
        if "scene_rsi_release" not in plan:
            raise ValueError("joint policy requires a frozen community release")
        from scenesmith.scene_expert.joint_decision import SOURCES
        if not all(root / path in source_paths for path in SOURCES):
            raise ValueError("joint action policy lacks its implementation fingerprints")
        policy = plan["joint_action_policy"]
        if retrieval == "off" and policy["recall"]["arm"] != "off":
            raise ValueError("no-retrieval release cannot inject joint experience")
        if policy["recall"]["arm"] in {"verified", "erased"}:
            from scenesmith.scene_expert.replay_provenance import bound_json
            index = bound_json(root, policy["recall"]["bank"], "joint source index")
            roster = bound_json(root, index["cohort"], "joint source roster")
            held_rows = {m["raw_row_sha256"] for m in cohort["cases"]}
            held_ids = {str(m["id"]) for m in cohort["cases"]}
            held_families = {m["family"].casefold() for m in cohort["cases"]}
            for entry in index["entries"]:
                source = entry["task"]
                if (source not in roster["tasks"] or source["split"] != "train"
                    or source["family"].casefold() in held_families or source["raw_row_sha256"] in held_rows
                    or (source["namespace"] == plan["dataset_namespace"] and str(source["task_id"]) in held_ids)):
                    raise ValueError("joint memory source overlaps the evaluation roster")
        if policy["seconds"] > timeout:
            raise ValueError("joint action exceeds the allocated time")
        for member in cohort["cases"]:
            if member["id"] in assigned:
                prompt = assigned[member["id"]].prompt
                joint_tasks[hashlib.sha256(prompt.encode()).hexdigest()] = dict(
                    namespace=plan["dataset_namespace"], id=member["id"], split=member["split"],
                    row_sha256=member["raw_row_sha256"])
    return {
        "scene_rsi_release": plan.get("scene_rsi_release"),
        "scene_rsi_retrieval": retrieval,
        "joint_action_policy": plan.get("joint_action_policy"),
        "joint_tasks": joint_tasks,
        "bank_admission": admission,
        "pair_id": plan["pair_id"],
        "dimension": dimension,
        "arms": [left, right],
        "arm_order": plan["arm_order"],
        "checkpoint_fingerprints": checkpoint_fingerprints,
        "registry": registry,
        "case_ids": list(assigned),
        "assigned": assigned,
        "memory": memory,
        "base": base,
        "start_mode": start_mode,
        "runtime": runtime,
        "hard_limit_sec": timeout,
        **(
            {"adapter_intervention_scope": FURNITURE_INITIAL_SDK_SCOPE}
            if plan["contrast"] == "C-D"
            else {}
        ),
    }


def _arm_output(root: Path, pair_id: str, arm: str) -> Path:
    return _path(root, f"outputs/critic_probe/{pair_id}_{arm}")


def _selection_mode(arm: str) -> str:
    return (
        "coverage_exact"
        if arm in {"base", "adapter"}
        else SELECTION_ARMS.get(arm, "priority")
    )


def _command(
    root: Path, frozen: dict[str, Any], arm: str, plan_sha: str
) -> tuple[list[str], dict[str, str], Path]:
    pair_id = frozen["pair_id"]
    contract_dir = (
        root / "outputs" / "critic_probe" / f"{pair_id}_{plan_sha[:16]}_contract"
    )
    run_id = f"{pair_id}_{arm}"
    output = _arm_output(root, pair_id, arm)
    runtime = frozen["runtime"]
    selection = _selection_mode(arm)
    endpoint = (
        runtime["adapter_route"]["endpoint"]
        if arm == "adapter"
        else runtime["base_endpoint"]
    )
    cmd = [
        "bash",
        "scripts/run_parallel_critic_on.sh",
        "--prompt-csv",
        str(frozen["registry"]),
        "--scenes",
        ",".join(frozen["case_ids"]),
        "--parallelism",
        "1",
        "--output-root",
        str(output),
    ]
    env = {
        "PROJECT_ROOT": str(root),
        "PYTHON_BIN": os.environ.get("PYTHON_BIN", sys.executable),
        "RUN_ID": run_id,
        "OUTPUT_ROOT": str(output),
        "SCENEEXPERT_EXPERIMENT": "scene_rsi_community" if frozen.get("scene_rsi_release") else "ablation_5_qwen3_full",
        "SCENEEXPERT_GROUP_OUTPUT": "",
        "SCENEEXPERT_MEMORY_DIR": str(frozen["memory"].parent),
        "SCENEEXPERT_MEMORY_READ_ONLY": "true",
        "SCENEEXPERT_COMPONENT_MEMORY_WRITER_ENABLED": "false",
        "SCENEEXPERT_COMPONENT_SLOW_MEMORY_CAPTURE_ENABLED": "true",
        "SCENEEXPERT_INITIAL_PAIRS_DIR": "",
        "SCENEEXPERT_COMPONENT_FAST_MEMORY_RETRIEVAL_ENABLED": str(
            arm != "memory_off" and frozen.get("scene_rsi_retrieval") != "off"
        ).lower(),
        "SCENEEXPERT_RELEASE_RETRIEVAL": frozen.get("scene_rsi_retrieval", "on"),
        "SCENEEXPERT_MEMORY_SELECTION_MODE": selection,
        "SCENEEXPERT_EVAL_PAIR_ID": pair_id,
        "SCENEEXPERT_EVAL_ARM": arm,
        "SCENEEXPERT_EVAL_DIMENSION": frozen["dimension"],
        "SCENEEXPERT_ROUTING_CAPTURE_ROOT": str(output)
        if arm in {"base", "adapter"}
        else "",
        "SCENEEXPERT_EVAL_ARM_ORDER": "_".join(frozen["arm_order"]),
        "SCENEEXPERT_EVAL_START_MODE": frozen["start_mode"],
        "SCENEEXPERT_EVAL_REQUIRE_FROZEN_MEMORY": "true",
        "SCENEEXPERT_EVAL_COMPILED_INPUTS_DIR": str(contract_dir / "compiled_inputs"),
        "MODEL_NAME": runtime["base_model_alias"],
        "OPENAI_BASE_URL": endpoint,
        "PIPELINE_STOP_STAGE": "manipuland",
        "BRANCH_FROM_SHARED_BASE": str(frozen["base"] is not None).lower(),
        "GENERATE_SHARED_BASE": "false",
        "SHARED_BASE_ROOT": str(frozen["base"] or ""),
        "SHARED_BASE_STOP_STAGE": "floor_plan",
        "REPLAY_FROM_PATH": "",
        "SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE": "false",
        "SCENE_RETRY_ATTEMPTS": "0",
        "MAX_CASES": "0",
        "SCENE_BATCH_SIZE": "1",
        "CASE_FILTER": "",
        "INCLUDE_HOLDOUT_CASES": "false",
        "DIFFICULTY_SELECTION": "all",
        "CRITIC_PROBE_RENDER_FINAL_VIEWS": "true",
        "CRITIC_PROBE_SCRIPT_SNAPSHOT": "false",
        "CRITIC_PROBE_FINAL_VIEW_ENGINE": "eevee",
        "CRITIC_PROBE_FINAL_VIEW_RESOLUTION": "1536",
        "CRITIC_PROBE_FINAL_VIEW_SAMPLES": "4",
        "SCENEEVAL_AFTER_RUN": "false",
        "DRY_RUN": "false",
    }
    if frozen["bank_admission"] is not None:
        budget = json.loads(frozen["bank_admission"])["selection_contract"]["budget"]
        env.update({name: json.dumps(budget[key]) for key, name in BUDGET_ENV.items()})
        env["SCENEEXPERT_BANK_ADMISSION_PATH"] = str(output / "bank_admission.json")
        env["SCENEEXPERT_BANK_ADMISSION_SHA256"] = hashlib.sha256(
            frozen["bank_admission"]
        ).hexdigest()
    env["SCENEEXPERT_JOINT_DECISION"] = ""
    if frozen.get("joint_action_policy") is not None:
        from scenesmith.scene_expert.joint_decision import decision_environment
        env["SCENEEXPERT_JOINT_DECISION"] = decision_environment(
            root, output, plan_sha, frozen["joint_action_policy"], frozen["joint_tasks"])
    return cmd, env, output


def _launch_receipt(output: Path, plan_sha: str, arm: str) -> dict[str, Any]:
    start = _load(output / "policy_run_receipt.json")
    if (
        start.get("plan_sha256") != plan_sha
        or start.get("arm") != arm
        or not _safe_id(start.get("job_uid"))
        or not _safe_id(start.get("worker_uid"))
        or not is_sha256(start.get("allocation_receipt_sha256"))
    ):
        raise ValueError(
            f"{arm}: runtime receipt belongs to a different plan or allocation"
        )
    return start


def _terminal_receipt(output: Path, plan_sha: str, arm: str) -> dict[str, Any]:
    start = _launch_receipt(output, plan_sha, arm)
    path = output / "policy_exit.json"
    if not path.is_file():
        raise ValueError(f"{arm}: native terminal receipt is missing")
    terminal = _load(path)
    code = terminal.get("process_exit_code")
    if any(terminal.get(key) != value for key, value in start.items()) or (
        type(code) is not int
        and not (
            code is None
            and isinstance(terminal.get("startup_error"), str)
            and terminal["startup_error"].strip()
        )
    ):
        raise ValueError(f"{arm}: terminal receipt does not match the native launch")
    return terminal


def _write_terminal(
    output: Path,
    start: dict[str, Any],
    code: int | None,
    *,
    assigned: dict[str, AssignedCase],
    startup_error: str | None = None,
) -> None:
    metrics_path = output / "metrics" / "run_metrics.json"
    try:
        metrics_sha = _sha(metrics_path)
    except OSError:
        # Native termination and trustworthy metrics are independent facts.
        metrics_sha = None
    terminal = {
        **start,
        "process_exit_code": code,
        "run_metrics_sha256": metrics_sha,
        "case_artifact_sha256": {
            case_id: {
                name: _sha(path)
                for name, path in case.artifacts(output).items()
                if path.resolve().is_relative_to(output) and path.is_file()
            }
            for case_id, case in assigned.items()
        },
    }
    model_load = output / "native_model_load.json"
    if model_load.is_file() and not model_load.is_symlink():
        terminal["native_model_load_sha256"] = _sha(model_load)
    if startup_error is not None:
        terminal["startup_error"] = startup_error
    if start.get("dispatch_capture") is not None:
        terminal["application_artifact_sha256"] = {
            case_id: capture_files(
                output, case_id, case.artifacts(output)["status"].parent
            )
            for case_id, case in assigned.items()
        }
    # Publish after the child returns. A partial write cannot be used as
    # evidence of a finished arm or as permission to launch the second arm.
    temp = output / "policy_exit.json.tmp"
    temp.write_text(json.dumps(terminal), encoding="utf-8")
    temp.replace(output / "policy_exit.json")


def _verify_arm_metrics(
    run: dict[str, Any],
    *,
    plan: dict[str, Any],
    dimension: str,
    arm: str,
    assigned: dict[str, AssignedCase],
    terminal: dict[str, Any],
) -> None:
    pair_id = plan["pair_id"]
    contract = run.get("evaluation_contract") or {}
    if (
        run.get("run_id") != f"{pair_id}_{arm}"
        or type(run.get("process_exit_code")) is not int
        or run["process_exit_code"] != terminal["process_exit_code"]
        or any(
            contract.get(key) not in (None, [], [expected])
            for key, expected in (
                ("pair_ids", pair_id),
                ("arms", arm),
                ("controlled_dimensions", dimension),
            )
        )
    ):
        raise ValueError(
            f"{arm}: metrics identify a different run, planned contrast or exit"
        )
    seen: set[str] = set()
    for row in run["scenes"]:
        case_id = row.get("case_id")
        case = assigned.get(case_id)
        if (
            case is None
            or case_id in seen
            or type(row.get("scene_index")) is not int
            or row["scene_index"] != case.scene_index
            or row.get("batch_id") != case.batch_id
            or row.get("scene_id") != case.scene_id
            or row.get("prompt") != case.prompt
        ):
            raise ValueError(
                f"{arm}/{case_id}: metrics differ from the frozen case or native location"
            )
        seen.add(case_id)
        expected = {
            "evaluation_pair_id": pair_id,
            "evaluation_dimension": dimension,
            "evaluation_arm": arm,
            "evaluation_start_mode": plan["start_mode"],
        }
        # A scene may fail before reaching the hook. Its real assignment is
        # retained, but missing evidence will keep it out of a ready contrast.
        if any(row.get(key) for key in expected) and any(
            row.get(key) != value for key, value in expected.items()
        ):
            raise ValueError(
                f"{arm}/{case_id}: recorded evaluation scope differs from the plan"
            )
        if plan["start_mode"] == "checkpoint" and row.get("shared_base_fingerprint"):
            if (
                terminal.get("checkpoint_fingerprints", {}).get(case_id)
                != row["shared_base_fingerprint"]
            ):
                raise ValueError(
                    f"{arm}/{case_id}: original checkpoint differs from runtime"
                )
    if seen != assigned.keys():
        raise ValueError(f"{arm}: recorded assignment differs from the frozen plan")


_PRIMARY_CHECKS = (
    "five_native_stages",
    "canonical_house",
    "fixed_final_views",
    "required_inventory",
    "hard_geometry",
    "support_and_function",
    "front_access",
)

_NATIVE_STAGES = (
    "floor_plan",
    "furniture",
    "wall_mounted",
    "ceiling_mounted",
    "manipuland",
)
_COMPLETE = {"completed", "completed_with_quality_issues"}


@dataclass(frozen=True)
class NativeCase:
    complete: bool | None
    reason: str
    evidence: dict[str, str]
    conflict: bool = False


def _native_case(
    case: AssignedCase, row: dict, output: Path, digests: dict
) -> NativeCase:
    """Classify sealed native evidence before comparing the derived metric row."""
    artifacts = case.artifacts(output)
    evidence = {}
    sources = {}
    for name in ("status", "trace"):
        if name not in digests:
            continue
        path = artifacts[name].resolve()
        sources[artifacts[name].relative_to(output).as_posix()] = digests[name]
        try:
            if not path.is_relative_to(output):
                raise ValueError("native evidence escapes its arm")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != digests[name]:
                raise ValueError("native evidence digest changed")
            record = json.loads(content)
            expected_id = case.scene_index if name == "status" else case.scene_id
            if (
                not isinstance(record, dict)
                or type(record.get("scene_id")) is not type(expected_id)
                or record["scene_id"] != expected_id
                or record.get("prompt") != case.prompt
            ):
                return NativeCase(
                    None, f"native_{name}_assignment_conflict", sources, True
                )
            evidence[name] = record
        except (OSError, ValueError):
            return NativeCase(None, f"native_{name}_changed_or_invalid", sources, True)

    status = (evidence.get("status") or {}).get("status")
    trace = evidence.get("trace") or {}
    trace_status = trace.get("status")
    report = trace.get("final_report")
    stages = trace.get("stages", [])
    if (
        (report is not None and not isinstance(report, dict))
        or not isinstance(stages, list)
        or any(
            not isinstance(item, dict)
            or (
                item.get("execution_evidence") is not None
                and not isinstance(item["execution_evidence"], dict)
            )
            for item in stages
        )
    ):
        return NativeCase(None, "malformed_native_trace", sources, True)
    trace_generation = (report or {}).get("generation_status")
    if any(
        value is not None and not isinstance(value, str)
        for value in (
            status,
            trace_status,
            trace_generation,
            row.get("generation_status"),
            row.get("status"),
        )
    ):
        return NativeCase(None, "malformed_native_or_metric_status", sources, True)
    complete_trace = (
        trace_status == "completed"
        and trace_generation == "complete"
        and tuple(item.get("stage") for item in stages) == _NATIVE_STAGES
        and all(
            (item.get("execution_evidence") or {}).get("stage_agent_invoked") is True
            and item["execution_evidence"].get("stage_outcome")
            in {"passed", "quality_issue"}
            for item in stages
        )
    )
    failed_trace = trace_status == "failed" or (
        trace_status == "degraded_incomplete"
        and trace_generation in {"partial", "failed"}
    )
    if (
        status == "failed"
        and trace_generation == "complete"
        or status == "completed"
        and failed_trace
        or status in _COMPLETE
        and trace_status == "failed"
        or trace_status in {"failed", "degraded_incomplete"}
        and trace_generation == "complete"
        or complete_trace
        and status not in _COMPLETE | {None}
    ):
        return NativeCase(None, "native_status_trace_conflict", sources, True)
    if status and row.get("status") not in (None, "", status):
        return NativeCase(None, "native_status_conflicts_with_metrics", sources, True)
    if failed_trace and (
        row.get("status") == "completed"
        or trace_status == "failed"
        and row.get("status") in _COMPLETE
    ):
        return NativeCase(None, "native_failure_conflicts_with_metrics", sources, True)
    derived = row.get("generation_status")
    if derived not in (None, "", "unknown") and (
        trace_generation in {"complete", "partial", "failed"}
        and derived != trace_generation
        or status == "failed"
        and derived == "complete"
        or status == "completed"
        and derived in {"partial", "failed"}
        or failed_trace
        and derived == "complete"
    ):
        return NativeCase(
            None, "native_generation_conflicts_with_metrics", sources, True
        )
    if status == "failed" or failed_trace:
        return NativeCase(False, "native_generation_failed", sources)
    if status in _COMPLETE and complete_trace:
        return NativeCase(True, "native_five_stages_completed", sources)
    return NativeCase(None, "native_completion_unverified", sources)


def _reviewed_primary(
    root: Path,
    manifest: Path | None,
    plan_sha: str,
    plan: dict[str, Any],
    arms: tuple[str, str],
    assigned: dict[str, AssignedCase],
    native: dict[tuple[str, str], NativeCase],
    terminals: dict[str, dict],
    source_gaps: dict[str, str],
) -> dict:
    review = _load(manifest) if manifest is not None else {"cases": []}
    version = review.get("schema_version")
    if manifest is not None and (
        review.get("plan_sha256") != plan_sha
        or version not in {"sceneexpert.blinded_scene_review.v1", "sceneexpert.blinded_scene_review.v2"}
    ):
        raise ValueError("primary review must bind the frozen pair plan")
    blind_verified = version == "sceneexpert.blinded_scene_review.v2"
    if blind_verified:
        anonymous = _load(_verified_file(root, review["anonymous_review"]))
        unblind = _load(_verified_file(root, review["unblind_map"]))
        if (
            anonymous.get("schema_version") != "sceneexpert.anonymous_scene_review.v1"
            or unblind.get("schema_version") != "sceneexpert.scene_review_unblind.v1"
            or unblind.get("plan_sha256") != plan_sha
            or unblind.get("anonymous_sha256") != review["anonymous_review"]["sha256"]
            or not _safe_id(anonymous.get("reviewer"))
            or not _safe_id(unblind.get("reviewer"))
            or anonymous["reviewer"] == unblind["reviewer"]
        ):
            raise ValueError(
                "review requires distinct anonymous reviewer and unblinding receipts"
            )
        blinded_rows = {row["blind_id"]: row for row in anonymous["cases"]}
        mappings = {
            row["blind_id"]: (row["case_id"], row["arm"]) for row in unblind["cases"]
        }
        if (
            len(blinded_rows) != len(anonymous["cases"])
            or len(mappings) != len(unblind["cases"])
            or len(mappings) != len(set(mappings.values()))
            or blinded_rows.keys() != mappings.keys()
            or set(mappings.values())
            != {(row["case_id"], row["arm"]) for row in review["cases"]}
        ):
            raise ValueError("anonymous cases and unblinding assignments differ")
        for row in review["cases"]:
            original = blinded_rows.get(row["blind_id"], {})
            if (
                mappings.get(row["blind_id"]) != (row["case_id"], row["arm"])
                or original.get("checks") != row["checks"]
                or original.get("evidence_sha256")
                != sorted(ref["sha256"] for ref in row["evidence"])
                or row["reviewer"] != anonymous["reviewer"]
            ):
                raise ValueError(
                    "unblinded review differs from the signed anonymous record"
                )
    pairs = {
        key: False if fact.complete is False else None for key, fact in native.items()
    }
    seen = set()
    conflicts = [
        {
            "case_id": case_id,
            "arm": arm,
            "reason": fact.reason,
            "evidence": fact.evidence,
            "run_metrics_sha256": terminals[arm].get("run_metrics_sha256"),
        }
        for (case_id, arm), fact in native.items()
        if fact.conflict
    ]
    for item in review["cases"]:
        key = item["case_id"], item["arm"]
        if key in seen or key[0] not in assigned or key[1] not in arms:
            raise ValueError("primary review has duplicated or unassigned observations")
        seen.add(key)
        checks = item["checks"]
        if set(checks) != set(_PRIMARY_CHECKS) or any(
            value is not None and type(value) is not bool for value in checks.values()
        ):
            raise ValueError("primary review must use frozen checks and typed outcomes")
        output = _arm_output(root, plan["pair_id"], key[1])
        if (
            not isinstance(item.get("reviewer"), str)
            or not item["reviewer"].strip()
            or not item.get("evidence")
        ):
            raise ValueError(
                "each reviewed outcome must cite its reviewer and original evidence"
            )
        if key[1] not in terminals:
            continue
        case = assigned[key[0]]
        batch = output / "critic_on" / case.batch_id
        scene = batch / "hydra" / case.scene_id
        trace = batch / "hydra" / "traces" / f"trace_{case.scene_index:06d}.json"
        early_failure_log = batch.with_suffix(".log")
        evidence = {}
        for ref in item["evidence"]:
            path = _verified_file(output, ref)
            if not path.is_relative_to(scene) and path not in {
                trace,
                early_failure_log,
            }:
                raise ValueError(
                    f"{key[1]}/{key[0]}: review evidence is from another case"
                )
            evidence[path] = ref["sha256"]
        native_complete = native[key].complete
        if native_complete is False:
            if checks["five_native_stages"] is True:
                conflicts.append(
                    {
                        "case_id": key[0],
                        "arm": key[1],
                        "reason": "blind_completion_conflicts_with_native_failure",
                    }
                )
            continue
        if native[key].conflict:
            continue
        if native_complete is True and checks["five_native_stages"] is False:
            conflicts.append(
                {
                    "case_id": key[0],
                    "arm": key[1],
                    "reason": "blind_failure_conflicts_with_native_completion",
                }
            )
            continue
        blend = scene / "combined_house" / "house.blend"
        if (
            checks["canonical_house"] is True or checks["fixed_final_views"] is True
        ) and (blend not in evidence or blend.stat().st_size == 0):
            raise ValueError(
                f"{key[1]}/{key[0]}: review must cite its saved house.blend"
            )
        if checks["fixed_final_views"] is True:
            views = inspect_final_views(
                blend, output=scene, project_root=root, side="production_default_corner"
            )
            manifest_path = scene / "critic_final_views" / "render_manifest.json"
            if evidence.get(manifest_path) != views["manifest_sha256"] or any(
                evidence.get(Path(view["path"])) != view["sha256"]
                for view in views["final_views"]
            ):
                raise ValueError(
                    f"{key[1]}/{key[0]}: review must cite both checked views and their manifest"
                )
            if (
                terminals[key[1]]
                .get("case_artifact_sha256", {})
                .get(key[0], {})
                .get("render")
                != views["manifest_sha256"]
            ):
                raise ValueError(
                    "Final render manifest is not bound to native termination"
                )
        if (
            native_complete is True
            and checks["canonical_house"] is True
            and checks["fixed_final_views"] is True
        ):
            values = checks.values()
            pairs[key] = False if False in values else True if all(values) else None
    for arm in source_gaps:
        for case_id in assigned:
            if native[case_id, arm].complete is not False or native[case_id, arm].conflict:
                pairs[case_id, arm] = None
    result = summarize_binary(
        [
            (pairs.get((case["id"], arms[0])), pairs.get((case["id"], arms[1])))
            for case in plan["cases"]
        ]
    )
    return {
        **result,
        "conflicts": conflicts,
        "by_arm": {
            arm: {
                "passed": sum(pairs[case_id, arm] is True for case_id in assigned),
                "failed": sum(pairs[case_id, arm] is False for case_id in assigned),
                "unknown": sum(pairs[case_id, arm] is None for case_id in assigned),
            }
            for arm in arms
        },
        "blind_identity_verified": blind_verified,
        "case_outcomes": {
            case_id: {
                arm: {
                    "passed": pairs.get((case_id, arm)),
                    "native_complete": native[case_id, arm].complete,
                    "intervention_evidence_gap": source_gaps.get(arm),
                    "native_reason": native[case_id, arm].reason,
                    "native_evidence": native[case_id, arm].evidence,
                }
                for arm in arms
            }
            for case_id in assigned
        },
    }


@dataclass(frozen=True)
class InspectedPair:
    contrast: str
    runs: dict[str, dict]
    report: dict


def _inspect_bank_receipt(
    output: Path, launch: dict, plan: dict, expected: bytes | None
) -> tuple[str, bool]:
    """Tie the retained arm file to the launch and independently rebuilt plan."""
    actual = (output / "bank_admission.json").read_bytes()
    digest = hashlib.sha256(actual).hexdigest()
    arm = launch["arm"]
    if digest != launch.get("bank_admission_sha256"):
        raise ValueError(f"{arm}: bank admission differs from launch receipt")
    receipt = json.loads(actual)
    if any(
        receipt.get(k) != plan[k]
        for k in ("pair_id", "source_roster", "source_authorization", "memory_sha256")
    ):
        raise ValueError(f"{arm}: bank admission differs from frozen plan")
    schema = receipt.get("schema_version")
    historical = schema in {
        "sceneexpert.online_bank_admission.v1",
        "sceneexpert.online_bank_admission.v2",
    }
    if not historical and schema != ADMISSION_SCHEMA:
        raise ValueError(f"{arm}: unknown bank admission schema")
    if not historical and (
        receipt.get("cohort_sha256") != plan["cohort_manifest"]["sha256"]
        or receipt.get("selection_contract") != selection_contract(plan)
    ):
        raise ValueError(f"{arm}: admission does not match cohort selection contract")
    if expected is not None:
        if actual != expected:
            raise ValueError(
                f"{arm}: bank admission differs from recomputed TRAIN evidence"
            )
    return digest, historical


def inspect_policy_pair(
    root: Path, plan_path: Path, review: Path | None
) -> InspectedPair:
    """Read and verify the same native evidence for inspection and promotion."""
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if not isinstance(plan, dict):
        raise ValueError("pair plan must be a JSON object")
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    dimension, left, right = _pair_arms(plan)
    _, assigned = _assigned_cases(plan, root)
    runtime = _load(_verified_file(root, plan["runtime_receipt"]))
    runs = {}
    terminals = {}
    launches = {}
    native = {}
    route_errors = {}
    evidence_gaps = {}
    source_gaps = {}
    receipt_digests = {}
    expected_bank = None
    has_contract = "source_roster" in plan or "source_authorization" in plan
    if has_contract:
        from scenesmith.scene_expert.bank_admission import certified_plan_bytes

        if not plan.get("source_roster") or not plan.get("source_authorization"):
            raise ValueError("incomplete pair plan source contract")
        cohort = _load(_verified_file(root, plan["cohort_manifest"]))
        if "backbone_contract" not in cohort:
            source_gaps.update(dict.fromkeys((left, right), "historical_backbone_unavailable"))
        elif cohort["backbone_contract"] != backbone_contract(runtime):
            raise ValueError("runtime differs from the frozen cohort backbone")
        if "selection_contract" in cohort:
            checked_contract(plan, cohort)
            try:
                expected_bank = certified_plan_bytes(root, plan, assigned)
            except FileNotFoundError:
                source_gaps.update(
                    dict.fromkeys((left, right), "source_original_missing")
                )
        else:
            source_gaps.update(
                dict.fromkeys((left, right), "historical_cohort_contract_unavailable")
            )
    elif plan["dataset_namespace"] == "sceneeval500":
        source_gaps.update(
            dict.fromkeys((left, right), "historical_source_contract_unavailable")
        )
    for arm in (left, right):
        output = _arm_output(root, plan["pair_id"], arm)
        if has_contract and not (output / "bank_admission.json").is_file():
            source_gaps[arm] = "bank_admission_missing"
        terminal_path = output / "policy_exit.json"
        if not terminal_path.is_file():
            evidence_gaps[arm] = "native_terminal_receipt_missing"
            if not (output / "policy_run_receipt.json").is_file():
                continue
            launch = _launch_receipt(output, plan_sha, arm)
        else:
            launch = _terminal_receipt(output, plan_sha, arm)
        if plan["dataset_namespace"] == "sceneeval500" and (
            launch.get("cohort_sha256") != plan["cohort_manifest"]["sha256"]
            or not is_sha256(launch.get("approval_sha256"))
        ):
            raise ValueError(
                f"{arm}: native launch did not bind the official cohort approval"
            )
        if (
            not is_sha256(runtime.get("base_model_sha256"))
            or launch.get("base_model_sha256") != runtime["base_model_sha256"]
            or launch.get("adapter_sha256")
            != (runtime.get("adapter_route") or {}).get("adapter_sha256")
        ):
            raise ValueError(
                f"{arm}: native launch model identities differ from the frozen runtime"
            )
        if has_contract and (output / "bank_admission.json").is_file():
            digest, historical = _inspect_bank_receipt(
                output, launch, plan, expected_bank
            )
            receipt_digests[arm] = digest
            if historical:
                source_gaps[arm] = "historical_cohort_contract_unavailable"
            elif terminal_path.is_file():
                for case_id, case in assigned.items():
                    obs = worker_observation_path(output, case.prompt)
                    sealed = (
                        launch.get("case_artifact_sha256", {})
                        .get(case_id, {})
                        .get("selector")
                    )
                    if obs.is_symlink():
                        raise ValueError(f"{arm}: unexpected Worker selector path")
                    if not obs.exists():
                        source_gaps.setdefault(arm, "worker_selector_missing")
                        continue
                    actual = obs.read_bytes()
                    expected = worker_observation(
                        digest, case.prompt, arm, _selection_mode(arm), plan["budget"]
                    )
                    if (
                        hashlib.sha256(actual).hexdigest() != sealed
                        or actual != expected
                    ):
                        raise ValueError(
                            f"{arm}: Worker selector differs from frozen plan or terminal"
                        )

        launches[arm] = {key: launch[key] for key in ("job_uid", "worker_uid")}
        if arm in evidence_gaps:
            continue
        terminal = launch
        terminals[arm] = terminal
        metrics_path = output / "metrics" / "run_metrics.json"
        if (
            not is_sha256(terminal.get("run_metrics_sha256"))
            or not metrics_path.is_file()
        ):
            evidence_gaps[arm] = "bound_run_metrics_missing"
            for case_id, case in assigned.items():
                native[case_id, arm] = _native_case(
                    case,
                    {},
                    output,
                    terminal.get("case_artifact_sha256", {}).get(case_id, {}),
                )
            continue
        metrics_bytes = metrics_path.read_bytes()
        if terminal["run_metrics_sha256"] != hashlib.sha256(metrics_bytes).hexdigest():
            raise ValueError(f"{arm}: run metrics differ from the terminal receipt")
        run = json.loads(metrics_bytes)
        if not isinstance(run, dict):
            raise ValueError(f"{arm}: run metrics must be a JSON object")
        _verify_arm_metrics(
            run,
            plan=plan,
            dimension=dimension,
            arm=arm,
            assigned=assigned,
            terminal=terminal,
        )
        if has_contract and plan["contrast"] != "C-D":
            models = (run.get("experiment_identity") or {}).get("models")
            if models and models != [runtime["base_model_alias"]]:
                raise ValueError(f"{arm}: observed model differs from frozen service alias")
            load_path = output / "native_model_load.json"
            if not models or not terminal.get("native_model_load_sha256") or not load_path.is_file():
                source_gaps.setdefault(arm, "native_model_identity_missing")
            else:
                binding = {key: terminal[key] for key in ("job_uid", "worker_uid", "plan_sha256", "arm")}
                expected = dict(binding, **backbone_contract(runtime), loaded=True,
                                schema_version="sceneexpert.native_model_load.v1")
                receipt = _load(load_path)
                if (load_path.is_symlink() or _sha(load_path) != terminal["native_model_load_sha256"]
                        or any(receipt.get(k) != v for k, v in expected.items())):
                    raise ValueError(f"{arm}: actual model load conflicts with frozen allocation")
        run.pop("routing_plan_sha256", None)
        for row in run["scenes"]:
            row.pop("model_routing", None)
            case_id = row["case_id"]
            native[case_id, arm] = _native_case(
                assigned[case_id],
                row,
                output,
                terminal.get("case_artifact_sha256", {}).get(case_id, {}),
            )
        if plan["contrast"] == "C-D":
            try:
                attach_routing_review(
                    output,
                    metrics_path,
                    run,
                    terminal=terminal,
                    scene_directories={
                        case_id: case.artifacts(output)["status"].parent
                        for case_id, case in assigned.items()
                    },
                    native_outcomes={
                        case_id: native[case_id, arm].complete for case_id in assigned
                    },
                )
            except (KeyError, TypeError, ValueError, OSError) as exc:
                route_errors[arm] = str(exc)
        runs[arm] = run
    for arm, reason in evidence_gaps.items():
        runs[arm] = {}
        for case_id in assigned:
            native.setdefault((case_id, arm), NativeCase(None, reason, {}))
    if len(launches) == 2 and any(
        launches[left][key] == launches[right][key]
        for key in ("job_uid", "worker_uid")
    ):
        raise ValueError("paired arms must have distinct job and worker UIDs")
    report = compare_run_metrics(runs[left], runs[right], adapter_retrieval=plan.get("scene_rsi_retrieval", "on") == "on")
    report["plan_sha256"] = plan_sha
    if plan["contrast"] == "C-D":
        report["adapter_intervention_scope"] = FURNITURE_INITIAL_SDK_SCOPE
        report["promotion_config_sha256"] = _sha(
            _verified_file(root, plan["promotion_config"])
        )
    report["route_errors"] = route_errors
    if plan["contrast"] == "C-D":
        report["application_dispatch"] = {
            arm: run.get("application_dispatch", {}) for arm, run in runs.items()
        }
    if len(set(receipt_digests.values())) > 1:
        raise ValueError("paired arms have different bank admissions")
    if source_gaps:
        report["outcome_comparison_ready"] = False
    report["bank_admission"] = {
        "sha256_by_arm": receipt_digests,
        "gaps": source_gaps,
        "status": (
            "incomplete"
            if source_gaps
            else "verified" if has_contract else "legacy_unverified"
        ),
    }
    report["native_evidence_gaps"] = {**source_gaps, **evidence_gaps}
    report["native_launch_receipts"] = launches
    report["native_conflicts"] = [
        {
            "case_id": case_id,
            "arm": arm,
            "reason": fact.reason,
            "evidence": fact.evidence,
        }
        for (case_id, arm), fact in native.items()
        if fact.conflict
    ]
    report["native_arm_receipts"] = {
        arm: {
            key: terminal[key]
            for key in (
                "job_uid",
                "worker_uid",
                "process_exit_code",
                "run_metrics_sha256",
            )
        }
        for arm, terminal in terminals.items()
    }
    reviewed = _reviewed_primary(
        root,
        review,
        plan_sha,
        plan,
        (left, right),
        assigned,
        native,
        terminals,
        source_gaps,
    )
    reviewed["inference_ready"] = (
        report["outcome_comparison_ready"]
        and not route_errors
        and reviewed["unknown_pairs"] == 0
        and not reviewed["conflicts"]
        and reviewed["blind_identity_verified"]
        and plan["dataset_namespace"] == "sceneeval500"
    )
    if not reviewed["inference_ready"]:
        reviewed["conservative_95pct_risk_difference_interval"] = None
        reviewed["exact_mcnemar_two_sided_p"] = None
    report["reviewed_primary"] = reviewed
    return InspectedPair(plan["contrast"], runs, report)


def replay_coverage(path: Path) -> dict[str, Any]:
    """Recompute both policy choices from a recorded decision, without a model."""
    policy = _load(path)
    audit = policy["coverage"]
    schema = audit["schema_version"]
    if (
        schema
        not in {
            "sceneexpert.decision_coverage.v1",
            PREVIOUS_COVERAGE_SCHEMA,
            LAYOUT_COVERAGE_SCHEMA,
            COVERAGE_SCHEMA,
        }
        or audit["pool_exceeds_bound"]
    ):
        raise ValueError(
            "coverage audit is unavailable or exceeds the frozen pool size"
        )
    candidates = [
        CoverCandidate(
            key=tuple(row["key"]),
            covers=frozenset(row["covers"]),
            cost=row["cost"],
            rank=row["rank"],
            payload_key=row["payload_sha256"],
            excludes=frozenset(tuple(key) for key in row.get("excludes", [])),
        )
        for row in audit["pool"]
    ]
    limits = {
        kind: policy[field]
        for kind, field in (
            ("success", "max_success_cases"),
            ("failure", "max_failure_cases"),
            ("skill", "max_skills"),
        )
    }
    results = {}
    for mode in ("coverage_greedy", "coverage_exact"):
        picks, objective = choose_cover(
            candidates,
            audit["weights"],
            mode=mode,
            limits=limits,
            max_records=policy["max_total_records"],
            max_chars=policy["max_total_chars"],
        )
        results[mode] = {
            "selected": [list(x.key) for x in picks],
            "objective": objective,
        }
    recorded = {"selected": audit["selected"], "objective": audit["objective"]}
    if results.get(policy["mode"]) != recorded:
        raise ValueError("coverage replay differs from the original decision")
    historical_columns = {
        PREVIOUS_COVERAGE_SCHEMA: ("legacy",),
        LAYOUT_COVERAGE_SCHEMA: ("legacy", "previous"),
        COVERAGE_SCHEMA: ("legacy", "previous", "layout"),
    }
    for edition in historical_columns.get(schema, ()):
        legacy_candidates = [
            replace(item, covers=frozenset(row[f"{edition}_covers"]))
            for item, row in zip(candidates, audit["pool"], strict=True)
        ]
        historical = results[f"{edition}_on_same_pool"] = {}
        for mode in ("coverage_greedy", "coverage_exact"):
            picks, objective = choose_cover(
                legacy_candidates,
                audit["weights"],
                mode=mode,
                limits=limits,
                max_records=policy["max_total_records"],
                max_chars=policy["max_total_chars"],
            )
            historical[mode] = {
                "selected": [list(item.key) for item in picks],
                "objective": objective,
            }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--replay", type=Path, metavar="SELECTION_POLICY_JSON")
    actions.add_argument("--replay-decision", type=Path, metavar="FROZEN_DECISION_JSON")
    actions.add_argument(
        "--replay-development-batch", type=Path, metavar="FROZEN_BATCH_JSON"
    )
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--inspect", action="store_true")
    actions.add_argument("--inspect-batch", type=Path, metavar="FROZEN_PAIR_BATCH_JSON")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--allocation-receipt", type=Path)
    parser.add_argument("--blinded-review", type=Path)
    parser.add_argument("--action-review", type=Path)
    parser.add_argument("--arm")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    try:
        if args.replay:
            print(
                json.dumps(replay_coverage(args.replay), ensure_ascii=False, indent=2)
            )
            return 0
        if args.replay_decision:
            from scenesmith.scene_expert.decision_replay import replay_decision

            print(
                json.dumps(
                    replay_decision(root, args.replay_decision),
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0
        if args.replay_development_batch:
            from scenesmith.scene_expert.decision_batch import replay_development_batch

            report = replay_development_batch(
                root, args.replay_development_batch, args.action_review
            )
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            return 0 if report["comparisons"]["C>B"]["opportunity_gate_met"] else 3
        if args.inspect_batch:
            from scenesmith.scene_expert.group_trial import BATCH, batch
            if _load(args.inspect_batch).get("schema_version") == BATCH:
                report = batch(root, args.inspect_batch)
                print(json.dumps(report, ensure_ascii=False, allow_nan=False))
                return 0 if report["ready"] else 3
            from scenesmith.scene_expert.policy_batch import inspect_policy_batch

            report = inspect_policy_batch(root, args.inspect_batch)
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            return 0 if report["inference_ready"] else 3
        if args.plan is None:
            raise ValueError("--plan is required")
        raw_plan = args.plan.read_bytes()
        plan = json.loads(raw_plan)
        if not isinstance(plan, dict):
            raise ValueError("pair plan must be a JSON object")
        plan_sha = hashlib.sha256(raw_plan).hexdigest()
        if plan.get("schema_version") in {"sceneexpert.natural_train_visit.v1", "scenersi.q4.paired_development.v1"}:
            from scenesmith.scene_expert.natural_visit import dispatch as visit
            return visit(root, args, plan, plan_sha)
        if plan.get("schema_version") == "sceneexpert.group_trial.v1":
            from scenesmith.scene_expert.group_trial import dispatch
            return dispatch(root, args, plan, plan_sha)
        if args.inspect:
            inspected = inspect_policy_pair(root, args.plan, args.blinded_review)
            report = inspected.report
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            ready = report["outcome_comparison_ready"]
            ready = (
                ready and not report["native_conflicts"] and not report["route_errors"]
            )
            if args.blinded_review is not None:
                ready = ready and report["reviewed_primary"]["inference_ready"]
            return 0 if ready else 3
        frozen = _read_plan(plan, root)
        if args.dry_run:
            specifications = []
            for arm in plan["arm_order"]:
                cmd, env, _ = _command(root, frozen, arm, plan_sha)
                specifications.append(
                    {"arm": arm, "command": shlex.join(cmd), "controls": env}
                )
            print(
                json.dumps(
                    {
                        "plan_sha256": plan_sha,
                        "scope": (
                            "reviewed_cohort"
                            if plan["dataset_namespace"] == "sceneeval500"
                            else "synthetic_draft"
                        ),
                        "runs": specifications,
                        **(
                            {"adapter_intervention_scope": frozen["adapter_intervention_scope"]}
                            if "adapter_intervention_scope" in frozen
                            else {}
                        ),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        if plan["dataset_namespace"] != "sceneeval500":
            raise ValueError(
                "synthetic draft is limited to dry-run and offline diagnosis"
            )
        if (
            args.approval is None
            or args.allocation_receipt is None
            or args.arm not in frozen["arms"]
        ):
            raise ValueError(
                "--run requires a PI approval receipt, ACP allocation receipt, and one assigned arm"
            )
        approval = _load(args.approval)
        authorized_arms = approval.get("authorized_arms")
        if (
            approval.get("approved") is not True
            or approval.get("plan_sha256") != plan_sha
            or approval.get("scope") != "one_policy_pair_arm_per_acp_job"
            or not isinstance(authorized_arms, list)
            or args.arm not in authorized_arms
        ):
            raise ValueError(
                "approval receipt does not authorize this exact plan and arm"
            )
        allocation = _load(args.allocation_receipt)
        if (
            allocation.get("plan_sha256") != plan_sha
            or allocation.get("arm") != args.arm
            or not _safe_id(allocation.get("job_uid"))
            or not _safe_id(allocation.get("worker_uid"))
            or any(
                type(allocation.get(key)) is not int or allocation[key] != expected
                for key, expected in (
                    ("gpu_count", 1),
                    ("replicas", 1),
                    ("restarts", 0),
                )
            )
            or type(allocation.get("hard_limit_sec")) is not int
            or not 0 < allocation["hard_limit_sec"] <= frozen["hard_limit_sec"]
        ):
            raise ValueError(
                "ACP allocation receipt conflicts with the plan or resource bound"
            )
        first_arm = frozen["arm_order"][0]
        if args.arm != first_arm:
            predecessor = _arm_output(root, frozen["pair_id"], first_arm)
            if not (predecessor / "policy_exit.json").is_file():
                raise ValueError(
                    f"{args.arm}: wait for {first_arm}'s native terminal receipt"
                )
            previous = _terminal_receipt(predecessor, plan_sha, first_arm)
            if any(
                previous[key] == allocation[key] for key in ("job_uid", "worker_uid")
            ):
                raise ValueError("second arm must use a distinct job and worker UID")
        cmd, env, output = _command(root, frozen, args.arm, plan_sha)
        if "scene_rsi_release" in plan:
            from scenesmith.scene_expert.joint_release import validate_release
            validate_release(root, plan, frozen["runtime"], live=True)
        output.mkdir(parents=True, exist_ok=False)
        Path(env["SCENEEXPERT_BANK_ADMISSION_PATH"]).write_bytes(
            frozen["bank_admission"]
        )
        receipt = {
            "bank_admission_sha256": env["SCENEEXPERT_BANK_ADMISSION_SHA256"],
            "plan_sha256": plan_sha,
            "arm": args.arm,
            "allocation_receipt_sha256": _sha(args.allocation_receipt),
            "approval_sha256": _sha(args.approval),
            "cohort_sha256": plan["cohort_manifest"]["sha256"],
            "job_uid": allocation["job_uid"],
            "worker_uid": allocation["worker_uid"],
            "base_model_sha256": frozen["runtime"].get("base_model_sha256"),
            "checkpoint_fingerprints": frozen["checkpoint_fingerprints"],
            "adapter_sha256": (frozen["runtime"].get("adapter_route") or {}).get(
                "adapter_sha256"
            ),
        }
        if args.arm in {"base", "adapter"}:
            receipt["dispatch_capture"] = frozen_dispatch_capture(frozen["assigned"])
        (output / "policy_run_receipt.json").write_text(
            json.dumps(receipt), encoding="utf-8"
        )
        # The ACP job owns the hard wall clock, including descendants started
        # in independent sessions by the native probe. No retries here.
        try:
            process = subprocess.run(
                cmd, cwd=root, env={**os.environ, **env}, check=False
            )
        except OSError as exc:
            _write_terminal(
                output,
                receipt,
                None,
                assigned=frozen["assigned"],
                startup_error=str(exc),
            )
            raise
        _write_terminal(
            output, receipt, process.returncode, assigned=frozen["assigned"]
        )
        return process.returncode
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"policy pair: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
