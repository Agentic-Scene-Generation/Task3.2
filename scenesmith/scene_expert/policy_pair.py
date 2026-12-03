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

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scenesmith.scene_expert.experiment_identity import (
    EVALUATION_PAIRS,
    SELECTION_ARMS,
    shared_base_scene_identity,
)
from scenesmith.scene_expert.memory.coverage import CoverCandidate, choose_cover
from scenesmith.scene_expert.model_routing import attach_routing_review, is_sha256
from scenesmith.scene_expert.native_completion import inspect_final_views
from scenesmith.scene_expert.paired_metrics import compare_run_metrics
from scenesmith.scene_expert.paired_inference import summarize_binary

SCHEMA = "sceneexpert.policy_pair.v1"
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
_MEMORY_FILES = (
    "manifest.json",
    "success_cases.jsonl",
    "failure_cases.jsonl",
    "skills.jsonl",
    "events.jsonl",
)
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
    "scenesmith/scene_expert/run_metrics.py",
    "scenesmith/scene_expert/memory/adaptation.py",
    "scenesmith/scene_expert/memory/coverage.py",
    "scenesmith/scene_expert/memory/selection_policy.py",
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
    return isinstance(value, str) and _SAFE_ID.fullmatch(value) is not None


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


def _assigned_cases(
    plan: dict[str, Any], root: Path
) -> tuple[Path, dict[str, AssignedCase]]:
    """Check the frozen sources and recover the exact native scene locations."""
    original = _rows(_verified_file(root, plan["original_csv"]))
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
    for name in _MEMORY_FILES:
        _verified_file(
            root,
            {
                "path": (memory / name).relative_to(root).as_posix(),
                "sha256": plan["memory_sha256"][name],
            },
        )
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
    source_refs = plan["source_files"]
    source_paths = {_verified_file(root, ref) for ref in source_refs}
    if not {root / path for path in _REQUIRED_SOURCES} <= source_paths:
        raise ValueError(
            "plan does not bind the required launcher, control, and selector sources"
        )
    return {
        "pair_id": plan["pair_id"],
        "dimension": dimension,
        "arms": [left, right],
        "arm_order": plan["arm_order"],
        "checkpoint_fingerprints": checkpoint_fingerprints,
        "registry": registry,
        "case_ids": list(assigned),
        "memory": memory,
        "base": base,
        "start_mode": start_mode,
        "runtime": runtime,
        "hard_limit_sec": timeout,
    }


def _arm_output(root: Path, pair_id: str, arm: str) -> Path:
    return _path(root, f"outputs/critic_probe/{pair_id}_{arm}")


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
    selection = (
        "coverage_exact"
        if arm in {"base", "adapter"}
        else SELECTION_ARMS.get(arm, "priority")
    )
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
        "SCENEEXPERT_EXPERIMENT": "ablation_5_qwen3_full",
        "SCENEEXPERT_MEMORY_DIR": str(frozen["memory"].parent),
        "SCENEEXPERT_MEMORY_READ_ONLY": "true",
        "SCENEEXPERT_COMPONENT_MEMORY_WRITER_ENABLED": "false",
        "SCENEEXPERT_COMPONENT_SLOW_MEMORY_CAPTURE_ENABLED": "true",
        "SCENEEXPERT_INITIAL_PAIRS_DIR": "",
        "SCENEEXPERT_COMPONENT_FAST_MEMORY_RETRIEVAL_ENABLED": str(
            arm != "memory_off"
        ).lower(),
        "SCENEEXPERT_MEMORY_SELECTION_MODE": selection,
        "SCENEEXPERT_EVAL_PAIR_ID": pair_id,
        "SCENEEXPERT_EVAL_ARM": arm,
        "SCENEEXPERT_EVAL_DIMENSION": frozen["dimension"],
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
    return cmd, env, output


def _terminal_receipt(output: Path, plan_sha: str, arm: str) -> dict[str, Any]:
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
    }
    if startup_error is not None:
        terminal["startup_error"] = startup_error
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


def _reviewed_primary(
    root: Path,
    manifest: Path,
    plan_sha: str,
    plan: dict[str, Any],
    arms: tuple[str, str],
    assigned: dict[str, AssignedCase],
) -> dict:
    review = _load(manifest)
    if (
        review.get("plan_sha256") != plan_sha
        or review.get("schema_version") != "sceneexpert.blinded_scene_review.v1"
    ):
        raise ValueError("primary review must bind the frozen pair plan")
    pairs = {}
    for item in review["cases"]:
        key = item["case_id"], item["arm"]
        if key in pairs or key[0] not in assigned or key[1] not in arms:
            raise ValueError("primary review has duplicated or unassigned observations")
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
        blend = scene / "combined_house" / "house.blend"
        if checks["canonical_house"] is True or checks["fixed_final_views"] is True:
            if blend not in evidence or blend.stat().st_size == 0:
                raise ValueError(
                    f"{key[1]}/{key[0]}: review must cite its saved house.blend"
                )
        if checks["fixed_final_views"] is True:
            views = inspect_final_views(blend, output=scene, project_root=root)
            manifest_path = scene / "critic_final_views" / "render_manifest.json"
            if evidence.get(manifest_path) != views["manifest_sha256"] or any(
                evidence.get(Path(view["path"])) != view["sha256"]
                for view in views["final_views"]
            ):
                raise ValueError(
                    f"{key[1]}/{key[0]}: review must cite both checked views and their manifest"
                )
        values = checks.values()
        pairs[key] = False if False in values else None if None in values else True
    return summarize_binary(
        [
            (pairs.get((case["id"], arms[0])), pairs.get((case["id"], arms[1])))
            for case in plan["cases"]
        ]
    )


def replay_coverage(path: Path) -> dict[str, Any]:
    """Recompute both policy choices from a recorded decision, without a model."""
    policy = _load(path)
    audit = policy["coverage"]
    if (
        audit["schema_version"] != "sceneexpert.decision_coverage.v1"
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
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--replay", type=Path, metavar="SELECTION_POLICY_JSON")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--inspect", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--allocation-receipt", type=Path)
    parser.add_argument("--blinded-review", type=Path)
    parser.add_argument("--arm")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    try:
        if args.replay:
            print(
                json.dumps(replay_coverage(args.replay), ensure_ascii=False, indent=2)
            )
            return 0
        if args.plan is None:
            raise ValueError("--plan is required")
        raw_plan = args.plan.read_bytes()
        plan = json.loads(raw_plan)
        if not isinstance(plan, dict):
            raise ValueError("pair plan must be a JSON object")
        plan_sha = hashlib.sha256(raw_plan).hexdigest()
        if args.inspect:
            dimension, left, right = _pair_arms(plan)
            _, assigned = _assigned_cases(plan, root)
            metrics = []
            receipts = {}
            for arm in (left, right):
                output = _arm_output(root, plan["pair_id"], arm)
                terminal = _terminal_receipt(output, plan_sha, arm)
                metrics_path = output / "metrics" / "run_metrics.json"
                if not is_sha256(terminal.get("run_metrics_sha256")):
                    raise ValueError(f"{arm}: native exit has no bound run metrics")
                metrics_bytes = metrics_path.read_bytes()
                if (
                    terminal.get("run_metrics_sha256")
                    != hashlib.sha256(metrics_bytes).hexdigest()
                ):
                    raise ValueError(
                        f"{arm}: run metrics differ from the terminal receipt"
                    )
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
                if plan["contrast"] == "C-D":
                    attach_routing_review(output, metrics_path, run)
                metrics.append(run)
                receipts[arm] = {
                    key: terminal[key]
                    for key in (
                        "job_uid",
                        "worker_uid",
                        "process_exit_code",
                        "run_metrics_sha256",
                    )
                }
            if any(
                receipts[left][key] == receipts[right][key]
                for key in ("job_uid", "worker_uid")
            ):
                raise ValueError("paired arms must have distinct job and worker UIDs")
            report = compare_run_metrics(*metrics)
            report["plan_sha256"] = plan_sha
            report["native_arm_receipts"] = receipts
            if args.blinded_review is not None:
                reviewed = _reviewed_primary(
                    root, args.blinded_review, plan_sha, plan, (left, right), assigned
                )
                # Retain reviewed failures and unknowns for all plan assignments,
                # even when early failure left no trace to establish comparability.
                reviewed["inference_ready"] = (
                    report["outcome_comparison_ready"]
                    and reviewed["unknown_pairs"] == 0
                )
                if not reviewed["inference_ready"]:
                    reviewed["conservative_95pct_risk_difference_interval"] = None
                    reviewed["exact_mcnemar_two_sided_p"] = None
                report["reviewed_primary"] = reviewed
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            return 0 if report["outcome_comparison_ready"] else 3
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
                    {"plan_sha256": plan_sha, "runs": specifications},
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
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
        output.mkdir(parents=True, exist_ok=False)
        receipt = {
            "plan_sha256": plan_sha,
            "arm": args.arm,
            "allocation_receipt_sha256": _sha(args.allocation_receipt),
            "job_uid": allocation["job_uid"],
            "worker_uid": allocation["worker_uid"],
            "base_model_sha256": frozen["runtime"].get("base_model_sha256"),
            "checkpoint_fingerprints": frozen["checkpoint_fingerprints"],
            "adapter_sha256": (frozen["runtime"].get("adapter_route") or {}).get(
                "adapter_sha256"
            ),
        }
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
            _write_terminal(output, receipt, None, startup_error=str(exc))
            raise
        _write_terminal(output, receipt, process.returncode)
        return process.returncode
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"policy pair: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
