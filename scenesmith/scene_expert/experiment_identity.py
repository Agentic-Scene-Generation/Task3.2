"""Stable experiment identity helpers for traces and paired evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
import os

from pathlib import Path
from typing import Any

_VOLATILE_CONFIG_KEYS = frozenset(
    {
        "api_key",
        "attempt",
        "base_url",
        "batch_id",
        "batch_index",
        "case_id",
        "debug_dir",
        "host",
        "log_dir",
        "memory_dir",
        "openai_api_key",
        "openai_base_url",
        "output_dir",
        "output_root",
        "pid",
        "port",
        "port_base",
        "resume_from_path",
        "run_id",
        "scene_id",
        "scene_ids",
        "scene_index",
        "server_url",
        "temp_dir",
        "timing_path",
    }
)

MEMORY_RETRIEVAL_EVALUATION_DIMENSION = "fast_memory_retrieval"
MEMORY_SELECTION_EVALUATION_DIMENSION = "fast_memory_selection"
FURNITURE_INITIAL_ADAPTER_DIMENSION = "furniture_initial_adapter"
NATURAL_VISIT = "natural_repair_visit"
Q8_INFERENCE = "scenersi.qwen4.inference.v1"
FIRST_VISIT_TRANSPORT = {"stream": False, "worker_timeout_sec": 600, "read_timeout_sec": 630}


def natural_controls(cfg: dict, *, protocol: str = NATURAL_VISIT) -> dict:
    """Validate the single-arm contract against the effective generation configuration."""
    from scenesmith.scene_expert.config_utils import resolve_component_flags, resolve_scene_expert_config

    se = resolve_scene_expert_config(cfg)
    flags = resolve_component_flags(cfg)
    evaluation = se["evaluation"]
    memory = se["memory"]
    pipeline = cfg["experiment"]["pipeline"]
    truth = lambda x: str(x).lower() == "true"
    if not (
        se["mode"] == "full" and flags["fast_memory_retrieval"] and not flags["memory_writer"]
        and protocol in (NATURAL_VISIT, Q8_INFERENCE)
        and evaluation["controlled_dimension"] == protocol and evaluation["arm"] == "base"
        and evaluation["start_mode"] == "text" and truth(evaluation["require_frozen_memory"])
        and truth(memory["read_only"]) and memory["injection_budget"]["selection_mode"] == "coverage_exact"
        and pipeline["start_stage"] == "floor_plan" and pipeline["stop_stage"] == "manipuland"
        and not pipeline.get("resume_from_path") and not pipeline.get("resume_furniture_from_render")
        and not truth(pipeline.get("resume_furniture_from_initial_render"))
        and os.getenv("SCENEEXPERT_EVAL_ARM_ORDER") == "base"
        and os.getenv("SCENEEXPERT_CHAT_COMPLETIONS_STREAM") == "false"
        and os.getenv("BRANCH_FROM_SHARED_BASE") == "false" and os.getenv("GENERATE_SHARED_BASE") == "false"
        and not os.getenv("SHARED_BASE_ROOT") and not os.getenv("REPLAY_FROM_PATH")
    ):
        raise ValueError("natural visit requires frozen single-base text controls")
    if protocol == Q8_INFERENCE:
        from scenesmith.scene_expert.qwen4.audit import resolved_roles
        resolved_roles(cfg, se, flags)
    return {"protocol": protocol, "transport": FIRST_VISIT_TRANSPORT,
            "bank_admission_sha256": os.environ["SCENEEXPERT_BANK_ADMISSION_SHA256"]}


SELECTION_ARMS = {
    "priority": "priority",
    "greedy": "coverage_greedy",
    "exact": "coverage_exact",
}
EVALUATION_PAIRS = {
    "A-B": (MEMORY_RETRIEVAL_EVALUATION_DIMENSION, "memory_off", "memory_on"),
    "B-C": (MEMORY_SELECTION_EVALUATION_DIMENSION, "priority", "exact"),
    "Bprime-C": (MEMORY_SELECTION_EVALUATION_DIMENSION, "greedy", "exact"),
    "C-D": (FURNITURE_INITIAL_ADAPTER_DIMENSION, "base", "adapter"),
}
_SUPPORTED_CONTROLLED_DIMENSIONS = frozenset(
    pair[0] for pair in EVALUATION_PAIRS.values()
)


def stable_config_hash(cfg_dict: dict[str, Any]) -> str:
    """Hash the complete resolved configuration for exact replay identity."""
    cfg_dict = _strip_runtime_private_keys(cfg_dict)
    try:
        payload = json.dumps(cfg_dict, sort_keys=True, default=str)
    except TypeError:
        payload = repr(cfg_dict)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _strip_runtime_private_keys(value: Any) -> Any:
    """Remove post-resolution runtime envelopes from an exact config snapshot."""
    if isinstance(value, dict):
        return {
            str(key): _strip_runtime_private_keys(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [_strip_runtime_private_keys(item) for item in value]
    return value


def _volatile_key(key: object, path: tuple[str, ...], value: Any) -> bool:
    normalized = str(key).casefold()
    if normalized.startswith("_"):
        # Runtime-only envelopes such as compiled intent contracts must never
        # fragment experiment identity across scenes or controlled arms.
        return True
    if normalized in {"prompt", "prompts"}:
        # Scene tasks vary per case and must not fragment a run signature.
        # Agent prompt-template selectors (for example
        # furniture_agent.agents.designer.prompt) remain semantic inputs.
        return not any(
            parent == "agents" or parent.endswith("_agent") for parent in path
        )
    if normalized == "name" and not path:
        return True
    if (
        normalized in {"name", "experiment_name", "run_name"}
        and isinstance(value, str)
        and value.casefold().startswith("critic_on_batch_")
    ):
        # Hydra's per-batch label is an execution instance, not a semantic
        # experiment choice. Agent role names remain in the signature.
        return True
    return normalized in _VOLATILE_CONFIG_KEYS or normalized.endswith(
        ("_dir", "_path", "_port", "_port_range", "_root")
    )


def _sanitize_experiment_config(
    value: Any,
    *,
    path: tuple[str, ...] = (),
) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _sanitize_experiment_config(
                item,
                path=path + (str(key).casefold(),),
            )
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if not _volatile_key(key, path, item)
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_experiment_config(item, path=path) for item in value]
    return value


def stable_experiment_signature(cfg_dict: dict[str, Any]) -> str:
    """Hash experiment semantics while excluding machine/run-specific values."""
    payload = json.dumps(
        _sanitize_experiment_config(cfg_dict),
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def stable_control_signature(
    cfg_dict: dict[str, Any],
    *,
    controlled_dimension: str,
) -> str:
    """Hash every semantic setting except one declared treatment dimension.

    This is deliberately narrower than making arbitrary config differences
    ignorable. A Full-mode memory experiment may vary only Fast Memory
    retrieval/injection. The exact config hash and normal experiment signature
    continue to expose the arm difference, while this signature proves that all
    non-treatment semantics match.
    """
    dimension = str(controlled_dimension or "").strip().casefold()
    if dimension in (NATURAL_VISIT, Q8_INFERENCE):
        payload = _sanitize_experiment_config(dict(cfg_dict, natural_visit=natural_controls(cfg_dict, protocol=dimension)))
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    if dimension not in _SUPPORTED_CONTROLLED_DIMENSIONS:
        raise ValueError(f"Unsupported controlled dimension: {controlled_dimension!r}")
    controlled = copy.deepcopy(cfg_dict)
    for scene_expert_cfg in (
        controlled.get("scene_expert"),
        (controlled.get("experiment") or {}).get("scene_expert"),
    ):
        if not isinstance(scene_expert_cfg, dict):
            continue
        # Evaluation metadata is audited independently and must not make the
        # two otherwise identical arms appear semantically different.
        scene_expert_cfg.pop("evaluation", None)
        components = scene_expert_cfg.get("components")
        if dimension == MEMORY_RETRIEVAL_EVALUATION_DIMENSION and isinstance(
            components, dict
        ):
            components.pop(MEMORY_RETRIEVAL_EVALUATION_DIMENSION, None)
        if dimension == MEMORY_SELECTION_EVALUATION_DIMENSION:
            memory = scene_expert_cfg.get("memory")
            budget = (
                memory.get("injection_budget") if isinstance(memory, dict) else None
            )
            if isinstance(budget, dict):
                budget.pop("selection_mode", None)
    return stable_experiment_signature(controlled)


def initial_checkpoint_fingerprint(row: dict[str, Any]) -> str:
    """Return the one recorded decision-state fingerprint or an empty value."""
    stage = row.get("checkpoint_stage")
    checkpoints = row.get("initial_checkpoints")
    if not isinstance(stage, str) or not stage or not isinstance(checkpoints, dict):
        return ""
    records = checkpoints.get(stage)
    if not isinstance(records, list) or not records:
        return ""
    fingerprints = [
        record.get("fingerprint") if isinstance(record, dict) else None
        for record in records
    ]
    first = fingerprints[0]
    return (
        first
        if isinstance(first, str)
        and first.strip()
        and all(x == first for x in fingerprints)
        else ""
    )


def matching_decision_start(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Keep text-start and a reused physical decision checkpoint distinct."""
    mode = before.get("evaluation_start_mode") or "checkpoint"
    if mode != (after.get("evaluation_start_mode") or "checkpoint"):
        return False
    stage = before.get("checkpoint_stage")
    if stage != after.get("checkpoint_stage"):
        return False
    if mode == "text":
        return stage == "floor_plan" and all(
            str(row.get("shared_base_fingerprint") or "").startswith(
                "sceneexpert.text_start.v1:"
            )
            for row in (before, after)
        )
    checkpoint = initial_checkpoint_fingerprint(before)
    return (
        mode == "checkpoint"
        and bool(checkpoint)
        and checkpoint == initial_checkpoint_fingerprint(after)
    )


def shared_base_scene_identity(
    resume_root: str | Path,
    *,
    scene_index: int,
) -> dict[str, Any]:
    """Fingerprint the exact reused scene checkpoint without hashing its path."""
    root = Path(resume_root).resolve()
    scene_dir = root / f"scene_{int(scene_index):03d}"
    if not scene_dir.is_dir():
        return {
            "schema_version": "sceneexpert.shared_base_snapshot.v1",
            "fingerprint": "",
            "file_count": 0,
            "scene_dir": str(scene_dir),
        }
    digest = hashlib.sha256()
    file_count = 0
    for path in sorted(
        (candidate for candidate in scene_dir.rglob("*") if candidate.is_file()),
        key=lambda candidate: candidate.relative_to(scene_dir).as_posix(),
    ):
        relative = path.relative_to(scene_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        try:
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
        except OSError:
            return {
                "schema_version": "sceneexpert.shared_base_snapshot.v1",
                "fingerprint": "",
                "file_count": file_count,
                "scene_dir": str(scene_dir),
            }
        digest.update(b"\0")
        file_count += 1
    fingerprint = digest.hexdigest() if file_count else ""
    return {
        "schema_version": "sceneexpert.shared_base_snapshot.v1",
        "fingerprint": (
            f"sceneexpert.shared_base_snapshot.v1:{fingerprint[:24]}"
            if fingerprint
            else ""
        ),
        "file_count": file_count,
        "scene_dir": str(scene_dir),
    }


def stable_source_bundle_hash(source_hashes: dict[str, str]) -> str:
    """Hash loaded source bytes without requiring a Git checkout or revision."""
    canonical = {
        str(path).replace("\\", "/"): str(digest)
        for path, digest in source_hashes.items()
        if str(path) and str(digest)
    }
    if not canonical:
        return ""
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
