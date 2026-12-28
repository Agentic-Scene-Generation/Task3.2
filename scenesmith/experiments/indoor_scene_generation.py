import asyncio
import copy
import csv
import faulthandler
import json
import logging
import os
import re
import shutil
import time
import uuid

from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock

# SceneExpert hook runner (imported lazily to avoid circular imports at module level)
# TYPE_CHECKING block keeps the type hint available without a hard import.
from typing import TYPE_CHECKING, Any, Callable

from agents import custom_span, trace
from omegaconf import DictConfig, OmegaConf

from scenesmith.agent_utils.articulated_retrieval_server import (
    ArticulatedRetrievalServer,
)
from scenesmith.agent_utils.base_stateful_agent import (
    PlannerStageFailure,
    PlannerWorkflowNoMutationError,
)
from scenesmith.agent_utils.furniture_accessibility_guard import (
    improve_storage_front_access,
)
from scenesmith.agent_utils.geometry_generation_server import GeometryGenerationServer
from scenesmith.agent_utils.house import HouseLayout, HouseScene, RoomGeometry
from scenesmith.agent_utils.hssd_retrieval_server import HssdRetrievalServer
from scenesmith.agent_utils.materials_retrieval_server import MaterialsRetrievalServer
from scenesmith.agent_utils.objaverse_retrieval_server import ObjaverseRetrievalServer
from scenesmith.agent_utils.physical_feasibility import (
    apply_physical_feasibility_postprocessing,
)
from scenesmith.agent_utils.room import AgentType, ObjectType, RoomScene
from scenesmith.agent_utils.scene_analyzer import VLMResponseFormatError
from scenesmith.agent_utils.sceneeval_exporter import (
    SceneEvalExportConfig,
    SceneEvalExporter,
)
from scenesmith.agent_utils.seating_orientation_guard import (
    align_seating_to_nearest_surface,
)
from scenesmith.scene_expert.astra.worker import astra_worker
from scenesmith.ceiling_agents.stateful_ceiling_agent import StatefulCeilingAgent
from scenesmith.experiments.base_experiment import BaseExperiment
from scenesmith.floor_plan_agents.stateful_floor_plan_agent import (
    StatefulFloorPlanAgent,
)
from scenesmith.furniture_agents.stateful_furniture_agent import StatefulFurnitureAgent
from scenesmith.manipuland_agents.stateful_manipuland_agent import (
    StatefulManipulandAgent,
)
from scenesmith.scenebenchmark_critic.api import (
    seating_orientation_targets,
    write_room_stage_report,
)
from scenesmith.scenebenchmark_critic.config import critic_config_from_any
from scenesmith.scenebenchmark_critic.furniture_relation_repair import (
    improve_furniture_relations,
    unresolved_furniture_relation_failures,
)
from scenesmith.scenebenchmark_critic.intent_compiler import IntentCompilationError
from scenesmith.utils.logging import ConsoleLogger, FileLoggingContext
from scenesmith.utils.openai import configure_reasoning_persistence
from scenesmith.utils.parallel import run_parallel_isolated
from scenesmith.utils.print_utils import bold_green, yellow
from scenesmith.wall_agents.stateful_wall_agent import StatefulWallAgent

if TYPE_CHECKING:
    from scenesmith.scene_expert.hooks import SceneExpertHookRunner
    from scenesmith.scene_expert.schemas import FullVerifyReport

console_logger = logging.getLogger(__name__)

# Pipeline stages in execution order (derived from AgentType enum).
PIPELINE_STAGES = [agent.value for agent in AgentType]

# Stage dependencies for resume from checkpoint.
# Maps start_stage to the checkpoint it needs from the previous stage.
STAGE_CHECKPOINTS = {
    "floor_plan": None,
    "furniture": None,
    "wall_mounted": "scene_after_furniture",
    "ceiling_mounted": "scene_after_wall_objects",
    "manipuland": "scene_after_ceiling_objects",
}

# Maps start_stage to the asset directories it needs from previous stages.
STAGE_ASSET_DIRS = {
    "floor_plan": [],
    "furniture": [],
    "wall_mounted": ["furniture"],
    "ceiling_mounted": ["furniture", "wall_mounted"],
    "manipuland": ["furniture", "wall_mounted", "ceiling_mounted"],
}

_SCENE_STATUS_FILENAME = "scene_status.json"
_SCENE_STATUS_SCHEMA_VERSION = "scenesmith.scene_status.v3"
_SCENE_SUCCESS_MARKER = "_SUCCESS"
_SCENE_DEGRADED_MARKER = "_DEGRADED"
_FURNITURE_RENDER_RESUME_MODES = frozenset({"initial", "latest"})
_QUALITY_FAILURE_POLICIES = frozenset({"strict", "degraded"})
_RUNTIME_FAILURE_POLICIES = frozenset({"strict", "checkpoint_degraded"})
_SCENE_FAILURE_POLICIES = frozenset({"strict", "record"})
_RECORDABLE_SCENE_FAILURE_TYPES = frozenset(
    {
        ("intent_unavailable", "IntentCompilationError"),
        ("stage_unavailable", "PlannerStageFailure"),
        ("stage_unavailable", "PlannerWorkflowNoMutationError"),
        ("quality_failure", "SceneExpertStageCommitError"),
        ("quality_failure", "SceneQualityFailureError"),
    }
)
_TRANSIENT_RUNTIME_ERROR_TYPES = frozenset(
    {
        "APITimeoutError",
        "Timeout",
        "TimeoutError",
        "APIConnectionError",
        "ConnectionError",
    }
)
_RETRYABLE_SCENE_CHILD_ROOT_ERROR_TYPES = _TRANSIENT_RUNTIME_ERROR_TYPES.union(
    {"MaxTurnsExceeded"}
)


class SceneExpertStageCommitError(RuntimeError):
    """A stage verifier rejected its checkpoint before pipeline advancement."""

    def __init__(self, stage: str, *, retryable: bool, reason: str = "") -> None:
        self.stage = stage
        self.retryable = retryable
        self.reason = reason
        detail = f": {reason}" if reason else ""
        super().__init__(f"SceneExpert stage '{stage}' was not committed{detail}")


class SceneQualityFailureError(RuntimeError):
    """A deterministic final quality gate rejected an otherwise valid run."""

    def __init__(self, stage: str, reason: str) -> None:
        self.stage = stage
        self.reason = reason
        super().__init__(reason)


_NON_FURNITURE_RETRY_CHECKPOINTS: dict[str, tuple[str, ...]] = {
    "wall_mounted": ("scene_after_wall_objects",),
    "ceiling_mounted": ("scene_after_ceiling_objects",),
    "manipuland": ("final_scene_pre_projection", "final_scene"),
}

_STAGE_OUTPUT_CHECKPOINT_NAME: dict[str, str] = {
    "furniture": "scene_after_furniture",
    "wall_mounted": "scene_after_wall_objects",
    "ceiling_mounted": "scene_after_ceiling_objects",
    "manipuland": "final_scene",
}


def _stage_candidate_rank(
    hooks: "SceneExpertHookRunner | None",
    stage: str,
    non_degradable_blockers: tuple[str, ...],
) -> tuple[int, int, int]:
    """Monotonic comparison key for choosing the best stage candidate on retry.

    Higher tuple is strictly better:
      1. No non-degradable hard blockers (1 > 0)
      2. More required stage objects satisfied
      3. Fewer required stage objects missing
    """
    no_blocker = 0 if non_degradable_blockers else 1
    report = (
        hooks.last_stage_verify_report(stage)
        if hooks is not None and hasattr(hooks, "last_stage_verify_report")
        else None
    )
    if report is None:
        return (no_blocker, 0, 0)
    satisfied = len(getattr(report, "required_satisfied_objects", []) or [])
    missing = len(getattr(report, "required_missing_objects", []) or [])
    return (no_blocker, satisfied, -missing)


def _snapshot_scene_state_safe(scene: RoomScene) -> dict[str, Any] | None:
    """Best-effort deep copy of a live RoomScene state for monotonic rollback."""
    to_state_dict = getattr(scene, "to_state_dict", None)
    if not callable(to_state_dict):
        return None
    try:
        state = to_state_dict()
        return copy.deepcopy(state) if isinstance(state, dict) else None
    except Exception:
        return None


def _resolve_non_furniture_retry_checkpoint(
    room_dir: Path, stage: str
) -> Path | None:
    """Return an existing rejected-stage candidate checkpoint for incremental retry."""
    for checkpoint_name in _NON_FURNITURE_RETRY_CHECKPOINTS.get(stage, ()):
        candidate = room_dir / "scene_states" / checkpoint_name / "scene_state.json"
        if candidate.is_file():
            return candidate
    return None


def _commit_scene_expert_stage(
    *,
    hooks: "SceneExpertHookRunner | None",
    stage: str,
    scene: RoomScene,
    room_dir: Path,
    allow_degraded_quality: bool = False,
    stage_best_candidates: dict[str, dict[str, Any]] | None = None,
    logger: ConsoleLogger | None = None,
    room_prompt: str = "",
    intent_contract: dict[str, Any] | None = None,
) -> None:
    """Advance only when the hook verifier accepts this stage checkpoint.

    When retries are enabled, retains the highest-satisfaction candidate across
    attempts so exhausted retries never degrade below an earlier attempt.
    """
    if hooks is None:
        return
    result = hooks.post_stage(stage, scene, room_dir)
    if result is None or result.passed:
        if stage_best_candidates is not None:
            stage_best_candidates.pop(stage, None)
        return

    if stage_best_candidates is not None:
        current_rank = _stage_candidate_rank(
            hooks, stage, result.non_degradable_blockers
        )
        prior = stage_best_candidates.get(stage)
        if result.retryable:
            if prior is None or current_rank > prior["rank"]:
                snapshot = _snapshot_scene_state_safe(scene)
                if snapshot is not None:
                    stage_best_candidates[stage] = {
                        "rank": current_rank,
                        "state": snapshot,
                    }
        elif (
            result.quality_failure
            and not result.non_degradable_blockers
            and allow_degraded_quality
            and prior is not None
            and prior["rank"] > current_rank
        ):
            console_logger.warning(
                "Stage %s retry exhausted with lower requirement satisfaction "
                "(current=%s < best=%s); restoring strictly better prior candidate.",
                stage,
                current_rank,
                prior["rank"],
            )
            _restore_room_stage_checkpoint(
                scene=scene,
                state=prior["state"],
                room_prompt=room_prompt or getattr(scene, "text_description", ""),
                intent_contract=intent_contract,
            )
            checkpoint_name = _STAGE_OUTPUT_CHECKPOINT_NAME.get(stage)
            if logger is not None and checkpoint_name:
                logger.log_scene(scene=scene, name=checkpoint_name)

    if result.non_degradable_blockers:
        raise SceneExpertStageCommitError(
            stage,
            retryable=result.retryable,
            reason=(
                f"non-degradable blocker(s): "
                f"{', '.join(result.non_degradable_blockers)}"
            ),
        )
    if result.quality_failure and not result.retryable and allow_degraded_quality:
        hooks.accept_degraded_stage(stage)
        if stage_best_candidates is not None:
            stage_best_candidates.pop(stage, None)
        console_logger.warning(
            "Advancing past SceneExpert-rejected stage %s with degraded quality: %s",
            stage,
            result.reason,
        )
        return
    raise SceneExpertStageCommitError(
        stage,
        retryable=result.retryable,
        reason=result.reason,
    )


def _raise_for_non_degradable_final_blockers(
    report: "FullVerifyReport",
) -> None:
    """Do not downgrade typed hard blockers at finalization."""
    blockers = tuple(sorted(set(report.non_degradable_blockers)))
    if blockers:
        raise SceneQualityFailureError(
            "final_scene",
            "SceneExpert final verification found non-degradable "
            f"blocker(s): {', '.join(blockers)}",
        )


def _quality_failure_policy(cfg_dict: dict[str, Any]) -> str:
    """Return the configured deterministic quality-failure disposition."""
    value = (
        str((cfg_dict.get("experiment") or {}).get("quality_failure_policy", "strict"))
        .strip()
        .lower()
    )
    if value not in _QUALITY_FAILURE_POLICIES:
        allowed = ", ".join(sorted(_QUALITY_FAILURE_POLICIES))
        raise ValueError(
            f"experiment.quality_failure_policy must be one of: {allowed}; got {value!r}"
        )
    return value


def _runtime_failure_policy(cfg_dict: dict[str, Any]) -> str:
    """Return the independent policy for checkpoint-backed runtime salvage."""
    value = (
        str((cfg_dict.get("experiment") or {}).get("runtime_failure_policy", "strict"))
        .strip()
        .lower()
    )
    if value not in _RUNTIME_FAILURE_POLICIES:
        allowed = ", ".join(sorted(_RUNTIME_FAILURE_POLICIES))
        raise ValueError(
            f"experiment.runtime_failure_policy must be one of: {allowed}; got {value!r}"
        )
    return value


def _scene_failure_policy(cfg_dict: dict[str, Any]) -> str:
    """Return whether typed terminal scene failures block the whole process."""
    value = (
        str((cfg_dict.get("experiment") or {}).get("scene_failure_policy", "strict"))
        .strip()
        .lower()
    )
    if value not in _SCENE_FAILURE_POLICIES:
        allowed = ", ".join(sorted(_SCENE_FAILURE_POLICIES))
        raise ValueError(
            f"experiment.scene_failure_policy must be one of: {allowed}; got {value!r}"
        )
    return value


def _checkpoint_degraded_continuation(
    *, scene: RoomScene, stage: str, cfg_dict: dict[str, Any]
) -> dict[str, Any] | None:
    """Validate a persisted transient-failure checkpoint before continuing."""
    if _runtime_failure_policy(cfg_dict) != "checkpoint_degraded":
        return None
    metadata = getattr(scene, "metadata", None)
    failure = (
        metadata.get("scenesmith_runtime_failure")
        if isinstance(metadata, dict)
        else None
    )
    if not isinstance(failure, dict) or failure.get("recovered"):
        return None
    if str(failure.get("error_type") or "") not in _TRANSIENT_RUNTIME_ERROR_TYPES:
        return None
    checkpoint = failure.get("checkpoint")
    if not isinstance(checkpoint, dict) or checkpoint.get("validation") != "passed":
        return None
    if str(checkpoint.get("scene_hash") or "") != str(scene.content_hash()):
        return None
    path = Path(str(checkpoint.get("path") or ""))
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict) or not state.get("objects"):
        return None
    provenance = {
        "stage": stage,
        "continuation_policy": "checkpoint_degraded",
        "checkpoint": dict(checkpoint),
        "failure": dict(failure),
    }
    provenance["failure"]["recovered"] = True
    metadata["scenesmith_runtime_failure"] = provenance["failure"]
    metadata["scenesmith_runtime_degraded"] = provenance
    return provenance


def _record_runtime_failure_continuation(
    hooks: "SceneExpertHookRunner | None", provenance: dict[str, Any]
) -> None:
    if hooks is not None:
        hooks.record_runtime_failure_continuation(provenance)


def _configure_stage_quality_gates(cfg_dict: dict[str, Any]) -> str:
    """Let SceneExpert own bounded recovery when degraded output is requested."""
    policy = _quality_failure_policy(cfg_dict)
    if policy != "degraded":
        return policy
    for agent_key in ("furniture_agent", "manipuland_agent"):
        agent_cfg = cfg_dict.get(agent_key)
        if isinstance(agent_cfg, dict):
            agent_cfg["fail_stage_on_unresolved_hard_constraints"] = False
    return policy


def _write_scene_completion(
    *,
    output_dir: Path,
    scene_id: int,
    prompt: str,
    attempt: int,
    degraded: bool,
    run_id: str | None = None,
    degraded_provenance: list[dict[str, Any]] | None = None,
) -> None:
    """Persist a truthful terminal status and exactly one completion marker."""
    scene_dir = output_dir / f"scene_{scene_id:03d}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    success_marker = scene_dir / _SCENE_SUCCESS_MARKER
    degraded_marker = scene_dir / _SCENE_DEGRADED_MARKER
    success_marker.unlink(missing_ok=True)
    degraded_marker.unlink(missing_ok=True)
    if degraded:
        status = "completed_with_quality_issues"
        degraded_marker.write_text(status + "\n", encoding="utf-8")
    else:
        status = "completed"
        success_marker.write_text(status + "\n", encoding="utf-8")
    _write_scene_status(
        output_dir=output_dir,
        scene_id=scene_id,
        prompt=prompt,
        status=status,
        attempt=attempt,
        run_id=run_id,
        provenance={"runtime_degraded": degraded_provenance or []},
    )


def _should_skip_noop_scene_expert_stage(
    hooks: "SceneExpertHookRunner | None", stage: str
) -> bool:
    """Legacy compatibility shim: native SceneSmith stages are never skipped."""
    if hooks is not None:
        hooks.should_skip_stage_agent(stage)
    return False


def _is_targeted_manipuland_replay(
    *,
    cfg_dict: dict[str, Any],
    start_stage: str,
    stop_stage: str,
) -> bool:
    """Return whether this run intentionally evaluates selected support surfaces."""
    if start_stage != "manipuland" or stop_stage != "manipuland":
        return False

    manipuland_cfg = cfg_dict.get("manipuland_agent") or {}
    if hasattr(manipuland_cfg, "get"):
        target_ids = manipuland_cfg.get("target_furniture_ids", [])
    else:
        target_ids = getattr(manipuland_cfg, "target_furniture_ids", [])

    if isinstance(target_ids, str):
        target_ids = target_ids.split(",")
    return any(str(object_id).strip() for object_id in (target_ids or []))


def _resolve_furniture_render_resume_mode(
    value: object,
    *,
    legacy_initial_render: bool = False,
) -> str | None:
    """Normalize the furniture-render replay selector and retain legacy config."""
    if value is None or value is False or value == "":
        mode = None
    elif isinstance(value, str):
        mode = value.strip().lower()
        if mode not in _FURNITURE_RENDER_RESUME_MODES:
            allowed = ", ".join(sorted(_FURNITURE_RENDER_RESUME_MODES))
            raise ValueError(
                "resume_furniture_from_render must be one of "
                f"{allowed}; got {value!r}"
            )
    else:
        raise ValueError(
            "resume_furniture_from_render must be null, 'initial', or 'latest'"
        )
    if legacy_initial_render and mode not in {None, "initial"}:
        raise ValueError(
            "resume_furniture_from_initial_render cannot be combined with "
            "resume_furniture_from_render='latest'"
        )
    return mode or ("initial" if legacy_initial_render else None)


def _furniture_render_state_path(room_dir: Path, mode: str) -> Path:
    """Return the requested complete furniture state, selecting latest numerically."""
    render_root = room_dir / "scene_renders" / "furniture"
    if mode == "initial":
        state_path = render_root / "renders_001" / "scene_state.json"
        if state_path.exists():
            return state_path
        raise FileNotFoundError(
            "Cannot resume furniture from the initial render: missing "
            f"{state_path}. Run furniture until renders_001 exists first."
        )

    candidates: list[tuple[int, Path]] = []
    if render_root.is_dir():
        for render_dir in render_root.iterdir():
            match = re.fullmatch(r"renders_(\d+)", render_dir.name)
            state_path = render_dir / "scene_state.json"
            if match is not None and state_path.is_file():
                candidates.append((int(match.group(1)), state_path))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    raise FileNotFoundError(
        "Cannot resume furniture from the latest render: no complete "
        f"renders_NNN/scene_state.json under {render_root}."
    )


def _write_final_critic_report(
    scene: RoomScene, room_dir: Path, cfg_dict: dict
) -> dict | None:
    """Evaluate the immutable hard contract after final physics processing.

    Intermediate critic calls drive the furniture, wall, and manipuland agents,
    but they do not establish the final contract state after manipuland
    projection/simulation.  Keep that final evaluation in the core generation
    path so a completed replay always has an auditable final-state report.
    """
    critic_config = critic_config_from_any(cfg_dict)
    if not critic_config.enabled or not critic_config.room_stage_enabled("final_scene"):
        return None
    return write_room_stage_report(
        scene,
        room_dir / "scenebenchmark_critic" / "final_scene",
        config=critic_config,
        stage="final_scene",
        raw_config=cfg_dict,
    )


def _write_scene_status(
    output_dir: Path,
    scene_id: int,
    prompt: str,
    status: str,
    attempt: int,
    run_id: str | None = None,
    error: str | None = None,
    provenance: dict[str, Any] | None = None,
    failure: dict[str, Any] | None = None,
    started_at: str | None = None,
) -> None:
    """Atomically persist the lifecycle state of one scene task."""
    from scenesmith.scene_expert.attempt_timing import scene_attempt_start

    scene_dir = output_dir / f"scene_{scene_id:03d}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    status_path = scene_dir / _SCENE_STATUS_FILENAME
    payload = {
        "schema_version": _SCENE_STATUS_SCHEMA_VERSION,
        "scene_id": scene_id,
        "prompt": prompt,
        "status": status,
        "attempt": attempt,
        "pid": os.getpid(),
        "updated_at": datetime.now().astimezone().isoformat(),
    }
    # Reuse replaces scene_dir after the running status is written. Keep the
    # worker start outside that directory, including failures before hooks build.
    attempt_start = scene_attempt_start(
        output_dir=output_dir,
        scene_id=scene_id,
        attempt=attempt,
        prompt=prompt,
        run_id=run_id,
        started_at=(
            (started_at or payload["updated_at"]) if status == "running" else None
        ),
    )
    if attempt_start:
        payload["started_at"] = attempt_start
    if run_id:
        payload["run_id"] = run_id
    if error:
        payload["error"] = error
    if provenance:
        payload["provenance"] = provenance
    if failure:
        payload["failure"] = failure
    temporary_path = status_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_path.replace(status_path)


def _scene_failure_record(error: Exception, *, attempt: int) -> dict[str, Any]:
    """Project a typed exception into the stable scene failure taxonomy."""
    failure_class = "scene_runtime_failure"
    stage = str(getattr(error, "stage", "") or "unknown")
    recordable = False
    provenance: dict[str, Any] = {}
    reason = "unclassified_runtime_failure"
    operation = ""
    root_error_type = ""
    root_error_message = ""
    retryable = False
    stage_execution_attempt = 1

    if isinstance(error, IntentCompilationError):
        failure_class = "intent_unavailable"
        stage = "intent_compilation"
        recordable = True
        reason = "intent_compilation"
        trace = error.trace if isinstance(error.trace, dict) else {}
        attempts = trace.get("attempts")
        provenance = {
            "compiler_attempts": len(attempts) if isinstance(attempts, list) else 0,
            "compiler_schema_version": str(trace.get("schema_version") or ""),
        }
    elif isinstance(error, VLMResponseFormatError):
        stage = error.stage
        reason = error.reason
        retryable = True
        provenance = {
            "analysis_attempts": error.attempts,
            "response_preview": error.response_preview,
        }
    elif isinstance(error, PlannerStageFailure):
        reason = error.reason
        operation = error.operation
        root_error_type = error.root_error_type or ""
        root_error_message = error.root_error_message or ""
        retryable = error.retryable
        stage_execution_attempt = error.stage_execution_attempt
        failure_class = (
            "stage_unavailable"
            if error.reason in {"no_tool_call", "no_mutation"}
            else "scene_runtime_failure"
        )
        recordable = failure_class == "stage_unavailable"
        provenance = {
            "workflow_calls": error.workflow_calls,
            "successful_mutations": error.successful_mutations,
            "operation": error.operation,
            "terminal_evidence": error.evidence,
        }
    elif isinstance(error, SceneExpertStageCommitError):
        failure_class = "quality_failure"
        recordable = True
        reason = "stage_commit_rejected"
        retryable = error.retryable
        provenance = {
            "retryable": error.retryable,
            "reason": error.reason,
        }
    elif isinstance(error, SceneQualityFailureError):
        failure_class = "quality_failure"
        recordable = True
        reason = "final_quality_rejected"
        provenance = {"reason": error.reason}

    return {
        "failure_class": failure_class,
        "stage": stage,
        "error_type": type(error).__name__,
        "message": str(error),
        "reason": reason,
        "operation": operation,
        "root_error_type": root_error_type,
        "root_error_message": root_error_message,
        "retryable": retryable,
        "attempt": attempt,
        "stage_execution_attempt": stage_execution_attempt,
        "recordable": recordable,
        "provenance": provenance,
    }


def _worker_failure_record(
    error: str, *, attempt: int, status_error: str
) -> dict[str, Any]:
    """Create a fail-closed record when a worker has no trusted exception type."""
    return {
        "failure_class": "fatal_run_failure",
        "stage": "worker_process",
        "error_type": "WorkerProcessFailure",
        "message": error,
        "reason": "worker_process_failure",
        "operation": "",
        "root_error_type": "",
        "root_error_message": "",
        "retryable": _is_retryable_worker_exit(error),
        "attempt": attempt,
        "stage_execution_attempt": 1,
        "recordable": False,
        "provenance": {"status_error": status_error},
    }


def _read_scene_status_payload(
    *, output_dir: Path, scene_id: int
) -> tuple[dict[str, Any] | None, str]:
    status_path = output_dir / f"scene_{scene_id:03d}" / _SCENE_STATUS_FILENAME
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, f"missing terminal status: {status_path}"
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return None, f"unreadable terminal status {status_path}: {type(error).__name__}"
    if not isinstance(payload, dict):
        return None, f"terminal status is not an object: {status_path}"
    return payload, ""


def _recordable_scene_failure(
    payload: dict[str, Any] | None,
    *,
    scene_id: int,
    attempt: int,
    run_id: str,
) -> tuple[bool, str]:
    """Validate the complete cross-process record gate without string guessing."""
    failure, validation_error = _validated_scene_failure(
        payload,
        scene_id=scene_id,
        attempt=attempt,
        run_id=run_id,
    )
    if failure is None:
        return False, validation_error
    if failure.get("recordable") is not True:
        return False, "structured failure is not recordable"
    failure_key = (
        str(failure.get("failure_class") or ""),
        str(failure.get("error_type") or ""),
    )
    if failure_key not in _RECORDABLE_SCENE_FAILURE_TYPES:
        return False, f"failure type is not allowlisted: {failure_key!r}"
    if failure_key[0] == "stage_unavailable" and failure.get("reason") not in {
        "no_tool_call",
        "no_mutation",
    }:
        return False, "structured failure reason is not recordable"
    if failure.get("retryable") is not False:
        return False, "structured failure retryable disposition is invalid"
    return True, ""


def _validated_scene_failure(
    payload: dict[str, Any] | None,
    *,
    scene_id: int,
    attempt: int,
    run_id: str,
) -> tuple[dict[str, Any] | None, str]:
    """Return only a complete failure record belonging to this worker run."""
    if payload is None:
        return None, "terminal status is unavailable"
    if payload.get("schema_version") != _SCENE_STATUS_SCHEMA_VERSION:
        return None, "terminal status schema is not scene_status.v3"
    if type(payload.get("scene_id")) is not int or payload.get("scene_id") != scene_id:
        return None, "terminal status scene_id does not match the worker task"
    if payload.get("status") != "failed":
        return None, "terminal status is not failed"
    if type(payload.get("attempt")) is not int or payload.get("attempt") != attempt:
        return None, "terminal status attempt does not match the worker result"
    if payload.get("run_id") != run_id:
        return None, "terminal status run_id does not match the current run"
    failure = payload.get("failure")
    if not isinstance(failure, dict):
        return None, "terminal status has no structured failure"
    if type(failure.get("attempt")) is not int or failure.get("attempt") != attempt:
        return None, "structured failure attempt does not match the worker result"
    for field in (
        "failure_class",
        "stage",
        "error_type",
        "message",
        "reason",
        "operation",
        "root_error_type",
        "root_error_message",
    ):
        if field not in failure or not isinstance(failure[field], str):
            return None, f"structured failure {field} is missing or not a string"
    for field in ("failure_class", "stage", "error_type", "message", "reason"):
        if not failure[field].strip():
            return None, f"structured failure has no {field}"
    if not isinstance(failure.get("provenance"), dict):
        return None, "structured failure provenance is not an object"
    if not isinstance(failure.get("retryable"), bool):
        return None, "structured failure retryable disposition is missing"
    if not isinstance(failure.get("recordable"), bool):
        return None, "structured failure recordable disposition is missing"
    if (
        type(failure.get("stage_execution_attempt")) is not int
        or failure["stage_execution_attempt"] < 1
    ):
        return None, "structured failure has no stage execution attempt"
    return failure, ""


def _apply_scene_failure_policy(
    *,
    policy: str,
    failures: list[dict[str, Any]],
    total_scenes: int,
    run_id: str,
) -> list[dict[str, Any]]:
    """Raise or return honest recorded-failure summaries for one scene batch."""
    if not failures:
        return []

    unrecordable: list[str] = []
    summaries: list[dict[str, Any]] = []
    for result in failures:
        payload = result.get("status")
        trusted, reason = _recordable_scene_failure(
            payload if isinstance(payload, dict) else None,
            scene_id=int(result["scene_id"]),
            attempt=int(result["attempt"]),
            run_id=run_id,
        )
        failure = payload.get("failure") if isinstance(payload, dict) else None
        failure = failure if isinstance(failure, dict) else {}
        summaries.append(
            {
                "scene_id": int(result["scene_id"]),
                "attempt": int(result["attempt"]),
                "failure_class": str(failure.get("failure_class") or "unclassified"),
                "stage": str(failure.get("stage") or "unknown"),
                "error_type": str(failure.get("error_type") or "unknown"),
                "status_path": str(result["status_path"]),
            }
        )
        if not trusted:
            unrecordable.append(f"scene_{int(result['scene_id']):03d}: {reason}")

    if policy == "record" and not unrecordable:
        console_logger.warning(
            "Recorded %d/%d typed scene failure(s) without failing the batch: %s",
            len(summaries),
            total_scenes,
            ", ".join(
                f"scene_{row['scene_id']:03d}={row['failure_class']}"
                for row in summaries
            ),
        )
        return summaries

    details = []
    for result, summary in zip(failures, summaries):
        details.append(
            f"  - scene_{summary['scene_id']:03d} "
            f"[{summary['failure_class']}/{summary['error_type']}]: "
            f"{result['error']}"
        )
    if unrecordable:
        details.extend(f"  - unrecordable: {reason}" for reason in unrecordable)
    raise RuntimeError(
        f"{len(failures)}/{total_scenes} scene(s) failed under {policy!r} policy:\n"
        + "\n".join(details)
    )


def _archive_failed_scene_attempt(
    output_dir: Path,
    scene_id: int,
    attempt: int,
) -> Path | None:
    """Move a failed partial scene aside before a clean-process retry."""
    scene_dir = output_dir / f"scene_{scene_id:03d}"
    if not scene_dir.exists():
        return None

    archive_root = output_dir / "failed_attempts"
    archive_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archive_path = archive_root / (
        f"scene_{scene_id:03d}_attempt_{attempt:02d}_{timestamp}"
    )
    shutil.move(str(scene_dir), str(archive_path))
    return archive_path


def _is_retryable_worker_exit(error: str) -> bool:
    """Classify only native exits that could not write a typed scene status."""
    normalized = error.lower()
    transient_markers = (
        "sigsegv",
        "sigabrt",
        "sigkill",
        "exitcode=-11",
        "exitcode=-6",
        "exitcode=-9",
        "exitcode=137",
    )
    return any(marker in normalized for marker in transient_markers)


def _is_retryable_scene_failure(
    payload: dict[str, Any] | None,
    *,
    scene_id: int,
    attempt: int,
    retry_budget: int,
    run_id: str,
) -> bool:
    """Consume a complete current-run disposition after worker projection."""
    if attempt > retry_budget:
        return False
    failure, _ = _validated_scene_failure(
        payload,
        scene_id=scene_id,
        attempt=attempt,
        run_id=run_id,
    )
    if (
        failure is None
        or failure.get("retryable") is not True
        or failure.get("recordable") is not False
    ):
        return False
    failure_key = (
        failure["failure_class"],
        failure["error_type"],
        failure["reason"],
    )
    if failure_key == (
        "fatal_run_failure",
        "WorkerProcessFailure",
        "worker_process_failure",
    ):
        return True
    if failure_key == (
        "scene_runtime_failure",
        "VLMResponseFormatError",
        "invalid_model_response",
    ):
        return failure["stage"] == "manipuland"
    return bool(
        failure_key
        == (
            "scene_runtime_failure",
            "PlannerStageFailure",
            "child_failure",
        )
        and failure["root_error_type"] in _RETRYABLE_SCENE_CHILD_ROOT_ERROR_TYPES
    )


def _get_retrieval_gpu_device() -> str | None:
    """Get GPU device for retrieval servers.

    If multiple GPUs available (as seen by PyTorch), returns the last
    logical GPU index to avoid competing with Blender and geometry
    generation (which use lower-indexed GPUs).

    This respects CUDA_VISIBLE_DEVICES - PyTorch remaps physical GPUs
    to logical indices 0, 1, 2, ... so we use the last logical index.

    Returns:
        Device string like "cuda:7" or None if single GPU / detection fails.
    """
    try:
        # Import torch inside function to avoid CUDA initialization before
        # ProcessPoolExecutor forks workers (fork-after-CUDA causes corruption).
        import torch

        gpu_count = torch.cuda.device_count()
        if gpu_count > 1:
            # Use the last logical GPU for retrieval servers.
            return f"cuda:{gpu_count - 1}"
    except ImportError:
        pass
    return None


def _get_config_bool(cfg: DictConfig, key: str, default: bool = False) -> bool:
    """Read a nested OmegaConf bool without assuming every node exists."""
    value = OmegaConf.select(cfg, key, default=default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


class RenderGPUAllocator:
    """Round-robin GPU allocator for distributing Blender rendering.

    Assigns GPUs in round-robin order for BlenderServer instances. This enables
    parallel scene generation without GPU memory exhaustion by spreading the
    rendering load across multiple GPUs.

    Thread-safe for concurrent allocation from multiple workers.
    """

    def __init__(self) -> None:
        self._gpus = self._detect_gpus()
        self._counter = 0
        self._lock = Lock()
        console_logger.info(f"RenderGPUAllocator initialized with GPUs: {self._gpus}")

    def _detect_gpus(self) -> list[int]:
        """Detect available GPU indices, respecting CUDA_VISIBLE_DEVICES."""
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible:
            # Parse comma-separated GPU indices from CUDA_VISIBLE_DEVICES.
            try:
                return [int(x.strip()) for x in cuda_visible.split(",")]
            except ValueError:
                console_logger.warning(
                    f"Failed to parse CUDA_VISIBLE_DEVICES='{cuda_visible}', "
                    "falling back to device file detection"
                )

        # Detect from /dev/nvidia* device files.
        gpus = []
        for i in range(16):
            if Path(f"/dev/nvidia{i}").exists():
                gpus.append(i)
        return gpus if gpus else [0]  # Default to GPU 0 if none detected.

    def allocate(self) -> int:
        """Get next GPU in round-robin order.

        Returns:
            GPU device index for BlenderServer.
        """
        with self._lock:
            gpu = self._gpus[self._counter % len(self._gpus)]
            self._counter += 1
            return gpu

    @property
    def available_gpus(self) -> list[int]:
        """Get list of available GPU indices."""
        return self._gpus.copy()


def _reset_inherited_sdk_state() -> None:
    """Reset OpenAI Agents SDK state inherited via fork.

    After fork(), the child inherits corrupted SDK state:
    1. Active trace/span ContextVars - makes workers think they're in parent's trace
    2. BatchTraceProcessor with orphaned threading.Lock and dead background thread
    3. BackendSpanExporter with corrupted httpx.Client connections
    4. SQLiteSession thread-local connections - file descriptors shared with parent
       cause SIGABRT when SQLite detects cross-process connection reuse

    We clear all of these so workers start fresh. Workers can reinitialize
    tracing if needed.

    Must be called at the start of each worker function.
    """
    from agents.tracing import scope

    # Clear any inherited trace/span context so workers start fresh.
    scope._current_trace.set(None)
    scope._current_span.set(None)

    # Clear the corrupted processor from the provider's processor list.
    # After fork(), the BatchTraceProcessor has orphaned locks and dead background thread.
    # The provider holds a reference to it via _multi_processor._processors.
    # We clear that list so traces won't try to use the corrupted processor.
    # Traces will still work, just won't be exported (which is fine for subprocesses).
    try:
        from agents.tracing import setup as tracing_setup

        provider = tracing_setup.GLOBAL_TRACE_PROVIDER
        if provider and hasattr(provider, "_multi_processor"):
            provider._multi_processor.set_processors([])
    except Exception:
        pass  # Best effort - don't crash on reset failure.

    # Close any SQLiteSession thread-local connections inherited via fork.
    # SQLiteSession lazily opens a sqlite3.Connection per thread and stores it in
    # threading.local(). After fork() the child inherits the parent's main-thread
    # connection (same file descriptor), so two processes share one SQLite handle.
    # SQLite's internal mutex state is then inconsistent and triggers SIGABRT.
    # We close and discard the connection so the child gets a fresh one on first use.
    try:
        from agents.memory.sqlite_session import SQLiteSession

        local = SQLiteSession.__init__.__globals__.get("threading")
        # Walk every live SQLiteSession instance via gc and close its thread-local conn.
        import gc

        for obj in gc.get_objects():
            if type(obj) is SQLiteSession and hasattr(obj, "_local"):
                conn = getattr(obj._local, "connection", None)
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    obj._local.connection = None  # type: ignore[attr-defined]
        del local
    except Exception:
        pass  # Best effort.


def _configure_reasoning_persistence_for_worker(cfg_dict: dict) -> None:
    """Restore process-local reasoning persistence in an isolated worker.

    Scene, floor-plan, and room tasks use a clean forkserver/spawn process, so
    they do not inherit the configuration applied by ``main.py``. Reapply the
    same passive persistence settings before any OpenAI client is constructed.
    """
    openai_cfg = cfg_dict.get("openai", {})
    persistence_cfg = openai_cfg.get("reasoning_persistence") or {}
    llm_cfg = cfg_dict.get("llm", {})
    configure_reasoning_persistence(
        enabled=bool(persistence_cfg.get("enabled", False)),
        provider=persistence_cfg.get("provider", "disabled"),
        model_id=llm_cfg.get("model_id"),
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )


def _load_prompts_from_csv(csv_path: str) -> list[tuple[int, str]]:
    """Load scene prompts from CSV file.

    Args:
        csv_path: Path to CSV file with columns: scene_index, prompt.

    Returns:
        List of (scene_id, prompt) tuples.

    Raises:
        FileNotFoundError: If CSV file does not exist.
        ValueError: If CSV has invalid format or data.
    """
    prompts_with_ids = []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        next(reader)  # Skip header row.
        # Start at 2 (after header).
        for row_num, row in enumerate(reader, start=2):
            if len(row) < 2:
                raise ValueError(f"CSV row {row_num} has fewer than 2 columns: {row}")
            try:
                scene_id = int(row[0])
            except ValueError:
                raise ValueError(
                    f"CSV row {row_num}: scene_index '{row[0]}' is not a valid integer"
                )
            prompt = row[1]
            prompts_with_ids.append((scene_id, prompt))
    return prompts_with_ids


def _export_scene_blend_file(
    scene: RoomScene, scene_dir: Path, cfg_dict: dict, name: str = "final_scene"
) -> None:
    """Export scene to a .blend file.

    Args:
        scene: The scene to export.
        scene_dir: Base directory for scene outputs.
        cfg_dict: Configuration dictionary.
        name: Name for the scene state subdirectory.
    """
    from scenesmith.agent_utils.rendering import save_scene_as_blend

    blend_output_path = scene_dir / "scene_states" / name / "scene.blend"
    try:
        rendering_cfg = cfg_dict.get("furniture_agent", {}).get("rendering", {})
        save_scene_as_blend(
            scene=scene,
            output_path=blend_output_path,
            blender_server_host=rendering_cfg.get("blender_server_host", "127.0.0.1"),
            blender_server_port_range=tuple(
                rendering_cfg.get("blender_server_port_range", [8000, 8050])
            ),
            server_startup_delay=rendering_cfg.get("server_startup_delay", 0.1),
            port_cleanup_delay=rendering_cfg.get("port_cleanup_delay", 0.1),
        )
    except Exception as e:
        console_logger.error(f"Failed to export .blend file: {e}")


async def _rescore_furniture_after_postprocessing(
    furniture_agent: StatefulFurnitureAgent,
    scene: RoomScene,
) -> None:
    """Re-score the canonical furniture state after projection/simulation.

    The furniture agent writes its normal scores during add_furniture(), before
    the experiment-level physical feasibility post-processing runs.  That
    post-processing can move or remove objects, and the wall stage receives this
    updated in-memory scene.  Re-scoring here keeps scene_renders/furniture,
    scene_states/furniture, and the scene handed to wall_mounted aligned.
    """
    console_logger.info(
        "Furniture post-processing changed the scene; re-scoring canonical "
        "post-processed furniture layout"
    )
    furniture_agent.scene = scene
    critic_tools = furniture_agent._create_critic_tools()
    furniture_agent.critic = furniture_agent._create_critic_agent(
        scene=scene,
        tools=critic_tools,
    )

    # Projection and final deterministic relation guards define the state that
    # later stages will consume.  An earlier best-scoring checkpoint must not
    # silently roll this authoritative state back during the canonical rescore.
    safety_controller = getattr(furniture_agent, "furniture_safety_controller", None)
    if safety_controller is not None and safety_controller.enabled:
        safety_controller.reset_best_checkpoint()
        console_logger.info(
            "Reset pre-postprocessing furniture checkpoint before canonical rescore"
        )

    try:
        furniture_agent.rendering_manager.clear_cache()
    except Exception:
        console_logger.debug("Could not clear furniture render cache", exc_info=True)

    # Do not rely on the critic model to execute its forced observe_scene tool.
    # A skipped tool call leaves last_render_dir empty and makes the persisted
    # furniture images describe the pre-projection state.  Render explicitly
    # with the same profile and room bounds so the critic call can reuse it.
    render_profile = furniture_agent._critic_render_profile_name(False)
    with furniture_agent.rendering_manager.use_render_profile(render_profile):
        canonical_render_dir = furniture_agent.rendering_manager.render_scene(
            scene=scene,
            blender_server=furniture_agent.blender_server,
            room_bounds=furniture_agent._critic_vision_tools._get_room_bounds(),
        )
    if canonical_render_dir is None:
        raise RuntimeError("Canonical furniture render returned no output directory")

    await furniture_agent._request_critique_impl(update_checkpoint=False)
    await furniture_agent._finalize_scene_and_scores()


def _furniture_object_ids(scene: RoomScene) -> frozenset[str]:
    """Return the furniture identities represented by the current scene state."""
    object_ids: set[str] = set()
    for object_id, obj in getattr(scene, "objects", {}).items():
        object_type = getattr(obj, "object_type", None)
        value = getattr(object_type, "value", object_type)
        if str(value).lower() == ObjectType.FURNITURE.value:
            object_ids.add(str(object_id))
    return frozenset(object_ids)


def _run_furniture_physical_postprocessing(
    *,
    scene: RoomScene,
    cfg_dict: dict,
    simulation_html_path: Path | None = None,
) -> tuple[RoomScene, bool, list[str]]:
    """Run the configured furniture projection and dynamic validation once."""
    projection_cfg = cfg_dict["experiment"]["projection"]
    furniture_cfg = projection_cfg["furniture"]
    sim_cfg = projection_cfg["simulation"]
    physics_cfg = cfg_dict["furniture_agent"]["physics_validation"]
    return apply_physical_feasibility_postprocessing(
        scene=scene,
        weld_furniture=False,
        projection_enabled=True,
        projection_influence_distance=furniture_cfg["influence_distance"],
        projection_solver_name=furniture_cfg["solver_name"],
        projection_iteration_limit=furniture_cfg["iteration_limit"],
        projection_time_limit_s=furniture_cfg["time_limit_s"],
        projection_xy_only=furniture_cfg["xy_only"],
        projection_fix_rotation=furniture_cfg["fix_rotation"],
        simulation_enabled=sim_cfg["enabled"],
        simulation_time_s=sim_cfg["simulation_time_s"],
        simulation_time_step_s=sim_cfg["time_step_s"],
        simulation_timeout_s=sim_cfg["timeout_s"],
        simulation_html_path=simulation_html_path,
        remove_fallen_furniture=physics_cfg["remove_fallen_furniture"],
        fallen_tilt_threshold_degrees=physics_cfg["fallen_tilt_threshold_degrees"],
    )


def _raise_for_unvalidated_furniture(
    *,
    scene: RoomScene,
    physically_validated_ids: frozenset[str],
) -> None:
    added_ids = sorted(_furniture_object_ids(scene) - physically_validated_ids)
    if added_ids:
        raise RuntimeError(
            "Furniture inventory changed after its bounded physical revalidation; "
            "refusing to persist unvalidated furniture: " + ", ".join(added_ids)
        )


async def _apply_and_rescore_final_furniture_state(
    furniture_agent: StatefulFurnitureAgent,
    scene: RoomScene,
    cfg_dict: dict,
    previous_scene_hash: str,
    physically_validated_furniture_ids: frozenset[str] | None = None,
) -> bool:
    """Apply final furniture guards before rendering the canonical stage state."""
    _apply_final_furniture_guards(scene=scene, cfg_dict=cfg_dict)

    _raise_for_unresolved_furniture_relations(scene=scene, cfg_dict=cfg_dict)

    if scene.content_hash() == previous_scene_hash:
        return False

    await _rescore_furniture_after_postprocessing(
        furniture_agent=furniture_agent,
        scene=scene,
    )
    # Finalization can restore a scored checkpoint after its own physics
    # repair. Stabilize that restored state with the same deterministic guards
    # before deciding whether the actual persisted layout is valid.
    _apply_final_furniture_guards(scene=scene, cfg_dict=cfg_dict)
    _raise_for_unresolved_furniture_relations(scene=scene, cfg_dict=cfg_dict)

    newly_added_ids = (
        _furniture_object_ids(scene) - physically_validated_furniture_ids
        if physically_validated_furniture_ids is not None
        else frozenset()
    )
    if newly_added_ids:
        console_logger.info(
            "Canonical furniture repair added/replaced %d object(s); running one "
            "bounded physical revalidation: %s",
            len(newly_added_ids),
            sorted(newly_added_ids),
        )
        scene, projection_success, removed_ids = _run_furniture_physical_postprocessing(
            scene=scene,
            cfg_dict=cfg_dict,
        )
        furniture_agent.scene = scene
        if removed_ids:
            console_logger.warning(
                "Bounded furniture revalidation removed %d unstable object(s): %s",
                len(removed_ids),
                removed_ids,
            )
        if not projection_success:
            raise RuntimeError(
                "Furniture projection failed during bounded post-repair revalidation"
            )

        revalidated_ids = _furniture_object_ids(scene)
        _apply_final_furniture_guards(scene=scene, cfg_dict=cfg_dict)
        _raise_for_unvalidated_furniture(
            scene=scene,
            physically_validated_ids=revalidated_ids,
        )
        _raise_for_unresolved_furniture_relations(scene=scene, cfg_dict=cfg_dict)

        # Refresh the canonical render/scores for the physically authoritative
        # state. Any inventory repair triggered by this pass is deliberately not
        # simulated in a loop; it fails the stage below instead.
        await _rescore_furniture_after_postprocessing(
            furniture_agent=furniture_agent,
            scene=scene,
        )
        _apply_final_furniture_guards(scene=scene, cfg_dict=cfg_dict)
        _raise_for_unvalidated_furniture(
            scene=scene,
            physically_validated_ids=revalidated_ids,
        )
        _raise_for_unresolved_furniture_relations(scene=scene, cfg_dict=cfg_dict)
    return True


def _apply_final_furniture_guards(*, scene: RoomScene, cfg_dict: dict) -> None:
    """Apply the idempotent guard sequence used around canonical re-scoring."""
    _apply_seating_orientation_guard(scene=scene, config=cfg_dict)
    if critic_config_from_any(cfg_dict).enabled:
        improve_storage_front_access(scene, config=cfg_dict)
        improve_furniture_relations(scene, config=cfg_dict)

    # Candidate evaluation can move a wall seat while testing a relation repair.
    _apply_seating_orientation_guard(scene=scene, config=cfg_dict)


def _apply_seating_orientation_guard(*, scene: RoomScene, config: Any) -> list[Any]:
    """Gate before target construction, which itself evaluates critic contracts."""
    critic_config = critic_config_from_any(config)
    if not critic_config.enabled or not critic_config.auto_repair.should_repair(
        "seating_orientation"
    ):
        return align_seating_to_nearest_surface(scene, config=critic_config)
    return align_seating_to_nearest_surface(
        scene,
        config=critic_config,
        allowed_targets_by_seat=seating_orientation_targets(
            scene, config=critic_config
        ),
    )


def _apply_final_wall_functional_guards(*, scene: RoomScene, cfg_dict: dict) -> None:
    """Resolve contracts whose wall-mounted endpoint appears after furniture."""
    critic_config = critic_config_from_any(cfg_dict)
    if not critic_config.enabled:
        return
    fixes = improve_furniture_relations(
        scene,
        config=cfg_dict,
        allowed_relation_types={
            "instructional_surface_alignment",
            "furniture_faces_furniture",
        },
    )
    if fixes:
        console_logger.info(
            "Post-wall functional contract repair moved %d object(s): %s",
            len(fixes),
            ", ".join(f"{fix.object_id}:{fix.relation_type}" for fix in fixes),
        )
    _raise_for_unresolved_furniture_relations(scene=scene, cfg_dict=cfg_dict)


def _furniture_stage_hard_gate_enabled(cfg_dict: dict) -> bool:
    furniture_cfg = cfg_dict.get("furniture_agent") or {}
    if hasattr(furniture_cfg, "get"):
        value = furniture_cfg.get("fail_stage_on_unresolved_hard_constraints", True)
    else:
        value = getattr(
            furniture_cfg,
            "fail_stage_on_unresolved_hard_constraints",
            True,
        )
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _raise_for_unresolved_furniture_relations(
    *,
    scene: RoomScene,
    cfg_dict: dict,
) -> None:
    """Prevent downstream stages from consuming a known-bad furniture layout."""
    if not _furniture_stage_hard_gate_enabled(cfg_dict):
        return

    failures = unresolved_furniture_relation_failures(scene, config=cfg_dict)
    if not failures:
        return

    details = []
    for result in failures:
        relation = str(result.get("relation_type") or "unknown_relation")
        object_id = str(result.get("primary_object") or "unknown_object")
        details.append(f"{relation}:{object_id}")
    raise RuntimeError(
        "Furniture stage failed with unresolved core relations: " + ", ".join(details)
    )


def _sync_scene_room_geometry_from_layout(
    scene: RoomScene,
    house_layout: HouseLayout,
    room_id: str,
) -> None:
    """Ensure a RoomScene uses the latest geometry/material assets from layout."""
    latest_geometry = house_layout.get_room_geometry(room_id)
    if latest_geometry is None:
        return

    current_geometry = scene.room_geometry
    try:
        if (
            current_geometry is not None
            and current_geometry.content_hash() == latest_geometry.content_hash()
        ):
            return
    except Exception:
        console_logger.debug(
            "Could not compare room geometry hashes; synchronizing from layout",
            exc_info=True,
        )

    # Replace architectural wall objects so wall extraction/rendering sees the
    # same materialized room geometry that floor_plan saved in house_layout.json.
    for object_id, obj in list(scene.objects.items()):
        if obj.object_type == ObjectType.WALL:
            del scene.objects[object_id]
    scene.room_geometry = latest_geometry
    for wall in latest_geometry.walls:
        scene.add_object(wall)

    console_logger.info(
        "Synchronized room geometry for room %s from house_layout before "
        "downstream stage execution",
        room_id,
    )


def _fix_paths_in_json_file(
    json_path: Path, new_room_dir: Path, new_scene_dir: Path | None = None
) -> None:
    """Fix absolute paths in a JSON file to point to new directories.

    Scans JSON for any string values containing absolute paths and rebases them:
    - Room-level paths (generated_assets/, scene_renders/) → new_room_dir
    - Scene-level paths (room_geometry/, floor_plans/) → new_scene_dir

    Args:
        json_path: Path to JSON file to fix.
        new_room_dir: New room directory for room-level paths.
        new_scene_dir: New scene directory for scene-level paths.
                       If None, defaults to parent of new_room_dir.
    """
    if not json_path.exists():
        return

    if new_scene_dir is None:
        new_scene_dir = new_room_dir.parent

    with open(json_path) as f:
        data = json.load(f)

    def fix_path(value: str) -> str:
        """Fix a single path string if it's an absolute path."""
        if not value.startswith("/"):
            return value  # Already relative, no fix needed.

        # Room-level paths (relative to room directory).
        room_markers = ["generated_assets/", "scene_renders/", "scene_states/"]
        for marker in room_markers:
            if marker in value:
                rel_path = value.split(marker, 1)[1]
                return str(new_room_dir / marker.rstrip("/") / rel_path)

        # Scene-level paths (relative to scene directory).
        scene_markers = ["room_geometry/", "floor_plans/"]
        for marker in scene_markers:
            if marker in value:
                rel_path = value.split(marker, 1)[1]
                return str(new_scene_dir / marker.rstrip("/") / rel_path)

        return value  # Unknown pattern, leave as-is.

    def fix_paths_recursive(obj):
        """Recursively fix paths in a nested structure."""
        if isinstance(obj, dict):
            return {k: fix_paths_recursive(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [fix_paths_recursive(item) for item in obj]
        elif isinstance(obj, str):
            return fix_path(obj)
        return obj

    fixed_data = fix_paths_recursive(data)

    with open(json_path, "w") as f:
        json.dump(fixed_data, f, indent=2)

    console_logger.debug(f"Fixed paths in {json_path}")


def _fix_paths_in_yaml_file(
    yaml_path: Path, new_room_dir: Path, new_scene_dir: Path | None = None
) -> None:
    """Fix absolute paths in YAML file (e.g., scene.dmd.yaml Drake directives).

    Handles file:// URIs used in Drake model directives.

    Args:
        yaml_path: Path to YAML file to fix.
        new_room_dir: New room directory for room-level paths.
        new_scene_dir: New scene directory for scene-level paths.
                       If None, defaults to parent of new_room_dir.
    """
    import re

    if not yaml_path.exists():
        return

    if new_scene_dir is None:
        new_scene_dir = new_room_dir.parent

    content = yaml_path.read_text()

    def replace_path(match: re.Match) -> str:
        """Replace a file:// URI with the correct new path."""
        old_path = match.group(1)
        # Determine if room-level or scene-level path.
        if "/generated_assets/" in old_path or "/scene_renders/" in old_path:
            # Room-level: extract relative part after room_*/.
            rel_match = re.search(r"room_[^/]+/(.+)$", old_path)
            if rel_match:
                return f"file://{new_room_dir / rel_match.group(1)}"
        elif "/room_geometry/" in old_path or "/floor_plans/" in old_path:
            # Scene-level: extract relative part after scene_*/.
            rel_match = re.search(r"scene_\d+/(.+)$", old_path)
            if rel_match:
                return f"file://{new_scene_dir / rel_match.group(1)}"
        return match.group(0)

    new_content = re.sub(r"file://(/[^\s\"']+)", replace_path, content)
    yaml_path.write_text(new_content)
    console_logger.debug(f"Fixed paths in {yaml_path}")


def _copy_checkpoint_for_stage(
    source_scene_dir: Path,
    target_scene_dir: Path,
    start_stage: str,
    *,
    resume_furniture_from_initial_render: bool = False,
    resume_furniture_from_render: str | None = None,
) -> None:
    """Copy only the checkpoint state needed to resume from start_stage.

    Unlike copytree of entire scene, this explicitly copies only required files:
    - Scene-level: room_geometry/, floor_plans/, house_layout.json
    - Room-level: checkpoint directory + referenced assets

    NOT copied (ensuring fresh start for resumed stage):
    - *.db (session files - agent starts fresh conversation)
    - scene_renders/ (render directories - counter starts at 0)
    - *.log (log files - clean logs for new run)
    - action_log.json (replay log - new run builds its own)

    Args:
        source_scene_dir: Path to source scene directory.
        target_scene_dir: Path to target scene directory.
        start_stage: Stage to resume from (determines what to copy).
        resume_furniture_from_initial_render: Legacy alias that restores the first
            furniture render candidate and its assets.
        resume_furniture_from_render: "initial" restores renders_001; "latest"
            restores the highest-numbered complete furniture render.
    """
    furniture_render_resume_mode = _resolve_furniture_render_resume_mode(
        resume_furniture_from_render,
        legacy_initial_render=resume_furniture_from_initial_render,
    )
    if furniture_render_resume_mode and start_stage != "furniture":
        raise ValueError("furniture-render resume requires start_stage='furniture'")
    if not source_scene_dir.exists():
        raise FileNotFoundError(
            f"Source scene directory not found: {source_scene_dir}. "
            f"Ensure resume_from_path points to an experiment with this scene."
        )

    console_logger.info(f"Copying checkpoint for {start_stage} from {source_scene_dir}")

    # Remove target if it exists (Hydra may have created it).
    if target_scene_dir.exists():
        shutil.rmtree(target_scene_dir)

    target_scene_dir.mkdir(parents=True, exist_ok=True)

    # Copy scene-level directories.
    shutil.copytree(
        source_scene_dir / "room_geometry",
        target_scene_dir / "room_geometry",
    )
    shutil.copytree(
        source_scene_dir / "floor_plans",
        target_scene_dir / "floor_plans",
    )
    # Materials directory contains textures referenced by floor/wall GLTFs.
    materials_dir = source_scene_dir / "materials"
    if materials_dir.exists():
        shutil.copytree(materials_dir, target_scene_dir / "materials")
    shutil.copy(
        source_scene_dir / "house_layout.json",
        target_scene_dir / "house_layout.json",
    )

    checkpoint_name = STAGE_CHECKPOINTS[start_stage]
    asset_dirs = STAGE_ASSET_DIRS[start_stage]
    if furniture_render_resume_mode:
        asset_dirs = ["furniture"]

    # Copy room-level checkpoint state and assets.
    for room_dir in source_scene_dir.iterdir():
        # ``room_geometry`` is a scene-level directory and shares the
        # ``room_`` prefix with actual room directories. It must never be
        # interpreted as a room checkpoint, regardless of filesystem order.
        if (
            not room_dir.is_dir()
            or not room_dir.name.startswith("room_")
            or room_dir.name == "room_geometry"
        ):
            continue

        target_room = target_scene_dir / room_dir.name
        target_room.mkdir(parents=True, exist_ok=True)

        # A furniture render is a complete scene state but not a stage-completion
        # checkpoint. Preserve it under scene_states so the resumed agent can
        # critique and repair it without regenerating furniture.
        if furniture_render_resume_mode:
            source_state = _furniture_render_state_path(
                room_dir, furniture_render_resume_mode
            )
            target_state = (
                target_room
                / "scene_states"
                / f"scene_from_furniture_{furniture_render_resume_mode}_render"
                / "scene_state.json"
            )
            target_state.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_state, target_state)
            _fix_paths_in_json_file(
                json_path=target_state,
                new_room_dir=target_room,
                new_scene_dir=target_scene_dir,
            )
        # Copy entire checkpoint directory for self-containment.
        # Includes scene_state.json, scene.dmd.yaml, and scene.blend.
        elif checkpoint_name:
            source_state = room_dir / "scene_states" / checkpoint_name
            if source_state.exists():
                target_state = target_room / "scene_states" / checkpoint_name
                shutil.copytree(source_state, target_state)

                # Fix absolute paths in scene_state.json.
                _fix_paths_in_json_file(
                    json_path=target_state / "scene_state.json",
                    new_room_dir=target_room,
                    new_scene_dir=target_scene_dir,
                )

                # Fix absolute paths in scene.dmd.yaml (Drake directives).
                _fix_paths_in_yaml_file(
                    yaml_path=target_state / "scene.dmd.yaml",
                    new_room_dir=target_room,
                    new_scene_dir=target_scene_dir,
                )

        # Copy required asset directories.
        for asset_subdir in asset_dirs:
            source_assets = room_dir / "generated_assets" / asset_subdir
            if source_assets.exists():
                target_assets = target_room / "generated_assets" / asset_subdir
                shutil.copytree(source_assets, target_assets)

                # Fix absolute paths in asset_registry.json.
                asset_registry = target_assets / "asset_registry.json"
                if asset_registry.exists():
                    _fix_paths_in_json_file(
                        json_path=asset_registry,
                        new_room_dir=target_room,
                        new_scene_dir=target_scene_dir,
                    )

    console_logger.info(
        f"Copied checkpoint for {start_stage}: "
        f"checkpoint={checkpoint_name}, assets={asset_dirs}, "
        f"resume_furniture_from_render={furniture_render_resume_mode}"
    )


def _apply_runtime_task_prompt(
    house_layout: HouseLayout,
    prompt: str,
) -> bool:
    """Keep user-task provenance out of persisted StageBrief text.

    The floor-plan agent may receive a StageBrief-enhanced prompt, and its
    resulting ``RoomSpec.prompt`` is persisted with the reusable geometry.
    That text is useful while planning the floor plan, but it is not the
    immutable user task for later stage critics.  A single-room layout has an
    unambiguous mapping, so restore the current run's raw task there.  For a
    multi-room layout, preserve the individual room prompts rather than guess
    how a top-level prompt should be split across rooms.
    """
    task_prompt = str(prompt or "").strip()
    if not task_prompt:
        return False

    changed = False
    if house_layout.house_prompt != task_prompt:
        house_layout.house_prompt = task_prompt
        changed = True

    room_ids = list(house_layout.room_ids)
    if len(room_ids) != 1:
        return changed

    room_spec = house_layout.get_room_spec(room_ids[0])
    if room_spec is not None and room_spec.prompt != task_prompt:
        room_spec.prompt = task_prompt
        changed = True
    return changed


def _add_manipulands_with_cleanup(
    manipuland_agent: StatefulManipulandAgent,
    scene: RoomScene,
) -> None:
    """Run the manipuland stage without leaking its native server processes."""
    try:
        asyncio.run(manipuland_agent.add_manipulands(scene=scene))
    finally:
        manipuland_agent.cleanup()


def _restore_room_stage_checkpoint(
    *,
    scene: RoomScene,
    state: dict,
    room_prompt: str,
    intent_contract: dict | None,
) -> None:
    """Restore reusable geometry without inheriting a stale stage prompt."""
    scene.restore_from_state_dict(state)
    scene.text_description = room_prompt
    if intent_contract:
        setattr(scene, "scenebenchmark_intent_contract", intent_contract)
        scene.metadata["scenebenchmark_intent_contract"] = intent_contract


def _restore_furniture_render_checkpoint(
    *,
    scene: RoomScene,
    render_state_path: Path,
    room_prompt: str,
    intent_contract: dict[str, Any] | None,
) -> None:
    """Restore geometry while preserving the current replay's task contract."""
    with open(render_state_path) as f:
        state = json.load(f)
    _restore_room_stage_checkpoint(
        scene=scene,
        state=state,
        room_prompt=room_prompt,
        intent_contract=intent_contract,
    )


def _restore_rejected_furniture_checkpoint(
    *,
    scene: RoomScene,
    checkpoint_state_path: Path,
    room_prompt: str,
    intent_contract: dict[str, Any] | None,
    attempt: int,
) -> None:
    """Restore a rejected furniture candidate for a bounded SceneExpert retry."""
    context = (
        "SceneExpert rejected furniture checkpoint recovery failed: "
        f"stage=furniture attempt={attempt} path={checkpoint_state_path}"
    )
    if not checkpoint_state_path.is_file():
        raise FileNotFoundError(f"{context}: checkpoint is missing")
    try:
        state = json.loads(checkpoint_state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"{context}: checkpoint is unreadable") from error
    if not isinstance(state, dict):
        raise RuntimeError(f"{context}: checkpoint is not a scene-state object")

    try:
        _restore_room_stage_checkpoint(
            scene=scene,
            state=state,
            room_prompt=room_prompt,
            intent_contract=intent_contract,
        )
    except Exception as error:
        raise RuntimeError(f"{context}: checkpoint cannot be restored") from error
    if not _furniture_object_ids(scene):
        raise RuntimeError(f"{context}: checkpoint contains no furniture objects")


def _generate_room(
    room_id: str,
    room_prompt: str,
    room_geometry: RoomGeometry,
    room_dir: Path,
    logger: ConsoleLogger,
    cfg_dict: dict,
    start_stage: str = "furniture",
    stop_stage: str = "manipuland",
    house_layout: HouseLayout | None = None,
    render_gpu_id: int | None = None,
    scene_expert_hooks: "SceneExpertHookRunner | None" = None,
    scene_expert_retry_attempt: int = 0,
    stage_execution_attempts: dict[str, int] | None = None,
    stage_best_candidates: dict[str, dict[str, Any]] | None = None,
) -> RoomScene:
    """Generate a single room with furniture, wall/ceiling objects, and manipulands.

    This is the core room generation function used by both single-room and
    multi-room (house) modes. It receives a pre-generated RoomGeometry from the
    HouseLayout and handles furniture, wall object, ceiling object, and
    manipuland placement.

    The room geometry is generated at the house level (by the floor plan generator)
    and passed in here. This ensures consistent handling for both single-room
    and multi-room modes.

    Pipeline stages run in order: furniture → wall_mounted → ceiling_mounted → manipuland
    (floor_plan stage is handled at house level before calling this function)

    State is always saved after each stage for resumability:
    - After furniture: scene_after_furniture.json
    - After wall_mounted: scene_after_wall_objects.json
    - After ceiling_mounted: scene_after_ceiling_objects.json
    - After manipuland: scene_after_manipulands.json (via final_scene logging)

    Args:
        room_id: Unique identifier for the room (e.g., "main", "living_room").
        room_prompt: Text description for the room.
        room_geometry: Pre-generated RoomGeometry from HouseLayout.
        room_dir: Directory for room outputs (e.g., scene_000/room_main/).
        logger: Logger instance for saving outputs.
        cfg_dict: Configuration dictionary.
        start_stage: Stage to start from ("furniture", "wall_mounted",
            "ceiling_mounted", or "manipuland").
        stop_stage: Stage to stop after ("furniture", "wall_mounted",
            "ceiling_mounted", or "manipuland").
        house_layout: Optional HouseLayout for door/window export in SceneEval.
        render_gpu_id: GPU device ID for Blender rendering. When set, uses
            bubblewrap to isolate the BlenderServer to this GPU.
        scene_expert_retry_attempt: Explicit retry count after a SceneExpert
            verifier rejects the current stage checkpoint.

    Returns:
        RoomScene with furniture, wall/ceiling objects, and (optionally) manipulands.
    """
    room_start_time = time.time()
    if stage_execution_attempts is None:
        stage_execution_attempts = {}

    def stage_cfg(agent_config_key: str, stage: str) -> dict:
        """Give each real stage execution an isolated, monotonic attempt id."""
        attempt = stage_execution_attempts.get(stage, 0) + 1
        stage_execution_attempts[stage] = attempt
        resolved = dict(cfg_dict)
        agent_cfg = dict(cfg_dict[agent_config_key])
        agent_cfg["stage_execution_attempt"] = attempt
        resolved[agent_config_key] = agent_cfg
        return resolved

    if scene_expert_retry_attempt < 0:
        raise ValueError("scene_expert_retry_attempt must be non-negative")

    # Create scene and add walls and floor from room geometry.
    scene = RoomScene(
        room_geometry=room_geometry,
        scene_dir=room_dir,
        room_id=room_id,
        text_description=room_prompt,
        action_log_path=room_dir / "action_log.json",
        floor_plan_mode=cfg_dict["floor_plan_agent"]["mode"],
        tool_schema_version=(
            2 if cfg_dict["floor_plan_agent"]["mode"] == "polygon" else 1
        ),
    )
    intent_contract = cfg_dict.get("_scenebenchmark_intent_contract")
    if isinstance(intent_contract, dict) and intent_contract:
        setattr(scene, "scenebenchmark_intent_contract", intent_contract)
        scene.metadata["scenebenchmark_intent_contract"] = intent_contract
    for wall in room_geometry.walls:
        scene.add_object(wall)
    # Note: Floor is NOT added to scene.objects to avoid duplicate
    # collision geometry (room_geometry.sdf already contains floor).
    # Floor remains accessible via scene.room_geometry.floor for
    # manipuland placement queries.

    # Get stage index for comparison (room stages exclude floor_plan).
    # ["furniture", "wall_mounted", "ceiling_mounted", "manipuland"]
    room_stages = PIPELINE_STAGES[1:]
    start_idx = room_stages.index(start_stage) if start_stage in room_stages else 0
    pipeline_cfg = cfg_dict.get("experiment", {}).get("pipeline", {})
    furniture_render_resume_mode = _resolve_furniture_render_resume_mode(
        pipeline_cfg.get("resume_furniture_from_render"),
        legacy_initial_render=bool(
            pipeline_cfg.get("resume_furniture_from_initial_render", False)
        ),
    )
    if furniture_render_resume_mode and start_stage != "furniture":
        raise ValueError("furniture-render resume requires start_stage='furniture'")
    if furniture_render_resume_mode:
        render_state_path = (
            room_dir
            / "scene_states"
            / f"scene_from_furniture_{furniture_render_resume_mode}_render"
            / "scene_state.json"
        )
        if not render_state_path.exists():
            raise FileNotFoundError(
                "Cannot resume furniture from the selected render: missing "
                f"{render_state_path}"
            )
        _restore_furniture_render_checkpoint(
            scene=scene,
            render_state_path=render_state_path,
            room_prompt=room_prompt,
            intent_contract=(
                intent_contract if isinstance(intent_contract, dict) else None
            ),
        )
        console_logger.info(
            "Loaded %d objects from the %s furniture render checkpoint",
            len(scene.objects),
            furniture_render_resume_mode,
        )

    rejected_furniture_retry = (
        scene_expert_retry_attempt > 0 and start_stage == "furniture"
    )
    if rejected_furniture_retry:
        rejected_checkpoint_path = (
            room_dir / "scene_states" / "scene_after_furniture" / "scene_state.json"
        )
        _restore_rejected_furniture_checkpoint(
            scene=scene,
            checkpoint_state_path=rejected_checkpoint_path,
            room_prompt=room_prompt,
            intent_contract=(
                intent_contract if isinstance(intent_contract, dict) else None
            ),
            attempt=scene_expert_retry_attempt,
        )
        console_logger.info(
            "Restored rejected furniture checkpoint for SceneExpert retry %d: %s",
            scene_expert_retry_attempt,
            rejected_checkpoint_path,
        )

    # Load projection config (needed for furniture and final post-processing).
    projection_cfg = cfg_dict["experiment"]["projection"]

    # Furniture stage.
    if start_idx <= 0:  # Run furniture if starting from furniture or earlier.
        with custom_span("furniture_placement"):
            review_existing = (
                bool(furniture_render_resume_mode) or rejected_furniture_retry
            )
            action = (
                "Reviewing rejected furniture checkpoint "
                f"(SceneExpert retry {scene_expert_retry_attempt})"
                if rejected_furniture_retry
                else (
                    "Resuming furniture critique/repair from saved render "
                    f"({furniture_render_resume_mode})"
                    if furniture_render_resume_mode
                    else "Adding furniture to scene"
                )
            )
            console_logger.info(action)
            start_time = time.time()
            if scene_expert_hooks:
                scene_expert_hooks.pre_stage("furniture", scene)
                scene_expert_hooks.mark_stage_agent_invoked("furniture")
            furniture_agent = BaseExperiment.build_furniture_agent(
                cfg_dict=stage_cfg("furniture_agent", "furniture"),
                compatible_agents=(
                    IndoorSceneGenerationExperiment.compatible_furniture_agents
                ),
                logger=logger,
                house_layout=house_layout,
                render_gpu_id=render_gpu_id,
            )
            try:
                if os.getenv("SCENEEXPERT_NATURAL_VISIT_ROOT"):
                    from scenesmith.scene_expert.slow_memory.repair_boundaries import install

                    install(furniture_agent)
                try:
                    asyncio.run(
                        furniture_agent.add_furniture(
                            scene=scene,
                            review_existing=review_existing,
                            scene_expert_retry_attempt=(
                                stage_execution_attempts["furniture"] - 1
                            ),
                        )
                    )
                except Exception:
                    continuation = _checkpoint_degraded_continuation(
                        scene=scene, stage="furniture", cfg_dict=cfg_dict
                    )
                    if continuation is None:
                        raise
                    console_logger.warning(
                        "Continuing furniture stage from validated runtime checkpoint: %s",
                        continuation["failure"].get("error_type"),
                    )
                    _record_runtime_failure_continuation(
                        scene_expert_hooks, continuation
                    )
                end_time = time.time()
                console_logger.info(
                    f"Furniture added to room {room_id} in "
                    f"{timedelta(seconds=end_time - start_time)}"
                )

                pre_postprocess_hash = scene.content_hash()
                physically_validated_furniture_ids = None

                # Furniture post-processing (projection + simulation).
                if projection_cfg["enabled"] and projection_cfg["furniture"]["enabled"]:
                    furniture_cfg = projection_cfg["furniture"]
                    sim_cfg = projection_cfg["simulation"]

                    # Log pre-projection state for debugging.
                    logger.log_scene(scene=scene, name="furniture_only_pre_projection")

                    console_logger.info(
                        "Running furniture post-processing (projection + simulation)"
                    )
                    postprocess_start_time = time.time()

                    # Determine HTML output path for simulation.
                    furniture_sim_html_path = None
                    if sim_cfg.get("save_html", False):
                        furniture_sim_html_path = (
                            logger.output_dir
                            / "simulation"
                            / "furniture_simulation.html"
                        )

                    scene, projection_success, removed_ids = (
                        _run_furniture_physical_postprocessing(
                            scene=scene,
                            cfg_dict=cfg_dict,
                            simulation_html_path=furniture_sim_html_path,
                        )
                    )
                    physically_validated_furniture_ids = _furniture_object_ids(scene)
                    postprocess_end_time = time.time()
                    if removed_ids:
                        console_logger.info(
                            f"Removed {len(removed_ids)} fallen furniture item(s) "
                            f"during simulation: {removed_ids}"
                        )
                    if not projection_success:
                        console_logger.error(
                            "Furniture projection failed, keeping original positions"
                        )
                    else:
                        console_logger.info(
                            f"Furniture post-processing completed for room {room_id} "
                            f"in {postprocess_end_time - postprocess_start_time:.2f} "
                            "seconds"
                        )

                # Run every deterministic furniture guard before the canonical
                # render. This also catches relation-only changes when physical
                # projection itself was a no-op.
                try:
                    asyncio.run(
                        _apply_and_rescore_final_furniture_state(
                            furniture_agent=furniture_agent,
                            scene=scene,
                            cfg_dict=cfg_dict,
                            previous_scene_hash=pre_postprocess_hash,
                            physically_validated_furniture_ids=(
                                physically_validated_furniture_ids
                            ),
                        )
                    )
                except Exception as e:
                    console_logger.error(
                        "Failed to re-score post-processed furniture layout: %s",
                        e,
                        exc_info=True,
                    )
                    if _furniture_stage_hard_gate_enabled(cfg_dict):
                        raise
            finally:
                # Always cleanup server subprocesses after all furniture-stage
                # scoring/rendering that depends on the agent's Blender server.
                furniture_agent.cleanup()

        # Always save state after furniture stage (unconditional for resumability).
        from scenesmith.scene_expert.slow_memory.visit_receipts import reserve_native_checkpoint, seal_native_state

        checkpoint = room_dir / "scene_states/scene_after_furniture/scene_state.json"
        reserve_native_checkpoint(
            "returned", checkpoint,
            rejected_attempt=scene_expert_retry_attempt if rejected_furniture_retry else 0,
        )
        logger.log_scene(scene=scene, name="scene_after_furniture")
        _export_scene_blend_file(
            scene=scene,
            scene_dir=room_dir,
            cfg_dict=cfg_dict,
            name="scene_after_furniture",
        )
        console_logger.info("Saved furniture checkpoint (scene_after_furniture)")
        _commit_scene_expert_stage(
            hooks=scene_expert_hooks,
            stage="furniture",
            scene=scene,
            room_dir=room_dir,
            allow_degraded_quality=(_quality_failure_policy(cfg_dict) == "degraded"),
            stage_best_candidates=stage_best_candidates,
            logger=logger,
            room_prompt=room_prompt,
            intent_contract=(
                intent_contract if isinstance(intent_contract, dict) else None
            ),
        )
        seal_native_state("returned", checkpoint)
    elif start_idx == 1:
        # Starting from wall_objects - on SceneExpert retry preserve existing
        # wall placements incrementally when a valid candidate checkpoint exists.
        retry_wall_path = (
            _resolve_non_furniture_retry_checkpoint(room_dir, "wall_mounted")
            if scene_expert_retry_attempt > 0 and start_stage == "wall_mounted"
            else None
        )
        if retry_wall_path is not None:
            console_logger.info(
                "Restoring rejected wall_mounted candidate checkpoint for "
                "incremental SceneExpert retry %d: %s",
                scene_expert_retry_attempt,
                retry_wall_path,
            )
            with open(retry_wall_path) as f:
                wall_retry_state = json.load(f)
            _restore_room_stage_checkpoint(
                scene=scene,
                state=wall_retry_state,
                room_prompt=room_prompt,
                intent_contract=(
                    intent_contract if isinstance(intent_contract, dict) else None
                ),
            )
        else:
            console_logger.info(
                "Loading scene from saved furniture state for wall_objects"
            )
            furniture_state_path = (
                room_dir / "scene_states" / "scene_after_furniture" / "scene_state.json"
            )
            if not furniture_state_path.exists():
                raise FileNotFoundError(
                    f"Cannot start from 'wall_objects' stage: furniture state not found at "
                    f"{furniture_state_path}. Run with start_stage='furniture' first."
                )
            with open(furniture_state_path) as f:
                furniture_state = json.load(f)
            _restore_room_stage_checkpoint(
                scene=scene,
                state=furniture_state,
                room_prompt=room_prompt,
                intent_contract=(
                    intent_contract if isinstance(intent_contract, dict) else None
                ),
            )
        console_logger.info(
            f"Loaded {len(scene.objects)} objects for wall_objects stage"
        )

    # Check if we should stop after furniture stage.
    if stop_stage == "furniture":
        console_logger.info("Stopping after furniture stage as configured")
        return scene

    # Wall objects stage.
    if start_idx <= 1:  # Run wall_objects if starting from wall_objects or earlier.
        with custom_span("wall_object_placement"):
            console_logger.info("Adding wall-mounted objects to scene")
            start_time = time.time()

            # Load house_layout from parent directory (saved during floor plan stage).
            house_layout_path = room_dir.parent / "house_layout.json"
            if not house_layout_path.exists():
                raise FileNotFoundError(
                    f"Cannot run wall_objects stage: house_layout.json not found at "
                    f"{house_layout_path}. This should have been saved during floor "
                    f"plan generation."
                )
            with open(house_layout_path) as f:
                house_layout_dict = json.load(f)
            house_layout = HouseLayout.from_dict(
                house_layout_dict, house_dir=room_dir.parent
            )
            _sync_scene_room_geometry_from_layout(
                scene=scene,
                house_layout=house_layout,
                room_id=room_id,
            )

            if scene_expert_hooks:
                scene_expert_hooks.pre_stage("wall_mounted", scene)
                scene_expert_hooks.mark_stage_agent_invoked("wall_mounted")
            wall_agent = BaseExperiment.build_wall_agent(
                cfg_dict=stage_cfg("wall_agent", "wall_mounted"),
                compatible_agents=IndoorSceneGenerationExperiment.compatible_wall_agents,
                logger=logger,
                house_layout=house_layout,
                ceiling_height=scene.room_geometry.wall_height,
                wall_thickness=scene.room_geometry.wall_thickness,
                render_gpu_id=render_gpu_id,
            )
            try:
                try:
                    asyncio.run(wall_agent.add_wall_objects(scene=scene))
                except Exception:
                    continuation = _checkpoint_degraded_continuation(
                        scene=scene, stage="wall_mounted", cfg_dict=cfg_dict
                    )
                    if continuation is None:
                        raise
                    console_logger.warning(
                        "Continuing wall stage from validated runtime checkpoint: %s",
                        continuation["failure"].get("error_type"),
                    )
                    _record_runtime_failure_continuation(
                        scene_expert_hooks, continuation
                    )
                _apply_final_wall_functional_guards(scene=scene, cfg_dict=cfg_dict)
            finally:
                # Always cleanup server subprocesses.
                wall_agent.cleanup()
            end_time = time.time()
            console_logger.info(
                f"Wall objects added to room {room_id} in "
                f"{timedelta(seconds=end_time - start_time)}"
            )

        # Always save state after wall_objects stage (unconditional for resumability).
        logger.log_scene(scene=scene, name="scene_after_wall_objects")
        _export_scene_blend_file(
            scene=scene,
            scene_dir=room_dir,
            cfg_dict=cfg_dict,
            name="scene_after_wall_objects",
        )
        console_logger.info("Saved wall_objects checkpoint (scene_after_wall_objects)")
        _commit_scene_expert_stage(
            hooks=scene_expert_hooks,
            stage="wall_mounted",
            scene=scene,
            room_dir=room_dir,
            allow_degraded_quality=(_quality_failure_policy(cfg_dict) == "degraded"),
            stage_best_candidates=stage_best_candidates,
            logger=logger,
            room_prompt=room_prompt,
            intent_contract=(
                intent_contract if isinstance(intent_contract, dict) else None
            ),
        )
    elif start_idx == 2:
        # Starting from ceiling_mounted - preserve existing ceiling placements on
        # incremental SceneExpert retry when a candidate checkpoint exists.
        retry_ceiling_path = (
            _resolve_non_furniture_retry_checkpoint(room_dir, "ceiling_mounted")
            if scene_expert_retry_attempt > 0 and start_stage == "ceiling_mounted"
            else None
        )
        if retry_ceiling_path is not None:
            console_logger.info(
                "Restoring rejected ceiling_mounted candidate checkpoint for "
                "incremental SceneExpert retry %d: %s",
                scene_expert_retry_attempt,
                retry_ceiling_path,
            )
            with open(retry_ceiling_path) as f:
                ceiling_retry_state = json.load(f)
            _restore_room_stage_checkpoint(
                scene=scene,
                state=ceiling_retry_state,
                room_prompt=room_prompt,
                intent_contract=(
                    intent_contract if isinstance(intent_contract, dict) else None
                ),
            )
        else:
            console_logger.info("Loading scene from saved wall_objects state for ceiling")
            wall_objects_state_path = (
                room_dir / "scene_states" / "scene_after_wall_objects" / "scene_state.json"
            )
            if not wall_objects_state_path.exists():
                raise FileNotFoundError(
                    f"Cannot start from 'ceiling_mounted' stage: wall_objects state not "
                    f"found at {wall_objects_state_path}. Run with "
                    f"start_stage='wall_mounted' first."
                )
            with open(wall_objects_state_path) as f:
                wall_objects_state = json.load(f)
            _restore_room_stage_checkpoint(
                scene=scene,
                state=wall_objects_state,
                room_prompt=room_prompt,
                intent_contract=(
                    intent_contract if isinstance(intent_contract, dict) else None
                ),
            )
        console_logger.info(
            f"Loaded {len(scene.objects)} objects for ceiling_mounted stage"
        )

    # Check if we should stop after wall_mounted stage.
    if stop_stage == AgentType.WALL_MOUNTED.value:
        console_logger.info("Stopping after wall_mounted stage as configured")
        return scene

    # Ceiling objects stage.
    if start_idx <= 2:  # Run ceiling if starting from ceiling or earlier.
        with custom_span("ceiling_object_placement"):
            console_logger.info("Adding ceiling-mounted objects to scene")
            start_time = time.time()

            if scene_expert_hooks:
                scene_expert_hooks.pre_stage("ceiling_mounted", scene)
                scene_expert_hooks.mark_stage_agent_invoked("ceiling_mounted")
            ceiling_agent = BaseExperiment.build_ceiling_agent(
                cfg_dict=stage_cfg("ceiling_agent", "ceiling_mounted"),
                compatible_agents=(
                    IndoorSceneGenerationExperiment.compatible_ceiling_agents
                ),
                logger=logger,
                ceiling_height=room_geometry.wall_height,
                render_gpu_id=render_gpu_id,
            )
            try:
                try:
                    asyncio.run(ceiling_agent.add_ceiling_objects(scene=scene))
                except Exception:
                    continuation = _checkpoint_degraded_continuation(
                        scene=scene, stage="ceiling_mounted", cfg_dict=cfg_dict
                    )
                    if continuation is None:
                        raise
                    console_logger.warning(
                        "Continuing ceiling stage from validated runtime checkpoint: %s",
                        continuation["failure"].get("error_type"),
                    )
                    _record_runtime_failure_continuation(
                        scene_expert_hooks, continuation
                    )
            finally:
                # Always cleanup server subprocesses.
                ceiling_agent.cleanup()
            end_time = time.time()
            console_logger.info(
                f"Ceiling objects added to room {room_id} in "
                f"{timedelta(seconds=end_time - start_time)}"
            )

        # Always save state after ceiling stage (unconditional for resumability).
        logger.log_scene(scene=scene, name="scene_after_ceiling_objects")
        _export_scene_blend_file(
            scene=scene,
            scene_dir=room_dir,
            cfg_dict=cfg_dict,
            name="scene_after_ceiling_objects",
        )
        console_logger.info(
            "Saved ceiling_objects checkpoint (scene_after_ceiling_objects)"
        )
        _commit_scene_expert_stage(
            hooks=scene_expert_hooks,
            stage="ceiling_mounted",
            scene=scene,
            room_dir=room_dir,
            allow_degraded_quality=(_quality_failure_policy(cfg_dict) == "degraded"),
            stage_best_candidates=stage_best_candidates,
            logger=logger,
            room_prompt=room_prompt,
            intent_contract=(
                intent_contract if isinstance(intent_contract, dict) else None
            ),
        )
    else:
        # Starting from manipulands - preserve already-placed manipulands on
        # incremental SceneExpert retry when a candidate checkpoint exists so
        # repairing one missing item (e.g., succulent) never wipes valid items.
        retry_manip_path = (
            _resolve_non_furniture_retry_checkpoint(room_dir, "manipuland")
            if scene_expert_retry_attempt > 0 and start_stage == "manipuland"
            else None
        )
        if retry_manip_path is not None:
            console_logger.info(
                "Restoring rejected manipuland candidate checkpoint for "
                "incremental SceneExpert retry %d: %s",
                scene_expert_retry_attempt,
                retry_manip_path,
            )
            with open(retry_manip_path) as f:
                manip_retry_state = json.load(f)
            _restore_room_stage_checkpoint(
                scene=scene,
                state=manip_retry_state,
                room_prompt=room_prompt,
                intent_contract=(
                    intent_contract if isinstance(intent_contract, dict) else None
                ),
            )
        else:
            console_logger.info("Loading scene from saved ceiling_objects state")
            ceiling_objects_state_path = (
                room_dir
                / "scene_states"
                / "scene_after_ceiling_objects"
                / "scene_state.json"
            )
            if not ceiling_objects_state_path.exists():
                raise FileNotFoundError(
                    f"Cannot start from 'manipuland' stage: ceiling_objects state not "
                    f"found at {ceiling_objects_state_path}. Run with "
                    f"start_stage='ceiling_mounted' first."
                )
            with open(ceiling_objects_state_path) as f:
                ceiling_objects_state = json.load(f)
            _restore_room_stage_checkpoint(
                scene=scene,
                state=ceiling_objects_state,
                room_prompt=room_prompt,
                intent_contract=(
                    intent_contract if isinstance(intent_contract, dict) else None
                ),
            )
        console_logger.info(
            f"Loaded {len(scene.objects)} objects for manipuland stage"
        )

    # Check if we should stop after ceiling_mounted stage.
    if stop_stage == AgentType.CEILING_MOUNTED.value:
        console_logger.info("Stopping after ceiling_mounted stage as configured")
        return scene

    # Add manipulands.
    with custom_span("manipuland_placement"):
        console_logger.info("Adding manipulands to scene")
        start_time = time.time()
        if scene_expert_hooks:
            scene_expert_hooks.pre_stage("manipuland", scene)
            scene_expert_hooks.mark_stage_agent_invoked("manipuland")
        manipuland_agent = BaseExperiment.build_manipuland_agent(
            cfg_dict=stage_cfg("manipuland_agent", "manipuland"),
            compatible_agents=(
                IndoorSceneGenerationExperiment.compatible_manipuland_agents
            ),
            logger=logger,
            render_gpu_id=render_gpu_id,
        )
        try:
            _add_manipulands_with_cleanup(manipuland_agent, scene)
        except Exception:
            continuation = _checkpoint_degraded_continuation(
                scene=scene, stage="manipuland", cfg_dict=cfg_dict
            )
            if continuation is None:
                raise
            console_logger.warning(
                "Continuing manipuland stage from validated runtime checkpoint: %s",
                continuation["failure"].get("error_type"),
            )
            _record_runtime_failure_continuation(scene_expert_hooks, continuation)
        end_time = time.time()
        console_logger.info(
            f"Manipulands added to room {room_id} in "
            f"{timedelta(seconds=end_time - start_time)}"
        )

    # Final post-processing can be reached from a checkpoint resume. Reapply the
    # seating orientation guard so the final scene cannot inherit a backward seat.
    _apply_seating_orientation_guard(scene=scene, config=cfg_dict)

    # Final post-processing (projection + simulation).
    if projection_cfg["enabled"] and projection_cfg["final"]["enabled"]:
        final_cfg = projection_cfg["final"]
        sim_cfg = projection_cfg["simulation"]

        # Log pre-projection state for debugging.
        logger.log_scene(scene=scene, name="final_scene_pre_projection")

        console_logger.info("Running final post-processing (projection + simulation)")
        start_time = time.time()

        # Determine HTML output path for simulation.
        final_sim_html_path = None
        if sim_cfg.get("save_html", False):
            final_sim_html_path = (
                logger.output_dir / "simulation" / "final_simulation.html"
            )

        # Final post-processing: weld_furniture=True means only manipulands move.
        # Fallen furniture removal is not needed here (furniture is welded).
        # Get fallen manipuland config from manipuland_agent physics_validation.
        manipuland_physics_cfg = cfg_dict["manipuland_agent"]["physics_validation"]
        scene, projection_success, removed_ids = (
            apply_physical_feasibility_postprocessing(
                scene=scene,
                weld_furniture=True,
                projection_enabled=True,
                projection_influence_distance=final_cfg["influence_distance"],
                projection_solver_name=final_cfg["solver_name"],
                projection_iteration_limit=final_cfg["iteration_limit"],
                projection_time_limit_s=final_cfg["time_limit_s"],
                projection_xy_only=final_cfg["xy_only"],
                projection_fix_rotation=final_cfg["fix_rotation"],
                simulation_enabled=sim_cfg["enabled"],
                simulation_time_s=sim_cfg["simulation_time_s"],
                simulation_time_step_s=sim_cfg["time_step_s"],
                simulation_timeout_s=sim_cfg["timeout_s"],
                simulation_html_path=final_sim_html_path,
                remove_fallen_furniture=False,
                remove_fallen_manipulands=manipuland_physics_cfg[
                    "remove_fallen_manipulands"
                ],
                fallen_manipuland_floor_z=manipuland_physics_cfg[
                    "fallen_manipuland_floor_z"
                ],
                fallen_manipuland_near_floor_z=manipuland_physics_cfg[
                    "fallen_manipuland_near_floor_z"
                ],
                fallen_manipuland_z_displacement=manipuland_physics_cfg[
                    "fallen_manipuland_z_displacement"
                ],
            )
        )
        end_time = time.time()
        if removed_ids:
            console_logger.info(
                f"Removed {len(removed_ids)} fallen manipuland(s) during "
                f"final simulation: {removed_ids}"
            )
        if not projection_success:
            console_logger.error("Final projection failed, keeping original positions")
        else:
            console_logger.info(
                f"Final post-processing completed for room {room_id} in "
                f"{end_time - start_time:.2f} seconds"
            )

    # Log and export final scene.
    logger.log_scene(scene=scene, name="final_scene")
    _export_scene_blend_file(
        scene=scene, scene_dir=room_dir, cfg_dict=cfg_dict, name="final_scene"
    )
    _write_final_critic_report(scene, room_dir, cfg_dict)
    _commit_scene_expert_stage(
        hooks=scene_expert_hooks,
        stage="manipuland",
        scene=scene,
        room_dir=room_dir,
        allow_degraded_quality=(_quality_failure_policy(cfg_dict) == "degraded"),
        stage_best_candidates=stage_best_candidates,
        logger=logger,
        room_prompt=room_prompt,
        intent_contract=(
            intent_contract if isinstance(intent_contract, dict) else None
        ),
    )

    # Export to SceneEval format if enabled.
    sceneeval_cfg = cfg_dict["experiment"]["sceneeval_export"]
    if sceneeval_cfg["enabled"]:
        export_config = SceneEvalExportConfig(
            asset_id_prefix=sceneeval_cfg["asset_id_prefix"]
        )
        exporter = SceneEvalExporter(
            scene=scene,
            scene_dir=room_dir,
            config=export_config,
            house_layout=house_layout,
        )
        exporter.export()

    console_logger.info(
        f"Room {room_id} generation completed successfully in "
        f"{timedelta(seconds=time.time() - room_start_time)}"
    )

    return scene


def _run_sequential_room_generation(
    house_layout: HouseLayout,
    logger: ConsoleLogger,
    cfg_dict: dict,
    start_stage: str,
    stop_stage: str,
    render_gpu_id: int | None = None,
    scene_expert_hooks: "SceneExpertHookRunner | None" = None,
) -> dict[str, RoomScene]:
    """Generate rooms sequentially (existing behavior).

    Args:
        house_layout: HouseLayout containing room specs and geometries.
        logger: Logger for output routing.
        cfg_dict: Configuration dictionary.
        start_stage: Stage to start from.
        stop_stage: Stage to stop after.
        render_gpu_id: GPU device ID for Blender rendering. When set, uses
            bubblewrap to isolate the BlenderServer to this GPU.
        scene_expert_hooks: Optional SceneExpert hook runner for pre/post-stage
            hooks (memory retrieval, StageBrief injection, verification, tracing).

    Returns:
        Dictionary mapping room_id to RoomScene.
    """
    rooms: dict[str, RoomScene] = {}
    for room_id in house_layout.room_ids:
        room_spec = house_layout.get_room_spec(room_id)
        room_geometry = house_layout.get_room_geometry(room_id)
        if room_geometry is None:
            raise RuntimeError(f"Room geometry not generated for room '{room_id}'")

        with custom_span(f"room_{room_id}_generation"):
            with logger.room_context(room_id) as room_dir:
                console_logger.info(f"Generating room '{room_id}': {room_spec.prompt}")
                retry_start_stage = start_stage
                retry_count = 0
                stage_execution_attempts: dict[str, int] = {}
                stage_best_candidates: dict[str, dict[str, Any]] = {}
                while True:
                    try:
                        room_scene = _generate_room(
                            room_id=room_id,
                            room_prompt=room_spec.prompt,
                            room_geometry=room_geometry,
                            room_dir=room_dir,
                            logger=logger,
                            cfg_dict=cfg_dict,
                            start_stage=retry_start_stage,
                            stop_stage=stop_stage,
                            house_layout=house_layout,
                            render_gpu_id=render_gpu_id,
                            scene_expert_hooks=scene_expert_hooks,
                            scene_expert_retry_attempt=retry_count,
                            stage_execution_attempts=stage_execution_attempts,
                            stage_best_candidates=stage_best_candidates,
                        )
                        break
                    except SceneExpertStageCommitError as error:
                        if not error.retryable:
                            raise
                        retry_count += 1
                        if retry_count > 8:
                            raise RuntimeError(
                                "SceneExpert stage retry guard exceeded for "
                                f"{error.stage} in room '{room_id}'"
                            ) from error
                        retry_start_stage = error.stage
                        console_logger.warning(
                            "Re-running SceneExpert-rejected stage %s for room %s "
                            "from its prior checkpoint (retry %d): %s",
                            error.stage,
                            room_id,
                            retry_count,
                            error.reason,
                        )
                rooms[room_id] = room_scene
    return rooms


@astra_worker
def _generate_floor_plan_worker(
    prompt: str,
    scene_dir: str,
    cfg_dict: dict,
    experiment_run_id: str | None,
    render_gpu_id: int | None = None,
    reservation_manifest: dict | None = None,
) -> None:
    """Run floor plan generation in isolated subprocess.

    This function runs in a separate process to ensure all fork-unsafe state
    (SQLiteSession locks, tracing threads) is destroyed when the subprocess
    exits, before we fork room workers.

    Args:
        prompt: Scene description prompt.
        scene_dir: Path to scene output directory (as string).
        cfg_dict: Configuration dictionary.
        experiment_run_id: Unique ID for this experiment run.
        render_gpu_id: GPU device ID for Blender rendering. When set, uses
            bubblewrap to isolate the BlenderServer to this GPU.
    """
    # Reset any SDK state inherited via fork (defense in depth).
    _reset_inherited_sdk_state()
    _configure_reasoning_persistence_for_worker(cfg_dict)

    faulthandler.enable()

    scene_path = Path(scene_dir)
    logger = ConsoleLogger(output_dir=scene_path)

    # Use FileLoggingContext to capture floor plan logs to scene.log.
    log_path = scene_path / "scene.log"
    with FileLoggingContext(log_file_path=log_path, suppress_stdout=True):
        console_logger.info(f"Floor plan worker started for scene: {scene_dir}")

        # Create trace metadata for this floor plan generation.
        floor_plan_mode = cfg_dict["floor_plan_agent"]["mode"]
        trace_metadata = {
            "scene_dir": scene_dir,
            "prompt": prompt,
            "floor_plan_mode": floor_plan_mode,
            "tool_schema_version": 2 if floor_plan_mode == "polygon" else 1,
        }
        if experiment_run_id:
            trace_metadata["experiment_run_id"] = experiment_run_id

        with trace(workflow_name="floor_plan_generation", metadata=trace_metadata):
            with custom_span("floor_plan_generation"):
                floor_plan_agent = BaseExperiment.build_floor_plan_agent(
                    cfg_dict=cfg_dict,
                    compatible_agents=(
                        IndoorSceneGenerationExperiment.compatible_floor_plan_agents
                    ),
                    logger=logger,
                    render_gpu_id=render_gpu_id,
                    reservation_manifest=reservation_manifest,
                )
                try:
                    house_layout = asyncio.run(
                        floor_plan_agent.generate_house_layout(
                            prompt=prompt,
                            output_dir=scene_path / "floor_plans",
                        )
                    )
                finally:
                    floor_plan_agent.cleanup()

                # Save to disk for parent to load.
                house_layout_path = scene_path / "house_layout.json"
                with open(house_layout_path, "w") as f:
                    json.dump(house_layout.to_dict(scene_dir=scene_path), f, indent=2)
                if reservation_manifest is not None:
                    manifest_path = scene_path / "floor_plan_reservation_manifest.json"
                    with manifest_path.open("w", encoding="utf-8") as stream:
                        json.dump(reservation_manifest, stream, indent=2)
                    from scenesmith.floor_plan_agents.reservation_validator import (
                        validate_floor_plan_reservations,
                    )

                    reservation_validation = validate_floor_plan_reservations(
                        house_layout, reservation_manifest
                    )
                    validation_path = (
                        scene_path / "floor_plan_reservation_validation.json"
                    )
                    with validation_path.open("w", encoding="utf-8") as stream:
                        json.dump(
                            {
                                "passed": reservation_validation.passed,
                                "future_capacity": reservation_validation.future_capacity,
                                "opening_budget": reservation_validation.opening_budget,
                                "issues": reservation_validation.issues,
                                "advisories": reservation_validation.advisories,
                            },
                            stream,
                            indent=2,
                        )
                console_logger.info(f"Saved house layout to {house_layout_path}")


def _generate_room_worker(
    room_id: str,
    room_prompt: str,
    room_geometry_dict: dict,
    room_dir: str,
    cfg_dict: dict,
    start_stage: str,
    stop_stage: str,
    scene_id: int,
    experiment_run_id: str | None = None,
    house_layout_dict: dict | None = None,
    render_gpu_id: int | None = None,
) -> dict:
    """Worker function for parallel room generation.

    Runs in a subprocess. All args must be picklable (no Path, no complex objects).

    Note on tracing: Room traces are INDEPENDENT from parent scene trace because
    ProcessPoolExecutor creates separate processes. We include scene_id in metadata
    to enable correlation via trace queries.

    Args:
        room_id: Unique identifier for the room.
        room_prompt: Text description for the room.
        room_geometry_dict: Serialized RoomGeometry dictionary.
        room_dir: Path to room output directory (as string).
        cfg_dict: Configuration dictionary.
        start_stage: Stage to start from.
        stop_stage: Stage to stop after.
        scene_id: Parent scene ID for trace correlation.
        experiment_run_id: Unique ID for this experiment run.
        house_layout_dict: Optional serialized HouseLayout for door/window export.
        render_gpu_id: GPU device ID for Blender rendering. When set, uses
            bubblewrap to isolate the BlenderServer to this GPU.

    Returns:
        Dict containing scene_state and metadata for reconstruction.
    """
    # Reset any SDK state inherited via fork (defense in depth).
    _reset_inherited_sdk_state()
    _configure_reasoning_persistence_for_worker(cfg_dict)

    room_dir_path = Path(room_dir)

    faulthandler.enable()

    log_path = room_dir_path / "room.log"

    # Create logger for this room (logs to file, not stdout).
    room_logger = ConsoleLogger(output_dir=room_dir_path)

    # Reconstruct RoomGeometry from serialized dict.
    room_geometry = RoomGeometry.from_dict(room_geometry_dict, scene_dir=room_dir_path)

    # Reconstruct HouseLayout from serialized dict (if provided).
    house_layout = None
    if house_layout_dict:
        house_layout = HouseLayout.from_dict(
            house_layout_dict, house_dir=room_dir_path.parent
        )

    # Use FileLoggingContext to capture logs to room.log.
    with FileLoggingContext(log_file_path=log_path, suppress_stdout=True):
        console_logger.info(
            f"Worker started for room '{room_id}' with room prompt '{room_prompt}'"
        )

        # Create trace metadata for this room.
        trace_metadata = {
            "room_id": room_id,
            "parent_scene_id": f"scene_{scene_id:03d}",
            "experiment_name": cfg_dict["name"],
            "room_dir": str(room_dir_path),
            "room_prompt": room_prompt,
            "floor_plan_mode": cfg_dict["floor_plan_agent"]["mode"],
            "tool_schema_version": (
                2 if cfg_dict["floor_plan_agent"]["mode"] == "polygon" else 1
            ),
        }
        if experiment_run_id:
            trace_metadata["experiment_run_id"] = experiment_run_id

        with trace(
            workflow_name=f"scene_{scene_id:03d}_room_{room_id}",
            metadata=trace_metadata,
        ):
            room_scene = _generate_room(
                room_id=room_id,
                room_prompt=room_prompt,
                room_geometry=room_geometry,
                room_dir=room_dir_path,
                logger=room_logger,
                cfg_dict=cfg_dict,
                start_stage=start_stage,
                stop_stage=stop_stage,
                house_layout=house_layout,
                render_gpu_id=render_gpu_id,
            )

        console_logger.info(f"Worker completed for room '{room_id}'")

    # Return serializable result for cross-process transfer.
    return {
        "scene_state": room_scene.to_state_dict(),
        "room_id": room_scene.room_id,
        "text_description": room_scene.text_description,
    }


def _reconstruct_room_scene(worker_result: dict, scene_dir: Path) -> RoomScene:
    """Reconstruct RoomScene from worker result dict.

    Args:
        worker_result: Dict containing scene_state from worker.
        scene_dir: Path to room directory for path resolution.

    Returns:
        Reconstructed RoomScene.
    """
    scene_state = worker_result["scene_state"]

    # Reconstruct RoomGeometry first (needed for RoomScene constructor).
    room_geometry = RoomGeometry.from_dict(
        scene_state["room_geometry"], scene_dir=scene_dir
    )

    # Create RoomScene with required fields.
    room_scene = RoomScene(
        room_geometry=room_geometry,
        scene_dir=scene_dir,
        room_id=worker_result["room_id"],
        text_description=worker_result.get("text_description", ""),
        action_log_path=scene_dir / "action_log.json",
        floor_plan_mode=scene_state.get("floor_plan_mode", "room"),
        tool_schema_version=scene_state.get("tool_schema_version", 1),
    )

    # Restore objects and other state.
    room_scene.restore_from_state_dict(scene_state)

    return room_scene


def _run_parallel_room_generation(
    house_layout: HouseLayout,
    output_dir: Path,
    cfg_dict: dict,
    start_stage: str,
    stop_stage: str,
    max_workers: int,
    scene_id: int,
    experiment_run_id: str | None = None,
    render_gpu_id: int | None = None,
) -> dict[str, RoomScene]:
    """Generate rooms in parallel with fault tolerance.

    Uses isolated processes per room instead of a shared executor pool.
    This ensures that if one room crashes, other rooms continue running.

    Args:
        house_layout: HouseLayout containing room specs and geometries.
        output_dir: Base output directory for the scene.
        cfg_dict: Configuration dictionary.
        start_stage: Stage to start from.
        stop_stage: Stage to stop after.
        max_workers: Maximum number of concurrent room processes.
        scene_id: Scene identifier for trace correlation.
        experiment_run_id: Unique ID for this experiment run.
        render_gpu_id: GPU device ID for Blender rendering. When set, uses
            bubblewrap to isolate the BlenderServer to this GPU.

    Returns:
        Dictionary mapping room_id to RoomScene.

    Raises:
        RuntimeError: If any room generation fails.
    """
    console_logger.info("Running room generation in parallel")

    # Build task list.
    tasks: list[tuple[str, Callable, dict]] = []
    room_dirs: dict[str, Path] = {}
    for room_id in house_layout.room_ids:
        room_spec = house_layout.get_room_spec(room_id)
        room_geometry = house_layout.get_room_geometry(room_id)
        if room_geometry is None:
            raise RuntimeError(f"Room geometry not generated for room '{room_id}'")

        # Create room directory (must exist before worker starts).
        room_dir = output_dir / f"room_{room_id}"
        room_dir.mkdir(parents=True, exist_ok=True)
        room_dirs[room_id] = room_dir

        console_logger.info(f"Queued room '{room_id}' (logs → {room_dir / 'room.log'})")

        kwargs = {
            "room_id": room_id,
            "room_prompt": room_spec.prompt,
            "room_geometry_dict": room_geometry.to_dict(scene_dir=room_dir),
            "room_dir": str(room_dir),
            "cfg_dict": cfg_dict,
            "start_stage": start_stage,
            "stop_stage": stop_stage,
            "scene_id": scene_id,
            "experiment_run_id": experiment_run_id,
            "house_layout_dict": house_layout.to_dict(scene_dir=output_dir),
            "render_gpu_id": render_gpu_id,
        }
        tasks.append((room_id, _generate_room_worker, kwargs))

    # Run with fault tolerance and get return values.
    results = run_parallel_isolated(
        tasks=tasks, max_workers=max_workers, return_values=True
    )

    # Reconstruct RoomScenes from worker results.
    rooms: dict[str, RoomScene] = {}
    failures: list[tuple[str, str]] = []
    for room_id, (success, result_or_error) in results.items():
        room_dir = room_dirs[room_id]
        if success:
            rooms[room_id] = _reconstruct_room_scene(
                worker_result=result_or_error, scene_dir=room_dir
            )
            console_logger.info(f"Room '{room_id}' completed successfully")
        else:
            console_logger.error(f"Room '{room_id}' failed: {result_or_error}")
            failures.append((room_id, result_or_error))

    if failures:
        error_msg = "; ".join(f"Room '{rid}': {err}" for rid, err in failures)
        raise RuntimeError(f"Room generation failures: {error_msg}")

    return rooms


class IndoorSceneGenerationExperiment(BaseExperiment):
    """An experiment that generates indoor scenes."""

    compatible_floor_plan_agents = {
        "stateful_floor_plan_agent": StatefulFloorPlanAgent,
        # Dataset-specific Hydra profile. It inherits the stateful agent
        # configuration and only switches the geometry mode/constraints.
        "polygon_promptgen_v3_4": StatefulFloorPlanAgent,
    }
    compatible_furniture_agents = {
        "stateful_furniture_agent": StatefulFurnitureAgent,
    }
    compatible_manipuland_agents = {
        "stateful_manipuland_agent": StatefulManipulandAgent,
    }
    compatible_wall_agents = {
        "stateful_wall_agent": StatefulWallAgent,
    }
    compatible_ceiling_agents = {
        "stateful_ceiling_agent": StatefulCeilingAgent,
    }

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg=cfg)
        self.geometry_server: GeometryGenerationServer | None = None
        self.hssd_server: HssdRetrievalServer | None = None
        self.objaverse_server: ObjaverseRetrievalServer | None = None
        self.articulated_server: ArticulatedRetrievalServer | None = None
        self.materials_server: MaterialsRetrievalServer | None = None

    def __del__(self):
        """Ensure servers are stopped when experiment is destroyed."""
        if self.geometry_server and self.geometry_server.is_running():
            console_logger.warning("Stopping geometry server in destructor")
            try:
                self.geometry_server.stop()
            except Exception as e:
                console_logger.error(
                    f"Failed to stop geometry server in destructor: {e}"
                )

        if self.hssd_server and self.hssd_server.is_running():
            console_logger.warning("Stopping HSSD server in destructor")
            try:
                self.hssd_server.stop()
            except Exception as e:
                console_logger.error(f"Failed to stop HSSD server in destructor: {e}")

        if self.articulated_server and self.articulated_server.is_running():
            console_logger.warning("Stopping articulated server in destructor")
            try:
                self.articulated_server.stop()
            except Exception as e:
                console_logger.error(
                    f"Failed to stop articulated server in destructor: {e}"
                )

        if self.materials_server and self.materials_server.is_running():
            console_logger.warning("Stopping materials server in destructor")
            try:
                self.materials_server.stop()
            except Exception as e:
                console_logger.error(
                    f"Failed to stop materials server in destructor: {e}"
                )

    def _start_geometry_server(self) -> None:
        """Start geometry generation server (if general_asset_source == 'generated')."""
        # Only start if at least one agent uses generated strategy.
        furniture_uses_generated = (
            self.cfg.furniture_agent.asset_manager.general_asset_source == "generated"
        )
        manipuland_uses_generated = (
            self.cfg.manipuland_agent.asset_manager.general_asset_source == "generated"
        )

        if not (furniture_uses_generated or manipuland_uses_generated):
            return

        # Get server configuration from experiment config.
        server_config = self.cfg.experiment.geometry_generation_server

        # Determine backend - use furniture agent config (they should match).
        backend = self.cfg.furniture_agent.asset_manager.get("backend", "hunyuan3d")

        # Prepare SAM3D config if using SAM3D backend.
        sam3d_config = None
        if backend == "sam3d":
            sam3d_cfg = self.cfg.furniture_agent.asset_manager.sam3d
            sam3d_config = {
                "sam3_checkpoint": str(sam3d_cfg.sam3_checkpoint),
                "sam3d_checkpoint": str(sam3d_cfg.sam3d_checkpoint),
            }

        console_logger.info(
            f"Starting geometry generation server ({backend}) on "
            f"{server_config.host}:{server_config.port}"
        )

        self.geometry_server = GeometryGenerationServer(
            host=server_config.host,
            port=server_config.port,
            backend=backend,
            sam3d_config=sam3d_config,
            log_file=self.output_dir / "experiment.log",
        )

        self.geometry_server.start()
        self.geometry_server.wait_until_ready(timeout_s=30.0)
        console_logger.info("Geometry generation server ready")

    def _stop_geometry_server(self) -> None:
        """Stop the geometry generation server."""
        if self.geometry_server and self.geometry_server.is_running():
            console_logger.info("Stopping geometry generation server...")
            self.geometry_server.stop()
            console_logger.info("Geometry generation server stopped")
            self.geometry_server = None

    def _start_hssd_server(self) -> None:
        """Start HSSD retrieval server (if general_asset_source == 'hssd')."""
        # Only start if at least one agent uses HSSD strategy.
        furniture_uses_hssd = (
            self.cfg.furniture_agent.asset_manager.general_asset_source == "hssd"
        )
        manipuland_uses_hssd = (
            self.cfg.manipuland_agent.asset_manager.general_asset_source == "hssd"
        )
        wall_uses_hssd = (
            self.cfg.wall_agent.asset_manager.general_asset_source == "hssd"
        )
        ceiling_uses_hssd = (
            self.cfg.ceiling_agent.asset_manager.general_asset_source == "hssd"
        )

        if not (
            furniture_uses_hssd
            or manipuland_uses_hssd
            or wall_uses_hssd
            or ceiling_uses_hssd
        ):
            return

        # Get server configuration from experiment config.
        server_config = self.cfg.experiment.hssd_retrieval_server
        # Get HSSD data configuration from asset manager config.
        hssd_config = self.cfg.furniture_agent.asset_manager.hssd

        retrieval_device = _get_retrieval_gpu_device()
        console_logger.info(
            f"Starting HSSD retrieval server on "
            f"{server_config.host}:{server_config.port} "
            f"(CLIP device: {retrieval_device or 'default'})"
        )

        self.hssd_server = HssdRetrievalServer(
            host=server_config.host,
            port=server_config.port,
            preload_retriever=True,  # Always preload CLIP for consistent performance.
            hssd_data_path=str(hssd_config.data_path),
            hssd_preprocessed_path=str(hssd_config.preprocessed_path),
            hssd_retrieval_backend=str(
                getattr(hssd_config, "retrieval_backend", "clip")
            ),
            hssd_top_k=hssd_config.use_top_k,
            hssd_zvec_collection_path=(
                str(hssd_config.zvec.collection_path)
                if "zvec" in hssd_config and hssd_config.zvec is not None
                else None
            ),
            hssd_embedding_base_url=(
                str(hssd_config.zvec.base_url)
                if "zvec" in hssd_config and hssd_config.zvec is not None
                else None
            ),
            hssd_embedding_dimension=(
                int(hssd_config.zvec.embedding_dimension)
                if "zvec" in hssd_config and hssd_config.zvec is not None
                else 2048
            ),
            clip_device=retrieval_device,
        )

        self.hssd_server.start()
        # Longer timeout for CLIP loading.
        self.hssd_server.wait_until_ready(timeout_s=60.0)
        console_logger.info("HSSD retrieval server ready")

    def _stop_hssd_server(self) -> None:
        """Stop the HSSD retrieval server."""
        if self.hssd_server and self.hssd_server.is_running():
            console_logger.info("Stopping HSSD retrieval server...")
            self.hssd_server.stop()
            console_logger.info("HSSD retrieval server stopped")
            self.hssd_server = None

    def _start_objaverse_server(self) -> None:
        """Start Objaverse retrieval server (if general_asset_source == 'objaverse')."""
        # Only start if at least one agent uses objaverse strategy.
        furniture_uses_objaverse = (
            self.cfg.furniture_agent.asset_manager.general_asset_source == "objaverse"
        )
        manipuland_uses_objaverse = (
            self.cfg.manipuland_agent.asset_manager.general_asset_source == "objaverse"
        )
        wall_uses_objaverse = (
            self.cfg.wall_agent.asset_manager.general_asset_source == "objaverse"
        )
        ceiling_uses_objaverse = (
            self.cfg.ceiling_agent.asset_manager.general_asset_source == "objaverse"
        )

        if not (
            furniture_uses_objaverse
            or manipuland_uses_objaverse
            or wall_uses_objaverse
            or ceiling_uses_objaverse
        ):
            return

        # Get server configuration from experiment config.
        server_config = self.cfg.experiment.objaverse_retrieval_server
        # Get Objaverse data configuration from asset manager config.
        objaverse_config = self.cfg.furniture_agent.asset_manager.objaverse

        retrieval_device = _get_retrieval_gpu_device()
        console_logger.info(
            f"Starting Objaverse retrieval server on "
            f"{server_config.host}:{server_config.port} "
            f"(CLIP device: {retrieval_device or 'default'})"
        )

        self.objaverse_server = ObjaverseRetrievalServer(
            host=server_config.host,
            port=server_config.port,
            preload_retriever=True,
            objaverse_data_path=str(objaverse_config.data_path),
            objaverse_preprocessed_path=str(objaverse_config.preprocessed_path),
            objaverse_top_k=objaverse_config.use_top_k,
            clip_device=retrieval_device,
        )

        self.objaverse_server.start()
        # Longer timeout for CLIP loading.
        self.objaverse_server.wait_until_ready(timeout_s=60.0)
        console_logger.info("Objaverse retrieval server ready")

    def _stop_objaverse_server(self) -> None:
        """Stop the Objaverse retrieval server."""
        if self.objaverse_server and self.objaverse_server.is_running():
            console_logger.info("Stopping Objaverse retrieval server...")
            self.objaverse_server.stop()
            console_logger.info("Objaverse retrieval server stopped")
            self.objaverse_server = None

    def _start_articulated_server(self) -> None:
        """Start articulated retrieval server (if articulated strategy is enabled)."""
        # Check if articulated strategy is enabled for any agent.
        furniture_articulated_enabled = (
            self.cfg.furniture_agent.asset_manager.router.strategies.articulated.enabled
        )
        manipuland_articulated_enabled = (
            self.cfg.manipuland_agent.asset_manager.router.strategies.articulated.enabled
        )
        wall_articulated_enabled = (
            self.cfg.wall_agent.asset_manager.router.strategies.articulated.enabled
        )
        ceiling_articulated_enabled = (
            self.cfg.ceiling_agent.asset_manager.router.strategies.articulated.enabled
        )

        if not (
            furniture_articulated_enabled
            or manipuland_articulated_enabled
            or wall_articulated_enabled
            or ceiling_articulated_enabled
        ):
            return

        # Get server configuration from experiment config.
        server_config = self.cfg.experiment.articulated_retrieval_server

        # Get articulated data configuration from furniture agent config.
        articulated_config = self.cfg.furniture_agent.asset_manager.articulated

        retrieval_device = _get_retrieval_gpu_device()
        console_logger.info(
            f"Starting articulated retrieval server on "
            f"{server_config.host}:{server_config.port} "
            f"(CLIP device: {retrieval_device or 'default'})"
        )

        self.articulated_server = ArticulatedRetrievalServer(
            host=server_config.host,
            port=server_config.port,
            preload_retriever=True,  # Always preload CLIP for consistent performance.
            articulated_config=articulated_config,
            clip_device=retrieval_device,
        )

        self.articulated_server.start()
        # Longer timeout for CLIP loading.
        self.articulated_server.wait_until_ready(timeout_s=60.0)
        console_logger.info("Articulated retrieval server ready")

    def _stop_articulated_server(self) -> None:
        """Stop the articulated retrieval server."""
        if self.articulated_server and self.articulated_server.is_running():
            console_logger.info("Stopping articulated retrieval server...")
            self.articulated_server.stop()
            console_logger.info("Articulated retrieval server stopped")
            self.articulated_server = None

    def _start_materials_server(self) -> None:
        """Start materials retrieval server."""
        materials_enabled_paths = (
            "floor_plan_agent.materials.use_retrieval_server",
            "furniture_agent.asset_manager.router.strategies.thin_covering.enabled",
            "manipuland_agent.asset_manager.router.strategies.thin_covering.enabled",
            "wall_agent.asset_manager.router.strategies.thin_covering.enabled",
            "ceiling_agent.asset_manager.router.strategies.thin_covering.enabled",
        )
        if not any(
            _get_config_bool(self.cfg, path) for path in materials_enabled_paths
        ):
            console_logger.info(
                "Materials retrieval disabled by config; skipping materials server"
            )
            return

        # Get server configuration from experiment config.
        server_config = self.cfg.experiment.materials_retrieval_server

        retrieval_device = _get_retrieval_gpu_device()
        console_logger.info(
            f"Starting materials retrieval server on "
            f"{server_config.host}:{server_config.port} "
            f"(CLIP device: {retrieval_device or 'default'})"
        )

        self.materials_server = MaterialsRetrievalServer(
            host=server_config.host,
            port=server_config.port,
            preload_retriever=True,  # Always preload CLIP for consistent performance.
            materials_config=server_config,  # Pass DictConfig directly.
            clip_device=retrieval_device,
        )

        self.materials_server.start()
        # Longer timeout for CLIP loading.
        self.materials_server.wait_until_ready(timeout_s=60.0)
        console_logger.info("Materials retrieval server ready")

    def _stop_materials_server(self) -> None:
        """Stop the materials retrieval server."""
        if self.materials_server and self.materials_server.is_running():
            console_logger.info("Stopping materials retrieval server...")
            self.materials_server.stop()
            console_logger.info("Materials retrieval server stopped")
            self.materials_server = None

    @staticmethod
    @astra_worker
    def _generate_single_scene(
        prompt: str,
        scene_id: int,
        output_dir: Path,
        cfg_dict: dict,
        capture_logs: bool = False,
        experiment_run_id: str | None = None,
        render_gpu_id: int | None = None,
        attempt: int = 1,
    ) -> None:
        """Generate a single scene (static method for parallel execution).

        Pipeline stages run in order:
        floor_plan → furniture → wall_mounted → ceiling_mounted → manipulands
        Use config pipeline.start_stage and pipeline.stop_stage to control execution.

        Args:
            prompt: Scene description.
            scene_id: Scene identifier.
            output_dir: Base output directory for the experiment.
            cfg_dict: Configuration as dictionary.
            capture_logs: If True, suppress stdout and only write to file.
            experiment_run_id: Unique ID for this experiment run.
            render_gpu_id: GPU device ID for Blender rendering. When set, uses
                bubblewrap to isolate the BlenderServer to this GPU.
            attempt: One-based clean-process attempt number for this scene.
        """
        # Reset any SDK state inherited via fork (defense in depth).
        _reset_inherited_sdk_state()
        _configure_reasoning_persistence_for_worker(cfg_dict)
        quality_failure_policy = _configure_stage_quality_gates(cfg_dict)

        faulthandler.enable()

        scene_generation_start_time = time.time()
        scene_started_at = (
            datetime.fromtimestamp(scene_generation_start_time).astimezone().isoformat()
        )

        # Create scene directory.
        scene_dir = output_dir / f"scene_{scene_id:03d}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        (scene_dir / _SCENE_SUCCESS_MARKER).unlink(missing_ok=True)
        (scene_dir / _SCENE_DEGRADED_MARKER).unlink(missing_ok=True)
        _write_scene_status(
            output_dir=output_dir,
            scene_id=scene_id,
            prompt=prompt,
            status="running",
            attempt=attempt,
            run_id=experiment_run_id,
            started_at=scene_started_at,
        )

        # Always create log file.
        log_path = scene_dir / "scene.log"

        # Log start message before potential suppression.
        if capture_logs:
            console_logger.info(
                f"Scene {scene_id:03d} started (logs → {log_path})\n"
                f"Prompt: {prompt}"
            )
        else:
            console_logger.info(
                f"Scene {scene_id:03d} started (debug mode)\nPrompt: {prompt}"
            )

        # Create a logger for this scene.
        logger = ConsoleLogger(output_dir=scene_dir)
        scene_expert_hooks = None
        quality_degraded = False
        runtime_degraded_provenance: list[dict[str, Any]] = []

        # Get pipeline stage configuration.
        pipeline_cfg = cfg_dict["experiment"]["pipeline"]
        start_stage = pipeline_cfg["start_stage"]
        stop_stage = pipeline_cfg["stop_stage"]

        # Validate stages.
        if start_stage not in PIPELINE_STAGES:
            raise ValueError(
                f"Invalid start_stage '{start_stage}'. "
                f"Valid options: {PIPELINE_STAGES}"
            )
        if stop_stage not in PIPELINE_STAGES:
            raise ValueError(
                f"Invalid stop_stage '{stop_stage}'. "
                f"Valid options: {PIPELINE_STAGES}"
            )

        start_idx = PIPELINE_STAGES.index(start_stage)
        stop_idx = PIPELINE_STAGES.index(stop_stage)
        if start_idx > stop_idx:
            raise ValueError(
                f"start_stage '{start_stage}' cannot be after stop_stage '{stop_stage}'"
            )

        console_logger.info(
            f"Pipeline: start_stage='{start_stage}', stop_stage='{stop_stage}'"
        )

        # Handle resume from checkpoint if resume_from_path is specified.
        resume_from_path = pipeline_cfg.get("resume_from_path")
        furniture_render_resume_mode = _resolve_furniture_render_resume_mode(
            pipeline_cfg.get("resume_furniture_from_render"),
            legacy_initial_render=bool(
                pipeline_cfg.get("resume_furniture_from_initial_render", False)
            ),
        )
        if furniture_render_resume_mode and start_stage != "furniture":
            raise ValueError("furniture-render resume requires start_stage='furniture'")
        if furniture_render_resume_mode and not resume_from_path:
            raise ValueError("furniture-render resume requires resume_from_path")
        if resume_from_path and start_stage != "floor_plan":
            source_experiment_dir = Path(resume_from_path)
            if not source_experiment_dir.exists():
                raise FileNotFoundError(
                    f"resume_from_path does not exist: {resume_from_path}"
                )
            _copy_checkpoint_for_stage(
                source_scene_dir=source_experiment_dir / f"scene_{scene_id:03d}",
                target_scene_dir=scene_dir,
                start_stage=start_stage,
                resume_furniture_from_render=furniture_render_resume_mode,
            )

        with FileLoggingContext(log_file_path=log_path, suppress_stdout=capture_logs):
            try:
                # Create trace metadata for this scene.
                trace_metadata = {
                    "scene_id": f"scene_{scene_id:03d}",
                    "experiment_name": cfg_dict["name"],
                    "scene_dir": str(scene_dir),
                    "prompt": prompt,
                    "floor_plan_mode": cfg_dict["floor_plan_agent"]["mode"],
                    "tool_schema_version": (
                        2 if cfg_dict["floor_plan_agent"]["mode"] == "polygon" else 1
                    ),
                }
                if experiment_run_id:
                    trace_metadata["experiment_run_id"] = experiment_run_id

                console_logger.info(f"Generating scene for prompt: {prompt}")

                # Single trace wraps entire scene generation (floor plan + rooms).
                with trace(
                    workflow_name=f"scene_{scene_id:03d}_generation",
                    metadata=trace_metadata,
                ):
                    # Build SceneExpert hook runner before floor_plan so fast
                    # memory and StageBrief can guide the house-level layout too.
                    from scenesmith.scene_expert.hooks import build_hook_runner

                    scene_expert_hooks = build_hook_runner(
                        prompt=prompt,
                        scene_id=scene_id,
                        output_dir=output_dir,
                        cfg_dict=cfg_dict,
                        scene_started_at=scene_started_at,
                    )
                    floor_plan_prompt = prompt
                    if scene_expert_hooks and start_stage == "floor_plan":
                        floor_plan_prompt = scene_expert_hooks.pre_floor_plan()
                    floor_plan_manifest = (
                        scene_expert_hooks.floor_plan_reservation_manifest
                        if scene_expert_hooks
                        else None
                    )

                    # Stage 1: Floor plan generation (or load from saved state).
                    if start_stage == "floor_plan":
                        if scene_expert_hooks:
                            scene_expert_hooks.mark_stage_agent_invoked("floor_plan")
                        # Run floor plan in subprocess to isolate fork-unsafe SDK
                        # state (SQLiteSession locks, tracing threads). The subprocess
                        # saves results to disk and exits cleanly before we fork room
                        # workers.
                        console_logger.info(
                            "Generating house layout (in isolated subprocess)"
                        )
                        layout_start_time = time.time()

                        # Run floor plan generation in isolated subprocess.
                        results = run_parallel_isolated(
                            tasks=[
                                (
                                    "floor_plan",
                                    _generate_floor_plan_worker,
                                    {
                                        "prompt": floor_plan_prompt,
                                        "scene_dir": str(scene_dir),
                                        "cfg_dict": cfg_dict,
                                        "experiment_run_id": experiment_run_id,
                                        "render_gpu_id": render_gpu_id,
                                        "reservation_manifest": floor_plan_manifest,
                                    },
                                )
                            ],
                            max_workers=1,
                        )

                        # Check for failure.
                        success, error = results["floor_plan"]
                        if not success:
                            raise RuntimeError(f"Floor plan generation failed: {error}")

                        # Load result from disk (subprocess saved it).
                        house_layout_path = scene_dir / "house_layout.json"
                        with open(house_layout_path) as f:
                            house_layout_dict = json.load(f)
                        house_layout = HouseLayout.from_dict(
                            house_layout_dict, house_dir=scene_dir
                        )

                        layout_end_time = time.time()
                        console_logger.info(
                            f"House layout generated in "
                            f"{timedelta(seconds=layout_end_time - layout_start_time)}"
                        )
                        if scene_expert_hooks:
                            scene_expert_hooks.post_floor_plan(scene_dir)
                    else:
                        # Load house layout from saved state.
                        house_layout_path = scene_dir / "house_layout.json"
                        if not house_layout_path.exists():
                            raise FileNotFoundError(
                                f"Cannot start from '{start_stage}' stage: "
                                f"house_layout.json not found at {house_layout_path}. "
                                "Run with start_stage='floor_plan' first."
                            )
                        console_logger.info(
                            f"Loading house layout from {house_layout_path}"
                        )
                        with open(house_layout_path) as f:
                            house_layout_dict = json.load(f)
                        house_layout = HouseLayout.from_dict(
                            house_layout_dict, house_dir=scene_dir
                        )

                    # A floor-plan StageBrief may have been serialized into
                    # ``house_layout.room_specs[*].prompt``.  Restore the raw
                    # task for an unambiguous single-room run before any
                    # downstream stage or critic reads that text.
                    if _apply_runtime_task_prompt(house_layout, prompt):
                        with open(house_layout_path, "w", encoding="utf-8") as f:
                            json.dump(
                                house_layout.to_dict(scene_dir=scene_dir),
                                f,
                                indent=2,
                            )
                        console_logger.info(
                            "Restored runtime task prompt in house layout provenance"
                        )

                    # Check if we should stop after floor_plan stage.
                    if stop_stage == "floor_plan":
                        console_logger.info(
                            "Stopping after floor_plan stage as configured"
                        )
                        if scene_expert_hooks:
                            verify_report = scene_expert_hooks.finalize(
                                final_scene_path=str(scene_dir)
                            )
                            if not verify_report.deterministic_pass:
                                if quality_failure_policy == "strict":
                                    raise SceneQualityFailureError(
                                        "floor_plan",
                                        "SceneExpert deterministic verification "
                                        "failed; refusing to mark scene successful",
                                    )
                                quality_degraded = True
                                console_logger.warning(
                                    "SceneExpert floor-plan verification failed; "
                                    "preserving degraded output"
                                )
                        console_logger.info(
                            "Scene generation completed successfully in "
                            f"{timedelta(seconds=time.time() - scene_generation_start_time)}"
                        )
                        _write_scene_completion(
                            output_dir=output_dir,
                            scene_id=scene_id,
                            prompt=prompt,
                            attempt=attempt,
                            degraded=quality_degraded,
                            run_id=experiment_run_id,
                        )
                        return

                    # Stages 2-4: Furniture, wall objects, and manipulands (per-room).
                    # Determine room-level start/stop stages.
                    room_start_stage = (
                        "furniture" if start_stage == "floor_plan" else start_stage
                    )
                    room_stop_stage = stop_stage

                    # Generate rooms (parallel or sequential based on config).
                    parallel_rooms = pipeline_cfg["parallel_rooms"]
                    max_parallel_rooms = pipeline_cfg["max_parallel_rooms"]
                    num_rooms = len(house_layout.room_ids)

                    # Only use parallel if enabled, max_workers > 1, and multiple rooms.
                    use_parallel = (
                        parallel_rooms and max_parallel_rooms > 1 and num_rooms > 1
                    )
                    if scene_expert_hooks and use_parallel:
                        console_logger.warning(
                            "SceneExpert hooks are per-scene and not thread-safe for "
                            "parallel room generation; disabling parallel_rooms for "
                            "this scene."
                        )
                        use_parallel = False

                    if use_parallel:
                        rooms = _run_parallel_room_generation(
                            house_layout=house_layout,
                            output_dir=scene_dir,
                            cfg_dict=cfg_dict,
                            start_stage=room_start_stage,
                            stop_stage=room_stop_stage,
                            max_workers=max_parallel_rooms,
                            scene_id=scene_id,
                            experiment_run_id=experiment_run_id,
                            render_gpu_id=render_gpu_id,
                        )
                    else:
                        rooms = _run_sequential_room_generation(
                            house_layout=house_layout,
                            logger=logger,
                            cfg_dict=cfg_dict,
                            start_stage=room_start_stage,
                            stop_stage=room_stop_stage,
                            render_gpu_id=render_gpu_id,
                            scene_expert_hooks=scene_expert_hooks,
                        )

                    runtime_degraded_provenance = [
                        dict(provenance)
                        for room in rooms.values()
                        for provenance in [
                            (
                                getattr(room, "metadata", {}).get(
                                    "scenesmith_runtime_degraded"
                                )
                                if isinstance(getattr(room, "metadata", None), dict)
                                else None
                            )
                        ]
                        if isinstance(provenance, dict)
                    ]
                    if runtime_degraded_provenance:
                        quality_degraded = True

                    # Build HouseScene from generated rooms.
                    house_scene = HouseScene(layout=house_layout, rooms=rooms)

                    # Assemble house with intermediate snapshots filtered by object type.
                    # Each snapshot includes objects from completed stages only.
                    # Note: Thin coverings keep their agent's object_type (FURNITURE,
                    # WALL_MOUNTED, MANIPULAND) so they're included automatically.
                    snapshots = [
                        ("combined_house_after_furniture", [ObjectType.FURNITURE]),
                        (
                            "combined_house_after_wall_objects",
                            [ObjectType.FURNITURE, ObjectType.WALL_MOUNTED],
                        ),
                        (
                            "combined_house_after_ceiling",
                            [
                                ObjectType.FURNITURE,
                                ObjectType.WALL_MOUNTED,
                                ObjectType.CEILING_MOUNTED,
                            ],
                        ),
                        ("combined_house", None),  # Final: all objects.
                    ]

                    # Map stop_stage to number of snapshots to create.
                    stage_to_count = {
                        "furniture": 1,
                        AgentType.WALL_MOUNTED.value: 2,
                        AgentType.CEILING_MOUNTED.value: 3,
                    }
                    snapshot_count = stage_to_count.get(stop_stage, len(snapshots))

                    from scenesmith.scene_expert.slow_memory.visit_receipts import reserve_native_checkpoint, seal_native_state

                    checkpoint = scene_dir / "combined_house/house_state.json"
                    for name, types in snapshots[:snapshot_count]:
                        if name == "combined_house":
                            reserve_native_checkpoint("final", checkpoint)
                        house_scene.assemble(
                            cfg=cfg_dict, output_name=name, include_object_types=types
                        )

                    if snapshot_count == len(snapshots):
                        seal_native_state("final", checkpoint)
                        from scenesmith.scene_expert.astra.capture import delivery
                        delivery(checkpoint)

                    if os.getenv("SCENEEXPERT_GROUP_DEPLOY") == "1" and snapshot_count == len(snapshots):
                        from scenesmith.scene_expert.group_scene import measure_final_group

                        measure_final_group(scene_dir, rooms, cfg_dict)

                    # Verify only after canonical artifacts exist. Deterministic
                    # quality rejection must never erase the evidence needed to
                    # diagnose or render the terminal scene.
                    if scene_expert_hooks:
                        verify_report = scene_expert_hooks.finalize(
                            final_scene_path=str(scene_dir / "combined_house")
                        )
                        _raise_for_non_degradable_final_blockers(verify_report)
                        if not verify_report.deterministic_pass:
                            targeted_replay = _is_targeted_manipuland_replay(
                                cfg_dict=cfg_dict,
                                start_stage=start_stage,
                                stop_stage=stop_stage,
                            )
                            if (
                                quality_failure_policy == "strict"
                                and not targeted_replay
                            ):
                                raise SceneQualityFailureError(
                                    "final_scene",
                                    "SceneExpert deterministic verification failed; "
                                    "refusing to mark scene successful",
                                )
                            quality_degraded = True
                            reason = (
                                "targeted manipuland replay"
                                if targeted_replay
                                else "degraded quality policy"
                            )
                            console_logger.warning(
                                "SceneExpert deterministic verification failed; "
                                "preserving final artifacts under %s",
                                reason,
                            )

                    console_logger.info(
                        "Scene generation completed successfully in "
                        f"{timedelta(seconds=time.time() - scene_generation_start_time)}"
                    )

            except Exception as e:
                if scene_expert_hooks:
                    try:
                        scene_expert_hooks.finalize_failure(
                            error=str(e),
                            error_type=type(e).__name__,
                        )
                    except Exception as hook_error:
                        # Additive diagnostics must never replace main's original
                        # exception or change its success/failure semantics.
                        console_logger.warning(
                            "SceneExpert failure finalization failed: %s",
                            hook_error,
                        )
                        scene_expert_hooks.save_partial_trace(error=str(e))
                _write_scene_status(
                    output_dir=output_dir,
                    scene_id=scene_id,
                    prompt=prompt,
                    status="failed",
                    attempt=attempt,
                    run_id=experiment_run_id,
                    error=str(e),
                    failure=_scene_failure_record(e, attempt=attempt),
                )
                console_logger.error(f"Scene generation failed: {e}")
                raise

        _write_scene_completion(
            output_dir=output_dir,
            scene_id=scene_id,
            prompt=prompt,
            attempt=attempt,
            degraded=quality_degraded,
            run_id=experiment_run_id,
            degraded_provenance=runtime_degraded_provenance,
        )

    def _run_serial_generation(
        self,
        prompts_with_ids: list[tuple[int, str]],
        cfg_dict: dict,
        experiment_run_id: str,
    ) -> list[dict[str, Any]]:
        """Run scenes in YAML order, each in a fresh isolated process."""
        console_logger.info(
            "Running scene generation serially with per-scene process isolation"
        )
        failed_scenes: list[tuple[int, str]] = []
        recorded_failures: list[dict[str, Any]] = []
        for scene_id, prompt in prompts_with_ids:
            try:
                recorded_failures.extend(
                    self._run_isolated_scene_generation(
                        prompts_with_ids=[(scene_id, prompt)],
                        cfg_dict=cfg_dict,
                        experiment_run_id=experiment_run_id,
                        num_workers=1,
                        capture_logs=False,
                    )
                )
            except RuntimeError as error:
                console_logger.error(
                    f"Scene {scene_id:03d} failed; continuing serial batch: {error}"
                )
                failed_scenes.append((scene_id, str(error)))

        if failed_scenes:
            failure_details = "\n".join(
                f"  - scene_{scene_id:03d}: {error}"
                for scene_id, error in failed_scenes
            )
            raise RuntimeError(
                f"{len(failed_scenes)}/{len(prompts_with_ids)} scene(s) failed:\n"
                f"{failure_details}"
            )
        return recorded_failures

    def _run_parallel_generation(
        self,
        prompts_with_ids: list[tuple[int, str]],
        cfg_dict: dict,
        experiment_run_id: str,
        num_workers: int,
    ) -> list[dict[str, Any]]:
        """Run scene generation in parallel with fault tolerance.

        Uses isolated processes per scene instead of a shared executor pool.
        This ensures that if one scene crashes (e.g., GPU OOM), other scenes
        continue running unaffected.

        Raises:
            RuntimeError: If any scene generation fails.
        """
        console_logger.info(
            f"Running scene generation with {num_workers} isolated workers"
        )
        return self._run_isolated_scene_generation(
            prompts_with_ids=prompts_with_ids,
            cfg_dict=cfg_dict,
            experiment_run_id=experiment_run_id,
            num_workers=num_workers,
            capture_logs=True,
        )

    def _run_isolated_scene_generation(
        self,
        prompts_with_ids: list[tuple[int, str]],
        cfg_dict: dict,
        experiment_run_id: str,
        num_workers: int,
        capture_logs: bool,
    ) -> list[dict[str, Any]]:
        """Run complete scene tasks with clean-process retry semantics."""
        scene_failure_policy = _scene_failure_policy(cfg_dict)
        retry_budget = max(
            0, int(cfg_dict["experiment"].get("scene_retry_attempts", 1))
        )

        gpu_allocator = RenderGPUAllocator()
        pending: dict[str, tuple[int, str, int]] = {}
        for scene_id, prompt in prompts_with_ids:
            render_gpu_id = gpu_allocator.allocate()
            task_id = f"scene_{scene_id:03d}"
            pending[task_id] = (scene_id, prompt, render_gpu_id)
            console_logger.info(f"Queued {task_id} (GPU {render_gpu_id}): {prompt}")

        final_results: dict[str, dict[str, Any]] = {}
        attempt = 1
        while pending:
            tasks: list[tuple[str, Callable, dict]] = []
            for task_id, (scene_id, prompt, render_gpu_id) in pending.items():
                kwargs = {
                    "prompt": prompt,
                    "scene_id": scene_id,
                    "output_dir": self.output_dir,
                    "cfg_dict": cfg_dict,
                    "capture_logs": capture_logs,
                    "experiment_run_id": experiment_run_id,
                    "render_gpu_id": render_gpu_id,
                    "attempt": attempt,
                }
                tasks.append(
                    (
                        task_id,
                        IndoorSceneGenerationExperiment._generate_single_scene,
                        kwargs,
                    )
                )

            results = run_parallel_isolated(tasks=tasks, max_workers=num_workers)
            retry_pending: dict[str, tuple[int, str, int]] = {}
            for task_id, metadata in pending.items():
                scene_id, prompt, _ = metadata
                success, result_or_error = results[task_id]
                if success:
                    final_results[task_id] = {"success": True}
                    console_logger.info(f"Completed {task_id} on attempt {attempt}")
                    continue

                error = str(result_or_error)
                status_path = (
                    self.output_dir / f"scene_{scene_id:03d}" / _SCENE_STATUS_FILENAME
                )
                status_payload, status_error = _read_scene_status_payload(
                    output_dir=self.output_dir,
                    scene_id=scene_id,
                )
                status_is_terminal = (
                    isinstance(status_payload, dict)
                    and status_payload.get("status") == "failed"
                )
                if status_payload is None and status_path.exists():
                    console_logger.error(status_error)
                elif not status_is_terminal:
                    fallback_failure = _worker_failure_record(
                        error[-8000:],
                        attempt=attempt,
                        status_error=(
                            status_error or "worker returned no failed status"
                        ),
                    )
                    _write_scene_status(
                        output_dir=self.output_dir,
                        scene_id=scene_id,
                        prompt=prompt,
                        status="failed",
                        attempt=attempt,
                        run_id=experiment_run_id,
                        error=error[-8000:],
                        failure=fallback_failure,
                    )
                    status_payload, status_error = _read_scene_status_payload(
                        output_dir=self.output_dir,
                        scene_id=scene_id,
                    )
                can_retry = _is_retryable_scene_failure(
                    status_payload,
                    scene_id=scene_id,
                    attempt=attempt,
                    retry_budget=retry_budget,
                    run_id=experiment_run_id,
                )
                if can_retry:
                    archive_path = _archive_failed_scene_attempt(
                        output_dir=self.output_dir,
                        scene_id=scene_id,
                        attempt=attempt,
                    )
                    console_logger.warning(
                        f"{task_id} failed with a transient/native error; "
                        f"retrying in a fresh process ({attempt}/{retry_budget}). "
                        f"Partial output archived at {archive_path}"
                    )
                    retry_pending[task_id] = metadata
                else:
                    final_results[task_id] = {
                        "success": False,
                        "scene_id": scene_id,
                        "attempt": attempt,
                        "error": error,
                        "status": status_payload,
                        "status_error": status_error,
                        "status_path": status_path,
                    }
                    console_logger.error(
                        f"{task_id} failed permanently after attempt {attempt}: {error}"
                    )

            pending = retry_pending
            attempt += 1

        failed_scenes = [
            result for result in final_results.values() if not result["success"]
        ]
        return _apply_scene_failure_policy(
            policy=scene_failure_policy,
            failures=failed_scenes,
            total_scenes=len(prompts_with_ids),
            run_id=experiment_run_id,
        )

    def generate_scenes(self) -> None:
        """Generate scenes with parallel support."""
        # Load prompts from CSV or YAML config.
        csv_path = self.cfg.experiment.csv_path
        if csv_path:
            prompts_with_ids = _load_prompts_from_csv(csv_path)
            console_logger.info(
                f"Loaded {len(prompts_with_ids)} prompts from CSV: {csv_path}"
            )
        else:
            prompts = self.cfg.experiment.prompts
            prompts_with_ids = list(enumerate(prompts))

        num_workers = min(self.cfg.experiment.num_workers, len(prompts_with_ids))

        # Online memory banks and their numpy indexes are shared across scenes.
        # Until writes use per-scene deltas followed by a parent-side merge,
        # concurrent harness_memory/full scenes can interleave JSONL updates or
        # retrieve a stale index. Preserve correctness by serializing those
        # modes; disabled/harness_only experiments remain scene-parallel.
        from scenesmith.scene_expert.config_utils import resolve_component_flags

        resolved_cfg = OmegaConf.to_container(self.cfg, resolve=True)
        component_flags = resolve_component_flags(resolved_cfg)
        shared_memory_writes = (
            component_flags["memory_writer"] or component_flags["stage_working_memory"]
        )
        if num_workers > 1 and shared_memory_writes:
            console_logger.warning(
                "Enabled memory writers use a shared online memory bank; "
                "forcing experiment.num_workers=1"
            )
            num_workers = 1

        # Get pipeline stage configuration.
        pipeline_cfg = self.cfg.experiment.pipeline
        start_stage = pipeline_cfg.start_stage
        stop_stage = pipeline_cfg.stop_stage
        parallel_rooms = pipeline_cfg.parallel_rooms

        # Validate mutual exclusion: parallel scenes vs parallel rooms.
        if parallel_rooms and num_workers > 1:
            raise ValueError(
                "Cannot use both parallel rooms and parallel scenes. "
                "Set num_workers=1 to use parallel_rooms, or set parallel_rooms=false."
            )

        # Generate experiment run ID for trace filtering.
        experiment_run_id = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )

        console_logger.info(f"Starting scene generation with {num_workers} workers")
        console_logger.info(f"Processing {len(prompts_with_ids)} scenes")
        console_logger.info(f"Experiment run ID: {experiment_run_id}")
        console_logger.info(
            f"Pipeline stages: start='{start_stage}', stop='{stop_stage}'"
        )

        # Convert config to dictionary for static method.
        cfg_dict = OmegaConf.to_container(self.cfg, resolve=True)
        _quality_failure_policy(cfg_dict)
        _runtime_failure_policy(cfg_dict)
        scene_failure_policy = _scene_failure_policy(cfg_dict)
        console_logger.info("Scene failure policy: %s", scene_failure_policy)

        try:
            # Start GPU servers (CUDA init happens here).
            self._start_geometry_server()
            self._start_hssd_server()
            self._start_objaverse_server()
            self._start_articulated_server()
            self._start_materials_server()

            if num_workers == 1:
                recorded_failures = self._run_serial_generation(
                    prompts_with_ids=prompts_with_ids,
                    cfg_dict=cfg_dict,
                    experiment_run_id=experiment_run_id,
                )
            else:
                recorded_failures = self._run_parallel_generation(
                    prompts_with_ids=prompts_with_ids,
                    cfg_dict=cfg_dict,
                    experiment_run_id=experiment_run_id,
                    num_workers=num_workers,
                )

            if recorded_failures:
                console_logger.warning(
                    "Scene batch reached terminal state with %d recorded failure(s)",
                    len(recorded_failures),
                )
            else:
                console_logger.info("All scenes completed")

            # Log clear completion message.
            console_logger.info("=" * 60)
            if recorded_failures:
                console_logger.warning("SCENE BATCH FINISHED WITH RECORDED FAILURES")
            else:
                console_logger.info(bold_green("ALL SCENES COMPLETED!"))
            console_logger.info("=" * 60)
            console_logger.info(yellow("Press Ctrl+C to exit the script."))
            console_logger.info("=" * 60)

        finally:
            # Stop GPU servers.
            self._stop_materials_server()
            self._stop_articulated_server()
            self._stop_objaverse_server()
            self._stop_hssd_server()
            self._stop_geometry_server()

    def evaluate_scenes(self) -> None:
        """
        Evaluate previously generated scenes.
        """
        raise NotImplementedError
