"""Base class for stateful agents using planner/designer/critic workflow.

This module provides the shared framework for all design agents (floor plan,
furniture, wall, manipuland), extracting the common multi-agent architecture
while allowing domain-specific customization through abstract methods and
subclass-defined tools.
"""

import copy
import json
import logging
import os
import shutil
import time

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import yaml

from agents import (
    Agent,
    FunctionTool,
    ModelSettings,
    RunConfig,
    Runner,
    RunResult,
    SQLiteSession,
    ToolsToFinalOutputResult,
    function_tool,
)
from agents.memory.session import Session
from agents.models.openai_provider import OpenAIProvider
from agents.model_settings import Reasoning
from agents.exceptions import MaxTurnsExceeded
from omegaconf import DictConfig
from openai import BadRequestError, Timeout

from scenesmith.agent_utils.action_logger import log_scene_action
from scenesmith.agent_utils.checkpoint_state import initialize_checkpoint_attributes
from scenesmith.agent_utils.furniture_safety import (
    FurnitureSafetyController,
    HardStateEvaluation,
)
from scenesmith.agent_utils.intra_turn_image_filter import IntraTurnImageFilter
from scenesmith.agent_utils.physics_tools import check_physics_violations
from scenesmith.agent_utils.placement_noise import PlacementNoiseMode
from scenesmith.agent_utils.room import AgentType
from scenesmith.agent_utils.scoring import (
    CategoryScore,
    CeilingCritiqueWithScores,
    CritiqueWithScores,
    FurnitureCritiqueWithScores,
    ManipulandCritiqueWithScores,
    WallCritiqueWithScores,
    compute_total_score,
    format_score_deltas_for_planner,
    log_agent_response,
    log_critique_scores,
    scores_to_dict,
)
from scenesmith.agent_utils.stage_working_memory import StageWorkingMemory
from scenesmith.scene_expert.context_bundle import build_stage_context_bundle
from scenesmith.scene_expert.routing_dispatch import async_dispatch_hooks, repair_model_for, routed_invocation
from scenesmith.scene_expert.slow_memory.paired_wire import (
    capture_wire,
    client_options,
    wrap_pair_provider,
)
from scenesmith.agent_utils.thinking import (
    chat_api_reasoning_effort,
    chat_template_kwargs_from_effort,
    openrouter_extra_body,
    prepend_text_thinking_directive,
    thinking_directive_from_effort,
)
from scenesmith.agent_utils.turn_trimming_session import TurnTrimmingSession
from scenesmith.prompts import prompt_registry
from scenesmith.scenebenchmark_critic import evaluate_room_scene
from scenesmith.scenebenchmark_critic.config import critic_config_from_any
from scenesmith.scenebenchmark_critic.furniture_relation_repair import (
    unresolved_furniture_relation_failures,
)
from scenesmith.scenebenchmark_critic.prompt_context import format_agent_prompt_context
from scenesmith.utils.logging import BaseLogger
from scenesmith.utils.openai import (
    ReasoningPersistenceAsyncOpenAIClient,
    encode_image_to_base64,
    reasoning_persistence_context,
    resolve_reasoning_provider,
)

console_logger = logging.getLogger(__name__)


def _is_context_overflow_bad_request(exc: BaseException) -> bool:
    """Recognize the provider's context-limit errors, not arbitrary HTTP 400s."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status != 400 and not (status is None and isinstance(exc, BadRequestError)):
        return False
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    if not isinstance(body, dict):
        body = {}
    codes = (getattr(exc, "code", None), body.get("code"), body.get("type"))
    return any(
        code in ("context_length_exceeded", "exceed_context_size_error")
        for code in codes
    ) or any(
        marker in str(body.get("message") or exc).lower()
        for marker in ("exceeds the available context size", "context_length_exceeded")
    )


async def _run_routed_agent(owner: "BaseStatefulAgent", *, role: str, event: str, **kwargs):
    if (os.getenv("SCENEEXPERT_GROUP_OUTPUT") and role == "planner"
            and owner.agent_type.value == "furniture"):
        from scenesmith.scene_expert.group_capture import record_planner
        return await record_planner(_invoke_routed_agent, owner, role=role, event=event, **kwargs)
    if (os.getenv("SCENEEXPERT_GROUP_OUTPUT") and role == "designer"
            and owner.agent_type.value == "furniture"):
        if os.getenv("SCENEEXPERT_GROUP_DEPLOY") == "1":
            from scenesmith.scene_expert.group_scene import deploy
            return await deploy(_invoke_routed_agent,owner,role=role,event=event,**kwargs)
        from scenesmith.scene_expert.group_capture import capture_designer

        return await capture_designer(_invoke_routed_agent, owner, role=role, event=event, **kwargs)
    return await _invoke_routed_agent(owner, role=role, event=event, **kwargs)


async def _invoke_routed_agent(
    owner: "BaseStatefulAgent",
    *,
    role: str,
    event: str,
    run_config: RunConfig | None = None,
    **runner_kwargs: Any,
) -> tuple[RunResult, str | None]:
    """Bind the logical SDK invocation while preserving normal agent execution."""
    if run_config is None:
        run_config = owner._create_run_config(role=role, event=event)
    if not os.getenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT"):
        return await Runner.run(run_config=run_config, **runner_kwargs), None
    model = repair_model_for(owner.agent_type.value, role, event)
    if model is not None:
        # RunConfig overrides the named agent model for this invocation alone.
        # Keep the caller's provider, image filters and turn settings.
        from dataclasses import replace
        run_config = replace(run_config, model=model)
    with routed_invocation(
        owner.logger.output_dir, stage=owner.agent_type.value, role=role, event=event
    ) as decision_id:
        if (os.getenv("SCENEEXPERT_NATURAL_VISIT_ROOT") and owner.agent_type.value == "furniture"
                and role == "designer" and event in ("request_initial_design", "request_design_change")):
            from scenesmith.scene_expert.slow_memory.repair_edits import journal_edits
            root = Path(os.environ["SCENEEXPERT_ROUTING_CAPTURE_ROOT"])
            launch = json.loads((root / "policy_run_receipt.json").read_bytes())
            case = launch["target"]["case_id"]
            if event == "request_design_change":
                runner_kwargs["starting_agent"] = journal_edits(
                    runner_kwargs["starting_agent"], getattr(owner, "scene", None),
                    root / "application_dispatch" / case, decision_id,
                )
            if "q4_visit" in launch:
                from scenesmith.scene_expert.qwen4.designer_session import run_designer

                return await run_designer(
                    decision_id, run_config, runner_kwargs, getattr(owner, "scene", None),
                    initial=event == "request_initial_design",
                ), decision_id
        return await Runner.run(run_config=run_config, **runner_kwargs), decision_id


class PlannerStageFailure(RuntimeError):
    """A bounded planner workflow reached a typed terminal state."""

    VALID_REASONS = frozenset({"no_tool_call", "no_mutation", "child_failure"})

    def __init__(
        self,
        *,
        reason: str,
        stage: str,
        workflow_calls: int,
        successful_mutations: int,
        operation: str | None,
        stage_execution_attempt: int = 1,
        retryable: bool = False,
        root_error_type: str | None = None,
        root_error_message: str | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        if reason not in self.VALID_REASONS:
            raise ValueError(f"Unknown planner terminal reason: {reason!r}")
        if (
            isinstance(stage_execution_attempt, bool)
            or not isinstance(stage_execution_attempt, int)
            or stage_execution_attempt < 1
        ):
            raise ValueError("stage_execution_attempt must be a positive integer")
        self.reason = reason
        self.stage = stage
        self.workflow_calls = workflow_calls
        self.successful_mutations = successful_mutations
        self.operation = operation or "unknown"
        self.stage_execution_attempt = stage_execution_attempt
        self.retryable = retryable
        self.root_error_type = root_error_type
        self.root_error_message = root_error_message
        self.evidence = dict(evidence or {})
        root_detail = (
            f"; root={root_error_type}: {root_error_message}" if root_error_type else ""
        )
        super().__init__(
            f"Planner stage '{stage}' failed ({reason}) after {workflow_calls} "
            f"designer call(s) with {successful_mutations} committed scene "
            f"mutation(s); last operation={self.operation}{root_detail}"
        )


class PlannerWorkflowNoMutationError(PlannerStageFailure):
    """Compatibility subtype for a bounded workflow without a mutation."""

    def __init__(
        self,
        *,
        stage: str,
        workflow_calls: int,
        successful_mutations: int,
        operation: str,
        evidence: dict[str, Any] | None = None,
        stage_execution_attempt: int = 1,
    ) -> None:
        super().__init__(
            reason="no_mutation",
            stage=stage,
            workflow_calls=workflow_calls,
            successful_mutations=successful_mutations,
            operation=operation,
            stage_execution_attempt=stage_execution_attempt,
            retryable=False,
            evidence=evidence,
        )


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    try:
        if hasattr(cfg, "get"):
            return cfg.get(key, default)
    except Exception:
        pass
    return getattr(cfg, key, default)


def log_agent_usage(result: RunResult, agent_name: str) -> None:
    """Log token usage from an agent run.

    Args:
        result: The RunResult from Runner.run().
        agent_name: Human-readable name for the agent (e.g., "DESIGNER", "CRITIC").
    """
    usage = result.context_wrapper.usage
    cached = (
        usage.input_tokens_details.cached_tokens if usage.input_tokens_details else 0
    )
    reasoning = (
        usage.output_tokens_details.reasoning_tokens
        if usage.output_tokens_details
        else 0
    )
    # Get final context size from last request (context only grows during a run).
    final_context = (
        usage.request_usage_entries[-1].input_tokens
        if usage.request_usage_entries
        else usage.input_tokens
    )
    console_logger.info(
        f"[{agent_name}] Token usage: "
        f"input={usage.input_tokens:,}, "
        f"output={usage.output_tokens:,}, "
        f"reasoning={reasoning:,}, "
        f"cached={cached:,}, "
        f"total={usage.total_tokens:,}, "
        f"requests={usage.requests}, "
        f"final_context_length={final_context:,}"
    )


class BaseStatefulAgent(ABC):
    """Base class for stateful agents with planner/designer/critic workflow.

    This class provides the shared framework for multi-agent design workflows,
    including:
    - Session management (SQLiteSession for persistent conversation history)
    - Checkpoint state initialization and rollback functionality
    - Agent creation patterns (planner, designer, critic)
    - Shared configuration and logging infrastructure

    Domain-specific behavior is implemented through abstract methods and
    subclass-defined tools/prompts, keeping the framework general while
    allowing specialization.

    Required attributes (initialized by subclasses):
    - self.scene: Scene object with restore_from_state_dict() method
    - self.rendering_manager: RenderingManager with clear_cache() method
    - self.previous_scene_checkpoint: Previous scene state dict
    - self.scene_checkpoint: Current scene state dict
    - self.previous_checkpoint_scores: Previous scores
    - self.checkpoint_scores: Current scores
    - self.previous_scores: Scores from last iteration
    - self.previous_checkpoint_render_dir: Previous render directory
    - self.checkpoint_render_dir: Current render directory
    - self.cfg: Config with reset thresholds
    """

    # Whether this agent places objects (includes placement style tool).
    # Override to False in floor plan agent which doesn't place objects.
    _is_placement_agent: bool = True

    @property
    @abstractmethod
    def agent_type(self) -> AgentType:
        """Return the type of this agent for collision filtering.

        Each agent type can only modify certain object types:
        - FURNITURE: Floor-standing furniture
        - MANIPULAND: Objects placed on furniture surfaces
        - WALL_MOUNTED: Objects mounted on walls
        - CEILING_MOUNTED: Objects mounted on ceilings

        Returns:
            AgentType for this agent.
        """

    def __init__(
        self,
        cfg: DictConfig,
        logger: BaseLogger,
        geometry_server_host: str = "127.0.0.1",
        geometry_server_port: int = 7000,
        hssd_server_host: str = "127.0.0.1",
        hssd_server_port: int = 7001,
    ):
        """Initialize base placement agent with shared infrastructure.

        Args:
            cfg: Hydra configuration object.
            logger: Logger for experiment tracking.
            geometry_server_host: Host for geometry generation server.
            geometry_server_port: Port for geometry generation server.
            hssd_server_host: Host for HSSD retrieval server.
            hssd_server_port: Port for HSSD retrieval server.
        """
        self.cfg = cfg
        self.logger = logger
        self.geometry_server_host = geometry_server_host
        self.geometry_server_port = geometry_server_port
        self.hssd_server_host = hssd_server_host
        self.hssd_server_port = hssd_server_port

        # Use global prompt registry (same pattern as domain base classes).
        self.prompt_registry = prompt_registry

        # Initialize checkpoint state (N-1 and N pattern for rollback).
        initialize_checkpoint_attributes(target=self)

        safety_cfg = getattr(cfg, "furniture_safety_controller", None)
        self.furniture_safety_controller = FurnitureSafetyController(safety_cfg)
        self._planner_initial_design_tool_calls = 0
        self._planner_designer_workflow_calls = 0
        self._planner_last_designer_workflow_operation = ""
        self._planner_last_designer_workflow_evidence: dict[str, Any] = {}
        self._planner_critique_tool_calls = 0
        self._planner_design_change_tool_calls = 0
        self._planner_budget_exhausted = False
        self._planner_terminal_stop = False
        self._planner_orchestration_calls = 0
        self._planner_terminal_failure: dict[str, Any] | None = None
        self._planner_terminal_exception: Exception | None = None
        self._stage_execution_attempt = self._configured_stage_execution_attempt()
        self._critic_failed = False
        working_memory_cfg = _cfg_get(cfg, "stage_working_memory", {})
        working_memory_enabled = bool(_cfg_get(working_memory_cfg, "enabled", True))
        self.stage_working_memory = StageWorkingMemory(
            root_dir=logger.output_dir,
            stage=self.agent_type.value,
            enabled=working_memory_enabled,
        )
        self._critic_candidate_cache: dict[str, Any] = {}
        self._critic_output_type: type[CritiqueWithScores] | None = None
        self._last_scored_scene_hash: str | None = None
        self._last_critique_render_profile = "final"
        self._pending_hard_repair_hint = ""
        self._hard_repair_design_change_calls = 0
        self._slow_memory_decision_contexts: dict[tuple[str, str], dict[str, Any]] = {}

    def _record_module_timing(
        self,
        module: str,
        event: str,
        start_time: float,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Record elapsed time for per-stage optimization analysis."""
        elapsed = time.time() - start_time
        timing_extra = dict(extra or {})
        timing_extra.setdefault(
            "stage_execution_attempt", self._stage_execution_attempt
        )
        try:
            self.stage_working_memory.record_timing(
                module=module,
                event=event,
                elapsed_sec=elapsed,
                extra=timing_extra,
            )
        except Exception as e:
            console_logger.warning(
                "Failed to record timing %s/%s: %s", module, event, e
            )

    def _record_planner_orchestration(
        self,
        *,
        call_id: str,
        phase: str,
        operation: str,
        child_agent: str,
        status: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        try:
            self.stage_working_memory.record_planner_orchestration(
                call_id=call_id,
                phase=phase,
                operation=operation,
                child_agent=child_agent,
                status=status,
                detail=detail,
            )
        except Exception as exc:
            console_logger.warning(
                "Failed to record Planner orchestration %s/%s: %s",
                operation,
                phase,
                exc,
            )

    async def _run_planner_delegation(
        self,
        *,
        operation: str,
        child_agent: str,
        action: Callable[[], Awaitable[Any]],
        detail: dict[str, Any] | None = None,
    ) -> Any:
        """Run one Planner delegation with explicit dispatch/resume audit events."""
        self._planner_orchestration_calls += 1
        call_id = (
            f"{self.agent_type.value}:{operation}:"
            f"{self._planner_orchestration_calls:03d}"
        )
        self._record_planner_orchestration(
            call_id=call_id,
            phase="dispatch",
            operation=operation,
            child_agent=child_agent,
            status="started",
            detail=detail,
        )
        try:
            result = await action()
        except Exception as exc:
            failure_detail = {
                "operation": operation,
                "child_agent": child_agent,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "recovered": False,
                "stage_execution_attempt": self._stage_execution_attempt,
            }
            if getattr(self, "_planner_terminal_failure", None) is None:
                self._planner_terminal_failure = failure_detail
                self._planner_terminal_exception = exc
                self._persist_runtime_failure_checkpoint(failure_detail)
            self._record_planner_orchestration(
                call_id=call_id,
                phase="resume",
                operation=operation,
                child_agent=child_agent,
                status="failed",
                detail={"error": f"{type(exc).__name__}: {exc}"},
            )
            raise
        self._record_planner_orchestration(
            call_id=call_id,
            phase="resume",
            operation=operation,
            child_agent=child_agent,
            status="completed",
        )
        return result

    def _retrieve_working_memory_for_designer(self, query: str) -> str:
        """Fetch compact online memory to inject into the next designer call."""
        try:
            memory_text = self.stage_working_memory.retrieve_for_designer(
                query=query,
                max_items=int(
                    _cfg_get(
                        _cfg_get(self.cfg, "stage_working_memory", {}),
                        "max_retrieved_items",
                        3,
                    )
                ),
            )
        except Exception as e:
            console_logger.warning("Stage working memory retrieval failed: %s", e)
            return ""
        if memory_text:
            console_logger.info(
                "[StageWorkingMemory] injecting %d chars into designer prompt",
                len(memory_text),
            )
        return memory_text

    def _stage_context_max_chars(self) -> int:
        try:
            return int(os.environ.get("SCENEEXPERT_STAGE_CONTEXT_MAX_CHARS", "2400"))
        except ValueError:
            return 2400

    def _stage_context_injection_enabled(self) -> bool:
        value = os.environ.get("SCENEEXPERT_INJECT_STAGE_CONTEXT_BUNDLE", "1")
        return value.strip().lower() in ("1", "true", "yes", "y", "on")

    def _prepare_stage_context_for_llm(
        self,
        *,
        agent_role: str,
        event: str,
        prompt: Any,
        last_hard_issues: list[str] | None = None,
    ) -> str:
        """Build, save, and optionally return a compact StageContextBundle."""
        try:
            bundle = build_stage_context_bundle(
                stage=self.agent_type.value,
                agent_role=agent_role,
                event=event,
                scene=getattr(self, "scene", None),
                history_summary=getattr(self, "_pending_hard_repair_hint", ""),
                last_hard_issues=last_hard_issues
                or (
                    [self._pending_hard_repair_hint]
                    if self._pending_hard_repair_hint
                    else []
                ),
                prompt=prompt,
                metadata={
                    "scene_expert_stage": getattr(
                        getattr(self, "scene", None),
                        "scene_expert_stage",
                        self.agent_type.value,
                    ),
                    "scene_expert_task_spec": getattr(
                        getattr(self, "scene", None),
                        "scene_expert_task_spec",
                        {},
                    ),
                    "scene_expert_brief": getattr(
                        getattr(self, "scene", None),
                        "scene_expert_brief",
                        "",
                    ),
                },
            )
            self.stage_working_memory.save_context_bundle(bundle)
            if bool(
                getattr(
                    getattr(self, "scene", None),
                    "scene_expert_slow_memory_capture_enabled",
                    False,
                )
            ):
                self._slow_memory_decision_contexts[(agent_role, event)] = (
                    bundle.model_dump(mode="json")
                )
            if not self._stage_context_injection_enabled():
                return ""
            return bundle.to_llm_text(max_chars=self._stage_context_max_chars())
        except Exception as e:
            console_logger.warning("Failed to prepare StageContextBundle: %s", e)
            return ""

    def _record_llm_call_debug(
        self,
        *,
        agent_role: str,
        event: str,
        prompt: Any,
        output: Any = "",
        result: Any = None,
        error: str = "",
        exception: Exception | None = None,
        elapsed_sec: float | None = None,
        event_kind: Literal["llm", "system"] = "llm",
        decision_id: str | None = None,
    ) -> None:
        try:
            capture_replay = bool(
                getattr(
                    getattr(self, "scene", None),
                    "scene_expert_slow_memory_capture_enabled",
                    False,
                )
            )
            tools: list[Any] = []
            system_instructions: Any = ""
            context_snapshot: dict[str, Any] = {}
            image_refs: list[str] = []
            if capture_replay:
                agent = getattr(self, agent_role, None)
                tools = (
                    list(getattr(agent, "tools", []) or []) if agent is not None else []
                )
                system_instructions = (
                    getattr(agent, "instructions", "") if agent is not None else ""
                )
                context_snapshot = self._slow_memory_decision_contexts.get(
                    (agent_role, event),
                    self._slow_memory_decision_contexts.get(
                        (agent_role, "request_critique"), {}
                    ),
                )
                render_dir = getattr(
                    getattr(self, "rendering_manager", None),
                    "last_render_dir",
                    None,
                )
                if render_dir is not None:
                    try:
                        image_refs = [
                            str(path.resolve())
                            for path in sorted(Path(render_dir).glob("*.png"))
                        ]
                    except OSError:
                        image_refs = []
            self.stage_working_memory.record_llm_call(
                agent_role=agent_role,
                event=event,
                prompt=prompt,
                output=output,
                result=result,
                error=error,
                event_kind=event_kind,
                tools=tools,
                system_instructions=system_instructions,
                context_snapshot=context_snapshot,
                image_refs=image_refs,
                capture_replay=capture_replay,
                requested_max_tokens=self._role_max_output_tokens(agent_role),
                stage_execution_attempt=self._stage_execution_attempt,
                client_cancelled=(
                    True
                    if exception is not None
                    and type(exception).__name__ == "APITimeoutError"
                    else None
                ),
                elapsed_sec=elapsed_sec,
                decision_id=decision_id,
            )
        except Exception as e:
            console_logger.warning("Failed to record LLM call debug: %s", e)

    def _save_designer_working_memory(
        self,
        *,
        render_dir_before: Path | None,
        event: str,
        text: str,
    ) -> None:
        """Attach designer output to a newly created render, if one exists."""
        render_dir = self.rendering_manager.last_render_dir
        if render_dir is None or render_dir == render_dir_before:
            return
        try:
            self.stage_working_memory.save_render_record(
                render_dir=render_dir,
                role="designer",
                event=event,
                scene=self.scene,
                text=text,
            )
        except Exception as e:
            console_logger.warning("Failed to save designer working memory: %s", e)

    def _save_critic_working_memory(
        self,
        *,
        render_dir: Path | None,
        event: str,
        scores: CritiqueWithScores,
        critique: str,
        physics_context: str,
    ) -> None:
        """Attach critic scores and critique text to the current render memory."""
        if render_dir is None:
            return
        try:
            self.stage_working_memory.save_render_record(
                render_dir=render_dir,
                role="critic",
                event=event,
                scene=self.scene,
                scores=scores,
                critique=critique,
                extra={"physics_context": physics_context[:1500]},
            )
        except Exception as e:
            console_logger.warning("Failed to save critic working memory: %s", e)

    def _write_scores_and_memory(
        self,
        *,
        response: CritiqueWithScores,
        images_dir: Path | None,
        physics_context: str,
        event: str = "critique",
    ) -> None:
        """Persist scores.yaml and stage working memory for a critiqued render."""
        if images_dir:
            scores_dict = scores_to_dict(response)
            scores_path = images_dir / "scores.yaml"
            with open(scores_path, "w") as f:
                yaml.dump(
                    data=scores_dict,
                    stream=f,
                    default_flow_style=False,
                    sort_keys=False,
                )
            console_logger.info(f"Scores saved to: {scores_path}")
            self._save_critic_working_memory(
                render_dir=images_dir,
                event=event,
                scores=response,
                critique=response.critique,
                physics_context=physics_context,
            )
        else:
            console_logger.error(
                "No render directory available - scores not saved to file"
            )

    def _configure_furniture_safety_for_scene(self, scene_description: str) -> None:
        """Reset furniture safety counters and required-object inference."""
        controller = getattr(self, "furniture_safety_controller", None)
        if controller and controller.enabled:
            controller.reset_for_scene(scene_description=scene_description)
            try:
                self.stage_working_memory.set_required_counts(
                    controller.required_counts
                )
            except Exception as e:
                console_logger.warning(
                    "Failed to configure stage working memory requirements: %s",
                    e,
                )

    def _record_furniture_design_change_budget(self) -> str | None:
        """Gate planner-requested furniture design changes."""
        controller = getattr(self, "furniture_safety_controller", None)
        if not controller or not controller.enabled:
            return None

        allowed, message = controller.record_design_change(
            has_prior_critique=self.previous_scores is not None
        )
        if allowed:
            return None

        console_logger.info(message)
        return message

    def _evaluate_current_furniture_hard_state(
        self, physics_context: str | None = None
    ) -> HardStateEvaluation | None:
        """Run deterministic furniture hard checks for the current scene."""
        controller = getattr(self, "furniture_safety_controller", None)
        if not controller or not controller.enabled:
            return None
        if physics_context is None:
            current_furniture_id = getattr(self, "current_furniture_id", None)
            physics_context = check_physics_violations(
                scene=self.scene,
                cfg=self.cfg,
                current_furniture_id=current_furniture_id,
                agent_type=self.agent_type,
            )
        return controller.evaluate_scene_state(
            scene=self.scene,
            physics_context=physics_context,
        )

    def _checkpoint_eligible_furniture_hard_state(
        self, hard_state: HardStateEvaluation | None
    ) -> HardStateEvaluation | None:
        """Add contract failures only when deciding whether to retain a checkpoint.

        Prompt-relation failures need a regular critic/design loop, not the
        physics hard-fail fast path.  Applying them to the latter skips the
        critic before it can ask the designer to repair the layout.  They do,
        however, disqualify a state from becoming a rollback checkpoint.
        """
        if hard_state is None or not hard_state.hard_valid:
            return hard_state
        cfg = getattr(self, "cfg", None)
        if cfg is None:
            return hard_state
        critic_config = critic_config_from_any(cfg)
        if not critic_config.enabled or not critic_config.metric_enabled(
            "functional_dependency"
        ):
            return hard_state
        try:
            relation_failures = unresolved_furniture_relation_failures(
                self.scene,
                config=critic_config,
            )
        except Exception:
            console_logger.warning(
                "Could not evaluate contract furniture relations for checkpoint safety",
                exc_info=True,
            )
            return hard_state

        relation_reasons = [
            "unresolved prompt-core furniture relation: "
            f"{str(result.get('relation_type') or 'unknown_relation')}:"
            f"{str(result.get('primary_object') or 'unknown_object')}"
            for result in relation_failures
        ]
        if not relation_reasons:
            return hard_state
        checkpoint_state = copy.deepcopy(hard_state)
        checkpoint_state.hard_reasons.extend(
            reason
            for reason in relation_reasons
            if reason not in checkpoint_state.hard_reasons
        )
        checkpoint_state.hard_valid = False
        return checkpoint_state

    def _critic_fast_path_cfg(self) -> Any:
        return _cfg_get(self.cfg, "critic_fast_path", {})

    def _critic_fast_path_enabled(self, key: str, default: bool = True) -> bool:
        return bool(_cfg_get(self._critic_fast_path_cfg(), key, default))

    def _hard_repair_design_change_limit(self) -> int:
        return int(
            _cfg_get(
                self._critic_fast_path_cfg(),
                "max_hard_repair_design_changes",
                1,
            )
        )

    def _hard_repair_allowance_available(self) -> bool:
        return (
            bool(self._pending_hard_repair_hint)
            and self._hard_repair_design_change_calls
            < self._hard_repair_design_change_limit()
        )

    def _deterministic_repair_enabled(self) -> bool:
        controller_cfg = _cfg_get(self.cfg, "furniture_safety_controller", {})
        repair_cfg = _cfg_get(controller_cfg, "deterministic_repair", {})
        return bool(_cfg_get(repair_cfg, "enabled", False))

    def _deterministic_repair_max_attempts(self) -> int:
        controller_cfg = _cfg_get(self.cfg, "furniture_safety_controller", {})
        repair_cfg = _cfg_get(controller_cfg, "deterministic_repair", {})
        return max(1, int(_cfg_get(repair_cfg, "max_attempts", 2)))

    def _final_hard_validation_enabled(self) -> bool:
        """Return whether unresolved deterministic hard failures abort this stage."""
        controller = getattr(self, "furniture_safety_controller", None)
        return bool(
            controller
            and getattr(controller, "enabled", False)
            and _cfg_get(
                self.cfg,
                "fail_stage_on_unresolved_hard_constraints",
                True,
            )
        )

    def _attempt_deterministic_repair(
        self, hard_state: HardStateEvaluation
    ) -> tuple[bool, list[str]]:
        """Stage-specific hook for code-level hard-fail repair.

        Subclasses can override this to repair deterministic geometry failures
        before involving the LLM again. The base implementation is deliberately
        inert so non-furniture stages keep their existing behavior.
        """
        return False, []

    def _try_deterministic_repair_for_hard_state(
        self,
        hard_state: HardStateEvaluation | None,
        *,
        source: str,
    ) -> tuple[HardStateEvaluation | None, str | None, list[str]]:
        if hard_state is None or hard_state.hard_valid:
            return hard_state, None, []
        if not self._deterministic_repair_enabled():
            return hard_state, None, []

        current_state = hard_state
        physics_context: str | None = None
        all_actions: list[str] = []
        max_attempts = self._deterministic_repair_max_attempts()
        for attempt in range(1, max_attempts + 1):
            trigger_reasons = list(current_state.hard_reasons or [])
            before_hash = self.scene.content_hash() if self.scene is not None else ""
            repair_start = time.time()
            repaired, actions = self._attempt_deterministic_repair(current_state)
            all_actions.extend(actions)
            self._record_module_timing(
                "deterministic_repair",
                source,
                repair_start,
                extra={
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "attempted": True,
                    "repaired": bool(repaired),
                    "actions": actions,
                    "hard_reasons": trigger_reasons,
                },
            )
            if not repaired:
                self.stage_working_memory.record_repair_event(
                    source=source,
                    strategy="deterministic_hard_state",
                    status="rejected",
                    attempt=attempt,
                    trigger_reasons=trigger_reasons,
                    actions=actions,
                    detail={"reason": "repair_not_applied"},
                )
                break

            console_logger.info(
                "Deterministic repair attempt %d/%d from %s: %s",
                attempt,
                max_attempts,
                source,
                "; ".join(actions) if actions else "(no action details)",
            )
            self.rendering_manager.clear_cache()
            self._reset_critic_candidate_cache()
            physics_context = self._get_cached_physics_context()
            repaired_hard_state = self._evaluate_current_hard_state(
                physics_context=physics_context
            )
            after_hash = self.scene.content_hash() if self.scene is not None else ""
            resolved = bool(repaired_hard_state and repaired_hard_state.hard_valid)
            self.stage_working_memory.record_repair_event(
                source=source,
                strategy="deterministic_hard_state",
                status="accepted" if after_hash != before_hash else "rejected",
                attempt=attempt,
                trigger_reasons=trigger_reasons,
                actions=actions,
                detail={
                    "resolved": resolved,
                    "remaining_hard_reasons": list(
                        getattr(repaired_hard_state, "hard_reasons", None) or []
                    ),
                },
            )
            if repaired_hard_state is not None and repaired_hard_state.hard_valid:
                console_logger.info(
                    "Deterministic repair resolved hard-check failure from %s "
                    "after %d attempt(s)",
                    source,
                    attempt,
                )
                return repaired_hard_state, physics_context, all_actions

            current_state = repaired_hard_state or current_state
            if after_hash == before_hash:
                console_logger.info(
                    "Deterministic repair made no scene-state change on attempt "
                    "%d/%d; stopping repair loop.",
                    attempt,
                    max_attempts,
                )
                break

        remaining = (
            "; ".join(current_state.hard_reasons)
            if current_state and current_state.hard_reasons
            else "unknown remaining hard failure"
        )
        console_logger.info(
            "Deterministic repair did not fully resolve hard-check failure "
            "from %s: %s",
            source,
            remaining,
        )
        return current_state, physics_context, all_actions

    def _reset_critic_candidate_cache(self) -> None:
        self._critic_candidate_cache = {
            "scene_hash": self.scene.content_hash(),
        }

    def _cache_valid_for_current_scene(self) -> bool:
        return (
            self._critic_candidate_cache.get("scene_hash") == self.scene.content_hash()
        )

    def _get_cached_physics_context(self) -> str:
        if (
            self._cache_valid_for_current_scene()
            and "physics_context" in self._critic_candidate_cache
        ):
            return self._critic_candidate_cache["physics_context"]

        current_furniture_id = getattr(self, "current_furniture_id", None)
        physics_start = time.time()
        physics_context = check_physics_violations(
            scene=self.scene,
            cfg=self.cfg,
            current_furniture_id=current_furniture_id,
            agent_type=self.agent_type,
        )
        max_audit_chars = 12000
        self._record_module_timing(
            "critic",
            "physics_context",
            physics_start,
            extra={
                "physics_context": physics_context[:max_audit_chars],
                "physics_context_chars": len(physics_context),
                "physics_context_truncated": len(physics_context) > max_audit_chars,
            },
        )
        self._critic_candidate_cache["physics_context"] = physics_context
        return physics_context

    def _parse_generic_physics_hard_reasons(self, physics_context: str) -> list[str]:
        text = str(physics_context or "").lower()
        if "no physics violations detected" in text:
            return []
        hard_reasons: list[str] = []
        hard_sections = (
            "collisions (",
            "thin covering overlaps",
            "thin covering boundary violations",
            "door clearance violations",
            "open connection blocked",
            "wall height exceeded",
            "geometry construction failed",
            "drake/qhull geometry construction failed",
        )
        for section in hard_sections:
            if section in text:
                hard_reasons.append(f"physics hard violation: {section.rstrip(' (')}")
        fallen_terms = ("fell off", "fallen", "below floor", "floor penetration")
        if any(term in text for term in fallen_terms):
            hard_reasons.append("fallen or below-floor object indicated by physics")
        return hard_reasons

    def _evaluate_current_hard_state(
        self, physics_context: str | None = None
    ) -> HardStateEvaluation | None:
        """Run deterministic hard checks for the current candidate.

        Furniture uses the richer FurnitureSafetyController. Other placement
        stages use physics hard sections only, so soft window warnings still go
        to the VLM critic.
        """
        if physics_context is None:
            physics_context = self._get_cached_physics_context()

        controller = getattr(self, "furniture_safety_controller", None)
        if controller and controller.enabled:
            return self._evaluate_current_furniture_hard_state(
                physics_context=physics_context
            )

        hard_reasons = self._parse_generic_physics_hard_reasons(physics_context)
        if not hard_reasons:
            return HardStateEvaluation(hard_valid=True)
        return HardStateEvaluation(hard_valid=False, hard_reasons=hard_reasons)

    def _repair_hint_from_hard_state(
        self, hard_state: HardStateEvaluation | None
    ) -> str:
        if hard_state is None or hard_state.hard_valid:
            return ""
        reasons = hard_state.hard_reasons or ["unknown deterministic hard failure"]
        missing = [
            reason
            for reason in reasons
            if reason.lower().startswith("missing required")
        ]
        hints: list[str] = []
        if missing:
            missing_text = "; ".join(missing)
            hints.append(
                "Missing required objects detected. The next designer action must "
                f"generate/place these objects before any decorative changes: {missing_text}."
            )
        if any("collision" in reason.lower() for reason in reasons):
            hints.append(
                "Resolve collisions by moving, snapping, or reducing only the involved "
                "modifiable objects; do not delete required prompt objects."
            )
        if any(
            "door" in reason.lower() or "open connection" in reason.lower()
            for reason in reasons
        ):
            hints.append(
                "Clear door/open-connection clearance first; keep a walkable path from "
                "the doorway into the room."
            )
        if any(
            "fallen" in reason.lower() or "below-floor" in reason.lower()
            for reason in reasons
        ):
            hints.append(
                "Restore fallen or below-floor objects onto a valid support surface, "
                "or remove only optional unstable small objects."
            )
        if any(
            "geometry construction" in reason.lower() or "drake/qhull" in reason.lower()
            for reason in reasons
        ):
            hints.append(
                "A deterministic geometry construction error occurred. Replace or "
                "repair the problematic asset if it is required; otherwise roll back "
                "to the last hard-valid checkpoint before continuing."
            )
        if not hints:
            hints.append(
                "Repair the listed hard violations first, then request another critique."
            )
        return " ".join(hints)

    def _make_category_score(
        self, name: str, grade: int, comment: str
    ) -> CategoryScore:
        return CategoryScore(
            name=name, grade=max(0, min(10, int(grade))), comment=comment
        )

    def _make_deterministic_critique_scores(
        self,
        *,
        hard_state: HardStateEvaluation,
        physics_context: str,
    ) -> CritiqueWithScores:
        """Create a low synthetic score when hard checks fail before VLM scoring."""
        output_type = self._critic_output_type or type(self.previous_scores)
        reasons = hard_state.hard_reasons or ["deterministic hard-check failure"]
        reason_text = "; ".join(reasons)
        repair_hint = self._repair_hint_from_hard_state(hard_state)
        critique = (
            "DETERMINISTIC HARD-CHECK FAILED BEFORE VLM SCORING. "
            f"Hard issues: {reason_text}. {repair_hint} "
            "Do not finish the stage until these hard issues are repaired."
        )
        hard_comment = f"Hard fail: {reason_text}"
        repair_comment = repair_hint or hard_comment

        if output_type is FurnitureCritiqueWithScores:
            return FurnitureCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 3, hard_comment),
                functionality=self._make_category_score(
                    "functionality", 2, repair_comment
                ),
                layout=self._make_category_score("layout", 3, hard_comment),
                layout_plausibility=self._make_category_score(
                    "layout_plausibility", 2, hard_comment
                ),
                holistic_completeness=self._make_category_score(
                    "holistic_completeness", 2, repair_comment
                ),
                prompt_following=self._make_category_score(
                    "prompt_following", 2, repair_comment
                ),
                reachability=self._make_category_score("reachability", 2, hard_comment),
            )
        if output_type is ManipulandCritiqueWithScores:
            return ManipulandCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 3, hard_comment),
                functionality=self._make_category_score(
                    "functionality", 2, repair_comment
                ),
                layout=self._make_category_score("layout", 3, hard_comment),
                holistic_completeness=self._make_category_score(
                    "holistic_completeness", 2, repair_comment
                ),
                prompt_following=self._make_category_score(
                    "prompt_following", 3, repair_comment
                ),
            )
        if output_type is WallCritiqueWithScores:
            return WallCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 3, hard_comment),
                functionality=self._make_category_score(
                    "functionality", 2, repair_comment
                ),
                layout=self._make_category_score("layout", 3, hard_comment),
                holistic_completeness=self._make_category_score(
                    "holistic_completeness", 3, repair_comment
                ),
                prompt_following=self._make_category_score(
                    "prompt_following", 3, repair_comment
                ),
            )
        if output_type is CeilingCritiqueWithScores:
            return CeilingCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 3, hard_comment),
                functionality=self._make_category_score(
                    "functionality", 2, repair_comment
                ),
                layout=self._make_category_score("layout", 3, hard_comment),
                prompt_following=self._make_category_score(
                    "prompt_following", 3, repair_comment
                ),
            )
        raise TypeError(
            "Cannot create deterministic critique for output type "
            f"{getattr(output_type, '__name__', output_type)}"
        )

    def _make_transient_critic_fallback_scores(
        self,
        *,
        error: Exception,
    ) -> CritiqueWithScores:
        """Create conservative persisted scores when local vLLM times out.

        The hard-check-first path has already verified required objects and
        deterministic geometry before this fallback is reached.  These scores
        therefore record completion without pretending that visual quality was
        evaluated successfully.
        """
        output_type = self._critic_output_type or type(self.previous_scores)
        detail = f"Visual critic unavailable: {type(error).__name__}: {error}"
        critique = (
            "TRANSIENT LOCAL VLM TIMEOUT DURING VISUAL CRITIC SCORING. "
            "Deterministic hard checks passed, but visual quality remains "
            f"unverified. {detail}"
        )
        neutral = "Conservative fallback; visual critic did not complete."
        if output_type is FurnitureCritiqueWithScores:
            return FurnitureCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 5, neutral),
                functionality=self._make_category_score("functionality", 5, neutral),
                layout=self._make_category_score("layout", 5, neutral),
                layout_plausibility=self._make_category_score(
                    "layout_plausibility", 5, neutral
                ),
                holistic_completeness=self._make_category_score(
                    "holistic_completeness", 5, neutral
                ),
                prompt_following=self._make_category_score(
                    "prompt_following",
                    8,
                    "Required-object deterministic checks passed; visual review timed out.",
                ),
                reachability=self._make_category_score("reachability", 5, neutral),
            )
        if output_type is ManipulandCritiqueWithScores:
            return ManipulandCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 5, neutral),
                functionality=self._make_category_score("functionality", 5, neutral),
                layout=self._make_category_score("layout", 5, neutral),
                holistic_completeness=self._make_category_score(
                    "holistic_completeness", 5, neutral
                ),
                prompt_following=self._make_category_score(
                    "prompt_following", 6, neutral
                ),
            )
        if output_type is WallCritiqueWithScores:
            return WallCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 5, neutral),
                functionality=self._make_category_score("functionality", 5, neutral),
                layout=self._make_category_score("layout", 5, neutral),
                holistic_completeness=self._make_category_score(
                    "holistic_completeness", 5, neutral
                ),
                prompt_following=self._make_category_score(
                    "prompt_following", 6, neutral
                ),
            )
        if output_type is CeilingCritiqueWithScores:
            return CeilingCritiqueWithScores(
                critique=critique,
                realism=self._make_category_score("realism", 5, neutral),
                functionality=self._make_category_score("functionality", 5, neutral),
                layout=self._make_category_score("layout", 5, neutral),
                prompt_following=self._make_category_score(
                    "prompt_following", 6, neutral
                ),
            )
        raise TypeError(
            "Cannot create transient critic fallback for output type "
            f"{getattr(output_type, '__name__', output_type)}"
        )

    @staticmethod
    def _is_transient_model_error(error: Exception) -> bool:
        transient_names = {
            "APITimeoutError",
            "APIConnectionError",
            "ReadTimeout",
            "ReadError",
            "ConnectTimeout",
            "ConnectError",
            "RemoteProtocolError",
            "RateLimitError",
            "TimeoutError",
        }
        current: BaseException | None = error
        while current is not None:
            if type(current).__name__ in transient_names:
                return True
            current = current.__cause__ or current.__context__
        text = str(error).lower()
        return any(
            marker in text
            for marker in (
                "timed out",
                "timeout",
                "incomplete chunked read",
                "peer closed connection",
                "connection reset",
                "rate limit",
            )
        )

    def _critic_render_profile_name(self, update_checkpoint: bool) -> str:
        if update_checkpoint and self._critic_fast_path_enabled(
            "use_intermediate_render_profile", True
        ):
            rendering_cfg = getattr(self.cfg, "rendering", None)
            profile_cfg = getattr(rendering_cfg, "intermediate_profile", None)
            if profile_cfg is not None and bool(getattr(profile_cfg, "enabled", False)):
                return "intermediate"
        return "final"

    def _can_skip_final_critique(self, current_scene_hash: str) -> bool:
        return (
            self.checkpoint_scene_hash is not None
            and current_scene_hash == self.checkpoint_scene_hash
            and self._last_scored_scene_hash == current_scene_hash
            and self._last_critique_render_profile == "final"
        )

    def _get_critic_scene_state_direct(self) -> str | None:
        if not self._critic_fast_path_enabled("direct_scene_state_cache", True):
            return None
        if (
            self._cache_valid_for_current_scene()
            and "scene_state" in self._critic_candidate_cache
        ):
            return self._critic_candidate_cache["scene_state"]

        owner = getattr(self, "_critic_scene_tools", None)
        if owner is None:
            return None
        method = getattr(owner, "_get_current_scene_state_impl", None)
        if method is None:
            method = getattr(owner, "_get_current_scene_impl", None)
        if method is None:
            return None
        scene_state_start = time.time()
        scene_state = method()
        self._record_module_timing(
            "critic", "get_current_scene_state_direct", scene_state_start
        )
        self._critic_candidate_cache["scene_state"] = scene_state
        return scene_state

    def _observe_scene_for_synthetic_score(self, render_profile: str) -> Path | None:
        owner = getattr(self, "_critic_vision_tools", None)
        method = (
            getattr(owner, "_observe_scene_impl", None) if owner is not None else None
        )
        if method is None:
            return self.rendering_manager.last_render_dir
        observe_start = time.time()
        try:
            with self.rendering_manager.use_render_profile(render_profile):
                method()
        except Exception as exc:
            console_logger.warning(
                "Synthetic hard-fail render failed; preserving previous render dir: %s",
                exc,
            )
        self._record_module_timing(
            "critic",
            "observe_scene_synthetic",
            observe_start,
            extra={"render_profile": render_profile},
        )
        return self.rendering_manager.last_render_dir

    def _begin_furniture_design_transaction(
        self, call_kind: str
    ) -> dict[str, Any] | None:
        """Start a designer transaction with a rollback snapshot for every stage."""
        controller = getattr(self, "furniture_safety_controller", None)
        controller_enabled = bool(controller and controller.enabled)
        if controller_enabled:
            controller.begin_designer_call(call_kind=call_kind)
        pre_state = copy.deepcopy(self.scene.to_state_dict())
        pre_checkpoint_hard = None
        if controller_enabled:
            pre_hard = self._evaluate_current_furniture_hard_state()
            pre_checkpoint_hard = self._checkpoint_eligible_furniture_hard_state(pre_hard)
        if pre_checkpoint_hard and pre_checkpoint_hard.hard_valid:
            self._remember_furniture_hard_valid_scene_state(
                scene_state=pre_state,
                source=f"pre-{call_kind}",
            )

        return {
            "call_kind": call_kind,
            "pre_state": pre_state,
            "pre_content_hash": self.scene.content_hash(),
            "pre_hard_valid": bool(
                pre_checkpoint_hard and pre_checkpoint_hard.hard_valid
            ),
        }

    def _restore_furniture_scene_state(self, scene_state: dict[str, Any]) -> None:
        self.scene.restore_from_state_dict(scene_state)
        self.rendering_manager.clear_cache()

    def _can_preserve_designer_mutation(self, transaction: dict[str, Any]) -> bool:
        """Require a real placement, no lost objects and fresh physical evidence."""
        before = transaction["pre_state"]["objects"]
        after = self.scene.to_state_dict()["objects"]
        if not before.keys() <= after.keys():
            return False
        if len(before) == len(after) and not any(
            obj.get("transform") != after[key].get("transform")
            for key, obj in before.items()
        ):
            return False
        if self.scene.content_hash() == transaction["pre_content_hash"]:
            return False

        # More tools may have run since the designer's last check_physics call.
        physics = check_physics_violations(
            scene=self.scene,
            cfg=self.cfg,
            current_furniture_id=getattr(self, "current_furniture_id", None),
            agent_type=self.agent_type,
        )
        if not physics.startswith(
            ("No physics violations detected.", "No hard physics violations detected.")
        ):
            return False
        hard = self._evaluate_current_hard_state(physics_context=physics)
        # Incomplete inventory stays visible to stage repair. It must not undo
        # valid partial progress or mask a collision / containment failure.
        return bool(
            hard
            and not hard.typed_failures
            and (
                hard.hard_valid
                or (
                    hard.hard_reasons
                    and all(
                        r.startswith("missing required ") for r in hard.hard_reasons
                    )
                )
            )
        )

    def _abort_furniture_design_transaction(
        self,
        transaction: dict[str, Any] | None,
        *,
        preserve_committed_mutation: bool = False,
    ) -> bool:
        """Close a failed designer call and preserve bounded committed mutations."""
        if transaction is None:
            return False

        preserved = False
        if preserve_committed_mutation:
            try:
                preserved = self._can_preserve_designer_mutation(transaction)
            except Exception:
                console_logger.exception("Could not validate the interrupted design")

        if not preserved:
            try:
                self._restore_furniture_scene_state(transaction["pre_state"])
            except Exception:
                console_logger.exception(
                    "Failed to restore the pre-call furniture state while aborting "
                    "the %s designer transaction",
                    transaction.get("call_kind", "unknown"),
                )

        controller = getattr(self, "furniture_safety_controller", None)
        if controller is None or not controller.enabled:
            return preserved
        try:
            controller.end_designer_call()
        except Exception:
            console_logger.exception(
                "Failed to end the furniture safety controller call while aborting "
                "the %s designer transaction",
                transaction.get("call_kind", "unknown"),
            )
        return preserved

    def _handle_designer_max_turns(
        self,
        transaction: dict[str, Any] | None,
        *,
        render_dir_before: Path | None,
        context_overflow: bool = False,
    ) -> str | None:
        """Retain safe placements when the turn or context budget is exhausted."""
        if transaction is None:
            return None
        preserved = self._abort_furniture_design_transaction(
            transaction,
            preserve_committed_mutation=True,
        )
        if not preserved:
            return None

        before_objects = transaction.get("pre_state", {}).get("objects", {})
        after_objects = getattr(self.scene, "objects", {})
        before_count = len(before_objects) if isinstance(before_objects, (dict, list)) else 0
        after_count = len(after_objects) if isinstance(after_objects, (dict, list)) else 0
        pre_hash = str(transaction.get("pre_content_hash", ""))
        try:
            post_hash = str(self.scene.content_hash())
        except Exception:
            post_hash = ""
        reason = "context_overflow" if context_overflow else "max_turns"
        summary = (
            "HARNESS_PRESERVED_COMMITTED_MUTATION "
            f"reason={reason} "
            f"stage={getattr(self.agent_type, 'value', self.agent_type)} "
            f"call={transaction.get('call_kind', 'unknown')} "
            f"object_delta={after_count - before_count} "
            f"pre_content_hash={pre_hash} post_content_hash={post_hash}"
        )
        console_logger.warning(summary)
        try:
            self.stage_working_memory.record_repair_event(
                source=f"designer_{transaction.get('call_kind', 'unknown')}_{reason}",
                strategy="harness_preserve_committed_mutation",
                status="preserved",
                repair_owner="scenesmith_core",
                actions=[
                    "preserve_committed_mutation",
                    "continue_with_committed_scene_state",
                ],
                detail={
                    "exception": (
                        "ContextOverflow" if context_overflow else "MaxTurnsExceeded"
                    ),
                    "object_count_before": before_count,
                    "object_count_after": after_count,
                    "pre_content_hash": pre_hash,
                    "post_content_hash": post_hash,
                },
            )
        except Exception:
            console_logger.exception("Failed to record preserved designer mutation")
        self._save_designer_working_memory(
            render_dir_before=render_dir_before,
            event="harness_preserved_committed_mutation",
            text=summary,
        )
        return summary

    def _furniture_disk_checkpoint_path(self) -> Path:
        return (
            Path(self.logger.output_dir)
            / "scene_states"
            / "furniture_best_hard_valid.json"
        )

    def _furniture_checkpoint_report_path(self) -> Path:
        return (
            Path(self.logger.output_dir)
            / "scene_states"
            / "furniture_best_hard_valid_report.json"
        )

    def _record_furniture_checkpoint_event(
        self,
        *,
        event: str,
        source: str,
        reason: str = "",
        scene_hash: str = "",
    ) -> None:
        path = self._furniture_checkpoint_report_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {"version": 1, "events": []}
            if path.exists():
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload.update(loaded)
            events = payload.setdefault("events", [])
            if not isinstance(events, list):
                events = []
                payload["events"] = events
            events.append(
                {
                    "event": event,
                    "source": source,
                    "reason": reason,
                    "scene_hash": scene_hash,
                    "timestamp": time.time(),
                }
            )
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, path)
        except Exception:
            console_logger.warning(
                "Could not record furniture checkpoint event", exc_info=True
            )

    def _persist_furniture_hard_valid_checkpoint(
        self,
        *,
        scene_state: dict[str, Any],
        source: str,
    ) -> bool:
        path = self._furniture_disk_checkpoint_path()
        try:
            hard_state = self._checkpoint_eligible_furniture_hard_state(
                self._evaluate_current_hard_state()
            )
            if hard_state is not None and not hard_state.hard_valid:
                reason = "; ".join(hard_state.hard_reasons or ["unknown hard failure"])
                self._record_furniture_checkpoint_event(
                    event="rejected",
                    source=source,
                    reason=reason,
                    scene_hash=self.scene.content_hash(),
                )
                console_logger.info(
                    "Rejected hard-invalid furniture disk checkpoint from %s: %s",
                    source,
                    reason,
                )
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            controller = self.furniture_safety_controller
            scene_hash = self.scene.content_hash()
            payload = {
                "version": 1,
                "source": source,
                "scene_hash": scene_hash,
                "scene_description": str(
                    getattr(
                        self.scene,
                        "scene_expert_original_description",
                        self.scene.text_description,
                    )
                    or ""
                ),
                "required_counts": dict(
                    getattr(controller, "required_counts", {}) or {}
                ),
                "best_weighted_score": float(
                    getattr(controller, "best_weighted_score", -1.0)
                ),
                "scene_state": copy.deepcopy(scene_state),
                "timestamp": time.time(),
            }
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, path)
            self._record_furniture_checkpoint_event(
                event="saved",
                source=source,
                scene_hash=scene_hash,
            )
            return True
        except Exception:
            console_logger.warning(
                "Could not persist hard-valid furniture checkpoint", exc_info=True
            )
            return False

    def _remember_furniture_hard_valid_scene_state(
        self,
        *,
        scene_state: dict[str, Any],
        source: str,
        weighted_score: float | None = None,
        scores: CritiqueWithScores | None = None,
        render_dir: Path | None = None,
    ) -> bool:
        controller = self.furniture_safety_controller
        remembered = controller.remember_hard_valid_scene_state(
            scene_state=scene_state,
            source=source,
            weighted_score=weighted_score,
            scores=scores,
            render_dir=render_dir,
        )
        if remembered:
            self._persist_furniture_hard_valid_checkpoint(
                scene_state=scene_state,
                source=source,
            )
        return remembered

    def _load_furniture_hard_valid_checkpoint(
        self,
        *,
        restore_when_current_invalid: bool,
    ) -> bool:
        path = self._furniture_disk_checkpoint_path()
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            scene_state = payload.get("scene_state")
            if not isinstance(scene_state, dict):
                raise ValueError("checkpoint scene_state is missing")
            expected_description = str(
                getattr(
                    self.scene,
                    "scene_expert_original_description",
                    self.scene.text_description,
                )
                or ""
            )
            if str(payload.get("scene_description") or "") != expected_description:
                self._record_furniture_checkpoint_event(
                    event="rejected",
                    source="disk_load",
                    reason="scene description mismatch",
                )
                return False

            current_state = copy.deepcopy(self.scene.to_state_dict())
            current_hard = self._checkpoint_eligible_furniture_hard_state(
                self._evaluate_current_hard_state()
            )
            self._restore_furniture_scene_state(scene_state)
            checkpoint_hard = self._checkpoint_eligible_furniture_hard_state(
                self._evaluate_current_hard_state()
            )
            if checkpoint_hard is None or not checkpoint_hard.hard_valid:
                self._restore_furniture_scene_state(current_state)
                reason = "; ".join(
                    getattr(checkpoint_hard, "hard_reasons", None) or ["unknown"]
                )
                self._record_furniture_checkpoint_event(
                    event="rejected",
                    source="disk_load",
                    reason=reason,
                )
                return False

            controller = self.furniture_safety_controller
            controller.best_scene_state = copy.deepcopy(scene_state)
            controller.best_scores = None
            controller.best_render_dir = None
            controller.best_weighted_score = float(
                payload.get("best_weighted_score") or 0.0
            )
            controller.best_reasons = ["fresh-verified disk hard-valid checkpoint"]
            current_invalid = current_hard is not None and not current_hard.hard_valid
            if not (restore_when_current_invalid and current_invalid):
                self._restore_furniture_scene_state(current_state)
                event = "loaded"
            else:
                event = "restored"
            self._record_furniture_checkpoint_event(
                event=event,
                source="disk_load",
                scene_hash=str(payload.get("scene_hash") or ""),
            )
            console_logger.info(
                "%s fresh-verified disk hard-valid furniture checkpoint",
                "Restored" if event == "restored" else "Loaded",
            )
            return True
        except Exception as exc:
            self._record_furniture_checkpoint_event(
                event="rejected",
                source="disk_load",
                reason=str(exc),
            )
            console_logger.warning(
                "Could not load hard-valid furniture checkpoint", exc_info=True
            )
            return False

    def _ensure_furniture_checkpoint_integrity(self, *, source: str) -> None:
        """Fresh-verify furniture state without bypassing the stage abort policy."""
        hard_state = self._checkpoint_eligible_furniture_hard_state(
            self._evaluate_current_hard_state()
        )
        if hard_state is None or hard_state.hard_valid:
            return
        controller = self.furniture_safety_controller
        best_state = getattr(controller, "best_scene_state", None)
        if best_state is not None:
            self._restore_furniture_scene_state(best_state)
            restored = self._checkpoint_eligible_furniture_hard_state(
                self._evaluate_current_hard_state()
            )
            if restored is None or restored.hard_valid:
                self._record_furniture_checkpoint_event(
                    event="restored",
                    source=source,
                    scene_hash=self.scene.content_hash(),
                )
                return
        if self._load_furniture_hard_valid_checkpoint(
            restore_when_current_invalid=True
        ):
            restored = self._checkpoint_eligible_furniture_hard_state(
                self._evaluate_current_hard_state()
            )
            if restored is None or restored.hard_valid:
                return
        reasons = "; ".join(hard_state.hard_reasons or ["unknown hard failure"])
        self._record_furniture_checkpoint_event(
            event="rejected",
            source=source,
            reason=reasons,
        )
        if not self._final_hard_validation_enabled():
            console_logger.warning(
                "Furniture checkpoint integrity remained hard-invalid after %s, "
                "but the configured degraded-quality policy disables stage abort: %s",
                source,
                reasons,
            )
            return
        raise RuntimeError(
            "Furniture checkpoint integrity failed after " f"{source}: {reasons}"
        )

    def _end_furniture_design_transaction(
        self, transaction: dict[str, Any] | None
    ) -> str:
        """Validate a designer call and rollback if hard constraints fail."""
        if transaction is None:
            return ""

        controller = getattr(self, "furniture_safety_controller", None)
        if not controller or not controller.enabled:
            return ""

        try:
            hard_eval = self._evaluate_current_furniture_hard_state()
            call_kind = transaction["call_kind"]
            hard_eval, _, repair_actions = (
                self._try_deterministic_repair_for_hard_state(
                    hard_eval,
                    source=f"post-{call_kind}-transaction",
                )
            )
            if repair_actions:
                console_logger.info(
                    "Deterministic repair before %s transaction rollback: %s",
                    call_kind,
                    "; ".join(repair_actions),
                )
            checkpoint_hard = self._checkpoint_eligible_furniture_hard_state(hard_eval)
            # Physical repair can expose a contract-only failure after the
            # physical gate reports success. Repair that relation before the
            # transaction is rejected: the furniture implementation owns this
            # geometry-only recovery path, while later-stage constraints are
            # excluded by the checkpoint gate itself.
            if (
                hard_eval is not None
                and hard_eval.hard_valid
                and checkpoint_hard is not None
                and not checkpoint_hard.hard_valid
            ):
                _, _, contract_repair_actions = (
                    self._try_deterministic_repair_for_hard_state(
                        checkpoint_hard,
                        source=f"post-{call_kind}-contract-transaction",
                    )
                )
                if contract_repair_actions:
                    repair_actions.extend(contract_repair_actions)
                    console_logger.info(
                        "Deterministic contract repair before %s transaction "
                        "rollback: %s",
                        call_kind,
                        "; ".join(contract_repair_actions),
                    )
                hard_eval = self._evaluate_current_furniture_hard_state()
                checkpoint_hard = self._checkpoint_eligible_furniture_hard_state(
                    hard_eval
                )
            if checkpoint_hard and checkpoint_hard.hard_valid:
                self._remember_furniture_hard_valid_scene_state(
                    scene_state=copy.deepcopy(self.scene.to_state_dict()),
                    source=f"post-{call_kind}",
                )
                return (
                    "\n\n**Safety Controller:** deterministic hard checks passed "
                    f"after {call_kind} designer call."
                )

            reason_state = checkpoint_hard or hard_eval
            reasons = (
                "; ".join(reason_state.hard_reasons)
                if reason_state and reason_state.hard_reasons
                else "unknown deterministic hard-check failure"
            )
            rollback_state = controller.best_scene_state
            rollback_source = "best hard-valid checkpoint"
            if rollback_state is None and transaction.get("pre_hard_valid"):
                rollback_state = transaction["pre_state"]
                rollback_source = "pre-call hard-valid snapshot"

            if rollback_state is not None:
                self._restore_furniture_scene_state(rollback_state)
                controller.should_finish = True
                console_logger.info(
                    "Safety controller rolled back %s designer call to %s: %s",
                    transaction["call_kind"],
                    rollback_source,
                    reasons,
                )
                return (
                    "\n\n**Safety Controller:** rolled back this designer call to "
                    f"the {rollback_source}; deterministic hard checks failed "
                    f"({reasons}). Finish with the restored checkpoint."
                )

            console_logger.info(
                "Safety controller found hard-invalid state but no rollback "
                "snapshot is available: %s",
                reasons,
            )
            return (
                "\n\n**Safety Controller:** deterministic hard checks failed "
                f"({reasons}), but no hard-valid rollback snapshot exists yet."
            )
        finally:
            controller.end_designer_call()

    def _apply_furniture_safety_after_critique(
        self,
        scores: CritiqueWithScores,
        images_dir: Path | None,
        physics_context: str | None = None,
    ) -> tuple[str, CritiqueWithScores | None, Path | None, bool]:
        """Evaluate a critiqued scene and rollback to best if needed."""
        controller = getattr(self, "furniture_safety_controller", None)
        if not controller or not controller.enabled:
            return "", scores, images_dir, True

        hard_state_evaluation = self._evaluate_current_furniture_hard_state(
            physics_context=physics_context
        )
        checkpoint_hard_state = self._checkpoint_eligible_furniture_hard_state(
            hard_state_evaluation
        )
        candidate_state = copy.deepcopy(self.scene.to_state_dict())
        decision = controller.consider_candidate(
            scores=scores,
            scene_state=candidate_state,
            render_dir=images_dir,
            hard_state_evaluation=checkpoint_hard_state,
        )

        checkpoint_scores: CritiqueWithScores | None = None
        checkpoint_render_dir: Path | None = None
        checkpoint_accepted = decision.accepted
        if decision.accepted:
            checkpoint_scores = scores
            checkpoint_render_dir = images_dir
            self._persist_furniture_hard_valid_checkpoint(
                scene_state=candidate_state,
                source="accepted_critique",
            )
        if decision.rollback_to_best and controller.best_scene_state is not None:
            self._restore_furniture_scene_state(controller.best_scene_state)
            if controller.best_scores is not None:
                checkpoint_scores = controller.best_scores
            checkpoint_render_dir = controller.best_render_dir
            checkpoint_accepted = True
            console_logger.info(
                "Safety controller restored best hard-valid checkpoint "
                f"(weighted_score={controller.best_weighted_score:.3f})."
            )
        elif not decision.accepted:
            console_logger.info(
                "Safety controller did not accept this critique as a checkpoint; "
                "hard-invalid candidates will not be used for final rollback."
            )

        return (
            f"\n\n**Safety Controller:** {decision.message}",
            checkpoint_scores,
            checkpoint_render_dir,
            checkpoint_accepted,
        )

    def _get_model_settings(
        self,
        settings_key: str | None = None,
        tool_choice: str | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> ModelSettings | None:
        """Create ModelSettings with timeout, reasoning effort, verbosity, and tool.

        Args:
            settings_key: Key in cfg.openai.reasoning_effort and cfg.openai.verbosity
                for this agent (e.g., "designer", "critic", "planner"). If None,
                no reasoning effort or verbosity is set.
            tool_choice: Tool name to force as first call (e.g., "observe_scene").
                Resets after first tool call by default to prevent infinite loops.
            parallel_tool_calls: Whether to allow parallel tool calls. Set to False
                for planner agents to prevent race conditions on shared sessions.

        Returns:
            ModelSettings with timeout, reasoning, verbosity, and tool_choice if
            configured, None otherwise.
        """
        kwargs: dict = {}
        extra_args: dict = {}

        # Add timeout if configured (api_timeout is optional).
        if hasattr(self.cfg, "api_timeout"):
            timeout_cfg = self.cfg.api_timeout
            timeout = Timeout(
                connect=timeout_cfg.connect,
                read=timeout_cfg.read,
                write=timeout_cfg.write,
                pool=timeout_cfg.pool,
            )
            extra_args["timeout"] = timeout

        # Add service_tier if configured (non-null/non-empty).
        service_tier = getattr(self.cfg.openai, "service_tier", None)
        if service_tier:
            extra_args["service_tier"] = service_tier

        if extra_args:
            kwargs["extra_args"] = extra_args

        model = getattr(self.cfg.openai, "model", None)
        effort = None
        if settings_key and hasattr(self.cfg.openai, "reasoning_effort"):
            effort = getattr(self.cfg.openai.reasoning_effort, settings_key, None)
        request_provider = self._reasoning_request_provider()
        if request_provider == "qwen":
            # Qwen3.6 uses enable_thinking; Qwen3.8 uses reasoning_effort.
            kwargs["extra_body"] = chat_template_kwargs_from_effort(effort, model=model)
        elif request_provider == "openrouter":
            normalized_effort = chat_api_reasoning_effort(effort)
            if normalized_effort is not None:
                # The Agents SDK serializes this as the top-level
                # ``reasoning_effort`` Chat Completions parameter.  OpenRouter
                # additionally needs ``include_reasoning`` to return the
                # reasoning field instead of only billing/counting its tokens.
                kwargs["reasoning"] = Reasoning(effort=normalized_effort)
                kwargs["extra_body"] = openrouter_extra_body(
                    {"include_reasoning": True}
                )
        elif request_provider == "openai":
            normalized_effort = chat_api_reasoning_effort(effort)
            if normalized_effort is not None:
                # The Agents SDK maps this to Chat Completions'
                # reasoning_effort request field.
                kwargs["reasoning"] = Reasoning(effort=normalized_effort)

        if settings_key:
            max_tokens = self._role_max_output_tokens(settings_key)
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens

        # Add tool_choice to force specific tool call first.
        if tool_choice:
            kwargs["tool_choice"] = tool_choice

        # Add parallel_tool_calls setting if specified.
        if parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = parallel_tool_calls

        return ModelSettings(**kwargs) if kwargs else None

    def _reasoning_request_provider(self) -> str:
        """Resolve the configured reasoning request contract for this process."""
        return resolve_reasoning_provider(
            getattr(self.cfg.openai, "reasoning_provider", "qwen"),
            model_id=getattr(self.cfg.openai, "model", None),
            base_url=os.environ.get("OPENAI_BASE_URL"),
        )

    def _get_agent_instructions(
        self, prompt_enum: Any, settings_key: str, **kwargs: Any
    ) -> str:
        """Render prompt instructions and attach the configured thinking mode."""
        instructions = self.prompt_registry.get_prompt(
            prompt_enum=prompt_enum, **kwargs
        )
        effort = None
        if hasattr(self.cfg, "openai") and hasattr(self.cfg.openai, "reasoning_effort"):
            effort = getattr(self.cfg.openai.reasoning_effort, settings_key, None)
        model = getattr(self.cfg.openai, "model", None)
        directive = (
            thinking_directive_from_effort(effort, model=model)
            if self._reasoning_request_provider() == "qwen"
            else ""
        )
        return prepend_text_thinking_directive(instructions, directive)

    def _create_designer_agent(
        self, tools: list[FunctionTool], prompt_enum: Any, **prompt_kwargs: Any
    ) -> Agent:
        """Create designer agent with tools and domain-specific prompt.

        This method provides the shared pattern for designer agent creation,
        allowing subclasses to specify the prompt enum and context.

        Args:
            tools: Tools to provide to the designer.
            prompt_enum: Prompt enum from domain-specific registry.
            **prompt_kwargs: Additional kwargs for prompt template rendering.

        Returns:
            Configured designer agent.
        """
        designer_config = self.cfg.agents.designer_agent
        return Agent(
            name=designer_config.name,
            model=self.cfg.openai.model,
            tools=tools,
            instructions=self._get_agent_instructions(
                prompt_enum=prompt_enum, settings_key="designer", **prompt_kwargs
            ),
            model_settings=self._get_model_settings(settings_key="designer"),
        )

    def _create_critic_agent(
        self,
        tools: list[FunctionTool],
        prompt_enum: Any,
        output_type: type[CritiqueWithScores],
        **prompt_kwargs: Any,
    ) -> Agent:
        """Create critic agent with structured output.

        This method provides the shared pattern for critic agent creation,
        allowing subclasses to specify the prompt enum and context.

        Args:
            tools: Tools to provide to the critic.
            prompt_enum: Prompt enum from domain-specific registry.
            output_type: CritiqueWithScores subclass for structured output.
            **prompt_kwargs: Additional kwargs for prompt template rendering.

        Returns:
            Configured critic agent with domain-specific CritiqueWithScores type.
        """
        critic_config = self.cfg.agents.critic_agent
        self._critic_output_type = output_type
        return Agent(
            name=critic_config.name,
            model=self.cfg.openai.model,
            tools=tools,
            instructions=self._get_agent_instructions(
                prompt_enum=prompt_enum, settings_key="critic", **prompt_kwargs
            ),
            output_type=output_type,
            # Force observe_scene tool call first to ensure visual context.
            model_settings=self._get_model_settings(
                settings_key="critic", tool_choice="observe_scene"
            ),
        )

    def _create_planner_agent(
        self, tools: list[FunctionTool], prompt_enum: Any, **prompt_kwargs: Any
    ) -> Agent:
        """Create planner agent for workflow coordination.

        This method provides the shared pattern for planner agent creation,
        allowing subclasses to specify the prompt enum and context.

        Args:
            tools: Tools to provide to the planner.
            prompt_enum: Prompt enum from domain-specific registry.
            **prompt_kwargs: Additional kwargs for prompt template rendering.

        Returns:
            Configured planner agent.
        """
        planner_config = self.cfg.agents.planner_agent
        return Agent(
            name=planner_config.name,
            model=self.cfg.openai.model,
            tools=tools,
            instructions=self._get_agent_instructions(
                prompt_enum=prompt_enum, settings_key="planner", **prompt_kwargs
            ),
            # Disable parallel tool calls to prevent race conditions on shared
            # sessions (designer_session, critic_session). When the model returns
            # multiple tool calls in one response, they would otherwise run
            # concurrently and cause SQLite locking issues.
            model_settings=self._get_model_settings(
                settings_key="planner", parallel_tool_calls=False
            ),
            tool_use_behavior=self._planner_tools_to_final_output,
        )

    def _planner_tools_to_final_output(
        self, _context: Any, tool_results: list[Any]
    ) -> ToolsToFinalOutputResult:
        """Stop Runner only after the workflow reaches a terminal tool result."""
        if not getattr(self, "_planner_terminal_stop", False) or not tool_results:
            return ToolsToFinalOutputResult(is_final_output=False, final_output=None)
        return ToolsToFinalOutputResult(
            is_final_output=True,
            final_output=tool_results[-1].output,
        )

    def _configured_stage_execution_attempt(self) -> int:
        raw_attempt = _cfg_get(self.cfg, "stage_execution_attempt", 1)
        if isinstance(raw_attempt, bool) or (
            isinstance(raw_attempt, float) and not raw_attempt.is_integer()
        ):
            raise ValueError("stage_execution_attempt must be a positive integer")
        try:
            attempt = int(raw_attempt)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "stage_execution_attempt must be a positive integer"
            ) from exc
        if attempt < 1:
            raise ValueError("stage_execution_attempt must be a positive integer")
        return attempt

    def _role_max_output_tokens(self, settings_key: str) -> int | None:
        budgets = _cfg_get(getattr(self.cfg, "openai", None), "max_output_tokens", None)
        if budgets is None:
            return None
        value = _cfg_get(budgets, settings_key, None)
        if value is None:
            raise ValueError(f"openai.max_output_tokens.{settings_key} is required")
        if isinstance(value, bool) or (
            isinstance(value, float) and not value.is_integer()
        ):
            raise ValueError(
                f"openai.max_output_tokens.{settings_key} must be a positive integer"
            )
        try:
            budget = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"openai.max_output_tokens.{settings_key} must be a positive integer"
            ) from exc
        if budget < 1:
            raise ValueError(
                f"openai.max_output_tokens.{settings_key} must be a positive integer"
            )
        return budget

    def _provider_max_retries(self) -> int:
        """Return transport retries hidden inside one typed workflow attempt."""
        if os.environ.get("SCENEEXPERT_GROUP_METER"):
            return 0
        timeout_cfg = _cfg_get(self.cfg, "api_timeout", None)
        value = _cfg_get(timeout_cfg, "max_retries", 2)
        if isinstance(value, bool) or (
            isinstance(value, float) and not value.is_integer()
        ):
            raise ValueError("api_timeout.max_retries must be a non-negative integer")
        try:
            retries = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "api_timeout.max_retries must be a non-negative integer"
            ) from exc
        if retries < 0:
            raise ValueError("api_timeout.max_retries must be a non-negative integer")
        return retries

    def _create_sessions(
        self, session_prefix: str = "", *, stage_execution_attempt: int | None = None
    ) -> tuple[Session, Session]:
        """Create planner, designer, and critic persistent conversation history.

        Sessions are optionally wrapped with TurnTrimmingSession for memory
        management if session_memory is enabled in config.

        Args:
            session_prefix: Optional prefix for session IDs (e.g., furniture ID).

        Returns:
            Tuple of (designer_session, critic_session). The Planner session is
            assigned to ``self.planner_session`` because existing subclasses
            already unpack this method's two-value return.
        """
        attempt = (
            self._stage_execution_attempt
            if stage_execution_attempt is None
            else stage_execution_attempt
        )
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("stage_execution_attempt must be a positive integer")
        self._stage_execution_attempt = attempt
        designer_base = f"{session_prefix}designer" if session_prefix else "designer"
        critic_base = f"{session_prefix}critic" if session_prefix else "critic"
        planner_base = f"{session_prefix}planner" if session_prefix else "planner"
        suffix = f"_attempt_{attempt:02d}"
        designer_id = f"{designer_base}{suffix}"
        critic_id = f"{critic_base}{suffix}"
        planner_id = f"{planner_base}{suffix}"

        designer_sqlite = SQLiteSession(
            session_id=designer_id,
            db_path=self.logger.output_dir / f"{designer_base}.db",
        )
        critic_sqlite = SQLiteSession(
            session_id=critic_id,
            db_path=self.logger.output_dir / f"{critic_base}.db",
        )
        planner_sqlite = SQLiteSession(
            session_id=planner_id,
            db_path=self.logger.output_dir / f"{planner_base}.db",
        )

        # Wrap with memory management if configured.
        memory_cfg = self.cfg.session_memory
        if memory_cfg and memory_cfg.enabled:
            console_logger.info(
                f"Enabling turn-trimming session (keep_last_n_turns="
                f"{memory_cfg.keep_last_n_turns}, summarization="
                f"{memory_cfg.enable_summarization})"
            )
            summary_context = dict(
                stage=self.agent_type.value, scene_path=self.logger.output_dir,
                client_factory=self._summary_client,
            )
            designer_session: Session = TurnTrimmingSession(
                wrapped_session=designer_sqlite, cfg=self.cfg, **summary_context
            )
            critic_session: Session = TurnTrimmingSession(
                wrapped_session=critic_sqlite, cfg=self.cfg, **summary_context
            )
            planner_session: Session = TurnTrimmingSession(
                wrapped_session=planner_sqlite, cfg=self.cfg, **summary_context
            )
        else:
            designer_session = designer_sqlite
            critic_session = critic_sqlite
            planner_session = planner_sqlite

        self.planner_session = planner_session
        return designer_session, critic_session

    async def _run_planner_workflow(
        self,
        *,
        runner_input: Any,
        max_turns: int,
        require_initial_design: bool = True,
    ) -> RunResult:
        """Run and audit the stage Planner, including its persisted tool history."""
        planner_start = time.time()

        async def run_once(input_value: Any, *, event: str) -> RunResult:
            """Run one planner turn while keeping each attempt auditable."""
            attempt_start = time.time()
            request_start = time.perf_counter()
            attempt_prompt = {
                "instructions": getattr(self.planner, "instructions", ""),
                "runner_input": input_value,
            }
            try:
                async with self._reasoning_persistence_context_for_session(
                    self.planner_session
                ):
                    result, decision_id = await _run_routed_agent(
                        self, role="planner", event=event,
                        starting_agent=self.planner,
                        input=input_value,
                        session=self.planner_session,
                        max_turns=max_turns,
                    )
            except Exception as exc:
                self._record_module_timing(
                    "planner",
                    event,
                    attempt_start,
                    extra={"status": "failed", "error": type(exc).__name__},
                )
                self._record_llm_call_debug(
                    agent_role="planner",
                    event=event,
                    prompt=attempt_prompt,
                    error=f"{type(exc).__name__}: {exc}",
                    exception=exc,
                    elapsed_sec=time.perf_counter() - request_start,
                )
                raise
            self._record_module_timing(
                "planner",
                event,
                attempt_start,
                extra={"status": "completed"},
            )
            self._record_llm_call_debug(
                agent_role="planner",
                event=event,
                prompt=attempt_prompt,
                output=result.final_output or "",
                result=result,
                elapsed_sec=time.perf_counter() - request_start,
                decision_id=decision_id,
            )
            return result

        result = await run_once(runner_input, event="coordinate_stage")

        # A planner can return a natural-language acknowledgement, or a designer
        # workflow can finish without committing a scene mutation. Both require
        # one bounded recovery turn, but they are different failure modes and
        # must remain distinguishable in the terminal status.
        if (
            require_initial_design
            and getattr(self, "_planner_successful_designer_mutations", 0) == 0
        ):
            terminal_failure = getattr(self, "_planner_terminal_failure", None)
            if isinstance(terminal_failure, dict) and not terminal_failure.get(
                "recovered", False
            ):
                failure_text = self._planner_terminal_failure_text()
                self._persist_planner_failure_diagnostics(
                    error_type=str(
                        terminal_failure.get("error_type") or "RuntimeError"
                    ),
                    error=failure_text,
                    finish_reason="child_delegation_failure",
                    final_output=getattr(result, "final_output", "") or "",
                    recovery_attempted=False,
                )
                planner_failure = self._planner_child_failure(terminal_failure)
                raise planner_failure from getattr(
                    self, "_planner_terminal_exception", None
                )
            workflow_calls = getattr(self, "_planner_designer_workflow_calls", 0)
            if workflow_calls:
                recovery_input = (
                    "MANDATORY NO-MUTATION RECOVERY: a designer workflow was called "
                    "but produced no committed scene mutation. Do not repeat a "
                    "one-shot request_initial_design() call. Inspect the returned "
                    "failure evidence and immediately call request_design_change() "
                    "once with a concrete alternative that respects the open circuit "
                    "breaker and remaining workflow budget."
                )
                console_logger.warning(
                    "Planner designer workflow produced no committed mutation; "
                    "running one bounded no-mutation recovery turn."
                )
            else:
                recovery_input = (
                    "MANDATORY WORKFLOW RECOVERY: your previous turn returned without "
                    "calling a workflow tool, so no design work has been completed. "
                    "Do not return a summary, ask a question, or describe what you "
                    "would do. Immediately execute the workflow now. For placement "
                    "stages, call select_placement_style() first if it has not already "
                    "been called; then call request_initial_design(). For non-placement "
                    "stages, call request_initial_design() immediately. Continue using "
                    "the workflow tools only after the initial design tool has returned."
                )
                console_logger.warning(
                    "Planner returned without request_initial_design; running one "
                    "mandatory workflow recovery turn."
                )
            # ``finish_stage`` marks the planner budget exhausted.  That marker
            # is valid only after initial design and must not block this recovery.
            self._planner_budget_exhausted = False
            result = await run_once(
                recovery_input,
                event="coordinate_stage_recovery",
            )
            terminal_failure = getattr(self, "_planner_terminal_failure", None)
            if isinstance(terminal_failure, dict) and not terminal_failure.get(
                "recovered", False
            ):
                planner_failure = self._planner_child_failure(terminal_failure)
                raise planner_failure from getattr(
                    self, "_planner_terminal_exception", None
                )
            if getattr(self, "_planner_successful_designer_mutations", 0) == 0:
                workflow_calls = getattr(self, "_planner_designer_workflow_calls", 0)
                if workflow_calls:
                    evidence = {
                        "last_workflow": dict(
                            getattr(
                                self,
                                "_planner_last_designer_workflow_evidence",
                                {},
                            )
                        )
                    }
                    if isinstance(terminal_failure, dict):
                        evidence["terminal_failure"] = dict(terminal_failure)
                    planner_failure = PlannerWorkflowNoMutationError(
                        stage=self.agent_type.value,
                        workflow_calls=workflow_calls,
                        successful_mutations=0,
                        operation=(
                            getattr(
                                self,
                                "_planner_last_designer_workflow_operation",
                                "",
                            )
                            or "unknown"
                        ),
                        evidence=evidence,
                        stage_execution_attempt=getattr(
                            self, "_stage_execution_attempt", 1
                        ),
                    )
                else:
                    planner_failure = PlannerStageFailure(
                        reason="no_tool_call",
                        stage=self.agent_type.value,
                        workflow_calls=0,
                        successful_mutations=0,
                        operation="request_initial_design",
                        stage_execution_attempt=getattr(
                            self, "_stage_execution_attempt", 1
                        ),
                        retryable=False,
                        evidence={"recovery_turn": "mandatory_workflow"},
                    )
                self._persist_planner_failure_diagnostics(
                    error_type=type(planner_failure).__name__,
                    error=str(planner_failure),
                    finish_reason="no_scene_mutation_after_recovery",
                    final_output=getattr(result, "final_output", "") or "",
                    recovery_attempted=True,
                )
                raise planner_failure
        elif (
            getattr(self, "_planner_review_existing", False)
            and self._planner_review_existing_workflow_calls == 0
        ):
            recovery_input = (
                "MANDATORY EXISTING-CANDIDATE RECOVERY: this stage starts from a "
                "restored furniture candidate. Do not create an initial design and "
                "do not finish yet. Immediately call request_critique() to inspect "
                "the candidate, then call request_design_change() only when the "
                "critique identifies a concrete repair."
            )
            console_logger.warning(
                "Planner returned without reviewing the existing candidate; "
                "running one mandatory workflow recovery turn."
            )
            self._planner_budget_exhausted = False
            result = await run_once(
                recovery_input,
                event="coordinate_existing_candidate_recovery",
            )
            if self._planner_review_existing_workflow_calls == 0:
                planner_failure = PlannerStageFailure(
                    reason="no_tool_call",
                    stage=self.agent_type.value,
                    workflow_calls=0,
                    successful_mutations=0,
                    operation="request_critique",
                    stage_execution_attempt=getattr(
                        self, "_stage_execution_attempt", 1
                    ),
                    retryable=False,
                    evidence={"recovery_turn": "existing_candidate"},
                )
                self._persist_planner_failure_diagnostics(
                    error_type=type(planner_failure).__name__,
                    error=str(planner_failure),
                    finish_reason="no_existing_candidate_workflow_after_recovery",
                    final_output=getattr(result, "final_output", "") or "",
                    recovery_attempted=True,
                )
                raise planner_failure

        self._record_module_timing(
            "planner",
            "coordinate_stage_total",
            planner_start,
            extra={"status": "completed"},
        )
        return result

    @staticmethod
    def _session_db_path_for(session: Any) -> str | Path | None:
        """Return the underlying SQLite path for wrapped or direct sessions."""
        inner = getattr(session, "wrapped_session", session)
        return getattr(inner, "db_path", None)

    def _reasoning_persistence_context_for_session(self, session: Any):
        """Create a task-local, fail-open persistence context for a session."""
        return reasoning_persistence_context(
            session_id=getattr(session, "session_id", "unknown"),
            db_path=self._session_db_path_for(session),
        )

    def _summary_client(self):
        """Reuse the same instrumented summary client across this agent's sessions."""
        if getattr(self, "_session_summary_client", None) is None:
            self._session_summary_client = self._new_provider_client()
        return self._session_summary_client

    def _new_provider_client(self):
        return ReasoningPersistenceAsyncOpenAIClient(
            base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
            api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
            max_retries=self._provider_max_retries(),
            **client_options(dispatch_hooks=async_dispatch_hooks()),
        )

    def _create_run_config(self, *, role: str = "", event: str = "") -> RunConfig:
        """Create RunConfig with intra-turn image filter if enabled.

        The filter strips images from older observe_scene outputs within a turn,
        keeping only the last N observations with images intact. This reduces
        token usage when agents call observe_scene multiple times within a turn.

        Returns:
            RunConfig with call_model_input_filter set if enabled, empty otherwise.
        """
        # Use an OpenAIProvider pointed at the vLLM endpoint so that model names
        # with arbitrary org prefixes (e.g. "Qwen/...") are passed through as-is
        # instead of being routed through MultiProvider's prefix registry.
        # use_responses=False forces /chat/completions instead of /responses,
        # because vLLM's --tool-call-parser hermes only works on /chat/completions.
        openai_client = self._new_provider_client()
        provider = OpenAIProvider(
            openai_client=openai_client,
            use_responses=False,
        )
        provider = wrap_pair_provider(provider)
        intra_cfg = self.cfg.session_memory.intra_turn_observation_stripping
        if intra_cfg.enabled:
            return RunConfig(
                model_provider=provider,
                call_model_input_filter=IntraTurnImageFilter(
                    cfg=self.cfg,
                    strip_prior_turn_images=(
                        role == "designer"
                        and event == "request_design_change"
                        and self.agent_type == AgentType.FURNITURE
                    ),
                ),
            )

        return RunConfig(model_provider=provider)

    def _should_reset_to_checkpoint(
        self,
        current_scores: CritiqueWithScores,
        previous_scores: CritiqueWithScores | None,
    ) -> tuple[bool, str]:
        """Check if current scores warrant resetting to previous checkpoint.

        Uses same threshold logic as planner agent instructions.

        Args:
            current_scores: Scores for the current scene state.
            previous_scores: Scores from the previous checkpoint (N-1).

        Returns:
            (should_reset, reason) tuple where reason explains which threshold
            was exceeded.
        """
        if previous_scores is None:
            return False, ""

        # Check single category drops.
        current_scores_list = current_scores.get_scores()
        previous_scores_list = previous_scores.get_scores()
        for current_score, previous_score in zip(
            current_scores_list, previous_scores_list
        ):
            drop = previous_score.grade - current_score.grade

            if drop >= self.cfg.reset_single_category_threshold:
                return True, f"{current_score.name} dropped {drop} points"

        # Check total sum drop.
        current_sum = compute_total_score(current_scores)
        previous_sum = compute_total_score(previous_scores)
        total_drop = previous_sum - current_sum

        if total_drop >= self.cfg.reset_total_sum_threshold:
            return True, f"total score dropped {total_drop} points"

        return False, ""

    @log_scene_action
    def _perform_checkpoint_reset(self, checkpoint_state_dict: dict) -> None:
        """Restore scene and scores to previous checkpoint (N-1).

        This is the core reset operation shared by both the planner tool
        and the final scene validation logic.

        Args:
            checkpoint_state_dict: Checkpoint state dictionary to restore from.
                During normal operation, this is self.previous_scene_checkpoint.
                During replay, this is the logged checkpoint state.
        """
        # Restore scene from checkpoint (N-1 iteration).
        self.scene.restore_from_state_dict(checkpoint_state_dict)

        # Clear render cache to force new renders after reset.
        self.rendering_manager.clear_cache()

        # Reset score tracking to previous checkpoint state.
        # Note: During replay, these may be None which is okay.
        if self.previous_checkpoint_scores is not None:
            self.checkpoint_scores = copy.deepcopy(self.previous_checkpoint_scores)
            self.previous_scores = copy.deepcopy(self.previous_checkpoint_scores)

        # Invalidate current checkpoint since we went back.
        # Note: During replay, these may be None which is okay.
        if self.previous_scene_checkpoint is not None:
            self.scene_checkpoint = self.previous_scene_checkpoint
            self.checkpoint_render_dir = self.previous_checkpoint_render_dir

    @abstractmethod
    def _get_final_scores_directory(self) -> Path:
        """Get the directory path for saving final scene scores.

        Returns:
            Path to the directory where final scores should be saved.
        """

    async def _finalize_scene_and_scores(self) -> None:
        """Validate final scene against thresholds and save scores.

        This method checks if the final scene's scores are degraded compared
        to the previous checkpoint. If so, it resets to the better checkpoint.
        Finally, it copies the scores to the final_scene directory for easy access.

        The final directory path is determined by the subclass implementation
        of _get_final_scores_directory().
        """
        controller = getattr(self, "furniture_safety_controller", None)
        should_restore_best = False
        if (
            controller
            and controller.enabled
            and controller.best_scene_state is not None
        ):
            should_restore_best = controller.best_scores is not None
            if not should_restore_best:
                current_hard_state = self._checkpoint_eligible_furniture_hard_state(
                    self._evaluate_current_hard_state()
                )
                should_restore_best = (
                    current_hard_state is None or not current_hard_state.hard_valid
                )

        if should_restore_best:
            self._restore_furniture_scene_state(controller.best_scene_state)
            self.scene_checkpoint = copy.deepcopy(controller.best_scene_state)
            if controller.best_scores is not None:
                self.checkpoint_scores = controller.best_scores
            if controller.best_render_dir is not None:
                self.checkpoint_render_dir = controller.best_render_dir
                self.final_render_dir = controller.best_render_dir
            console_logger.info(
                "Final furniture scene restored to best hard-valid checkpoint "
                f"(weighted_score={controller.best_weighted_score:.3f})."
            )
        elif (
            controller
            and controller.enabled
            and controller.best_scene_state is not None
            and controller.best_scores is None
        ):
            console_logger.info(
                "Final furniture scene retained because the current state is "
                "deterministically hard-valid and the rollback snapshot is unscored."
            )

        # Check if final scores warrant resetting to previous checkpoint.
        # Use previous_scores (actual final critique) vs checkpoint_scores (last checkpoint).
        # Note: Final critique uses update_checkpoint=False, so previous_scores holds the
        # actual final scores while checkpoint_scores holds the last iteration's scores.
        if self.previous_scores is not None and self.checkpoint_scores is not None:
            should_reset, reason = self._should_reset_to_checkpoint(
                current_scores=self.previous_scores,
                previous_scores=self.checkpoint_scores,
            )

            console_logger.debug(
                f"Reset check result: should_reset={should_reset}, reason={reason}"
            )

            if should_reset:
                console_logger.info(
                    f"Final scene scores are degraded ({reason}). "
                    f"Resetting to checkpoint (N-1)."
                )

                # Restore scene to checkpoint (N-1) directly. Don't use
                # _perform_checkpoint_reset() here since that's designed for mid-loop
                # resets and modifies checkpoint tracking variables.
                self.scene.restore_from_state_dict(self.scene_checkpoint)
                self.rendering_manager.clear_cache()

                scores_parts = [
                    f"{score.name}={score.grade}"
                    for score in self.checkpoint_scores.get_scores()
                ]
                console_logger.info(
                    f"Final scene restored to checkpoint state. "
                    f"Checkpoint scores: {', '.join(scores_parts)}"
                )

                # Update final_render_dir to point to restored checkpoint's render.
                self.final_render_dir = self.checkpoint_render_dir

        if self._final_hard_validation_enabled():
            final_hard_state = self._checkpoint_eligible_furniture_hard_state(
                self._evaluate_current_hard_state()
            )
            final_hard_state, _, final_repair_actions = (
                self._try_deterministic_repair_for_hard_state(
                    final_hard_state,
                    source="finalize",
                )
            )
            if final_repair_actions:
                console_logger.info(
                    "Deterministic repair attempted during finalization: %s",
                    "; ".join(final_repair_actions),
                )
            final_hard_state = self._checkpoint_eligible_furniture_hard_state(
                self._evaluate_current_hard_state()
            )
            if final_hard_state is not None and not final_hard_state.hard_valid:
                if getattr(controller, "best_scene_state", None) is not None:
                    self._restore_furniture_scene_state(controller.best_scene_state)
                    self.scene_checkpoint = copy.deepcopy(controller.best_scene_state)
                    if controller.best_scores is not None:
                        self.checkpoint_scores = controller.best_scores
                    if controller.best_render_dir is not None:
                        self.checkpoint_render_dir = controller.best_render_dir
                        self.final_render_dir = controller.best_render_dir
                    console_logger.info(
                        "Final hard-check failed after repair; restored best "
                        "hard-valid checkpoint instead of failing the stage."
                    )
                    final_hard_state = self._checkpoint_eligible_furniture_hard_state(
                        self._evaluate_current_hard_state()
                    )
                    if final_hard_state is None or final_hard_state.hard_valid:
                        reasons = ""
                    else:
                        reasons = "; ".join(final_hard_state.hard_reasons)
                else:
                    reasons = "; ".join(final_hard_state.hard_reasons)
            if final_hard_state is not None and not final_hard_state.hard_valid:
                reasons = "; ".join(final_hard_state.hard_reasons)
                stage_name = self.agent_type.value.replace("_", " ").capitalize()
                delegation_failure = self._planner_terminal_failure_text()
                failure_context = (
                    f" after {delegation_failure}" if delegation_failure else ""
                )
                console_logger.error(
                    "%s stage failed%s with unresolved deterministic hard constraints: %s",
                    stage_name,
                    failure_context,
                    reasons,
                )
                raise RuntimeError(
                    f"{stage_name} stage failed{failure_context} with unresolved "
                    "hard constraints: "
                    f"{reasons}"
                )
            if final_hard_state is None or final_hard_state.hard_valid:
                self._mark_planner_terminal_failure_recovered()

        # Copy final scores and renders to per-stage directory.
        # Use final_render_dir (tracks actual last render) instead of checkpoint_render_dir
        # (which may be stale when final critique uses update_checkpoint=False).
        render_dir_to_copy = self.final_render_dir or self.checkpoint_render_dir
        if render_dir_to_copy is not None:
            final_scene_dir = self._get_final_scores_directory()
            final_scene_dir.mkdir(parents=True, exist_ok=True)

            # Copy scores.
            scores_source = render_dir_to_copy / "scores.yaml"
            if scores_source.exists():
                scores_dest = final_scene_dir / "scores.yaml"
                shutil.copy(scores_source, scores_dest)
                console_logger.info(f"Saved final scores to {scores_dest}")
            else:
                console_logger.warning(
                    f"Scores file not found at {scores_source}, cannot copy"
                )

            controller = getattr(self, "furniture_safety_controller", None)
            plausibility_report = (
                getattr(controller, "best_plausibility_report", None)
                if controller and controller.enabled
                else None
            )
            if plausibility_report:
                plausibility_dest = final_scene_dir / "plausibility.yaml"
                with open(plausibility_dest, "w") as f:
                    yaml.dump(
                        data=plausibility_report,
                        stream=f,
                        default_flow_style=False,
                        sort_keys=False,
                    )
                console_logger.info(
                    f"Saved deterministic plausibility report to {plausibility_dest}"
                )

            # Copy render images.
            render_images = list(render_dir_to_copy.glob("*.png"))
            if render_images:
                for img_path in render_images:
                    img_dest = final_scene_dir / img_path.name
                    shutil.copy(img_path, img_dest)
                console_logger.info(
                    f"Copied {len(render_images)} render images to {final_scene_dir}"
                )
            else:
                console_logger.warning(
                    f"No render images found in {render_dir_to_copy}"
                )

    def _create_reset_checkpoint_tool(self) -> FunctionTool:
        """Create tool for resetting scene to previous checkpoint.

        Returns:
            FunctionTool that allows agents to reset to previous checkpoint.
        """

        @function_tool
        async def reset_scene_to_checkpoint(reason: str) -> str:
            """Reset scene to previous iteration state when changes made it worse.

            Use this when the designer's changes resulted in significant score
            degradation.

            Args:
                reason: Explanation of why you're resetting.

            Returns:
                Confirmation with checkpoint details and scores.
            """
            console_logger.info("Tool called: reset_scene_to_checkpoint")
            if self._planner_budget_exhausted:
                return self._planner_budget_stop_message("reset_scene_to_checkpoint")

            if (
                self.previous_scene_checkpoint is None
                or self.previous_checkpoint_scores is None
            ):
                console_logger.warning("No previous checkpoint available to reset to.")
                return (
                    "ERROR: No previous checkpoint available to reset to. "
                    "You must call request_critique() at least twice to create "
                    "enough checkpoints for reset functionality."
                )

            self._perform_checkpoint_reset(
                checkpoint_state_dict=self.previous_scene_checkpoint
            )

            # Log reset event.
            console_logger.info(f"Scene reset to checkpoint. Reason: {reason}")

            # Return confirmation with checkpoint scores.
            # Build scores string dynamically using get_scores() for agent-agnostic output.
            scores_parts = [
                f"{score.name}={score.grade}"
                for score in self.checkpoint_scores.get_scores()
            ]
            scores_str = ", ".join(scores_parts)

            return (
                f"Scene reset to state from 2 iterations ago.\n"
                f"Checkpoint scores: {scores_str}\n"
                f"Reset reason: {reason}\n"
                "Continue with design improvements from this restored state."
            )

        return reset_scene_to_checkpoint

    def _create_placement_style_tool(self) -> FunctionTool:
        """Create tool for selecting placement style (natural vs perfect).

        Returns:
            FunctionTool that allows agents to select placement style.
        """

        @function_tool
        def select_placement_style(style: str) -> str:
            """Select placement style based on scene prompt analysis.

            MUST be called FIRST before any placement operations.

            Analyzes the scene description to determine whether to use:
            - "natural": Realistic, lived-in scenes with slight imperfections
            - "perfect": Precise, exhibition-quality placement with no variation

            Args:
                style: Either "natural" or "perfect"

            Returns:
                Confirmation of selected style and readiness for placement.
            """
            style_lower = style.lower()
            if style_lower == "natural":
                mode = PlacementNoiseMode.NATURAL
            elif style_lower == "perfect":
                mode = PlacementNoiseMode.PERFECT
            else:
                console_logger.warning(
                    f"Invalid placement style '{style}', defaulting to 'natural'"
                )
                mode = PlacementNoiseMode.NATURAL
                style_lower = "natural"

            # Set noise profile on domain-specific tools.
            self._set_placement_noise_profile(mode)
            self.placement_style = style_lower

            return (
                f"Placement style set to '{style_lower}'. "
                f"Ready for placement with {style_lower} variation."
            )

        return select_placement_style

    def _reset_planner_budget_tracking(self) -> None:
        self._planner_initial_design_tool_calls = 0
        self._planner_designer_workflow_calls = 0
        self._planner_last_designer_workflow_operation = ""
        self._planner_last_designer_workflow_evidence = {}
        self._planner_successful_designer_mutations = 0
        self._planner_critique_tool_calls = 0
        self._planner_design_change_tool_calls = 0
        self._planner_budget_exhausted = False
        self._planner_terminal_stop = False
        self._planner_terminal_failure = None
        self._planner_terminal_exception = None
        self._critic_failed = False
        self._pending_hard_repair_hint = ""
        self._hard_repair_design_change_calls = 0
        self._planner_review_existing_workflow_calls = 0

    def _planner_scene_hash(self) -> str:
        """Return the committed state hash used to audit designer mutations."""
        for attribute in ("scene", "layout"):
            state = getattr(self, attribute, None)
            content_hash = getattr(state, "content_hash", None)
            if callable(content_hash):
                return str(content_hash())
        raise RuntimeError(
            f"{type(self).__name__} has no hashable scene or layout state for "
            "planner mutation accounting"
        )

    def _record_successful_designer_mutation(self, before_hash: str) -> None:
        """Count only designer calls whose final committed scene state changed."""
        if self._planner_scene_hash() != before_hash:
            self._planner_successful_designer_mutations += 1

    def _record_designer_workflow_attempt(self, operation: str) -> None:
        """Audit a designer call independently from its committed mutation."""
        self._planner_designer_workflow_calls += 1
        self._planner_last_designer_workflow_operation = operation

    def _record_designer_workflow_evidence(self, operation: str, result: Any) -> None:
        """Keep a bounded terminal summary for cross-process failure diagnosis."""
        self._planner_last_designer_workflow_evidence = {
            "operation": operation,
            "result_type": type(result).__name__,
            "result": str(result)[-2000:],
        }

    def _persist_runtime_failure_checkpoint(self, failure: dict[str, Any]) -> None:
        """Persist only a previously mutated scene for bounded runtime salvage.

        A child failure before any committed designer mutation has no usable
        stage output and must continue through the normal failure path.  The
        snapshot is additive evidence; policy selection happens at the stage
        orchestration boundary where strict mode remains authoritative.
        """
        if getattr(self, "_planner_successful_designer_mutations", 0) <= 0:
            return
        logger = getattr(self, "logger", None)
        if logger is None or not hasattr(logger, "log_scene"):
            return
        scene_hash = self._planner_scene_hash()
        checkpoint_name = f"runtime_failure_{self.agent_type.value}"
        try:
            checkpoint_dir = logger.log_scene(self.scene, name=checkpoint_name)
            state_path = Path(checkpoint_dir) / "scene_state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            objects = state.get("objects") if isinstance(state, dict) else None
            valid = isinstance(objects, (dict, list)) and bool(objects)
        except (
            AttributeError,
            OSError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            failure["checkpoint"] = {
                "validation": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            return
        checkpoint = {
            "path": str(state_path),
            "scene_hash": scene_hash,
            "validation": "passed" if valid else "failed",
            "persisted": True,
        }
        failure["checkpoint"] = checkpoint
        metadata = getattr(self.scene, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
            self.scene.metadata = metadata
        metadata["scenesmith_runtime_failure"] = dict(failure)

    def _persist_planner_failure_diagnostics(
        self,
        *,
        error_type: str,
        error: str,
        finish_reason: str,
        final_output: str,
        recovery_attempted: bool,
    ) -> dict[str, Any]:
        """Attach read-only planner counters to the scene before re-raising.

        This evidence is intentionally policy-free: it neither suppresses the
        native exception nor asks SceneExpert to repair it.  The hook layer can
        mirror the payload into a partial trace when enabled.
        """
        terminal_failure = dict(getattr(self, "_planner_terminal_failure", None) or {})
        checkpoint_state = {
            "runtime_failure_checkpoint": dict(
                terminal_failure.get("checkpoint") or {}
            ),
            "has_current_checkpoint": (
                getattr(self, "scene_checkpoint", None) is not None
            ),
            "has_previous_checkpoint": (
                getattr(self, "previous_scene_checkpoint", None) is not None
            ),
            "checkpoint_scene_hash": str(
                getattr(self, "checkpoint_scene_hash", None) or ""
            ),
            "checkpoint_render_dir": str(
                getattr(self, "checkpoint_render_dir", None) or ""
            ),
            "final_render_dir": str(getattr(self, "final_render_dir", None) or ""),
        }
        payload = {
            "schema_version": "scenesmith.planner_failure.v1",
            "stage": self.agent_type.value,
            "error_type": str(error_type or "RuntimeError"),
            "error": str(error),
            "finish_reason": str(finish_reason),
            "recovery_attempted": bool(recovery_attempted),
            "planner_final_output": str(final_output or "")[:4000],
            "initial_design_tool_calls": int(
                getattr(self, "_planner_initial_design_tool_calls", 0)
            ),
            "critique_tool_calls": int(
                getattr(self, "_planner_critique_tool_calls", 0)
            ),
            "design_change_tool_calls": int(
                getattr(self, "_planner_design_change_tool_calls", 0)
            ),
            "orchestration_calls": int(
                getattr(self, "_planner_orchestration_calls", 0)
            ),
            "successful_designer_mutations": int(
                getattr(self, "_planner_successful_designer_mutations", 0)
            ),
            "review_existing_workflow_calls": int(
                getattr(self, "_planner_review_existing_workflow_calls", 0)
            ),
            "budget_exhausted": bool(getattr(self, "_planner_budget_exhausted", False)),
            "terminal_stop": bool(getattr(self, "_planner_terminal_stop", False)),
            "terminal_failure": terminal_failure,
            "checkpoint_state": checkpoint_state,
        }
        state = getattr(self, "scene", None)
        if state is None:
            state = getattr(self, "layout", None)
        if state is None:
            return payload
        metadata = getattr(state, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
            try:
                state.metadata = metadata
            except (AttributeError, TypeError):
                return payload
        metadata["scenesmith_planner_failure"] = payload
        return payload

    def _stop_planner_after_failure(self, reason: str) -> str:
        """Convert a nested agent failure into a deterministic planner stop."""
        self._planner_budget_exhausted = True
        self._planner_terminal_stop = True
        controller = getattr(self, "furniture_safety_controller", None)
        if controller and getattr(controller, "enabled", False):
            controller.should_finish = True
        return (
            f"STOP: {reason} Do not restart the initial design or call more "
            "planner tools. Return the final concise workflow summary now."
        )

    def _planner_terminal_failure_text(self) -> str:
        failure = getattr(self, "_planner_terminal_failure", None)
        if not isinstance(failure, dict):
            return ""
        return (
            f"{failure.get('child_agent', 'child')} delegation "
            f"{failure.get('operation', 'unknown')} failed with "
            f"{failure.get('error_type', 'Exception')}: "
            f"{failure.get('error', '')}"
        ).strip()

    def _planner_child_failure(self, failure: dict[str, Any]) -> PlannerStageFailure:
        """Translate a child exception into a bounded, chainable planner failure."""
        root_error_type = str(failure.get("error_type") or "Exception")
        root_error_message = str(failure.get("error") or "")
        retryable = root_error_type in {
            "APITimeoutError",
            "APIConnectionError",
            "ConnectionError",
            "MaxTurnsExceeded",
            "Timeout",
            "TimeoutError",
        }
        evidence = {
            "child_agent": str(failure.get("child_agent") or "child"),
            "recovered": bool(failure.get("recovered", False)),
        }
        checkpoint = failure.get("checkpoint")
        if isinstance(checkpoint, dict):
            evidence["checkpoint"] = dict(checkpoint)
        return PlannerStageFailure(
            reason="child_failure",
            stage=self.agent_type.value,
            workflow_calls=getattr(self, "_planner_designer_workflow_calls", 0),
            successful_mutations=getattr(
                self, "_planner_successful_designer_mutations", 0
            ),
            operation=str(failure.get("operation") or "unknown"),
            stage_execution_attempt=getattr(self, "_stage_execution_attempt", 1),
            retryable=retryable,
            root_error_type=root_error_type,
            root_error_message=root_error_message,
            evidence=evidence,
        )

    def _mark_planner_terminal_failure_recovered(self) -> None:
        failure = getattr(self, "_planner_terminal_failure", None)
        if not isinstance(failure, dict) or failure.get("recovered"):
            return
        failure["recovered"] = True
        self._record_planner_orchestration(
            call_id=f"{self.agent_type.value}:deterministic_recovery",
            phase="resume",
            operation=str(failure.get("operation") or "unknown"),
            child_agent=str(failure.get("child_agent") or "child"),
            status="recovered",
            detail={
                "error_type": failure.get("error_type"),
                "error": failure.get("error"),
            },
        )

    def _planner_context_limit(self, key: str, default: int) -> int:
        limits_cfg = getattr(self.cfg, "planner_context_limits", None)
        try:
            return int(_cfg_get(limits_cfg, key, default))
        except (TypeError, ValueError):
            return default

    def _truncate_planner_tool_output(
        self,
        text: str,
        *,
        label: str,
        max_chars: int,
    ) -> str:
        """Keep planner tool outputs bounded inside a single Runner.run."""
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        head_chars = max_chars // 2
        tail_chars = max_chars - head_chars
        console_logger.info(
            "Truncated %s result for planner context from %d to %d chars",
            label,
            len(text),
            max_chars,
        )
        return (
            text[:head_chars]
            + "\n\n[... planner context truncated; middle omitted ...]\n\n"
            + text[-tail_chars:]
        )

    def _planner_budget_stop_message(self, tool_name: str) -> str:
        self._planner_budget_exhausted = True
        next_action = (
            "Use the pending deterministic hard-check repair before finishing."
            if self._hard_repair_allowance_available()
            else "Call finish_stage() now."
        )
        return (
            f"{tool_name} is blocked because the configured "
            f"max_critique_rounds={self.cfg.max_critique_rounds} budget has "
            "been reached. Do not request another scored critique cycle. "
            f"{next_action}"
        )

    def _planner_budget_hint_after_critique(self) -> str:
        if self._planner_critique_tool_calls < int(self.cfg.max_critique_rounds):
            return ""
        return (
            "\n\n[Planner budget] This is the last allowed planner critique. "
            "If changes are still needed, call request_design_change() once to "
            "address the critique, then return the final summary. Do not call "
            "request_critique() again."
        )

    def _planner_budget_hint_after_design_change(self) -> str:
        if self._planner_design_change_tool_calls < int(self.cfg.max_critique_rounds):
            return ""
        self._planner_budget_exhausted = True
        return (
            "\n\n[Planner budget] The configured critique-improvement cycle "
            "budget is complete. Do not call more planner tools. Return the "
            "final concise workflow summary now; the final critique will be "
            "computed automatically."
        )

    def _auto_score_after_design_attempts_enabled(self) -> bool:
        """Whether planner-level design attempts should be critiqued immediately."""
        return bool(_cfg_get(self.cfg, "auto_score_after_design_attempts", False))

    async def _score_design_attempt_if_configured(self, attempt_label: str) -> str:
        """Run a critique after a planner-level design attempt when configured.

        This closes the candidate-evaluation loop without scoring every transient
        observe_scene render inside a designer call.  The critic's forced
        observe_scene step saves scores.yaml next to the render for the current
        final candidate state.
        """
        if not self._auto_score_after_design_attempts_enabled():
            return ""
        if self.cfg.max_critique_rounds <= 0:
            return ""
        if self._planner_budget_exhausted or self._planner_critique_tool_calls >= int(
            self.cfg.max_critique_rounds
        ):
            self._planner_budget_exhausted = True
            return (
                "\n\n[Auto scoring] The scored-candidate budget is already "
                "complete, so this design attempt was not scored again. "
                + (
                    "The pending deterministic hard repair must now be finalized."
                    if self._hard_repair_allowance_available()
                    else "Finish the stage and let final validation evaluate it."
                )
            )

        current_hash = self.scene.content_hash()
        if (
            self.checkpoint_scene_hash is not None
            and current_hash == self.checkpoint_scene_hash
        ):
            return (
                "\n\n[Auto scoring] Scene is unchanged since the previous scored "
                f"candidate; skipped duplicate critique after {attempt_label}."
            )

        self._planner_critique_tool_calls += 1
        score_start = time.time()
        console_logger.info(
            "Auto-scoring planner-level design attempt after %s", attempt_label
        )
        try:
            critique = await self._run_planner_delegation(
                operation=f"auto_score_after_{attempt_label.replace(' ', '_')}",
                child_agent="critic",
                action=lambda: self._request_critique_impl(update_checkpoint=True),
            )
        except Exception as exc:
            self._critic_failed = True
            console_logger.exception(
                "Automatic critic scoring failed after %s; stopping planner",
                attempt_label,
            )
            return "\n\n" + self._stop_planner_after_failure(
                "Critic scoring failed with " f"{type(exc).__name__}: {exc}."
            )
        self._record_module_timing(
            "planner",
            f"auto_score_after_{attempt_label.replace(' ', '_')}",
            score_start,
        )
        budget_hint = ""
        if self._planner_critique_tool_calls >= int(self.cfg.max_critique_rounds):
            self._planner_budget_exhausted = True
            budget_hint = (
                "\n\n[Planner budget] The configured scored-candidate budget "
                "is complete. Do not request another critique cycle. "
                + (
                    "A pending deterministic hard repair remains and may be "
                    "executed once before final validation."
                    if self._hard_repair_allowance_available()
                    else "Call finish_stage() now."
                )
            )
        return (
            f"\n\n## Auto Critique After {attempt_label.title()}\n"
            f"{critique}"
            f"{budget_hint}"
        )

    def _create_planner_tools(self) -> list[FunctionTool]:
        """Create planner tools for the design workflow.

        Returns tools that the planner uses to coordinate designer and critic:
        - select_placement_style: Set natural vs perfect placement (placement agents only)
        - request_initial_design: Request initial design from designer
        - request_critique: Request evaluation from critic
        - request_design_change: Request design modifications based on feedback
        - reset_scene_to_checkpoint: Reset to last checkpoint state

        Returns:
            List of function tools for planner agent.
        """
        self._reset_planner_budget_tracking()

        async def consume_pending_hard_repair(instruction: str, *, source: str) -> str:
            """Consume the single pending hard-repair handoff and stop Runner."""
            if not self._hard_repair_allowance_available():
                return (
                    "FINISH_STAGE_BLOCKED: no bounded hard-repair allowance is "
                    "currently available."
                )
            repair_hint = self._pending_hard_repair_hint
            repair_instruction = (
                f"{instruction}\n\nMANDATORY HARD-CHECK REPAIR: {repair_hint}"
            )
            # Consume before delegation so a failed child call cannot be retried in
            # a planner loop and obscure its original failure.
            self._hard_repair_design_change_calls += 1
            self._record_designer_workflow_attempt("request_design_change")
            scene_hash_before = self._planner_scene_hash()
            try:
                result = await self._run_planner_delegation(
                    operation="request_design_change",
                    child_agent="designer",
                    action=lambda: self._request_design_change_impl(repair_instruction),
                    detail={"instruction": repair_instruction, "source": source},
                )
                self._record_successful_designer_mutation(scene_hash_before)
                self._record_designer_workflow_evidence("request_design_change", result)
            except Exception as exc:
                console_logger.exception("Planner hard-repair design change failed")
                return self._stop_planner_after_failure(
                    "Designer hard repair failed with " f"{type(exc).__name__}: {exc}."
                )
            result += await self._score_design_attempt_if_configured("hard repair")
            self._planner_budget_exhausted = True
            self._planner_terminal_stop = True
            controller = getattr(self, "furniture_safety_controller", None)
            if controller and getattr(controller, "enabled", False):
                controller.should_finish = True
            return self._truncate_planner_tool_output(
                "HARD_REPAIR_CONSUMED: final validation will now decide the stage.\n"
                + result,
                label="hard repair",
                max_chars=self._planner_context_limit("design_change_max_chars", 5000),
            )

        @function_tool
        async def request_initial_design() -> str:
            """Request the designer to create the initial design.

            The designer will analyze the context and create an appropriate
            initial layout or arrangement.

            Returns:
                Designer's report of what was created and why.
            """
            if getattr(self, "_planner_terminal_stop", False):
                return self._stop_planner_after_failure(
                    "The current design stage has already been marked complete or failed."
                )
            if self._planner_initial_design_tool_calls >= 1:
                return self._stop_planner_after_failure(
                    "request_initial_design is a one-shot operation and has already "
                    "completed."
                )
            self._planner_initial_design_tool_calls += 1
            self._record_designer_workflow_attempt("request_initial_design")
            scene_hash_before = self._planner_scene_hash()
            try:
                result = await self._run_planner_delegation(
                    operation="request_initial_design",
                    child_agent="designer",
                    action=self._request_initial_design_impl,
                )
                self._record_successful_designer_mutation(scene_hash_before)
                self._record_designer_workflow_evidence(
                    "request_initial_design", result
                )
            except Exception as exc:
                console_logger.exception("Planner-requested initial design failed")
                return self._stop_planner_after_failure(
                    "Initial designer failed with " f"{type(exc).__name__}: {exc}."
                )
            result += await self._score_design_attempt_if_configured("initial design")
            return self._truncate_planner_tool_output(
                result,
                label="initial design",
                max_chars=self._planner_context_limit("initial_design_max_chars", 5000),
            )

        @function_tool
        async def request_critique() -> str:
            """Request the critic to evaluate the current design.

            The critic will examine the current state and provide feedback
            on what works well and what needs improvement.

            Returns:
                Critic's detailed evaluation with specific improvement suggestions.
            """
            if getattr(self, "_planner_terminal_stop", False):
                return self._stop_planner_after_failure(
                    "The current design stage has already been marked complete or failed."
                )
            if (
                self._auto_score_after_design_attempts_enabled()
                and self.checkpoint_scene_hash is not None
                and self.scene.content_hash() == self.checkpoint_scene_hash
            ):
                return (
                    "Current scene already has a critique score from the latest "
                    "auto-scored candidate. Read the previous Auto Critique instead "
                    "of re-scoring an unchanged layout."
                )

            if self._planner_critique_tool_calls >= int(self.cfg.max_critique_rounds):
                return self._planner_budget_stop_message("request_critique")

            self._planner_critique_tool_calls += 1
            if getattr(self, "_planner_review_existing", False):
                self._planner_review_existing_workflow_calls += 1
            try:
                result = await self._run_planner_delegation(
                    operation="request_critique",
                    child_agent="critic",
                    action=self._request_critique_impl,
                )
            except Exception as exc:
                self._critic_failed = True
                console_logger.exception("Planner-requested critic scoring failed")
                return self._stop_planner_after_failure(
                    "Critic scoring failed with " f"{type(exc).__name__}: {exc}."
                )
            result = self._truncate_planner_tool_output(
                result,
                label="critique",
                max_chars=self._planner_context_limit("critique_max_chars", 7000),
            )
            return result + self._planner_budget_hint_after_critique()

        @function_tool
        async def request_design_change(instruction: str) -> str:
            """Request the designer to address specific issues.

            Based on the critic's feedback, provide clear instructions about
            what to change. The designer will modify the design to address
            the issues while maintaining what works well.

            Args:
                instruction: Specific changes to make based on critique feedback.

            Returns:
                Designer's report of what was changed.
            """
            if getattr(self, "_planner_terminal_stop", False):
                return self._stop_planner_after_failure(
                    "The current design stage has already been marked complete or failed."
                )
            if getattr(self, "_planner_review_existing", False):
                self._planner_review_existing_workflow_calls += 1
            counts_as_critique_cycle = (
                self._planner_critique_tool_calls
                > self._planner_design_change_tool_calls
            )
            if (
                self._auto_score_after_design_attempts_enabled()
                and self._planner_critique_tool_calls
                >= int(self.cfg.max_critique_rounds)
                and not self._hard_repair_allowance_available()
            ):
                return self._planner_budget_stop_message("request_design_change")

            if (
                counts_as_critique_cycle
                and self._planner_design_change_tool_calls
                >= int(self.cfg.max_critique_rounds)
                and not self._hard_repair_allowance_available()
            ):
                return self._planner_budget_stop_message("request_design_change")

            safety_block = self._record_furniture_design_change_budget()
            if safety_block:
                return safety_block

            hard_repair_allowance = self._hard_repair_allowance_available()
            if hard_repair_allowance:
                return await consume_pending_hard_repair(
                    instruction,
                    source="request_design_change",
                )

            self._record_designer_workflow_attempt("request_design_change")
            scene_hash_before = self._planner_scene_hash()
            try:
                result = await self._run_planner_delegation(
                    operation="request_design_change",
                    child_agent="designer",
                    action=lambda: self._request_design_change_impl(instruction),
                    detail={"instruction": instruction},
                )
                self._record_successful_designer_mutation(scene_hash_before)
                self._record_designer_workflow_evidence("request_design_change", result)
            except Exception as exc:
                console_logger.exception("Planner-requested design change failed")
                return self._stop_planner_after_failure(
                    "Designer change failed with " f"{type(exc).__name__}: {exc}."
                )
            result += await self._score_design_attempt_if_configured("design change")
            result = self._truncate_planner_tool_output(
                result,
                label="design change",
                max_chars=self._planner_context_limit("design_change_max_chars", 5000),
            )
            if counts_as_critique_cycle:
                self._planner_design_change_tool_calls += 1
                if not self._auto_score_after_design_attempts_enabled():
                    result += self._planner_budget_hint_after_design_change()
            return result

        @function_tool
        async def finish_stage(summary: str = "") -> str:
            """Finish the current stage and stop planner tool use.

            Use this when the design is accepted, the Safety Controller says to
            finish, or the critique/design budget is exhausted.

            Args:
                summary: Concise final workflow summary for this stage.

            Returns:
                Confirmation that the planner should return its final answer.
            """
            console_logger.info("Tool called: finish_stage")
            if (
                getattr(self, "_planner_review_existing", False)
                and self._planner_review_existing_workflow_calls == 0
            ):
                return (
                    "FINISH_STAGE_BLOCKED: the restored candidate has not been "
                    "reviewed. Call request_critique() or request_design_change() "
                    "before finishing this stage."
                )
            if self._hard_repair_allowance_available():
                return await consume_pending_hard_repair(
                    "Repair the remaining deterministic hard-check failure while "
                    "preserving all currently satisfied hard constraints.",
                    source="finish_stage",
                )
            self._planner_budget_exhausted = True
            self._planner_terminal_stop = True
            controller = getattr(self, "furniture_safety_controller", None)
            if controller and getattr(controller, "enabled", False):
                controller.should_finish = True
            compact_summary = " ".join(str(summary or "").split())
            if compact_summary:
                console_logger.info("Planner finish_stage summary: %s", compact_summary)
            return (
                "FINISH_STAGE_ACCEPTED: do not call any more planner tools. "
                "Return your final concise workflow summary now. The framework "
                "will run the final critique automatically after the planner exits."
                + (f"\nSummary: {compact_summary}" if compact_summary else "")
            )

        tools: list[FunctionTool] = []
        if not getattr(self, "_planner_skip_initial_design", False):
            tools.append(request_initial_design)

        # Only add critique-related tools if critique rounds are enabled.
        # This prevents the planner from accidentally calling critique tools
        # when max_critique_rounds is 0.
        if self.cfg.max_critique_rounds > 0:
            reset_scene_to_checkpoint = self._create_reset_checkpoint_tool()
            tools.extend(
                [request_critique, request_design_change, reset_scene_to_checkpoint]
            )

        # Add placement style tool for placement agents (not floor plan).
        if self._is_placement_agent:
            placement_style_tool = self._create_placement_style_tool()
            tools.insert(0, placement_style_tool)

        tools.append(finish_stage)
        return tools

    @abstractmethod
    def _get_critique_prompt_enum(self) -> Any:
        """Get the prompt enum for critic runner instruction.

        Returns:
            Prompt enum for domain-specific critic instruction.
        """

    @abstractmethod
    def _set_placement_noise_profile(self, mode: PlacementNoiseMode) -> None:
        """Set placement noise profile for domain-specific tools.

        Args:
            mode: Placement noise mode (NATURAL or PERFECT).
        """

    def _get_extra_critique_kwargs(self) -> dict[str, Any]:
        """Get extra keyword arguments for critic prompt template.

        Override in subclasses to inject domain-specific context into critic prompts.
        For example, furniture agent overrides this to add reachability context.

        Returns:
            Dictionary of extra kwargs to pass to prompt rendering.
        """
        return {}

    async def _request_critique_impl(self, update_checkpoint: bool = True) -> str:
        """Implementation for critique request.

        Runs critic agent in three deterministic steps to guarantee the tool
        call sequence observe_scene → get_current_scene_state → free evaluation:

          Step 1 (tool_choice=observe_scene):   forces visual render first.
          Step 2 (tool_choice=get_current_scene_state): forces scene data fetch.
          Step 3 (tool_choice=none, output_type set): critic scores freely.

        Each step feeds its output into the next via to_input_list(), so the
        session accumulates the full context before the scoring turn.

        Args:
            update_checkpoint: Whether to shift checkpoints. Set to False for
                final critique calls to preserve N-1 checkpoint for reset check.

        Returns:
            Critique text with optional score deltas for planner.
        """
        console_logger.info("Tool called: request_critique")
        critique_start = time.time()
        self._reset_critic_candidate_cache()

        # Get physics violations using the same logic as the check_physics tool.
        # The result is cached per candidate and reused by deterministic checks.
        # SceneBenchmark feedback is added only after deterministic repair below,
        # because a repair can replace this cached context and change the scene.
        physics_context = self._get_cached_physics_context()
        hard_state = (
            self._evaluate_current_hard_state(physics_context=physics_context)
            if self._critic_fast_path_enabled("hard_check_first", True)
            else None
        )
        render_profile = self._critic_render_profile_name(update_checkpoint)
        hard_state, repaired_physics_context, repair_actions = (
            self._try_deterministic_repair_for_hard_state(
                hard_state,
                source="pre_critique",
            )
        )
        if repaired_physics_context is not None:
            physics_context = repaired_physics_context

        # Build the geometry feedback from the final pre-critique candidate.
        # Do this after repair so the context cannot be overwritten by the
        # plain physics string returned from _try_deterministic_repair_for_hard_state.
        benchmark_context = self._build_scenebenchmark_critic_context()
        if benchmark_context:
            physics_context = (
                f"{physics_context}\n\n"
                "Additional SceneBenchmark geometry critic context:\n"
                f"{benchmark_context}"
            )
            console_logger.info(
                "[CRITIC harness] SceneBenchmark context injected into %s critic "
                "prompt (%d chars)",
                self.agent_type.value,
                len(benchmark_context),
            )
        if repair_actions:
            console_logger.info(
                "[CRITIC harness] Deterministic repair actions before scoring: %s",
                "; ".join(repair_actions),
            )

        if (
            hard_state is not None
            and not hard_state.hard_valid
            and self._critic_fast_path_enabled("skip_vlm_on_hard_fail", True)
        ):
            self._pending_hard_repair_hint = self._repair_hint_from_hard_state(
                hard_state
            )
            console_logger.info(
                "[CRITIC harness] Deterministic hard-check failed; skipping VLM "
                "score_scene and returning repair-first critique: %s",
                "; ".join(hard_state.hard_reasons),
            )
            images_dir = None
            if self._critic_fast_path_enabled("render_hard_fail_candidate", True):
                images_dir = self._observe_scene_for_synthetic_score(render_profile)

            response = self._make_deterministic_critique_scores(
                hard_state=hard_state,
                physics_context=physics_context,
            )
            self._record_llm_call_debug(
                agent_role="critic",
                event="deterministic_hard_fail_short_circuit",
                prompt={
                    "physics_context": physics_context,
                    "hard_reasons": hard_state.hard_reasons,
                    "soft_reasons": hard_state.soft_reasons,
                },
                output=response.critique,
                event_kind="system",
            )
            log_agent_response(response=response.critique, agent_name="CRITIC")
            log_critique_scores(response, title="DETERMINISTIC CRITIQUE SCORES")
            self._write_scores_and_memory(
                response=response,
                images_dir=images_dir,
                physics_context=physics_context,
                event="deterministic_hard_fail",
            )

            score_change_msg = ""
            if self.previous_scores is not None:
                score_change_msg = format_score_deltas_for_planner(
                    current_scores=response,
                    previous_scores=self.previous_scores,
                    format_style="detailed",
                )

            controller = getattr(self, "furniture_safety_controller", None)
            if controller and controller.enabled:
                (
                    safety_msg,
                    checkpoint_scores,
                    checkpoint_render_dir,
                    checkpoint_accepted,
                ) = self._apply_furniture_safety_after_critique(
                    scores=response,
                    images_dir=images_dir,
                    physics_context=physics_context,
                )
            else:
                safety_msg = "\n\n**Hard Check:** " + self._repair_hint_from_hard_state(
                    hard_state
                )
                checkpoint_scores = None
                checkpoint_render_dir = None
                checkpoint_accepted = False

            if update_checkpoint and checkpoint_accepted:
                self.previous_scene_checkpoint = self.scene_checkpoint
                self.previous_checkpoint_scores = self.checkpoint_scores
                self.previous_checkpoint_render_dir = self.checkpoint_render_dir
                self.scene_checkpoint = copy.deepcopy(self.scene.to_state_dict())
                self.checkpoint_scores = checkpoint_scores
                self.checkpoint_render_dir = checkpoint_render_dir
                self.checkpoint_scene_hash = self.scene.content_hash()
            elif update_checkpoint:
                console_logger.info(
                    "Skipping checkpoint update because deterministic hard-check "
                    "failed."
                )

            self.previous_scores = response
            self.final_render_dir = checkpoint_render_dir or images_dir
            self._last_scored_scene_hash = self.scene.content_hash()
            self._last_critique_render_profile = render_profile
            self._record_module_timing(
                "critic",
                "request_critique_total",
                critique_start,
                extra={
                    "update_checkpoint": update_checkpoint,
                    "hard_check_short_circuit": True,
                    "render_profile": render_profile,
                },
            )
            return response.critique + score_change_msg + safety_msg

        if hard_state is not None and not hard_state.hard_valid:
            self._pending_hard_repair_hint = self._repair_hint_from_hard_state(
                hard_state
            )
        else:
            self._pending_hard_repair_hint = ""
            self._hard_repair_design_change_calls = 0

        prompt_enum = self._get_critique_prompt_enum()
        extra_kwargs = self._get_extra_critique_kwargs()

        critique_instruction = self.prompt_registry.get_prompt(
            prompt_enum=prompt_enum,
            physics_context=physics_context,
            placement_style=self.placement_style,
            **extra_kwargs,
        )
        context_block = self._prepare_stage_context_for_llm(
            agent_role="critic",
            event="request_critique",
            prompt=critique_instruction,
            last_hard_issues=hard_state.hard_reasons if hard_state else [],
        )
        if context_block:
            critique_instruction += "\n\n" + context_block
        run_config = self._create_run_config(role="critic", event="request_critique")

        # Build three critic variants that differ only in model_settings.
        # Steps 1 and 2 use tool_use_behavior="stop_on_first_tool" so the runner
        # exits cleanly after the forced tool call (no extra LLM turn needed),
        # which avoids MaxTurnsExceeded. parallel_tool_calls=False keeps the
        # forced step to a single tool invocation. output_type=None on steps 1/2
        # prevents premature attempts to emit structured JSON before scoring.
        base_settings = self.critic.model_settings

        critic_observe = self.critic.clone(
            output_type=None,
            tool_use_behavior="stop_on_first_tool",
            model_settings=base_settings.resolve(
                ModelSettings(tool_choice="observe_scene", parallel_tool_calls=False)
            ),
        )
        critic_scene_state = self.critic.clone(
            output_type=None,
            tool_use_behavior="stop_on_first_tool",
            model_settings=base_settings.resolve(
                ModelSettings(
                    tool_choice="get_current_scene_state",
                    parallel_tool_calls=False,
                )
            ),
        )
        # Step 3 must be a pure structured-output request. Keeping the original
        # tools or resolving tool_choice=None can preserve the forced
        # observe_scene choice and creates an invalid tools + response_format
        # request for vLLM's Qwen tool parser.
        critic_score = self.critic.clone(
            tools=[],
            model_settings=base_settings.resolve(
                ModelSettings(tool_choice="none", parallel_tool_calls=False)
            ),
        )

        # All three steps share self.critic_session so history accumulates
        # naturally; inputs are strings (lists are illegal when a session is
        # used without a custom session_input_callback).

        # Step 1: force observe_scene; stop_on_first_tool returns immediately.
        console_logger.info("[CRITIC harness] Step 1: observe_scene")
        observe_start = time.time()
        observe_request_start = time.perf_counter()
        async with self._reasoning_persistence_context_for_session(self.critic_session):
            with self.rendering_manager.use_render_profile(render_profile):
                result_observe, decision_id = await _run_routed_agent(
                    self, role="critic", event="observe_scene",
                    starting_agent=critic_observe,
                    input=critique_instruction,
                    session=self.critic_session,
                    run_config=run_config,
                )
        self._record_module_timing("critic", "observe_scene", observe_start)
        log_agent_usage(result=result_observe, agent_name="CRITIC (observe)")
        self._record_llm_call_debug(
            agent_role="critic",
            event="observe_scene",
            prompt=critique_instruction,
            output=result_observe.final_output or "",
            result=result_observe,
            elapsed_sec=time.perf_counter() - observe_request_start,
            decision_id=decision_id,
        )

        # Step 2: force get_current_scene_state; session carries Step 1 history.
        direct_scene_state = self._get_critic_scene_state_direct()
        scene_state_block = ""
        if direct_scene_state:
            max_scene_state_chars = int(
                _cfg_get(self._critic_fast_path_cfg(), "scene_state_max_chars", 16000)
            )
            if len(direct_scene_state) > max_scene_state_chars:
                direct_scene_state = (
                    direct_scene_state[:max_scene_state_chars]
                    + "\n...[scene state truncated for critic fast path]..."
                )
            scene_state_block = (
                "\n\nExact get_current_scene_state output for this candidate:\n"
                f"{direct_scene_state}"
            )
            console_logger.info(
                "[CRITIC harness] Step 2: get_current_scene_state direct cache"
            )
        else:
            console_logger.info("[CRITIC harness] Step 2: get_current_scene_state")
            scene_state_start = time.time()
            scene_state_request_start = time.perf_counter()
            async with self._reasoning_persistence_context_for_session(
                self.critic_session
            ):
                result_scene, decision_id = await _run_routed_agent(
                    self, role="critic", event="get_current_scene_state",
                    starting_agent=critic_scene_state,
                    input="Now retrieve exact object data with get_current_scene_state.",
                    session=self.critic_session,
                    run_config=run_config,
                )
            self._record_module_timing(
                "critic", "get_current_scene_state", scene_state_start
            )
            log_agent_usage(result=result_scene, agent_name="CRITIC (scene_state)")
            self._record_llm_call_debug(
                agent_role="critic",
                event="get_current_scene_state",
                prompt="Now retrieve exact object data with get_current_scene_state.",
                output=result_scene.final_output or "",
                result=result_scene,
                elapsed_sec=time.perf_counter() - scene_state_request_start,
                decision_id=decision_id,
            )
        if direct_scene_state:
            self._record_llm_call_debug(
                agent_role="critic",
                event="get_current_scene_state_direct",
                prompt="direct scene state cache",
                output=direct_scene_state,
            )

        # Step 3: free evaluation with structured output. The critic now has
        # the observation images and the scene-state JSON in its session
        # history and can run STEPS 3-6 of the YAML workflow.
        console_logger.info("[CRITIC harness] Step 3: evaluate and score")
        score_start = time.time()
        score_request_start = time.perf_counter()
        score_prompt = (
            "Steps 1 and 2 of the MANDATORY EVALUATION WORKFLOW are "
            "complete (scene observed, object data retrieved). Now perform "
            "STEPS 3-6 (physics review, placement evaluation, "
            "lighting/coverage analysis, synthesis) and return your final "
            "critique with scores."
            f"{scene_state_block}"
        )
        try:
            async with self._reasoning_persistence_context_for_session(
                self.critic_session
            ):
                result, decision_id = await _run_routed_agent(
                    self, role="critic", event="score_scene",
                    starting_agent=critic_score,
                    input=score_prompt,
                    session=self.critic_session,
                    max_turns=self.cfg.agents.critic_agent.max_turns,
                    run_config=run_config,
                )
            self._record_module_timing("critic", "score_scene", score_start)
            log_agent_usage(result=result, agent_name="CRITIC (score)")
            self._record_llm_call_debug(
                agent_role="critic",
                event="score_scene",
                prompt=score_prompt,
                output=result.final_output or "",
                result=result,
                elapsed_sec=time.perf_counter() - score_request_start,
                decision_id=decision_id,
            )
            response = result.final_output
        except Exception as exc:
            if not self._is_transient_model_error(exc):
                raise
            self._record_module_timing(
                "critic",
                "score_scene",
                score_start,
                extra={"fallback": "transient_model_error", "error": str(exc)},
            )
            console_logger.warning(
                "Local VLM critic scoring failed transiently; persisting "
                "conservative deterministic fallback scores: %s: %s",
                type(exc).__name__,
                exc,
            )
            response = self._make_transient_critic_fallback_scores(error=exc)
            self._record_llm_call_debug(
                agent_role="critic",
                event="score_scene_transient_fallback",
                prompt=score_prompt,
                output=response.critique,
                error=f"{type(exc).__name__}: {exc}",
                exception=exc,
                elapsed_sec=time.perf_counter() - score_request_start,
            )

        # Parse structured output or the conservative transport fallback.
        if not isinstance(response, CritiqueWithScores):
            raise TypeError(
                "Critic returned an unexpected final output type: "
                f"{type(response).__name__}"
            )

        # Log critique text and scores to console.
        log_agent_response(response=response.critique, agent_name="CRITIC")
        log_critique_scores(response, title="CRITIQUE SCORES")

        # Save scores to YAML next to scene renders (from observe_scene call).
        images_dir = self.rendering_manager.last_render_dir
        self._write_scores_and_memory(
            response=response,
            images_dir=images_dir,
            physics_context=physics_context,
        )

        # Compute score deltas and format for planner if we have previous scores.
        score_change_msg = ""
        if self.previous_scores is not None:
            score_change_msg = format_score_deltas_for_planner(
                current_scores=response,
                previous_scores=self.previous_scores,
                format_style="detailed",
            )

        safety_msg, checkpoint_scores, checkpoint_render_dir, checkpoint_accepted = (
            self._apply_furniture_safety_after_critique(
                scores=response,
                images_dir=images_dir,
                physics_context=physics_context,
            )
        )

        # Shift checkpoints only during iteration critiques, not final critique.
        # This preserves N-1 checkpoint for reset check in _finalize_scene_and_scores.
        if update_checkpoint and checkpoint_accepted:
            # Shift current checkpoint to previous before saving new one.
            # This maintains N-1 and N checkpoints for rollback functionality.
            self.previous_scene_checkpoint = self.scene_checkpoint
            self.previous_checkpoint_scores = self.checkpoint_scores
            self.previous_checkpoint_render_dir = self.checkpoint_render_dir

            # Save new checkpoint (current scene state).
            self.scene_checkpoint = copy.deepcopy(self.scene.to_state_dict())
            self.checkpoint_scores = checkpoint_scores
            self.checkpoint_render_dir = checkpoint_render_dir

            # Reuse render cache hash for checkpoint change detection.
            self.checkpoint_scene_hash = self.scene.content_hash()
        elif update_checkpoint:
            console_logger.info(
                "Skipping checkpoint update because furniture safety rejected "
                "the current candidate."
            )

        # Always update previous_scores for delta formatting in planner.
        self.previous_scores = response

        # Always track the final render directory (separate from checkpoint logic).
        # This is needed because final critique uses update_checkpoint=False, but we
        # still need to know the actual last render dir for copying to final output.
        self.final_render_dir = checkpoint_render_dir or images_dir
        self._last_scored_scene_hash = self.scene.content_hash()
        self._last_critique_render_profile = render_profile

        # Return natural language critique with score deltas for planner.
        self._record_module_timing(
            "critic",
            "request_critique_total",
            critique_start,
            extra={
                "update_checkpoint": update_checkpoint,
                "hard_check_short_circuit": False,
                "render_profile": render_profile,
            },
        )
        return response.critique + score_change_msg + safety_msg

    def _build_scenebenchmark_critic_context(self) -> str | None:
        """Build deterministic geometry-rule feedback for the LLM critic prompt.

        The embedded critic is deliberately limited to the existing furniture and
        manipuland critic turns.  It does not alter generation, retrieval, asset
        annotation, or VLM selection; it only supplies actionable rule failures
        to the critic that is already evaluating the current scene.
        """
        critic_config = critic_config_from_any(self.cfg)
        if not critic_config.enabled or not critic_config.inject_into_llm_critic:
            return None
        if self.agent_type not in {AgentType.FURNITURE, AgentType.MANIPULAND}:
            return None

        scene = getattr(self, "scene", None)
        if scene is None:
            return None

        payload = evaluate_room_scene(
            scene,
            config=self.cfg,
            stage=f"llm_critic_{self.agent_type.value}",
            # Reuse the live renderer when the evaluator needs visual evidence.
            # Agent configs are isolated subtrees, so this is the only reliable
            # way to preserve the renderer dependency during critic injection.
            blender_server=getattr(self, "blender_server", None),
        )
        if critic_config.agent_prompt_context_filter_enabled:
            debug_dir = None
            if critic_config.agent_prompt_context_debug_write:
                scene_dir = getattr(scene, "scene_dir", None)
                if scene_dir:
                    debug_dir = (
                        Path(scene_dir)
                        / "scenebenchmark_prompt_context"
                        / self.agent_type.value
                    )
            return format_agent_prompt_context(
                payload,
                scene=scene,
                agent_type=self.agent_type,
                current_furniture_id=getattr(self, "current_furniture_id", None),
                max_issues=critic_config.max_issues_for_prompt,
                debug_output_dir=debug_dir,
            )
        from scenesmith.scenebenchmark_critic import format_prompt_context

        return format_prompt_context(
            payload, max_issues=critic_config.max_issues_for_prompt
        )

    @abstractmethod
    def _get_design_change_prompt_enum(self) -> Any:
        """Get the prompt enum for design change instruction.

        Returns:
            Prompt enum for domain-specific design change instruction.
        """

    def _prepare_design_change_instruction(self, instruction: str) -> str:
        """Prepare the native change instruction for execution or checkpoint capture."""
        # Get instruction from prompt registry with domain-specific enum.
        prompt_enum = self._get_design_change_prompt_enum()
        full_instruction = self.prompt_registry.get_prompt(
            prompt_enum=prompt_enum,
            instruction=instruction,
        )
        memory_context = self._retrieve_working_memory_for_designer(instruction)
        if memory_context:
            full_instruction += "\n\n" + memory_context
        context_block = self._prepare_stage_context_for_llm(
            agent_role="designer",
            event="request_design_change",
            prompt=full_instruction,
        )
        if context_block:
            full_instruction += "\n\n" + context_block

        return full_instruction

    async def _request_design_change_impl(self, instruction: str) -> str:
        """Implementation for design change request.

        Args:
            instruction: Specific changes to make based on critique feedback.

        Returns:
            Designer's report of what was changed.
        """
        console_logger.info("Tool called: request_design_change")
        transaction = self._begin_furniture_design_transaction(call_kind="change")

        full_instruction = self._prepare_design_change_instruction(instruction)

        # Designer run with critique-based instruction.
        designer_start = time.time()
        request_start = time.perf_counter()
        render_dir_before = self.rendering_manager.last_render_dir
        try:
            async with self._reasoning_persistence_context_for_session(
                self.designer_session
            ):
                result, decision_id = await _run_routed_agent(
                    self, role="designer", event="request_design_change",
                    starting_agent=self.designer,
                    input=full_instruction,
                    session=self.designer_session,
                    max_turns=self.cfg.agents.designer_agent.max_turns,
                )
        except Exception as exc:
            self._record_llm_call_debug(
                agent_role="designer",
                event="request_design_change",
                prompt=full_instruction,
                error=f"{type(exc).__name__}: {exc}",
                exception=exc,
                elapsed_sec=time.perf_counter() - request_start,
            )
            overflow = _is_context_overflow_bad_request(exc)
            if isinstance(exc, MaxTurnsExceeded) or overflow:
                preserved_summary = self._handle_designer_max_turns(
                    transaction,
                    render_dir_before=render_dir_before,
                    context_overflow=overflow,
                )
                if preserved_summary is not None:
                    return preserved_summary
            else:
                self._abort_furniture_design_transaction(transaction)
            raise
        self._record_module_timing("designer", "request_design_change", designer_start)
        log_agent_usage(result=result, agent_name="DESIGNER (CHANGE)")
        self._record_llm_call_debug(
            agent_role="designer",
            event="request_design_change",
            prompt=full_instruction,
            output=result.final_output or "",
            result=result,
            elapsed_sec=time.perf_counter() - request_start,
            decision_id=decision_id,
        )

        if result.final_output:
            log_agent_response(
                response=result.final_output, agent_name="DESIGNER (CHANGE)"
            )

        safety_msg = self._end_furniture_design_transaction(transaction)
        self._save_designer_working_memory(
            render_dir_before=render_dir_before,
            event="design_change",
            text=(result.final_output or "") + safety_msg,
        )
        return (result.final_output or "") + safety_msg

    @abstractmethod
    def _get_initial_design_prompt_enum(self) -> Any:
        """Get the prompt enum for initial design instruction.

        Returns:
            Prompt enum for domain-specific initial design instruction.
        """

    @abstractmethod
    def _get_initial_design_prompt_kwargs(self) -> dict:
        """Get prompt kwargs for initial design instruction.

        Returns:
            Dictionary of kwargs to pass to get_prompt() for initial design.
        """

    def _get_context_image_path(self) -> Path | None:
        """Get optional context image path for initial design.

        Subclasses can override to provide an AI-generated reference image
        that will be included in the initial design user message.

        Returns:
            Path to context image, or None if not available.
        """
        return None

    def _build_initial_design_input(self, instruction: str) -> str | list[dict]:
        """Build the input for initial design request.

        If a context image is available, constructs a multimodal message
        with both text instruction and the reference image.

        Args:
            instruction: Text instruction for the designer.

        Returns:
            Either plain text or a list with a multimodal user message.
        """
        context_image_path = self._get_context_image_path()
        if context_image_path and context_image_path.exists():
            # Build multimodal input with text + image.
            console_logger.info(
                f"Including context image in initial design: {context_image_path}"
            )
            image_base64 = encode_image_to_base64(context_image_path)
            return [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": instruction},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{image_base64}",
                        },
                    ],
                }
            ]
        # No context image - use plain text.
        return instruction

    async def _request_initial_design_impl(self) -> str:
        """Implementation for initial design request.

        Returns:
            Designer's report of initial design.
        """
        console_logger.info("Tool called: request_initial_design")
        transaction = self._begin_furniture_design_transaction(call_kind="initial")

        # Get instruction from prompt registry with domain-specific enum and kwargs.
        prompt_enum = self._get_initial_design_prompt_enum()
        prompt_kwargs = self._get_initial_design_prompt_kwargs()
        instruction = self.prompt_registry.get_prompt(
            prompt_enum=prompt_enum, **prompt_kwargs
        )
        memory_context = self._retrieve_working_memory_for_designer("initial design")
        if memory_context:
            instruction += "\n\n" + memory_context
        context_block = self._prepare_stage_context_for_llm(
            agent_role="designer",
            event="request_initial_design",
            prompt=instruction,
        )
        if context_block:
            instruction += "\n\n" + context_block

        # Build input (may include context image if enabled).
        input_message = self._build_initial_design_input(instruction)

        # Opt-in SceneExpert observer extension. Canonical execution, safety and
        # Planner-visible results remain native; B is a private subprocess.
        initial_pair = None
        if os.environ.get("SCENEEXPERT_INITIAL_PAIRS_DIR"):
            from scenesmith.scene_expert.slow_memory.paired_runtime import (
                open_initial_pair,
            )

            try:
                initial_pair = await open_initial_pair(self, input_message)
            except Exception:
                console_logger.exception(
                    "Initial-pair snapshot failed; canonical execution continues"
                )

        # Designer runs with initial design instruction.
        designer_start = time.time()
        request_start = time.perf_counter()
        render_dir_before = self.rendering_manager.last_render_dir
        try:
            with capture_wire(
                initial_pair.canonical_dir if initial_pair else None,
                observer=initial_pair,
            ):
                async with self._reasoning_persistence_context_for_session(
                    self.designer_session
                ):
                    result, decision_id = await _run_routed_agent(
                        self, role="designer", event="request_initial_design",
                        starting_agent=self.designer,
                        input=input_message,
                        session=self.designer_session,
                        max_turns=self.cfg.agents.designer_agent.max_turns,
                    )
        except Exception as exc:
            self._record_llm_call_debug(
                agent_role="designer",
                event="request_initial_design",
                prompt=input_message,
                error=f"{type(exc).__name__}: {exc}",
                exception=exc,
                elapsed_sec=time.perf_counter() - request_start,
            )
            overflow = _is_context_overflow_bad_request(exc)
            if isinstance(exc, MaxTurnsExceeded) or overflow:
                preserved_summary = self._handle_designer_max_turns(
                    transaction,
                    render_dir_before=render_dir_before,
                    context_overflow=overflow,
                )
                if preserved_summary is not None:
                    return preserved_summary
            else:
                self._abort_furniture_design_transaction(transaction)
            raise
        self._record_module_timing("designer", "request_initial_design", designer_start)
        log_agent_usage(result=result, agent_name="DESIGNER (INITIAL)")
        self._record_llm_call_debug(
            agent_role="designer",
            event="request_initial_design",
            prompt=input_message,
            output=result.final_output or "",
            result=result,
            elapsed_sec=time.perf_counter() - request_start,
            decision_id=decision_id,
        )

        if result.final_output:
            log_agent_response(
                response=result.final_output, agent_name="DESIGNER (INITIAL)"
            )

        if initial_pair is not None:
            try:
                initial_pair.capture_raw(self, result)
            except Exception as exc:
                initial_pair.fail("canonical_evidence", exc)
                console_logger.exception(
                    "Initial-pair raw evidence failed; canonical safety continues"
                )
                initial_pair = None

        safety_msg = self._end_furniture_design_transaction(transaction)
        if initial_pair is not None:
            try:
                await initial_pair.finish(self, safety_msg)
            except Exception as exc:
                initial_pair.fail("shadow_execution", exc)
                console_logger.exception(
                    "Initial-pair shadow failed; canonical continuation retained"
                )
        self._save_designer_working_memory(
            render_dir_before=render_dir_before,
            event="initial_design",
            text=(result.final_output or "") + safety_msg,
        )
        if os.getenv("SCENEEXPERT_POST_INITIAL_CAPTURE") and self.agent_type.value == "furniture":
            from scenesmith.scene_expert.group_checkpoint import capture_post_initial
            await capture_post_initial(self)
        return (result.final_output or "") + safety_msg
