"""RepairController: handles stage repair after failed verification.

Three strategies (lightest to heaviest):
1. local_repair  — generates a text instruction for the designer to fix specific objects
2. stage_regeneration — re-runs the stage from its checkpoint with an updated brief
3. rollback — reverts to the previous stage checkpoint (uses SceneSmith resume_from_path)

Hook-runner MVP records local_repair / stage_regeneration / rollback decisions
in trace and memory context, but does not re-enter SceneSmith agents in the
same hook call. Actual re-execution requires explicit pipeline-level support.
"""

from __future__ import annotations

import logging

from scenesmith.scene_expert.memory.schemas import FailureCase
from scenesmith.scene_expert.memory.store import FastMemoryStore
from scenesmith.scene_expert.schemas import (
    RepairResult,
    SceneTaskSpec,
    StageBrief,
    StageVerifyReport,
    VerifyIssue,
)

from scenesmith.scene_expert.verifier import is_multi_seat_category

console_logger = logging.getLogger(__name__)


def _format_required_inventory_summary(required_objects: list[str]) -> str:
    """Format a stage's required object list with counts (e.g., 'chair x8, table x1')."""
    counts: dict[str, int] = {}
    for item in required_objects:
        key = str(item or "").strip()
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(
        f"{name} x{count}" if count > 1 else name for name, count in counts.items()
    )


def _issue_to_repair_instruction(
    issue: VerifyIssue, stage_brief: StageBrief | None
) -> str:
    """Convert a verifier issue into a concrete designer instruction."""
    base = f"Fix issue: {issue.issue_type}"
    if issue.object_name:
        base += f" for object '{issue.object_name}'"
    if issue.description:
        base += f". Details: {issue.description}"

    # Augment with repair hints from the stage brief's failure patterns
    if stage_brief:
        relevant = [
            p
            for p in stage_brief.failure_patterns_to_avoid
            if issue.object_name.lower() in p.lower() or issue.issue_type in p.lower()
        ]
        if relevant:
            base += f". Memory hint: {relevant[0]}"

    return base


def _build_repair_instruction(
    verify_report: StageVerifyReport,
    stage_brief: StageBrief | None,
    memory_store: FastMemoryStore | None,
) -> str:
    """Build a repair instruction string for the local_repair strategy."""
    instructions: list[str] = []
    seen_missing_categories: set[str] = set()

    for issue in verify_report.issues:
        if issue.issue_type == "missing_object" and issue.object_name:
            diag = issue.diagnostics if isinstance(issue.diagnostics, dict) else {}
            category_key = str(
                diag.get("required_category") or issue.object_name.strip().lower()
            )
            if category_key in seen_missing_categories:
                continue
            seen_missing_categories.add(category_key)
            required_count = int(diag.get("required_count") or 1)
            present_count = int(diag.get("present_count") or 0)
            missing_count = int(
                diag.get("missing_count") or max(1, required_count - present_count)
            )
            if (
                verify_report.stage == "furniture"
                and required_count >= 2
                and is_multi_seat_category(issue.object_name)
            ):
                inst = (
                    f"Missing required assets in stage '{verify_report.stage}': "
                    f"'{issue.object_name}' has {present_count} present but requires "
                    f"{required_count} (missing {missing_count}). "
                    f"First ensure the matching asset exists (or call generate_assets once), "
                    f"then call complete_furniture_around_anchor_tool("
                    f"asset_id=<chair_asset_id>, anchor_object_id=<table_or_island_id>, "
                    f"target_total_count={required_count}) so exact residual instances "
                    f"are placed around the anchor without colliding with existing "
                    f"furniture or doorways."
                )
            elif required_count > 1:
                inst = (
                    f"Missing required assets in stage '{verify_report.stage}': "
                    f"'{issue.object_name}' has {present_count} present but requires "
                    f"{required_count} (missing {missing_count}). Generate and place "
                    f"{missing_count} additional '{issue.object_name}' instance(s) "
                    f"via native stage tools while keeping existing objects "
                    f"collision-free and within room bounds."
                )
            else:
                inst = (
                    f"Missing required asset in stage '{verify_report.stage}': "
                    f"'{issue.object_name}' is absent (0 of 1). Generate and place "
                    f"'{issue.object_name}' via native stage tools while preserving "
                    f"existing valid placements."
                )
            if stage_brief:
                relevant = [
                    p
                    for p in stage_brief.failure_patterns_to_avoid
                    if issue.object_name.lower() in p.lower()
                    or issue.issue_type in p.lower()
                ]
                if relevant:
                    inst += f" Memory hint: {relevant[0]}"
            instructions.append(inst)
            continue
        instructions.append(_issue_to_repair_instruction(issue, stage_brief))

    # For non-furniture stages, always attach the complete required inventory
    # alongside the missing-item highlight so retries never drop already-placed
    # stage objects when re-evaluating surfaces/walls/ceilings.
    if (
        verify_report.stage != "furniture"
        and seen_missing_categories
        and verify_report.required_objects
    ):
        inventory_summary = _format_required_inventory_summary(
            list(verify_report.required_objects)
        )
        if inventory_summary:
            instructions.append(
                f"Full required inventory for stage '{verify_report.stage}' "
                f"(preserve all already-placed valid items and ensure every required "
                f"object is present): {inventory_summary}."
            )

    # Add suggestions from verifier (skip redundant missing-object lines when
    # quantitative missing directives were already emitted above).
    if verify_report.repair_suggestions:
        for suggestion in verify_report.repair_suggestions:
            if (
                seen_missing_categories
                and suggestion.startswith(f"Stage '{verify_report.stage}' is missing")
            ):
                continue
            if suggestion not in instructions:
                instructions.append(suggestion)

    # Look up matching failure cases in memory for additional context
    if memory_store and verify_report.issues:
        for issue in verify_report.issues[:2]:  # limit to first 2 issues
            for case in memory_store.failure_cases:
                if (
                    case.stage == verify_report.stage
                    and case.failure_type == issue.issue_type
                    and case.repair_action
                    and (
                        not issue.object_name
                        or case.object.lower() in issue.object_name.lower()
                    )
                ):
                    instructions.append(f"Similar past fix: {case.repair_action}")
                    break

    if not instructions:
        instructions = [
            f"Review the {verify_report.stage} stage output and fix any quality issues"
        ]

    return "\n".join(f"{i+1}. {inst}" for i, inst in enumerate(instructions))


class RepairController:
    """Executes repair strategies based on the Harness's repair decision."""

    def __init__(self, memory_store: FastMemoryStore | None = None) -> None:
        self._memory_store = memory_store

    def repair(
        self,
        repair_type: str,
        stage: str,
        verify_report: StageVerifyReport,
        scene_path: str,
        stage_brief: StageBrief | None = None,
        task_spec: SceneTaskSpec | None = None,
    ) -> RepairResult:
        """Execute the selected repair strategy.

        Args:
            repair_type: "local_repair", "stage_regeneration", or "rollback".
            stage: Stage name being repaired.
            verify_report: The verifier report that triggered this repair.
            scene_path: Path to the current stage's scene output directory.
            stage_brief: Current stage brief (for context-aware repair instructions).
            task_spec: Task specification (for stage_regeneration brief update).

        Returns:
            RepairResult documenting the repair action taken.
        """
        console_logger.info(
            f"RepairController: executing {repair_type} for stage {stage}"
        )

        if repair_type == "local_repair":
            return self._local_repair(stage, verify_report, scene_path, stage_brief)
        elif repair_type == "stage_regeneration":
            return self._stage_regeneration(stage, verify_report, scene_path, task_spec)
        elif repair_type == "rollback":
            return self._rollback(stage, scene_path)
        else:
            console_logger.warning(f"Unknown repair type: {repair_type}, skipping")
            return RepairResult(
                repair_type="skipped",
                execution_status="skipped",
                failure_type="unknown_repair_type",
            )

    def _local_repair(
        self,
        stage: str,
        verify_report: StageVerifyReport,
        scene_path: str,
        stage_brief: StageBrief | None,
    ) -> RepairResult:
        """Generate a text repair instruction for the SceneSmith designer.

        The instruction is stored in the RepairResult.repair_action field.
        The pipeline is responsible for injecting this instruction into the designer.
        """
        failure_types = [issue.issue_type for issue in verify_report.issues]
        instruction = _build_repair_instruction(
            verify_report, stage_brief, self._memory_store
        )

        console_logger.info(
            f"LocalRepair [{stage}]: {len(verify_report.issues)} issues, "
            f"types={failure_types}"
        )

        return RepairResult(
            repair_type="local_repair",
            failure_type="; ".join(failure_types),
            repair_action=instruction,
            repair_verified=False,  # Will be updated after re-verification
            new_scene_state=scene_path,
        )

    def _stage_regeneration(
        self,
        stage: str,
        verify_report: StageVerifyReport,
        scene_path: str,
        task_spec: SceneTaskSpec | None,
    ) -> RepairResult:
        """Request full stage regeneration from checkpoint.

        Signals to the pipeline to re-run the entire stage.
        The pipeline handles the actual re-execution.
        """
        failure_types = [issue.issue_type for issue in verify_report.issues]
        action = (
            f"Regenerate entire {stage} stage from checkpoint. "
            f"Previous issues: {'; '.join(issue.description for issue in verify_report.issues)}. "
            f"Ensure stage brief constraints are strictly followed."
        )

        console_logger.info(f"StageRegeneration [{stage}]: requesting full stage redo")

        return RepairResult(
            repair_type="stage_regeneration",
            failure_type="; ".join(failure_types),
            repair_action=action,
            repair_verified=False,
            new_scene_state="",  # Will be updated by pipeline after re-execution
        )

    def _rollback(self, stage: str, scene_path: str) -> RepairResult:
        """Roll back to the previous stage checkpoint.

        Note: Full rollback requires SceneSmith's resume_from_path mechanism.
        This method returns the decision; the pipeline executes the actual rollback.
        """
        console_logger.info(
            f"Rollback [{stage}]: requesting rollback to previous checkpoint"
        )
        return RepairResult(
            repair_type="rollback",
            failure_type="quality_too_low",
            repair_action=f"Roll back stage {stage} to previous checkpoint and re-execute",
            repair_verified=False,
            new_scene_state="",
        )

    def record_failure_to_memory(
        self,
        stage: str,
        room_type: str,
        repair_result: RepairResult,
        verify_report: StageVerifyReport,
        repair_verified: bool,
    ) -> FailureCase | None:
        """Build a candidate failure and journal its verified repair evidence.

        Active long-term promotion remains the final MemoryWriter's responsibility.
        Returns None if there is no clear failure pattern.
        """
        if not verify_report.issues:
            return None

        primary_issue = verify_report.issues[0]
        case_id = f"fail_{room_type}_{stage}_{id(verify_report):08x}"

        case = FailureCase(
            failure_id=case_id,
            room_type=room_type,
            stage=stage,
            object=primary_issue.object_name,
            failure_type=primary_issue.issue_type,
            bad_pattern=primary_issue.description,
            failure_reason=primary_issue.description,
            repair_action=repair_result.repair_action,
            repair_verified=repair_verified,
        )

        if self._memory_store and not self._memory_store.read_only and repair_verified:
            self._memory_store.append_event(
                {
                    "schema_version": "sceneexpert.repair_evidence.v1",
                    "event_type": "verified_repair",
                    "promotion_status": "evidence_only",
                    "stage": stage,
                    "room_type": room_type,
                    "failure_candidate": case.model_dump(),
                    "verify_report": verify_report.model_dump(),
                    "repair_result": repair_result.model_dump(),
                }
            )
            console_logger.debug(
                "RepairController: journaled verified repair evidence %s", case_id
            )

        return case
