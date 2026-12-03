"""Failure-path tests for additive harness/memory observability."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("pydrake", reason="hook runner imports the production Drake scene")

from scenesmith.scene_expert.hooks import SceneExpertHookRunner
from scenesmith.scene_expert.schemas import (
    MemoryPack,
    SceneTaskSpec,
)


def _runner(
    tmp_path, *, stage="furniture", stop_stage="manipuland"
) -> SceneExpertHookRunner:
    trace = Mock()
    trace.build_trace_summary.return_value = "failed trace"
    trace.build_memory_writer_evidence.return_value = {
        "trace_id": "trace_000000",
        "stages": [],
    }
    trace.finalize.return_value = {"status": "completed"}
    writer = Mock()
    writer.write.return_value = []
    writer.last_trace = {
        "write_status": "no_valid_candidates",
        "fallback_written": False,
    }
    store = Mock(read_only=False, revision=2)
    store.apply_updates.return_value = {
        "added": 0,
        "merged": 0,
        "revision": 3,
    }
    runner = SceneExpertHookRunner(
        prompt="A classroom with six desks and paired chairs.",
        scene_id=0,
        output_dir=tmp_path,
        mode="harness_memory",
        component_flags={
            "trace": True,
            "memory_writer": True,
            "verifier": True,
            "stage_working_memory": True,
        },
        task_spec=SceneTaskSpec(room_type="classroom", style=""),
        harness=Mock(),
        global_planner=Mock(),
        relation_projector=Mock(),
        retriever=None,
        stage_verifier=Mock(),
        full_verifier=Mock(),
        repair_controller=Mock(),
        trace_logger=trace,
        memory_writer=writer,
        memory_store=store,
        qwen_model="qwen-test",
        experiment_name="ablation_4c",
        config_hash="config-hash",
        start_stage=stage,
        configured_stop_stage=stop_stage,
    )
    runner._current_stage = stage
    runner._current_memory_pack = MemoryPack(memory_bank_id="bank-1")
    runner._current_planner_trace = {"status": "ok"}
    runner._latest_scene = SimpleNamespace(metadata={})
    runner._stage_start_time = time.time()
    return runner


def test_main_hard_gate_runs_failure_writer_without_changing_failure(tmp_path) -> None:
    runner = _runner(tmp_path)
    error = (
        "Furniture stage failed with unresolved core relations: "
        "paired_with:student_desk"
    )

    runner.finalize_failure(error)

    assert len(runner._stage_reports) == 1
    assert runner._stage_reports[0].hard_check_report["hard_valid"] is False
    runner._memory_writer.write.assert_called_once()
    writer_report = runner._memory_writer.write.call_args.kwargs["full_report"]
    assert writer_report.pass_scene is False
    assert writer_report.outcome_status == "FAILED"
    runner._memory_store.append_event.assert_called_once()
    saved_trace = runner._trace_logger.save.call_args.args[0]
    assert saved_trace["status"] == "failed"
    assert saved_trace["error"] == error


def test_arbitrary_runtime_failure_remains_trace_only(tmp_path) -> None:
    runner = _runner(tmp_path)
    runner.save_partial_trace = Mock()
    runner._current_execution_evidence.stage_agent_invoked = True
    runner._latest_scene.metadata["scenesmith_planner_failure"] = {
        "schema_version": "scenesmith.planner_failure.v1",
        "finish_reason": "no_scene_mutation_after_recovery",
        "successful_designer_mutations": 0,
        "checkpoint_state": {
            "has_current_checkpoint": False,
            "has_previous_checkpoint": False,
        },
    }

    runner.finalize_failure("CUDA connection reset", error_type="ConnectionError")

    runner.save_partial_trace.assert_called_once_with(error="CUDA connection reset")
    runner._memory_writer.write.assert_not_called()
    runner._memory_store.append_event.assert_not_called()
    assert runner._current_execution_evidence.degraded is True
    failure = runner._current_execution_evidence.runtime_failure
    assert failure["error_type"] == "ConnectionError"
    assert failure["stage_agent_invoked"] is True
    assert (
        failure["planner_diagnostics"]["finish_reason"]
        == "no_scene_mutation_after_recovery"
    )
    assert failure["planner_diagnostics"]["checkpoint_state"] == {
        "has_current_checkpoint": False,
        "has_previous_checkpoint": False,
    }
    runner._trace_logger.log_stage.assert_called_once()
    runner._trace_logger.save_stage_context.assert_called_once()


def test_shared_base_hard_failure_does_not_write_long_term_memory(tmp_path) -> None:
    runner = _runner(tmp_path, stage="floor_plan", stop_stage="floor_plan")
    runner._flush_skill_outcomes = Mock()

    runner.finalize_failure(
        "Floor plan stage failed with unresolved core relations: room_boundary"
    )

    runner._memory_writer.write.assert_not_called()
    runner._flush_skill_outcomes.assert_not_called()
    status = runner._trace_logger.record_component_status.call_args_list[-1]
    assert status.args[0] == "memory_writer"
    assert status.args[1]["write_status"] == "skipped_non_terminal_pipeline"
    assert status.args[1]["configured_stop_stage"] == "floor_plan"
