from __future__ import annotations

from scenesmith.scene_expert.paired_metrics import compare_run_metrics


def _run(run_id: str, *, ready: bool, time_sec: float, critic: float) -> dict:
    treatment = run_id == "warm"
    arm = "memory_on" if treatment else "memory_off"
    return {
        "run_id": run_id,
        "assignment_inventory_complete": True,
        "quality_comparison_ready": ready,
        "experiment_identity": {
            "experiment_names": ["ablation_5_qwen3_full"],
            "experiment_signatures": [f"full-{arm}-signature"],
            "control_signatures": ["stable-full-control-signature"],
            "config_hashes": [f"config-{arm}"],
            "models": ["qwen-test"],
            "code_revisions": ["abc123"],
        },
        "code_provenance": {
            "git_revision": "abc123",
            "git_status_hash": "clean-hash",
            "source_hashes": {"hooks.py": "source-hash"},
        },
        "memory_identity": {
            "memory_bank_ids": ["bank-1"],
            "memory_dirs": ["/outputs/memory/frozen-bank"],
            "snapshot_fingerprints": ["sceneexpert.memory_snapshot.v1:abc"],
            "snapshot_revisions": [9],
            "frozen_all_unchanged": True,
            "snapshot_identity_stable": True,
        },
        "evaluation_contract": {
            "active": True,
            "pair_ids": ["pair-1"],
            "controlled_dimensions": ["fast_memory_retrieval"],
            "arms": [arm],
            "shared_base_fingerprints": ["shared-base-bedroom"],
            "shared_base_all_present": True,
            "compiled_input_fingerprints": ["compiled-bedroom"],
            "task_spec_fingerprints": ["task-bedroom"],
            "intent_contract_fingerprints": ["intent-bedroom"],
            "compiled_inputs_all_present": True,
            "contract_ready": True,
        },
        "summary": {"completion_rate": 1.0 if ready else 0.5},
        "scenes": [
            {
                "case_id": "bedroom_a",
                "prompt": "A bedroom.",
                "status": "completed" if ready else "failed",
                "generation_status": "complete" if ready else "failed",
                "requirement_status": "satisfied" if ready else "partial",
                "quality_status": "passed" if ready else "degraded",
                "required_coverage": critic,
                "trace_time_sec": time_sec,
                "control_signature": "stable-full-control-signature",
                "source_bundle_hash": "stable-source-bundle",
                "all_attempt_time_sec": time_sec,
                "all_attempt_cost_complete": True,
                "memory_usage": {"schema_version": "memory-usage.v1"},
                "runtime_identity": {
                    "software": {"python": "test-runtime"},
                    "resource_class": "gpu-test",
                    "service_deployment": "model-config-hash",
                },
                "checkpoint_stage": "furniture",
                "initial_checkpoints": {
                    "furniture": [{"fingerprint": "initial-state"}]
                },
                "critic_score": critic,
                "sceneexpert_overall_score": critic - 0.1,
                "hard_constraint_pass": True,
                "relation_satisfaction": critic,
                "shared_base_fingerprint": "shared-base-bedroom",
                "compiled_input_fingerprint": "compiled-bedroom",
                "task_spec_fingerprint": "task-bedroom",
                "intent_contract_fingerprint": "intent-bedroom",
                "component_flags": {
                    "fast_memory_retrieval": treatment,
                    "memory_writer": False,
                    "slow_memory_capture": True,
                },
                "memory_retrieved_stages": ["furniture"] if treatment else [],
                "memory_injection_verified_stages": (
                    ["furniture"] if treatment else []
                ),
                "memory_cross_task_verified_stages": (
                    ["furniture"] if treatment else []
                ),
            }
        ],
    }


def test_ready_pair_reports_signed_deltas() -> None:
    result = compare_run_metrics(
        _run("cold", ready=True, time_sec=100.0, critic=0.8),
        _run("warm", ready=True, time_sec=80.0, critic=0.9),
    )

    assert result["comparison_ready"] is True
    assert result["claim_status"] == "paired_quality_and_outcomes_ready"
    assert result["quality_delta_ready"] is True
    assert result["summary"]["mean_time_delta_sec"] == -20.0
    assert result["summary"]["median_speedup_ratio"] == 1.25
    assert result["summary"]["mean_critic_score_delta"] == 0.1
    assert result["summary"]["mean_required_coverage_delta"] == 0.1
    assert result["summary"]["mean_relation_satisfaction_delta"] == 0.1
    assert result["summary"]["requirement_coverage_wins"] == 1
    assert result["pairs"][0]["baseline_generation_status"] == "complete"
    assert result["pairs"][0]["treatment_requirement_status"] == "satisfied"


def test_source_bundle_allows_controlled_pair_without_git_metadata() -> None:
    baseline = _run("cold", ready=True, time_sec=100.0, critic=0.8)
    treatment = _run("warm", ready=True, time_sec=90.0, critic=0.9)
    for metrics in (baseline, treatment):
        metrics["experiment_identity"]["code_revisions"] = []
        metrics["code_provenance"] = {"source_bundle_hash": "stable-source-bundle"}

    result = compare_run_metrics(baseline, treatment)

    assert result["comparison_ready"] is True
    assert result["identity_checks"]["code_provenance.source_bundle_hash"] is True
    assert not any(
        "git" in warning.casefold() for warning in result["data_quality_warnings"]
    )


def test_incomplete_run_keeps_outcome_comparison_but_guards_quality_claim() -> None:
    result = compare_run_metrics(
        _run("cold", ready=True, time_sec=100.0, critic=0.8),
        _run("warm", ready=False, time_sec=80.0, critic=0.9),
    )

    assert result["comparison_ready"] is True
    assert result["quality_delta_ready"] is False
    assert result["claim_status"] == "paired_outcomes_ready_with_partial_quality"
    assert result["summary"]["regressed_cases"] == 1
    assert "treatment_not_quality_ready" in result["data_quality_warnings"]


def test_zero_delivery_stays_in_assignment_and_terminal_denominators() -> None:
    before = _run("cold", ready=True, time_sec=100, critic=0.8)
    after = _run("warm", ready=True, time_sec=80, critic=0.9)
    for key in (
        "memory_retrieved_stages",
        "memory_injection_verified_stages",
        "memory_cross_task_verified_stages",
    ):
        after["scenes"][0][key] = []
    result = compare_run_metrics(before, after)
    assert result["outcome_comparison_ready"]
    assert not result["memory_mechanism_observed"]
    assert result["summary"]["terminal_outcome_pairs"] == 1

    after["scenes"][0]["status"] = "missing"
    result = compare_run_metrics(before, after)
    assert result["assignment_comparison_ready"]
    assert not result["outcome_comparison_ready"]
    assert result["summary"]["unknown_outcome_pairs"] == 1


def test_selection_comparison_requires_declared_mode_in_each_case() -> None:
    before = _run("cold", ready=True, time_sec=100, critic=0.8)
    after = _run("warm", ready=True, time_sec=80, critic=0.9)
    for run, arm, mode in (
        (before, "greedy", "coverage_greedy"),
        (after, "exact", "coverage_exact"),
    ):
        run["evaluation_contract"].update(
            controlled_dimensions=["fast_memory_selection"], arms=[arm]
        )
        run["scenes"][0]["component_flags"]["fast_memory_retrieval"] = True
        run["scenes"][0]["memory_selection_mode"] = mode
    assert compare_run_metrics(before, after)["outcome_comparison_ready"]
    after["scenes"][0]["memory_selection_mode"] = "priority"
    assert not compare_run_metrics(before, after)["outcome_comparison_ready"]


def test_changed_memory_snapshot_blocks_causal_comparison() -> None:
    baseline = _run("cold", ready=True, time_sec=100.0, critic=0.8)
    treatment = _run("warm", ready=True, time_sec=80.0, critic=0.9)
    treatment["memory_identity"]["snapshot_fingerprints"] = ["changed-bank"]

    result = compare_run_metrics(baseline, treatment)

    assert result["comparison_ready"] is False
    assert result["identity_checks"]["memory_identity.snapshot_fingerprints"] is False


def test_changed_shared_base_blocks_causal_comparison() -> None:
    baseline = _run("cold", ready=True, time_sec=100.0, critic=0.8)
    treatment = _run("warm", ready=True, time_sec=80.0, critic=0.9)
    treatment["scenes"][0]["shared_base_fingerprint"] = "different-base"

    result = compare_run_metrics(baseline, treatment)

    assert result["comparison_ready"] is False
    assert "shared_base_fingerprint_mismatch" in result["data_quality_warnings"]


def test_changed_compiler_inputs_block_causal_comparison() -> None:
    baseline = _run("cold", ready=True, time_sec=100.0, critic=0.8)
    treatment = _run("warm", ready=True, time_sec=80.0, critic=0.9)
    treatment["scenes"][0]["task_spec_fingerprint"] = "different-task"
    treatment["evaluation_contract"]["task_spec_fingerprints"] = ["different-task"]

    result = compare_run_metrics(baseline, treatment)

    assert result["comparison_ready"] is False
    assert result["identity_checks"]["compiled_inputs.per_case_fingerprint"] is False
    assert "compiled_input_fingerprint_mismatch" in result["data_quality_warnings"]
