"""Synthetic regressions for finite numeric evidence and unique paired cases."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scenesmith.scene_expert.policy_pair import InspectedPair
from scenesmith.scene_expert.slow_memory.evaluation import (
    evaluate_scene_level_paths,
    evaluate_scene_level_promotion,
)


def _metrics(model: str, score: float) -> dict:
    passing = model == "adapter" and score > 0.7
    source = "synthetic-identical-source"
    return {
        "run_id": "synthetic-" + model,
        "quality_comparison_ready": True,
        "assignment_inventory_complete": True,
        "experiment_identity": {
            "models": ["synthetic-" + model],
            "control_signatures": ["same"],
        },
        "code_provenance": {"source_bundle_hash": source},
        "memory_identity": {
            "memory_bank_ids": ["synthetic-frozen-bank"],
            "snapshot_fingerprints": ["snapshot"],
            "snapshot_revisions": [1],
            "frozen_all_unchanged": True,
        },
        "scenes": [
            {
                "case_id": f"synthetic-{index}",
                "prompt": f"synthetic prompt {index}",
                "status": "completed",
                "hard_constraint_pass": passing and index != 0,
                "sceneexpert_pass_scene": passing and index != 0,
                "shared_base_fingerprint": f"base-{index}",
                "compiled_input_fingerprint": f"compiled-{index}",
                "task_spec_fingerprint": f"task-{index}",
                "intent_contract_fingerprint": f"intent-{index}",
                "control_signature": "same",
                "source_bundle_hash": source,
                "checkpoint_stage": "furniture",
                "initial_checkpoints": {
                    "furniture": [{"fingerprint": f"checkpoint-{index}"}]
                },
                "runtime_identity": {"software": {"runtime": "same"}},
                "memory_snapshot_fingerprint": "snapshot",
                "memory_snapshot_revision": 1,
                "memory_read_only": True,
                "memory_snapshot_unchanged": True,
                "model_routing": {
                    "wire_inventory_complete": True,
                    "application_inventory_complete": True,
                    "wire_index_sha256": "b" * 64,
                    "base_model_sha256": "c" * 64,
                    "adapter_sha256": "d" * 64 if model == "adapter" else None,
                    "initial_requests": 1,
                    "initial_adapter_requests": int(model == "adapter"),
                    "non_initial_adapter_requests": 0,
                },
                "critic_score": score,
                "relation_satisfaction": score,
            }
            for index in range(20)
        ],
    }


def _thresholds() -> dict:
    return {
        "minimum_paired_cases": 20,
        "minimum_mean_critic_score_delta": 0.01,
        "minimum_win_minus_loss_rate": 0.05,
    }


def _gate(before: dict, after: dict) -> dict:
    return evaluate_scene_level_promotion(before, after, thresholds=_thresholds())


def test_inline_routes_and_valid_control_provide_diagnostics_only() -> None:
    result = _gate(_metrics("base", 0.7), _metrics("adapter", 0.72))
    assert result["promotable"] is False
    assert result["summary"]["verified_adapter_initial_requests"] == 0
    assert result["summary"]["candidate_scene_pass_rate"] is None


def test_native_partial_completion_cannot_fill_bilateral_quality_quota() -> None:
    base, adapter = _metrics("base", 0.7), _metrics("adapter", 0.72)
    outcomes = {
        f"synthetic-{index}": {
            "base": {"native_complete": True, "passed": False},
            "adapter": {"native_complete": index > 0, "passed": index > 0},
        }
        for index in range(20)
    }
    inspected = InspectedPair(
        "C-D",
        {"base": base, "adapter": adapter},
        {
            "reviewed_primary": {"inference_ready": True, "case_outcomes": outcomes},
            "route_errors": {},
        },
    )
    result = evaluate_scene_level_promotion(
        base, adapter, thresholds=_thresholds(), _inspected=inspected
    )
    assert result["summary"]["candidate_completion_rate"] == 0.95
    assert (
        result["summary"]["valid_critic_pairs"]
        == result["summary"]["valid_relation_pairs"]
        == 19
    )
    assert result["promotable"] is False


@pytest.mark.parametrize("field", ["critic_score", "relation_satisfaction"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_invalid_numeric_evidence_is_rejected(field: str, value: object) -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    after["scenes"][0][field] = value
    result = _gate(before, after)
    assert result["promotable"] is False
    assert any(field in item and "finite" in item for item in result["failures"])
    json.dumps(result, allow_nan=False)


def test_standard_json_number_overflow_is_rejected_at_the_file_entry(
    tmp_path: Path,
) -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    after["scenes"][0]["critic_score"] = "__OVERFLOW_NUMBER__"
    left, right = tmp_path / "base.json", tmp_path / "adapter.json"
    left.write_text(json.dumps(before, allow_nan=False), encoding="utf-8")
    right.write_text(
        json.dumps(after, allow_nan=False).replace('"__OVERFLOW_NUMBER__"', "1e309"),
        encoding="utf-8",
    )
    result = evaluate_scene_level_paths(
        baseline=left, candidate=right, thresholds=_thresholds()
    )
    assert result["promotable"] is False
    assert any(
        "critic_score" in item and "finite" in item for item in result["failures"]
    )


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("last", [True, False])
def test_duplicate_case_is_rejected_regardless_of_row_order(
    side: str, last: bool
) -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    target = before if side == "baseline" else after
    row = copy.deepcopy(target["scenes"][0])
    row["critic_score"] = 0.0
    target["scenes"].insert(len(target["scenes"]) if last else 0, row)
    result = _gate(before, after)
    assert result["promotable"] is False
    assert result["summary"]["paired_cases"] == 19
    assert any("duplicate case_id synthetic-0" in item for item in result["failures"])


def test_null_metric_counts_as_missing_bilateral_evidence() -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    after["scenes"][0]["critic_score"] = None
    result = _gate(before, after)
    assert result["promotable"] is False
    assert result["summary"]["paired_cases"] == 20
    assert result["summary"]["valid_critic_pairs"] == 19


def test_snapshot_or_decision_checkpoint_drift_blocks_promotion() -> None:
    for field in ("memory_snapshot_fingerprint", "initial_checkpoints"):
        before, after = _metrics("base", 0.7), _metrics("adapter", 0.8)
        after["scenes"][0][field] = "different"
        assert not _gate(before, after)["promotable"]


def test_single_numeric_pair_does_not_satisfy_twenty_pair_threshold() -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.8)
    for row in after["scenes"][1:]:
        row["critic_score"] = None
        row["relation_satisfaction"] = None
    result = _gate(before, after)
    assert not result["promotable"]
    assert (
        result["summary"]["valid_critic_pairs"]
        == result["summary"]["valid_relation_pairs"]
        == 1
    )


def test_critic_gain_without_a_whole_scene_gain_is_insufficient() -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.8)
    for row in after["scenes"]:
        row["sceneexpert_pass_scene"] = False
    result = _gate(before, after)
    assert not result["promotable"]
    assert any("whole-scene" in item for item in result["failures"])


def test_finite_operands_with_overflowed_delta_cannot_pass() -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    before["scenes"][0]["critic_score"] = -1e308
    after["scenes"][0]["critic_score"] = 1e308
    result = _gate(before, after)
    assert result["promotable"] is False
    assert any("non-finite or overflowed" in item for item in result["failures"])


@pytest.mark.parametrize("case_id", [None, True, 7, " "])
def test_case_identity_is_not_silently_coerced(case_id: object) -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    after["scenes"][0]["case_id"] = case_id
    result = _gate(before, after)
    assert result["promotable"] is False
    assert any("nonempty string case_id" in item for item in result["failures"])


@pytest.mark.parametrize("rows", [False, {}, "malformed"])
def test_invalid_scene_collection_is_not_treated_as_missing(rows: object) -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    after["scenes"] = rows
    result = _gate(before, after)
    assert result["promotable"] is False
    assert "adapter: scenes must be a list" in result["failures"]


def test_integer_overflow_is_rejected_without_raising() -> None:
    before, after = _metrics("base", 0.7), _metrics("adapter", 0.72)
    after["scenes"][0]["critic_score"] = 10**400
    result = _gate(before, after)
    assert result["promotable"] is False
    assert any(
        "critic_score" in item and "finite" in item for item in result["failures"]
    )
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "key", ["minimum_mean_critic_score_delta", "minimum_win_minus_loss_rate"]
)
def test_nonfinite_threshold_input_cannot_bypass_a_gate(key: str) -> None:
    thresholds = _thresholds()
    thresholds[key] = float("nan")
    result = evaluate_scene_level_promotion(
        _metrics("base", 0.7), _metrics("adapter", 0.72), thresholds=thresholds
    )
    assert result["promotable"] is False
