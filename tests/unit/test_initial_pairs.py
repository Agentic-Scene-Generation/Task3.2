"""Independent state, evidence, request, and failure gates for the initial pilot."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from scenesmith.scene_expert.slow_memory.paired import (
    EXPECTED_MODEL,
    audit_pairs,
    copy_scene_tree,
    deterministic_verdict,
    digest,
    read_json,
    reserve_group,
    tree_hashes,
    validate_pair_inputs,
    validate_tool_execution,
    write_json,
)
from scenesmith.scene_expert.slow_memory.paired_runtime import shadow_environment
from scenesmith.scene_expert.slow_memory.paired_scoring import (
    SCORING_PROTOCOL,
    save_scoring_proof,
)
from scenesmith.scene_expert.slow_memory.paired_wire import client_options
from scenesmith.scene_expert.slow_memory.schemas import (
    PreferenceEvidence,
    TrajectoryOutcome,
    TrajectoryRecord,
)


def _group(root: Path, *, prompt: str = "Place a bed", task_id: str = "bedroom") -> Path:
    group = reserve_group(root, task_id, 2)
    assert group is not None
    input_scene = group / "input_scene"
    input_scene.mkdir()
    (input_scene / "geometry.sdf").write_text("immutable geometry")
    snapshot = {
        "files": tree_hashes(input_scene),
        "model": EXPECTED_MODEL,
        "cfg": {},
        "scene_attributes": {"scene_expert_original_description": prompt},
    }
    write_json(group / "snapshot.json", snapshot)
    write_json(group / "status.json", {"status": "completed"})
    write_json(
        group / "continuation_proof.json",
        {
            "canonical_before": "a",
            "canonical_after": "a",
            "assets_before": "files",
            "assets_after": "files",
            "memory_before": "m",
            "memory_after": "m",
        },
    )
    request = {
        "model": EXPECTED_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [],
    }
    for candidate, score, failures in (("A", 1.0, 0), ("B", 0.5, 1)):
        directory = group / candidate
        raw_files = copy_scene_tree(input_scene, directory / "raw_scene")
        state = {"candidate_geometry": candidate}
        report = {
            "summary": {
                "scene_summary": {
                    "total_checks": 2,
                    "fail": failures,
                    "unknown": 0,
                    "score": score,
                }
            }
        }
        verdict = "accepted" if failures == 0 else "rejected"
        physics = {
            "available": True,
            "source_phase": "sceneexpert_raw_candidate",
            "scene_hash": "geometry",
            "raw_state_sha256": digest(state),
            "collisions": [],
        }
        report["case_pack"] = {"physics_evidence": physics}
        save_scoring_proof(
            directory,
            report,
            {
                "schema_version": SCORING_PROTOCOL,
                "raw_state_sha256": digest(state),
                "evaluation_state_sha256": digest(state),
                "scene_content_hash": "geometry",
                "physics_sha256": digest(physics),
                "report_sha256": digest(report),
            },
            raw_files,
        )
        write_json(directory / "raw_state.json", state)
        write_json(directory / "returned_state.json", state)
        write_json(directory / "safety.json", {"message": ""})
        write_json(directory / "report.json", report)
        write_json(directory / "first_request.json", request)
        write_json(
            directory / "result.json",
            {
                "status": "completed",
                "scoring_protocol": SCORING_PROTOCOL,
                "model": EXPECTED_MODEL,
                "snapshot_hash": digest(snapshot),
                "raw_state_hash": digest(state),
                "evaluation_state_hash": digest(state),
                "returned_state_hash": digest(state),
                "safety_hash": digest({"message": ""}),
                "raw_files": raw_files,
                "verdict": verdict,
                "score": score,
            },
        )
        record = TrajectoryRecord(
            trajectory_id=candidate if task_id == "bedroom" else f"{task_id}_{candidate}",
            created_at="2026-09-14T00:00:00Z",
            run_id=candidate if task_id == "bedroom" else f"{task_id}_{candidate}",
            scene_id="bedroom",
            task_id=task_id,
            context_hash=digest(snapshot),
            model_id=EXPECTED_MODEL,
            stage="furniture",
            agent_role="designer",
            event="request_initial_design",
            task_type="designer_initial",
            prompt=prompt,
            response="Placed bed " + candidate,
            response_hash=candidate,
            spatial_context={"initial_snapshot_sha256": digest(snapshot)},
            source_refs=["report.json"],
            evidence=PreferenceEvidence(
                evidence_id=candidate,
                kind="deterministic",
                authoritative=True,
                verdict=verdict,
                quality_score=score,
                report_ref="report.json",
                source="main_raw_candidate_deterministic_checks",
                details={"raw_state_sha256": digest(state)},
            ),
            outcome=TrajectoryOutcome(
                execution_complete=True,
                tool_call_valid=True,
                hard_passed=failures == 0,
                hard_violation_count=failures,
                deterministic_score=score,
                causal_link_verified=True,
            ),
        )
        target = directory / "slow_memory/trajectories.jsonl"
        target.parent.mkdir()
        target.write_text(record.model_dump_json() + "\n", encoding="utf-8")
        result = read_json(directory / "result.json")
        result["trajectory_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        write_json(directory / "result.json", result)
    return group


def test_independent_candidate_pair_exports_without_changing_canonical(
    tmp_path: Path,
) -> None:
    group = _group(tmp_path)
    original = (group / "A/raw_state.json").read_bytes()
    result = audit_pairs(tmp_path, expected_groups=1)
    assert result["gate_passed"] is True
    assert result["candidate_count"] == 2
    assert result["eligible_pair_count"] == 1
    assert result["status"] == "completed_with_pairs"
    assert result["candidate_verdict_counts"] == {"accepted": 1, "rejected": 1}
    assert result["canonical_candidate"] == "A"
    assert (group / "A/raw_state.json").read_bytes() == original


def _seal_native_fixture(group: Path) -> None:
    from scenesmith.scene_expert.slow_memory.trajectory import _stable_hash
    from scenesmith.scenebenchmark_critic.intent_contract import (
        apply_contract_execution_states,
    )

    constraint = {
        "constraint_id": "count",
        "source": "explicit_prompt",
        "stage": "furniture",
        "relation": "required_count",
        "subjects": {"category": "bed", "count": 2, "quantifier": "exactly"},
    }
    for name, count in (("A", 2), ("B", 1)):
        directory = group / name
        report = read_json(directory / "report.json")
        report["stage"] = report["case_pack"]["stage"] = "furniture"
        report["case_pack"]["intent_contract"] = {"constraints": [constraint]}
        report["results"] = [
            {
                "check_id": "count-check",
                "scoring_tier": "core",
                "label": "pass" if count == 2 else "fail",
                "evidence": {"intent_constraint": constraint},
                "diagnostics": {
                    "required_count": 2,
                    "observed_count": count,
                    "observed_ids": [f"bed-{i}" for i in range(count)],
                },
            }
        ]
        apply_contract_execution_states(report["case_pack"], report["results"])
        write_json(directory / "report.json", report)
        proof = read_json(directory / "evaluation_proof.json")
        write_json(
            directory / "evaluation_proof.json",
            {**proof, "report_sha256": digest(report)},
        )
        trajectory = directory / "slow_memory/trajectories.jsonl"
        original = TrajectoryRecord.model_validate_json(trajectory.read_bytes())
        request = read_json(directory / "first_request.json")
        tool = {"type": "function", "function": {"name": "move_furniture"}}
        request["tools"] = [tool]
        write_json(directory / "first_request.json", request)
        original.messages = request["messages"]
        original.tools = request["tools"]
        action = {
            "type": "function_call",
            "name": "move_furniture",
            "call_id": name,
            "arguments": json.dumps({"fixture": name}),
        }
        output_items = [action]
        responses = [{"output": output_items}]
        original.metadata["raw_provider_responses_sha256"] = _stable_hash(responses, 64)
        write_json(
            directory / "candidate_payload.json",
            {
                "stage": original.stage,
                "agent_role": original.agent_role,
                "event": original.event,
                "tools": original.tools,
                "conversation_messages": original.messages,
                "context_snapshot": original.spatial_context,
                "agent_trace": {
                    "raw_responses": responses,
                    "run_input": [],
                    "replay_items": output_items,
                },
            },
        )
        original.completion_messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": name,
                        "type": "function",
                        "function": {
                            "name": "move_furniture",
                            "arguments": '{"fixture":"' + name + '"}',
                        },
                    }
                ],
            }
        ]
        trajectory.write_bytes((original.model_dump_json() + "\n").encode())
        receipt = read_json(directory / "result.json")
        write_json(
            directory / "result.json",
            {
                **receipt,
                "trajectory_sha256": hashlib.sha256(
                    trajectory.read_bytes()
                ).hexdigest(),
            },
        )


def test_native_export_recomputes_both_sides_and_revalidates_saved_data(tmp_path):
    from scenesmith.scene_expert.slow_memory.dpo import (
        export_dpo_dataset,
        validate_dataset_dir,
    )

    group = _group(tmp_path / "originals")
    _seal_native_fixture(group)
    output = tmp_path / "signed"
    options = dict(
        trajectory_sources=list(group.glob("*/slow_memory/trajectories.jsonl")),
        preference_policy="native_pareto_v1",
        completion_view="first_turn",
        split_assignments={"bedroom": "train"},
    )
    manifest = export_dpo_dataset(**options, output_dir=output)
    validation = validate_dataset_dir(output)
    assert validation["valid"], (
        validation,
        manifest,
        (output / "rejected_pair_diagnostics.jsonl").read_text(),
    )
    assert validation["split_counts"]["train"] == 1
    training = output / "train.jsonl"
    row = read_json(training)
    original_rows = training.read_bytes()
    row["chosen"][0]["tool_calls"][0]["function"]["arguments"] = {"fixture": "B"}
    training.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert "pareto_exported_chosen_conflicts_with_original" in str(
        validate_dataset_dir(output)["errors"]
    )
    training.write_bytes(original_rows)
    row = read_json(training)
    (
        row["provenance"]["native_originals"]["chosen"],
        row["provenance"]["native_originals"]["rejected"],
    ) = (
        row["provenance"]["native_originals"]["rejected"],
        row["provenance"]["native_originals"]["chosen"],
    )
    # Maintain a single JSONL row for the copied/tampered dataset.
    training.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert not validate_dataset_dir(output)["valid"]

    trajectory = group / "A/slow_memory/trajectories.jsonl"
    result = group / "A/result.json"
    original_trajectory, original_result = trajectory.read_bytes(), result.read_bytes()
    substituted = json.loads(original_trajectory)
    next(iter(substituted["completion_messages"][0]["tool_calls"]))["function"][
        "arguments"
    ] = {"fixture": "unobserved"}
    trajectory.write_text(json.dumps(substituted) + "\n", encoding="utf-8")
    write_json(result, {
        **json.loads(original_result),
        "trajectory_sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
    })
    tampered = tmp_path / "wrong_first_action"
    export_dpo_dataset(**options, output_dir=tampered)
    assert validate_dataset_dir(tampered)["split_counts"]["train"] == 0
    assert "pareto_native_first_response_conflicts_with_trajectory" in (
        tampered / "rejected_pair_diagnostics.jsonl"
    ).read_text()
    trajectory.write_bytes(original_trajectory)
    result.write_bytes(original_result)

    path = group / "B/report.json"
    report = read_json(path)
    report["case_pack"]["intent_contract"]["execution"][0]["state"] = "passed"
    write_json(path, report)
    rejected = tmp_path / "abstained"
    export_dpo_dataset(**options, output_dir=rejected)
    assert validate_dataset_dir(rejected)["split_counts"]["train"] == 0
    assert (
        "pareto_native_execution_conflicts"
        in (rejected / "rejected_pair_diagnostics.jsonl").read_text()
    )


@pytest.mark.parametrize("broken", [False, True])
def test_separate_audit_preserves_source_and_quarantines_invalid_group(
    tmp_path: Path, broken: bool
) -> None:
    source = tmp_path / "source"
    group = _group(source)
    if broken:
        write_json(group / "status.json", {"status": "shadow_failed"})
    original = tree_hashes(source)
    output = tmp_path / "review"
    result = audit_pairs(source, output_dir=output)
    assert tree_hashes(source) == original
    assert result["source_pair_root"] == str(source.resolve())
    assert result["gate_passed"] is not broken
    assert result["eligible_pair_count"] == (0 if broken else 1)
    assert read_json(output / "pair_audit.json") == result
    assert read_json(output / "audit_code_provenance.json")["source_bundle_hash"]
    before_retry = tree_hashes(output)
    with pytest.raises(FileExistsError):
        audit_pairs(source, output_dir=output)
    assert tree_hashes(output) == before_retry


@pytest.mark.parametrize("relative", [".", "child", ".."])
def test_separate_audit_rejects_overlapping_output(
    tmp_path: Path, relative: str
) -> None:
    source = tmp_path / "source"
    _group(source)
    before = tree_hashes(source)
    with pytest.raises(ValueError, match="overlap"):
        audit_pairs(source, output_dir=source / relative)
    assert tree_hashes(source) == before


@pytest.mark.parametrize(
    "change",
    ["request", "snapshot", "raw_state", "raw_asset", "report", "memory", "failed"],
)
def test_any_broken_proof_quarantines_the_whole_pair(
    tmp_path: Path, change: str
) -> None:
    group = _group(tmp_path)
    if change == "request":
        write_json(
            group / "B/first_request.json",
            {
                "model": EXPECTED_MODEL,
                "messages": [{"role": "user", "content": "different history"}],
            },
        )
    elif change == "snapshot":
        (group / "input_scene/geometry.sdf").write_text("changed")
    elif change == "raw_state":
        write_json(group / "B/raw_state.json", {"restored_previous_success": True})
    elif change == "raw_asset":
        (group / "B/raw_scene/geometry.sdf").write_text("changed")
    elif change == "report":
        report = read_json(group / "B/report.json")
        report["summary"]["scene_summary"]["score"] = 1.0
        write_json(group / "B/report.json", report)
    elif change == "memory":
        proof = read_json(group / "continuation_proof.json")
        proof["memory_after"] = "shadow wrote to bank"
        write_json(group / "continuation_proof.json", proof)
    else:
        write_json(group / "status.json", {"status": "shadow_failed"})
    result = audit_pairs(tmp_path, expected_groups=1)
    assert not result["gate_passed"]
    assert result["eligible_pair_count"] == 0
    assert result["status"] == "execution_failed"


def test_missing_candidate_is_not_a_synthetic_negative(tmp_path: Path) -> None:
    group = _group(tmp_path)
    (group / "B/result.json").unlink()
    result = audit_pairs(tmp_path, expected_groups=1)
    assert result["eligible_pair_count"] == 0
    assert not result["gate_passed"]


def test_private_files_are_independent_and_slots_are_bounded(tmp_path: Path) -> None:
    group = _group(tmp_path)
    (group / "B/raw_scene/geometry.sdf").write_text("B-only mutation")
    assert (group / "A/raw_scene/geometry.sdf").read_text() == "immutable geometry"
    assert (group / "input_scene/geometry.sdf").read_text() == "immutable geometry"
    assert reserve_group(tmp_path, "bedroom", 2) is None
    assert reserve_group(tmp_path, "living_room", 2) is not None
    assert reserve_group(tmp_path, "extra", 2) is None


def test_unknown_evidence_cannot_become_an_authoritative_negative() -> None:
    with pytest.raises(ValueError):
        deterministic_verdict(
            {
                "summary": {
                    "scene_summary": {"total_checks": 2, "unknown": 1, "score": 0}
                }
            }
        )


@pytest.mark.parametrize(
    "output",
    [
        "ReadTimeout: request timed out",
        "An error occurred while running the tool. Please try again. Error: unavailable",
        "CUDA out of memory",
    ],
)
def test_tool_infrastructure_errors_are_not_preference_negatives(output: str) -> None:
    with pytest.raises(ValueError):
        validate_tool_execution({"tool_results": [{"output": output}]})
    validate_tool_execution(
        {
            "tool_results": [
                {
                    "output": '{"success": false, "message": "object would exceed room bounds"}'
                }
            ]
        }
    )


def test_shadow_environment_cannot_write_the_shared_bank(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SCENEEXPERT_ACTIVE_MEMORY_BANK_DIR", "/public/bank")
    monkeypatch.setenv("SCENEEXPERT_LLM_DEBUG_PATH", "/canonical/debug")
    monkeypatch.setenv("SCENEBENCHMARK_CRITIC_TIMING_PATH", "/canonical/timing")
    env = shadow_environment(tmp_path)
    assert env["SCENEEXPERT_ACTIVE_MEMORY_BANK_DIR"] != "/public/bank"
    assert env["SCENEEXPERT_ACTIVE_MEMORY_BANK_READ_ONLY"] == "true"
    assert env["SCENEEXPERT_COMPONENT_MEMORY_WRITER_ENABLED"] == "false"
    assert "SCENEEXPERT_LLM_DEBUG_PATH" not in env
    assert "SCENEBENCHMARK_CRITIC_TIMING_PATH" not in env
    assert os.environ["SCENEEXPERT_ACTIVE_MEMORY_BANK_DIR"] == "/public/bank"
    assert client_options() == {}


@pytest.mark.parametrize(
    "verdict,count,reason",
    [
        ("rejected", 2, "no_accepted_candidate"),
        ("accepted", 2, "no_eligible_preference_contrast"),
        ("accepted", 1, "missing_exact_context_counterpart"),
    ],
)
def test_pair_diagnostics_distinguish_contrast_from_missing_execution(
    tmp_path: Path, verdict: str, count: int, reason: str
) -> None:
    from scenesmith.scene_expert.slow_memory.dpo import (
        build_preference_pairs,
        load_trajectories,
    )

    group = _group(tmp_path)
    records, errors = load_trajectories(
        [group / name / "slow_memory/trajectories.jsonl" for name in ("A", "B")]
    )
    assert not errors
    for record in records:
        record.evidence.verdict = verdict
    pairs, diagnostics = build_preference_pairs(records[:count])
    assert not pairs
    assert [row["reason"] for row in diagnostics] == [reason]


@pytest.mark.parametrize("artifact", ["evaluation_proof.json", "physics.json"])
def test_fresh_physics_proof_is_mandatory_for_export(
    tmp_path: Path, artifact: str
) -> None:
    group = _group(tmp_path)
    (group / "B" / artifact).unlink()
    assert not validate_pair_inputs(tmp_path, require_fresh_physics=False)[2]
    audit = audit_pairs(tmp_path)
    assert audit["execution_integrity_passed"] is False
    assert audit["candidate_count"] == audit["eligible_pair_count"] == 0


@pytest.mark.parametrize("tamper", ["metadata", "proof"])
def test_calibrated_scoring_evidence_is_bound_to_its_proof(
    tmp_path: Path, tamper: str
) -> None:
    from scenesmith.scene_expert.slow_memory.paired_contract import CALIBRATION_PROTOCOL
    from scenesmith.scene_expert.slow_memory.paired_scoring import (
        validate_scoring_proof,
    )

    directory = _group(tmp_path) / "A"
    report = read_json(directory / "report.json")
    calibration = {"schema_version": CALIBRATION_PROTOCOL, "changes": []}
    report["case_pack"]["sceneexpert_contract_calibration"] = calibration
    proof = read_json(directory / "evaluation_proof.json")
    proof.update(
        report_sha256=digest(report), contract_calibration_sha256=digest(calibration)
    )
    write_json(directory / "report.json", report)
    write_json(directory / "evaluation_proof.json", proof)
    candidate = read_json(directory / "result.json")
    validate_scoring_proof(directory, candidate)
    if tamper == "metadata":
        calibration["changes"].append({"kind": "unverified_override"})
        write_json(directory / "report.json", report)
    else:
        proof.pop("contract_calibration_sha256")
        write_json(directory / "evaluation_proof.json", proof)
    with pytest.raises(ValueError, match="calibration proof mismatch"):
        validate_scoring_proof(directory, candidate)


def _mock_rescore_physics(
    monkeypatch: pytest.MonkeyPatch, *, corrupt_state: bool = False
) -> None:
    from scenesmith.scene_expert.slow_memory import paired_rescore

    def restore(directory: Path, snapshot: dict, *, source_candidate: Path) -> dict:
        from scenesmith.scene_expert.slow_memory.paired_restoration import (
            save_restoration_proof,
        )

        state = read_json(directory / "raw_state.json")
        save_restoration_proof(directory, state, state, state, [])
        return state

    monkeypatch.setattr(paired_rescore, "restore_raw_scene", restore)

    def fresh(state: dict, cfg: object) -> tuple[dict, dict]:
        state_hash = "wrong-state" if corrupt_state else digest(state)
        physics = {
            "available": True,
            "source_phase": "sceneexpert_raw_candidate",
            "scene_hash": "fresh-geometry",
            "raw_state_sha256": state_hash,
            "collisions": [],
        }
        report = {
            "case_pack": {"physics_evidence": physics},
            "summary": {
                "scene_summary": {
                    "total_checks": 2,
                    "unknown": 0,
                    "fail": 0,
                    "score": 1.0,
                }
            },
        }
        return report, {
            "schema_version": SCORING_PROTOCOL,
            "raw_state_sha256": state_hash,
            "evaluation_state_sha256": state_hash,
            "scene_content_hash": "fresh-geometry",
            "physics_sha256": digest(physics),
            "report_sha256": digest(report),
        }

    monkeypatch.setattr(paired_rescore, "score_raw_candidate", fresh)


@pytest.mark.parametrize("select_intact", [False, True])
def test_offline_rescore_preserves_original_executions_and_keeps_no_contrast_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, select_intact: bool
) -> None:
    from scenesmith.scene_expert.slow_memory.paired_rescore import rescore_pairs

    source, output = tmp_path / "008", tmp_path / "009"
    group = _group(source)
    if select_intact:
        write_json(source / "group_001/status.json", {"status": "shadow_failed"})
    before = tree_hashes(source)
    _mock_rescore_physics(monkeypatch)
    audit = rescore_pairs(
        source, output, group_names=["group_000"] if select_intact else None
    )
    assert tree_hashes(source) == before
    assert audit["execution_integrity_passed"] is True
    assert audit["candidate_count"] == 2
    assert audit["eligible_pair_count"] == 0
    assert not audit["gate_passed"] and not audit["preference_gate_passed"]
    assert audit["status"] == "completed_no_pairs"
    rescore_status = read_json(output / "rescore_status.json")
    assert rescore_status["operation_succeeded"] is True
    assert rescore_status["preference_gate_passed"] is False
    assert rescore_status["outcome"] == "completed_no_pairs"
    manifest = read_json(output / "rescore_manifest.json")
    assert manifest["model_calls"] == 0
    assert manifest["selected_groups"] == ["group_000"]
    assert len(manifest["excluded_groups"]) == int(select_intact)
    if select_intact:
        assert manifest["excluded_groups"][0]["valid"] is False
        assert not (output / "group_001").exists()
    assert manifest["candidates"][1]["old_verdict"] == "rejected"
    assert manifest["candidates"][1]["new_verdict"] == "accepted"
    old = read_json(group / "B/slow_memory/trajectories.jsonl")
    new = read_json(output / group.name / "B/slow_memory/trajectories.jsonl")
    assert old["trajectory_id"] != new["trajectory_id"]
    for key in (
        "prompt",
        "response",
        "response_hash",
        "context_hash",
        "spatial_context",
        "tool_calls",
        "tool_results",
    ):
        assert old.get(key) == new.get(key)
    assert new["evidence"]["verdict"] == "accepted"
    assert (
        read_json(output / group.name / "B/rescore_origin.json")["result"]["verdict"]
        == "rejected"
    )


@pytest.mark.parametrize(
    "selection", [None, [], ["group_001"], ["group_000", "group_000"], ["group_099"]]
)
def test_rescore_cannot_silently_admit_broken_or_unknown_selected_groups(
    tmp_path: Path, selection: list[str] | None
) -> None:
    from scenesmith.scene_expert.slow_memory.paired_rescore import rescore_pairs

    source = tmp_path / "source"
    _group(source)
    write_json(source / "group_001/status.json", {"status": "shadow_failed"})
    before = tree_hashes(source)
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        rescore_pairs(source, output, group_names=selection)
    assert tree_hashes(source) == before
    assert not output.exists()


@pytest.mark.parametrize(
    "failure", ["tampered_asset", "restored_state", "existing_output"]
)
def test_offline_rescore_rejects_unverifiable_or_overwritten_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from scenesmith.scene_expert.slow_memory.paired_rescore import rescore_pairs

    source, output = tmp_path / "008", tmp_path / "009"
    group = _group(source)
    _mock_rescore_physics(monkeypatch, corrupt_state=failure == "restored_state")
    if failure == "tampered_asset":
        (group / "B/raw_scene/geometry.sdf").write_text("changed")
    if failure == "existing_output":
        output.mkdir()
        (output / "keep.txt").write_text("existing run")
    before = tree_hashes(source)
    with pytest.raises(ValueError):
        rescore_pairs(source, output)
    assert tree_hashes(source) == before
    if failure == "existing_output":
        assert (output / "keep.txt").read_text() == "existing run"
    if failure == "restored_state":
        assert read_json(output / "rescore_status.json")["status"] == "failed"
        assert not (output / "dpo/all.jsonl").exists()
