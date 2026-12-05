"""Exercise the source relation and execution gates through Writer and replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scenesmith.scene_expert.decision_replay import replay_decision
from scenesmith.scene_expert.memory.activity import MemoryActivityLogger
from scenesmith.scene_expert.memory.contracts import selection_from_record
from scenesmith.scene_expert.memory.coverage import Obligation, coverage_certificates
from scenesmith.scene_expert.memory.evidence import (
    constraint_observation,
    evidence_hash,
)
from scenesmith.scene_expert.memory.native_placement import passing_native_checks
from scenesmith.scene_expert.memory.placement import (
    _pair_check_index,
    collect_placement_episodes,
)
from scenesmith.scene_expert.memory.placement_execution import execution_identity
from scenesmith.scene_expert.memory.schemas import (
    MemoryWriterResponse,
    PlacementEpisode,
    SuccessMemoryCandidate,
)
from scenesmith.scene_expert.memory.source_audit import (
    capture_inventory,
    report_relations,
)
from scenesmith.scene_expert.memory.state import state_hash
from scenesmith.scene_expert.memory.store import FastMemoryStore
from scenesmith.scene_expert.memory.writer import MemoryWriter
from scenesmith.scene_expert.schemas import (
    FullVerifyReport,
    MemoryPack,
    SceneTaskSpec,
    StageVerifyReport,
)
from scenesmith.scene_expert.structured_llm import StructuredLLMResult
from tests.unit.test_memory_evaluation import write
from tests.unit.test_memory_writer_resilience import _FakeStructuredClient, _evidence
from tests.unit.test_placement_experience import object_row, state

PROMPT = "Arrange a chair next to a table in a complex furnished room."
RELATION = {
    "constraint_id": "chair-near-table",
    "stage": "furniture",
    "relation": "near",
    "source": "explicit_prompt",
    "subjects": {"category": "chair"},
    "targets": {"category": "table"},
}


def _check(selected="table_1") -> dict:
    check = {
        "metric": "functional_dependency",
        "scoring_tier": "core",
        "evaluation_source": "rule_functional_dependency",
        "check_id": "native-chair-table",
        "contract_state": "passed",
        "label": "pass",
        "primary_object": "chair_1",
        "related_objects": ["table_1", "table_2", "table_3", "table_4"],
        "selected_related_objects": ["table_1"],
        "diagnostics": {
            "selected_target_ids": ["table_1"],
            "target_evaluations": [
                {"target_id": f"table_{index}", "label": label}
                for index, label in enumerate(("pass", "fail", "degraded", "pass"), 1)
            ],
        },
        "evidence": {"intent_constraint": {"constraint_id": RELATION["constraint_id"]}},
    }
    _select_anchor(check, selected)
    return check


def _select_anchor(observation, anchor):
    observation["selected_related_objects"] = [anchor]
    observation["diagnostics"]["selected_target_ids"] = [anchor]
    for row in observation["diagnostics"]["target_evaluations"]:
        if row["target_id"] in {"table_1", "table_2"}:
            row["label"] = "pass" if row["target_id"] == anchor else "fail"


def _entry(check: dict, post: dict) -> dict:
    return {
        "stage": "furniture",
        "scene_state_path": "furniture/scene.json",
        "prepared_at_epoch": 1788739200,
        "finished_at_epoch": 1788739320,
        "post_scene_state": post,
        "relation_context": {"hard_constraints": [RELATION]},
        "verify_report": {
            "stage": "furniture",
            "pass_stage": True,
            "scores": {"semantic": 1.0},
            "hard_check_report": {
                "constraint_evidence": [
                    constraint_observation(check, RELATION, "furniture")
                ]
            },
        },
    }


def _native_snapshot(rows, room_path):
    pytest.importorskip("pydrake")
    import numpy as np
    from pydrake.math import RigidTransform
    from scenesmith.agent_utils.room import RoomScene, SceneObject, ObjectType
    from scenesmith.scene_expert.memory.state import build_memory_scene_state

    room = RoomScene(room_geometry=None, scene_dir=room_path, room_id=room_path.name)
    room.text_description = PROMPT
    for item in rows["objects"]:
        identifier = item["object_id"]
        room.objects[identifier] = SceneObject(
            object_id=identifier,
            name=item["name"],
            description=item["name"],
            object_type=ObjectType.FURNITURE,
            transform=RigidTransform(item["translation"]),
            bbox_min=np.array([-0.25, -0.25, 0]),
            bbox_max=np.array([0.25, 0.25, 1]),
        )
    return build_memory_scene_state(room), room.to_state_dict()


def _record(
    scene,
    bank,
    operation,
    *,
    save_native=False,
    report_anchor="table_1",
    activity_anchor="table_1",
):
    table = object_row("table_1", "table", 0)
    before = state(object_row("chair_1", "chair", 3), table)
    after = state(object_row("chair_1", "chair", 1), table)
    moved = "chair_1"
    function = "move_furniture_tool"
    args = {"object_id": moved, "x": 1.0, "y": 0}
    reply = {"object_id": moved, "success": True}
    instruction = "Move the chair near the table."
    current = "target-chair"
    if operation == "create":
        before = state(table)
        function = "add_furniture_to_scene_tool"
        args = {"asset_id": "chair_asset", "x": 1.0, "y": 0}
        reply |= {"asset_id": "chair_asset", "position": {"x": 1.0, "y": 0, "z": 0}}
        instruction, current = "Place the chair near the table.", "create:chair"
    elif operation == "yaw_only":
        before = state(object_row("chair_1", "chair", 1), table)
        after = state(object_row("chair_1", "chair", 1, 90), table)
        args["yaw"] = 90
    elif operation == "failed":
        reply["success"] = False
    elif operation == "anchor_only":
        before = state(
            object_row("chair_1", "chair", 1), object_row("table_1", "table", 3)
        )
        args |= {"object_id": "table_1", "x": 0}
        reply["object_id"] = "table_1"
    elif operation == "wrong_return":
        reply["object_id"] = "table_1"

    if save_native:
        for snapshot in (before, after):
            snapshot["objects"].extend(
                object_row(f"table_{i}", "table", 2 * i) for i in (2, 3, 4)
            )
    room = scene / "room_fixture"
    if save_native:
        before, _ = _native_snapshot(before, room)
        after, raw_state = _native_snapshot(after, room)
        write(room / "scene_states/scene_after_furniture/scene_state.json", raw_state)
    did = {
        "stage": "furniture",
        "agent_role": "designer",
        "event": "request_initial_design",
    }
    calls, results = [], []
    if operation != "missing":
        calls.append({"id": "op-1", "function": {"name": function, "arguments": args}})
        results.append({"tool_call_id": "op-1", "output": json.dumps(reply)})
    if operation == "multiple":
        calls.append(
            {"id": "op-2", "function": {"name": function, "arguments": args | {"x": 2}}}
        )
        results.append({"tool_call_id": "op-2", "output": json.dumps(reply)})
    if operation == "duplicate_return":
        results.append(results[0])
    audit = scene / "scene_expert/audit/designer.json"
    write(
        audit,
        did
        | {
            "context_snapshot": {"decision_state": before},
            "agent_trace": {"tool_calls": calls, "tool_results": results},
        },
    )
    write(
        scene / "scene_expert/timing/llm_calls.jsonl",
        did
        | {
            "created_at": "2026-09-07T00:01:00Z",
            "payload_ref": audit.relative_to(scene).as_posix(),
        },
    )
    check = _check(report_anchor)
    entry = _entry(check, after)
    derived = entry["verify_report"]["hard_check_report"]["constraint_evidence"][0]
    _select_anchor(derived["observations"], activity_anchor)
    evidence = _evidence(prompt=PROMPT)
    evidence.update(
        run_id=str(scene), config_hash="config", experiment_signature="execution-test"
    )
    native = _native_report(report_anchor)
    if save_native:
        entry["scene_state_path"] = str(room)
        logger = MemoryActivityLogger(
            scene / "scene_expert",
            scene_id=scene.name,
            task_spec=SceneTaskSpec(room_type="room", style=""),
            experiment_signature=evidence["experiment_signature"],
            task_id="task_" + hashlib.sha256(PROMPT.encode()).hexdigest()[:16],
            run_id=evidence["run_id"],
        )
        logger._payload["stages"]["furniture"] = entry
        logger.record_post_stage(
            stage="furniture",
            verify_report=StageVerifyReport.model_validate(entry["verify_report"]),
            repair_actions=[],
            scene_state_path=str(room),
            current_scene_state=after,
            native_placement_report=native,
        )
    else:
        entry["placement_episodes"] = collect_placement_episodes(
            scene, "furniture", entry, native_passes=passing_native_checks(native)
        )
    catalog = entry["placement_episodes"]
    episode = next(row for row in catalog["episodes"] if row["native_checks"])
    evidence["placement_experience_catalog"] = catalog
    candidate = SuccessMemoryCandidate(
        stage="furniture",
        successful_pattern=[instruction],
        applicability=["chair and table"],
        method_steps=[
            {
                "instruction": instruction,
                "episode_ids": [episode["episode_id"]],
                "relations": [
                    {
                        "episode_id": episode["episode_id"],
                        "subject_id": "chair_1",
                        "anchor_id": activity_anchor,
                        "metric": "pair_observation",
                    }
                ],
            }
        ],
    )
    writer = MemoryWriter(
        model="unused",
        skill_bootstrap_enabled=False,
        llm_client=_FakeStructuredClient(
            StructuredLLMResult(value=MemoryWriterResponse(success_cases=[candidate]))
        ),
    )
    summary = bank.apply_updates(
        writer.write(
            "",
            FullVerifyReport(pass_scene=True, overall_score=0.9),
            evidence_payload=evidence,
        )
    )
    assert summary["added"] == 1, writer.last_trace
    [readback] = FastMemoryStore(str(bank.memory_dir), read_only=True).success_cases
    return (
        readback,
        Obligation("goal", "near", "chair", "table", current, "target-table"),
        entry,
        evidence,
        audit,
    )


@pytest.mark.parametrize(
    "change", [None, "failed_target", "duplicate", "unselected", "missing_selection"]
)
def test_selects_only_the_native_passing_anchor(change):
    check = _check()
    if change == "failed_target":
        check["diagnostics"]["target_evaluations"][0]["label"] = "fail"
    elif change == "duplicate":
        check["diagnostics"]["target_evaluations"].append(
            check["diagnostics"]["target_evaluations"][0]
        )
    elif change == "unselected":
        check["selected_related_objects"] = ["table_4"]
    elif change == "missing_selection":
        del check["selected_related_objects"]
        del check["diagnostics"]["selected_target_ids"]
    result = _pair_check_index(_entry(check, {}))
    assert list(result) == ([("chair_1", "table_1")] if change is None else [])
    if change is None:
        [row] = result["chair_1", "table_1"]
        assert row["check"]["result_hash"] == evidence_hash(check)
        assert (
            row["check"]["observations"]["diagnostics"]["target_evaluations"][-1][
                "label"
            ]
            == "pass"
        )


@pytest.mark.parametrize(
    "operation",
    [
        "translate",
        "create",
        "missing",
        "yaw_only",
        "failed",
        "anchor_only",
        "wrong_return",
        "multiple",
        "duplicate_return",
    ],
)
def test_writer_persists_advice_but_only_the_observed_mover_has_execution_credit(
    tmp_path, operation
):
    bank = FastMemoryStore(str(tmp_path / "bank"))
    record, goal, _, _, _ = _record(tmp_path / "scene_000", bank, operation)
    assert len(coverage_certificates(record, [goal], layout_only=True)) == 1
    certificates = coverage_certificates(record, [goal])
    if operation not in {"translate", "create"}:
        assert certificates == []
        return
    [cert] = certificates
    [episode] = record.placement_experience.episodes
    assert cert.action == operation
    assert cert.source_subject_id == "chair_1"
    assert cert.source_anchor_id == "table_1"
    assert cert.source_execution_sha256 == execution_identity(episode)
    wrong_transition = Obligation(
        "wrong",
        "near",
        "chair",
        "table",
        "create:chair" if operation == "translate" else "target-chair",
        "target-table",
    )
    assert coverage_certificates(record, [wrong_transition]) == []
    step = record.placement_experience.method_steps[0]
    step.instruction = "Move the table near the chair."
    record.placement_experience.procedure = [step.instruction]
    assert coverage_certificates(record, [goal]) == []


def _ref(root, path):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _save(root, name, value):
    path = root / name
    write(path, value)
    return _ref(root, path)


def _native_report(anchor):
    return {
        "case_pack": {
            "stage": "furniture_post_stage",
            "task_instruction": PROMPT,
            "intent_contract": {"constraints": [RELATION]},
        },
        "results": [_check(anchor)],
    }


def _prepare_execution_replay(
    tmp_path,
    operation="translate",
    *,
    report_anchor="table_1",
    activity_anchor="table_1",
):
    scene = tmp_path / "scene_000"
    bank = FastMemoryStore(str(tmp_path / "bank"))
    record, _, entry, evidence, audit = _record(
        scene,
        bank,
        operation,
        save_native=True,
        report_anchor=report_anchor,
        activity_anchor=activity_anchor,
    )
    [episode] = record.placement_experience.episodes
    assert episode == PlacementEpisode.model_validate(episode.model_dump())
    annotation = {
        "ID": "120",
        "Description": PROMPT,
        "Difficulty": "hard",
        "SceneScope": "single_room",
    }
    annotation_path = tmp_path / "train.csv"
    annotation_path.write_text(
        f"ID,Description,Difficulty,SceneScope\n120,{PROMPT},hard,single_room\n",
        encoding="utf-8",
    )
    native = _native_report(report_anchor)
    activity = _ref(tmp_path, scene / "scene_expert/memory_activity.json")
    report = _ref(tmp_path, scene / entry["placement_native_report"]["path"])
    assert report["sha256"] == entry["placement_native_report"]["sha256"]
    assert json.loads((tmp_path / report["path"]).read_bytes()) == native
    trace = _save(
        tmp_path,
        "traces/trace_000000.json",
        {
            "scene_id": "scene_000",
            "experiment_signature": evidence["experiment_signature"],
            **{key: evidence[key] for key in ("trace_id", "prompt", "config_hash")},
        },
    )
    source = {
        "task_id": record.source_task_id,
        "run_id": record.source_run_id,
        "namespace": "fixture-train",
        "family": "train-family",
        "raw_row_sha256": evidence_hash(annotation),
    }
    selection = selection_from_record(record, rank=1, memory_dir=tmp_path / "bank")
    sources = {
        "schema_version": "sceneexpert.replay_train_sources.v2",
        "reviewer": "test",
        "sources": [
            source
            | {
                "case_id": "120",
                "split": "train",
                "trace_id": evidence["trace_id"],
                "annotation_csv": _ref(tmp_path, annotation_path),
                "memory_activity": activity,
                "native_trace": trace,
                "native_relation_reports": [report],
            }
        ],
        "records": [
            {
                "key": ["success", record.case_id],
                "content_hash": selection.content_hash,
                "sources": [source],
                "witnesses": [
                    {
                        "episode_id": episode.episode_id,
                        "native_check_sha256": state_hash(episode.native_checks[0]),
                        **(
                            {"source_execution_sha256": execution_identity(episode)}
                            if episode.source_execution
                            else {}
                        ),
                        "source": source,
                    }
                ],
            }
        ],
    }
    context = RELATION | {"constraint_id": "target"}
    inputs = {
        "task_spec": SceneTaskSpec(room_type=record.room_type, style="").model_dump(),
        "relation_context": {"stage": "furniture", "hard_constraints": [context]},
        "observation": {
            "objects": [
                {"object_id": "target-chair", "category": "chair", "immutable": False},
                {"object_id": "target-table", "category": "table", "immutable": False},
            ]
        },
        "recall": MemoryPack(success_case_ids=[record.case_id]).model_dump(),
        "source_authorization": sources,
    }
    if operation == "create":
        inputs["observation"]["objects"].pop(0)
        inputs["task_spec"]["required_large_objects"] = ["chair"]
        inputs["relation_context"]["hard_constraints"].append(
            {
                "constraint_id": "one-chair",
                "relation": "required_count",
                "source": "explicit_prompt",
                "subjects": {"category": "chair", "count": 1, "quantifier": "exactly"},
            }
        )
    inputs["source_roster"] = {
        "task_source": {
            "namespace": source["namespace"],
            "original_csv": _ref(tmp_path, annotation_path),
        },
        "tasks": [
            {
                "dataset_task_id": annotation["ID"],
                "raw_row_sha256": evidence_hash(annotation),
                "task_family": source["family"],
                "split": "train",
                "prompt": PROMPT,
            }
        ],
    }
    frozen = {
        "schema_version": "sceneexpert.frozen_decision_replay.v1",
        "review_family": "new-family",
        "memory_dir": "bank",
        "random_draws": 2,
        "random_seed": 5,
        "match_tolerance_chars": 1,
        "budget": {"max_total_records": 1},
        "memory_sha256": {
            name: _ref(tmp_path, tmp_path / "bank" / name)["sha256"]
            for name in (
                "manifest.json",
                "events.jsonl",
                "success_cases.jsonl",
                "failure_cases.jsonl",
                "skills.jsonl",
            )
        },
        **{key: _save(tmp_path, f"{key}.json", value) for key, value in inputs.items()},
    }
    _save(tmp_path, "replay.json", frozen)
    return frozen, sources, source, entry, episode, audit, inputs, report


def test_replay_recomputes_the_signed_execution_and_original_native_check(tmp_path):
    frozen, sources, source, entry, episode, audit, inputs, report = (
        _prepare_execution_replay(tmp_path)
    )
    result = replay_decision(tmp_path, tmp_path / "replay.json")
    [selected] = result["arms"]["coverage_exact"]["records"]
    assert selected["covers"] == ["target"]
    assert selected["certificates"][0]["source"] == source
    assert selected["certificates"][0]["source_subject_id"] == "chair_1"
    assert selected["certificates"][0]["source_execution_sha256"] == execution_identity(
        episode
    )
    inputs["observation"]["objects"][0]["immutable"] = True
    frozen["observation"] = _save(tmp_path, "observation.json", inputs["observation"])
    _save(tmp_path, "replay.json", frozen)
    assert (
        replay_decision(tmp_path, tmp_path / "replay.json")["arms"]["coverage_exact"][
            "objective"
        ]
        == 0
    )
    inputs["observation"]["objects"][0]["immutable"] = False
    frozen["observation"] = _save(tmp_path, "observation.json", inputs["observation"])
    _save(tmp_path, "replay.json", frozen)
    original = audit.read_bytes()
    trace_data = json.loads(original)
    trace_data["agent_trace"]["tool_results"][0]["output"] = '{"success":false}'
    write(audit, trace_data)
    with pytest.raises(ValueError, match="recomputed execution original"):
        replay_decision(tmp_path, tmp_path / "replay.json")
    audit.write_bytes(original)
    sources["sources"][0]["native_relation_reports"] = [
        _save(
            tmp_path,
            report["path"],
            {
                "case_pack": {
                    "stage": "furniture",
                    "original_task_instruction": PROMPT,
                },
                "results": [_check() | {"label": "fail"}],
            },
        )
    ]
    frozen["source_authorization"] = _save(
        tmp_path, "source_authorization.json", sources
    )
    _save(tmp_path, "replay.json", frozen)
    with pytest.raises(ValueError, match="recomputed execution original"):
        replay_decision(tmp_path, tmp_path / "replay.json")


def test_source_scan_counts_the_native_capture_container_and_exact_canonical_check():
    activity = {
        "stages": {
            "furniture": {
                "placement_episodes": {
                    "episodes": [{"episode_id": "positive"}],
                    "warnings": [],
                }
            },
            "floor_plan": {
                "placement_episodes": {"disabled": True, "episodes": [], "warnings": []}
            },
            "manipuland": {"placement_episodes": {"episodes": [], "warnings": []}},
        }
    }
    rows = {row["stage"]: row for row in capture_inventory(activity)}
    assert rows["furniture"]["episodes"] == 1
    assert rows["floor_plan"]["status"] == "disabled"
    assert rows["manipuland"]["status"] == "empty"
    assert rows["ceiling_mounted"]["episodes"] is None
    report = report_relations(
        {
            "case_pack": {
                "stage": "furniture",
                "intent_contract": {"constraints": [RELATION]},
            },
            "results": [
                _check(),
                _check() | {"check_id": "intent_execution__aggregate"},
            ],
        }
    )
    assert report["core_pass_checks_with_endpoints"] == 1
    assert [pair["anchor_id"] for pair in report["selected_passing_pairs"]] == [
        "table_1"
    ]


@pytest.mark.parametrize("operation", ["create", "translate"])
def test_complete_native_execution_survives_checkpoint_restore(tmp_path, operation):
    frozen, sources, source, entry, *_ = _prepare_execution_replay(tmp_path, operation)
    checkpoint = (
        Path(entry["scene_state_path"])
        / "scene_states/scene_after_furniture/scene_state.json"
    )
    original = checkpoint.read_bytes()
    replay = tmp_path / "replay.json"
    arm = replay_decision(tmp_path, replay)["arms"]["coverage_exact"]
    assert arm["objective"] == 1
    assert arm["records"][0]["certificates"][0]["action"] == operation
    changed = json.loads(original)
    changed["objects"]["chair_1"]["transform"]["translation"][0] += 1
    write(checkpoint, changed)
    with pytest.raises(ValueError, match="on-disk furniture checkpoint"):
        replay_decision(tmp_path, replay)
    retained = (
        Path(entry["scene_state_path"]).parent / entry["placement_checkpoint"]["path"]
    )
    retained.unlink()
    # The missing retained copy cannot mask altered bytes at the original.
    with pytest.raises(ValueError, match="on-disk furniture checkpoint"):
        replay_decision(tmp_path, replay)
    checkpoint.write_bytes(original)
    with pytest.raises(FileNotFoundError):
        replay_decision(tmp_path, replay)
    retained.write_bytes(original)
    checkpoint.unlink()
    with pytest.raises(FileNotFoundError):
        replay_decision(tmp_path, replay)
    checkpoint.write_bytes(original)
    assert replay_decision(tmp_path, replay)["arms"]["coverage_exact"] == arm


@pytest.mark.parametrize(
    "damage",
    ["missing", "inferred", "faces", "conflict", "validation", "family", "no_roster"],
)
def test_replay_rejects_single_changed_native_input(tmp_path, damage):
    frozen, sources, source, entry, _, _, inputs, report = _prepare_execution_replay(
        tmp_path
    )
    path = tmp_path / "replay.json"
    assert replay_decision(tmp_path, path)["arms"]["coverage_exact"]["objective"] == 1
    reason = "recomputed execution original"
    if damage in {"validation", "family"}:
        roster = inputs["source_roster"]
        field, value = (
            ("split", "validation")
            if damage == "validation"
            else ("task_family", "new-family")
        )
        roster["tasks"][0][field] = value
        frozen["source_roster"] = _save(tmp_path, "source_roster.json", roster)
        reason = "independent frozen TRAIN roster"
    elif damage == "no_roster":
        del frozen["source_roster"]
        reason = "independent frozen source roster"
    else:
        source_row = sources["sources"][0]
        native = json.loads((tmp_path / report["path"]).read_bytes())
        canonical = native["case_pack"]["intent_contract"]["constraints"]
        if damage == "missing":
            canonical.clear()
        elif damage == "inferred":
            canonical[0]["source"] = "model_inferred"
        elif damage == "faces":
            canonical[0]["relation"] = "faces"
        else:
            fail = _check() | {
                "label": "fail",
                "contract_state": "failed",
                "check_id": "other-core-fail",
            }
            fail["diagnostics"]["target_evaluations"][0]["label"] = "fail"
            native["results"].append(fail)
        activity_ref = source_row["memory_activity"]
        activity = json.loads((tmp_path / activity_ref["path"]).read_bytes())
        attempt = activity["stages"]["furniture"]
        old = attempt["placement_native_report"]
        scene = (tmp_path / activity_ref["path"]).parent.parent
        logger = object.__new__(MemoryActivityLogger)
        logger._output_dir = scene / "scene_expert"
        new = logger._save_placement_report(entry["post_scene_state"], native)
        assert old != new
        attempt["placement_native_report"] = new
        attempt["placement_checkpoint"]["report_sha256"] = new["sha256"]
        source_row["native_relation_reports"] = [_ref(tmp_path, scene / new["path"])]
        source_row["memory_activity"] = _save(tmp_path, activity_ref["path"], activity)
        frozen["source_authorization"] = _save(
            tmp_path, "source_authorization.json", sources
        )
    _save(tmp_path, "replay.json", frozen)
    with pytest.raises(ValueError, match=reason):
        replay_decision(tmp_path, path)


@pytest.mark.parametrize(
    "report_anchor,activity_anchor,expected",
    [
        ("table_1", "table_1", 1),
        ("table_1", "table_2", 0),
        ("table_2", "table_2", 1),
        ("table_1", "table_2", 0),
    ],
    ids=[
        "fixed-report-agrees",
        "fixed-report-stale",
        "fixed-writer-agrees",
        "fixed-writer-disagrees",
    ],
)
def test_native_instance_through_writer_and_strict_replay(
    tmp_path, report_anchor, activity_anchor, expected
):
    frozen, _, _, entry, episode, _, _, report = _prepare_execution_replay(
        tmp_path, report_anchor=report_anchor, activity_anchor=activity_anchor
    )
    raw = json.loads((tmp_path / report["path"]).read_bytes())["results"][0]
    assert raw["selected_related_objects"] == [report_anchor]
    summary = entry["verify_report"]["hard_check_report"]["constraint_evidence"][0]
    assert summary["result_hash"] == evidence_hash(raw)
    assert summary["observations"]["selected_related_objects"] == [activity_anchor]
    assert episode.anchor["object_id"] == activity_anchor
    assert bool(episode.source_execution) == bool(expected)
    target = dict(
        family="new-family",
        stage="furniture",
        raw_row_sha256="f" * 64,
        prompt_sha256="a" * 64,
    )
    frozen.update(schema_version="sceneexpert.frozen_decision_replay.v2", target=target)
    path = tmp_path / "replay.json"
    _save(tmp_path, "replay.json", frozen)
    arm = replay_decision(tmp_path, path, target=target)["arms"]["coverage_exact"]
    certs = [c for r in arm["records"] for c in r["certificates"]]
    assert arm["objective"] == len(certs) == expected
    assert all(
        c["source_subject_id"] == "chair_1" and c["source_anchor_id"] == report_anchor
        for c in certs
    )
