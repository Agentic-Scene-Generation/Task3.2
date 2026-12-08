"""Offline controls for the December release review. Model choices are test fixtures."""

from copy import deepcopy
import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from scenesmith.scene_expert.group_census import SOURCE, official_rows, row_sha256
from scenesmith.scene_expert.joint_release import audit_split_rows
from scenesmith.scene_expert.research_endpoint import research_view


def test_executor_only_source_free_preflight_still_requires_calibration(tmp_path):
    from scenesmith.scene_expert import group_trial as trial
    from scenesmith.scene_expert.group_census import census
    from scenesmith.scene_expert.joint_decision import SOURCES

    def frozen(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return trial.reference(tmp_path, path)

    csv = tmp_path / SOURCE
    csv.parent.mkdir(parents=True)
    csv.write_bytes(SOURCE.read_bytes())
    row = next(r for r in census(csv)["candidates"] if r["task_id"] == "411")
    task = dict(
        namespace=row["namespace"],
        task_id="411",
        prompt=row["description"],
        raw_row_sha256=row["raw_row_sha256"],
        family="cpu-fixture",
        split="development",
        exposure="development",
    )
    rule = dict(
        constraint_id="ring",
        relation="surround",
        stage="furniture",
        source="explicit_prompt",
        strength="hard",
        evidence_span="six triangular stools surrounding it",
        subjects={"category": "stool", "count": 6},
        targets={"category": "puzzle_table"},
    )
    refs = []
    for name in sorted(trial.CODE | SOURCES):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((Path.cwd() / name).read_bytes())
        refs.append(trial.reference(tmp_path, path))
    for arms, expected in [
        (trial.EXECUTOR_PAIR, "calibration slices"),
        (["verified", "resample"], "two independent positive"),
    ]:
        cohort = frozen(
            "roster.json",
            dict(
                tasks=[task], assignments={"pair": ["decision", task["family"], arms]}
            ),
        )
        bank = frozen(
            "bank.json",
            dict(schema_version="sceneexpert.group_bank.v1", cohort=cohort, entries=[]),
        )
        plan = dict(
            schema_version=trial.SCHEMA,
            kind="decision",
            pair_id="pair",
            arm_order=arms,
            cohort=cohort,
            task=task,
            bank=bank,
            source_files=refs,
            calibration=frozen("calibration.json", {"slices": []}),
            endpoint="http://127.0.0.1:8100/v1",
            backbone={
                "base_model_alias": trial.EXPECTED_MODEL,
                "base_model_sha256": "2" * 64,
            },
            spec=dict(
                rule=trial.RULE,
                constraint_id="ring",
                constraint=rule,
                protected_checks=["aisle"],
                official_group=row["groups"][0]["original"],
            ),
            budget=dict(
                tokens=256,
                model_calls=16,
                tool_calls=32,
                wall_seconds=60,
                resample_slots=4,
                hint_chars=200,
                required_free_bytes=1,
                seeds=[1, 2, 3, 4],
                model_context_tokens=32,
            ),
        )
        if arms == trial.EXECUTOR_PAIR:
            plan["joint_action_policy"] = dict(tool_calls=7, seconds=40, recall={})
        with pytest.raises(ValueError, match=expected):
            trial.preflight(tmp_path, plan, live=False)


def test_whole_cohort_and_missing_training_identity(tmp_path):
    targets = [
        dict(
            namespace="sceneeval500",
            case_id=str(i),
            family=f"held-{i}",
            prompt_sha256=str(i) * 64,
            raw_row_sha256=str(i + 1) * 64,
        )
        for i in (1, 2)
    ]
    path = tmp_path / "train.jsonl"
    official = {"4": {"ID": "4", "Description": "Source prompt"}}
    source = dict(
        namespace="sceneeval500",
        dataset_task_id=4,
        family="new",
        task_id="native",
        raw_row_sha256=row_sha256(official["4"]),
        split="train",
    )

    def check(changes):
        binding = dict(source, **changes)
        row = dict(
            task_id=binding["task_id"],
            leakage_group=binding["family"],
            provenance=dict(roster_binding=binding),
        )
        path.write_text(json.dumps(row))
        return audit_split_rows(path, "train", targets, official_rows=official)

    assert check({}) == 1
    for patch in (
        dict(family="Held-2"),
        dict(dataset_task_id=2),
        dict(raw_row_sha256="3" * 64),
        dict(task_id="task_" + "2" * 16),
        dict(namespace=""),
    ):
        with pytest.raises(ValueError, match="train row 1"):
            check(patch)
    targets[1]["prompt_sha256"] = hashlib.sha256(b"Source prompt").hexdigest()
    with pytest.raises(ValueError, match="overlaps evaluation family held-2"):
        check({})


@pytest.mark.parametrize("identifier,count", [("407", 1), ("477", 4)])
def test_official_clauses_survive_whitespace(identifier, count):
    row = next(r for r in official_rows(SOURCE) if r["ID"] == identifier)
    report = dict(
        stage="furniture",
        results=[],
        case_pack=dict(
            original_task_instruction=row["Description"],
            checks=[],
            scene_geometry={"objects": []},
        ),
    )
    first = research_view(report)
    report["case_pack"]["original_task_instruction"] = (
        "  " + "  ".join(row["Description"].split()) + "\n"
    )
    other = research_view(report)
    assert first["reviewed_row"] == other["reviewed_row"]
    assert first["rows"] == other["rows"] and len(first["rows"]) == count
    assert first["observed_prompt_sha256"] != other["observed_prompt_sha256"]


@pytest.mark.parametrize(
    "arm,action,hit",
    [
        ("joint_off", "keep", False),
        ("native", "native_repair", False),
        ("verified", "rigid_front_clearance.v1", True),
        ("verified", "rigid_front_clearance.v1", False),
    ],
)
def test_assigned_furniture_tools_with_exposed_snapshot(
    tmp_path, monkeypatch, arm, action, hit
):
    root = Path.cwd()
    if not (
        root / "outputs/slow_memory/qwen38_design_pairs_091_count_conservation"
    ).is_dir():
        pytest.skip("requires the exposed native 407 archive")
    from agents.tool_context import ToolContext
    from omegaconf import OmegaConf
    from scenesmith.agent_utils.room import RoomScene
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.scene_expert.joint_decision import trial_environment, slot_action
    from scenesmith.scene_expert.joint_replay import exposed_plan
    from scenesmith.scene_expert.slow_memory.paired import read_json
    from scenesmith.scene_expert.group_capture import reference

    plan = exposed_plan(root)
    task = plan["task"]
    snap = read_json(root / plan["snapshot"]["path"])
    raw = root / plan["state"]["path"]
    scene = RoomScene(
        room_geometry=None,
        scene_dir=raw.parent / "raw_scene" / snap["room_relative"],
        room_id=snap["room_id"],
        room_type=snap["room_id"],
    )
    scene.restore_from_state_dict(deepcopy(read_json(raw)))
    prompt = snap["scene_attributes"]["scene_expert_original_description"]
    scene.scene_expert_original_description = prompt
    policy = dict(seconds=600, tool_calls=7, recall={})
    assigned_checks = []
    if arm == "verified":

        def frozen(name, data):
            path = tmp_path / name
            path.write_text(json.dumps(data))
            return reference(tmp_path, path)

        recipient = dict(
            task,
            task_id=str(task["id"]),
            family="fixture-recipient",
            raw_row_sha256=task["row_sha256"],
        )
        source = dict(
            family="fixture-source", task_id="123", namespace="fixture", split="train"
        )
        entry = dict(
            task=source, window={"sha256": "b" * 64}, independent_review="CPU fixture"
        )
        index = frozen(
            "index.json",
            dict(
                schema_version="sceneexpert.joint_experience_index.v1",
                cohort=frozen("roster.json", {"tasks": [recipient, source]}),
                entries=[entry] if hit else [],
            ),
        )
        policy["recall"] = dict(bank=index, source_families=[source["family"]])
        # Exercise real ranking and delivery. Only source execution provenance is simulated.
        monkeypatch.setattr(
            "scenesmith.scene_expert.joint_memory.verified_operation",
            lambda *_: {"operation": "rigid_front_clearance.v1"},
        )
        if not hit:
            assigned_checks = ["unobserved-assigned-check"]
    monkeypatch.setenv(
        "SCENEEXPERT_JOINT_DECISION",
        trial_environment(
            tmp_path,
            tmp_path,
            dict(
                joint_action_policy=policy,
                spec={"protected_checks": assigned_checks},
                task=dict(
                    task,
                    prompt=prompt,
                    task_id=task["id"],
                    raw_row_sha256=task["row_sha256"],
                ),
            ),
            arm,
        ),
    )
    registry = FurnitureTools(scene, None, OmegaConf.create(snap["cfg"])).tools
    trace = dict(tool_calls=[], tool_results=[])
    wire, messages = [], []

    def invoke(name, args):
        cid = "fixture" + str(len(wire))
        fn = dict(name=name, arguments=json.dumps(args))
        call = dict(id=cid, type="function", function=fn)
        wire.append(
            dict(
                request=dict(messages=list(messages)),
                response=dict(choices=[dict(message=dict(tool_calls=[call]))]),
            )
        )
        ctx = ToolContext(
            context=None,
            tool_name=name,
            tool_call_id=cid,
            tool_arguments=fn["arguments"],
        )
        answer = asyncio.run(registry[name].on_invoke_tool(ctx, fn["arguments"]))
        trace["tool_calls"].append(call)
        trace["tool_results"].append(dict(tool_call_id=cid, output=answer))
        messages.append(dict(role="tool", tool_call_id=cid, content=answer))
        return json.loads(answer)

    offer = invoke("inspect_joint_repair", {})
    assert bool(offer["hint"]) == hit
    assert ("rigid_front_clearance.v1" in offer["options"]) == (arm != "native")
    reply = invoke(
        "choose_joint_repair", dict(decision_id=offer["decision_id"], action=action)
    )
    expected = (
        "assigned_protection_unverified:unobserved-assigned-check"
        if assigned_checks
        else action
    )
    assert reply["outcome"] == ("protected_improvement" if hit else expected)
    if arm == "verified":
        record = read_json(next((tmp_path / "joint_decisions").glob("*/offer.json")))
        assert record["memory"]["reason"] == (
            "verified" if hit else "no_eligible_experience"
        )
        if hit:
            assert record["memory"]["source_family"] == "fixture-source"
            assert offer["options"][0] == action
    (tmp_path / "http_bodies.json").write_text(json.dumps(wire))
    assert slot_action(tmp_path, trace) == (
        (7, True, True) if hit else (0, False, False)
    )
    sdk = deepcopy(trace)
    for call in sdk["tool_calls"]:
        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    assert slot_action(tmp_path, sdk) == slot_action(tmp_path, trace)
    for mutation in ("id", "action", "array", "menu"):
        corrupted = deepcopy(sdk)
        call = corrupted["tool_calls"][-1]
        if mutation == "id":
            call["id"] = "different"
        elif mutation == "action":
            call["function"]["arguments"]["action"] = "substituted"
        elif mutation == "array":
            call["function"]["arguments"] = []
        else:
            corrupted["tool_results"][0]["output"] = "{}"
        with pytest.raises(ValueError):
            slot_action(tmp_path, corrupted)
    if hit:
        wire[-1]["request"]["messages"] = []
        (tmp_path / "http_bodies.json").write_text(json.dumps(wire))
        with pytest.raises(ValueError, match="did not receive"):
            slot_action(tmp_path, trace)
