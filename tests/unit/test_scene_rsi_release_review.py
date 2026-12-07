"""Offline controls for the December release review. Model choices are test fixtures."""

from copy import deepcopy
import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from scenesmith.scene_expert.group_census import SOURCE, official_rows
from scenesmith.scene_expert.joint_release import audit_split_rows
from scenesmith.scene_expert.research_endpoint import research_view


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
    source = dict(
        namespace="sceneeval500",
        dataset_task_id=4,
        family="new",
        task_id="native",
        raw_row_sha256="f" * 64,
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
        return audit_split_rows(path, "train", targets)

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
    "hit,action", [(False, "keep"), (True, "rigid_front_clearance.v1")]
)
def test_assigned_furniture_tools_with_exposed_snapshot(
    tmp_path, monkeypatch, hit, action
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
    from scenesmith.scene_expert.joint_decision import decision_environment, slot_action
    from scenesmith.scene_expert.joint_replay import exposed_plan
    from scenesmith.scene_expert.slow_memory.paired import read_json, digest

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
    policy = dict(seconds=600, tool_calls=7, recall={"arm": "off"})
    if hit:
        # Exercise a hit at the real consumer. The supplied index result is synthetic.
        def fixture_hit(root, spec, task, legal):
            return dict(
                reason="fixture_hit",
                order=[legal[-1], *legal[:-1]],
                text="CPU fixture hint",
            )

        monkeypatch.setattr(
            "scenesmith.scene_expert.joint_decision.retrieve", fixture_hit
        )
    monkeypatch.setenv(
        "SCENEEXPERT_JOINT_DECISION",
        decision_environment(
            root,
            tmp_path,
            digest(plan),
            policy,
            {hashlib.sha256(prompt.encode()).hexdigest(): task},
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
    reply = invoke(
        "choose_joint_repair", dict(decision_id=offer["decision_id"], action=action)
    )
    assert reply["outcome"] == ("protected_improvement" if hit else "keep")
    (tmp_path / "http_bodies.json").write_text(json.dumps(wire))
    assert slot_action(tmp_path, trace) == (
        (7, True, True) if hit else (0, False, False)
    )
    if hit:
        wire[-1]["request"]["messages"] = []
        (tmp_path / "http_bodies.json").write_text(json.dumps(wire))
        with pytest.raises(ValueError, match="did not receive"):
            slot_action(tmp_path, trace)
