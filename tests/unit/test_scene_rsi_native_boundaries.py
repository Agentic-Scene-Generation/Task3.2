"""Regression tests for the native repair and conditional-choice boundaries."""

from copy import deepcopy
import hashlib
import json

import pytest

from scenesmith.scene_expert.choice_fork import ChoiceFork, build_seal, verify_branch
from scenesmith.scene_expert.group_trial import decision_budget
from scenesmith.scene_expert.slow_memory.paired import write_json
from scenesmith.scene_expert.slow_memory.paired_restoration import (
    compare_executable_state,
)


def test_private_assets_and_rotation_are_the_only_equivalences(tmp_path):
    source, private, original = [
        tmp_path / name for name in ("archive", "private", "original")
    ]
    for path in (source, private):
        path.mkdir()
        (path / "floor.sdf").write_bytes(b"floor")
    state = {
        "room_geometry": {"sdf_path": str(original / "floor.sdf")},
        "objects": {
            "chair": {
                "transform": {"translation": [0, 0, 0], "rotation_wxyz": [1, 0, 0, 0]}
            }
        },
        "description": str(original),
    }
    snapshot = {
        "source_scene_root": str(original),
        "files": {"floor.sdf": hashlib.sha256(b"floor").hexdigest()},
    }
    actual = deepcopy(state)
    actual["room_geometry"]["sdf_path"] = str(private / "floor.sdf")
    tf = actual["objects"]["chair"]["transform"]
    tf["rotation_wxyz"][1] = 8.67e-19

    def check():
        return compare_executable_state(state, actual, snapshot, source, private)

    proof = check()
    assert len(proof["assets"]) == len(proof["rotations"]) == 1
    tf["translation"][0] = 0.01
    with pytest.raises(ValueError):
        check()
    tf["translation"][0] = 0
    actual["description"] = str(private)
    with pytest.raises(ValueError):
        check()
    actual["description"] = str(original)
    state["room_geometry"]["sdf_path"] = "floor.sdf"
    actual["room_geometry"]["sdf_path"] = "floor.sdf"
    assert check()["assets"][0]["relative"] == "floor.sdf"
    state["room_geometry"]["sdf_path"] = "../other/place.sdf"
    with pytest.raises(ValueError):
        check()
    state["room_geometry"]["sdf_path"] = "floor.sdf"
    (private / "floor.sdf").write_bytes(b"other")
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize(
    "change",
    [
        {"seeds": [1, 1, 3, 4]},
        {"seeds": []},
        {"model_context_tokens": True},
        {"model_calls": 1},
        {"model_calls": 11},
        {"tokens": 12287},
    ],
)
def test_capture_and_decision_share_opportunities(change):
    budget = dict(
        resample_slots=4,
        tokens=12288,
        model_context_tokens=1024,
        seeds=[1, 2, 3, 4],
        model_calls=12,
        tool_calls=12,
        required_free_bytes=1,
        hint_chars=50,
        wall_seconds=60,
    )
    for kind in ("checkpoint", "decision"):
        plan = dict(kind=kind, purpose="reviewed_train_choice", budget=budget)
        assert decision_budget(plan) == budget
        for wrong in ({}, None, dict(budget, **change)):
            with pytest.raises(ValueError):
                decision_budget(dict(plan, budget=wrong, decision_budget=wrong))


def test_only_inspection_is_replayed_and_changed_choosing_request_stops(tmp_path):
    menu = dict(decision_id="shared", options=["keep", "translate"])
    first_body = dict(
        messages=[{"role": "user", "content": "inspect"}], tools=["registry"], seed=1
    )
    choice_body = dict(
        first_body,
        messages=[
            *first_body["messages"],
            dict(role="tool", tool_call_id="actual-inspect", content=json.dumps(menu)),
        ],
    )
    response = dict(
        choices=[
            dict(
                message=dict(
                    tool_calls=[
                        dict(
                            id="actual-inspect",
                            function=dict(name="inspect_joint_repair", arguments="{}"),
                        )
                    ]
                )
            )
        ],
        usage=dict(total_tokens=33),
    )
    for i in range(3):
        slot = tmp_path / f"slot_{i:02}"
        seed = 10 + i
        b, c = dict(first_body, seed=seed), dict(choice_body, seed=seed)
        fork = ChoiceFork(slot)
        assert fork.reply(b) == (None if i == 0 else response)
        write_json(slot / "snapshot.json", {"state": "common"})
        write_json(
            slot / "reservation.json",
            dict(seed=seed, tokens=100, model_calls=3, tool_calls=3),
        )
        write_json(
            slot / "joint_decisions/1/offer.json",
            dict(call_id="actual-inspect", offer=menu, task="same", budget="common"),
        )
        prev = dict(request=b, response=response)
        write_json(slot / "http_bodies.json", [prev])
        if i == 2:
            with pytest.raises(ValueError):
                fork.reply(dict(c, tools=["changed"]))
            continue
        assert fork.reply(c) is None
        write_json(
            slot / "http_bodies.json",
            [prev, dict(request=c, response={"independent": seed})],
        )
        assert verify_branch(slot, {"request": c})
        assert build_seal(slot, c, prev)["remaining"]["tokens"] == 67


@pytest.mark.parametrize("objects", [[], ["desk"], ["desk", "six_chairs", "sideboard"]])
def test_post_safety_checkpoint_seals_one_real_sdk_repair_request(
    tmp_path, monkeypatch, objects
):
    agents = pytest.importorskip("agents")
    from openai import AsyncOpenAI
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from scenesmith.scene_expert import group_checkpoint as cp
    from scenesmith.scene_expert.group_capture import reference
    from scenesmith.scene_expert.slow_memory import (
        decision_pair,
        paired_runtime,
        paired_wire,
    )
    from scenesmith.scene_expert.slow_memory.paired import (
        EXPECTED_MODEL,
        digest,
        read_json,
    )
    from agents.models.openai_provider import OpenAIProvider
    import asyncio

    out, room = tmp_path / "capture", tmp_path / "house/room_0"
    room.mkdir(parents=True)
    (room / "floor.sdf").write_bytes(b"fixture")
    budget = dict(
        tokens=4096,
        model_context_tokens=1024,
        seeds=[1, 2, 3, 4],
        model_calls=8,
        tool_calls=12,
        resample_slots=4,
        wall_seconds=60,
        hint_chars=100,
        required_free_bytes=100,
    )
    plan = dict(
        kind="checkpoint", spec={}, checkpoint_protocol=cp.POST_INITIAL, budget=budget
    )
    write_json(out / "plan.json", plan)
    write_json(
        out / "launch.json",
        {"plan_sha256": reference(tmp_path, out / "plan.json")["sha256"]},
    )
    monkeypatch.setenv("SCENEEXPERT_GROUP_OUTPUT", str(out))
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")
    monkeypatch.setattr(
        paired_runtime,
        "native_runtime_snapshot",
        lambda owner, inputs, *args: dict(input=inputs, state=objects),
    )
    monkeypatch.setattr(
        decision_pair, "workflow_owner", lambda _: NS(_designer_todos=[])
    )
    monkeypatch.setattr(cp, "save_endpoint", lambda *args: None)

    def config(**kwargs):
        client = AsyncOpenAI(
            base_url="http://127.0.0.1:1/v1",
            api_key="fixture",
            max_retries=0,
            **paired_wire.client_options(),
        )
        provider = OpenAIProvider(openai_client=client, use_responses=False)
        return agents.RunConfig(model_provider=paired_wire.wrap_pair_provider(provider))

    owner = NS(
        scene=NS(scene_dir=room),
        designer=agents.Agent(
            name="repair", model=EXPECTED_MODEL, instructions="Repair the current room."
        ),
        designer_session=None,
        _reasoning_persistence_context_for_session=lambda _: nullcontext(),
        _prepare_design_change_instruction=lambda text: text,
        _create_run_config=config,
        cfg=NS(agents=NS(designer_agent=NS(max_turns=4))),
    )
    asyncio.run(cp.capture_post_initial(owner))
    asyncio.run(cp.capture_post_initial(owner))
    directory = out / "decision_checkpoint"
    snap = read_json(directory / "snapshot.json")
    assert snap["state"] == objects and snap["decision_boundary"] == cp.POST_INITIAL
    wire = read_json(directory / "A/first_request.json")
    assert wire["messages"][-1]["content"] == cp.REPAIR_PROMPT
    meta = read_json(directory / "decision_boundary.json")
    assert meta["decision_budget_sha256"] == digest(budget)
    assert meta["wire_request_sha256"] == digest(wire)
    assert not list(out.glob("checkpoint_preparing_*"))


def test_raw_success_cannot_replace_a_missing_safety_return(tmp_path):
    from scenesmith.scene_expert.group_decision import safety_returned_grade
    from scenesmith.scene_expert.slow_memory.paired import digest

    state = {"objects": []}
    receipt = dict(raw_state_hash=digest(state), returned_state_hash=digest(state))
    raw = dict(result_state_verified=True, rescued=True, harm=False, retained_quality=True)
    actual = safety_returned_grade(tmp_path, receipt, raw, {}, {}, state, {})
    assert actual["raw_rescue"] is actual["returned_rescue"] is True
    for returned, safety in ((None, {}), (state, None)):
        grade = safety_returned_grade(tmp_path, receipt, raw, {}, {}, returned, safety)
        assert grade["raw_rescue"] is True and grade["returned_rescue"] is None
    other = {"objects": ["changed"]}
    with pytest.raises(ValueError):
        safety_returned_grade(tmp_path, receipt, raw, {}, {}, other, {})
    receipt["returned_state_hash"] = digest(other)
    grade = safety_returned_grade(tmp_path, receipt, raw, {}, {}, other, {})
    assert grade["returned_rescue"] is None and raw["result_state_verified"]


def test_choice_training_reader_uses_the_exact_ordered_inline_images(tmp_path):
    import base64
    from io import BytesIO
    from PIL import Image
    from scripts.train_sceneexpert_dpo import _read_rows
    from scenesmith.scene_expert.choice_fork import embedded_images

    parts = []
    for color in ("red", "blue"):
        buffer = BytesIO()
        Image.new("RGB", (2, 1), color).save(buffer, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        parts.append(dict(type="image_url", image_url=dict(url=uri)))
    messages = [dict(role="user", content=parts)]
    assert len({ref["sha256"] for _, _, ref in embedded_images(messages)}) == 2
    path = tmp_path / "fixture.jsonl"
    path.write_text(json.dumps(dict(endpoint="safety_returned.v1", prompt=messages,
                                    chosen=[], rejected=[], tools=[])), encoding="utf-8")
    row, = _read_rows(path, dataset_dir=tmp_path)
    assert row["prompt"][0]["content"] == [{"type": "image"}] * 2
    assert [img.getpixel((0, 0)) for img in row["images"]] == [(255,0,0),(0,0,255)]
    parts[0]["image_url"]["url"] = "https://example.invalid/mutable.png"
    with pytest.raises(ValueError):
        list(embedded_images(messages))


def test_candidate_pool_accepts_only_registered_post_initial_event():
    from scenesmith.scene_expert.slow_memory.candidate_pool import POST_INITIAL, REPAIR_EVENT, candidate_names, pool_policy
    snap = dict(candidate_pool=pool_policy(4), decision_boundary=POST_INITIAL,
                group_designer_event=REPAIR_EVENT, prefix_model_turns=0)
    assert len(candidate_names(snap)) == 4
    for wrong in (dict(decision_boundary="v_next"), dict(group_designer_event="initial"), dict(prefix_model_turns=1)):
        with pytest.raises(ValueError):
            candidate_names(dict(snap, **wrong))


def test_reviewed_train_choice_reserves_internal_and_outer_tools():
    from scenesmith.scene_expert.group_trial import decision_budget
    b = dict(tokens=1200, model_context_tokens=100, model_calls=12, tool_calls=36,
             wall_seconds=60, resample_slots=4, seeds=list(range(4)), hint_chars=1, required_free_bytes=1)
    plan = dict(kind="decision", purpose="reviewed_train_choice", budget=b, joint_action_policy=dict(tool_calls=7, seconds=30))
    assert decision_budget(plan) == b
    with pytest.raises(ValueError):
        decision_budget(dict(plan, budget=dict(b, tool_calls=35)))
