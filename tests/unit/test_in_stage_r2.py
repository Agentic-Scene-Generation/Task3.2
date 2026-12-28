"""Real designer exception paths, checkpoint export and HSSD request provenance."""

import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import BadRequestError
from pydrake.all import RigidTransform

from scenesmith.agent_utils import base_stateful_agent as base
from scenesmith.agent_utils.asset_manager import (
    AssetGenerationRequest,
    _wall_retrieval_query,
)
from scenesmith.agent_utils.intra_turn_image_filter import IntraTurnImageFilter
from scenesmith.agent_utils.room import ObjectType, SceneObject, UniqueID
from scenesmith.furniture_agents.stateful_furniture_agent import (
    _repair_asset_description,
)
from tests.unit.test_intra_turn_image_filter import (
    make_config,
    make_mock_call_data,
    make_observation_output,
    make_user_message_with_image,
)
from tests.unit.test_scene_expert_stage_retry import _designer_transaction_agent


def _bad_request(message: str, code: str = "bad_request") -> BadRequestError:
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    return BadRequestError(
        message,
        response=httpx.Response(400, request=request),
        body={"error": {"code": code, "message": message}},
    )


def test_overflow_requires_http_400_and_specific_reason() -> None:
    assert base._is_context_overflow_bad_request(
        _bad_request("token budget", "context_length_exceeded")
    )
    assert not base._is_context_overflow_bad_request(_bad_request("invalid image"))
    exc = RuntimeError("context_length_exceeded")
    exc.status_code = 429
    assert not base._is_context_overflow_bad_request(exc)


@pytest.mark.parametrize(
    "operation, mutation, failure, keep",
    [
        ("initial", "add", "overflow", True),
        ("change", "move", "overflow", True),
        ("change", "move", "missing", True),
        ("change", "move", "collision", False),
        ("change", "move", "check_error", False),
        ("change", "move", "containment", False),
        ("initial", "add", "unrelated", False),
        ("change", "metadata", "overflow", False),
        ("change", "noop", "overflow", False),
        ("change", "replace", "overflow", False),
        ("change", "move", "turns", True),
    ],
)
def test_designer_transaction(monkeypatch, operation, mutation, failure, keep) -> None:
    agent = _designer_transaction_agent()
    agent.stage_working_memory = Mock()
    agent._save_designer_working_memory = Mock()
    agent.furniture_safety_controller.end_designer_call = Mock()
    agent.scene.objects = agent.scene.state["objects"]
    agent.scene.objects["existing_0"]["transform"] = {"translation": [-1, -1, 0]}
    before = agent.scene.to_state_dict()
    physics = Mock(
        return_value="No physics violations detected. All objects are properly placed."
    )
    if failure == "collision":
        physics.return_value = "Physics violations detected (1 hard issue(s))"
    if failure == "check_error":
        physics.side_effect = RuntimeError("physics unavailable")
    monkeypatch.setattr(base, "check_physics_violations", physics)
    hard = base.HardStateEvaluation(hard_valid=True)
    if failure == "containment":
        hard = base.HardStateEvaluation(False, typed_failures=[{"label": "fail"}])
    if failure == "missing":
        hard = base.HardStateEvaluation(
            False, hard_reasons=["missing required buffet: 1"]
        )
    agent._evaluate_current_furniture_hard_state.return_value = hard
    exc = _bad_request(
        "request (33187 tokens) exceeds the available context size (32768 tokens)"
    )
    if failure == "unrelated":
        exc = _bad_request("malformed payload")
    if failure == "turns":
        exc = base.MaxTurnsExceeded("designer budget")

    async def run(**kwargs):
        objects = agent.scene.objects
        if mutation == "move":
            objects["existing_0"]["transform"]["translation"] = [0, 0, 0]
        if mutation == "metadata":
            objects["existing_0"]["category"] = "changed"
        if mutation == "replace":
            del objects["existing_0"]
        if mutation in {"replace", "add"}:
            objects["new"] = {"transform": {"translation": [1, 1, 1]}}
        raise exc

    monkeypatch.setattr(base.Runner, "run", run)
    call = (
        agent._request_initial_design_impl()
        if operation == "initial"
        else agent._request_design_change_impl("move the table")
    )
    if keep:
        summary = asyncio.run(call)
        assert "HARNESS_PRESERVED_COMMITTED_MUTATION" in summary
        assert (
            "reason=max_turns" if failure == "turns" else "reason=context_overflow"
        ) in summary
        assert agent.scene.state != before and agent.scene.restore_calls == 0
        physics.assert_called_once()
    else:
        with pytest.raises(type(exc)) as error:
            asyncio.run(call)
        assert error.value is exc
        assert agent.scene.state == before and agent.scene.restore_calls == 1
    agent.furniture_safety_controller.end_designer_call.assert_called_once()


def test_change_filter_does_not_mutate_session_or_current_reference() -> None:
    items = [
        make_user_message_with_image(),
        make_observation_output(),
        make_user_message_with_image(),
        make_observation_output(),
        make_observation_output(),
    ]
    original = copy.deepcopy(items)
    filter_ = IntraTurnImageFilter(
        cfg=make_config(keep_last_n=1), strip_prior_turn_images=True
    )
    result = filter_(make_mock_call_data(items)).input
    assert items == original
    assert result[2] == items[2] and result[-1] == items[-1]
    for i in (0, 1, 3):
        assert "input_image" not in str(result[i])
    assert result[1]["call_id"] == items[1]["call_id"]


def test_filled_container_export_follows_world_poses_without_double_counting() -> None:
    leaf = {
        "asset_id": "pear",
        "name": "pear",
        "description": "green pear",
        "transform": {"translation": [4, 3, 1], "rotation_wxyz": [1, 0, 0, 0]},
        "sdf_path": "pear.sdf",
        "geometry_path": "pear.gltf",
        "bbox_min": [-0.1, -0.1, -0.1],
        "bbox_max": [0.1, 0.1, 0.1],
    }
    metadata = {
        "composite_type": "filled_container",
        "container_asset": dict(leaf, name="jar", asset_id="jar"),
        "fill_assets": [copy.deepcopy(leaf) for _ in range(3)]
        + [dict(leaf, name="apple")],
    }
    obj = SceneObject(
        UniqueID("jar_0"),
        ObjectType.MANIPULAND,
        "jar",
        "filled jar",
        RigidTransform([2, 2, 1]),
        metadata=metadata,
    )
    before = copy.deepcopy(metadata)
    data = obj.to_dict()
    assert metadata == before and "composite_members" not in metadata
    members = data["composite_members"]
    assert [m["object_id"] for m in members] == [f"jar_0__member_{i}" for i in range(5)]
    assert all(m["coordinate_frame"] == "world" for m in members)
    assert [m["name"] for m in members] == ["jar", "pear", "pear", "pear", "apple"]
    assert all(members[1][k] == v for k, v in leaf.items())
    assert SceneObject.from_dict(data).to_dict() == data
    metadata["fill_assets"][0]["transform"]["translation"][2] = 2
    assert members[1]["transform"]["translation"][2] == 1
    assert obj.to_dict()["composite_members"][1]["transform"]["translation"][2] == 2
    obj.metadata = {"composite_type": "stack", "member_assets": [leaf]}
    assert "composite_members" not in obj.to_dict()


@pytest.mark.parametrize(
    "prompt,category,expected",
    [
        (
            "A long mahogany rectangular table rests at the center.",
            "dining_table",
            "long mahogany rectangular table",
        ),
        (
            "A wooden side table and a long oak dining table.",
            "table",
            "long oak dining table",
        ),
        (
            "A low platform bed with a charcoal gray duvet rests here.",
            "bed",
            "low platform bed with a charcoal gray duvet",
        ),
        ("A wooden side table. On the table, a mug.", "dining_table", "fallback"),
        ("A table lamp and a side table.", "table", "fallback"),
        ("Without a large bed.", "bed", "fallback"),
    ],
)
def test_repair_phrase(prompt, category, expected) -> None:
    assert _repair_asset_description(prompt, category, "fallback") == expected


def test_asset_description_alignment() -> None:
    request = AssetGenerationRequest(
        ["compact bed", "gold-framed painting"],
        ["bed", "painting"],
        ObjectType.FURNITURE,
        [[1, 1, 1], [2, 2, 2]],
    )
    assert request.requested_description(1) == "gold-framed painting"
    request.requested_descriptions = ["bed with charcoal gray duvet", "gold frame"]
    assert request.requested_description(0) == "bed with charcoal gray duvet"
    assert request.requested_description(1) == "gold frame"
    request.requested_descriptions.pop()
    with pytest.raises(ValueError):
        request.requested_description(0)


def test_wall_query_requires_same_frame_and_subject() -> None:
    request = (
        "large classical oil painting in ornate gold frame approximately 1.2m wide"
    )
    assert _wall_retrieval_query(request, "A gold-framed painting.") == (
        "large classical oil ornate gold-framed painting approximately 1.2m wide"
    )
    for prompt in (
        "A gold-framed mirror.",
        "A silver-framed painting.",
        "A painting.\n\n[REPAIR INSTRUCTION] gold-framed painting",
    ):
        assert _wall_retrieval_query(request, prompt) == request
    assert _wall_retrieval_query("painting", "A gold-framed painting.") == "painting"
