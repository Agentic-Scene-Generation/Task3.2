"""Offline first-action attribution regressions."""

import json
import pytest
from scenesmith.scene_expert.slow_memory.group_attribution import executed_first_action


def test_one_provider_response_and_one_actual_intervention():
    fn = dict(
        name="move_furniture_tool", arguments=dict(object_id="a", position=[1, 2])
    )
    item = dict(
        type="function_call",
        name=fn["name"],
        call_id="c",
        arguments=json.dumps(fn["arguments"]),
    )
    payload = dict(
        stage="furniture",
        agent_role="designer",
        event="request_initial_design",
        agent_trace=dict(
            raw_responses=[dict(output=[item])],
            tool_calls=[dict(id="c", function=fn)],
            tool_results=[
                dict(tool_call_id="c", output={"success": True, "object_id": "a"})
            ],
        ),
    )
    assert executed_first_action(payload) == (fn["name"], fn["arguments"])
    payload["agent_trace"]["raw_responses"].append(dict(output=[]))
    with pytest.raises(ValueError, match="subsequent"):
        executed_first_action(payload)
