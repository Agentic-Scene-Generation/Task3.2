"""CPU regressions for independently committed inputs and genuine SDK result binding."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict

import pytest

from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
from scenesmith.scene_expert.qwen4.contract import ALIAS
from scenesmith.scene_expert.qwen4.designer_feedback import (
    FeedbackError,
    verify_followup,
    verify_exchange,
)
from scenesmith.scene_expert.qwen4.designer_intent import IntentError, freeze_turn
from scenesmith.scene_expert.qwen4.visit import _feedback
from scenesmith.scene_expert.slow_memory.repair_wire import (
    native_tool_results,
    _read_json,
)


def _tool():
    return dict(
        type="function",
        function=dict(
            name="check",
            parameters=dict(
                type="object",
                properties=dict(x=dict(type="integer"), y=dict(type="integer")),
            ),
        ),
    )


def _wire(msgs, tools):
    return json.dumps(
        dict(
            messages=msgs,
            model=ALIAS,
            tools=tools,
            **chat_template_kwargs_from_effort("low", ALIAS),
        )
    ).encode()


def _turn():
    prompt = [dict(role="user", content="Observe")]
    reply = dict(
        role="assistant",
        content=None,
        reasoning_content="kept",
        tool_calls=[
            dict(
                type="function",
                id=cid,
                function=dict(name="check", arguments='{"x":1,"y":2}'),
            )
            for cid in ("a", "b")
        ],
    )
    echo = deepcopy(reply)
    del echo["content"]
    values = dict(a="one", b="two")
    follow = (
        deepcopy(prompt)
        + [echo]
        + [
            dict(role="tool", content=out, tool_call_id=cid)
            for cid, out in values.items()
        ]
    )
    return prompt, reply, follow, values


def test_projection_is_read_only():
    p, r, m, v = _turn()
    before = json.dumps([p, r, m, v])
    output = verify_followup(p, r, m, v)
    assert output["calls"] == 2 and "kept" not in json.dumps(output)
    assert json.dumps([p, r, m, v]) == before
    m[1]["content"] = ""
    with pytest.raises(FeedbackError, match="echo at 1"):
        verify_followup(p, r, m, v)
    r["content"] = "visible"
    m[1]["content"] = "visible"
    verify_followup(p, r, m, v)
    del m[1]["content"]
    with pytest.raises(FeedbackError, match="echo at 1"):
        verify_followup(p, r, m, v)


@pytest.mark.parametrize(
    "change,where",
    [
        ("prefix", "history at 0"),
        ("reasoning", "echo at 1"),
        ("extra", "echo at 1"),
        ("argument_order", "echo at 1"),
        ("number", "echo at 1"),
        ("duplicate_field", "echo at 1"),
        ("index", "echo at 1"),
        ("call_order", "echo at 1"),
        ("extra_call", "echo at 1"),
        ("return_order", "result at 2"),
        ("changed_result", "result at 2"),
        ("lost", "result at 3"),
        ("extra_return", "result at 4"),
        ("absent", "result at 2"),
    ],
)
def test_first_difference(change, where):
    p, r, m, v = _turn()
    calls = m[1]["tool_calls"]
    if change == "prefix":
        m[0]["content"] = "tampered"
    if change == "reasoning":
        del m[1]["reasoning_content"]
    if change == "extra":
        m[1]["reasoning"] = "kept"
    if change == "argument_order":
        calls[0]["function"]["arguments"] = '{"y":2,"x":1}'
    if change == "number":
        calls[0]["function"]["arguments"] = '{"x":true,"y":2}'
    if change == "duplicate_field":
        for msg in (r, m[1]):
            msg["tool_calls"][0]["function"]["arguments"] = '{"x":1,"x":1}'
    if change == "index":
        calls[0]["index"] = 0
    if change == "call_order":
        calls.reverse()
    if change == "extra_call":
        calls.append(dict(calls[0], id="c"))
    if change == "return_order":
        m[2:] = reversed(m[2:])
    if change == "changed_result":
        m[2]["content"] = "ONE"
    if change == "lost":
        m.pop()
    if change == "extra_return":
        m.append(m[-1])
    if change == "absent":
        del v["a"]
    with pytest.raises(FeedbackError, match=where):
        verify_followup(p, r, m, v)


def _block():
    p, r, m, v = _turn()
    end = dict(role="assistant", content="Done")
    rows = [
        dict(prompt=p, assistant=r, actions=[dict(id=i) for i in v], decision_id="d"),
        dict(prompt=m, assistant=end, actions=[], decision_id="d"),
    ]
    tools = [_tool()]
    intents = [freeze_turn(z, tools) for z in [p, m]]
    outbound = [(asdict(t), _wire(z, tools)) for t, z in zip(intents, [p, m])]
    return rows, {("d", k): value for k, value in v.items()}, outbound


def test_live_readback_needs_independent_intent():
    rows, v, outbound = _block()
    _feedback(rows, v, outbound=outbound)
    for key, value, reason in [
        ("model", "other", "schema"),
        ("images", [(0, 0, "x", 1, "y")], "encoding"),
    ]:
        other = deepcopy(outbound)
        other[0][0][key] = value
        with pytest.raises(FeedbackError, match=reason):
            _feedback(rows, v, outbound=other)
    with pytest.raises(FeedbackError, match="schema"):
        _feedback(rows, v, outbound=[(None, raw) for _, raw in outbound])
    with pytest.raises(FeedbackError, match="history"):
        _feedback(rows + [dict(rows[-1], decision_id="other"), rows[-1]], v)


@pytest.mark.parametrize("component", ["schema", "history"])
def test_common_drift(component):
    rows, v, outbound = _block()
    mutated = []
    for intent, raw in outbound:
        data = json.loads(raw)
        if component == "history":
            data["messages"][0]["content"] = "other"
        else:
            options = data["tools"][0]["function"]["parameters"]
            options["properties"] = dict(reversed(options["properties"].items()))
        mutated.append((intent, json.dumps(data).encode()))
    with pytest.raises(IntentError, match=component):
        _feedback(rows, v, outbound=mutated)


def test_duplicate_keys_or_truncated_exchange():
    with pytest.raises(ValueError, match="duplicate"):
        _read_json(b'{"tool":{"id":"x","id":"y"}}')
    p, r, _, v = _turn()
    tools = [_tool()]
    with pytest.raises(FeedbackError, match="result"):
        verify_exchange([freeze_turn(p, tools)], [_wire(p, tools)], [r], [v])


def test_sdk_source_not_the_wire_itself(tmp_path):
    rows, v, outbound = _block()

    def read():
        return native_tool_results(rows, tmp_path, "room", require_sdk=True)

    assert read() == {}
    with pytest.raises(FeedbackError, match="result"):
        _feedback(rows, read(), outbound=outbound)
    file = tmp_path / "scene/llm_payloads/d.json"
    file.parent.mkdir(parents=True)
    items = [dict(tool_call_id=k, output=out) for (_, k), out in v.items()]

    def seal():
        payload = dict(
            decision_id="d",
            stage="furniture",
            agent_role="designer",
            event="request_design_change",
            agent_trace=dict(tool_results=items),
        )
        file.write_bytes(json.dumps(payload).encode())
        index = {
            file.relative_to(tmp_path)
            .as_posix(): hashlib.sha256(file.read_bytes())
            .hexdigest()
        }
        (tmp_path / "policy_exit.json").write_bytes(
            json.dumps({"application_artifact_sha256": {"room": index}}).encode()
        )

    seal()
    assert read() == v
    _feedback(rows, read(), outbound=outbound)
    items.append(items[0])
    seal()
    with pytest.raises(FeedbackError, match="result"):
        read()
