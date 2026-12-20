"""Offline ADD attribution using public geometry and a synthetic empty visit."""

from dataclasses import replace
import base64
import json

import pytest

from scenesmith.scene_expert.qwen4 import native_attribution as attr
from scenesmith.scene_expert.qwen4 import native_history as nh
from scenesmith.scene_expert.qwen4 import native_signal as signal
from scenesmith.scene_expert.qwen4.contract import digest, sha
from scenesmith.scene_expert.qwen4.native_replay import (
    Asset, Journal, Replay, Settings, implementation,
)

OPENING = [("wall", True), ("opening", False), ("opening", True), ("wall", True)]


def _settings() -> Settings:
    return Settings(
        implementation=implementation(), length=22.0, width=22.0,
        openings=(("south", (0.0, -11.0, 0.0), 1.4),),
        floor_tolerance=0.03, wall_tolerance=0.02, xy_std=0.03, yaw_std=1.0,
        assets=tuple(Asset(name=name, lower=(-0.3, -0.3, -0.4), upper=(0.3, 0.3, 0.4))
                     for name in ("desk", "chair", "lamp")),
    )


def _prefix(cfg: Settings) -> nh.NativeInput:
    # Only a carrier for the two read events. No tokenizer, renderer or saved visit.
    names = (*nh.CALLS, nh.ADD, *(f"dummy_{i}" for i in range(10)))
    tools = [dict(type="function", function=dict(name=n)) for n in names]
    messages = [dict(role="system", content="Offline"), dict(role="user", content="Test")]
    frames = (b"synthetic-left", b"synthetic-right")
    images = tuple(map(sha, frames))
    roster = Replay(cfg).tools._list_available_assets_impl()
    events = []
    for name, result in zip(nh.CALLS, (roster, "Synthetic observations"), strict=True):
        call = dict(id=name, type="function", function=dict(name=name, arguments="{}"))
        turn = dict(role="assistant", tool_calls=[call])
        row = dict(role="tool", tool_call_id=name, content=result)
        pair = images if name == nh.CALLS[1] else ()
        events.append(nh.ToolEvent(digest(turn), digest(row), "{}", 1, pair))
        messages.extend([turn, row])
    parts = [
        dict(type="image_url", image_url=dict(
            url="data:image/png;base64," + base64.b64encode(frame).decode()))
        for frame in frames
    ]
    messages.append(dict(role="user", content=parts))
    return nh.NativeInput(
        json.dumps(dict(messages=messages, tools=tools)).encode(),
        sha(json.dumps(tools).encode()), images,
        nh.VisitLedger(digest(messages[:2]), tuple(events)),
        Journal(settings=cfg, catalog=digest(json.loads(roster)), writes=()),
    )


def _sample(raw: str) -> attr.Sample:
    fields = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in json.loads(raw).items())
    reply = (f"</think>\n<tool_call>\n<function={nh.ADD}>\n"
             + fields + "</function>\n</tool_call><|im_end|>").encode()
    # Nonempty synthetic choice makes accidental credit observable.
    return attr.Sample("test-add", sha(reply), reply, ((0, 19, "x", 2),), (0,))


def _opening(*, rewrite: bool = False) -> signal.Action:
    cap = _prefix(_settings())
    raw = json.dumps(dict(asset_id="desk", x=0.0, y=-9.699, yaw=0))
    sample = _sample(raw)
    dispatch = raw.replace(": ", ":") if rewrite else raw
    result, step = cap.restore().invoke(sample.request, dispatch)
    payload = step.model_copy(update={"original": raw}).model_dump_json().encode()
    receipt = nh.NativeExecution(sample.draw_pin, dispatch, result, sample.request, sha(payload))
    pin = digest(attr.binding(cap, sample, receipt, payload))
    return signal.Action(cap, sample, receipt, payload, pin)


def test_verified_opening_has_no_candidates() -> None:
    """Check a real SDK success and prevent classifying the fallback as a choice."""
    action = _opening()
    report = signal.check_action(action, domain=signal.DOMAIN)
    audit = report["attribution"]
    assert json.loads(action.receipt.result)["success"] is True
    assert audit["replayed"] and audit["unchanged"] and audit["fallback"] == "opening"
    assert audit["candidates"] == () and audit["delivery_safe"] is None
    assert report["status"] == "BLOCKED" and report["trainable"] == 0


@pytest.mark.parametrize("branches", [
    OPENING[:-1],
    OPENING[:-1] + [("wall", False)],
    OPENING[:2] + OPENING[2:][::-1],
    OPENING + [("opening", True)],
    OPENING[:-1] + [("wall", 1)],
])
def test_unrecognized_opening_order(monkeypatch: pytest.MonkeyPatch, branches: list) -> None:
    """Perturb only the observed checks after the real SDK call has returned."""
    action = _opening()
    invoke = Replay.invoke

    def changed(self: Replay, call_id: str, raw: str) -> tuple:
        output = invoke(self, call_id, raw)
        assert self.checks[2:] == OPENING
        self.checks[2:] = branches
        return output

    monkeypatch.setattr(Replay, "invoke", changed)
    report = signal.check_action(action, domain=signal.DOMAIN)
    assert report["status"] == "UNKNOWN" and not report["attribution"]["candidates"]
    assert report["attribution"]["fallback"] is None


def test_rewritten_opening_is_not_the_original_action() -> None:
    """Even equivalent numbers do not excuse a change in the dispatch bytes."""
    report = signal.check_action(_opening(rewrite=True), domain=signal.DOMAIN)
    audit = report["attribution"]
    assert audit["replayed"] and audit["rewrite"] and not audit["unchanged"]
    assert audit["fallback"] is None and not audit["candidates"]
    assert report["status"] == "BLOCKED" and report["trainable"] == 0
