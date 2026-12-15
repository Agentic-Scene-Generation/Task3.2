"""Repair call ownership and version fences under contended SDK callbacks."""

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from scenesmith.scene_expert.qwen4.designer_session import (
    DesignerSession,
    FeedbackError,
    vision,
)

MOVE = "move_furniture_tool"


@dataclass
class Tool:
    name: str
    on_invoke_tool: object


def prepared(scene, *, initial=False, image=True):
    g = DesignerSession("decision", "fixture", initial=initial)
    g.resume(None, scene)
    if image:
        g.live = "obs"
        g.epoch = g.writes.epoch
        g.observations[g.live] = dict(scene_sha256=vision.version(scene))
    g.state, g.rid, g.enabled = "sent", "rid", {MOVE, "read"}
    return g


def batch(g, *names):
    calls = [
        dict(type="function", id=f"id{i}", function=dict(name=n, arguments="{}"))
        for i, n in enumerate(names)
    ]
    msg = dict(role="assistant", content=None, tool_calls=calls)
    g.receive(
        "rid",
        json.dumps(
            dict(choices=[dict(message=msg, finish_reason="tool_calls")])
        ).encode(),
    )


def test_callback_fence():
    state = ["original"]
    s = SimpleNamespace(objects={}, content_hash=lambda: state[-1])
    batch(prepared(s, initial=True, image=False), MOVE, MOVE)
    for guard, names in (
        (prepared(s, image=False), [MOVE]),
        (prepared(s), ["read", MOVE]),
        (prepared(s), [MOVE, MOVE]),
    ):
        with pytest.raises(FeedbackError):
            batch(guard, *names)
        assert guard.state == "blocked"

    async def flow():
        entered, release = asyncio.Event(), asyncio.Event()
        a, b = prepared(s), prepared(s)
        for g in (a, b):
            batch(g, MOVE)

        async def failed(ctx, args):
            entered.set()
            await release.wait()
            state.append("original")  # even a no-op may have consumed the observation
            raise RuntimeError("after edit")

        def call(g, cid="id0", args="{}"):
            return g.wrap(Tool(MOVE, failed)).on_invoke_tool(
                SimpleNamespace(tool_call_id=cid), args
            )

        for c in (call(a, "foreign"), call(a, args="{ }")):
            with pytest.raises(FeedbackError):
                await c
        first = asyncio.create_task(call(a))
        await entered.wait()
        second = asyncio.create_task(call(b))
        await asyncio.sleep(0)
        assert not second.done()
        release.set()
        with pytest.raises(RuntimeError, match="after edit"):
            await first
        assert not a.live and a.stale
        with pytest.raises(FeedbackError):
            await second
        fresh = prepared(s)
        batch(fresh, MOVE)
        state.append("other")
        with pytest.raises(FeedbackError):
            await call(fresh)
        assert state == ["original", "original", "other"]

    asyncio.run(flow())
