"""One invocation of the native, non-streaming Q4 furniture Designer.

The SDK input is untrusted at serialization. Project independent events before
the Runner or its input filter can edit them. Nothing is stored on shared agents.
"""

from __future__ import annotations

import asyncio
from weakref import WeakValueDictionary
from contextvars import ContextVar
from pathlib import Path
import os
from . import observation as vision
from ..slow_memory.repair_edits import _digest
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any

from .contract import ALIAS, sha
from .designer_feedback import (
    DesignerRequestError,
    DesignerResponseError,
    DesignerStatusError,
    FeedbackError,
    VIEW,
    _hash,
    _ordered,
    check_intent,
    history_ids,
    validated_batch,
    verify_followup,
)
from .designer_intent import freeze_sdk_turn

ACTIVE: ContextVar[DesignerSession | None] = ContextVar("q4_designer", default=None)


def _content(value: Any, position: int) -> str | list:
    if isinstance(value, str):
        return value
    parts = []
    if not isinstance(value, list):
        raise FeedbackError("history", position)
    for part in value:
        if part["type"] == "input_text":
            parts.append(dict(type="text", text=part["text"]))
        elif part["type"] == "input_image" and isinstance(part.get("image_url"), str):
            parts.append(
                dict(
                    type="image_url",
                    image_url=dict(url=part["image_url"], detail=part["detail"]),
                )
            )
        else:
            raise FeedbackError("encoding", position)
    return parts


def initial_messages(
    instructions: str, events: list, *, require_user: bool = True
) -> list:
    """Project only supported native events, retaining call argument spelling."""
    if not isinstance(instructions, str) or not instructions.strip():
        raise FeedbackError("history", 0)
    messages = [dict(content=instructions, role="system")]
    marker = None
    for i, event in enumerate(events, 1):
        kind = event.get("type")
        if kind == "reasoning":
            summary = event.get("summary")
            if (
                marker is not None
                or event.get("encrypted_content")
                or event.get("content")
                or not isinstance(summary, list)
                or len(summary) != 1
                or summary[0].get("type") != "summary_text"
                or not isinstance(summary[0].get("text"), str)
                or not summary[0]["text"]
            ):
                raise FeedbackError("history", i)
            marker = summary[0]["text"]
            continue
        if kind == "function_call":
            call = dict(
                id=event["call_id"],
                type="function",
                function=dict(name=event["name"], arguments=event["arguments"]),
            )
            if messages[-1]["role"] != "assistant":
                messages.append(dict(role="assistant"))
            messages[-1].setdefault("tool_calls", []).append(call)
        elif kind == "function_call_output" and isinstance(event["output"], str):
            messages.append(
                dict(
                    role="tool", tool_call_id=event["call_id"], content=event["output"]
                )
            )
        elif kind in (None, "message") and event.get("role") in (
            "assistant",
            "user",
            "system",
        ):
            if {"reasoning", "reasoning_content"}.intersection(event):
                raise FeedbackError("history", i)
            value = event["content"]
            if event["role"] == "assistant" and isinstance(value, list):
                if len(value) != 1 or value[0]["type"] != "output_text":
                    raise FeedbackError("history", i)
                value = value[0]["text"]
            messages.append(dict(role=event["role"], content=_content(value, i)))
        else:
            # No unverified loss of reasoning summaries, references or multimodal outputs.
            raise FeedbackError("history", i)
        if marker is not None:
            if (
                messages[-1]["role"] != "assistant"
                or "reasoning_content" in messages[-1]
            ):
                raise FeedbackError("history", i)
            messages[-1]["reasoning_content"] = marker
            marker = None
    if marker is not None or (require_user and messages[-1]["role"] != "user"):
        raise FeedbackError("history", len(messages))
    return messages


def binding(
    row: dict, turn: int, previous: str | None, results: dict, projected: list
) -> dict:
    """Bind evidence to one attempt and to the immediately preceding sealed reply."""
    return dict(
        **{
            k: row[k]
            for k in (
                "plan_sha256",
                "arm",
                "job_uid",
                "worker_uid",
                "case_id",
                "decision_id",
                "request_id",
                "request_sha256",
            )
        },
        turn=turn,
        previous_response_sha256=previous,
        results_sha256=_hash(list(results.items())),
        projected=projected,
        **(
            {"context_sha256": _digest(row["designer_context"])}
            if "designer_context" in row
            else {}
        ),
        intent_sha256=_hash(sorted(row["designer_intent"].items())),
    )


class _SceneWrites:
    """Coordinate SDK tasks on one live scene, including failed/no-op edits."""

    def __init__(self, scene: Any) -> None:
        self.scene = scene
        self.lock = asyncio.Lock()
        self.epoch = 0


# Committed sessions retain the coordinator while their images can be reused.
_SCENES: WeakValueDictionary[int, _SceneWrites] = WeakValueDictionary()


class DesignerSession:
    """A single-use SDK-to-HTTP state machine, never reused across decisions."""

    def __init__(self, decision: str, instructions: str, *, initial: bool = False):
        self.initial = initial
        self.writes = _SceneWrites(None)
        self.epoch = -1
        self.decision = decision
        self.instructions = instructions
        self.expected = []
        self.seen = set()
        self.results = {}
        self.calls = {}
        self.restorable = []
        self.previous = None
        self.turn = 0
        self.state = "new"
        self.refs = []
        self.observations = {}
        self.live = None
        self.scene = None
        self.history = None
        self.session = None
        self.root = Path(os.getenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT", "."))
        self.urls = []
        self.stale = False
        self.trim_verified = False
        self.sent_view = self.view_batch = self.pending_view = None

    def resume(self, session: Any, scene: Any) -> None:
        """Restore only this session's committed history, never agent-global state."""
        self.session = session
        self.scene = scene
        self.writes = _SCENES.setdefault(id(scene), _SceneWrites(scene))
        previous, epoch = getattr(session, "_q4_view_epoch", (None, -1))
        self.epoch = epoch if previous is self.writes else -1
        saved = getattr(session, "_q4_committed", None)
        if saved:
            (
                self.history,
                self.refs,
                self.observations,
                self.live,
                self.urls,
                self.stale,
            ) = deepcopy(saved)
            if self.live and not self._current():
                self.invalidate()

    def _current(self) -> bool:
        return bool(
            self.live
            and not self.stale
            and self.scene is not None
            and self.scene is self.writes.scene
            and self.epoch == self.writes.epoch
            and vision.version(self.scene)
            == self.observations[self.live]["scene_sha256"]
        )

    def _check_write(self, size: int) -> None:
        if (
            (not self.initial and (size != 1 or not self.live))
            or self.stale
            or (self.live and not self._current())
        ):
            raise FeedbackError("history", len(self.expected))

    def invalidate(self) -> None:
        """A changed state needs another observation before further edits."""
        self.live = None
        self.urls = []
        self.stale = True

    def commit(self) -> None:
        """Retain provenance only after a complete terminal response."""
        if self.session is not None:
            self.session._q4_view_epoch = (self.writes, self.epoch)
            self.session._q4_committed = deepcopy(
                (
                    self.expected[1:] + [self.echo],
                    self.refs,
                    self.observations,
                    self.live,
                    self.urls,
                    self.stale,
                )
            )

    def inputs(self, events: list, allow_trim: bool = True) -> list:
        """Check native event history before reducing it for Chat serialization."""
        # A retained current observation must still have both images. Native
        # cross-turn masking is safe only after the raw SQLite comparison.
        live = self.live
        if (
            live
            and self.trim_verified
            and self.observations[live]["decision_id"] != self.decision
        ):
            live = None
        items = vision.normalized(
            events, self.observations, live, allow_trim=allow_trim
        )
        messages = initial_messages(self.instructions, items, require_user=False)
        if _ordered(messages) != _ordered(self.expected):
            raise FeedbackError(
                "history",
                next(
                    (
                        i
                        for i, (m, n) in enumerate(zip(messages, self.expected))
                        if _ordered(m) != _ordered(n)
                    ),
                    len(messages),
                ),
            )
        return items

    def visible(self, messages: list) -> list:
        """Keep all tool results adjacent, before the image pair and later user text."""
        self.slot = None
        if self.live:
            self.slot = vision.result_slot(
                messages, self.observations[self.live]["position"], self.live
            )
            return (
                messages[: self.slot]
                + [vision.carrier(self.urls)]
                + messages[self.slot :]
            )
        return messages

    def start(self, events: list) -> None:
        if self.state != "new":
            raise FeedbackError("history", 0)
        items = vision.normalized(
            deepcopy(events),
            self.observations,
            None if self.trim_verified else self.live,
            allow_trim=self.trim_verified,
        )
        self.expected = initial_messages(self.instructions, items)
        if self.history is not None and _ordered(self.expected[1:-1]) != _ordered(
            self.history
        ):
            raise FeedbackError("history", 0)
        self.restorable = [
            i for i, m in enumerate(self.expected) if "reasoning_content" in m
        ]
        if self.restorable and not self.refs:
            raise FeedbackError("history", self.restorable[0])
        self.seen = history_ids(self.expected)
        self.state = "ready"

    def prepare(self, tools: list, choice: str | None) -> None:
        if self.state == "tools":
            if self.view_batch is not None and (
                tuple(self.results) != tuple(self.calls) or not self._current()
            ):
                self.invalidate()
                self.state = "blocked"
                raise FeedbackError("result", len(self.expected) + 1)
            if set(self.results) != set(self.calls):
                raise FeedbackError("result", len(self.expected) + 1)
            prefix = self.expected
            self.outputs = {cid: self.results[cid] for cid in self.calls}
            next_messages = (
                prefix
                + [self.echo]
                + [
                    dict(role="tool", tool_call_id=cid, content=value)
                    for cid, value in self.outputs.items()
                ]
            )
            verify_followup(prefix, self.reply, next_messages, self.outputs)
            self.expected = next_messages
        elif self.state == "ready":
            self.outputs = {}
        else:
            raise FeedbackError("history", self.turn)
        if self.live and not self._current():
            self.invalidate()
        self.intent = freeze_sdk_turn(
            self.visible(self.expected), tools, tool_choice=choice
        )
        if len(self.intent.images) > 2:
            raise FeedbackError("encoding", self.intent.images[2][0])
        self.enabled = {t.name for t in tools}
        self.state = "prepared"

    def project(self, proposed: list) -> list:
        if self.state != "prepared" or len(proposed) != len(self.expected):
            raise FeedbackError("history", len(self.expected))
        messages = deepcopy(proposed)
        self.projected = []
        for i, (actual, known) in enumerate(zip(messages, self.expected)):
            if i in self.restorable and "reasoning_content" not in actual:
                stripped = {k: v for k, v in known.items() if k != "reasoning_content"}
                if _ordered(actual) != _ordered(stripped):
                    raise FeedbackError("echo", i)
                actual["reasoning_content"] = known["reasoning_content"]
                self.projected.append(i)
            if _ordered(actual) != _ordered(known):
                raise FeedbackError(
                    {"assistant": "echo", "tool": "result"}.get(
                        known["role"], "history"
                    ),
                    i,
                )
        self.state = "projected"
        return self.visible(messages)

    def dispatch(self, row: dict, raw: bytes) -> None:
        if self.state != "projected" or row["decision_id"] != self.decision:
            raise FeedbackError("history", self.turn)
        check_intent(self.intent, raw)
        vision.check_sources(self.root, row, self.expected, self.refs)
        if self.live and not self._current():
            raise FeedbackError("history", self.turn)
        row["designer_context"] = dict(
            sources=deepcopy(self.refs),
            slot=self.slot,
            observation=self.observations.get(self.live),
        )
        self.sent_view = self._version() if self.scene is not None else None
        self.rid = row["request_id"]
        row["designer_intent"] = asdict(self.intent)
        row["designer_binding"] = binding(
            row, self.turn, self.previous, self.outputs, self.projected
        )
        self.state = "sent"

    def receive(self, rid: str, raw: bytes) -> None:
        from ..slow_memory.repair_wire import _read_json

        if self.state != "sent" or rid != self.rid:
            raise FeedbackError("history", self.turn)
        self.state = "blocked"
        (choice,) = _read_json(raw)["choices"]
        msg = choice["message"]
        self.previous = sha(raw)
        self.refs.append(
            dict(
                position=len(self.expected),
                decision_id=self.decision,
                request_id=rid,
                turn=self.turn,
                response_sha256=self.previous,
            )
        )
        self.turn += 1
        marker = msg.get("reasoning_content")
        if "reasoning_content" in msg and (
            not isinstance(marker, str) or not marker or marker != marker.strip()
        ):
            raise FeedbackError("echo", len(self.expected))
        if not msg.get("tool_calls"):
            if (
                choice["finish_reason"] != "stop"
                or msg.get("role") != "assistant"
                or not isinstance(msg.get("content"), str)
                or not msg["content"].strip()
            ):
                raise FeedbackError("echo", len(self.expected))
            if set(msg) - {
                "role",
                "content",
                "reasoning_content",
                "tool_calls",
            } or msg.get("tool_calls") not in (None, []):
                raise FeedbackError("echo", len(self.expected))
            self.echo = vision.echo(msg)
            self.state = "done"
            return
        if choice["finish_reason"] != "tool_calls":
            raise FeedbackError("echo", len(self.expected))
        calls = validated_batch(msg, self.enabled, self.seen, len(self.expected))
        self.calls = {cid: (name, args) for cid, name, args in calls}
        self.results = {}
        self.started = set()
        self.reply = msg
        from ..group_accounting import MUTATIONS

        names = {name for _, name, _ in calls}
        # validated_batch has checked the whole read-only allowlist before any callback.
        self.view_batch = None
        if VIEW in names:
            if self.scene is None or self.sent_view != self._version():
                raise FeedbackError("history", len(self.expected))
            self.invalidate()
            self.view_batch = self.sent_view
        if names & MUTATIONS:
            self._check_write(len(calls))
        self.echo = vision.echo(msg)
        if marker is not None:
            self.restorable.append(len(self.expected))
        self.state = "tools"

    def _version(self) -> tuple[int, str]:
        return self.writes.epoch, vision.version(self.scene)

    def wrap(self, tool: Any) -> Any:
        async def invoke(ctx: Any, arguments: str) -> Any:
            cid, batch = ctx.tool_call_id, self.calls
            if self.initial and self.scene is None:
                # Stateless initial-design SDK tools have no shared scene.
                return await locked(ctx, arguments, cid)
            async with self.writes.lock:
                if batch is not self.calls or cid != ctx.tool_call_id:
                    raise FeedbackError("result", len(self.expected))
                if self.view_batch is None:
                    return await locked(ctx, arguments, cid)
                # The SDK may schedule all functions concurrently. The scene lock
                # serializes them, but does not by itself prove the issue order.
                try:
                    if (
                        self._version() != self.view_batch
                        or len(self.results) >= len(batch)
                        or tuple(batch)[len(self.results)] != cid
                    ):
                        raise FeedbackError("result", len(self.expected))
                    result = await locked(ctx, arguments, cid)
                    if self._version() != self.view_batch or self.state != "tools":
                        raise FeedbackError("history", len(self.expected))
                    if len(self.results) == len(batch):
                        key, urls, text = self.pending_view
                        self.observations[key] = vision.observation(
                            self.refs[-1], key, self.view_batch[1], urls, text
                        )
                        self.epoch = self.view_batch[0]
                        self.live, self.urls, self.stale = key, urls, False
                        self.pending_view = None
                    return result
                except BaseException:
                    self.pending_view = None
                    self.invalidate()
                    self.state = "blocked"
                    raise

        async def locked(ctx: Any, arguments: str, cid: str) -> Any:
            if (
                self.state != "tools"
                or self.calls.get(cid) != (tool.name, arguments)
                or cid in self.started
            ):
                raise FeedbackError("result", len(self.expected))
            self.started.add(cid)
            if tool.name == "observe_scene":
                self.invalidate()
                state = vision.version(self.scene)
                originals = []

                def capture(directory: Path) -> list[str]:
                    urls = vision.render_urls(directory)
                    originals.extend(urls)
                    return urls

                token = vision.CAPTURE.set(capture)
                try:
                    output = await tool.on_invoke_tool(ctx, arguments)
                finally:
                    vision.CAPTURE.reset(token)
                urls, text = vision.callback_parts(output)
                if originals != urls or not urls or state != vision.version(self.scene):
                    raise FeedbackError("encoding", len(self.expected))
                self.pending_view = (cid, urls, text)
                self.results[cid] = text
                return output
            from ..group_accounting import MUTATIONS

            if tool.name in MUTATIONS:
                self._check_write(len(self.calls))
                self.writes.epoch += 1
                try:
                    output = await tool.on_invoke_tool(ctx, arguments)
                finally:
                    if not self.initial or self.live:
                        self.invalidate()
            else:
                output = await tool.on_invoke_tool(ctx, arguments)
                if self.live and not self._current():
                    self.invalidate()
            if not isinstance(output, str) or (
                self.view_batch is not None and not output.strip()
            ):
                raise FeedbackError("result", len(self.expected) + 1)
            self.results[cid] = output
            return output

        return replace(tool, on_invoke_tool=invoke)


async def run_designer(
    decision: str,
    config: Any,
    kwargs: dict,
    scene: Any = None,
    *,
    initial: bool = False,
) -> Any:
    """Run a Q4 initial or repair turn without mutating shared agents or the SDK."""
    from agents import Runner, FunctionTool, ItemHelpers, OpenAIChatCompletionsModel

    agent = kwargs["starting_agent"]
    model = config.model_provider.get_model(config.model)
    if (
        type(model) is not OpenAIChatCompletionsModel
        or model.model != ALIAS
        or agent.handoffs
        or agent.mcp_servers
        or config.session_input_callback is not None
        or not all(isinstance(t, FunctionTool) for t in agent.tools)
    ):
        raise FeedbackError("schema", -1)
    guard = DesignerSession(decision, agent.instructions, initial=initial)
    guard.resume(kwargs.get("session"), scene)
    if guard.history is not None and hasattr(guard.session, "wrapped_session"):
        # Validate even the rows that are about to be masked by TurnTrimmingSession.
        original = await guard.session.wrapped_session.get_items()
        guard.expected = [
            dict(content=guard.instructions, role="system")
        ] + guard.history
        guard.inputs(original, allow_trim=False)
        guard.trim_verified = True
    client = model._client.with_options(max_retries=0)

    async def create(**options: Any) -> Any:
        from openai import APIConnectionError

        options["messages"] = guard.project(options["messages"])

        try:
            return await client.chat.completions.create(**options)
        except APIConnectionError as exc:
            # HTTPX hooks run inside the SDK's connection-error boundary.
            # Preserve unrelated transport exceptions and never retry here.
            cause = exc.__cause__
            if isinstance(
                cause, (DesignerRequestError, DesignerResponseError, DesignerStatusError)
            ):
                raise type(cause)(cause.category, cause.position) from exc
            raise

    class Client:
        chat = SimpleNamespace(completions=SimpleNamespace(create=create))

        def __getattr__(self, key: str) -> Any:
            return getattr(client, key)

    class Model(OpenAIChatCompletionsModel):
        async def get_response(self, **kw: Any) -> Any:
            guard.prepare(kw["tools"], kw["model_settings"].tool_choice)
            kw["input"] = guard.inputs(kw["input"])
            response = await super().get_response(**kw)
            events = [
                o.model_dump(mode="json", exclude_none=True) for o in response.output
            ]
            actual = initial_messages(guard.instructions, events, require_user=False)[
                1:
            ]
            if _ordered(actual) != _ordered([guard.echo]):
                raise FeedbackError("echo", len(guard.expected))
            return response

    own = Model(ALIAS, Client())
    events = ItemHelpers.input_to_new_input_list(deepcopy(kwargs["input"]))
    if kwargs.get("session") is None:
        guard.start(events)
    else:

        def merge(history: list, new: list) -> list:
            if _ordered(new) != _ordered(events):
                raise FeedbackError("history", len(history))
            guard.start(history + events)
            return history + new

        config = replace(config, session_input_callback=merge)
    kwargs["starting_agent"] = agent.clone(tools=[guard.wrap(t) for t in agent.tools])
    token = ACTIVE.set(guard)
    try:
        result = await Runner.run(run_config=replace(config, model=own), **kwargs)
        if guard.state != "done":
            raise FeedbackError("history", guard.turn)
        guard.commit()
        return result
    finally:
        guard.state = "closed"
        ACTIVE.reset(token)
