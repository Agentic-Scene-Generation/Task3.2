"""One invocation of the native, non-streaming Q4 furniture repair Designer.

The SDK input is untrusted at serialization. Project independent events before
the Runner or its input filter can edit them. Nothing is stored on shared agents.
"""

from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any

from .contract import ALIAS, sha
from .designer_feedback import (
    FeedbackError,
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


def initial_messages(instructions: str, events: list) -> list:
    """Project only supported native events, retaining call argument spelling."""
    if not isinstance(instructions, str) or not instructions.strip():
        raise FeedbackError("history", 0)
    messages = [dict(content=instructions, role="system")]
    for i, event in enumerate(events, 1):
        kind = event.get("type")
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
    if messages[-1]["role"] != "user":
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
        intent_sha256=_hash(sorted(row["designer_intent"].items())),
    )


class DesignerSession:
    """A single-use SDK-to-HTTP state machine, never reused across decisions."""

    def __init__(self, decision: str, instructions: str):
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

    def start(self, events: list) -> None:
        if self.state != "new":
            raise FeedbackError("history", 0)
        self.expected = initial_messages(self.instructions, deepcopy(events))
        self.seen = history_ids(self.expected)
        self.state = "ready"

    def prepare(self, tools: list, choice: str | None) -> None:
        if self.state == "tools":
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
        self.intent = freeze_sdk_turn(self.expected, tools, tool_choice=choice)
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
        return messages

    def dispatch(self, row: dict, raw: bytes) -> None:
        if self.state != "projected" or row["decision_id"] != self.decision:
            raise FeedbackError("history", self.turn)
        check_intent(self.intent, raw)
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
        self.turn += 1
        if not msg.get("tool_calls"):
            if (
                choice["finish_reason"] != "stop"
                or msg.get("role") != "assistant"
                or not isinstance(msg.get("content"), str)
                or not msg["content"].strip()
            ):
                raise FeedbackError("echo", len(self.expected))
            self.state = "done"
            return
        if (
            choice["finish_reason"] != "tool_calls"
            or msg.get("content") is not None
            or set(msg) - {"role", "content", "tool_calls", "reasoning_content"}
        ):
            raise FeedbackError("echo", len(self.expected))
        marker = msg.get("reasoning_content")
        if "reasoning_content" in msg and (
            not isinstance(marker, str) or not marker or marker != marker.strip()
        ):
            raise FeedbackError("echo", len(self.expected))
        calls = validated_batch(msg, self.enabled, self.seen, len(self.expected))
        self.calls = {cid: (name, args) for cid, name, args in calls}
        self.results = {}
        self.started = set()
        self.reply = msg
        self.echo = dict(
            role="assistant",
            tool_calls=[
                dict(id=cid, type="function", function=dict(name=name, arguments=args))
                for cid, name, args in calls
            ],
        )
        if marker is not None:
            self.echo["reasoning_content"] = marker
            self.restorable.append(len(self.expected))
        self.state = "tools"

    def wrap(self, tool: Any) -> Any:
        async def invoke(ctx: Any, arguments: str) -> str:
            cid = ctx.tool_call_id
            if (
                self.state != "tools"
                or self.calls.get(cid) != (tool.name, arguments)
                or cid in self.started
            ):
                raise FeedbackError("result", len(self.expected))
            self.started.add(cid)
            output = await tool.on_invoke_tool(ctx, arguments)
            if not isinstance(output, str):
                raise FeedbackError("result", len(self.expected) + 1)
            self.results[cid] = output
            return output

        return replace(tool, on_invoke_tool=invoke)


async def run_designer(decision: str, config: Any, kwargs: dict) -> Any:
    """Use the original Runner, native tools, session and provider for one Q4 repair."""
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
    guard = DesignerSession(decision, agent.instructions)
    client = model._client.with_options(max_retries=0)

    async def create(**options: Any) -> Any:
        options["messages"] = guard.project(options["messages"])
        return await client.chat.completions.create(**options)

    class Client:
        chat = SimpleNamespace(completions=SimpleNamespace(create=create))

        def __getattr__(self, key: str) -> Any:
            return getattr(client, key)

    class Model(OpenAIChatCompletionsModel):
        async def get_response(self, **kw: Any) -> Any:
            guard.prepare(kw["tools"], kw["model_settings"].tool_choice)
            return await super().get_response(**kw)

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
        return result
    finally:
        guard.state = "closed"
        ACTIVE.reset(token)
