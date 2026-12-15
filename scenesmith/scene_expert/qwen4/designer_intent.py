"""Offline furniture Designer intent, frozen independently before each SDK turn."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort

from ..choice_fork import embedded_images
from .contract import ALIAS, ARGS, BUNDLE_SHA, TEMPLATE_SHA, effort, sha


class IntentError(ValueError):
    """First differing component, without prompt, reply or tool material."""

    def __init__(self, category: str, position: int):
        self.category = category
        self.position = position
        super().__init__(f"{category} at {position}")


def _hash(value: Any) -> str:
    return sha(
        json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def _unique(items: list[tuple[str, Any]]) -> dict:
    data = dict(items)
    if len(data) != len(items):
        raise IntentError("schema", -1)
    return data


@dataclass(frozen=True)
class TurnIntent:
    """Only digests and public protocol settings survive planning."""

    model: str
    template_sha256: str
    bundle_sha256: str
    server_args_sha256: str
    settings_sha256: str
    tools_sha256: str
    messages_sha256: str
    message_hashes: tuple[str, ...]
    tool_hashes: tuple[str, ...]
    images: tuple[tuple[int, int, str, int, str], ...]


def freeze_turn(
    messages: list[dict], tools: list[dict], *, tool_choice: str | None = None
) -> TurnIntent:
    """Bind the independent Chat projection and this turn's enabled function list."""
    if (
        not messages
        or not isinstance(messages, list)
        or any(
            not isinstance(m, dict)
            or m.get("role") not in ("system", "user", "assistant", "tool")
            for m in messages
        )
    ):
        raise IntentError("history", -1)
    if not isinstance(tools, list) or not tools or tool_choice not in (None, "auto"):
        raise IntentError("schema", -1)
    seen = set()
    for i, tool in enumerate(tools):
        fn = tool.get("function") if isinstance(tool, dict) else None
        if (
            not isinstance(fn, dict)
            or tool.get("type") != "function"
            or not isinstance(fn.get("name"), str)
            or not fn["name"]
            or fn["name"] in seen
            or not isinstance(fn.get("parameters"), dict)
        ):
            raise IntentError("schema", i)
        seen.add(fn["name"])
    images = []
    for i, msg in enumerate(messages):
        try:
            for j, (_, _, ref) in enumerate(embedded_images([msg])):
                images.append((i, j, ref["sha256"], ref["size"], ref["mime"]))
        except (ValueError, AttributeError, TypeError):
            raise IntentError("encoding", i) from None
    settings = {"model": ALIAS}
    if tool_choice is not None:
        settings["tool_choice"] = tool_choice
    settings.update(
        chat_template_kwargs_from_effort(effort("furniture", "designer"), ALIAS)
    )
    return TurnIntent(
        ALIAS,
        TEMPLATE_SHA,
        BUNDLE_SHA,
        _hash(ARGS),
        _hash(settings),
        _hash(tools),
        _hash(messages),
        tuple(map(_hash, messages)),
        tuple(map(_hash, tools)),
        tuple(images),
    )


def _compare(expected: tuple[str, ...], actual: Any, category: str) -> None:
    if not isinstance(actual, list):
        raise IntentError(category, -1)
    for i, (item, known) in enumerate(zip(actual, expected)):
        if _hash(item) != known:
            raise IntentError(category, i)
    if len(actual) != len(expected):
        raise IntentError(category, min(len(actual), len(expected)))


def verify_request(intent: TurnIntent, raw: bytes) -> dict:
    """Compare actual SDK bytes with a pre-dispatch intent. Never rebuild it from raw."""
    try:
        if not isinstance(raw, bytes):
            raise IntentError("schema", -1)
        body = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
        if not isinstance(body, dict):
            raise IntentError("schema", -1)
        settings = {k: v for k, v in body.items() if k not in ("messages", "tools")}
        if _hash(settings) != intent.settings_sha256:
            raise IntentError("schema", -1)
        _compare(intent.tool_hashes, body.get("tools"), "schema")
        _compare(intent.message_hashes, body.get("messages"), "history")
        if (
            _hash(body["tools"]) != intent.tools_sha256
            or _hash(body["messages"]) != intent.messages_sha256
        ):
            raise IntentError("schema", -1)
    except IntentError:
        raise
    except (ValueError, TypeError, RecursionError):
        raise IntentError("schema", -1) from None
    return {
        **asdict(intent),
        "request_sha256": sha(raw),
        "ordered_input_sha256": _hash(body),
        "bytes": len(raw),
        "intent_sha256": _hash(asdict(intent)),
    }


def freeze_sdk_turn(
    messages: list[dict], enabled: list[Any], *, tool_choice: str | None = None
) -> TurnIntent:
    """Snapshot the Designer's already enabled SDK FunctionTools in dispatch order.

    The caller must resolve dynamic availability anew at each turn. Do not use
    request bytes, or the preceding turn's union of available tools, as input.
    """
    from agents import FunctionTool

    tools = []
    for i, tool in enumerate(enabled):
        if not isinstance(tool, FunctionTool):
            raise IntentError("schema", i)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.params_json_schema,
                    "strict": tool.strict_json_schema,
                },
            }
        )
    return freeze_turn(messages, tools, tool_choice=tool_choice)
