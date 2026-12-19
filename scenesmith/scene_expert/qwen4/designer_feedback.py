"""Verify the transition from an original Designer reply to the next SDK turn.

A receipt covers one transition only. Ordered request identity is independently
bound by the pre-dispatch Worker intent. No reconstruction is written to history.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .designer_intent import TurnIntent


class FeedbackError(ValueError):
    """Identify only the first failing component and zero-based message position."""

    def __init__(self, category: str, position: int):
        self.category = category
        self.position = position
        super().__init__(f"{category} at {position}")


class DesignerResponseError(FeedbackError):
    """Local validation failed after the complete HTTP 200 entity was read."""


class DesignerRequestError(FeedbackError):
    """Local dispatch validation failed before transmission."""


class DesignerStatusError(FeedbackError):
    """An HTTP response arrived with a non-success status."""


# Native furniture tools with no arguments or scene edits. Never infer
# read-only status from absence in the mutation registry.
VIEW = "observe_scene"
VIEW_READS = frozenset({"list_available_assets", "get_current_scene_state"})


def _ordered(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _hash(value: Any) -> str:
    return hashlib.sha256(_ordered(value)).hexdigest()


def _unique(items: list) -> dict:
    mapping = dict(items)
    if len(mapping) != len(items):
        raise ValueError("duplicate field")
    return mapping


def _call(call: dict) -> tuple[str, str, str]:
    if (
        set(call) != {"id", "type", "function"}
        or call["type"] != "function"
        or set(call["function"]) != {"name", "arguments"}
    ):
        raise ValueError("unsupported function envelope")
    cid, fn = call["id"], call["function"]
    name, raw = fn["name"], fn["arguments"]
    if not all(isinstance(k, str) and k.strip() for k in (cid, name, raw)):
        raise ValueError("expected verbatim arguments")
    args = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(args, dict) or ((name == VIEW or name in VIEW_READS) and args):
        raise ValueError("arguments must be an object")
    _ordered(args)  # Reject nonfinite values, but compare the original spelling below.
    return cid, name, raw


def _envelope(message: dict) -> tuple[bytes, list]:
    if (
        not isinstance(message, dict)
        or message.get("role") != "assistant"
        or set(message)
        - {"role", "content", "tool_calls", "reasoning", "reasoning_content"}
        or not isinstance(message.get("tool_calls"), list)
        or not message["tool_calls"]
        or {"reasoning", "reasoning_content"} <= message.keys()
    ):
        raise ValueError("unsupported assistant envelope")
    if message.get("content") not in (None, ""):
        raise ValueError("unexpected tool message content")
    # Project only tool-only assistant text. Never modify the signed wire record.
    # Envelope key order is structural. Tool order and argument bytes are visible.
    fields = {
        key: message[key]
        for key in ("reasoning", "reasoning_content")
        if key in message
    }
    if not all(isinstance(v, str) for v in fields.values()):
        raise ValueError("unsupported reasoning field")
    calls = [_call(c) for c in message["tool_calls"]]
    return _ordered([None, fields]), calls


def _echo(message: dict) -> tuple[bytes, list]:
    envelope, calls = _envelope(message)
    names = [name for _, name, _ in calls]
    if VIEW in names and (names.count(VIEW) != 1 or set(names) - VIEW_READS - {VIEW}):
        raise ValueError("unsafe observation batch")
    return envelope, calls


def verify_followup(
    prompt: list, assistant: dict, followup: list, results: dict[str, str]
) -> dict:
    """Verify exact prefix, assistant, tool IDs and sealed outputs, without logging content."""
    category, position = "history", 0
    try:
        if not isinstance(prompt, list) or not prompt or not isinstance(followup, list):
            raise FeedbackError(category, position)
        for position, message in enumerate(prompt):
            if not isinstance(message, dict) or _ordered(message) != _ordered(
                followup[position]
            ):
                raise FeedbackError(category, position)
        category, position = "echo", len(prompt)
        original = _echo(assistant)
        if original != _echo(followup[position]):
            raise FeedbackError(category, position)
        ids = [item[0] for item in original[1]]
        if len(set(ids)) != len(ids):
            raise FeedbackError(category, position)
        category = "result"
        for position, cid in enumerate(ids, len(prompt) + 1):
            actual = followup[position]
            if not isinstance(results[cid], str) or actual != {
                "role": "tool",
                "tool_call_id": cid,
                "content": results[cid],
            }:
                raise FeedbackError(category, position)
        if set(results) != set(ids) or len(followup) != position + 1:
            raise FeedbackError(category, position + 1)
        return dict(
            prefix_length=len(prompt),
            calls=len(ids),
            history_sha256=_hash(prompt),
            response_message_sha256=_hash(assistant),
            echo_sha256=_hash(followup[len(prompt)]),
            results_sha256=_hash(followup[len(prompt) + 1 :]),
        )
    except FeedbackError:
        raise
    except (ValueError, IndexError, TypeError, KeyError, RecursionError):
        raise FeedbackError(category, position) from None


def read_intent(record: dict) -> "TurnIntent":
    """Recover the Worker's frozen SDK intent without access to request bytes."""
    from .designer_intent import TurnIntent
    from .contract import ALIAS, ARGS, BUNDLE_SHA, TEMPLATE_SHA

    try:
        intent = TurnIntent(
            **dict(
                record,
                message_hashes=tuple(record["message_hashes"]),
                tool_hashes=tuple(record["tool_hashes"]),
                images=tuple(map(tuple, record["images"])),
            )
        )
        if (
            intent.model,
            intent.template_sha256,
            intent.bundle_sha256,
            intent.server_args_sha256,
        ) != (ALIAS, TEMPLATE_SHA, BUNDLE_SHA, _hash(ARGS)):
            raise FeedbackError("schema", -1)
        return intent
    except (KeyError, TypeError, ValueError):
        raise FeedbackError("schema", -1) from None


def check_intent(intent: "TurnIntent", raw: bytes) -> dict:
    """Check the pre-dispatch contract and its image manifest against actual bytes."""
    from ..choice_fork import embedded_images
    from .designer_intent import verify_request

    checked = verify_request(intent, raw)
    images = []
    for i, msg in enumerate(json.loads(raw)["messages"]):
        try:
            images.extend(
                (i, j, ref["sha256"], ref["size"], ref["mime"])
                for j, (_, _, ref) in enumerate(embedded_images([msg]))
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            raise FeedbackError("encoding", i) from None
    if tuple(images) != intent.images:
        raise FeedbackError(
            "encoding",
            next((x[0] for x, y in zip(images, intent.images) if x != y), -1),
        )
    return checked


def history_ids(messages: list[dict]) -> set[str]:
    """Require every historical batch to close in issue order before a new turn."""
    seen: set[str] = set()
    pending = []
    for i, message in enumerate(messages):
        try:
            role = message["role"]
            if pending:
                if (
                    role != "tool"
                    or message["tool_call_id"] != pending.pop()
                    or not isinstance(message["content"], str)
                    or not message["content"].strip()
                    or message.get("tool_calls")
                ):
                    raise FeedbackError("history", i)
            elif role == "tool":
                raise FeedbackError("history", i)
            elif message.get("tool_calls"):
                if role != "assistant":
                    raise FeedbackError("history", i)
                # Already-closed history only reserves IDs, never a live view.
                # Current replies and their echoes still require a safe batch.
                ids = [cid for cid, _, _ in _envelope(message)[1]]
                if len(ids) != len(set(ids)) or seen.intersection(ids):
                    raise FeedbackError("history", i)
                seen.update(ids)
                pending = ids[::-1]
        except (KeyError, TypeError, ValueError, RecursionError):
            raise FeedbackError("history", i) from None
    if pending:
        raise FeedbackError("history", len(messages))
    return seen


def validated_batch(
    reply: dict, enabled: set[str], seen: set[str], position: int
) -> list:
    """Validate the full batch before exposing any single action to a callback."""
    try:
        marker = reply.get("reasoning_content")
        if "reasoning" in reply or (
            "reasoning_content" in reply
            and (not isinstance(marker, str) or not marker or marker != marker.strip())
        ):
            raise ValueError("unsupported reasoning echo")
        _, calls = _echo(reply)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise FeedbackError("echo", position) from None
    if any(name not in enabled for _, name, _ in calls):
        raise FeedbackError("schema", position)
    ids = [cid for cid, _, _ in calls]
    if len(ids) != len(set(ids)) or seen.intersection(ids):
        raise FeedbackError("echo", position)
    seen.update(ids)
    return calls


def verify_exchange(
    intents: list,
    requests: list[bytes],
    assistants: list[dict],
    returns: list[dict[str, str]],
    *,
    slots: list[int | None] | None = None,
) -> list[dict]:
    """Compare a complete isolated decision with independently frozen per-turn inputs."""
    if not requests or not len(intents) == len(requests) == len(assistants) == len(
        returns
    ):
        raise FeedbackError("history", -1)
    prior = None
    seen = set()
    report = []
    for i, raw in enumerate(requests):
        try:
            body = json.loads(raw, object_pairs_hook=_unique)
            messages = body["messages"]
        except (KeyError, TypeError, ValueError, RecursionError):
            raise FeedbackError("history", -1) from None
        # Remove only the independently replayed visual projection for prefix
        # comparison. check_intent below still validates the unmodified bytes.
        if slots is not None and slots[i] is not None:
            messages.pop(slots[i])
        if not isinstance(returns[i], dict):
            raise FeedbackError("result", -1)
        receipt = {}
        if prior is not None:
            receipt = verify_followup(
                prior, assistants[i - 1], messages, returns[i - 1]
            )
        checked = check_intent(intents[i], raw)
        if i == 0:
            seen = history_ids(messages)
        reply = assistants[i]
        if not isinstance(reply, dict) or reply.get("role") != "assistant":
            raise FeedbackError("echo", len(messages))
        if i + 1 == len(requests):
            if reply.get("tool_calls") or returns[i]:
                raise FeedbackError("result", len(messages) + 1)
            if (
                not isinstance(reply.get("content"), str)
                or not reply["content"].strip()
                or set(reply)
                - {"role", "content", "reasoning", "reasoning_content", "tool_calls"}
                or {"reasoning", "reasoning_content"} <= reply.keys()
                or any(
                    not isinstance(reply[k], str)
                    for k in ("reasoning", "reasoning_content")
                    if k in reply
                )
                or reply.get("tool_calls") not in (None, [])
            ):
                raise FeedbackError("echo", len(messages))
        else:
            enabled = {tool["function"]["name"] for tool in body["tools"]}
            validated_batch(reply, enabled, seen, len(messages))
        report.append(
            dict(
                transition=receipt,
                request_sha256=checked["request_sha256"],
                tools_sha256=checked["tools_sha256"],
                messages=len(messages),
                images=len(checked["images"]),
                reply_sha256=_hash(reply),
            )
        )
        prior = messages
    return report
