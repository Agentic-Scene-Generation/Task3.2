"""Validate a complete native model turn before its tools or history take effect."""

from __future__ import annotations

import json
import math
from typing import Any


class ToolResponseIntegrityError(ValueError):
    """A malformed native decision cannot be dispatched or replayed."""


def _field(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-JSON numeric constant: {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite JSON argument number")
    return result


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON argument key")
        output[key] = value
    return output


def validate_tool_response(response: Any) -> None:
    """Validate the entire tool batch. Never forward the valid leading calls alone."""
    choices = _field(response, "choices")
    if not isinstance(choices, list) or not choices:
        raise ToolResponseIntegrityError("native tool response has no final choice")
    for choice in choices:
        reason = _field(choice, "finish_reason")
        native_reason = _field(choice, "native_finish_reason")
        if reason not in {"tool_calls", "stop"} or native_reason in {
            "length",
            "max_tokens",
        }:
            raise ToolResponseIntegrityError(
                f"unfinished native tool response: finish_reason={reason!r}, "
                f"native_finish_reason={native_reason!r}"
            )
        message = _field(choice, "message")
        if message is None:
            raise ToolResponseIntegrityError("native tool response has no message")
        calls = _field(message, "tool_calls") or []
        if (reason == "tool_calls" and not calls) or _field(message, "function_call"):
            raise ToolResponseIntegrityError(
                "native tool response has no complete tool-call batch"
            )
        ids: set[str] = set()
        for index, call in enumerate(calls):
            identifier = _field(call, "id")
            function = _field(call, "function")
            name = _field(function, "name")
            arguments = _field(function, "arguments")
            if (
                _field(call, "type") != "function"
                or not isinstance(identifier, str)
                or not identifier.strip()
                or identifier in ids
                or not isinstance(name, str)
                or not name.strip()
                or not isinstance(arguments, str)
            ):
                raise ToolResponseIntegrityError(
                    f"incomplete tool call at index {index}"
                )
            ids.add(identifier)
            try:
                data = json.loads(
                    arguments,
                    parse_constant=_reject_constant,
                    parse_float=_finite_float,
                    object_pairs_hook=_unique_keys,
                )
            except (ValueError, RecursionError) as exc:
                raise ToolResponseIntegrityError(
                    f"invalid JSON at tool call index {index}"
                ) from exc
            if not isinstance(data, dict):
                raise ToolResponseIntegrityError(
                    f"expected JSON object at tool call index {index}"
                )
