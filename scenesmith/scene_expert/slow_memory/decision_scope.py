"""Portable classification of direct furniture policy targets."""

from copy import deepcopy
from typing import Any

DESIGN_TOOLS = frozenset(
    {
        "generate_assets",
        "add_furniture_to_scene",
        "add_furniture_to_scene_tool",
        "move_furniture",
        "move_furniture_tool",
        "remove_furniture",
        "remove_furniture_tool",
        "rescale_furniture",
        "rescale_furniture_tool",
    }
)


def first_turn_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the assistant prefix and remove opaque transport call identifiers."""
    result = []
    for message in messages:
        if message.get("role") != "assistant":
            break
        normalized = deepcopy(message)
        for call in normalized.get("tool_calls") or []:
            call.pop("id", None)
            call.pop("call_id", None)
        result.append(normalized)
    return result


def first_turn_has_design(messages: list[dict[str, Any]]) -> bool:
    """Require a design tool in the first assistant turn, without transport IDs."""
    for message in messages:
        if message.get("role") != "assistant":
            break
        if any(
            call.get("function", {}).get("name") in DESIGN_TOOLS
            for call in message.get("tool_calls", [])
        ):
            return True
    return False
