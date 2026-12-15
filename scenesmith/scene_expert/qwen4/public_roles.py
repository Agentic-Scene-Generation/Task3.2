"""Conservative role binding for public, decision-time object descriptions.

The caller preregisters a noun phrase, its disjoint role words and multiplicities
from the task. No axes, instance identifiers, later state or scores are features.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .designer_feedback import check_intent, read_intent, verify_followup


@dataclass(frozen=True)
class Role:
    """Slots with the same role are exchangeable. Other roles are distinct."""

    word: str
    count: int = 1


def _tokens(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing public text")
    return re.findall(r"[a-z0-9]+", text.casefold())


def _mentions(tokens: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return any(
        tokens[i : i + n - 1] == phrase[:-1]
        and tokens[i + n - 1] in {phrase[-1], phrase[-1] + "s"}
        for i in range(len(tokens) - n + 1)
    )


def _cover(
    slots: list[str],
    edges: dict[str, list[int]],
    forbidden: tuple[str, int] | None = None,
) -> dict[int, str] | None:
    owners: dict[int, str] = {}

    def place(role: str, visited: set[int]) -> bool:
        for index in edges[role]:
            if (role, index) == forbidden or index in visited:
                continue
            visited.add(index)
            if index not in owners or place(owners[index], visited):
                owners[index] = role
                return True
        return False

    if all(place(slot, set()) for slot in slots):
        return owners
    return None


def match_roles(
    task: str, noun: str, roles: tuple[Role, ...], descriptions: list[str]
) -> dict:
    """Find a unique full cover modulo within-role permutations, or abstain.

    This checks identification only. Geometry, counts of supported items and
    the requested functions still need separate evidence before any execution.
    """
    words, head = _tokens(task), _tokens(noun)
    if (
        not roles
        or not head
        or not _mentions(words, head)
        or len({r.word for r in roles}) != len(roles)
        or any(
            type(r.count) is not int
            or r.count < 1
            or not re.fullmatch("[a-z]+", r.word)
            or not _mentions(words, [r.word])
            for r in roles
        )
    ):
        raise ValueError("unbound public roles")
    edges = {r.word: [] for r in roles}
    for i, description in enumerate(descriptions):
        tokens = _tokens(description)
        if not _mentions(tokens, head):
            continue
        names = [k for k in edges if _mentions(tokens, [k])]
        if (
            set(tokens).intersection(
                {
                    "not",
                    "no",
                    "without",
                    "except",
                    "neither",
                    "nor",
                    "non",
                    "instead",
                    "unlike",
                    "excluding",
                }
            )
            or len(names) > 1
        ):
            raise ValueError("ambiguous public description")
        if names:
            edges[names[0]].append(i)
    if any(len(edges[r.word]) < r.count for r in roles):
        raise ValueError("no complete role binding")
    slots = [r.word for r in roles for _ in range(r.count)]
    match = _cover(slots, edges)
    if match is None:
        raise ValueError("no complete role binding")
    # A different group assignment must omit at least one matched (role, object)
    # edge. Deleting the edge for the whole group ignores permutations of slots.
    if any(_cover(slots, edges, (role, i)) is not None for i, role in match.items()):
        raise ValueError("nonunique role binding")
    return {
        name: sorted(
            hashlib.sha256(descriptions[i].encode()).hexdigest()
            for i, owner in match.items()
            if owner == name
        )
        for name in sorted(edges)
    }


def visible_roles(
    task: str,
    noun: str,
    roles: tuple[Role, ...],
    *,
    intent: dict,
    request: bytes,
    previous: list,
    assistant: dict,
    results: dict[str, str],
) -> dict:
    """Require a fresh, single read-only scene query directly before the decision.

    Inputs must come from the sealed SDK exchange. Do not scan arbitrary earlier
    messages for a convenient scene description after a possible scene change.
    """
    checked = check_intent(read_intent(intent), request)
    messages = json.loads(request)["messages"]
    evidence = verify_followup(previous, assistant, messages, results)
    calls = assistant["tool_calls"]
    if (
        len(calls) != 1
        or calls[0]["function"]["name"] != "get_current_scene_state"
        or json.loads(calls[0]["function"]["arguments"]) != {}
    ):
        raise ValueError("require an isolated scene observation")

    def seen(msg: dict) -> bool:
        if msg.get("role") not in {"system", "user"}:
            return False
        content = msg.get("content")
        if isinstance(content, str):
            return task in content
        return isinstance(content, list) and any(
            isinstance(c, dict)
            and c.get("type") == "text"
            and task in c.get("text", "")
            for c in content
        )

    if not any(seen(m) for m in previous):
        raise ValueError("task not visible")
    from ..slow_memory.repair_wire import _read_json

    state = _read_json(messages[-1]["content"].encode())
    objects = state.get("objects") if isinstance(state, dict) else None
    if (
        not isinstance(objects, list)
        or state.get("success") is not True
        or type(state.get("furniture_count")) is not int
        or state["furniture_count"] != len(objects)
        or any(
            not isinstance(o, dict) or not isinstance(o.get("description"), str)
            for o in objects
        )
    ):
        raise ValueError("incomplete scene observation")
    return dict(
        request_sha256=checked["request_sha256"],
        transition=evidence,
        roles=match_roles(task, noun, roles, [o["description"] for o in objects]),
    )
