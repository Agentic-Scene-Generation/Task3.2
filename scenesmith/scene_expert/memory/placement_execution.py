"""Resolve actual furniture tool effects separately from layout observations."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from scenesmith.scene_expert.memory.evidence import evidence_hash
from scenesmith.scene_expert.memory.schemas import PlacementEpisode, PlacementExecution
from scenesmith.scene_expert.memory.state import state_hash

_CREATE = "add_furniture_to_scene_tool"
_MOVE = "move_furniture_tool"
_OTHER_MUTATIONS = {
    "remove_furniture_tool",
    "snap_to_object_tool",
    "rescale_furniture_tool",
}
_MUTATION_NAME = re.compile(
    r"^(?:add|adjust|arrange|create|move|place|remove|rescale|rotate|scale|set_object|snap|swap|update)(?:_|$)"
)
# Memory snapshots store coordinates to four decimal places. The tolerance is
# solely for comparing receipt and snapshot serialization of the same pose.
_XY_TOLERANCE = 0.000051
XY = tuple[float, float]


def xy(values: Any) -> XY | None:
    if (
        isinstance(values, (list, tuple))
        and len(values) >= 2
        and all(
            type(value) in (int, float) and math.isfinite(value) for value in values[:2]
        )
    ):
        return float(values[0]), float(values[1])
    return None


def _same_xy(first: XY, second: XY) -> bool:
    return all(abs(a - b) <= _XY_TOLERANCE for a, b in zip(first, second))


def _object(raw: Any) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return raw if isinstance(raw, dict) else {}


@dataclass(frozen=True)
class DesignerAudit:
    ref: str
    sha256: str
    payload: dict


@dataclass(frozen=True)
class FurnitureMutation:
    audit: DesignerAudit
    call_id: str
    tool_name: str
    objects: frozenset[str]
    arguments: dict
    arguments_sha256: str
    response: dict
    response_sha256: str


def furniture_mutations(audit: DesignerAudit) -> tuple[list[FurnitureMutation], bool]:
    """Join native calls to successful results by ID and exact object fields.

    Failed replies carry no action credit. Missing, conflicting and duplicate
    replies make the window incomplete. Unfamiliar mutations cannot establish
    a stable endpoint. Ordinary read-only tools remain outside this inventory.
    """
    payload = audit.payload
    trace = _object(payload.get("agent_trace"))
    calls, results = trace.get("tool_calls"), trace.get("tool_results")
    if (
        payload.get("stage") != "furniture"
        or payload.get("agent_role") != "designer"
        or payload.get("event")
        not in {"request_initial_design", "request_design_change"}
        or payload.get("error")
        or not isinstance(calls, list)
        or not isinstance(results, list)
        or any(not isinstance(row, dict) for row in [*calls, *results])
    ):
        return [], False
    counts = Counter(row.get("id") for row in calls if isinstance(row.get("id"), str))
    responses = defaultdict(list)
    complete = True
    for row in results:
        identifier = row.get("tool_call_id")
        if not isinstance(identifier, str) or identifier not in counts:
            complete = False
        else:
            responses[identifier].append(row.get("output"))

    mutations = []
    for call in calls:
        function = _object(call.get("function"))
        name = function.get("name")
        if not isinstance(name, str) or not name:
            complete = False
            continue
        if not _MUTATION_NAME.match(name):
            continue
        identifier = call.get("id")
        if (
            not isinstance(identifier, str)
            or not identifier
            or counts[identifier] != 1
            or len(responses[identifier]) != 1
        ):
            complete = False
            continue
        raw_result = responses[identifier][0]
        result = _object(raw_result)
        if result.get("success") is False:
            continue
        args = _object(function.get("arguments"))
        object_id = result.get("object_id")
        if (
            name not in {_CREATE, _MOVE, *_OTHER_MUTATIONS}
            or result.get("success") is not True
            or result.get("error")
            or result.get("error_type")
            or not isinstance(object_id, str)
            or not object_id
            or (
                name == _CREATE
                and (
                    not isinstance(args.get("asset_id"), str)
                    or not args["asset_id"]
                    or args["asset_id"] != result.get("asset_id")
                )
            )
            or (name != _CREATE and args.get("object_id") != object_id)
        ):
            complete = False
            continue
        affected = {object_id}
        if name == "rescale_furniture_tool":
            affected_rows = result.get("affected_objects")
            if not isinstance(affected_rows, list) or any(
                not isinstance(row, str) or not row for row in affected_rows
            ):
                complete = False
                continue
            affected.update(affected_rows)
        mutations.append(
            FurnitureMutation(
                audit=audit,
                call_id=identifier,
                tool_name=name,
                objects=frozenset(affected),
                arguments=args,
                arguments_sha256=evidence_hash(function.get("arguments")),
                response=result,
                response_sha256=evidence_hash(raw_result),
            )
        )
    return mutations, complete


def _stable_anchor(before: dict, after: dict) -> bool:
    # Use all inventory fields available to the observer, including geometry
    # bounds, orientation, support and identity. A translation alone is insufficient.
    return before == after and xy(before.get("translation")) is not None


def unique_pair_execution(
    first: dict,
    second: dict,
    post_fingerprint: str,
    mutations: dict[str, list[FurnitureMutation]],
    before_by_payload: dict[str, dict],
) -> PlacementExecution | None:
    """Qualify a pair with one source mutation and an already observed anchor."""
    first_id, second_id = first["object_id"], second["object_id"]
    possible_moves = mutations.get(first_id, []) + mutations.get(second_id, [])
    if len(possible_moves) != 1:
        return None
    mutation = possible_moves[0]
    if mutation.tool_name not in {_CREATE, _MOVE}:
        return None
    moved, anchor = (first, second) if first_id in mutation.objects else (second, first)
    moved_id, anchor_id = moved["object_id"], anchor["object_id"]
    before = before_by_payload.get(mutation.audit.ref)
    if before is None:
        return None
    old = {row["object_id"]: row for row in before["objects"]}
    if anchor_id not in old or not _stable_anchor(old[anchor_id], anchor):
        return None
    after_xy = xy(moved.get("translation"))
    anchor_xy = xy(anchor.get("translation"))
    if after_xy is None or anchor_xy is None:
        return None
    if mutation.tool_name == _CREATE:
        position = _object(mutation.response.get("position"))
        observed = xy([position.get(axis) for axis in ("x", "y")])
        if moved_id in old or observed is None or not _same_xy(after_xy, observed):
            return None
        operation, before_xy = "create", None
    else:
        before_xy = xy(old.get(moved_id, {}).get("translation"))
        requested = xy([mutation.arguments.get(axis) for axis in ("x", "y")])
        if (
            before_xy is None
            or requested is None
            or _same_xy(before_xy, requested)
            or _same_xy(before_xy, after_xy)
            or not _same_xy(requested, after_xy)
        ):
            return None
        operation = "translate"
    return PlacementExecution(
        operation=operation,
        tool_name=mutation.tool_name,
        tool_call_id=mutation.call_id,
        payload_ref=mutation.audit.ref,
        payload_sha256=mutation.audit.sha256,
        arguments_sha256=mutation.arguments_sha256,
        response_sha256=mutation.response_sha256,
        moved_object_id=moved_id,
        anchor_object_id=anchor_id,
        before_state_sha256=before["fingerprint"],
        after_state_sha256=post_fingerprint,
        before_xy=before_xy,
        after_xy=after_xy,
        anchor_xy=anchor_xy,
    )


def execution_identity(episode: PlacementEpisode) -> str | None:
    """Check the stored witness against the episode, preserving legacy observations."""
    execution = episode.source_execution
    if execution is None or episode.stage != "furniture":
        return None
    objects = {row.get("object_id"): row for row in (episode.subject, episode.anchor)}
    if (
        {execution.moved_object_id, execution.anchor_object_id} != objects.keys()
        or execution.moved_object_id == execution.anchor_object_id
        or execution.after_state_sha256 != episode.state_fingerprint
        or execution.payload_ref not in episode.evidence_refs
        or xy(objects[execution.moved_object_id].get("translation"))
        != execution.after_xy
        or xy(objects[execution.anchor_object_id].get("translation"))
        != execution.anchor_xy
    ):
        return None
    if execution.operation == "create":
        if execution.tool_name != _CREATE or execution.before_xy is not None:
            return None
    elif (
        execution.tool_name != _MOVE
        or xy(execution.before_xy) is None
        or _same_xy(execution.before_xy, execution.after_xy)
    ):
        return None
    return state_hash(execution.model_dump(mode="json"))
