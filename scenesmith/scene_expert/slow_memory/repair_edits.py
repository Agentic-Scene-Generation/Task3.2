"""Join a repair tool's observed object states to its original SDK call and return."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path

from scenesmith.scene_expert.group_accounting import MUTATIONS, publish_once


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _objects(scene) -> dict | None:
    if scene is None:
        return None
    return {str(o.object_id): dict(pose=o.transform.GetAsMatrix4().tolist(), scale=float(o.scale_factor))
            for o in scene.objects.values()}


def _json_object(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _move_frame(scene):
    """Keep observation failures out of the live tool's control flow."""
    from .repair_index import snapshot

    try:
        return snapshot(scene, Path(scene.scene_dir))
    except Exception as exc:
        logging.getLogger(__name__).warning("No move frame (%s)", type(exc).__name__)
        return None


def journal_edits(agent, scene, directory: Path, decision: str):
    """Observe native tool execution on a per-invocation agent with unchanged tool schemas."""
    active = set()
    overlapping = set()
    from scenesmith.scene_expert.routing_dispatch import REPAIR_OBSERVER
    observer = REPAIR_OBSERVER.get()
    indexed = getattr(observer, "indexed", False)
    if indexed and "q4_visit" in getattr(observer, "launch", {}):
        # The Q4 gateway inventories transport receipts only. Keep execution
        # witnesses in a separate, independently sealed namespace.
        directory = observer.run / "q4_edits" / observer.launch["target"]["case_id"]
        directory.mkdir(parents=True, exist_ok=True)

    def wrap(tool):
        async def invoke(ctx, arguments):
            call_id = ctx.tool_call_id
            if active:
                overlapping.update(active)
                overlapping.add(call_id)
            active.add(call_id)
            if indexed:
                observer.tool(call_id, True)
            try:
                if tool.name not in MUTATIONS:
                    return await tool.on_invoke_tool(ctx, arguments)
                before = _objects(scene)
                track = (indexed and tool.name == "move_furniture_tool"
                         and not observer.initial and bool(observer.requests))
                if track:
                    rid, ordinal = observer.requests[-1], len(observer.done)
                    start = _move_frame(scene)
                output = await tool.on_invoke_tool(ctx, arguments)
                after = _objects(scene)
                args, reply = _json_object(arguments), _json_object(output)
                obj = args.get("object_id") or reply.get("object_id")
                row = dict(decision_id=decision, call_id=call_id, name=tool.name, arguments=args,
                           output=output, object_id=obj, isolated=call_id not in overlapping,
                           observed=before is not None and after is not None,
                           before=before.get(obj) if before is not None else None,
                           after=after.get(obj) if after is not None else None,
                           scene_changed=before != after)
                if track and start is not None:
                    from .repair_index import delta
                    end = _move_frame(scene)
                    if end is not None:
                        row["step"] = dict(
                            request_id=rid, ordinal=ordinal, patch=delta(start, end),
                            input_sha256=_digest([call_id, tool.name, args]),
                            result_sha256=_digest(reply),
                        )
                publish_once(directory / f"{decision}.{_digest(call_id)}.edit.json", row)
                return output
            finally:
                if indexed:
                    observer.tool(call_id, False)
                active.discard(call_id)
                overlapping.discard(call_id)
        return replace(tool, on_invoke_tool=invoke)

    return agent.clone(tools=[wrap(t) if t.name in MUTATIONS or
                              (indexed and hasattr(t, "on_invoke_tool")) else t for t in agent.tools])


def action_outcome(action, result, row) -> str:
    """Require a sealed state transition, a bound native response and the right object."""
    reply = _json_object(result)
    if (not row or not row["observed"] or not row["isolated"] or row["call_id"] != action["id"]
            or row["name"] != action["name"] or row["arguments"] != action["arguments"]
            or not reply or _json_object(row["output"]) != reply):
        return "unknown"
    if reply.get("success") is False:
        return "no_edit" if not row["scene_changed"] else "unknown"
    if reply.get("success") is not True or reply.get("error") or reply.get("error_type"):
        return "unknown"
    obj, name, args = row["object_id"], action["name"], action["arguments"]
    if not isinstance(obj, str) or not obj or reply.get("object_id") != obj:
        return "unknown"
    before, after = row["before"], row["after"]
    if name == "add_furniture_to_scene_tool":
        if not args.get("asset_id") or args["asset_id"] != reply.get("asset_id"):
            return "unknown"
        changed = before is None and after is not None
    elif args.get("object_id") != obj:
        return "unknown"
    elif name == "remove_furniture_tool":
        changed = before is not None and after is None
    else:
        if before is None or after is None:
            return "unknown"
        field = "scale" if name == "rescale_furniture_tool" else "pose"
        changed = before[field] != after[field]
    if changed and row["scene_changed"]:
        return "verified_edit"
    return "unknown" if row["scene_changed"] else "no_edit"


def trajectory_edits(calls, results, run: Path, case: str, seals: dict) -> str:
    """Classify complete repair trajectories, counting each bound tool ID once."""
    from scenesmith.scene_expert.prospective_sources import verified_bytes

    statuses = []
    seen = set()
    for call in calls:
        for a in call["actions"]:
            decision, cid = call["decision_id"], a["id"]
            if (decision, cid) in seen:
                return "unknown"
            seen.add((decision, cid))
            if a["name"] not in MUTATIONS:
                # Other tools do not carry a native furniture-state witness.
                statuses.append("unknown")
                continue
            folder = "q4_edits" if "q4_application.jsonl" in seals else "application_dispatch"
            path = f"{folder}/{case}/{decision}.{_digest(cid)}.edit.json"
            row = None
            if path in seals:
                row = json.loads(verified_bytes(run / path, seals[path]))
                if row["decision_id"] != decision:
                    row = None
            statuses.append(action_outcome(a, results.get((decision, cid)), row))
    if "verified_edit" in statuses:
        return "verified_edit"
    return "unknown" if "unknown" in statuses or not calls else "no_edit"
