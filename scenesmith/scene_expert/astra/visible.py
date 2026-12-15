"""Read-only coverage audit for an ordered public designer prefix."""

from __future__ import annotations

import math

from .geometry import TOOL, INVALID, GeometrySession
from .oriented import register
from .obligations import resolve
from .responses_wire import digest, parse, require


def observations(history: list) -> tuple:
    """Bind the latest state after any write. Never merge stale or orphan returns."""
    task, state, pending = None, None, []
    refs, seen = [], set()
    readonly = {
        TOOL,
        "get_current_scene_state",
        "check_physics",
        "check_reachability",
        "observe_scene",
        "check_facing_tool",
    }
    for pos, item in enumerate(history):
        if item.get("role") == "user":
            require(task is None and not seen, "ambiguous task")
            body = item["content"]
            if isinstance(body, str):
                task = (pos, body)
            else:
                (text,) = [v["text"] for v in body if v["type"] == "input_text"]
                task = (pos, text)
        kind = item.get("type")
        if kind == "function_call":
            cid = item["call_id"]
            require(
                task and isinstance(cid, str) and cid and cid not in seen,
                "invalid call",
            )
            seen.add(cid)
            name = item["name"]
            require(
                not pending or pending[-1][1] in readonly, "unordered state after edit"
            )
            if name not in readonly:
                require(not pending, "parallel edit")
                state, refs = None, []
            if name == TOOL:
                require(not pending, "concurrent geometry")
            if name == "get_current_scene_state":
                require(parse(item["arguments"]) == {}, "unexpected state arguments")
            pending.append((cid, name, pos))
        elif kind == "function_call_output":
            cid, name, i = pending.pop(0)
            require(item["call_id"] == cid, "out-of-order result")
            if name in readonly:
                refs.append(
                    dict(
                        call=cid,
                        tool=name,
                        index=i,
                        result=pos,
                        output=digest(item["output"]),
                    )
                )
            if name == "get_current_scene_state":
                state = (refs[-1], parse(item["output"]))
    require(task and not pending, "incomplete history")
    return task, state, refs


def objects_of(result: dict) -> dict:
    """Read a complete, unambiguous scene-state return."""
    rows = result["objects"]
    objects = {o["object_id"]: o for o in rows}
    require(
        result["success"] is True
        and type(result["furniture_count"]) is int
        and len(objects) == len(rows) == result["furniture_count"]
        and all(isinstance(k, str) and k for k in objects),
        "ambiguous state",
    )
    return objects


def coverage(
    history: list,
    terms: tuple[str, str, str],
    allowed: set[str],
    *,
    session: GeometrySession | None = None,
    issue: bool = True,
) -> dict:
    """Audit raw prompts without reading annotations or injecting fixture limits.

    SE(2) controls expose a floor convention, but do not certify contact, bbox
    offsets, door openings or a safe numeric approach interval.
    """
    out = dict(
        denominator=1,
        choices={},
        action="abstain",
        missing=[],
        observations=[],
        bounds=None,
        support=None,
        interval=None,
        bindings={},
        direction=None,
    )
    if session is not None:
        session.discard_selection()
    try:
        (idx, prompt), state, refs = observations(history)
        if state is None:
            options = (
                ["get_current_scene_state"]
                if "get_current_scene_state" in allowed
                else []
            )
            out.update(
                public_task=prompt,
                missing=["fresh_state"],
                next_observations=options,
                action="observe" if options else "abstain",
            )
            return out
        objects = objects_of(state[1])
        table = resolve(prompt, terms, objects)
        try:
            rule = register(prompt, *terms, offline=True, refs=table)["semantics"][
                "primary"
            ]
        except ValueError:
            out.update(
                public_task=prompt,
                missing=["in_front_of/ambiguous_or_reversed_roles"],
                next_observations=[],
                references=table.mentions,
            )
            seen = {r["tool"] for r in refs}
            tool = "observe_scene"
            if tool in allowed - seen:
                out.update(action="observe", next_observations=[tool])
            return out
        out.update(
            task=idx,
            prompt_digest=digest(prompt),
            clause=rule["spans"][0],
            grounding=rule["grounding"],
            observations=refs,
            roles=dict(zip(("subject", "anchor"), terms[:2], strict=True)),
        )
        # Other visible obligations remain available to the program even if not
        # represented by the single oriented relation. No annotation columns.
        out["public_task"] = prompt
        missing = out["missing"]
        ref, _ = state
        out["references"] = table.mentions
        out["state"] = ref
        for role, term in out["roles"].items():
            ids = table.ids(term)
            if len(ids) != 1:
                missing.append(role)
                continue
            key = ids[0]
            require(key not in out["bindings"].values(), "aliased roles")
            out["bindings"][role] = key
            if role == "anchor":
                obj = objects[key]
                angle = math.radians(obj["rotation_degrees"])
                xy = [obj["front_direction_x"], obj["front_direction_y"]]
                require(
                    math.dist(xy, [-math.sin(angle), math.cos(angle)]) < 1e-7,
                    "front mismatch",
                )
                out["direction"] = xy
        if len(out["bindings"]) == 2:
            s, a = [objects[out["bindings"][k]] for k in ("subject", "anchor")]
            dx, dy = (s["position_" + k] - a["position_" + k] for k in ("x", "y"))
            fx, fy = out["direction"]
            # Orthogonal projection to the anchor front ray is only a proposal.
            # No gap threshold, floor assumption or unobserved future enters it.
            axial = dx * fx + dy * fy
            lateral = dx * fy - dy * fx
            if axial > 0 and not math.isclose(lateral, 0, abs_tol=1e-9):
                out["unverified_proposal"] = dict(
                    role="subject",
                    move_lateral_m=-lateral,
                    move_axial_m=0.0,
                    reason="retain axial position and align origins",
                    executable=False,
                )
            out.update(
                axial_m=dx * fx + dy * fy,
                lateral_m=dx * fy - dy * fx,
                dimensions_m=[s["dimensions"], a["dimensions"]],
            )
        geometry = [r for r in refs if r["tool"] == TOOL]
        if not missing and geometry and session is not None:
            obs = geometry[-1]
            require(
                TOOL in allowed
                and obs["index"] > ref["result"]
                and parse(history[obs["index"]]["arguments"]) == out["bindings"],
                "out of order geometry",
            )
            packet = parse(history[obs["result"]]["output"])
            if packet.get("unavailable") is True:
                out.update(
                    missing=["floor/unsupported_attachment_or_geometry"],
                    next_observations=[],
                )
                return out
            decision = session.decide(
                packet, obs["call"], out, terms, issue=issue, refs=table
            )
            out.update(
                geometry_ref=dict(
                    pre=packet["pre"],
                    call=obs["call"],
                    version=packet["scene"]["version"],
                ),
                next_observations=[],
            )
            if (
                decision["action"] == "abstain"
                and "observe_scene" in (allowed - {r["tool"] for r in refs})
                and any(
                    "ambiguous" in k
                    or "unparsed" in k
                    or "possible_moving" in k
                    or "unresolved" in k
                    or "conflicting_direction" in k
                    for k in decision["missing"]
                )
            ):
                out["next_observations"] = ["observe_scene"]
                decision["action"] = "observe"
            out.update(decision)
            return out
        missing.extend(
            ["footprint_origins", "room_and_openings", "floor_contact", "safe_interval"]
        )
        # These tools can supply partial evidence only. No action tools or repeated polls.
        out["auxiliary_returns"] = {
            r["tool"]: history[r["result"]]["output"]
            for r in refs
            if r["tool"] in ("check_physics", "check_reachability")
            and isinstance(history[r["result"]]["output"], str)
        }
        tried = {r["tool"] for r in refs}
        options = (
            ["observe_scene"]
            if len(out["bindings"]) < 2
            else [TOOL, "observe_scene", "check_physics", "check_reachability"]
        )
        out["next_observations"] = [k for k in options if k in allowed - tried]
        if out["next_observations"]:
            out["action"] = "observe"
    except INVALID:
        out.update(
            missing=["invalid_public_prefix"], next_observations=[], action="abstain"
        )
    return out
