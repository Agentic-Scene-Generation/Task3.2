"""Recompute paired, offline box-fixture diagnostics from native move witnesses."""

from __future__ import annotations

from itertools import combinations
import json
import math
from .responses_wire import digest, parse, require
from .visible import objects_of
from .shadow import _distance, _rect, observe


def _frame(frame: dict, room: list) -> tuple:
    from shapely.geometry import box
    from shapely.ops import unary_union

    objects = objects_of(parse(frame["state"]))
    require(
        frame["unit"] == "m"
        and set(frame["world"]) == set(objects) == {"anchor", "subject", "peer"},
        "fixture roles/units",
    )
    rects, polygons = {}, []
    for key, obj in objects.items():
        x, y, w, d = rects[key] = _rect(obj)
        low, high = frame["world"][key]
        require(
            obj["rotation_degrees"] == 0
            and obj["front_direction_y"] == 1
            and obj["dimensions"]["height"] > 0
            and math.dist(low, [x - w, y - d, 0.0]) < 1e-7
            and math.dist(high, [x + w, y + d, obj["dimensions"]["height"]]) < 1e-7,
            "unsupported floor or footprint",
        )
        poly = box(x - w, y - d, x + w, y + d)
        require(box(*room).covers(poly), "outside fixture")
        polygons.append(poly)
    gaps = [_distance(rects[a], rects[b]) for a, b in combinations(sorted(objects), 2)]
    require(min(gaps) >= 0, "fixture penetration")
    # Same 0.30 m footprint as base_furniture_agent. Declared rectangular fixture only.
    free = (
        box(*room)
        .buffer(-0.15)
        .difference(unary_union([p.buffer(0.15) for p in polygons]))
    )
    parts = [free] if free.geom_type == "Polygon" else list(free.geoms)
    require(free.area > 0, "no walkable space")
    return (
        objects,
        rects,
        dict(
            floor_contact=True,
            minimum_separation_m=min(gaps),
            regions=len(parts),
            largest_fraction=max(p.area for p in parts) / free.area,
        ),
    )


def rebuild(contract: dict, initial: dict, paths: dict) -> dict:
    """Derive every field including harm from both paths. Reject unpaired scripts."""
    require(
        set(paths) == {"near", "far"}
        and contract["roles"] == dict(subject="subject", anchor="anchor"),
        "invalid pair",
    )
    history = [
        dict(role="user", content=json.dumps(contract)),
        dict(
            type="function_call",
            name="get_current_scene_state",
            call_id="q",
            arguments="{}",
        ),
        dict(type="function_call_output", call_id="q", output=initial["state"]),
    ]
    view = observe(history, contract["roles"])
    require(view and set(view["choices"]) == set(paths), "unavailable pair")
    before, _, baseline = _frame(initial, contract["room"])
    pair, script, ids = {}, None, set()
    for label, steps in paths.items():
        candidate = view["choices"][label]
        require(len(steps) == 2, "missing step")
        prev, objects = initial, before
        receipts = []
        checks = [baseline]
        for step, role, actor in zip(
            steps, ("subject", "peer"), ("program_fixture", "script_fixture")
        ):
            require(step["pre"] == digest(prev), "broken pre-state link")
            args, reply, cid = step["args"], step["reply"], step["id"]
            require(
                step["actor"] == actor
                and step["tool"] == "move_furniture_tool"
                and isinstance(cid, str)
                and cid
                and cid not in ids
                and reply["success"] is True
                and reply["object_id"] == role
                and args["object_id"] == role
                and set(args) == {"object_id", "x", "y", "yaw"}
                and all(
                    type(args[k]) in (float, int) and math.isfinite(args[k])
                    for k in ("x", "y", "yaw")
                )
                and args["yaw"] == 0,
                "wrong call or return",
            )
            ids.add(cid)
            if role == "subject":
                require(
                    (args["x"], args["y"]) == (candidate["x"], candidate["y"]),
                    "swapped candidate",
                )
            else:
                if script is None:
                    script = args
                require(args == script, "different continuation")
            after = step["post"]
            new, rects, metrics = _frame(after, contract["room"])
            for name, obj in objects.items():
                expected = (
                    dict(obj, position_x=args["x"], position_y=args["y"])
                    if name == role
                    else obj
                )
                require(new[name] == expected, "wrong landing or collateral change")
            receipts.append(
                digest(
                    [digest(prev), cid, step["tool"], args, reply, digest(after), actor]
                )
            )
            checks.append(metrics)
            prev, objects = after, new
        peer = rects["peer"]
        gaps = {k: _distance(peer, rects[k]) for k in ("subject", "anchor")}
        euclidean = {
            k: math.hypot(
                *(
                    max(0, abs(peer[i] - rects[k][i]) - peer[i + 2] - rects[k][i + 2])
                    for i in (0, 1)
                )
            )
            for k in gaps
        }
        harm = dict(
            anchor=gaps["anchor"] < contract["passage"],
            connectivity=any(m["regions"] > baseline["regions"] for m in checks[1:]),
        )
        pair[label] = dict(
            pre=digest(initial),
            receipt=receipts[0],
            follow=receipts[1],
            clearance=gaps["subject"],
            anchor_clearance=gaps["anchor"],
            euclidean_m=euclidean,
            normalized_gap=candidate["gap"] / view["depth"],
            immediate=candidate["cost"],
            writer="fixture",
            accepted=True,
            checks=checks,
            harm=harm,
            damage=any(harm.values()),
            future_loss=int(gaps["subject"] < contract["passage"]),
            delivered=None,
        )
    # Retrospective descriptor only. No absolute coordinates or task identity in the key.
    anchor = view["boxes"]["anchor"]
    scale = view["depth"]
    relative = [
        round(v / scale, 6)
        for v in (peer[0] - anchor[0], peer[1] - anchor[1], 2 * peer[2], 2 * peer[3])
    ]
    return dict(
        signature=view["signature"],
        pair=pair,
        continuation=dict(role="peer", relative_to_anchor=relative),
    )


def verified(source: dict) -> dict:
    """Check inner consistency even before the outer record is sealed."""
    require(source["fixture"] is True, "fixture only")
    audit = rebuild(source["contract"], source["initial"], source["paths"])
    require(
        all(digest(source[k]) == digest(v) for k, v in audit.items()),
        "inconsistent reconstruction",
    )
    return audit["pair"]
