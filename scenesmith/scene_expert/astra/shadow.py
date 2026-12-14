"""CPU shadow diagnostic for a floor-supported, centered rectangular front relation.

Only fixture policy, never a source of production recommendations or training rows.
"""

from __future__ import annotations

import math
from pathlib import Path
from .responses_wire import parse, digest, require
from .joint import ordered_digest
from .fork import reconstruct


def _rect(obj: dict) -> tuple:
    dim = obj["dimensions"]
    x, y = obj["position_x"], obj["position_y"]
    fx, fy = obj["front_direction_x"], obj["front_direction_y"]
    w, d = dim["width"], dim["depth"]
    require(
        all(type(v) in (float, int) and math.isfinite(v) for v in (fx, fy, x, y, w, d))
        and min(w, d) > 0
        and math.isclose(math.hypot(fx, fy), 1.0),
        "invalid footprint",
    )
    return x, y, (abs(fy) * w + abs(fx) * d) / 2, (abs(fx) * w + abs(fy) * d) / 2


def _distance(a: tuple, b: tuple) -> float:
    return max(abs(a[0] - b[0]) - a[2] - b[2], abs(a[1] - b[1]) - a[3] - b[3])


def observe(history: list, roles: dict) -> dict | None:
    """Use only a public task clause and its actual scene-state tool response."""
    try:
        (clause,) = [
            (i, parse(m["content"][0]["text"]))
            for i, m in enumerate(history)
            if m.get("role") == "user"
            and isinstance(m["content"], list)
            and m["content"][0].get("type") == "input_text"
        ]
        index, c = clause
        require(
            c["relation"] == "in_front_of"
            and c["roles"] == roles
            and c["support"] == "floor"
            and c["centered_boxes"] is True
            and c["repaired"] is False,
            "unsupported contract",
        )
        (call,) = [
            (i, m) for i, m in enumerate(history) if m.get("type") == "function_call"
        ]
        i, action = call
        ret = history[i + 1]
        require(
            index < i
            and action["name"] == "get_current_scene_state"
            and ret["type"] == "function_call_output"
            and ret["call_id"] == action["call_id"],
            "unbound state",
        )
        result = parse(ret["output"])
        objects = {o["object_id"]: o for o in result["objects"]}
        require(
            result["success"] is True
            and len(objects) == len(result["objects"]) == result["furniture_count"],
            "ambiguous state",
        )
        s, a = roles["subject"], roles["anchor"]
        require(
            s != a
            and set(c["preserve"]) == set(objects) - {s}
            and set(c["protected"]) <= set(c["preserve"]),
            "unbound protections",
        )
        rects = {k: _rect(v) for k, v in objects.items()}
        sx, sy, w, d = rects[s]
        ax, ay, aw, ad = rects[a]
        fx, fy = objects[a]["front_direction_x"], objects[a]["front_direction_y"]
        # Conservative supported subset. Never infer an unobserved orientation.
        require(fx == 0 and fy == 1, "non-axis-aligned front")
        lo, hi = c["gap"]
        left, bottom, right, top = c["room"]
        passage = c["passage"]
        require(
            all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (lo, hi, left, bottom, right, top, passage)
            )
            and 0 < lo < hi
            and passage > 0
            and left < right
            and bottom < top,
            "unobservable limits",
        )
        gap = sy - ay - ad - d
        require(sx != ax or not lo <= gap <= hi, "already aligned")
        choices = {}
        for label, g in (("near", lo), ("far", hi)):
            y = ay + ad + d + g
            box = ax, y, w, d
            edge = min(ax - w - left, right - ax - w, y - d - bottom, top - y - d)
            access = min(
                [edge] + [_distance(box, rects[k]) for k in c["preserve"] if k != a]
            )
            if access < passage:
                continue
            scale = 2 * d
            move = math.hypot(ax - sx, y - sy) / scale
            # Equal unit weights on normalized travel and bounded clearance losses.
            choices[label] = dict(
                x=ax,
                y=y,
                gap=g,
                access=access,
                cost=move + scale / (scale + access) + scale / (scale + g),
            )
        if not choices:
            return None
        return dict(
            source_refs=dict(
                task=index,
                call=action["call_id"],
                result=i + 1,
                output=digest(ret["output"]),
            ),
            relation=c["relation"],
            gap=gap,
            depth=2 * d,
            lateral=sx - ax,
            boxes=rects,
            preserve=c["preserve"],
            choices=choices,
            signature=[
                c["relation"],
                c["support"],
                len(c["protected"]),
                *[round(v / d, 6) for v in (w, aw, ad, lo, hi)],
            ],
        )
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        return None


def rank(view: dict, source: dict | None) -> dict:
    """Report a hypothetical ordering. Without a calibrated bound actual selection stays P."""
    costs = {k: v["cost"] for k, v in view["choices"].items()}
    p = min(costs, key=costs.get)
    out = dict(
        program=p, shadow=p, selected=p, calibrated=False, hit=False, advantage=None
    )
    if not source or source["signature"] != view["signature"] or len(costs) < 2:
        return out
    pair = source["pair"]
    if (
        set(pair) != set(costs)
        or not pair[p].get("pre")
        or any(
            r.get("accepted") is not True
            or r.get("damage") is not False
            or r.get("writer") != "fixture"
            or not all(r.get(k) for k in ("receipt", "follow"))
            or r.get("pre") != pair[p]["pre"]
            or type(r.get("future_loss")) is not int
            or r["future_loss"] not in (0, 1)
            or r.get("normalized_gap") is None
            or not math.isclose(
                r["normalized_gap"], view["choices"][label]["gap"] / view["depth"]
            )
            for label, r in pair.items()
        )
    ):
        return out
    total = {k: costs[k] + pair[k]["future_loss"] for k in costs}
    alternative = min(total, key=total.get)
    out.update(shadow=alternative, advantage=total[p] - total[alternative], hit=True)
    return out


def prepare(
    data: dict, manifest: dict, approved_sha: str, source: dict | None, root: Path
) -> dict:
    """Read manifest-pinned roles, paired evidence and receiver history for a mock fork."""
    require(
        digest(manifest) == approved_sha
        and manifest["purpose"] == "fast_only"
        and manifest["offline"] is True,
        "invalid scope",
    )
    receiver = manifest["receiver"]
    require(
        receiver["family"] not in manifest["excluded"]
        and receiver["family"] != manifest["family"]
        and receiver["geometry"] != manifest["geometry"]
        and manifest["family"] not in manifest["excluded"],
        "source overlap",
    )
    if source is None:
        from .bank import EMPTY

        require(manifest["record"] == EMPTY, "missing source record")
    else:
        require(
            digest(source) == manifest["record"]
            and source["family"] == manifest["family"]
            and source["geometry"] == manifest["geometry"]
            and source["fixture"] is True,
            "wrong source",
        )
    *_, history = reconstruct(data, receiver, manifest["prefix_pin"])
    view = observe(history, receiver["roles"])
    if view is None:
        return dict(reached=False, arms={}, allocation=3)
    result = rank(view, source)
    # Both branches get the same public choices. An uncalibrated rank never changes the request.
    slots = {}
    choice = view["choices"]
    for arm, label in (
        ("H", None),
        ("P", result["program"]),
        ("M", result["selected"]),
    ):
        slots[arm] = (
            ""
            if not label
            else "Preserve access and support. Observe or abstain if unsure. "
            + str(receiver["roles"])
            + " "
            + str({k: v["gap"] for k, v in choice.items()})
            + " Prefer "
            + label
        )
    require(
        max(len(x.encode()) for x in slots.values()) <= manifest["slot_bytes"],
        "control does not fit",
    )
    body = parse(data["turns"][-1][0])
    arms = {
        k: dict(
            arm=k,
            parent=manifest["record"],
            session=receiver["session"] + "-" + k,
            directory=str(root / k),
            history=ordered_digest(history),
            tools=ordered_digest(body["tools"]),
            consumer="before_designer_repair",
            budget=digest(receiver["budget"]),
            slot=slot,
            rejections=[],
        )
        for k, slot in slots.items()
    }
    return dict(
        reached=True,
        arms=arms,
        allocation=3,
        read_only=True,
        receiver=receiver,
        prefix_pin=manifest["prefix_pin"],
        rank=result,
        view=view,
    )
