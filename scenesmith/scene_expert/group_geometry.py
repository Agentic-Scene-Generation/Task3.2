"""Geometric identities and conservative witnesses for furniture-group windows."""

from __future__ import annotations

import math

from scenesmith.scene_expert.slow_memory.paired import digest


def use_policy(spec: dict) -> str:
    """Identify the purpose, measurement and safeguards shared by source and target."""
    rule = spec["constraint"]
    fields = [
        spec["rule"],
        rule["targets"]["category"],
        rule["subjects"]["category"],
        rule["subjects"].get("secondary_category"),
        spec.get("use_purpose"),
        spec.get("max_horizontal_aabb_gap_m"),
        spec.get("distance_exemption"),
        sorted(spec["protected_checks"]),
    ]
    if spec.get("use_mode") or "rubric_sha256" in spec:
        fields.extend(
            [
                spec.get("use_mode"),
                spec.get("mesh_rubric", {}).get("sha256"),
                spec.get("rubric_sha256"),
            ]
        )
    return digest(fields)


def poses(report: dict, state: dict, geometry: dict) -> dict:
    """Bind measured world boxes to raw checkpoint transforms for the exact group."""
    group = set(geometry["subject_ids"] + geometry["target_ids"])
    result = {}
    for row in report["case_pack"]["scene_geometry"]["objects"]:
        key = row["id"]
        if key not in group:
            continue
        obj = state["objects"][key]
        box = row.get("bbox_world") or {}
        transform = obj.get("transform") or {}
        coords = [box.get(k) for k in ("center", "min", "max")]
        position = transform.get("translation", box.get("center"))
        if not transform and obj.get("bbox_world") != box:
            continue
        if not all(
            isinstance(v, (tuple, list))
            and len(v) == 3
            and all(type(x) in (float, int) and math.isfinite(x) for x in v)
            for v in [position, *coords]
        ):
            continue
        result[key] = dict(
            position=position,
            box=coords,
            shape=[
                transform.get("rotation_wxyz"),
                obj.get("scale_factor"),
                obj.get("bbox_min"),
                obj.get("bbox_max"),
                row.get("yaw_deg"),
                obj.get("object_type"),
                obj.get("geometry_path"),
                obj.get("sdf_path"),
            ],
        )
    return result


def geometry_id(snapshot: dict, geometry: dict) -> str | None:
    """Ignore serialization, identifiers and logs; retain group roles and geometry."""
    anchors, members = geometry["target_ids"], geometry["subject_ids"]
    if (
        len(anchors) != 1
        or not members
        or any(k not in snapshot for k in anchors + members)
    ):
        return None

    center = snapshot[anchors[0]]["box"][0]

    def feature(key):
        p = snapshot[key]

        # A common translation, serialization noise and numeric spelling do not make new slices.
        def relative(v):
            return tuple(round(x - a, 6) or 0.0 for x, a in zip(v, center))

        return [relative(v) for v in [*p["box"], p["position"]]]

    return digest([feature(anchors[0]), sorted(digest(feature(k)) for k in members)])


def _close(a, b):
    return len(a) == len(b) and all(
        math.isclose(x, y, abs_tol=1e-5, rel_tol=0) for x, y in zip(a, b)
    )


def explained_moves(before: dict, after: dict, ids: set, actions: list) -> list | None:
    """Credit a window only if its moves explain every changed world-space group pose."""
    if not ids or before.keys() != ids or after.keys() != ids:
        return None
    moved = []
    for key in sorted(ids):
        old, new = before[key], after[key]
        if old == new:
            continue
        if old["shape"] != new["shape"]:
            return None
        delta = [b - a for a, b in zip(old["position"], new["position"])]
        if not _close(delta[2:], [0]) or _close(delta[:2], [0, 0]):
            return None
        for a, b in zip(old["box"], new["box"]):
            if not _close([y - x for x, y in zip(a, b)], delta):
                return None
        history = [m for m in actions if key in m.objects]
        if not history or any(
            m.tool_name != "move_furniture_tool" or m.arguments.get("yaw") is not None
            for m in history
        ):
            return None
        last = history[-1]
        requested = [last.arguments.get(k) for k in ("x", "y")]
        if not all(type(x) in (int, float) for x in requested) or not _close(
            requested, new["position"][:2]
        ):
            return None
        for field in ("position", "new_position"):
            if field in last.response and last.response[field] is not None:
                pos = last.response[field]
                if not isinstance(pos, dict):
                    return None
                returned = [pos.get(k) for k in ("x", "y", "z")]
                if not all(type(x) in (int, float) for x in returned) or not _close(
                    returned, new["position"]
                ):
                    return None
        moved.append(key)
    return moved or None
