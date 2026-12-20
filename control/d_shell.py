"""Certify layered wall material and apertures from oriented, closed SDF solids."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from shapely.geometry import GeometryCollection, LineString, Polygon, box
from shapely.ops import unary_union

from scenesmith.scene_expert.slow_memory.opsd.schema import check

EMPTY = GeometryCollection()


def _layers(triangles: np.ndarray) -> list[tuple]:
    """Integrate actual horizontal faces. A hollow mesh never fills its bounding box."""
    import trimesh

    vertices, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=indices.reshape(-1, 3), process=False
    )
    check(
        mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0,
        "unsupported open or unoriented shell mesh",
    )
    levels = {}
    for face in triangles:
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        check(np.linalg.norm(normal) > 0, "degenerate shell triangle")
        if np.ptp(face[:, 2]) == 0:
            entry, exit_faces = levels.setdefault(float(face[0, 2]), ([], []))
            (entry if normal[2] < 0 else exit_faces).append(Polygon(face[:, :2]))
        else:
            check(
                abs(normal[2]) <= 16 * np.finfo(float).eps * np.linalg.norm(normal),
                "unsupported sloping shell surface",
            )
    check(len(levels) >= 2, "empty shell slices")
    solid = EMPTY
    layers = []
    heights = sorted(levels)
    for i, height in enumerate(heights):
        if i and not solid.is_empty:
            layers.append((heights[i - 1], height, solid))
        entering, leaving = (unary_union(p) for p in levels[height])
        check(
            solid.covers(leaving) or leaving.is_empty, "unmatched upper shell surface"
        )
        residual = solid.difference(leaving)
        check(residual.intersection(entering).area == 0, "overlapping shell surfaces")
        solid = residual.union(entering)
    check(solid.is_empty and layers, "unclosed shell slice")
    return layers


def _band(axis: int, perpendicular: tuple, along: tuple):
    p, q = sorted(perpendicular)
    a, b = along
    return box(a, p, b, q) if axis == 1 else box(p, a, q, b)


def prove(shell: dict, room: dict, rect: tuple, lanes, eps: float) -> list[str]:
    """Check every side and open vertical slab against independent visual and collision material."""
    depth, height = room["wall_thickness"], room["wall_height"]
    check(depth > 2 * eps and height > 2 * eps, "unresolved wall thickness or height")
    area = box(*rect)
    walls = {
        "south": (1, rect[1], 1),
        "north": (1, rect[3], -1),
        "west": (0, rect[0], 1),
        "east": (0, rect[2], -1),
    }
    bands = {}
    holes = []
    ids = set()
    gates = []
    for side, (axis, edge, inward) in walls.items():
        u = 1 - axis
        bands[side] = _band(axis, (edge, edge - inward * depth), (rect[u], rect[u + 2]))
    for o in room["openings"]:
        side = o["wall_direction"]
        kind = o["opening_type"]
        check(
            side in walls and kind in {"door", "open", "window"},
            "unsupported boundary opening",
        )
        axis, edge, inward = walls[side]
        u = 1 - axis
        start, end, center = map(
            np.asarray, (o["wall_start"], o["wall_end"], o["center_world"])
        )
        # The native sweep starts at the leading edge and adds half the width.
        # Both directed walls and their reversed representations must locate the
        # exact aperture certified by the visual and collision solids.
        offset = o["position_along_wall"]
        w = o["width"]
        check(
            type(offset) in (int, float)
            and type(w) in (int, float)
            and 0 <= offset < float("inf")
            and 2 * eps < w < float("inf"),
            "unbound opening",
        )
        z = o["sill_height"]
        h = o["height"]
        along = (center[u] - w / 2, center[u] + w / 2)
        left, right = sorted((start[u], end[u]))
        normal = o.get("wall_inward_normal")
        key = o["opening_id"]
        check(
            key
            and key not in ids
            and h > 2 * eps
            and 0 <= z < z + h <= height + eps
            and (kind == "window" or z == 0)
            and center.shape == (3,)
            and abs(center[2] - (z + h / 2)) <= eps
            and all(abs(p[axis] - edge) <= eps for p in (start, end, center))
            and offset + w <= right - left + eps
            and abs(abs(center[u] - start[u]) - (offset + w / 2)) <= eps
            and rect[u] <= left <= along[0]
            and along[1] <= right <= rect[u + 2]
            and (not normal or (normal[axis] == inward and normal[u] == 0)),
            "unbound opening",
        )
        ids.add(key)
        hole = _band(axis, (edge, edge - inward * depth), along)
        # SceneSmith renders OPEN connections to the ceiling regardless of the nominal height.
        holes.append((side, z, height if kind == "open" else z + h, hole))
        if kind != "window":
            inside = _band(axis, (edge, edge + inward * depth), along)
            if kind == "open" and w >= right - left - eps:
                threshold = LineString(
                    [(a, edge) if axis == 1 else (edge, a) for a in along]
                )
                check(
                    not lanes.intersection(inside).buffer(-eps).is_empty
                    and lanes.intersection(threshold).length > 2 * eps,
                    "detached open boundary",
                )
            else:
                check(
                    lanes.buffer(eps, join_style=2).covers(inside),
                    "passage misses entrance",
                )
            gates.append(key)
    check(gates, "no opening evidence")
    breaks = {0.0, height, *(x for _, lo, hi, _ in holes for x in (lo, hi))}
    for role, pieces in shell.items():
        solids = [layer for piece in pieces for layer in _layers(piece)]
        floor = unary_union(
            [shape for lo, hi, shape in solids if abs(hi) <= eps and lo < 0]
        )
        check(floor.covers(area.buffer(-eps)), "unverified " + role + " floor")
        levels = sorted(
            breaks | {x for lo, hi, _ in solids for x in (lo, hi) if 0 < x < height}
        )
        for low, high in pairwise(levels):
            mid = (low + high) / 2
            material = unary_union([s for lo, hi, s in solids if lo < mid < hi])
            check(
                not area.buffer(-eps).intersects(material),
                "unsupported interior " + role + " shell",
            )
            for side, band in bands.items():
                aperture = unary_union(
                    [s for name, lo, hi, s in holes if name == side and lo < mid < hi]
                )
                required = band.difference(aperture)
                check(
                    required.is_empty
                    or material.buffer(eps, join_style=2).covers(required),
                    f"missing {role} wall {side} at {mid:g} m",
                )
                check(
                    aperture.is_empty or not material.intersects(aperture.buffer(-eps)),
                    f"blocked {role} opening {side} at {mid:g} m",
                )
    return sorted(gates)
