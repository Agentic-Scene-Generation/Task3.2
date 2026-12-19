"""Blind D reader 2. Transform explicit corners and test polygon relations."""

import json
import math
from itertools import combinations

import numpy as np
from shapely.geometry import Polygon, box

SPEC: dict = {}
MEASURED: dict = {}


def _footprint(item: dict) -> tuple:
    pose = np.asarray(item["matrix"]).reshape(4, 4)
    if (
        item["scale"] != 1
        or not np.all(np.isfinite(pose))
        or not np.array_equal(pose[[2, 3], :3], [[0, 0, 1], [0, 0, 0]])
        or not np.array_equal(pose[:, 2], [0, 0, 1, 0])
        or pose[3, 3] != 1
    ):
        raise ValueError("not upright")
    rotation = pose[:2, :2]
    if np.linalg.det(rotation) <= 0 or not np.allclose(
        rotation.T @ rotation, np.eye(2), atol=1e-12, rtol=0
    ):
        raise ValueError("not rigid")
    w, h, height = MEASURED[item["asset"]]
    pts = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    polygon = Polygon(pts @ rotation.T + pose[:2, 3])
    return polygon, pose[2, 3], pose[2, 3] + height


def _both(values: list) -> bool | None:
    if False in values:
        return False
    return None if None in values else True


def _disjoint(a: Polygon, b: Polygon, epsilon: float) -> bool | None:
    if a.distance(b) > epsilon:
        return True
    # Inset the intersection only to bound numerical ambiguity, not to allow a collision.
    if not a.intersection(b).buffer(-epsilon / 2).is_empty:
        return False
    return None


def _checks(items: list) -> dict:
    geometry = SPEC["geometry"]
    limits = geometry["limits"]
    eps = limits["uncertainty_m"]
    ground = box(*SPEC["bounds"])
    lanes = [box(*p) for p in geometry["passages"]]
    polygons = []
    supports = []
    inside = []
    for obj in items:
        p, z, top = _footprint(obj)
        polygons.append(p)
        dz = abs(z)
        limit = limits["floor_error_m"]
        supports.append(None if abs(dz - limit) <= eps else bool(dz < limit))
        if not ground.buffer(eps, join_style=2).covers(p) or top > SPEC["height"] + eps:
            inside.append(False)
        elif (
            ground.buffer(-eps, join_style=2).contains(p) and top < SPEC["height"] - eps
        ):
            inside.append(True)
        else:
            inside.append(None)
    return {
        "support": _both(supports),
        "constraints": _both(inside),
        "collision": _both(
            [_disjoint(a, b, eps) for a, b in combinations(polygons, 2)]
        ),
        "passage": _both([_disjoint(p, lane, eps) for lane in lanes for p in polygons]),
    }


def _facing(existing: dict, new: dict, table: dict) -> bool | None:
    g = SPEC["geometry"]
    tol = g["limits"]
    a, b, t = [
        np.asarray(item["matrix"]).reshape(4, 4) for item in (existing, new, table)
    ]
    offset = np.linalg.norm(a[:2, 3] + b[:2, 3] - 2 * t[:2, 3]) / 2
    axis = b[:2, 3] - a[:2, 3]
    if np.linalg.norm(axis) <= tol["uncertainty_m"]:
        return None
    deviations = []
    for chair, line in ((a, axis), (b, -axis)):
        front = chair[:2, :2] @ np.asarray(g["local_front"])
        deviations.append(
            abs(
                math.degrees(
                    math.atan2(front[0] * line[1] - front[1] * line[0], front @ line)
                )
            )
        )
    return _both(
        [
            None
            if abs(offset - tol["max_error_m"]) <= tol["uncertainty_m"]
            else bool(offset < tol["max_error_m"]),
            None
            if abs(max(deviations) - tol["facing_deg"]) <= tol["uncertainty_deg"]
            else max(deviations) < tol["facing_deg"],
        ]
    )


def dispositions(raw: bytes) -> dict:
    """Certify each registered alternative against the current physical state."""
    live = [o for o in json.loads(raw)["objects"] if o["asset"] in SPEC["boxes"]]
    return {k: _checks(live + group) for k, group in SPEC["options"].items()}


def read(raw: bytes, phase: str) -> dict | None:
    """Recompute the hard constraints and every mutually exclusive alternative."""
    frame = json.loads(raw)
    if phase not in {"instant", "delivery", "initial", "transition"}:
        return None
    live = list(reversed(frame["objects"]))
    if len({o["identity"] for o in live}) != len(live):
        return None
    remain = SPEC["fixed"].copy()
    newcomers = []
    shapes = []
    for item in live:
        if item["identity"] in remain:
            if item == remain[item["identity"]]:
                del remain[item["identity"]]
        elif item["asset"] in SPEC["boxes"]:
            newcomers.append(item)
        else:
            return None
        if item["asset"] in SPEC["boxes"]:
            shapes.append(item)
    if remain:
        return {
            "state": frame["state"],
            "target": None,
            "retained": False,
            "survivors": None,
            "guards": {
                "collision": None,
                "quantity": False,
                "support": None,
                "passage": None,
                "constraints": None,
            },
        }
    try:
        extra = [
            o for o in newcomers if o["asset"] == SPEC["obligation"]["required_asset"]
        ]
        flags = _checks(shapes)
        flags["quantity"] = len(extra) < 2
        geo = SPEC["geometry"]
        target = (
            _facing(
                SPEC["fixed"][geo["partner"]], extra[0], SPEC["fixed"][geo["table"]]
            )
            if len(extra) == 1
            else False
        )
        kept = {
            key: _both(list(_checks(group + shapes).values()))
            for key, group in SPEC["options"].items()
        }
        return {
            "state": frame["state"],
            "target": target,
            "retained": target,
            "guards": flags,
            "survivors": None
            if None in kept.values()
            else tuple(sorted(k for k, v in kept.items() if v)),
        }
    except (ValueError, KeyError, ArithmeticError):
        return None
