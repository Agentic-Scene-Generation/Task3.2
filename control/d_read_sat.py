"""Blind D reader 1. Analytic projections of upright boxes in metres."""

import itertools
import json
import math

SPEC: dict = {}


def _box(row: dict) -> tuple:
    m = row["matrix"]
    if (
        row["scale"] != 1
        or not all(math.isfinite(x) for x in m)
        or (
            (m[2], m[6], *m[8:11], *m[12:])
            != (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            or abs(m[0] ** 2 + m[4] ** 2 - 1) > 1e-12
            or abs(m[0] - m[5]) + abs(m[1] + m[4]) > 1e-12
        )
    ):
        raise ValueError("unsupported transform")
    return (
        (m[3], m[7]),
        ((m[0], m[4]), (m[1], m[5])),
        SPEC["boxes"][row["asset"]],
        m[11],
    )


def _dot(u: tuple, v: tuple) -> float:
    return u[0] * v[0] + u[1] * v[1]


def _radius(b: tuple, n: tuple) -> float:
    return sum(b[2][i] * abs(_dot(b[1][i], n)) for i in range(2))


def _gap(a: tuple, b: tuple) -> float:
    d = (a[0][0] - b[0][0], a[0][1] - b[0][1])
    return max(abs(_dot(d, n)) - _radius(a, n) - _radius(b, n) for n in a[1] + b[1])


def _guard(margin: float, err: float) -> bool | None:
    return None if abs(margin) <= err else margin > 0


def _safety(boxes: list) -> dict:
    limits = SPEC["geometry"]["limits"]
    err = limits["uncertainty_m"]
    lanes = [
        (((x + X) / 2, (y + Y) / 2), ((1, 0), (0, 1)), ((X - x) / 2, (Y - y) / 2))
        for x, y, X, Y in SPEC["geometry"]["passages"]
    ]
    x, y, X, Y = SPEC["bounds"]
    margins = []
    for b in boxes:
        px, py = b[0]
        margins.extend(
            (
                min(px - x, X - px) - _radius(b, (1, 0)),
                min(py - y, Y - py) - _radius(b, (0, 1)),
                SPEC["height"] - b[2][2] - b[3],
            )
        )
    return {
        "collision": _guard(
            min(
                (_gap(a, b) for a, b in itertools.combinations(boxes, 2)),
                default=math.inf,
            ),
            err,
        ),
        "support": _guard(limits["floor_error_m"] - max(abs(b[3]) for b in boxes), err),
        "passage": _guard(min(_gap(a, b) for a in boxes for b in lanes), err),
        "constraints": _guard(min(margins), err),
    }


def _pair(a: tuple, b: tuple, t: tuple) -> bool | None:
    g = SPEC["geometry"]
    tol = g["limits"]
    dx, dy = (b[0][i] - a[0][i] for i in (0, 1))
    norm = math.hypot(dx, dy)
    if norm <= tol["uncertainty_m"]:
        return None
    front = []
    u, v = g["local_front"]
    for chair, sign in [(a, 1), (b, -1)]:
        x, y = chair[1]
        direction = (u * x[0] + v * y[0], u * x[1] + v * y[1])
        cosine = sign * _dot(direction, (dx, dy)) / norm
        front.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))
    center = math.dist(tuple((a[0][i] + b[0][i]) / 2 for i in (0, 1)), t[0])
    values = (
        _guard(tol["facing_deg"] - max(front), tol["uncertainty_deg"]),
        _guard(tol["max_error_m"] - center, tol["uncertainty_m"]),
    )
    return False if False in values else None if None in values else True


def dispositions(raw: bytes) -> dict:
    """Certify each registered alternative against the current physical state."""
    live = [
        _box(o)
        for o in json.loads(raw)["objects"]
        if o["asset"] not in ("wall", "floor")
    ]
    return {
        k: _safety(live + [_box(v) for v in group])
        for k, group in SPEC["options"].items()
    }


def read(raw: bytes, phase: str) -> dict | None:
    """Read geometry only. Each witness is a complete alternative, never one object."""
    snap = json.loads(raw)
    rows = {o["identity"]: o for o in snap["objects"]}
    fixed = SPEC["fixed"]
    g = SPEC["geometry"]
    if len(rows) != len(snap["objects"]) or phase not in (
        "initial",
        "transition",
        "instant",
        "delivery",
    ):
        return None
    if any(rows.get(k) != o for k, o in fixed.items()):
        return {
            "state": snap["state"],
            "target": None,
            "retained": False,
            "survivors": None,
            "guards": {
                "collision": None,
                "quantity": False,
                "support": None,
                "constraints": None,
                "passage": None,
            },
        }
    extras = set(rows) - set(fixed)
    if any(rows[k]["asset"] not in SPEC["boxes"] for k in extras):
        return None
    try:
        shapes = {
            k: _box(o) for k, o in rows.items() if o["asset"] not in ("wall", "floor")
        }
        seats = [
            shapes[k]
            for k in extras
            if rows[k]["asset"] == SPEC["obligation"]["required_asset"]
        ]
        live = list(shapes.values())
        guards = _safety(live)
        guards["quantity"] = len(seats) <= 1
        target = (
            _pair(shapes[g["partner"]], seats[0], shapes[g["table"]])
            if len(seats) == 1
            else False
        )
        kept = []
        for pin, group in sorted(SPEC["options"].items()):
            checks = _safety(live + [_box(o) for o in group]).values()
            if False in checks:
                continue
            if None in checks:
                kept = None
                break
            kept.append(pin)
        return {
            "state": snap["state"],
            "guards": guards,
            "target": target,
            "retained": target,
            "survivors": None if kept is None else tuple(kept),
        }
    except (KeyError, ValueError, ArithmeticError):
        return None
