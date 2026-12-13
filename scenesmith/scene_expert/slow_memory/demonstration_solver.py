"""Public observation only. Exact closed intervals on a one-centimetre lattice."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

QUERY = "get_current_scene_state"
MOVE = "move_furniture_tool"
Span = tuple[int, int]
Face = Literal["+x", "-x", "+y", "-y"]


class Transfer(BaseModel):
    """Public, local-frame faces and required clear handoff aperture in cm."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    cart: Face
    ports: tuple[Face, Face]
    receivers: tuple[Face, Face] | None = None
    min_distance: int = Field(ge=0)
    max_distance: int = Field(gt=0)
    width: int = Field(gt=0)
    clearance: int = Field(ge=0)
    specification: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_distance(self) -> "Transfer":
        if self.max_distance < self.min_distance or not self.specification.strip():
            raise ValueError("unbound transfer dimensions")
        return self


class Contract(BaseModel):
    """Explicitly observable envelope and endpoint constraints in centimetres."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    task: str = Field(min_length=1)
    target: str = Field(pattern=r"^[a-zA-Z0-9_]+$")
    axis: Literal["x", "y"]
    track: int
    room: tuple[int, int, int, int]
    stations: tuple[str, str]
    opposite: tuple[str, str] | None = None
    radius: int = Field(gt=0)
    aisle: Span
    door: tuple[int, int, int, int]
    gap: int = Field(ge=1)
    margin: int = Field(ge=0)
    centred_upright: bool
    unloaded: bool
    continuous: bool
    transfer: Transfer | None = Field(default=None, exclude_if=lambda x: x is None)

    @model_validator(mode="after")
    def check_domain(self) -> "Contract":
        """Require a real reserved area and distinct station identities."""
        ids = self.stations + (self.opposite or ())
        if self.transfer and bool(self.opposite) != bool(self.transfer.receivers):
            raise ValueError("each receiving surface needs a declared face")
        if len(set(ids)) != len(ids) or self.aisle[0] >= self.aisle[1]:
            raise ValueError("ambiguous stations or aisle")
        for i in (0, 2):
            if not self.room[i] <= self.door[i] < self.door[i + 1] <= self.room[i + 1]:
                raise ValueError("invalid door envelope")
        return self

    def instruction(self) -> str:
        """Expose every input used by the solver, with no construction metadata."""
        return (
            "Select the unique item described by target. Meet this service contract. Geometry in cm, room and door "
            "are [xmin,xmax,ymin,ymax]. Align the target centre along axis to within "
            "radius of either station centre. Other coordinate must equal track. "
            "If opposite is specified, align to both members of the same indexed pair, between them. "
            "Keep the full open aisle (axis interval) and door sweep box clear. "
            "Keep all other objects fixed and all footprints inside the room with "
            "at least gap axis separation between objects. Preserve support and yaw. "
            "Use centred upright bounds only if certified and only move an unloaded "
            "target. Use integer cm endpoints with margin inside feasible intervals. "
            "Keep a compliant layout. Tools use absolute metres and degrees.\n"
            + (
                "Transfer requires facing local faces rotated by yaw. Cart faces port, "
                "its reverse faces the paired receiver. On each side require inclusive "
                "normal distance limits and one straight unobstructed strip of width "
                "plus clearance on both lateral edges, excluding the door and intervening footprints.\n"
                if self.transfer
                else ""
            )
            + self.model_dump_json()
        )


def cm(value: float) -> int:
    """Reject unobservable precision rather than silently rounding it away."""
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("invalid dimension")
    v = value * 100
    if abs(v - round(v)) > 1e-6:
        raise ValueError("outside cm lattice")
    return round(v)


def footprints(obs: dict) -> dict[str, tuple[int, int, int, int, int]]:
    """Project certified centred quarter-turn assets into world bounds."""
    if (
        obs["success"] is not True
        or type(obs["furniture_count"]) is not int
        or len(obs["objects"]) != obs["furniture_count"]
    ):
        raise ValueError("incomplete observation")
    boxes = {}
    for item in obs["objects"]:
        key = item["object_id"]
        dims = item["dimensions"]
        yaw = item["rotation_degrees"]
        if (
            not isinstance(key, str)
            or not key
            or key in boxes
            or type(yaw) not in (float, int)
            or yaw % 90
        ):
            raise ValueError("unknown identity or orientation")
        width, depth = cm(dims["width"]), cm(dims["depth"])
        if min(width, depth, cm(dims["height"])) <= 0 or width % 2 or depth % 2:
            raise ValueError("unsupported envelope")
        if yaw % 180:
            width, depth = depth, width
        boxes[key] = (
            cm(item["position_x"]),
            cm(item["position_y"]),
            width // 2,
            depth // 2,
            int(yaw),
        )
    return boxes


def subtract(span: Span, blocked: list[Span]) -> list[Span]:
    """Subtract closed intervals, retaining feasible boundary contacts."""
    start, end = span
    parts = []
    for left, right in sorted(blocked):
        if left > end:
            break
        if start < left:
            parts.append((start, left - 1))
        start = max(start, right + 1)
    if start <= end:
        parts.append((start, end))
    return parts


def _aperture(task: Contract, boxes: dict, target: str, index: int, u: int) -> bool:
    """Subtract obstacle shadows on the tangent line using public footprints."""
    spec = task.transfer
    i = int(task.axis == "y")
    j = 1 - i
    t = boxes[target]

    def facing(face: Face, yaw: int) -> int:
        axis = (("+x", "+y", "-x", "-y").index(face) + yaw // 90) % 4
        return (1 if axis < 2 else -1) if axis % 2 == j else 0

    direction = facing(spec.cart, t[4])
    if not direction:
        return False
    sides = [(task.stations[index], spec.ports[index], direction)]
    if task.opposite:
        sides.append((task.opposite[index], spec.receivers[index], -direction))
    for name, face, sign in sides:
        s = boxes[name]
        if facing(face, s[4]) != -sign:
            return False
        near = t[j] + sign * t[j + 2]
        far = s[j] - sign * s[j + 2]
        if not spec.min_distance <= sign * (far - near) <= spec.max_distance:
            return False
        low, high = sorted((near, far))
        start = max(u - t[i + 2], s[i] - s[i + 2])
        end = min(u + t[i + 2], s[i] + s[i + 2])
        shadows = [
            (b[i] - b[i + 2], b[i] + b[i + 2])
            for k, b in boxes.items()
            if k not in {target, name}
            and b[j] - b[j + 2] < high
            and b[j] + b[j + 2] > low
        ]
        if task.door[2 * j] < high and task.door[2 * j + 1] > low:
            shadows.append(task.door[2 * i : 2 * i + 2])
        # These are continuous lengths, not counts of inclusive lattice points.
        needed = spec.width + 2 * spec.clearance
        for l, r in sorted(shadows):
            if min(l, end) - start >= needed:
                break
            start = max(start, r)
        else:
            if end - start < needed:
                return False
    return True


def solve(task: Contract, observation: dict | None) -> dict:
    """Return a necessary observation, one canonical public move, keep or abstain."""
    if not task.centred_upright or not task.unloaded:
        return dict(kind="unobservable")
    if observation is None:
        return dict(kind="query", name=QUERY, arguments={})
    try:
        boxes = footprints(observation)
        i = int(task.axis == "y")
        j = 1 - i
        (target_id,) = [
            o["object_id"]
            for o in observation["objects"]
            if o["description"] == task.target
        ]
        target = boxes[target_id]
        zones = []
        for idx, name in enumerate(task.stations):
            station = boxes[name]
            a, b = station[i] - task.radius, station[i] + task.radius
            if task.opposite:
                other = boxes[task.opposite[idx]]
                if (station[j] - task.track) * (other[j] - task.track) >= 0:
                    continue
                a, b = max(a, other[i] - task.radius), min(b, other[i] + task.radius)
            if a <= b:
                zones.append((a, b))
    except (KeyError, TypeError, ValueError, OverflowError):
        return dict(kind="unobservable")
    origin, width, depth = target[i], target[i + 2], target[j + 2]
    lo, hi = task.room[2 * i : 2 * i + 2]
    bottom, top = task.room[2 * j : 2 * j + 2]
    if (
        target[j] != task.track
        or not bottom + depth <= task.track <= top - depth
        or (task.transfer and task.continuous)
    ):
        return dict(kind="out_of_domain")
    blocked = [(task.aisle[0] - width + 1, task.aisle[1] + width - 1)]
    door = task.door
    if task.track + depth > door[2 * j] and task.track - depth < door[2 * j + 1]:
        blocked.append((door[2 * i] - width + 1, door[2 * i + 1] + width - 1))
    for key, box in boxes.items():
        if (
            key != target_id
            and abs(task.track - box[j]) < depth + box[j + 2] + task.gap
        ):
            extent = width + box[i + 2] + task.gap
            blocked.append((box[i] - extent + 1, box[i] + extent - 1))
    spans = []
    for left, right in subtract((lo + width, hi - width), blocked):
        if task.continuous and not left <= origin <= right:
            continue
        for lower, upper in sorted(zones):
            a, b = max(left, lower), min(right, upper)
            if a <= b:
                if spans and a <= spans[-1][1] + 1:
                    spans[-1][1] = max(spans[-1][1], b)
                else:
                    spans.append([a, b])
    if task.transfer:
        filtered = []
        for a, b in spans:
            for u in range(a, b + 1):
                # Alignment and aperture must belong to the same port pair.
                if not any(
                    abs(u - boxes[k][i]) <= task.radius
                    and (
                        not task.opposite
                        or abs(u - boxes[task.opposite[n]][i]) <= task.radius
                    )
                    and _aperture(task, boxes, target_id, n, u)
                    for n, k in enumerate(task.stations)
                ):
                    continue
                if filtered and filtered[-1][1] + 1 == u:
                    filtered[-1][1] = u
                else:
                    filtered.append([u, u])
        spans = filtered
    if any(a <= origin <= b for a, b in spans):
        return dict(kind="keep", intervals=spans)
    candidates = [
        (min(x - a, b - x), -abs(x - origin), -x, x)
        for a, b in spans
        if b - a >= 2 * task.margin
        for x in {(a + b) // 2, (a + b + 1) // 2}
    ]
    if not candidates:
        return dict(kind="no_candidate", intervals=spans)
    x = max(candidates)[-1]
    xy = [task.track / 100, task.track / 100]
    xy[i] = x / 100
    return dict(
        kind="move",
        intervals=spans,
        name=MOVE,
        arguments=dict(object_id=target_id, x=xy[0], y=xy[1], yaw=target[4]),
    )
