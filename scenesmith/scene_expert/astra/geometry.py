"""Opt-in SceneExpert floor geometry for offline decision forks. No model client."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import re
from typing import Any

from shapely import affinity
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiPoint, Polygon, box
from shapely.ops import unary_union

from .responses_wire import digest, parse, require

TOOL = "observe_floor_geometry"
VERSION = "astra.public_floor.v1"
EPS = 1e-8  # metre-scale numerical tolerance, not a task clearance
INVALID = (
    ValueError,
    AttributeError,
    TypeError,
    KeyError,
    IndexError,
    ArithmeticError,
    GEOSException,
)


def _vertices(poly: Polygon) -> list:
    require(poly.is_valid and poly.area > EPS and not poly.interiors, "invalid polygon")
    return [list(p) for p in poly.exterior.coords[:-1]]


def _body(obj: Any) -> dict:
    from scenesmith.agent_utils.reachability import _get_furniture_obb_2d

    lo, hi = obj.bbox_min, obj.bbox_max
    require(
        lo is not None
        and hi is not None
        and all(math.isfinite(v) for v in [*lo, *hi])
        and all(a < b for a, b in zip(lo, hi, strict=True)),
        "missing bounds",
    )
    matrix = obj.transform.rotation().matrix()
    require(math.dist(matrix[:, 2], [0, 0, 1]) < EPS, "tilt unsupported")
    origin = obj.transform.translation()
    return dict(
        origin=origin.tolist(),
        front=matrix[:2, 1].tolist(),
        local_offset=((lo + hi) / 2).tolist(),
        footprint=_vertices(_get_furniture_obb_2d(obj)),
        vertical=[float(origin[2] + v[2]) for v in (lo, hi)],
        immutable=bool(obj.immutable),
    )


def _free(room: Polygon, width: float, obstacles: list) -> dict:
    require(math.isfinite(width) and width > 0, "unknown robot width")
    radius = width / 2
    free = room.buffer(-radius).difference(
        unary_union([p.buffer(radius) for p in obstacles])
    )
    return dict(
        components=(
            0
            if free.is_empty
            else 1 if free.geom_type == "Polygon" else len(free.geoms)
        ),
        area_m2=free.area,
    )


def _scene(scene: Any, cfg: Any) -> dict:
    from scenesmith.agent_utils.furniture_layout_planning import (
        build_opening_aware_reservation_plan,
    )
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools

    g = scene.room_geometry
    boundary = Polygon(g.room_local_footprint_vertices)
    _vertices(boundary)
    require(g.floor is None or g.floor.object_type.value == "floor", "invalid floor")
    floor = _body(g.floor) if g.floor is not None else None
    room = boundary.intersection(Polygon(floor["footprint"])) if floor else boundary
    walls = [_body(w) for w in g.walls]
    require(walls, "unknown walls")
    reservations = build_opening_aware_reservation_plan(scene).zones
    require(len(reservations) == len(g.openings), "incomplete openings")
    zones = []
    for z in reservations:
        require(
            z.opening_type in ("door", "open", "window")
            and all(math.isfinite(v) for v in (*z.bounds_min, *z.bounds_max))
            and all(l < h for l, h in zip(z.bounds_min, z.bounds_max, strict=True)),
            "unknown opening",
        )
        zones.append(
            dict(
                kind=z.opening_type,
                id=str(z.zone_id),
                footprint=_vertices(box(*z.bounds_min[:2], *z.bounds_max[:2])),
            )
        )
    objects = {}
    for key, obj in scene.objects.items():
        require(
            str(key) == str(obj.object_id)
            and obj.object_type.value == "furniture"
            and obj.placement_info is None,
            "unsupported attachment",
        )
        item = _body(obj)
        item["floor_contact"] = (
            None
            if floor is None
            else abs(item["vertical"][0] - floor["vertical"][1]) <= EPS
            and room.covers(Polygon(item["footprint"]))
        )
        objects[str(key)] = item
    width = float(cfg.reachability.robot_width)
    return dict(
        version=VERSION,
        unit="m",
        state=digest(SceneTools(scene, cfg)._get_current_scene_impl()),
        room=_vertices(room),
        floor=floor,
        walls=walls,
        openings=zones,
        objects=objects,
        robot_width=width,
        reach=_free(
            room, width, [Polygon(o["footprint"]) for o in [*walls, *objects.values()]]
        ),
    )


class GeometrySession:
    """One scene and serial tool stream. Attach only to an offline fork."""

    def __init__(self, scene: Any, cfg: Any) -> None:
        from agents import FunctionTool

        self.scene, self.cfg = scene, cfg
        self.epoch = 0
        self.last = None
        self.used = set()
        self._issued = None
        self.tool = FunctionTool(
            name=TOOL,
            description="Read current floor contact, footprints, reservations and connectivity in metres.",
            params_json_schema=dict(
                type="object",
                properties={k: dict(type="string") for k in ("subject", "anchor")},
                required=["subject", "anchor"],
                additionalProperties=False,
            ),
            on_invoke_tool=self._invoke,
        )

    async def _invoke(self, ctx: Any, arguments: str) -> str:
        self.last = None
        try:
            cid = ctx.tool_call_id
            require(
                isinstance(cid, str) and cid and cid not in self.used,
                "invalid observation ID",
            )
            self.used.add(cid)
            roles = parse(arguments)
            snap = _scene(self.scene, self.cfg)
            require(
                set(roles) == {"subject", "anchor"}
                and len(set(roles.values())) == 2
                and set(roles.values()) <= set(snap["objects"]),
                "unknown roles",
            )
            packet = dict(
                call=cid, roles=roles, epoch=self.epoch, pre=digest(snap), scene=snap
            )
            self.last = digest(packet)
            return json.dumps(packet, allow_nan=False, sort_keys=True)
        except INVALID:
            return json.dumps(dict(unavailable=True, version=VERSION))

    def decide(self, packet: dict, cid: str, report: dict, terms: tuple) -> dict:
        """Issue only an action computed from the current, verified observation."""
        self._issued = None
        roles = report["bindings"]
        snap = self.verify(packet, cid, roles, report["state"]["output"])
        result = project(snap, roles, terms, report["public_task"])
        if result["action"] == "move":
            self._issued = (
                self.last,
                packet["pre"],
                digest(result["choices"]["projection"]["args"]),
            )
        return result

    def checked_move(self, tool: Any) -> Any:
        """Reject stale, changed or repeated proposals at the offline write boundary."""
        require(tool.name == "move_furniture_tool", "not a native move")
        wrapped = self.guard_write(tool)

        async def invoke(ctx: Any, arguments: str) -> Any:
            require(
                self.last
                and self._issued
                == (
                    self.last,
                    digest(_scene(self.scene, self.cfg)),
                    digest(parse(arguments)),
                ),
                "unissued or stale projection",
            )
            return await wrapped.on_invoke_tool(ctx, arguments)

        return replace(tool, on_invoke_tool=invoke)

    def guard_write(self, tool: Any) -> Any:
        """Wrap a mutating SDK tool so even an attempted write invalidates the read."""

        async def invoke(ctx: Any, arguments: str) -> Any:
            self.epoch += 1
            self.last = None
            return await tool.on_invoke_tool(ctx, arguments)

        return replace(tool, on_invoke_tool=invoke)

    def verify(self, packet: dict, cid: str, roles: dict, state: str) -> dict:
        """Check the issued receipt against both the public state and the live scene."""
        require(
            self.last
            and self.last == digest(packet)
            and packet["epoch"] == self.epoch
            and packet["call"] == cid
            and packet["roles"] == roles
            and packet["scene"]["state"] == state
            and packet["pre"] == digest(_scene(self.scene, self.cfg)),
            "stale or unbound geometry",
        )
        return packet["scene"]


def _events(
    origin: tuple,
    front: tuple,
    subject: Polygon,
    room: Polygon,
    blocked: list,
    lower: float,
) -> list:
    """Intersect a centered translation ray with edge minus footprint polygons.

    For a convex footprint S, touching segment E requires its center in E + (-S).
    Using every room edge separately preserves concavities and disconnected runs.
    """
    fx, fy = front
    length = max(math.dist(origin, q) for q in room.exterior.coords) + 1
    if lower > length:
        return []
    ray = LineString([origin, (origin[0] + length * fx, origin[1] + length * fy)])
    cx, cy = subject.centroid.coords[0]
    vertices = list(subject.exterior.coords)[:-1]
    events = {lower, length}
    for shape in [room, *blocked]:
        coords = list(shape.exterior.coords)
        for p, q in zip(coords, coords[1:]):
            region = MultiPoint(
                [(u + cx - x, v + cy - y) for u, v in (p, q) for x, y in vertices]
            ).convex_hull
            cut = ray.intersection(region)
            if not cut.is_empty:
                events.update(
                    ray.project(point)
                    for point in _endpoints(cut)
                    if ray.project(point) >= lower
                )
    return sorted(events)


def _endpoints(cut: Any) -> list:
    from shapely.geometry import Point

    return [Point(cut.coords[0]), Point(cut.coords[-1])]


def project(snap: dict, roles: dict, terms: tuple, prompt: str) -> dict:
    """Enumerate checked fixed-yaw projections for a fully parsed public clause."""
    result = dict(
        action="abstain",
        choices={},
        fallback="hold",
        missing=[],
        interval=None,
        bounds=snap["room"],
        support={k: v["floor_contact"] for k, v in snap["objects"].items()},
    )

    def reject(reason: str) -> dict:
        return dict(result, missing=[reason])

    # Do not silently drop other instructions or invent a numeric gap.
    match = re.fullmatch(
        r"(?:Place|Position|Move) (?:the |a )?"
        + re.escape(terms[0])
        + r" centered in front of (?:the )?"
        + re.escape(terms[1])
        + r"(?: with at least ([0-9]+(?:\.[0-9]+)?) m clearance)?\.?",
        prompt.strip(),
        re.I,
    )
    if not match:
        return reject("unresolved_public_constraints")
    sid, aid = roles["subject"], roles["anchor"]
    objects = snap["objects"]
    s, a = objects[sid], objects[aid]
    if not all(result["support"].values()) or s["immutable"]:
        return reject("unsupported_or_immutable")
    room = Polygon(snap["room"])
    moving = Polygon(s["footprint"])
    anchor = Polygon(a["footprint"])
    walls = [Polygon(w["footprint"]) for w in snap["walls"]]
    fixed = walls + [Polygon(o["footprint"]) for k, o in objects.items() if k != sid]
    blocked = fixed + [Polygon(z["footprint"]) for z in snap["openings"]]
    if snap["reach"]["components"] != 1:
        return reject("uncertain_access")
    fx, fy = a["front"]
    ax, ay = anchor.centroid.coords[0]
    sx, sy = moving.centroid.coords[0]

    def axial(x: float, y: float) -> float:
        return (x - ax) * fx + (y - ay) * fy

    old = axial(sx, sy)
    separation = min(axial(*v) for v in moving.exterior.coords) - max(
        axial(*v) for v in anchor.exterior.coords
    )
    # Without an explicit threshold, preserve an observed positive front gap.
    # Never infer a usable clearance from overlap or a future outcome.
    gap = float(match.group(1)) if match.group(1) else separation
    if not math.isfinite(gap) or gap <= 0:
        return reject("no_positive_gap")
    result["gap_source"] = "public_clause" if match.group(1) else "preserve_measured"
    lower = old + gap - separation
    events = _events((ax, ay), (fx, fy), moving, room, blocked, lower)
    samples = {lower, max(old, lower)}
    for left, right in zip(events, events[1:]):
        samples.update((left + EPS, right - EPS, (left + right) / 2))
    checked = []
    for distance in sorted(samples):
        if distance < lower or not events or distance > events[-1]:
            continue
        dx, dy = ax + distance * fx - sx, ay + distance * fy - sy
        shape = affinity.translate(moving, dx, dy)
        if not room.covers(shape) or any(shape.intersects(poly) for poly in blocked):
            continue
        actual = min(axial(*v) for v in shape.exterior.coords) - max(
            axial(*v) for v in anchor.exterior.coords
        )
        if actual + EPS < gap:
            continue
        reach = _free(room, snap["robot_width"], fixed + [shape])
        if reach["components"] != 1:
            continue
        args = dict(
            object_id=sid, x=s["origin"][0] + dx, y=s["origin"][1] + dy, yaw=None
        )
        checked.append(
            dict(
                args=args,
                gap=actual,
                travel=math.hypot(dx, dy),
                reach=reach,
                footprint=_vertices(shape),
            )
        )
    if not checked:
        return reject("no_verified_projection")
    checked.sort(key=lambda v: v["travel"])
    if checked[0]["travel"] <= EPS:
        return dict(result, action="hold")
    return dict(
        result,
        action="move",
        choices={"projection": checked[0]},
        checked=len(checked),
        minimum_gap_m=gap,
    )
