"""Opt-in SceneExpert floor geometry for offline decision forks. No model client."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .obligations import References

from shapely import affinity
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from .responses_wire import digest, parse, require

TOOL = "observe_floor_geometry"
VERSION = "astra.public_floor.v2"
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
        item["description"] = obj.description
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


def _audit_landing(before: dict, post: dict, roles: dict, rules: dict) -> dict:
    """Measure actual support intervals without calling the text parser or projector."""
    sid, aid = roles["subject"], roles["anchor"]
    fixed = post["objects"][aid]
    x, y = fixed["front"]
    frame = [y, -x, x, y, 0.0, 0.0]

    def shape(scene: dict, key: str) -> Polygon:
        poly = Polygon(scene["objects"][key]["footprint"])
        return affinity.affine_transform(poly, frame)

    anchor, actual, old = shape(post, aid), shape(post, sid), shape(before, sid)
    gap = actual.bounds[1] - anchor.bounds[3]
    lateral = actual.centroid.x - anchor.centroid.x
    overlap = min(actual.bounds[2], anchor.bounds[2]) - max(
        actual.bounds[0], anchor.bounds[0]
    )
    require(
        not rules["blocked"]
        and not rules["locked"]
        and gap > EPS
        and gap + EPS >= (rules["minimum"] or 0.0)
        and overlap > EPS
        and (not rules["centered"] or abs(lateral) <= EPS),
        "unmet landing obligation",
    )
    obstacles = {k: shape(post, k) for k in post["objects"] if k != sid}
    barriers = [
        affinity.affine_transform(Polygon(t["footprint"]), frame)
        for t in post["walls"] + post["openings"]
    ]
    require(
        all(actual.disjoint(p) for p in [*obstacles.values(), *barriers]),
        "blocked landing",
    )
    neighbors = {}
    for key in rules["beside"]:
        peer = obstacles[key]
        left, low, right, high = peer.bounds
        require(
            (
                max(old.bounds[2], actual.bounds[2]) < left
                or min(old.bounds[0], actual.bounds[0]) > right
            )
            and min(high, actual.bounds[3]) - max(low, actual.bounds[1]) > EPS
            and actual.distance(peer) <= old.distance(peer) + EPS
            and all(
                actual.union(peer).convex_hull.disjoint(p)
                for p in [*barriers, *(v for k, v in obstacles.items() if k != key)]
            ),
            "lost adjacency",
        )
        neighbors[key] = actual.distance(peer)
    return dict(gap_m=gap, lateral_m=lateral, neighbors_m=neighbors, overlap_m=overlap)


class GeometrySession:
    """One scene and serial tool stream. Attach only to an offline fork."""

    def __init__(self, scene: Any, cfg: Any) -> None:
        from agents import FunctionTool

        self.scene, self.cfg = scene, cfg
        self.epoch = 0
        self.last = None
        self.used = set()
        self._issued = self._pending = None
        self.writes: list[dict] = []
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
        self.last = self._issued = self._pending = None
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

    def discard_selection(self) -> None:
        """An incomplete or superseding public prefix must not leave a valid prior move."""
        self._issued = self._pending = None

    def decide(
        self,
        packet: dict,
        cid: str,
        report: dict,
        terms: tuple,
        *,
        issue: bool = True,
        refs: References | None = None,
    ) -> dict:
        """Issue only an action computed from the current, verified observation."""
        self._pending = self._issued = None
        roles = report["bindings"]
        snap = self.verify(packet, cid, roles, report["state"]["output"])
        result = project(snap, roles, terms, report["public_task"], refs=refs)
        if result["action"] == "move":
            from copy import deepcopy

            selected = result["choices"][result["program"]]
            self._pending = self.last, deepcopy(result), roles.copy()
            if issue:
                self.select_frozen(result["frozen"], selected["id"])
        return result

    def select_frozen(self, frozen: str, candidate: str) -> None:
        """The ordinary ticket can authorize only the program."""
        item, self._pending = self._pending, None
        self._issued = None
        require(
            item and item[0] == self.last and item[1]["frozen"] == frozen,
            "unissued selection",
        )
        view = item[1]
        selected = view["choices"][view["program"]]
        require(candidate == selected["id"], "unissued selection")
        self._issued = (*item, selected, None, None)

    def arm_fixture(self, batch: Any, arm: str) -> None:
        """Only the sealed mock executor may authorize a different frozen action."""
        from .blind import BlindBatch

        item, self._pending = self._pending, None
        self._issued = None
        require(
            type(batch) is BlindBatch and item and item[0] == self.last,
            "unissued fixture",
        )
        label, receipt = batch.claim(self, arm, item[1])
        self._issued = (*item, item[1]["choices"][label], batch, receipt)

    def _consume(self) -> tuple:
        ticket, stamp = self._issued, self.last
        self.epoch += 1
        self.last = self._issued = self._pending = None
        return ticket, stamp

    def checked_move(self, tool: Any) -> Any:
        """Consume on first attempt, including malformed requests and stale scenes."""
        require(tool.name == "move_furniture_tool", "not a native move")

        async def invoke(ctx: Any, arguments: str) -> Any:
            ticket, stamp = self._consume()
            row = dict(
                call=ctx.tool_call_id,
                tool=tool.name,
                origin="checked_program",
                epoch=self.epoch,
                accepted=False,
                executed=False,
                delivery=None,
            )
            self.writes.append(row)
            require(
                ticket and stamp and ticket[0] == stamp, "unissued or stale projection"
            )
            _, view, roles, selected, executor, receipt = ticket
            pre, frozen = view["pre"], view["frozen"]
            from .provider import current

            runtime = current()
            if executor is not None:
                executor.consume(self, runtime, receipt, selected)
                row.update(origin="checked_fixture", selection=receipt)
            elif runtime is not None:
                require(
                    "selection" not in getattr(runtime, "repair", {}),
                    "unissued fixture dispatch",
                )
            row.update(
                unit="m", signed_args=selected["args"], constraints=view["constraints"]
            )
            row.update(
                pre=pre,
                frozen=frozen,
                candidate=selected["id"],
                expected=digest(selected["args"]),
            )
            args = parse(arguments)
            row["sent_args"] = args
            row["sent"] = digest(args)
            require(row["expected"] == row["sent"], "unissued parameters")
            before = _scene(self.scene, self.cfg)
            require(digest(before) == pre, "stale projection")
            row["accepted"] = True
            raw = await tool.on_invoke_tool(ctx, arguments)
            reply = parse(raw)
            post = _scene(self.scene, self.cfg)
            row.update(post=digest(post), reply=digest(reply))
            sid = args["object_id"]

            def protected(frame: dict) -> dict:
                return {
                    k: v
                    for k, v in frame.items()
                    if k not in ("state", "objects", "reach")
                } | {"objects": {k: v for k, v in frame["objects"].items() if k != sid}}

            landed = post["objects"][sid]
            old = before["objects"][sid]
            row["unchanged"] = digest(protected(before)) == digest(protected(post))
            row["landed"] = landed["origin"]
            if reply.get("success") is not True:
                require(row["post"] == pre, "failed move changed state")
                return raw
            require(
                reply.get("object_id") == sid
                and row["unchanged"]
                and landed["floor_contact"]
                and landed["description"] == old["description"]
                and landed["immutable"] == old["immutable"]
                and landed["local_offset"] == old["local_offset"]
                and math.dist(landed["vertical"], old["vertical"]) <= EPS
                and math.dist(landed["front"], old["front"]) <= EPS
                and math.dist(landed["origin"][:2], [args["x"], args["y"]]) <= EPS
                and Polygon(landed["footprint"]).hausdorff_distance(
                    Polygon(selected["footprint"])
                )
                <= EPS
                and post["reach"]["components"] == 1,
                "unreconciled native landing",
            )
            row["measured"] = _audit_landing(before, post, roles, view["rules"])
            row["executed"] = True
            return raw

        return replace(tool, on_invoke_tool=invoke)

    def guard_write(self, tool: Any, *, unchecked_fixture: bool = False) -> Any:
        """Default native moves to checked dispatch. Only explicit negative controls bypass."""
        if tool.name == "move_furniture_tool" and not unchecked_fixture:
            return self.checked_move(tool)

        async def invoke(ctx: Any, arguments: str) -> Any:
            self._consume()
            self.writes.append(
                dict(
                    origin="unchecked_control",
                    tool=tool.name,
                    call=ctx.tool_call_id,
                    epoch=self.epoch,
                    delivery=None,
                )
            )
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
    return [Point(cut.coords[0]), Point(cut.coords[-1])]


def _same_position(a: dict, b: dict) -> bool:
    """Mirror np.allclose(current, attempted, atol=1e-6) in the native move tool."""
    return all(abs(a[k] - b[k]) <= 1e-6 + 1e-5 * abs(b[k]) for k in ("x", "y"))


def project(
    snap: dict,
    roles: dict,
    terms: tuple,
    prompt: str,
    *,
    refs: References | None = None,
) -> dict:
    """Freeze admissible fixed-yaw floor proposals before consulting any history.

    The candidate space is sampled, not a proof of global feasibility. Ordinary
    front requires a positive axial gap and overlapping lateral projections.
    """
    from .obligations import compile_floor

    objects = snap["objects"]
    rules = compile_floor(prompt, terms, objects, refs=refs)
    sid, aid = roles["subject"], roles["anchor"]
    s, a = objects[sid], objects[aid]
    result = dict(
        action="abstain",
        choices={},
        fallback="hold",
        missing=[],
        interval=None,
        bounds=snap["room"],
        access=dict(robot_width=snap["robot_width"], openings=snap["openings"]),
        anchor_origin=a["origin"][:2],
        support={k: v["floor_contact"] for k, v in objects.items()},
        pre=digest(snap),
        rules=rules,
        constraints=digest([rules, roles, snap["version"]]),
        delivery=None,
        pending=["operation_face", "stability", "final_access", "deferred_obligations"],
        original=dict(object_id=sid, x=s["origin"][0], y=s["origin"][1], yaw=None),
    )

    def reject(*reasons: str) -> dict:
        return dict(result, missing=list(reasons))

    if rules["blocked"]:
        return reject(*rules["blocked"])
    if not all(result["support"].values()):
        return reject("unsupported_or_immutable")
    if snap["reach"]["components"] != 1:
        return reject("uncertain_access")
    room = Polygon(snap["room"])
    shapes = {k: Polygon(v["footprint"]) for k, v in objects.items()}
    moving, anchor = shapes[sid], shapes[aid]
    fixed = [Polygon(w["footprint"]) for w in snap["walls"]] + [
        v for k, v in shapes.items() if k != sid
    ]
    blocked = fixed + [Polygon(z["footprint"]) for z in snap["openings"]]
    fx, fy = a["front"]
    ax, ay = anchor.centroid.coords[0]
    sx, sy = moving.centroid.coords[0]

    def axial(x: float, y: float) -> float:
        return (x - ax) * fx + (y - ay) * fy

    def side(x: float, y: float) -> float:
        return (x - ax) * fy - (y - ay) * fx

    def span(shape: Polygon, axis: Any) -> tuple:
        values = [axis(x, y) for x, y in shape.exterior.coords]
        return min(values), max(values)

    old, lateral = axial(sx, sy), side(sx, sy)
    bottom, top = span(moving, axial)
    half = (top - bottom) / 2
    width = (span(moving, side)[1] - span(moving, side)[0]) / 2
    edge = span(anchor, axial)[1]
    margin = span(anchor, side)[1] + width
    gap = rules["minimum"]
    if gap is not None and not math.isfinite(gap):
        return reject("clearance_m/nonfinite")
    lower = edge + half + (gap or 0.0)
    result.update(
        gap_source="public_clause" if gap is not None else "interior_or_observed",
        minimum_gap_m=gap,
        depth=2 * half,
        initial_lateral=lateral,
        initial_gap=bottom - edge,
    )

    # Protect observed adjacency: keep side and positive side-face overlap,
    # never increase edge distance or allow another footprint between the pair.
    def adjacent(shape: Polygon, peer: Polygon) -> bool:
        lo, hi = span(shape, axial)
        u, v = span(peer, axial)
        left, right = span(shape, side)
        l, r = span(peer, side)
        old_left, old_right = span(moving, side)
        return (
            min(hi, v) - max(lo, u) > EPS
            and ((right < l and old_right < l) or (left > r and old_left > r))
            and shape.distance(peer) <= moving.distance(peer) + EPS
            and not any(
                p.intersects(shape.union(peer).convex_hull)
                for p in blocked
                if not p.equals(peer)
            )
        )

    neighbors = [shapes[k] for k in rules["beside"]]
    if any(not adjacent(moving, p) for p in neighbors):
        return reject("beside/unverified_initial_adjacency")
    # Project obstacle extrema into the anchor frame. Each open side interval
    # yields a representative ray. Current lateral offset is evaluated first.
    sides = [0.0]
    if not rules["centered"]:
        breaks = {-margin, margin, 0.0}
        for poly in [room, *blocked]:
            # Rotating coincident floor boundaries may add non-corner
            # vertices during intersection. They must not seed extra rays.

            ring = list(poly.exterior.coords)[:-1]
            for i, v in enumerate(ring):
                if (
                    Point(v).distance(
                        LineString([ring[i - 1], ring[(i + 1) % len(ring)]])
                    )
                    <= EPS
                ):
                    continue
                for x in (side(*v) - width, side(*v) + width):
                    if abs(x) < margin:
                        breaks.add(x)
        cuts = sorted(breaks)
        sides = [
            lateral,
            0.0,
            *((l + r) / 2 for l, r in zip(cuts, cuts[1:]) if r - l > EPS),
        ]
    checked = []
    for x in dict.fromkeys(sides):
        if abs(x) >= margin - EPS:
            continue
        center = (ax + x * fy, ay - x * fx)
        events = _events(center, (fx, fy), moving, room, blocked, lower)
        if not events:
            continue
        # The last event is where the translated footprint clears the
        # entire original axial span. It imposes no lower bound on the task.
        samples = {lower, old, old + 2 * half}
        for left, right in zip(events, events[1:]):
            if right - left > EPS:
                samples.add((left + right) / 2)
        for distance in sorted(samples):
            if distance + EPS < lower or distance > events[-1]:
                continue
            dx, dy = center[0] + distance * fx - sx, center[1] + distance * fy - sy
            args = dict(
                object_id=sid, x=s["origin"][0] + dx, y=s["origin"][1] + dy, yaw=None
            )
            hold = _same_position(result["original"], args)
            if hold:
                dx = dy = 0.0
                args = result["original"].copy()
            elif rules["locked"] or s["immutable"]:
                continue
            shape = affinity.translate(moving, dx, dy)
            actual = span(shape, axial)[0] - edge
            current = side(*shape.centroid.coords[0])
            if (
                actual <= EPS
                or actual + EPS < (gap or 0.0)
                or abs(current) >= margin - EPS
                or (rules["centered"] and abs(current) > EPS)
                or not room.covers(shape)
                or any(shape.intersects(p) for p in blocked)
                or any(not adjacent(shape, p) for p in neighbors)
            ):
                continue
            reach = _free(room, snap["robot_width"], fixed + [shape])
            if reach["components"] != 1:
                continue
            checked.append(
                dict(
                    action="hold" if hold else "move",
                    args=args,
                    gap=actual,
                    lateral=current,
                    travel=math.hypot(dx, dy),
                    reach=reach,
                    footprint=_vertices(shape),
                    neighbors={k: shape.distance(shapes[k]) for k in rules["beside"]},
                )
            )
    if not checked:
        return reject(
            "fixed/conflicting_move"
            if s["immutable"] or rules["locked"]
            else (
                "beside/no_preserving_position"
                if neighbors
                else "no_verified_projection"
            )
        )
    checked.sort(
        key=lambda v: (
            round(v["travel"], 12),
            round(abs(v["lateral"] - lateral), 12),
            round(v["lateral"], 12),
            round(v["gap"], 12),
        )
    )
    choices = result["choices"]
    for v in checked:
        if any(_same_position(v["args"], p["args"]) for p in choices.values()):
            continue
        v["id"] = digest([result["pre"], result["constraints"], v])
        label = "projection" if not choices else f"alternative_{len(choices)}"
        choices[label] = v

    # Object-only retrieval key in the anchor frame. No room coordinates,
    # labels or continuation data. The fixture adapter requires exact matches.
    def descriptor(shape: Polygon) -> list:
        lo, hi = span(shape, side)
        b, t = span(shape, axial)
        return [
            round(v / (2 * half), 6)
            for v in ((lo + hi) / 2, (b + t) / 2, hi - lo, t - b)
        ]

    result["relative"] = [
        descriptor(moving),
        descriptor(anchor),
        sorted(descriptor(poly) for k, poly in shapes.items() if k not in (sid, aid)),
    ]
    result.update(
        action=choices["projection"]["action"],
        checked=len(checked),
        frozen=digest(choices),
        program="projection",
    )
    return result
