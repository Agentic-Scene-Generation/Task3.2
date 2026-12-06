"""Native 477 mesh measurements for a frozen two-dimensional approach model."""

from __future__ import annotations

import math
from pathlib import Path

from scenesmith.scene_expert.group_source import _asset_manifest


def find_routes(start, bounds, obstacles, seats, radius, slack):
    """Find grid witnesses, then let the consumer verify each entire polyline."""
    from collections import deque
    import numpy as np
    import shapely as sh
    from shapely.geometry import LineString

    x, y, t = bounds
    step = 0.04
    xx, yy = np.meshgrid(np.arange(-x + t, x - t, step), np.arange(-y + t, y - t, step))
    points = sh.points(xx, yy)
    clear = sh.distance(points, obstacles) >= radius + step / 2 + 1e-5

    def xy(node):
        return [float(xx[node]), float(yy[node])]

    seeds = []
    near = (
        (xx >= start[0] + radius)
        & (xx <= start[0] + radius + 0.18)
        & (abs(yy - start[1]) < 0.11)
    )
    for node in zip(*np.where(clear & near)):
        line = LineString([start, xy(node)])
        if line.distance(obstacles) >= radius:
            seeds.append((line.length, node))
    if not seeds:
        return {}
    first = min(seeds)[1]
    parent, queue = {first: None}, deque([first])
    while queue:
        i, j = queue.popleft()
        for v, w in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            node = (v, w)
            if (
                0 <= v < clear.shape[0]
                and 0 <= w < clear.shape[1]
                and clear[node]
                and node not in parent
            ):
                parent[node] = (i, j)
                queue.append(node)
    routes = {}
    for seat, shape in seats.items():
        dist = sh.distance(points, shape)
        end = next((q for q in parent if dist[q] <= radius + slack), None)
        if end is not None:
            path = []
            while end is not None:
                path.append(xy(end))
                end = parent[end]
            routes[seat] = [list(start), *reversed(path)]
    return routes


def world_triangles(path: Path, obj: dict):
    """Transform the bounded native mesh into world-space triangles in metres."""
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    mesh = trimesh.load(path, force="mesh", process=False)
    vertices = mesh.vertices[:, [0, 2, 1]].copy()
    # Source meshes carry baked scale. Convert glTF Y-up to native Z-up.
    vertices[:, 1] *= -1
    if not (
        np.allclose(vertices.min(0), obj["bbox_min"], rtol=0, atol=1e-4)
        and np.allclose(vertices.max(0), obj["bbox_max"], rtol=0, atol=1e-4)
    ):
        raise ValueError("native mesh and object bounds differ")
    pose = obj["transform"]
    world = (
        Rotation.from_quat(np.roll(pose["rotation_wxyz"], -1)).apply(vertices)
        + pose["translation"]
    )
    if not np.isfinite(world).all() or not len(mesh.faces):
        raise ValueError("missing finite native mesh faces")
    return world[mesh.faces]


def upper_faces(rug_faces):
    import numpy as np

    return rug_faces[
        np.cross(rug_faces[:, 1] - rug_faces[:, 0], rug_faces[:, 2] - rug_faces[:, 0])[
            :, 2
        ]
        > 1e-12
    ]


def support_contacts(object_faces, top):
    """Signed world-Z gap to the highest upward face under each lowest mesh vertex."""
    import numpy as np

    # Interpolate the local rug top at each distinct lowest altar mesh vertex.
    vertices = object_faces.reshape(-1, 3)
    feet = np.unique(vertices[vertices[:, 2] <= vertices[:, 2].min() + 1e-6], axis=0)
    a, b, c = top[:, 0], top[:, 1] - top[:, 0], top[:, 2] - top[:, 0]
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    contact = []
    for v in feet:
        delta = v[:2] - a[:, :2]
        u = (delta[:, 0] * c[:, 1] - delta[:, 1] * c[:, 0]) / det
        w = (b[:, 0] * delta[:, 1] - b[:, 1] * delta[:, 0]) / det
        inside = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
        z = (a[:, 2] + u * b[:, 2] + w * c[:, 2])[inside]
        contact.append(
            dict(xyz=v.tolist(), gap_m=float(v[2] - z.max()) if z.size else None)
        )
    return contact


def measure(
    root: Path, plan: dict, raw: dict, rubric: dict, routes: dict | None
) -> dict:
    """Compute footprints, local contact samples and continuous route clearances."""
    import numpy as np
    import shapely as sh
    from shapely.geometry import LineString, Point, box
    from shapely.ops import nearest_points

    assets = plan["start"]["assets"]
    objects = raw["objects"]
    shapes, triangles = {}, {}
    for key, obj in objects.items():
        if obj.get("object_type") != "furniture":
            continue
        path = Path(obj["geometry_path"])
        if not path.is_absolute():
            room = Path(plan["start"]["state"]["path"]).parents[3]
            path = (root / room / path).resolve()
        # Isolated software banks can share the read-only checkout's native assets.
        base = next(
            (
                p
                for p in (root, Path(__file__).resolve().parents[2])
                if path.is_relative_to(p) and path.relative_to(p).as_posix() in assets
            ),
            None,
        )
        if base is None:
            raise ValueError("geometry is outside the frozen furniture asset manifest")
        if any(
            assets.get(k) != sha for k, sha in _asset_manifest(base, {path}).items()
        ):
            raise ValueError("native furniture mesh dependency changed")
        faces = world_triangles(path, obj)
        nz = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])[:, 2]
        shapes[key] = sh.union_all(sh.polygons(faces[np.abs(nz) > 1e-12, :, :2]))
        triangles[key] = faces
    seats = rubric["seat_ids"]
    anchor, altar = rubric["rug_id"], rubric["altar_id"]
    rug_faces = triangles[anchor]
    top = upper_faces(rug_faces)
    carpet = sh.union_all(sh.polygons(top[:, :, :2]))
    use = {}
    for key in seats:
        shape = shapes[key]
        center = shape.centroid
        edge = nearest_points(center, carpet.boundary)[1]
        dist = center.distance(edge)
        if dist <= 1e-12:
            # The nearest-boundary normal is undefined on the boundary, but the ratio is exactly zero.
            ratio = 0.0
        else:
            axis = (np.array(edge.coords[0]) - np.array(center.coords[0])) / dist
            half = np.ptp(np.asarray(shape.convex_hull.exterior.coords) @ axis) / 2
            ratio = (dist if carpet.covers(center) else -dist) / half
        use[key] = dict(
            signed_half_widths=float(ratio),
            overlap=float(np.clip(shape.intersection(carpet).area / shape.area, 0, 1)),
        )
    contact = support_contacts(triangles[altar], top)
    altar_info = dict(
        center_offset_m=shapes[altar].centroid.distance(carpet.centroid),
        overlap=float(
            np.clip(shapes[altar].intersection(carpet).area / shapes[altar].area, 0, 1)
        ),
        pose=objects[altar]["transform"],
        contacts=contact,
    )
    room = raw["room_geometry"]
    doors = [o for o in room["openings"] if o["opening_type"] == "door"]
    if (
        len(doors) != 1
        or doors[0]["opening_id"] != rubric["door_id"]
        or doors[0]["wall_direction"] != "west"
        or doors[0]["sill_height"] != 0
        or room.get("footprint_vertices")
    ):
        raise ValueError("unsupported 477 door or floor geometry")
    door = doors[0]
    x, y = room["width"] / 2, room["length"] / 2
    t = room["wall_thickness"]
    start = tuple(door["center_world"][:2])
    if not math.isclose(start[0], -x, abs_tol=1e-6):
        raise ValueError("west door and room boundary disagree")
    lo, hi = start[1] - door["width"] / 2, start[1] + door["width"] / 2
    walls = [
        box(-x, -y, -x + t, lo),
        box(-x, hi, -x + t, y),
        box(x - t, -y, x, y),
        box(-x, y - t, x, y),
        box(-x, -y, x, -y + t),
    ]
    obstacles = sh.union_all(walls + [v for k, v in shapes.items() if k != anchor])
    walk = {}
    radius = rubric["disk_diameter_m"] / 2
    if routes is None:
        routes = find_routes(
            start,
            (x, y, t),
            obstacles,
            {k: shapes[k] for k in seats},
            radius,
            rubric["approach_slack_m"],
        )
    for key in seats:
        points = routes.get(key, [])
        row = dict(
            route_xy=points,
            portal_clearance_m=Point(start).distance(obstacles),
            door_width_m=door["width"],
            clearance_m=None,
            end_distance_m=None,
        )
        if points:
            if (
                not isinstance(points, list)
                or len(points) < 2
                or not all(
                    isinstance(v, list)
                    and len(v) == 2
                    and all(type(n) in (int, float) and math.isfinite(n) for n in v)
                    for v in points
                )
            ):
                raise ValueError("malformed approach route")
            line = LineString(points)
            if (
                tuple(points[0]) != start
                or not box(-x, -y, x, y).covers(line)
                or line.length <= 0
            ):
                raise ValueError(
                    "route leaves room or does not start at the assigned door"
                )
            row.update(
                clearance_m=line.distance(obstacles),
                end_distance_m=Point(points[-1]).distance(shapes[key]),
            )
        walk[key] = row
    return dict(use_region=use, altar=altar_info, walkway=walk)
