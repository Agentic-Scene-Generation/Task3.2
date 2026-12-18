"""Evidence for upright, rigid, metre-scale D parents. Unknown frames fail closed."""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from scenesmith.scene_expert.slow_memory.opsd.schema import check, digest


def _file(root: Path, folder: Path, name: str, pins: dict) -> Path:
    check(
        isinstance(name, str)
        and name
        and not Path(name).is_absolute()
        and not any(x in name for x in (":", "%", "?", "#", "\\")),
        "local geometry required",
    )
    path = folder / name
    check(
        path.resolve(strict=True) == path
        and path.is_relative_to(root)
        and path.is_file(),
        "external geometry reference",
    )
    value = digest(path.read_bytes())
    check(
        pins.setdefault(path.relative_to(root).as_posix(), value) == value,
        "asset drift",
    )
    return path


def _mesh(root: Path, path: Path, pins: dict) -> np.ndarray:
    """Flatten all instances after node transforms, then convert Y-up GLTF to Z-up."""
    import trimesh

    data = path.read_bytes()
    suffix = path.suffix.lower()
    check(suffix in {".obj", ".gltf", ".glb"}, "unsupported mesh format")
    if suffix == ".obj":
        for line in data.decode("utf-8-sig").splitlines():
            parts = line.strip().split()
            if parts and parts[0] == "mtllib":
                # Material file directives are not resolved by the geometric reader.
                check(len(parts) == 2, "ambiguous material")
                material = _file(root, path.parent, parts[1], pins)
                for term in material.read_text(encoding="utf-8-sig").splitlines():
                    words = term.split()
                    if words and (
                        words[0].lower().startswith("map_")
                        or words[0].lower() in {"bump", "disp", "decal", "norm", "refl"}
                    ):
                        check(len(words) == 2, "ambiguous texture")
                        _file(root, material.parent, words[1], pins)
    else:
        if suffix == ".glb":
            magic, ver, total, n, tag = struct.unpack_from("<4sIII4s", data)
            check(
                (magic, ver, total, tag) == (b"glTF", 2, len(data), b"JSON"),
                "GLB header",
            )
            doc = json.loads(data[20 : 20 + n])
        else:
            doc = json.loads(data)
        check(
            len(doc.get("scenes", [])) == 1
            and not doc.get("animations")
            and not doc.get("skins")
            and not doc.get("extensionsRequired")
            and not any(node.get("extensions") for node in doc.get("nodes", []))
            and not any(
                prim.get("targets") or prim.get("mode", 4) != 4
                for mesh in doc["meshes"]
                for prim in mesh["primitives"]
            ),
            "unsupported GLTF frame",
        )
        for item in doc["buffers"] + doc.get("images", []):
            uri = item.get("uri", "")
            if uri and not uri.startswith("data:"):
                _file(root, path.parent, uri, pins)
    scene = trimesh.load_scene(
        io.BytesIO(data),
        file_type=suffix[1:],
        resolver=trimesh.resolvers.FilePathResolver(str(path)),
        process=False,
        skip_materials=True,
        allow_remote=False,
    )
    points = []
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        mesh = scene.geometry[key]
        check(
            isinstance(mesh, trimesh.Trimesh)
            and len(mesh.faces)
            and np.isfinite(matrix).all()
            and np.array_equal(matrix[3], [0, 0, 0, 1])
            and abs(np.linalg.det(matrix[:3, :3])) > 0,
            "ambiguous child",
        )
        pts = trimesh.transform_points(mesh.vertices, matrix)
        if suffix != ".obj":
            pts = pts[:, [0, 2, 1]] * [1, -1, 1]
        points.append(pts)
    check(points and np.isfinite(np.vstack(points)).all(), "empty or invalid mesh")
    return np.vstack(points)


def _numbers(value: str, n: int) -> np.ndarray:
    array = np.array([float(k) for k in value.split()])
    check(len(array) == n and np.isfinite(array).all(), "invalid SDF numbers")
    return array


def _pose(element: ET.Element) -> np.ndarray:
    import trimesh

    pose = element.find("pose")
    if pose is None:
        return np.eye(4)
    check(
        not pose.attrib and len(element.findall("pose")) == 1,
        "relative or ambiguous SDF pose",
    )
    xyzrpy = _numbers(pose.text, 6)
    transform = trimesh.transformations.euler_matrix(*xyzrpy[3:])
    transform[:3, 3] = xyzrpy[:3]
    return transform


def _parts(root: Path, path: Path, pins: dict) -> dict:
    """Resolve every rigid visual and collision shape in the same link frame."""
    import trimesh

    xml = ET.fromstring(path.read_bytes())
    nodes = list(xml.iter())
    models = xml.findall("model")
    check(
        len(models) == 1
        and not any(t.tag in ("include", "joint", "frame", "plugin") for t in nodes)
        and len(list(xml.iter("model"))) == 1
        and np.array_equal(_pose(models[0]), np.eye(4)),
        "unsupported SDF model",
    )
    links = models[0].findall("link")
    check(
        len(links) == 1 and np.array_equal(_pose(links[0]), np.eye(4)),
        "unsupported link frame",
    )
    for tag in nodes:
        if tag.tag in {
            "uri",
            "albedo_map",
            "normal_map",
            "metalness_map",
            "roughness_map",
            "emissive_map",
            "ambient_occlusion_map",
        }:
            _file(root, path.parent, tag.text.strip(), pins)
    result = {}
    for role in ("visual", "collision"):
        entries = []
        for part in links[0].findall(role):
            shape = part.find("geometry")
            check(
                shape is not None
                and len(shape) == 1
                and len(part.findall("geometry")) == 1,
                "ambiguous shape",
            )
            transform = _pose(part)
            primitive = shape[0]
            if primitive.tag == "mesh":
                check(
                    all(k.tag in {"uri", "scale"} for k in primitive)
                    and len(primitive.findall("uri")) == 1
                    and len(primitive.findall("scale")) <= 1,
                    "unsupported SDF mesh",
                )
                uri = primitive.findtext("uri").strip()
                meshfile = _file(root, path.parent, uri, pins)
                scale = _numbers(primitive.findtext("scale", "1 1 1"), 3)
                check((scale > 0).all(), "mesh scale")
                vertices = _mesh(root, meshfile, pins) * scale
            elif primitive.tag == "box":
                size = _numbers(primitive.findtext("size"), 3)
                check((size > 0).all(), "invalid SDF box")
                vertices = trimesh.creation.box(extents=size).vertices
            else:
                raise ValueError("unsupported SDF shape")
            entries.append(trimesh.transform_points(vertices, transform))
        check(bool(entries), "missing SDF " + role)
        result[role] = entries
    return result


def _extent(vertices: np.ndarray) -> np.ndarray:
    return np.array([vertices.min(axis=0), vertices.max(axis=0)])


def _verify(row: dict, actual: np.ndarray, eps: float, reason: str) -> None:
    stated = np.array([row["bbox_min"], row["bbox_max"]], dtype=float)
    check(
        stated.shape == (2, 3)
        and row["scale_factor"] == 1
        and np.isfinite(stated).all()
        and np.max(np.abs(stated - actual)) <= eps,
        reason,
    )


def measure(root: Path, site: dict, pins: dict, eps: float) -> tuple[dict, dict]:
    """Measure instead of trusting either declaration. No implicit rescaling or recentering."""
    boxes = {}
    records = {}
    for k, row in site["assets"].items():
        check(
            row["object_id"] == k
            and row["object_type"] == "furniture"
            and row["transform"]
            == {"translation": [0.0, 0.0, 0.0], "rotation_wxyz": [1.0, 0.0, 0.0, 0.0]},
            "noncanonical asset",
        )
        file = _file(root, root, row["geometry_path"], pins)
        model = _file(root, root, row["sdf_path"], pins)
        points = _mesh(root, file, pins)
        actual = _extent(points)
        # GLTF uses binary32. Bound coordinate representation independently of task tolerance.
        quant = (
            0.0
            if file.suffix.lower() == ".obj"
            else float(np.spacing(np.float32(np.abs(actual).max())))
        )
        tol = min(eps, 1e-7) + quant
        _verify(row, actual, tol, "mesh/catalog mismatch")
        lo, hi = actual
        check(
            (hi > lo).all()
            and abs(lo[2]) <= tol
            and np.max(abs(lo[:2] + hi[:2])) <= 2 * tol,
            "unsupported object pivot",
        )
        geometry = _parts(root, model, pins)
        visual = _extent(np.vstack(geometry["visual"]))
        collision = _extent(np.vstack(geometry["collision"]))
        check(np.max(abs(visual - actual)) <= tol, "SDF visual mismatch")
        check(
            (collision[0] >= lo - tol).all() and (collision[1] <= hi + tol).all(),
            "collision outside visual envelope",
        )
        envelope = np.maximum.reduce([abs(actual), abs(visual), abs(collision)]).max(
            axis=0
        )
        boxes[k] = envelope.tolist()
        records[k] = {
            "mesh": actual.tolist(),
            "visual": visual.tolist(),
            "collision": collision.tolist(),
            "vertices": len(points),
            "roundoff": tol,
            "frame": "metres_z_up_link",
            "axis": "xyz" if file.suffix.lower() == ".obj" else "x,-z,y",
        }
    by_path = {x["geometry_path"]: k for k, x in site["assets"].items()}
    for name, obj in site["room"]["objects"].items():
        if obj["object_type"] in {"wall", "floor"}:
            check(
                obj["sdf_path"] == site["room"]["room_geometry"]["sdf_path"],
                "unbound shell",
            )
            continue
        k = by_path.get(obj["geometry_path"])
        check(
            k
            and obj["object_id"] == name
            and obj["object_type"] == "furniture"
            and obj["sdf_path"] == site["assets"][k]["sdf_path"],
            "unbound placed instance",
        )
        _verify(
            obj,
            np.asarray(records[k]["mesh"]),
            records[k]["roundoff"],
            "mesh/instance mismatch",
        )
    return boxes, records


def entrances(
    root: Path, room: dict, pins: dict, rect: tuple, passages: tuple, eps: float
) -> list[str]:
    """Verify connections with positive width against both actual shell representations."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    shell = _parts(root, _file(root, root, room["sdf_path"], pins), pins)
    area = box(*rect)
    lanes = unary_union([box(*r) for r in passages])
    check(
        area.covers(lanes)
        and lanes.geom_type == "Polygon"
        and lanes.buffer(-eps).geom_type == "Polygon"
        and not lanes.buffer(-eps).is_empty,
        "outside or disconnected passage",
    )
    xmin, ymin, xmax, ymax = rect
    walls = {
        "south": (1, ymin, 1.0),
        "north": (1, ymax, -1.0),
        "west": (0, xmin, 1.0),
        "east": (0, xmax, -1.0),
    }
    gates = {}
    for door in room["openings"]:
        if door["opening_type"] not in ("door", "open"):
            continue
        check(door["wall_direction"] in walls, "opening direction")
        axis, value, sign = walls[door["wall_direction"]]
        u = 1 - axis
        start, end = np.array(door["wall_start"]), np.array(door["wall_end"])
        center = np.asarray(door["center_world"], dtype=float)
        width = door["width"]
        check(
            width > 2 * eps
            and door["height"] > 0
            and door["sill_height"] == 0
            and center.shape == (3,)
            and abs(center[2] - door["height"] / 2) <= eps
            and door["height"] <= room["wall_height"] + eps
            and rect[u] <= min(start[u], end[u])
            and max(start[u], end[u]) <= rect[u + 2]
            and abs(center[axis] - value) <= eps
            and abs(start[axis] - value) <= eps
            and abs(end[axis] - value) <= eps
            and abs(abs(center[u] - start[u]) - door["position_along_wall"]) <= eps
            and min(start[u], end[u]) <= center[u] - width / 2
            and max(start[u], end[u]) >= center[u] + width / 2,
            "unbound door",
        )
        normal = door.get("wall_inward_normal")
        check(
            not normal or (normal[axis] == sign and normal[u] == 0),
            "foreign inward direction",
        )
        depth = room["wall_thickness"]
        check(depth > eps, "invalid wall thickness")
        p, q = center[:2].copy(), center[:2].copy()
        p[u] -= width / 2 - eps
        q[u] += width / 2 - eps
        p[axis] -= sign * depth
        q[axis] += sign * depth
        gate = box(*p, *q)
        check(lanes.covers(gate.intersection(area)), "passage misses entrance")
        key = door["opening_id"]
        check(key and key not in gates, "duplicate door")
        gates[key] = (gate, door["height"])
    check(bool(gates), "no opening evidence")
    for pieces in shell.values():
        floors = []
        for piece in pieces:
            lo, hi = _extent(piece)
            if abs(hi[2]) <= eps and lo[2] < 0:
                from itertools import product

                check(
                    len(piece) == 8
                    and set(map(tuple, piece))
                    == set(product(*zip(lo, hi, strict=True))),
                    "unsupported floor",
                )
                floors.append(box(*lo[:2], *hi[:2]))
                continue
            obstacle = box(*lo[:2], *hi[:2])
            for gate, height in gates.values():
                check(
                    hi[2] <= eps
                    or lo[2] >= height - eps
                    or not obstacle.intersects(gate),
                    "door blocked by shell",
                )
            check(
                hi[2] <= eps
                or lo[2] >= room["wall_height"] - eps
                or not area.buffer(-eps).intersects(obstacle),
                "unsupported interior shell",
            )
        check(
            floors and unary_union(floors).covers(area.buffer(-eps)), "unverified floor"
        )
    return sorted(gates)


def distinct(options: tuple, limits: object) -> None:
    """Reject equivalent groups even with repeated assets and permuted rows."""
    from scipy.optimize import linear_sum_assignment

    for i, a in enumerate(options):
        for b in options[:i]:
            costs = np.array(
                [
                    [
                        int(
                            left.asset != right.asset
                            or math.hypot(left.x - right.x, left.y - right.y)
                            > 2 * limits.uncertainty_m
                            or abs(math.remainder(left.yaw_deg - right.yaw_deg, 360.0))
                            > 2 * limits.uncertainty_deg
                        )
                        for right in b
                    ]
                    for left in a
                ]
            )
            check(
                len(a) == len(b) and costs[linear_sum_assignment(costs)].sum() > 0,
                "duplicate or indistinguishable option",
            )


def competition(fixed: dict, boxes: dict, options: dict, geo: object) -> dict:
    """One-sided exclusion certificate. Nonpositive slack is inconclusive."""
    a, t = (
        np.asarray(fixed[k]["matrix"]).reshape(4, 4)[:2, 3]
        for k in (geo.partner, geo.table)
    )
    b = 2 * t - a
    radius = math.hypot(*boxes[fixed[geo.partner]["asset"]][:2])
    slack = {}
    for key, group in options.items():
        slack[key] = min(
            math.dist(b, (p["matrix"][3], p["matrix"][7]))
            - (
                2 * geo.limits.max_error_m
                + radius
                + math.hypot(*boxes[p["asset"]][:2])
                + 6 * geo.limits.uncertainty_m
            )
            for p in group
        )
    return {
        "slack_m": slack,
        "direct_collision_excluded": min(slack.values()) > 0,
        "whole_prompt": "UNASSESSED",
    }
