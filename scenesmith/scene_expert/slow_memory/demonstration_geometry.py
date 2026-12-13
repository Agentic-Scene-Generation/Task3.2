"""Generate procedural meshes and test native endpoints independently of the solver."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

from .demonstration_sources import Asset, State


def parts(asset: Asset) -> list[tuple]:
    """Solid pieces shared by mesh export and the Drake collision model (metres)."""
    w, d, h = asset.width / 100, asset.depth / 100, asset.height / 100
    if min(w, d, h) < 0.20:
        raise ValueError("unsupported asset dimensions")
    solids = [(0, 0, h - 0.025, w, d, 0.05)]
    if asset.kind == "rack":
        solids.extend(
            (s * (w - 0.04) / 2, 0, (h - 0.05) / 2, 0.04, d, h - 0.05) for s in (-1, 1)
        )
        solids.extend((0, 0, h * f, w - 0.08, d, 0.04) for f in (0.08, 0.36, 0.64))
    else:
        solids.extend(
            (
                i * (w - 0.06) / 2,
                j * (d - 0.06) / 2,
                (h - 0.05) / 2,
                0.06,
                0.06,
                h - 0.05,
            )
            for i, j in itertools.product((-1, 1), repeat=2)
        )
        if asset.kind == "cart":
            solids.append((0, 0, 0.09, w - 0.12, d, 0.04))
        if asset.kind == "press":
            solids.append((0, 0, (h - 0.05) / 2, w * 0.6, d * 0.6, h - 0.05))
    return solids


def mesh_file(asset: Asset, path: Path) -> Path:
    """Save a solid mesh; derive the native bounding box from the reloaded asset."""
    import trimesh

    pieces = [
        trimesh.creation.box(extents=p[3:]).apply_translation(p[:3])
        for p in parts(asset)
    ]
    trimesh.util.concatenate(pieces).export(path)
    return path


def measure_transfer(state: State, target: str, boxes: dict, poses: dict) -> list[dict]:
    """World-space mesh audit. Split projected faces at every obstacle edge."""
    import numpy as np

    c = state.contract
    spec = c.transfer
    i = int(c.axis == "y")
    j = 1 - i

    def normal(k, face):
        col = int(face[1] == "y")
        return poses[k][j][col] * (1 if face[0] == "+" else -1)

    def side(k, face, sign):
        a, b = boxes[target], boxes[k]
        direction = 1 if b[0][j] >= a[1][j] else -1
        near = a[int(direction > 0)][j]
        far = b[int(direction < 0)][j]
        gap = float(direction * (far - near))
        facing = bool(
            sign * normal(target, spec.cart) * direction > 1 - 1e-7
            and normal(k, face) * direction < -1 + 1e-7
        )
        lower, upper = sorted((near, far))
        left, right = max(a[0][i], b[0][i]), min(a[1][i], b[1][i])
        masks = []
        for key, (lo, hi) in [*boxes.items(), (None, (c.door[::2], c.door[1::2]))]:
            if key in (target, k) or lo[j] >= upper - 1e-5 or hi[j] <= lower + 1e-5:
                continue
            x, y = max(lo[i], left), min(hi[i], right)
            if y > x + 1e-5:
                masks.append((x, y))
        edges = sorted({left, right, *(v for m in masks for v in m)})
        width = run = 0.0
        if right > left:
            for x, y in zip(edges, edges[1:]):
                run = (
                    0.0
                    if any(lo < (x + y) / 2 < hi for lo, hi in masks)
                    else run + y - x
                )
                width = max(width, run)
        ok = bool(
            facing
            and spec.min_distance - 1e-5 <= gap <= spec.max_distance + 1e-5
            and width + 1e-5 >= spec.width + 2 * spec.clearance
            and abs(np.mean(a, axis=0)[i] - np.mean(b, axis=0)[i]) <= c.radius + 1e-5
        )
        return dict(
            port=k,
            facing=facing,
            distance_cm=gap,
            overlap_cm=float(max(0, right - left)),
            clear_cm=float(width),
            passed=ok,
        )

    results = []
    for n, k in enumerate(c.stations):
        sides = [side(k, spec.ports[n], 1)]
        if c.opposite:
            sides.append(side(c.opposite[n], spec.receivers[n], -1))
        results.append(dict(sides=sides, passed=all(s["passed"] for s in sides)))
    return results


def endpoint(state: State, scene) -> dict:
    """Use actual mesh vertices and transforms to remeasure all protected footprints."""
    import numpy as np
    import trimesh

    c = state.contract
    boxes, centres = {}, {}
    safe = set(scene.objects) == set(state.objects)
    (target,) = [k for k, v in state.objects.items() if v.description == c.target]
    axis = int(c.axis == "y")
    for name, obj in scene.objects.items():
        mesh = trimesh.load(obj.geometry_path, force="mesh", process=False)
        spec = state.objects[name]
        expected = np.array([spec.width, spec.depth, spec.height])
        if not np.allclose(
            mesh.extents * 100, expected, rtol=0, atol=1e-4
        ) or not np.allclose(mesh.bounds.mean(axis=0)[:2], 0, atol=1e-6):
            raise ValueError("non-centred or mis-sized mesh")
        transform = obj.transform.GetAsMatrix4()
        lo, hi = mesh.apply_transform(transform).bounds * 100
        xy = transform[:2, 3] * 100
        centres[name] = xy
        yaw = math.radians(spec.yaw)
        rotation = [
            [math.cos(yaw), -math.sin(yaw), 0],
            [math.sin(yaw), math.cos(yaw), 0],
            [0, 0, 1],
        ]
        safe &= bool(
            np.allclose(transform[:3, :3], rotation, atol=1e-7) and abs(lo[2]) < 1e-4
        )
        if name != target:
            safe &= bool(np.allclose(xy, [spec.x, spec.y], rtol=0, atol=1e-5))
        boxes[name] = (lo[:2], hi[:2])
        safe &= bool(
            np.all(lo[:2] >= np.array(c.room[::2]) - 1e-4)
            and np.all(hi[:2] <= np.array(c.room[1::2]) + 1e-4)
        )
        safe &= bool(
            np.any(hi[:2] <= np.array(c.door[::2]) + 1e-4)
            or np.any(lo[:2] >= np.array(c.door[1::2]) - 1e-4)
        )
        if name != target:
            safe &= bool(hi[axis] <= c.aisle[0] + 1e-4 or lo[axis] >= c.aisle[1] - 1e-4)
    for (lo, hi), (other_lo, other_hi) in itertools.combinations(boxes.values(), 2):
        safe &= bool(
            np.any(hi + c.gap <= other_lo + 1e-4)
            or np.any(other_hi + c.gap <= lo + 1e-4)
        )
    x, y = centres[target][[axis, 1 - axis]]
    lo, hi = boxes[target]
    goal = (
        abs(y - c.track) < 1e-5
        and min(abs(x - centres[s][axis]) for s in c.stations) <= c.radius + 1e-5
    )
    goal = bool(
        goal and (hi[axis] <= c.aisle[0] + 1e-4 or lo[axis] >= c.aisle[1] - 1e-4)
    )
    if c.opposite:
        goal &= any(
            abs(x - centres[o][axis]) <= c.radius + 1e-5
            and min(centres[o][1 - axis], centres[s][1 - axis])
            < y
            < max(centres[o][1 - axis], centres[s][1 - axis])
            and abs(x - centres[s][axis]) <= c.radius + 1e-5
            for o, s in zip(c.opposite, c.stations)
        )
    result = dict(
        goal=goal,
        safe=safe,
        poses={
            str(k): o.transform.GetAsMatrix4().tolist()
            for k, o in scene.objects.items()
        },
    )
    if c.transfer:
        result["transfer"] = measure_transfer(state, target, boxes, result["poses"])
        result["goal"] = bool(goal and any(p["passed"] for p in result["transfer"]))
    return result


def settle(state: State, poses: dict) -> dict:
    """Free-body gravity test with a separate load on the designated work surface."""
    import numpy as np
    from pydrake.all import (
        AddMultibodyPlantSceneGraph,
        Box,
        CoulombFriction,
        DiagramBuilder,
        RigidTransform,
        Simulator,
        SpatialInertia,
        ProximityProperties,
        AddContactMaterial,
        AddCompliantHydroelasticProperties,
        AddRigidHydroelasticProperties,
    )

    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, time_step=0.002)
    friction = CoulombFriction(0.9, 0.8)
    floor = ProximityProperties()
    AddContactMaterial(friction=friction, properties=floor)
    AddRigidHydroelasticProperties(0.5, floor)
    plant.RegisterCollisionGeometry(
        plant.world_body(),
        RigidTransform([0.0, 0.0, -0.05]),
        Box(20.0, 20.0, 0.1),
        "floor",
        floor,
    )
    bodies = {}

    def add(name: str, pose: RigidTransform, pieces: list) -> None:
        inertia = SpatialInertia.Zero()
        for p in pieces:
            inertia += SpatialInertia.SolidBoxWithDensity(500.0, *p[3:]).Shift(
                -np.array(p[:3])
            )
        body = plant.AddRigidBody(name, inertia)
        plant.SetDefaultFloatingBaseBodyPose(body, pose)
        for idx, p in enumerate(pieces):
            props = ProximityProperties()
            AddContactMaterial(friction=friction, properties=props)
            # A flat sample on a flat worktop needs a contact patch, not one point.
            if name == "test_load" or p[2] - p[5] / 2 <= 1e-8:
                AddCompliantHydroelasticProperties(0.04, 1e7, props)
            elif name == state.support and idx == 0:
                AddRigidHydroelasticProperties(0.04, props)
            plant.RegisterCollisionGeometry(
                body, RigidTransform(list(p[:3])), Box(*p[3:]), f"s{idx}", props
            )
        bodies[name] = (body, pose)

    for name, spec in state.objects.items():
        add(name, RigidTransform(np.asarray(poses[name])), parts(spec))
    desk = state.objects[state.support]
    if desk.description == state.contract.target:
        raise ValueError("cannot move a loaded object")
    add(
        "test_load",
        RigidTransform([desk.x / 100, desk.y / 100, desk.height / 100]),
        [(0, 0, 0.05, 0.16, 0.12, 0.10)],
    )
    plant.Finalize()
    diagram = builder.Build()
    sim = Simulator(diagram)
    sim.AdvanceTo(0.4)
    ctx = plant.GetMyContextFromRoot(sim.get_context())
    end = {name: plant.EvalBodyPoseInWorld(ctx, b) for name, (b, _) in bodies.items()}
    drift = max(
        float(np.linalg.norm(end[k].translation() - pose.translation()))
        for k, (_, pose) in bodies.items()
    )
    rotation = max(
        float(np.max(np.abs(end[k].rotation().matrix() - pose.rotation().matrix())))
        for k, (_, pose) in bodies.items()
    )
    speed = float(np.max(np.abs(plant.GetVelocities(ctx))))
    gap = float(
        end["test_load"].translation()[2]
        - end[state.support].translation()[2]
        - desk.height / 100
    )
    return dict(
        seconds=0.4,
        max_drift_m=drift,
        max_rotation_delta=rotation,
        max_speed=speed,
        support_gap_m=gap,
        stable=drift < 0.002
        and rotation < 0.002
        and abs(gap) < 0.002
        and speed < 0.005,
        settled={k: v.GetAsMatrix4().tolist() for k, v in end.items()},
    )
