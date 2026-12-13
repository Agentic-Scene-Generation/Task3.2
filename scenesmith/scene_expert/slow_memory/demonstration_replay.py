"""Isolated same-state branches with the public SDK tools; no service or memory writes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

from .demonstration_geometry import endpoint, mesh_file, settle
from .demonstration_solver import MOVE, QUERY, solve
from .demonstration_sources import State, digest


def native_scene(state: State, root: Path):
    """Reconstruct each fork independently from immutable procedural assets."""
    import numpy as np
    import trimesh
    from pydrake.math import RigidTransform, RollPitchYaw
    from scenesmith.agent_utils.house import RoomGeometry
    from scenesmith.agent_utils.room import ObjectType, RoomScene, SceneObject, UniqueID

    root.mkdir(parents=True)
    xmin, xmax, ymin, ymax = state.contract.room
    if xmin != -xmax or ymin != -ymax:
        raise ValueError("room origin must be centred for native replay")
    room = RoomGeometry(
        sdf_tree=ElementTree.ElementTree(ElementTree.Element("sdf")),
        sdf_path=root / "room.sdf",
        walls=[],
        width=(ymax - ymin) / 100,
        length=(xmax - xmin) / 100,
        wall_height=2.7,
        wall_thickness=0.1,
    )
    objects = {}
    for idx, (name, asset) in enumerate(state.objects.items()):
        path = mesh_file(asset, root / f"asset_{idx}.obj")
        bounds = trimesh.load(path, force="mesh", process=False).bounds
        obj = SceneObject(
            object_id=UniqueID(name),
            object_type=ObjectType.FURNITURE,
            name=name,
            description=asset.description,
            geometry_path=path,
            transform=RigidTransform(
                RollPitchYaw(0.0, 0.0, np.deg2rad(asset.yaw)),
                [asset.x / 100, asset.y / 100, 0.0],
            ),
            bbox_min=bounds[0],
            bbox_max=bounds[1],
        )
        objects[obj.object_id] = obj
    return RoomScene(
        room_geometry=room,
        scene_dir=root,
        room_id="workshop",
        room_type="workshop",
        text_description=state.contract.instruction(),
        objects=objects,
    )


def message(name: str, args: dict, cid: str) -> dict:
    """Construct a single public student response from semantic arguments."""
    return dict(
        role="assistant",
        content="",
        tool_calls=[
            dict(
                id=cid,
                type="function",
                function=dict(
                    name=name, arguments=json.dumps(args, separators=(",", ":"))
                ),
            )
        ],
    )


async def replay(state: State, directory: Path, cfg) -> dict:
    """Measure a no-edit branch and one independent branch from the same state."""
    import hashlib
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    before = native_scene(state, directory / "keep")
    after = native_scene(state, directory / "candidate")
    q = SceneTools(scene=after, cfg=cfg).tools[QUERY]
    m = FurnitureTools(scene=after, asset_manager=None, cfg=cfg).tools[MOVE]
    tools = [
        dict(
            type="function",
            function=dict(
                name=t.name, description=t.description, parameters=t.params_json_schema
            ),
        )
        for t in (q, m)
    ]
    keep = endpoint(state, before)
    if keep != endpoint(state, after):
        raise ValueError("fork drift")
    keep["physics"] = settle(state, keep["poses"])
    receipts = []
    decision = digest(state.model_dump())

    def files(scene) -> dict:
        return {
            str(k): hashlib.sha256(o.geometry_path.read_bytes()).hexdigest()
            for k, o in scene.objects.items()
        }

    meshes = files(before)

    async def invoke(tool, args: dict, cid: str) -> str:
        out = await tool.on_invoke_tool(
            SimpleNamespace(context=None, tool_call_id=cid), json.dumps(args)
        )
        receipts.append(
            dict(
                decision_id=decision,
                turn=len(receipts),
                id=cid,
                name=tool.name,
                arguments=args,
                output=out,
            )
        )
        return out

    obs = await invoke(q, {}, "observe")
    if (
        json.loads(obs).get("success") is not True
        or endpoint(state, after)["poses"] != keep["poses"]
    ):
        raise ValueError("invalid query")
    action = solve(state.contract, json.loads(obs))
    if action["kind"] == "move":
        await invoke(m, action["arguments"], "place")
    final = await invoke(q, {}, "verify")
    candidate = endpoint(state, after)
    candidate["physics"] = settle(state, candidate["poses"])
    if (
        files(after) != meshes
        or files(before) != meshes
        or endpoint(state, before)["poses"] != keep["poses"]
    ):
        raise ValueError("asset or keep branch changed")
    return dict(
        decision_id=decision,
        layout_sha=state.layout_sha,
        meshes=meshes,
        tools=tools,
        tool_schema_sha=digest(tools),
        action=action,
        receipts=receipts,
        keep=keep,
        candidate=candidate,
        final_sha=digest(json.loads(final)),
    )


def render(state: State, row: dict, directory: Path, *, post: bool = False) -> None:
    """Keep the audit-only candidate views outside the student's observation tree."""
    import bpy
    import subprocess
    import sys
    import trimesh
    import hashlib
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)

    def place(name, mesh, color):
        data = bpy.data.meshes.new(name)
        data.from_pydata(mesh.vertices.tolist(), [], mesh.faces.tolist())
        data.update()
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1.0)
        data.materials.append(mat)

    colors = dict(
        cart=(0.89, 0.29, 0.06),
        rack=(0.10, 0.31, 0.36),
        bench=(0.52, 0.32, 0.16),
        press=(0.21, 0.30, 0.55),
    )
    branch = "candidate" if post else "keep"
    for idx, (name, asset) in enumerate(state.objects.items()):
        p = directory / branch / f"asset_{idx}.obj"
        if hashlib.sha256(p.read_bytes()).hexdigest() != row["meshes"][name]:
            raise ValueError("substituted mesh")
        mesh = trimesh.load(p, force="mesh", process=False)
        place(
            name,
            mesh.apply_transform(np.asarray(row[branch]["poses"][name])),
            colors[asset.kind],
        )
    desk = state.objects[state.support]
    place(
        "test_load",
        trimesh.creation.box(extents=(0.16, 0.12, 0.1)).apply_translation(
            [desk.x / 100, desk.y / 100, desk.height / 100 + 0.05]
        ),
        (0.8, 0.6, 0.1),
    )
    xmin, xmax, ymin, ymax = state.contract.room
    place(
        "floor",
        trimesh.creation.box(
            extents=((xmax - xmin) / 100, (ymax - ymin) / 100, 0.05)
        ).apply_translation([0.0, 0.0, -0.025]),
        (0.72, 0.69, 0.62),
    )
    path = directory / ("post/candidate" if post else "keep") / "scene.blend"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    subprocess.run(
        [
            sys.executable,
            "scripts/render_critic_final_views.py",
            "--resolution",
            "1536",
            "--samples",
            "4",
            "--engine",
            "eevee",
            "--parallelism",
            "1",
            "--",
            str(path),
        ],
        check=True,
        timeout=240,
    )
