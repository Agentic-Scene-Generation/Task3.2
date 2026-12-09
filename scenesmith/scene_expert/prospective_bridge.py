"""Import the frozen 2325 metrology pair and observe the native furniture safety return."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from pydrake.all import DiagramBuilder, RigidTransform, Role, RollPitchYaw

from scenesmith.agent_utils.drake_utils import create_drake_plant_and_scene_graph_from_scene
from scenesmith.agent_utils.house import RoomGeometry
from scenesmith.agent_utils.room import ObjectType, RoomScene, SceneObject, UniqueID
from scenesmith.scene_expert.prospective_sources import verified_bytes
from scenesmith.scene_expert.slow_memory.paired import digest, write_json
from scenesmith.scene_expert.slow_memory.paired_runtime import json_value
from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate
from scenesmith.scenebenchmark_critic.core.geometry import front_vector
from scenesmith.scenebenchmark_critic.core.surround import evaluate_ring

BRIDGE = "918d22fd3e4d1ced0bec70f578a79273d1db3e1c5b60c0b710d3682a54cb8edb"
PROMPT = ("Arrange one puzzle table surrounded by six triangular stools. "
          "Keep the front of the open bookcase accessible.")
FLOOR = ('<sdf version="1.7"><model name="room_geometry"><link name="room_geometry_body_link">'
         '<collision name="floor"><pose>0 0 -0.05 0 0 0</pose><geometry><box>'
         '<size>16 16 0.1</size></box></geometry></collision></link></model></sdf>')


def collision_bounds(model: ET.Element, assets: Path) -> tuple[np.ndarray, np.ndarray]:
    """Compute link-frame bounds from the registered collision shapes, in meters."""
    bounds = []
    for collision in model.findall("link/collision"):
        pose = [float(v) for v in collision.findtext("pose").split()]
        if any(pose[3:]):
            raise ValueError("unsupported rotated collision element")
        size = collision.findtext("geometry/box/size")
        if size:
            half = np.array(list(map(float, size.split()))) / 2
            points = np.array([-half, half])
        else:
            uri = collision.findtext("geometry/mesh/uri")
            if not uri or Path(uri).name != uri:
                raise ValueError("unbound collision mesh")
            lines = (assets / uri).read_text().splitlines()
            points = np.array([list(map(float, v.split()[1:4])) for v in lines if v.startswith("v ")])
        bounds.extend(points + pose[:3])
    return np.min(bounds, axis=0), np.max(bounds, axis=0)


def import_condition(source: Path, condition: str, dest: Path) -> tuple[RoomScene, dict]:
    """Materialize verified model-local geometry and apply each world transform exactly once."""
    manifest = json.loads(verified_bytes(source / "bridge.json", BRIDGE))
    record = manifest["conditions"][condition]
    world = ET.fromstring(verified_bytes(source / (condition + ".sdf"), record["sdf_sha256"]))
    dest.mkdir(parents=True, exist_ok=False)
    for uri, sha in manifest["mesh_sha256"].items():
        (dest / uri).write_bytes(verified_bytes(source / uri, sha))
    floor = dest / "room_geometry.sdf"
    floor.write_text(FLOOR, encoding="utf-8")
    room = RoomScene(RoomGeometry(ET.parse(floor), floor, width=16., length=16.), dest,
                     room_id="metrology_2325", text_description=PROMPT)
    instances = {}
    for model in world.findall("world/model"):
        key = model.attrib["name"]
        pose = list(map(float, model.findtext("pose").split()))
        for tag in ["static", "pose"]:
            model.remove(model.find(tag))
        path = dest / (key + ".sdf")
        sdf = ET.Element("sdf", version="1.7")
        sdf.append(model)
        ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
        lo, hi = collision_bounds(model, dest)
        if key == "open_bookcase":
            back_y = float(model.findtext("link/collision[@name='back_collision']/pose").split()[1])
            if back_y >= 0 or not np.allclose(hi-lo, manifest["shelf_size"]):
                raise ValueError("open bookcase face or dimensions unbound")
        name = key.replace("_", " ")
        transform = RigidTransform(RollPitchYaw(pose[3:]), pose[:3])
        sdf_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata = {}
        if key == "open_bookcase":
            metadata["assigned_use_site"] = dict(protocol="scenersi.open_shelf_front.v1",
                                                 object_id=key, sdf_sha256=sdf_sha, local_axis="+Y")
        room.add_object(SceneObject(UniqueID(key), ObjectType.FURNITURE, name, name, transform,
                                    sdf_path=path, bbox_min=lo, bbox_max=hi, metadata=metadata))
        instances[key] = dict(pose=pose, bbox=[lo.tolist(), hi.tolist()],
                              native_sdf_sha256=sdf_sha)
    if list(instances) != record["model_names"]:
        raise ValueError("native inventory differs from source")
    shifts = []
    for member in manifest["input_group"]:
        pose = instances[member["id"]]["pose"]
        if not np.allclose(pose[2:], [0., 0., 0., member["yaw"]], atol=1e-8):
            raise ValueError("native seating orientation differs from its donor")
        shifts.append(np.array(pose[:2]) - [member["x"], member["y"]])
    if not np.allclose(shifts, shifts[0], atol=1e-8, rtol=0.):
        raise ValueError("native group is not one rigid translation of its donor")
    builder = DiagramBuilder()
    _, graph = create_drake_plant_and_scene_graph_from_scene(scene=room, builder=builder)
    inspector = graph.model_inspector()
    # The fixed reference floor contributes one additional collision geometry.
    proximity = inspector.NumGeometriesWithRole(Role.kProximity)
    if proximity != record["proximity_geometry_count"] + 1:
        raise ValueError(f"native proximity geometry count diverged: {proximity}")
    return room, dict(source_manifest=BRIDGE, parent=manifest["parent"], condition=condition,
                      source_sdf=record["sdf_sha256"], meshes=manifest["mesh_sha256"],
                      input_group=manifest["input_group"], instances=instances,
                      native_proximity_with_floor=proximity, floor_sha256=hashlib.sha256(floor.read_bytes()).hexdigest())


def observe_return(owner: Any, scene: RoomScene, directory: Path) -> dict:
    """Exercise an actual guarded keep transaction and grade only its delivered state."""
    owner.scene = scene
    owner._configure_furniture_safety_for_scene(PROMPT)
    before = json_value(scene.to_state_dict())
    write_json(directory / "before.json", before)
    txn = owner._begin_furniture_design_transaction("design_change")
    if txn is None:
        raise ValueError("furniture safety controller disabled")
    safety = owner._end_furniture_design_transaction(txn)
    state = json_value(owner.scene.to_state_dict())
    write_json(directory / "returned.json", state)
    report, proof = score_raw_candidate(owner.scene, owner.cfg)
    if digest(state) != proof["raw_state_sha256"]:
        raise ValueError("return and measurement states differ")
    pack = report["case_pack"]
    objects = pack["scene_geometry"]["objects"]
    shelf = next(o for o in objects if o["id"] == "open_bookcase")
    # SDF back panel is at local -Y. Check the learned asset convention against geometry.
    axis = owner.scene.objects[UniqueID("open_bookcase")].transform.rotation().matrix()[:2, 1]
    if not np.allclose(axis, front_vector(shelf)):
        raise ValueError("native front disagrees with open SDF face")
    members = [f"triangular_stool_{i}" for i in range(1, 7)]
    ring = evaluate_ring(members, ["puzzle_table"], objects, dict(quantifier="exactly", count=6))
    hard = owner._evaluate_current_furniture_hard_state()
    write_json(directory / "native_report.json", report)
    write_json(directory / "proof.json", proof)
    native_rows = [r for r in report["results"] if r.get("primary_object") == shelf["id"]
                   and r.get("metric") == "spatial_accessibility" and r.get("scoring_tier") == "core"]
    if len(native_rows) != 1 or native_rows[0].get("diagnostics", {}).get("access_side") != "front":
        raise ValueError("assigned shelf face lacks a unique native core access measurement")
    access = native_rows[0]
    return dict(safety=safety, hard_valid=hard.hard_valid if hard else None,
                before_sha256=digest(before), returned_sha256=digest(state),
                scoring_sha256=proof["raw_state_sha256"], access=access, native_core_rows=native_rows,
                ring=ring, physics=pack["physics_evidence"], shelf_front_xy=axis.tolist(),
                fixture_inventory_preserved=before["objects"] == state["objects"],
                original_task_load="unknown", original_door_route="unknown")
