"""Isolated native proposal and SDK re-execution. No student labels or live edits."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from .repair_boundaries import asset_hashes
from .repair_edits import _digest, _objects
from .repair_event import _require


def restore(event: dict, phase: str = "before") -> Any:
    """Restore a new RoomScene for each branch, sharing only read-only asset references."""
    from scenesmith.agent_utils.room import RoomScene
    import numpy as np

    frame = event["frames"][phase]
    state = frame["state"]
    room = event["room"]
    _require(
        _digest(state) == event["hashes"][phase]
        and asset_hashes(room, state) == frame["assets"],
        "changed scene or asset",
    )
    first = event["frames"]["before"]
    scene = RoomScene(
        room_geometry=None,
        scene_dir=room,
        room_id=first["room_id"],
        room_type=first["room_type"],
        action_log_path=None,
    )
    scene.restore_from_state_dict(deepcopy(state))
    restored = scene.to_state_dict()
    _require(
        set(restored["objects"]) == set(state["objects"])
        and asset_hashes(room, restored) == frame["assets"],
        "object or asset drift",
    )
    for oid, row in state["objects"].items():
        other = restored["objects"][oid]
        for k in (
            "object_id",
            "object_type",
            "geometry_path",
            "sdf_path",
            "scale_factor",
            "immutable",
        ):
            _require(row[k] == other[k], "restoration changed identity")
        a, b = row["transform"], other["transform"]
        q = np.asarray(a["rotation_wxyz"])
        _require(
            np.allclose(a["translation"], b["translation"], rtol=0, atol=1e-12)
            and any(
                np.allclose(s * q, b["rotation_wxyz"], rtol=0, atol=1e-12)
                for s in (-1, 1)
            ),
            "restoration changed pose",
        )
    return scene


def _translation_only(src: Any, dst: Any) -> bool:
    import numpy as np

    return bool(
        np.allclose(src[:3, :3], dst[:3, :3], rtol=0, atol=1e-12)
        and src[2, 3] == dst[2, 3]
    )


def _project(scene: Any, target: Any) -> Any:
    """Clip the existing centre to the room envelope, then test the true contour."""
    from dataclasses import replace
    import numpy as np
    from shapely.geometry import Polygon, box

    geom = scene.room_geometry
    if geom is None or target.relation_type != "generic_near_relation":
        return None
    obj = scene.objects.get(target.object_id)
    bounds = obj.compute_world_bounds() if obj else None
    if bounds is None:
        return None
    lo, hi = bounds
    half = (np.asarray(hi[:2]) - lo[:2]) / 2
    limits = np.array([geom.length, geom.width]) / 2 - half - geom.wall_thickness
    if not np.isfinite(limits).all() or (limits < 0).any() or (half <= 0).any():
        return None
    centre = np.clip(target.target_center_xy, -limits, limits)
    floor = Polygon(geom.room_local_footprint_vertices)
    if not floor.is_valid or not floor.covers(box(*(centre - half), *(centre + half))):
        return None
    return replace(target, target_center_xy=tuple(map(float, centre)))


def _clear(scene: Any, original: dict) -> bool:
    """Conservative broad-phase rejection, never a claim of physical success."""
    import numpy as np
    from scenesmith.agent_utils.clearance_zones import compute_door_clearance_violations

    if compute_door_clearance_violations(scene):
        return False
    changed = [oid for oid, row in _objects(scene).items() if original.get(oid) != row]
    if len(changed) != 1:
        return False
    moved = scene.objects[changed[0]]
    bounds = moved.compute_world_bounds()
    if bounds is None:
        return False
    lo, hi = bounds
    for obj in scene.objects.values():
        if obj is moved or obj.object_type.value in ("wall", "floor", "ceiling"):
            continue
        other = obj.compute_world_bounds()
        if other is None or not np.isfinite(other).all():
            return False
        if np.all(np.minimum(hi, other[1]) - np.maximum(lo, other[0]) > 1e-9):
            return False
    return True


async def replay_move(event: dict, furniture_cfg: Any) -> str:
    """Replay the actual single native move, independently of any teacher proposal."""
    import numpy as np
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    (edit,) = event["edits"]
    action = edit["action"]
    _require(
        edit["status"] == "verified_edit" and action["name"] == "move_furniture_tool",
        "expected a single verified move",
    )
    trial, expected = restore(event), restore(event, "runner")
    goals = _objects(expected)
    before = _objects(trial)
    with TemporaryDirectory(prefix="reply_replay_") as scratch:
        trial.scene_dir = Path(scratch)
        tool = FurnitureTools(scene=trial, asset_manager=None, cfg=furniture_cfg).tools[
            action["name"]
        ]
        receipt = json.loads(
            await tool.on_invoke_tool(
                SimpleNamespace(context=None, tool_call_id="reply_review"),
                json.dumps(action["arguments"], allow_nan=False),
            )
        )
    actual = _objects(trial)
    _require(
        receipt.get("success") is True
        and not receipt.get("error")
        and receipt["object_id"] == action["arguments"]["object_id"]
        and actual.keys() == goals.keys()
        and before != actual
        and all(
            actual[k]["scale"] == goals[k]["scale"]
            and np.allclose(actual[k]["pose"], goals[k]["pose"], rtol=0, atol=1e-10)
            for k in goals
        ),
        "reply tool replay diverged",
    )
    return _digest(
        [event["hashes"]["before"], action, event["hashes"]["runner"], goals]
    )


async def propose(event: dict, furniture_cfg: Any, critic_cfg: Any = None) -> dict:
    """An adjacency proposal must survive an actual native tool call from the same s0."""
    import numpy as np
    from scenesmith.scenebenchmark_critic.furniture_relation_repair import (
        improve_furniture_relations,
    )
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    keep, teacher, trial = (restore(event) for _ in range(3))
    original = _objects(keep)
    _require(original == _objects(teacher) == _objects(trial), "unmatched fork")
    result = dict(
        event_id=event["event_id"],
        keep=keep.to_state_dict(),
        source="program",
        training_authorized=False,
        bank_write=False,
        independent_verdict=None,
    )
    # Restoration resolved the original asset references. Keep critic timing
    # and any transient tool files outside the read-only observation directory.
    with TemporaryDirectory(prefix="repair_teacher_") as scratch:
        teacher.scene_dir = Path(scratch)
        fixes = improve_furniture_relations(
            teacher,
            config=critic_cfg,
            max_repairs=1,
            allowed_relation_types={"generic_near_relation"},
            candidate_projector=_project,
            candidate_validator=lambda scene: _clear(scene, original),
        )
    goals = _objects(teacher)
    changed = [k for k in original if original[k] != goals.get(k)]
    if len(fixes) != 1 or len(changed) != 1 or goals.keys() != original.keys():
        return dict(result, status="no_isolated_proposal")
    oid = changed[0]
    src, dst = (np.asarray(x[oid]["pose"]) for x in (original, goals))
    if not _translation_only(src, dst) or original[oid]["scale"] != goals[oid]["scale"]:
        return dict(result, status="not_planar_translation")
    # Native move preserves orientation for yaw=None. Never substitute a footprint centre.
    args = dict(object_id=oid, x=float(dst[0, 3]), y=float(dst[1, 3]), yaw=None)
    with TemporaryDirectory(prefix="repair_trial_") as scratch:
        trial.scene_dir = Path(scratch)
        tool = FurnitureTools(scene=trial, asset_manager=None, cfg=furniture_cfg).tools[
            "move_furniture_tool"
        ]
        output = await tool.on_invoke_tool(
            SimpleNamespace(context=None, tool_call_id="program_review"),
            json.dumps(args),
        )
    trial.scene_dir = event["room"]
    receipt = json.loads(output)
    _require(
        original == _objects(keep)
        and asset_hashes(event["room"], keep.to_state_dict())
        == event["frames"]["before"]["assets"],
        "keep drift",
    )
    actual = _objects(trial)
    match = (
        receipt.get("success") is True
        and _clear(trial, original)
        and receipt.get("object_id") == oid
        and not receipt.get("error")
        and actual.keys() == goals.keys()
        and all(
            actual[k]["scale"] == goals[k]["scale"]
            and np.allclose(actual[k]["pose"], goals[k]["pose"], rtol=0, atol=1e-10)
            for k in goals
        )
    )
    return dict(
        result,
        status="tool_reproduced" if match else "tool_disagrees",
        private_arguments=args,
        receipt=receipt,
        trial=trial.to_state_dict(),
    )
