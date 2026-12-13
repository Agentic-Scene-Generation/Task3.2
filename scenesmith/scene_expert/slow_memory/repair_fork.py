"""Isolated native proposal and SDK re-execution. No student labels or live edits."""

from __future__ import annotations

from copy import deepcopy
import json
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
    fixes = improve_furniture_relations(
        teacher,
        config=critic_cfg,
        max_repairs=1,
        allowed_relation_types={"generic_near_relation"},
    )
    goals = _objects(teacher)
    changed = [k for k in original if original[k] != goals.get(k)]
    if len(fixes) != 1 or len(changed) != 1 or goals.keys() != original.keys():
        return dict(result, status="no_isolated_proposal")
    oid = changed[0]
    src, dst = (np.asarray(x[oid]["pose"]) for x in (original, goals))
    if (
        not np.array_equal(src[:3, :3], dst[:3, :3])
        or src[2, 3] != dst[2, 3]
        or original[oid]["scale"] != goals[oid]["scale"]
    ):
        return dict(result, status="not_planar_translation")
    # Native move preserves orientation for yaw=None. Never substitute a footprint centre.
    args = dict(object_id=oid, x=float(dst[0, 3]), y=float(dst[1, 3]), yaw=None)
    tool = FurnitureTools(scene=trial, asset_manager=None, cfg=furniture_cfg).tools[
        "move_furniture_tool"
    ]
    output = await tool.on_invoke_tool(
        SimpleNamespace(context=None, tool_call_id="program_review"), json.dumps(args)
    )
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
