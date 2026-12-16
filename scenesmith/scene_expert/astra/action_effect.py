"""Offline B diagnostics for one native move. No jobs, teacher writes or training."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import Field, NonNegativeInt, model_validator

from .campaign_budget import Frozen
from .dev_memory import ACCESS, MOVE, READ
from .dev_replay import encode, pictures
from .prefix_pair import disposition, native_tools
from .responses_wire import digest, parse, require, sha, validate_args

PROTOCOL = "scenersi.b.read_then_act.v2"
READS = frozenset({ACCESS, READ, "check_physics", "check_facing_tool", "observe_scene"})


class Passage(Frozen):
    """Native connectivity of the current room at a fixed footprint."""

    regions: NonNegativeInt
    ratio: float = Field(ge=0, le=1)
    blockers: tuple[str, ...]

    @model_validator(mode="after")
    def valid(self) -> Passage:
        """An empty walkable set is never a successful repair."""
        require(
            (self.regions == 0 and self.ratio == 0 and not self.blockers)
            or (self.regions == 1 and self.ratio == 1 and not self.blockers)
            or (self.regions > 1 and 0 < self.ratio < 1),
            "inconsistent reachability",
        )
        return self


def passage(scene: Any, cfg: Any) -> Passage:
    """Recompute the unrounded native diagnostic. Never feed it to the model."""
    from scenesmith.agent_utils.reachability import compute_reachability

    width = float(cfg.reachability.robot_width)
    require(0 < width < float("inf"), "invalid footprint")
    r = compute_reachability(scene, width)
    require(r.is_fully_reachable == (r.num_disconnected_regions == 1), "regions")
    return Passage(
        regions=r.num_disconnected_regions,
        ratio=r.reachability_ratio,
        blockers=tuple(map(str, r.blocking_furniture_ids)),
    )


def change(before: Passage, after: Passage, target: str) -> str:
    """Require removal of the named blocker and Pareto improvement in connectivity."""
    if (
        after.regions == 0
        or after.ratio < before.ratio
        or after.regions > before.regions
    ):
        return "regression"
    if before.regions < 2 or target not in before.blockers:
        return "no_matching_defect"
    if target in after.blockers or not set(after.blockers) <= set(before.blockers):
        return "unresolved_or_new_blocker"
    if after.regions == before.regions and after.ratio == before.ratio:
        return "unchanged"
    return "connectivity_improved"


def signal(name: str, value: Any) -> dict:
    """Validate a return, keeping all read results, including adverse findings."""
    require(name in READS, "unapproved read")
    if name == "observe_scene":
        images = pictures([dict(type="function_call_output", output=value)])
        require(len(images) == 2, "missing paired observation")
        return {"views": digest(images)}
    require(isinstance(value, str), "missing text")
    if name == ACCESS:
        import re

        if value == "Room is fully reachable - all areas accessible.":
            return {"partitioned": False}
        lines = value.splitlines()
        match = re.fullmatch(
            r"Room has (\d+) disconnected regions", lines[0] if lines else ""
        )
        require(
            match
            and int(match[1]) >= 2
            and len(lines) == 3
            and (
                lines[2].startswith("Blocking furniture: ")
                or lines[2]
                == "No single blocker identified - furniture may need rearrangement"
            )
            and re.fullmatch(r"Reachability ratio: \d+\.\d%", lines[1]),
            "failed reachability read",
        )
        return {"partitioned": True, "regions": int(match[1])}
    if name == "check_physics":
        require(
            value.startswith(
                (
                    "Physics violations detected (",
                    "No physics violations detected.",
                    "No hard physics violations detected.",
                )
            )
            and "geometry construction failed" not in value.lower(),
            "failed physics read",
        )
        return {
            "hard": value.startswith("Physics violations"),
            "advisory": "warning" in value.lower(),
        }
    data = parse(value)
    require(data.get("success") is True, "failed native read")
    if name == READ:
        require(
            type(data["objects"]) is list
            and data["furniture_count"] == len(data["objects"]),
            "incomplete state",
        )
        return {"count": len(data["objects"])}
    require(type(data["is_facing"]) is bool, "missing orientation")
    return {"facing": data["is_facing"]}


def frame(scene: Any, room: Path) -> dict:
    """Serialize under the original asset namespace without writing to it."""
    from ..slow_memory.repair_index import snapshot

    local = scene.scene_dir
    try:
        scene.scene_dir = room
        return snapshot(scene, room)
    finally:
        scene.scene_dir = local


def copy_scene(start: dict, room: Path, destination: Path) -> Any:
    """Restore only from bound native frames. Use a new workspace even for hold."""
    from ..slow_memory.repair_edits import _digest
    from ..slow_memory.repair_fork import restore

    require(
        room.resolve() == room
        and destination.resolve() == destination
        and not destination.is_relative_to(room),
        "non-isolated path",
    )
    scene = restore(
        dict(
            room=room,
            frames={"before": start},
            hashes={"before": _digest(start["state"])},
        )
    )
    # Canonical JSON sorts the object map. RoomScene rebuilds the wall list
    # from that map, even though its original order survives in the snapshot.
    if scene.room_geometry is not None:
        walls = scene.room_geometry.walls
        by_id = {str(wall.object_id): wall for wall in walls}
        order = [wall["object_id"] for wall in start["state"]["room_geometry"]["walls"]]
        require(
            len(order) == len(walls) == len(by_id) and set(order) == set(by_id),
            "inconsistent wall identities at restore",
        )
        scene.room_geometry.walls = [by_id[oid] for oid in order]
    destination.mkdir(mode=0o700)
    scene.scene_dir = destination
    require(
        frame(scene, room) == {k: start[k] for k in ("state", "assets")},
        "drift at restore",
    )
    return scene


async def invoke(tool: Any, call: dict) -> Any:
    """Use the native tool and the SDK's actual wire representation."""
    from agents.items import ItemHelpers

    require(tool.name == call["name"] and bool(call["call_id"]), "call mismatch")
    validate_args(call["arguments"], tool.params_json_schema)
    ctx = SimpleNamespace(context=None, tool_call_id=call["call_id"])
    output = await tool.on_invoke_tool(ctx, call["arguments"])
    return ItemHelpers._convert_tool_output(output)


async def compare(
    start: dict,
    room: Path,
    workspace: Path,
    cfg: Any,
    call: dict,
    *,
    expected_result: str | None = None,
    expected_state: str | None = None,
) -> dict:
    """Keep the original action indivisible. Measure both arms even for a failed move."""
    from scenesmith.agent_utils import reachability
    from . import audit

    require(
        (expected_result is None) == (expected_state is None), "incomplete replay pins"
    )
    hold = copy_scene(start, room, workspace / "hold")
    moved = copy_scene(start, room, workspace / "move")
    pre = frame(hold, room)
    initial = passage(hold, cfg)
    require(
        pre == frame(moved, room) and initial == passage(moved, cfg),
        "unmatched controls",
    )
    require(disposition([call], moved) == "decision_only", "unsafe write")
    tool = next(t for t in native_tools(moved, cfg) if t.name == MOVE)
    value = await invoke(tool, call)
    result = parse(value)
    post, kept = frame(moved, room), frame(hold, room)
    after, unchanged = passage(moved, cfg), passage(hold, cfg)
    require(
        kept == pre
        and unchanged == initial
        and kept == frame(hold, room)
        and post == frame(moved, room)
        and post["assets"] == pre["assets"],
        "changed control or asset",
    )
    if expected_result is not None:
        require(
            digest(value) == expected_result
            and digest(post["state"]) == expected_state,
            "unreproduced write",
        )
    oid = parse(call["arguments"])["object_id"]
    prev, curr = [f["state"]["objects"] for f in (pre, post)]
    require(prev.keys() == curr.keys(), "identity drift")
    changed = [k for k in prev if prev[k] != curr[k]]
    ok = (
        result.get("success") is True
        and result.get("object_id") == oid
        and changed == [oid]
    )
    return dict(
        checker=digest(
            [
                audit.checker(),
                sha(Path(reachability.__file__).read_bytes()),
                sha(Path(__file__).read_bytes()),
                float(cfg.reachability.robot_width),
            ]
        ),
        call=digest(call),
        pre=digest(pre),
        hold=digest(kept),
        post=digest(post),
        state=digest(post["state"]),
        receipt=digest(value),
        dispatched=True,
        success=ok,
        matched_original=expected_state is not None,
        before=initial.model_dump(mode="json"),
        keep=unchanged.model_dump(mode="json"),
        after=after.model_dump(mode="json"),
        effect=change(unchanged, after, oid) if ok else "unverified_write",
        protected_improvement=None,
        delivery=None,
    )
