"""Replay an empty-start synthetic furniture visit in an isolated native RoomScene."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from pydantic import Field

from .add_gate import Pin, StrictRecord
from .contract import digest, require, sha
from .designer_reply import ADD

XYZ = tuple[float, float, float]


class Asset(StrictRecord):
    name: str = Field(min_length=1)
    lower: XYZ
    upper: XYZ


class Settings(StrictRecord):
    """Effective configuration for a rectangular room with optional open passages."""

    implementation: Pin
    length: float = Field(gt=0)
    width: float = Field(gt=0)
    openings: tuple[tuple[Literal["north", "south", "east", "west"], XYZ, float], ...]
    floor_tolerance: float = Field(ge=0)
    wall_tolerance: float = Field(ge=0)
    xy_std: float = Field(ge=0)
    yaw_std: float = Field(ge=0)
    assets: tuple[Asset, ...]


class Instance(StrictRecord):
    identity: str
    asset: str
    scale: float
    matrix: tuple[float, ...] = Field(min_length=16, max_length=16)


class Transition(StrictRecord):
    """Native callback identity and full before/after inventory, captured before projection."""

    call_id: str
    original: str
    dispatched: str
    default_yaw: bool
    before: tuple[Instance, ...]
    after: tuple[Instance, ...]
    version: int


class Journal(StrictRecord):
    settings: Settings
    catalog: Pin
    writes: tuple[Transition, ...]


def implementation() -> str:
    """Pin the native algorithms and Drake/NumPy versions used for replay."""
    import importlib.metadata
    import numpy as np

    base = Path(__file__).resolve().parents[2]
    paths = (
        "furniture_agents/tools/furniture_tools.py",
        "agent_utils/placement_noise.py",
        "agent_utils/room.py",
        "agent_utils/furniture_layout_planning.py",
        "floor_plan_agents/tools/polygon_geometry.py",
        "utils/geometry_utils.py",
        "furniture_agents/tools/response_dataclasses.py",
    )
    return digest(
        [
            np.__version__,
            importlib.metadata.version("drake"),
            [(p, sha((base / p).read_bytes())) for p in paths],
        ]
    )


@dataclass(frozen=True)
class Registry:
    """Local assets only. No generator, renderer, or asset lookup service."""

    assets: dict

    def list_available_assets(self) -> list:
        return list(self.assets.values())

    def get_asset_by_id(self, key: str) -> object:
        return self.assets.get(key)


class Replay:
    """Run the installed tool on a fresh in-memory scene. Never mutate a recorded scene."""

    def __init__(self, cfg: Settings, *, observe: bool = False) -> None:
        import numpy as np
        from omegaconf import OmegaConf
        from pydrake.all import RigidTransform
        from scenesmith.agent_utils.room import ObjectType, RoomScene, SceneObject, UniqueID
        from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

        require(cfg.implementation == implementation(), "native implementation drift")
        assets = {}
        for asset in cfg.assets:
            low, high = np.array(asset.lower), np.array(asset.upper)
            require(asset.name not in assets and (low < high).all(), "native asset geometry")
            assets[asset.name] = SceneObject(
                object_id=UniqueID(asset.name),
                object_type=ObjectType.FURNITURE,
                name=asset.name,
                description="Synthetic " + asset.name,
                transform=RigidTransform(),
                bbox_min=low,
                bbox_max=high,
            )
        openings = []
        for wall, center, width in cfg.openings:
            require(width > 0, "opening width")
            openings.append(
                dict(opening_type="open", wall_direction=wall, center_world=center, width=width)
            )
        geometry = SimpleNamespace(length=cfg.length, width=cfg.width, openings=openings)
        self.scene = RoomScene(room_geometry=geometry, scene_dir=Path("."))
        config = OmegaConf.create(
            dict(
                loop_detection=dict(enabled=False, max_repeated_attempts=3, tracking_window=4),
                placement_noise=dict(
                    natural_profile=dict(
                        position_xy_std_meters=cfg.xy_std, rotation_yaw_std_degrees=cfg.yaw_std
                    )
                ),
                physics_validation=dict(floor_penetration_tolerance_m=cfg.floor_tolerance),
                furniture_safety_controller=dict(room_bounds_tolerance_m=cfg.wall_tolerance),
            )
        )
        # Only the isolated second pass observes decisions. Keep the original tool,
        # noise generator, thresholds and return values intact.
        self.checks: list[tuple[str, float | bool]] = []
        checks = self.checks

        class ObservedTools(FurnitureTools):
            def _ground_transform_to_floor_if_needed(
                self, scene_obj: SceneObject, transform: RigidTransform
            ) -> tuple[Any, float]:
                result = super()._ground_transform_to_floor_if_needed(scene_obj, transform)
                checks.append(("lift", float(result[1])))
                return result

            def _check_object_bounds_for_transform(
                self, scene_obj: SceneObject, transform: RigidTransform
            ) -> tuple[bool, str]:
                result = super()._check_object_bounds_for_transform(scene_obj, transform)
                checks.append(("wall", bool(result[0])))
                return result

            def _check_opening_clearance_for_transform(
                self, scene_obj: SceneObject, transform: RigidTransform
            ) -> tuple[bool, str]:
                result = super()._check_opening_clearance_for_transform(scene_obj, transform)
                checks.append(("opening", bool(result[0])))
                return result

        factory = ObservedTools if observe else FurnitureTools
        self.tools = factory(self.scene, Registry(assets), config)
        self.index = 0

    def snapshot(self) -> tuple[Instance, ...]:
        """Include existing instances, scale and all sixteen matrix entries."""
        return tuple(
            Instance(
                identity=str(key),
                asset=obj.name,
                scale=float(obj.scale_factor),
                matrix=tuple(map(float, obj.transform.GetAsMatrix4().flat)),
            )
            for key, obj in sorted(self.scene.objects.items())
        )

    def invoke(self, call_id: str, raw: str) -> tuple[str, Transition]:
        """Capture a synthetic SDK ADD and its state transition without filling the proposal."""
        from agents.tool_context import ToolContext

        before = self.snapshot()
        tool = self.tools.tools[ADD]
        context = ToolContext(context=None, tool_name=ADD, tool_call_id=call_id, tool_arguments=raw)
        result = asyncio.run(tool.on_invoke_tool(context, context.tool_arguments))
        require(json.loads(result).get("success") is True, "native placement failed")
        self.index += 1
        return result, Transition(
            call_id=context.tool_call_id,
            original=raw,
            dispatched=context.tool_arguments,
            default_yaw="yaw" not in json.loads(raw),
            before=before,
            after=self.snapshot(),
            version=self.index + 1,
        )

    def verify(
        self, step: Transition, call_id: str, raw: str, dispatched: str, response: str, version: int
    ) -> None:
        """Replay the full native pipeline including grounding, noise and both fallbacks."""
        from .native_history import _arguments, _number

        require(
            step.call_id == call_id and step.original == raw and step.dispatched == dispatched,
            "native callback",
        )
        args = _arguments(raw)
        require(
            set(args) in ({"asset_id", "x", "y"}, {"asset_id", "x", "y", "yaw"})
            and args["asset_id"] in self.tools.asset_manager.assets
            and all(_number(v) for k, v in args.items() if k != "asset_id"),
            "native arguments",
        )
        require(step.default_yaw == ("yaw" not in args), "default mask")
        require(digest(_arguments(dispatched)) == digest(args), "executor rewrite")
        require(step.version == version == self.index + 2, "native version")
        require(step.before == self.snapshot(), "native pre-state")
        # Only the execution copy sees the SDK's float conversion and yaw default.
        result = self.tools._add_furniture_to_scene_impl(
            asset_id=args["asset_id"],
            x=float(args["x"]),
            y=float(args["y"]),
            z=0.0,
            roll=0.0,
            pitch=0.0,
            yaw=float(args.get("yaw", 0.0)),
        )
        parsed = _arguments(result)
        require(
            parsed.get("success") is True and digest(parsed) == digest(_arguments(response)),
            "native result",
        )
        require(
            len(step.after) == len(step.before) + 1 and step.after == self.snapshot(),
            "native post-state",
        )
        self.index += 1
