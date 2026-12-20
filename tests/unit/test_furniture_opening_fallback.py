"""Regression for a noisy seat that fits the room but intersects a door."""

import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree.ElementTree import ElementTree

import numpy as np
from omegaconf import OmegaConf
from pydrake.all import RigidTransform

from scenesmith.agent_utils.house import ClearanceOpeningData, RoomGeometry
from scenesmith.agent_utils.placement_noise import apply_placement_noise
from scenesmith.agent_utils.room import ObjectType, RoomScene, SceneObject, UniqueID
from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools


def _case(tools_type=FurnitureTools) -> tuple[FurnitureTools, SceneObject]:
    door = ClearanceOpeningData(
        opening_id="east",
        opening_type="door",
        wall_direction="east",
        center_world=[1.426, 1.235, 1.0],
        width=0.81,
        sill_height=0.0,
        height=2.0,
        clearance_bbox_min=[0.726, 0.83, 0.0],
        clearance_bbox_max=[1.426, 1.64, 2.0],
        wall_start=[1.426, -2.5],
        wall_end=[1.426, 2.5],
        position_along_wall=3.33,
    )
    geometry = RoomGeometry(
        sdf_tree=ElementTree(),
        sdf_path=Path("unused.sdf"),
        length=2.852,
        width=5.0,
        openings=[door],
    )
    scene = RoomScene(room_geometry=geometry, scene_dir=Path("."))
    asset = SceneObject(
        object_id=UniqueID("seat"),
        object_type=ObjectType.FURNITURE,
        name="seat",
        description="seat",
        transform=RigidTransform(),
        bbox_min=np.array([-0.45, -0.35, 0.0]),
        bbox_max=np.array([0.45, 0.35, 1.0]),
    )
    registry = SimpleNamespace(get_asset_by_id={asset.object_id: asset}.get)
    cfg = OmegaConf.create(
        {
            "loop_detection": {
                "enabled": True,
                "max_repeated_attempts": 3,
                "tracking_window": 30,
            },
            "placement_noise": {
                "natural_profile": {
                    "position_xy_std_meters": 0.03,
                    "rotation_yaw_std_degrees": 1.0,
                }
            },
            "furniture_safety_controller": {"room_bounds_tolerance_m": 0.02},
            "physics_validation": {"floor_penetration_tolerance_m": 0.05},
        }
    )
    return tools_type(scene=scene, asset_manager=registry, cfg=cfg), asset


def test_opening_fallback_must_fit_room() -> None:
    """Neither transform passes both checks, so the scene must stay empty."""
    tools, asset = _case()
    base = RigidTransform(p=[1.0, 2.0, 0.0])
    noisy = apply_placement_noise(base, **tools.active_noise_profile)
    assert tools._check_floor_bounds(x=1.0, y=2.0)[0]
    assert tools._check_object_bounds_for_transform(asset, noisy)[0]
    assert not tools._check_opening_clearance_for_transform(asset, noisy)[0]
    assert not tools._check_object_bounds_for_transform(asset, base)[0]
    assert tools._check_opening_clearance_for_transform(asset, base)[0]

    raw = tools._add_furniture_to_scene_impl(asset_id="seat", x=1.0, y=2.0, z=0.0)
    result = json.loads(raw)
    assert result["success"] is False, raw
    assert result["error_type"] == "position_out_of_bounds"
    assert tools.scene.objects == {}
    assert tools.scene.generate_unique_id("seat") == "seat_0"
    assert tools.scene._surface_id_counter == 0
    np.testing.assert_array_equal(asset.transform.translation(), np.zeros(3))
