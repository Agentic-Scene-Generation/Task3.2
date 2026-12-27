"""Unit tests for FurnitureTools.complete_furniture_around_anchor_tool (requires PyDrake)."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock

import numpy as np

from omegaconf import OmegaConf
from pydrake.all import RigidTransform, RollPitchYaw

from scenesmith.agent_utils.house import ClearanceOpeningData
from scenesmith.agent_utils.room import ObjectType, RoomScene, SceneObject, UniqueID
from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools


def _make_scene_object(
    object_id: str,
    name: str,
    dims: tuple[float, float, float],
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
) -> SceneObject:
    w, d, h = dims
    return SceneObject(
        object_id=UniqueID(object_id),
        object_type=ObjectType.FURNITURE,
        name=name,
        description=f"Test {name}",
        transform=RigidTransform(
            rpy=RollPitchYaw(0.0, 0.0, math.radians(yaw_deg)),
            p=list(pos),
        ),
        bbox_min=np.array([-w / 2.0, -d / 2.0, 0.0], dtype=float),
        bbox_max=np.array([w / 2.0, d / 2.0, h], dtype=float),
    )


class TestFurnitureToolsResidualCompletion(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        config_path = (
            Path(__file__).parent.parent.parent
            / "configurations/furniture_agent/base_furniture_agent.yaml"
        )
        self.cfg = OmegaConf.load(config_path)
        self.cfg.placement_noise.natural_profile.position_xy_std_meters = 0.0
        self.cfg.placement_noise.natural_profile.rotation_yaw_std_degrees = 0.0

        self.scene = Mock(spec=RoomScene)
        self.scene.objects = {}
        self.scene.text_description = "Formal dining room with 8 chairs around a table"
        self.scene.action_log_path = None
        self.scene.scene_dir = self.temp_dir
        self.scene.room_geometry = Mock()
        self.scene.room_geometry.length = 6.0
        self.scene.room_geometry.width = 5.0
        self.scene.room_geometry.footprint_vertices = None
        self.scene.room_geometry.openings = [
            ClearanceOpeningData(
                opening_id="west_door_0",
                opening_type="door",
                wall_direction="west",
                position_along_wall=2.5,
                width=0.9,
                height=2.1,
                sill_height=0.0,
                center_world=[-3.0, 0.0, 1.05],
                clearance_bbox_min=[-3.0, -0.45, 0.0],
                clearance_bbox_max=[-2.25, 0.45, 2.1],
                wall_start=[-3.0, -2.5],
                wall_end=[-3.0, 2.5],
            )
        ]

        self._counter = 0

        def _add_object(obj: SceneObject):
            self.scene.objects[obj.object_id] = obj

        def _get_object(uid: UniqueID):
            return self.scene.objects.get(uid)

        def _gen_uid(base: str) -> UniqueID:
            self._counter += 1
            return UniqueID(f"{base}_{self._counter}")

        self.scene.add_object.side_effect = _add_object
        self.scene.get_object.side_effect = _get_object
        self.scene.generate_unique_id.side_effect = _gen_uid

        self.table = _make_scene_object("dining_table_0", "dining_table", (2.964, 1.10, 0.76), (0.0, 0.0, 0.0), 0.0)
        self.chair0 = _make_scene_object("dining_chair_0", "dining_chair", (0.61, 0.56, 0.88), (-0.75, 1.00, 0.0), 177.2)
        self.rug = _make_scene_object("hex_rug_0", "hex_rug", (4.4, 3.6, 0.0254), (0.0, 0.0, 0.0), 0.0)
        self.scene.objects[self.table.object_id] = self.table
        self.scene.objects[self.chair0.object_id] = self.chair0
        self.scene.objects[self.rug.object_id] = self.rug

        self.chair_asset = _make_scene_object("dining_chair", "dining_chair", (0.61, 0.56, 0.88))
        self.asset_manager = Mock()
        self.asset_manager.get_asset_by_id.side_effect = (
            lambda uid: self.chair_asset if str(uid) == "dining_chair" else None
        )
        self.asset_manager.list_available_assets.return_value = [self.chair_asset]

        self.tools = FurnitureTools(
            scene=self.scene,
            asset_manager=self.asset_manager,
            cfg=self.cfg,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_complete_furniture_around_anchor_tool_places_exact_residual_7_and_is_idempotent(self):
        self.assertIn("complete_furniture_around_anchor_tool", self.tools.tools)

        raw = self.tools._complete_furniture_around_anchor_impl(
            asset_id="dining_chair",
            anchor_object_id="dining_table_0",
            target_total_count=8,
        )
        res = json.loads(raw)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["existing_count"], 1)
        self.assertEqual(res["residual_deficit"], 7)
        self.assertEqual(res["placed_count"], 7)
        self.assertEqual(res["final_total_count"], 8)
        self.assertTrue(
            any(
                r["reason"] == "overlaps_existing_floor_object"
                and "dining_chair_0" in r["conflicting_object_ids"]
                for r in res["rejected_slots"]
            )
        )

        # Second call must be idempotent: residual_deficit == 0, zero new chairs placed.
        raw2 = self.tools._complete_furniture_around_anchor_impl(
            asset_id="dining_chair",
            anchor_object_id="dining_table_0",
            target_total_count=8,
        )
        res2 = json.loads(raw2)
        self.assertTrue(res2["success"])
        self.assertEqual(res2["existing_count"], 8)
        self.assertEqual(res2["residual_deficit"], 0)
        self.assertEqual(res2["placed_count"], 0)
        self.assertEqual(res2["final_total_count"], 8)

    def test_floor_footprint_collision_helper_detects_chair_and_exempts_thin_rug(self):
        # Overlapping dining_chair_0 at (-0.75, 1.044) must report dining_chair_0, NOT hex_rug_0.
        tf_overlap = RigidTransform(
            rpy=RollPitchYaw(0.0, 0.0, math.radians(180.0)),
            p=[-0.75, 1.044, 0.0],
        )
        hits = self.tools.find_floor_footprint_collisions_for_transform(
            self.chair_asset, tf_overlap
        )
        self.assertEqual(hits, ["dining_chair_0"])

        # Free position on top of hex_rug_0 must report zero collisions.
        tf_free = RigidTransform(
            rpy=RollPitchYaw(0.0, 0.0, 0.0),
            p=[0.0, -1.048, 0.0],
        )
        self.assertEqual(
            self.tools.find_floor_footprint_collisions_for_transform(
                self.chair_asset, tf_free
            ),
            [],
        )

    def test_add_furniture_rejects_overlapping_chair_and_allows_free_pose_on_thin_rug(self):
        before_count = len(self.scene.objects)
        # Direct 400_S overlap onto dining_chair_0 (-0.75, 1.00) must be blocked at tool boundary.
        raw_reject = self.tools._add_furniture_to_scene_impl(
            asset_id="dining_chair",
            x=-0.75,
            y=1.044,
            z=0.0,
            yaw=180.0,
        )
        reject = json.loads(raw_reject)
        self.assertFalse(reject["success"], reject)
        self.assertEqual(reject["error_type"], "invalid_position")
        self.assertIn("dining_chair_0", reject["message"])
        self.assertIn("complete_furniture_around_anchor_tool", reject["message"])
        self.assertEqual(len(self.scene.objects), before_count)

        # Free pose resting on top of thin hex_rug_0 must succeed without false positive.
        raw_ok = self.tools._add_furniture_to_scene_impl(
            asset_id="dining_chair",
            x=0.0,
            y=-1.048,
            z=0.0,
            yaw=0.0,
        )
        ok = json.loads(raw_ok)
        self.assertTrue(ok["success"], ok)
        self.assertEqual(len(self.scene.objects), before_count + 1)

    def test_add_furniture_falls_back_to_base_transform_when_noise_causes_collision(self):
        # Base pose at (-0.08, 1.00) is clean (gap ~0.06m from dining_chair_0 at -0.75, width 0.61),
        # while a mocked noisy_transform pushed onto (-0.75, 1.04) collides -> must fall back to base!
        from unittest.mock import patch

        colliding_noisy = RigidTransform(
            rpy=RollPitchYaw(0.0, 0.0, math.radians(180.0)),
            p=[-0.75, 1.04, 0.0],
        )
        with patch(
            "scenesmith.furniture_agents.tools.furniture_tools.apply_placement_noise",
            return_value=colliding_noisy,
        ):
            raw = self.tools._add_furniture_to_scene_impl(
                asset_id="dining_chair",
                x=-0.05,
                y=1.00,
                z=0.0,
                yaw=180.0,
            )
        res = json.loads(raw)
        self.assertTrue(res["success"], res)
        self.assertAlmostEqual(res["position"]["x"], -0.05, places=3)
        self.assertAlmostEqual(res["position"]["y"], 1.00, places=3)

    def test_move_furniture_rejects_collision_with_other_chair_and_allows_self_nudge_on_rug(self):
        # Add a second chair at a clean spot, then verify moving it onto dining_chair_0 is blocked,
        # while nudging dining_chair_0 slightly on hex_rug_0 is allowed (self excluded).
        side_chair = _make_scene_object(
            "dining_chair_99", "dining_chair", (0.61, 0.56, 0.88), (0.0, -1.048, 0.0), 0.0
        )
        self.scene.objects[side_chair.object_id] = side_chair

        def _move_object(object_id: UniqueID, new_transform: RigidTransform):
            self.scene.objects[object_id].transform = new_transform

        self.scene.move_object.side_effect = _move_object

        raw_bad = self.tools._move_furniture_impl(
            object_id="dining_chair_99",
            x=-0.75,
            y=1.044,
            z=0.0,
            roll=0.0,
            pitch=0.0,
            yaw=180.0,
        )
        bad = json.loads(raw_bad)
        self.assertFalse(bad["success"], bad)
        self.assertEqual(bad["error_type"], "invalid_position")
        self.assertIn("dining_chair_0", bad["message"])
        self.assertIn("complete_furniture_around_anchor_tool", bad["message"])

        # Self-nudge of dining_chair_0 by 0.05m on top of hex_rug_0 must succeed.
        raw_self = self.tools._move_furniture_impl(
            object_id="dining_chair_0",
            x=-0.80,
            y=1.00,
            z=0.0,
            roll=0.0,
            pitch=0.0,
            yaw=180.0,
        )
        ok = json.loads(raw_self)
        self.assertTrue(ok["success"], ok)


if __name__ == "__main__":
    unittest.main()
