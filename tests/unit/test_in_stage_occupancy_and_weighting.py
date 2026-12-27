"""Unit tests for in-stage occupancy-aware residual slot operator and balanced EDIT/KEEP weighting.

Directly validates the three SceneRSI final3 root causes (RC-1, RC-2, BUG-B):
- RC-1: Eliminates 92.1% dining_chair_0 overlap (400_S) and 1 + 8 = 9 over-placement (400_FS).
- RC-2: Enforces KEEP : EDIT >= 1 : 2 weighting (positive_only forbidden) and 100% clean-room KEEP gate.
- BUG-B: Exempts thin floor coverings (height <= 0.05m or rug/carpet/mat) from floor collision checks.
"""

from __future__ import annotations

import math

import pytest

from scenesmith.scene_expert.explicit_geometry import (
    CandidateSlot,
    FloorFootprint,
    check_floor_footprint_collision,
    filter_residual_candidate_slots,
    generate_anchor_ring_candidate_slots,
    is_thin_floor_covering,
    plan_residual_anchor_ring_slots,
    rect2d_overlap_area,
    rect2d_overlaps,
    world_xy_aabb_from_dimensions,
    world_xy_aabb_from_local_bbox,
)
from scenesmith.scene_expert.slow_memory.balanced_weighting import (
    compute_balanced_edit_keep_weights,
    evaluate_clean_room_keep_gate,
)


def _room_400_footprints(*, include_rug: bool = False) -> list[FloorFootprint]:
    table_bounds = (-1.482, -0.55, 1.482, 0.55)
    chair0_bounds = world_xy_aabb_from_dimensions(-0.75, 1.00, (0.61, 0.56), 177.2)
    fps = [
        FloorFootprint(
            object_id="dining_table_0",
            name="dining_table",
            category="dining_table",
            bounds_xy=table_bounds,
            center_xy=(0.0, 0.0),
            yaw_deg=0.0,
            height_m=0.76,
            is_floor_covering=False,
        ),
        FloorFootprint(
            object_id="dining_chair_0",
            name="dining_chair",
            category="dining_chair",
            bounds_xy=chair0_bounds,
            center_xy=(-0.75, 1.00),
            yaw_deg=177.2,
            height_m=0.88,
            is_floor_covering=False,
        ),
    ]
    if include_rug:
        fps.append(
            FloorFootprint(
                object_id="hex_rug_0",
                name="hex_rug",
                category="rug",
                bounds_xy=(-2.2, -1.8, 2.2, 1.8),
                center_xy=(0.0, 0.0),
                yaw_deg=0.0,
                height_m=0.0254,
                is_floor_covering=True,
            )
        )
    return fps


def test_thin_floor_covering_exemption_and_false_positive_guards():
    assert is_thin_floor_covering(category="rug", name="hex_rug_0", height_m=0.0254) is True
    assert is_thin_floor_covering(category="carpet", name="woven_carpet_1", height_m=0.08) is True
    assert is_thin_floor_covering(category="floor_mat", name="entry_mat_0", height_m=0.02) is True
    assert is_thin_floor_covering(category="custom_pad", name="flat_piece", height_m=0.04) is True
    assert is_thin_floor_covering(
        category="unknown", name="flat", bbox_min=[-1, -1, 0.0], bbox_max=[1, 1, 0.03]
    ) is True

    # Solid furniture must NEVER be exempted (even words containing 'mat' like mattress).
    assert is_thin_floor_covering(category="mattress", name="queen_mattress_0", height_m=0.30) is False
    assert is_thin_floor_covering(category="dining_chair", name="dining_chair_0", height_m=0.88) is False
    assert is_thin_floor_covering(category="side_table", name="metal_side_table_0", height_m=0.55) is False


def test_rotated_world_xy_aabb_matches_exact_corners():
    # 1.0 x 0.4 box rotated 90 deg around (2.0, -1.0) becomes 0.4 x 1.0 centered at (2.0, -1.0).
    rect = world_xy_aabb_from_local_bbox((-0.5, -0.2), (0.5, 0.2), (2.0, -1.0), 90.0)
    assert rect == pytest.approx((1.8, -1.5, 2.2, -0.5), abs=1e-9)


def test_400_s_overlapping_chair_slot_is_rejected_by_occupancy_filter():
    fps = _room_400_footprints()
    # Exact 7 candidate poses emitted by final3 400_S (op #3 collided 92.1% with dining_chair_0).
    s_candidates = [
        CandidateSlot(-0.75, -1.048, 0.0, "s_0"),
        CandidateSlot(0.0, -1.048, 0.0, "s_1"),
        CandidateSlot(0.75, -1.048, 0.0, "s_2"),
        CandidateSlot(-0.75, 1.044, 180.0, "s_3_collides_chair0"),
        CandidateSlot(0.0, 1.044, 180.0, "s_4"),
        CandidateSlot(0.75, 1.044, 180.0, "s_5"),
        CandidateSlot(1.832, -0.002, 90.0, "s_6"),
    ]
    res = filter_residual_candidate_slots(
        candidate_slots=s_candidates,
        item_dimensions_xy=(0.61, 0.56),
        item_height_m=0.88,
        item_category="dining_chair",
        item_name="dining_chair",
        existing_footprints=fps,
        target_total_count=8,
        room_bounds_xy=(-3.0, -2.5, 3.0, 2.5),
    )
    assert res.existing_matching_count == 1
    assert res.residual_deficit == 7
    assert len(res.selected_slots) == 6
    assert any(
        r["slot_label"] == "s_3_collides_chair0"
        and r["reason"] == "overlaps_existing_floor_object"
        and "dining_chair_0" in r["conflicting_object_ids"]
        for r in res.rejected_slots
    )


def test_400_fs_overcount_is_truncated_to_residual_deficit_and_collisions_rejected():
    fps = _room_400_footprints()
    # 8 free-ish candidate poses when 1 chair already exists -> must never exceed DeltaN = 7!
    fs_candidates = [
        CandidateSlot(-0.90, 0.898, 180.0, "fs_0_collides_chair0"),
        CandidateSlot(0.00, 0.98, 180.0, "fs_1"),
        CandidateSlot(0.90, 0.98, 180.0, "fs_2"),
        CandidateSlot(-0.90, -0.98, 0.0, "fs_3"),
        CandidateSlot(0.00, -0.98, 0.0, "fs_4"),
        CandidateSlot(0.90, -0.98, 0.0, "fs_5"),
        CandidateSlot(1.90, 0.00, 90.0, "fs_6"),
        CandidateSlot(-1.90, 0.00, -90.0, "fs_7"),
        CandidateSlot(1.90, 0.98, 180.0, "fs_8_excess"),
    ]
    res = filter_residual_candidate_slots(
        candidate_slots=fs_candidates,
        item_dimensions_xy=(0.61, 0.56),
        item_height_m=0.88,
        item_category="dining_chair",
        item_name="dining_chair",
        existing_footprints=fps,
        target_total_count=8,
        room_bounds_xy=(-3.0, -2.5, 3.0, 2.5),
    )
    assert res.residual_deficit == 7
    assert len(res.selected_slots) == 7
    assert res.existing_matching_count + len(res.selected_slots) == 8
    assert any(r["slot_label"] == "fs_0_collides_chair0" for r in res.rejected_slots)
    assert any(
        r["slot_label"] == "fs_8_excess" and r["reason"] == "exceeds_residual_deficit"
        for r in res.rejected_slots
    )


def test_auto_ring_generator_completes_400_to_exact_8_chairs_with_thin_rug_exempt():
    fps = _room_400_footprints(include_rug=True)
    ring_slots = generate_anchor_ring_candidate_slots(
        (-1.482, -0.55, 1.482, 0.55),
        (0.61, 0.56),
        target_total_count=8,
        side_clearance_m=0.14,
        end_clearance_m=0.14,
        include_ends=True,
    )
    # West doorway far enough not to block the chair at x=-1.902, or block west wall [-3.0, -2.25]
    door_rects = [("west_door_0", (-3.0, -0.6, -2.25, 0.6))]
    res = filter_residual_candidate_slots(
        candidate_slots=ring_slots,
        item_dimensions_xy=(0.61, 0.56),
        item_height_m=0.88,
        item_category="dining_chair",
        item_name="dining_chair",
        existing_footprints=fps,
        target_total_count=8,
        room_bounds_xy=(-3.0, -2.5, 3.0, 2.5),
        opening_rects_xy=door_rects,
    )
    assert res.existing_matching_count == 1
    assert res.residual_deficit == 7
    assert len(res.selected_slots) == 7
    assert res.existing_matching_count + len(res.selected_slots) == 8

    # Verify zero collision against dining_table_0, dining_chair_0, door, and pairwise.
    chair_rects = [
        world_xy_aabb_from_dimensions(s.x, s.y, (0.61, 0.56), s.yaw_deg)
        for s in res.selected_slots
    ]
    for rect in chair_rects:
        assert check_floor_footprint_collision(rect, fps, tol=0.01) == []
        assert not rect2d_overlaps(rect, door_rects[0][1], tol=0.01)
    for i in range(len(chair_rects)):
        for j in range(i + 1, len(chair_rects)):
            assert rect2d_overlap_area(chair_rects[i], chair_rects[j]) == pytest.approx(0.0, abs=1e-6)

    # Verify inward-facing yaw convention matches SceneSmith (+Y at 0 deg).
    for s in res.selected_slots:
        fx = -math.sin(math.radians(s.yaw_deg))
        fy = math.cos(math.radians(s.yaw_deg))
        # Dot product with vector from chair toward table center (0, 0) must be strictly positive.
        assert fx * (-s.x) + fy * (-s.y) > 0.5


def test_doorway_blocking_west_end_is_filtered_out():
    fps = _room_400_footprints()
    ring_slots = generate_anchor_ring_candidate_slots(
        (-1.482, -0.55, 1.482, 0.55),
        (0.61, 0.56),
        target_total_count=8,
        include_ends=True,
    )
    # Deep doorway clearance intruding to x=-1.70 blocks west_end (-1.902, 0.0).
    blocking_door = [("west_door_deep", (-3.0, -0.7, -1.70, 0.7))]
    res = filter_residual_candidate_slots(
        candidate_slots=ring_slots,
        item_dimensions_xy=(0.61, 0.56),
        item_height_m=0.88,
        item_category="dining_chair",
        item_name="dining_chair",
        existing_footprints=fps,
        target_total_count=8,
        room_bounds_xy=(-3.0, -2.5, 3.0, 2.5),
        opening_rects_xy=blocking_door,
    )
    assert any(
        r["slot_label"] == "west_end" and r["reason"] == "overlaps_opening_clearance"
        for r in res.rejected_slots
    )
    for s in res.selected_slots:
        assert not rect2d_overlaps(
            world_xy_aabb_from_dimensions(s.x, s.y, (0.61, 0.56), s.yaw_deg),
            blocking_door[0][1],
            tol=0.01,
        )


def test_plan_residual_anchor_ring_slots_adapts_when_west_door_blocks_west_end():
    fps = _room_400_footprints(include_rug=True)
    # West door clearance blocking west_end (-1.902, 0.0) just like real room 400!
    west_door = [("west_door_0", (-3.0, -0.6, -2.05, 0.6))]
    res = plan_residual_anchor_ring_slots(
        anchor_bounds_xy=(-1.482, -0.55, 1.482, 0.55),
        item_dimensions_xy=(0.61, 0.56),
        item_height_m=0.88,
        item_category="dining_chair",
        item_name="dining_chair",
        existing_footprints=fps,
        target_total_count=8,
        room_bounds_xy=(-3.0, -2.5, 3.0, 2.5),
        opening_rects_xy=west_door,
    )
    assert res.existing_matching_count == 1
    assert res.residual_deficit == 7
    assert len(res.selected_slots) == 7
    for s in res.selected_slots:
        rect = world_xy_aabb_from_dimensions(s.x, s.y, (0.61, 0.56), s.yaw_deg)
        assert check_floor_footprint_collision(rect, fps, tol=0.01) == []
        assert not rect2d_overlaps(rect, west_door[0][1], tol=0.01)


def test_391_side_table_on_hex_rug_has_zero_false_collision():
    rug = FloorFootprint(
        object_id="hex_rug_0",
        name="hex_rug",
        category="rug",
        bounds_xy=(-2.0, -1.5, 2.0, 1.5),
        center_xy=(0.0, 0.0),
        height_m=0.0254,
        is_floor_covering=True,
    )
    table_rect = world_xy_aabb_from_dimensions(-1.384, 0.445, (0.50, 0.50), 0.7)
    assert check_floor_footprint_collision(table_rect, [rug], tol=0.01) == []


def test_already_satisfied_count_adds_zero_items():
    fps = _room_400_footprints()
    res = filter_residual_candidate_slots(
        candidate_slots=[CandidateSlot(0.0, -1.0, 0.0, "extra")],
        item_dimensions_xy=(0.61, 0.56),
        item_category="dining_chair",
        item_name="dining_chair",
        existing_footprints=fps,
        target_total_count=1,
    )
    assert res.residual_deficit == 0
    assert res.selected_slots == ()
    assert res.rejected_slots[0]["reason"] == "exceeds_residual_deficit"


def test_balanced_edit_keep_weights_rejects_positive_only_and_enforces_ratio():
    # 12 EDIT across 4 families (unbalanced 4, 4, 2, 2) + 4 KEEP controls (Astra 6.3 shape)
    edit_trajs = (
        [{"trajectory_id": f"e_a_{i}", "family": "fam_a", "target_plan": {"decision": "EDIT"}} for i in range(4)]
        + [{"trajectory_id": f"e_b_{i}", "family": "fam_b", "target_plan": {"decision": "EDIT"}} for i in range(4)]
        + [{"trajectory_id": f"e_c_{i}", "family": "fam_c", "target_plan": {"decision": "EDIT"}} for i in range(2)]
        + [{"trajectory_id": f"e_d_{i}", "family": "fam_d", "target_plan": {"decision": "EDIT"}} for i in range(2)]
    )
    keep_trajs = [
        {"trajectory_id": f"k_{i}", "family": f"fam_{i}", "target_plan": {"decision": "KEEP"}}
        for i in range(4)
    ]

    with pytest.raises(ValueError, match="positive-only training is forbidden"):
        compute_balanced_edit_keep_weights(edit_trajs, require_keep_controls=True)

    weights = compute_balanced_edit_keep_weights(edit_trajs + keep_trajs)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    keep_sum = sum(weights[t["trajectory_id"]] for t in keep_trajs)
    edit_sum = sum(weights[t["trajectory_id"]] for t in edit_trajs)
    assert keep_sum == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert edit_sum == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert keep_sum / edit_sum >= 0.5 - 1e-12  # KEEP : EDIT >= 1 : 2

    # Family-equal weighting inside EDIT: each of the 4 families gets (2/3)/4 = 1/6.
    for fam in ("fam_a", "fam_b", "fam_c", "fam_d"):
        fam_total = sum(weights[t["trajectory_id"]] for t in edit_trajs if t["family"] == fam)
        assert fam_total == pytest.approx(1.0 / 6.0, abs=1e-12)


def test_clean_room_keep_gate_catches_391_false_edit():
    passing = evaluate_clean_room_keep_gate(
        [
            {"case_id": "391", "decision": "KEEP", "operations": []},
            {"case_id": "441", "decision": "KEEP", "operations": []},
        ]
    )
    assert passing["passed"] is True
    assert passing["keep_rate"] == 1.0

    failing = evaluate_clean_room_keep_gate(
        [
            {"case_id": "391", "decision": "EDIT", "operations": [{"tool": "move_furniture_tool"}]},
            {"case_id": "441", "decision": "KEEP", "operations": []},
        ]
    )
    assert failing["passed"] is False
    assert failing["false_edit_cases"] == ["391"]
    assert failing["keep_rate"] == 0.5
