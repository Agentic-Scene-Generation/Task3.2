import copy
import pytest

from scenesmith.scene_expert.geometry_lineage import geometry_digest, geometry_keys
from scenesmith.scene_expert.slow_memory.success_trajectory import partition


def allocation(name, fold, **geometry):
    return dict(assignment_id=name, namespace="sceneeval500", task_id=name, family=name,
                prompt_sha256=name, raw_row_sha256=name, split=fold, **geometry)


def test_null_parents_and_derivation_chain():
    fresh = dict(geometry_source="fresh_text", parent_sha256=None)
    a, b = allocation("a", "train", **fresh), allocation("b", "validation", **fresh)
    partition([a, b])
    parent, child = "a" * 64, "b" * 64
    a.update(geometry_source="reused", parent_sha256=parent, ancestors=[], source_ref="original")
    b.update(geometry_source="reused", parent_sha256=child, ancestors=[parent], source_ref="derived")
    with pytest.raises(ValueError, match="cross-fold geometry"):
        partition([a, b])
    with pytest.raises(ValueError):
        geometry_keys(dict(fresh, parent_sha256=parent))
    with pytest.raises(ValueError):
        geometry_keys(dict(geometry_source="unknown", parent_sha256=None))
    assert not geometry_keys(dict(geometry_source="unknown", parent_sha256=None,
                                  unknown_reason="missing ledger", potential_overlaps=["428"]))


def test_geometry_fingerprint_uses_native_walls_and_openings():
    walls = [dict(start_point=a, end_point=b, openings=[]) for a,b in
             [((0,0),(0,3)), ((0,3),(2,3)), ((2,3),(2,0)), ((2,0),(0,0))]]
    walls[0]["openings"] = [dict(opening_type="door", width=.8, height=2, sill_height=0, position_along_wall=1)]
    house = dict(layout=dict(placed_rooms=[dict(walls=walls)],wall_height=3))
    alternate = copy.deepcopy(house)
    alternate.update(timestamp=22, rooms={"foo": "different furnishings"})
    other = alternate["layout"]["placed_rooms"][0]["walls"]
    other.reverse()
    door = other[-1]
    door.update(start_point=(0,3),end_point=(0,0))
    door["openings"][0]["position_along_wall"] = 2
    assert geometry_digest(house) == geometry_digest(alternate)
    door["openings"][0]["width"] = 1.5
    assert geometry_digest(house) != geometry_digest(alternate)
