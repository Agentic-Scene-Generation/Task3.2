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

def test_signed_family_draw_excludes_reserved_and_donor_before_sampling(tmp_path, monkeypatch):
    import hashlib
    import json
    from pathlib import Path
    from scenesmith.scene_expert import natural_visit as visit
    from scenesmith.scene_expert.group_census import SOURCE, official_rows, row_sha256
    from scenesmith.scene_expert.slow_memory.repair_census import METADATA

    def save(path, obj):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(obj).encode()
        f.write_bytes(raw)
        return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())

    rows = {r["ID"]: r for r in official_rows(Path(__file__).resolve().parents[2] / SOURCE)}
    (tmp_path / SOURCE).parent.mkdir(parents=True)
    (tmp_path / SOURCE).write_bytes((Path(__file__).resolve().parents[2] / SOURCE).read_bytes())
    ids = ["381", "419", "428"]
    campaign = save("c/campaign.json", {"tasks": [
        dict(sceneeval_id=k, prompt=rows[k]["Description"], split="train") for k in ids]})
    metadata = save(METADATA, dict(metadata_files={campaign["path"]: campaign["sha256"]}))
    monkeypatch.setattr(visit, "METADATA_SHA", metadata["sha256"])
    lineage = {k: dict(family="family-"+k, geometry_source="fresh_text", parent_sha256=None,
                       historical_inputs=[], family_rationale="CPU fixture ruling", potential_overlaps=[], aliases=[],
                       raw_row_sha256=row_sha256(rows[k]), prompt_sha256=hashlib.sha256(rows[k]["Description"].encode()).hexdigest())
               for k in set(ids) | visit.EXPOSED | {"407", "411", "477"}}
    donor = dict(lineage["428"], case_id="999", namespace="fixture", run_id="one",
                 geometry_source="reused", parent_sha256="1"*64, ancestors=["2"*64], source_ref="archived")
    auth = save("fast.json", dict(sources=[donor]))
    rulings = dict(approved=True, reviewer="cpu-fixture", campaigns=[campaign], lineage=lineage,
                   source_authorization=auth, fast_donors=[donor])
    cohort = dict(lineage=lineage, campaigns=[campaign], seed=24, eligible_by_family={"family-381": ["381"]})
    target = dict(case_id="381", namespace="sceneeval500", protected_geometry_sha256=["1"*64,"2"*64], historical_inputs=[],
                  **{k:lineage["381"][k] for k in ("family","geometry_source","parent_sha256","raw_row_sha256","prompt_sha256")})
    def plan():
        signed = save("rulings.json", rulings)
        return dict(schema_version=visit.SCHEMA, purpose="natural_first_visit", arm_order=["base"],
                    dataset_namespace="sceneeval500", pair_id="cpu", target=target, inclusion_probability=[1,1],
                    cohort_manifest=save("cohort.json",cohort), family_review=signed, source_authorization=auth,
                    draw_seed=save("seed.json",dict(family_review=signed,seed=24)))
    assert visit.selected_target(tmp_path, plan())[0] == target
    lineage["411"].update(geometry_source="unknown", unknown_reason="fixture ambiguity", potential_overlaps=["381"])
    with pytest.raises(ValueError, match="frame"):
        visit.selected_target(tmp_path, plan())
