"""Direct external-target counterfactuals, one-choice learning, and factorial accounting."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

import pytest

from scenesmith.scene_expert.joint_experience import preference
from scenesmith.scene_expert.policy_batch import factorial_contrasts
from scenesmith.scene_expert.repair_endpoint import measure, summarize, transition


def test_exposed_native_repair_target():
    root = Path.cwd()
    if not (
        root / "outputs/slow_memory/qwen38_design_pairs_091_count_conservation"
    ).is_dir():
        pytest.skip("requires original exposed TRAIN geometry on AFS")
    from omegaconf import OmegaConf
    from scenesmith.agent_utils.room import RoomScene
    from scenesmith.scene_expert.joint_repair import transact
    from scenesmith.scene_expert.joint_replay import exposed_plan
    from scenesmith.scene_expert.slow_memory.paired import read_json
    from scenesmith.scene_expert.slow_memory.paired_runtime import json_value
    from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

    plan = exposed_plan(root)
    snap = read_json(root / plan["snapshot"]["path"])
    path = root / plan["state"]["path"]
    scene = RoomScene(
        room_geometry=None,
        scene_dir=path.parent / "raw_scene" / snap["room_relative"],
        room_id=snap["room_id"],
        room_type=snap["room_id"],
    )
    scene.restore_from_state_dict(read_json(path))
    scene.scene_expert_original_description = snap["scene_attributes"][
        "scene_expert_original_description"
    ]
    cfg = OmegaConf.create(snap["cfg"])
    before, _ = score_raw_candidate(scene, cfg)
    base = json_value(scene.to_state_dict())
    (rule,) = [
        c
        for c in before["case_pack"]["intent_contract"]["constraints"]
        if c["relation"] == "surround" and c.get("source") == "explicit_prompt"
    ]
    spec = dict(
        constraint_id=rule["constraint_id"],
        constraint=rule,
        max_horizontal_aabb_gap_m=0.5,
        protected_checks=["intent_contract__intent_dd639be2e7df__tea_cart_0__window_1"],
        repair_target=dict(
            stage="furniture",
            metric="spatial_accessibility",
            subject_category="sideboard",
            access_side="front",
            evaluation_source="rule_spatial_accessibility",
        ),
    )
    initial = measure(before, base, spec)
    assert (initial["target"], initial["guard"]) == ("fail", "pass"), initial

    def run(spec, **kwargs):
        return transact(
            scene,
            cfg,
            before,
            max_calls=7,
            deadline=monotonic() + 300,
            repair_spec=spec,
            protected_checks=spec["protected_checks"],
            **kwargs,
        )

    candidate, receipt = run(spec)
    assert candidate is not None, receipt["reason"]
    grade = receipt["repair_grade"]
    assert grade["rescued"] and not grade["harm"] and len(receipt["calls"]) == 7
    assert grade["after"]["historical_group"] == initial["historical_group"] == "pass"
    retained = transition(grade["after"], grade["after"])
    assert (
        retained["retained_quality"]
        and not retained["triggered"]
        and not retained["rescued"]
    )
    absent = measure(
        before,
        base,
        dict(
            spec,
            repair_target=dict(
                spec["repair_target"], subject_category="absent-fixture"
            ),
        ),
    )
    assert (
        transition(absent, absent)["triggered"] is False
        and absent["target"] == "absent"
    )
    assert transition(initial, absent)["rescued"] is None
    conflict = dict(spec, protected_checks=[initial["witness"]])
    assert run(conflict)[1]["calls"] == []

    def missing(sc, cfg):
        report, proof = score_raw_candidate(sc, cfg)
        report["case_pack"]["physics_evidence"]["raw_state_sha256"] = None
        return report, proof

    rejected, receipt = run(spec, score=missing)
    assert (
        rejected is None and len(receipt["calls"]) == 7 and receipt["baseline_restored"]
    )
    assert json_value(scene.to_state_dict()) == base


def test_choice_pair_has_one_completion_per_executed_option():
    unit = dict(
        before="state",
        report_before="report",
        menu=["keep", "rigid_front_clearance.v1"],
        budget=7,
        request=dict(messages=["prefix"], tools=["choose"]),
        action_selected="keep",
    )
    a = dict(
        task=dict(split="train", family="fixture"),
        cohort="cohort",
        spec={},
        opportunity={},
        unit=unit,
        grade=dict(
            before=dict(guard="pass", target="fail"),
            result_state_verified=True,
            retained_quality=False,
        ),
        completion={"role": "assistant", "content": "keep"},
    )
    b = deepcopy(a)
    b["unit"]["action_selected"] = "rigid_front_clearance.v1"
    b["grade"]["retained_quality"] = True
    b["completion"]["content"] = "translate"
    assert preference(a, b)["chosen"] == [b["completion"]]
    assert preference(b, a)["rejected"] == [a["completion"]]
    for key, val in (
        ("action_selected", "keep"),
        ("budget", 8),
        ("menu", []),
        ("request", {}),
    ):
        wrong = deepcopy(b)
        wrong["unit"][key] = val
        assert preference(a, wrong) is None
    b["grade"]["result_state_verified"] = False
    assert preference(a, b) is None


def test_factorial_and_unknown_denominators():
    def stratum(base, adapter):
        row = dict(
            case_id="fixture",
            raw_row_sha256="original",
            native_launch_receipts={},
            inference_ready=True,
            outcomes=dict(base=base, adapter=adapter),
        )
        return dict(phase="development", matched_contract={}, families={"one": row})

    off, on = stratum(False, False), stratum(False, True)
    assert factorial_contrasts(dict(off=off, on=on))["paired_means"]["interaction"] == 1
    assert factorial_contrasts(dict(off=off))["paired_means"]["interaction"] is None
    on["matched_contract"]["seed"] = 0
    with pytest.raises(ValueError):
        factorial_contrasts(dict(off=off, on=on))
    rows = [
        dict(triggered=True, rescued=True, harm=False, result_state_verified=True),
        None,
    ]
    counts = summarize(rows)
    assert (counts["assigned"], counts["rescued"], counts["unknown"]) == (2, 1, 1)
    assert counts["conditional_rescue_rate"] is counts["allocated_rescue_rate"] is None
