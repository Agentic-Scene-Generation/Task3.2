"""Direct external-target counterfactuals, one-choice learning, and factorial accounting."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

import pytest

from scenesmith.scene_expert.joint_experience import preference
from scenesmith.scene_expert.policy_batch import factorial_contrasts
from scenesmith.scene_expert.repair_endpoint import measure, summarize, transition


def test_first_live_checkpoint_requires_calibration_before_acquisition(
    monkeypatch, tmp_path
):
    from scenesmith.scene_expert import group_trial

    monkeypatch.setattr(group_trial, "check_assignment", lambda *_: {})
    plan = dict(kind="checkpoint", joint_action_policy={}, spec={})
    with pytest.raises(ValueError, match="frozen repair target"):
        group_trial.preflight(tmp_path, plan)
    plan["spec"]["repair_target"] = dict(
        stage="furniture",
        metric="spatial_accessibility",
        evaluation_source="rule_spatial_accessibility",
        access_side="front",
        subject_category="sideboard",
    )
    with pytest.raises(ValueError, match="calibration"):
        group_trial.preflight(tmp_path, plan)


def test_exposed_native_repair_target(tmp_path, monkeypatch):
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
        scene.restore_from_state_dict(read_json(path))
        assert json_value(scene.to_state_dict()) == base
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
    from scenesmith.scene_expert.slow_memory.paired_restoration import (
        equivalent_restored_state,
    )

    equivalent_restored_state(base, json_value(scene.to_state_dict()))
    # Explicitly keep a newly restored, already-passing state at the actual SDK tool boundary.
    import asyncio
    import json
    from hashlib import sha256
    from types import SimpleNamespace
    from agents.tool_context import ToolContext
    from scenesmith.scene_expert.joint_decision import (
        decision_environment,
        designer_tools,
        verify_choice_states,
    )

    scene.restore_from_state_dict(candidate)
    task = dict(namespace="exposed", id="407", row_sha256="cpu-control", split="train")
    policy = dict(seconds=300, tool_calls=7, recall={"arm": "off"}, repair_spec=spec)
    prompt = scene.scene_expert_original_description
    monkeypatch.setenv(
        "SCENEEXPERT_JOINT_DECISION",
        decision_environment(
            root,
            tmp_path,
            "cpu-control",
            policy,
            {sha256(prompt.encode()).hexdigest(): task},
        ),
    )
    tools = designer_tools(SimpleNamespace(scene=scene, cfg=cfg))

    def invoke(name, args):
        ctx = ToolContext(
            context=None,
            tool_name=name,
            tool_call_id=name,
            tool_arguments=json.dumps(args),
        )
        return json.loads(
            asyncio.run(tools[name].on_invoke_tool(ctx, ctx.tool_arguments))
        )

    offer = invoke("inspect_joint_repair", {})
    assert offer["options"] == ["keep", "native_repair"]
    response = invoke(
        "choose_joint_repair", dict(decision_id=offer["decision_id"], action="keep")
    )
    assert response["tool_calls"] == 0 and response["outcome"] == "keep"
    saved = tmp_path / "joint_decisions" / "407"
    pre = read_json(saved / "observed_state.json")
    evidence = read_json(saved / "offer.json")
    result = read_json(saved / "outcome.json")
    live = measure(read_json(saved / "observed_report.json"), pre, spec)
    unit = dict(
        before=evidence["prestate_sha256"],
        report_before=evidence["visible_report_sha256"],
        after=result["resulting_state_sha256"],
        action_selected="keep",
    )
    assert live["target"] == live["guard"] == "pass"
    assert verify_choice_states(
        tmp_path, unit, pre, live, json_value(scene.to_state_dict()), spec, [], {}
    )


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


@pytest.mark.parametrize(
    "action,prior,rescued,quality,allowed",
    [
        ("keep", "pass", False, True, True),
        ("keep", "fail", False, False, False),
        ("rigid_front_clearance.v1", "fail", True, True, True),
        ("rigid_front_clearance.v1", "fail", False, False, False),
    ],
)
def test_fast_choice_admission_after_independent_review(
    tmp_path, monkeypatch, action, prior, rescued, quality, allowed
):
    import json
    from scenesmith.scene_expert import joint_experience
    from scenesmith.scene_expert.group_capture import reference
    from scenesmith.scene_expert.joint_memory import verified_operation

    path = tmp_path / "window.json"
    path.write_text(json.dumps({"schema_version": joint_experience.SCHEMA}))
    entry = dict(task={"split": "train"}, window=reference(tmp_path, path))
    source = dict(
        task=entry["task"],
        cohort="fixture",
        unit={"action_selected": action},
        spec={"repair_target": {}},
        grade=dict(
            before={"target": prior},
            retained_quality=quality,
            harm=False,
            rescued=rescued,
        ),
    )
    monkeypatch.setattr(joint_experience, "reviewed", lambda *_: source)
    result = verified_operation(tmp_path, entry, "fixture")
    assert (result is not None) == allowed
    if allowed:
        assert result["operation"] == action
    with pytest.raises(ValueError, match="TRAIN cohort"):
        verified_operation(tmp_path, entry, "different")
