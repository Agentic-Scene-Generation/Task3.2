"""CPU-only use contracts. No production grants or persisted reviewer credentials."""

import json
import os
from pathlib import Path
from copy import deepcopy
import pytest

from scenesmith.scene_expert import natural_visit as nv
from scenesmith.scene_expert.qwen4 import cards, contract as q, launch, use, visit
from scenesmith.scene_expert.qwen4.candidates import reply_reference
from scenesmith.scene_expert.slow_memory.success_trajectory import export
from tests.unit import test_q4_visit as native


def save(name, data):
    directory = os.getenv("SCENERSI_Q4_TEST_EVIDENCE")
    if directory:
        with (Path(directory) / name).open("x") as f:
            json.dump(data, f, sort_keys=True)


def _plan(tmp_path, dev=True):
    native._setup(tmp_path, "multi")
    plan = visit._json(tmp_path / "visit_plan.json")
    src = Path(use.__file__).with_name("development_preview.json")
    assert q.file_sha(src) == use.PROPOSAL
    entry = visit._json(src)["entries"][0]
    target = dict(
        case_id=entry["case_id"] if dev else "control",
        namespace="sceneeval500",
        family=entry["family"] if dev else "fixture",
        geometry_source="fresh_text",
        parent_sha256=None,
        protected_geometry_sha256=["3" * 64],
        raw_row_sha256=entry["raw_row_sha256"] if dev else "2" * 64,
        prompt_sha256=(
            entry["prompt_sha256"] if dev else plan["target"]["prompt_sha256"]
        ),
    )
    purpose = "paired_engineering_only" if dev else "candidate_collection"
    plan.update(
        schema_version=use.DEVELOPMENT if dev else nv.SCHEMA,
        target=target,
        arm_order=["base"],
        dataset_namespace="sceneeval500",
        purpose=purpose if dev else "natural_first_visit",
        use_purpose=purpose,
        budget={"fixture": 1},
        inclusion_probability=[1, 1],
        allowed_consumers=list(use.READERS[purpose]),
        cohort_manifest=dict(path="fixture", sha256="1" * 64),
        checks=dict(returned=["a"], final=["b"]),
        assessor_sha256="4" * 64,
        hard_limit_sec=3600,
    )
    if dev:
        plan["repair_observation"]["prompt_sha256"] = target["prompt_sha256"]
    return plan, entry


@pytest.mark.parametrize("dev", [True, False])
def test_precommit_and_split(tmp_path, dev):
    plan, _ = _plan(tmp_path, dev)
    with pytest.raises((ValueError, KeyError)):
        use.permission(plan)
    # In-memory contract vectors only. Never call run or manufacture platform IDs.
    plan["use_review"] = dict(
        binding=use.binding(plan), reviewer="fixture_reader", approved=True
    )
    allocation = nv.assignment_for(plan, q.digest(plan), plan["target"])
    _launch_contract(tmp_path, plan, allocation)
    assert allocation["split"] == ("development" if dev else "train")
    assert allocation["provenance"] == ("development" if dev else "natural")
    assert (
        allocation["use"]["execution_training"]
        is allocation["use"]["training_authorized"]
        is False
    )
    for edit in [
        dict(budget={"fixture": 2}),
        dict(allowed_consumers=["teacher"]),
        dict(use_purpose="inference_only"),
        dict(fast_condition=None),
        dict(attempt_id="second"),
        dict(memory_sha256={"different": "b" * 64}),
        dict(target=dict(plan["target"], parent_sha256="0" * 64)),
        dict(assessor_sha256="a" * 64),
    ]:
        with pytest.raises(ValueError):
            use.permission(dict(plan, **edit))
    if not dev:
        for edit in [
            dict(fast_only=True),
            dict(teacher_authorized=False),
            dict(training_authorized=True),
        ]:
            with pytest.raises(ValueError):
                use.binding(dict(plan, **edit))
        receive = dict(
            plan,
            use_purpose="receiver",
            allowed_consumers=["receiver_audit"],
            fast_condition="certified_history",
        )
        with pytest.raises((KeyError, ValueError)):
            use.binding(receive)
        assert (
            use.binding(
                dict(receive, readonly_parent_sha256=q.digest(plan["memory_sha256"]))
            )["purpose"]
            == "receiver"
        )
    result = export(
        tmp_path,
        dict(assignments=[allocation], behavior_policy=plan["behavior_policy"]),
        dict(attempts={}),
    )
    assert (
        not result["trajectories"]
        and result["ledger"][0]["split"] == allocation["split"]
    )
    if dev:
        assert result["counts"] == {} and result["recoverable_fraction"] is None


def _launch_contract(root, plan, assignment):
    """Exercise real receipt construction and grant checks with in-memory dry-run values."""
    policy = visit._json(root / "policy.json")
    pin = q.digest(plan)
    allocation = dict(
        job_uid="dry-run",
        worker_uid="dry-run",
        arm="base",
        replicas=1,
        restarts=0,
        gpu_count=1,
        hard_limit_sec=plan["hard_limit_sec"],
        plan_sha256=pin,
        use_sha256=assignment["use_sha256"],
    )
    case = nv.AssignedCase(0, native.PROMPT)
    receipt = nv.launch_receipt(
        plan, pin, plan["target"], case, root, policy, allocation, {"records": {}}
    )
    assert (
        receipt["use"] == assignment["use"]
        and receipt["source"] == assignment["provenance"]
    )
    approval = dict(
        approved=True,
        reviewer="fixture_reader",
        scope=use.scope(plan),
        q4_scope=visit.VERSION,
        authorized_arms=["base"],
        use_sha256=assignment["use_sha256"],
        plan_sha256=pin,
    )
    visit._check_grant(plan, receipt, assignment, approval, allocation)
    for altered, grant, resource in [
        (dict(assignment, split="test"), approval, allocation),
        (assignment, dict(approval, scope="q8_service_only"), allocation),
        (assignment, dict(approval, use_sha256="f" * 64), allocation),
        (assignment, approval, dict(allocation, use_sha256="e" * 64)),
    ]:
        with pytest.raises(ValueError):
            visit._check_grant(plan, receipt, altered, grant, resource)


def test_development_route(tmp_path, monkeypatch):
    plan, entry = _plan(tmp_path)
    src = Path(use.__file__).with_name("development_preview.json")
    roster = dict(
        phase="development",
        approved=True,
        reviewer="fixture_reader",
        schema=use.DEVELOPMENT,
        execution_order=["A", "B"],
        owner="A",
        isolated=True,
        training=False,
        official_test=False,
        attempt_id=plan["attempt_id"],
        assignment_id=plan["assignment_id"],
        entry=entry,
        protected_geometry_sha256=plan["target"]["protected_geometry_sha256"],
        proposal=dict(path="proposal", sha256=q.file_sha(src)),
    )
    raw = visit._json(src)
    inputs = {"fixture": raw, "proposal": raw}
    monkeypatch.setattr(use, "bound_json", lambda root, ref, name: inputs[ref["path"]])
    root = Path(os.environ.get("Q4_HISTORY_ROOT", Path(__file__).resolve().parents[2]))
    with pytest.raises(ValueError):
        launch.development_case(root, plan)
    # This isolated routing vector has no signed history. Real files are exercised
    # separately in test_q4_protection without replacing the reader.
    from scenesmith.scene_expert.qwen4 import protection
    monkeypatch.setattr(protection, "reviewed", lambda root, r: r["protected_geometry_sha256"])
    inputs["fixture"] = roster
    if "Q4_HISTORY_ROOT" not in os.environ:
        from scenesmith.scene_expert.qwen4 import preview

        monkeypatch.setattr(
            preview,
            "preview",
            lambda root, p: dict(development={entry["case_id"]: entry}),
        )
    target, case = nv.selected_target(root, plan)
    assert (
        target["case_id"] == "461"
        and q.sha(case.prompt.encode()) == entry["prompt_sha256"]
    )
    for edit in [
        dict(approved=False),
        dict(training=True),
        dict(execution_order=["B", "A"]),
        dict(entry=dict(entry, excluded={})),
        dict(phase="train"),
    ]:
        inputs["fixture"] = dict(roster, **edit)
        with pytest.raises(ValueError):
            nv.selected_target(root, plan)
    save(
        "development.json",
        dict(
            scope="fixture_only",
            split="development",
            family_count=1,
            case_id=target["case_id"],
            prompt_sha256=target["prompt_sha256"],
            real_history="Q4_HISTORY_ROOT" in os.environ,
            approved=False,
            training=False,
            source_priority=entry["source_priority"],
        ),
    )


def test_opening_ambiguity():
    spec = dict(
        constraints=dict(primary="opening"),
        semantics=dict(
            primary=dict(
                predicate=dict(
                    subjects=dict(category="luggage_cart"),
                    targets=dict(category="door"),
                )
            )
        ),
    )
    cart = dict(name="luggage cart", object_type="furniture")
    door = dict(opening_type="door", opening_id="entry")
    state = dict(objects=dict(c=cart), room_geometry=dict(openings=[door]))
    assert cards.unique_anchor(spec, state, {"c"}, "entry") == ("c", "entry")
    for scene, movable, entry in [
        (state, set(), "entry"),
        (state, {"c"}, None),
        (state, {"c"}, "other"),
        (dict(state, objects=dict(c=cart, c2=cart)), {"c"}, "entry"),
        (
            dict(
                state, room_geometry=dict(openings=[door, dict(door, opening_id="d2")])
            ),
            {"c"},
            "entry",
        ),
    ]:
        with pytest.raises(ValueError):
            cards.unique_anchor(spec, scene, movable, entry)


def test_isolated_candidate(tmp_path, monkeypatch):
    native.test_q4_native(tmp_path, monkeypatch, "candidate_fixture")


def check_reference(root, launch, sample, replay, pin):
    inventory = visit._json(root / "worker_inventory.json")
    use_record = launch["fixture_use"]
    assert inventory["offline"] and use_record == use.fixture_fields(
        visit._json(root / "visit_plan.json")
    )
    # Synthetic verdict only. Real collection requires original independent measurements.
    measures = dict(
        test=dict(
            status="retained_tool_change",
            protection_failures=[],
            values=dict(before=0, returned=1, final=1),
        )
    )
    params = dict(
        use=use_record,
        inventory=inventory,
        sample=sample,
        readers=("fixture_a", "fixture_b"),
        findings=(measures, "success", [], True),
        cid="test",
        replay_sha256=q.digest(replay),
        geometry="1" * 64,
        excluded=[],
        terminal_sha256=pin,
    )
    ref = reply_reference(**params)
    from scenesmith.scene_expert.qwen4.candidates import _check_reviewed_call

    call, = sample["calls"]
    _check_reviewed_call(call, ref)
    for key in ("assistant", "tools", "actions"):
        changed_call = deepcopy(call)
        if key == "assistant":
            changed_call[key]["tool_calls"][0]["function"]["arguments"] += " "
        elif key == "tools":
            changed_call[key][0] = dict(reversed(list(changed_call[key][0].items())))
        else:
            changed_call[key][0]["arguments"]["x"] += 1
        with pytest.raises(ValueError):
            _check_reviewed_call(changed_call, ref)
    assert (
        ref["schema"] == "scenersi.q4.fixture_reference.v1" and ref["action_count"] == 2
    )
    assert not ref["training_authorized"] and "prompt" not in ref
    changed = deepcopy(sample)
    changed["calls"][0]["actions"].reverse()
    actor = deepcopy(inventory)
    for item in actor["index"]:
        item["served_model"] = "script"
    for edit in [
        dict(sample=changed),
        dict(inventory=actor),
        dict(readers=("same", "same")),
        dict(excluded=["1" * 64]),
        dict(sample=dict(sample, later_rollback=True)),
        dict(findings=(measures, "failure", ["final/door"], False)),
        dict(inventory=dict(inventory, offline=False)),
        dict(inventory=dict(inventory, use_sha256="0" * 64)),
        dict(use=dict(use_record, use=dict(use_record["use"], split="development"))),
    ]:
        with pytest.raises(ValueError):
            reply_reference(**dict(params, **edit))
    save("fixture_reference.json", ref)
