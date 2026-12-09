"""Regression tests on frozen independent roles and the safety-returned pair boundary."""

from copy import deepcopy
from pathlib import Path

import pytest

from scenesmith.scene_expert.joint_experience import preference, reconstruct
from scenesmith.scene_expert.prospective_sources import NAMESPACE, check_assignment, training_sources
from scenesmith.scene_expert.slow_memory.paired import write_json
from scenesmith.scene_expert.group_capture import reference


def test_unallocated_fixed_reply_cannot_be_sealed(tmp_path):
    path = tmp_path / "fixture.json"
    write_json(path, {"kind": "fixed_reply", "origin": "allocated_qwen"})
    with pytest.raises(ValueError, match="unassigned native choice"):
        reconstruct(tmp_path, reference(tmp_path, path), "native", 0)


def test_controlled_sources_bind_count_parent_and_fold(tmp_path):
    root = Path.cwd()
    if not (root / "tmp/local_only/pi_evidence/20261209_independent_sources_v1/six_roster.json").exists():
        pytest.skip("PI TRAIN fixtures are external to the checkout")
    sources = training_sources(root)
    assert len(sources) == 8
    row = sources["T105"]
    task = row["task"]
    assert task["prompt"] == row["original"]["Description"] + " " + row["addition"]
    assert len({r["calibration_parent"]["parent_sha256"] for r in sources.values()}) == 8
    assert {r["task"]["parent_sha256"] for r in sources.values()}.isdisjoint(
        r["calibration_parent"]["parent_sha256"] for r in sources.values())
    rule = dict(subjects=dict(quantifier="exactly", category="folding_stool", count=4),
                targets=dict(category="inventory_table", count=1), evidence_span=row["addition"].partition(". ")[0]+".")
    plan = dict(kind="decision", arm_order=["native", "joint_off"], purpose="reviewed_train_choice",
                task=task, pair_id="first", spec=dict(constraint=rule, repair_target=dict(subject_category="bookshelf")),
                choice_fork="offered_request.v1")
    cohort = dict(tasks=[task], source_protocol=NAMESPACE, train_choice_assignments=["first"],
                  assignments=dict(first=["decision", task["family"], plan["arm_order"]]))
    assert check_assignment(root, cohort, plan) == cohort
    from scenesmith.scene_expert.group_trial import command
    from scenesmith.scene_expert.prospective_sources import write_worker_input
    import csv
    args = command(root, dict(plan, kind="checkpoint"), "capture")
    assert "--prompt-csv" in args and "--scene-eval" not in args
    visible = tmp_path / "worker_input.csv"
    write_worker_input(root, task, visible)
    with visible.open(encoding="utf8") as stream:
        only, = csv.DictReader(stream)
    assert only["Description"] == task["prompt"]
    assert only.keys() == {"ID", "Description", "Difficulty", "SceneScope", "CriticGoal"}
    for change in [dict(parent_sha256="cross-fold-parent"), dict(optimizer_fold="validation"), dict(prompt=row["addition"])]:
        other = dict(task, **change)
        with pytest.raises(ValueError):
            check_assignment(root, dict(cohort, tasks=[other]), dict(plan, task=other))
    rule["subjects"]["count"] = 6
    with pytest.raises(ValueError, match="roles or count"):
        check_assignment(root, cohort, plan)


def test_controlled_return_rejects_tie_missing_delivery_and_damage():
    a = dict(task=dict(namespace=NAMESPACE, split="train", family="example"), cohort={}, spec={},
             opportunity={}, sampling_seed=1, completion={}, unit=dict(action_selected="keep", menu=["keep","move"],
             fork_sha256="fork", budget=1, request=dict(messages=[],tools=[])),
             grade=dict(endpoint="safety_returned.v1", before=dict(guard="pass",target="fail"),
                        after=dict(guard="pass",state_sha256="A"), returned_sha256="A", harm=False,
                        result_state_verified=True, retained_quality=False))
    b = deepcopy(a)
    b["sampling_seed"] = 2
    b["unit"]["action_selected"] = "move"
    b["grade"].update(after=dict(guard="pass",state_sha256="B"), returned_sha256="B", retained_quality=True)
    assert preference(a, b) is not None  # tests grading only, never seals or exports a row
    for change in [dict(retained_quality=False),dict(returned_sha256=None),dict(returned_sha256="wrong"),
                   dict(harm=True),dict(after=dict(guard="unknown",state_sha256="B"))]:
        assert preference(a, dict(b, grade=dict(b["grade"], **change))) is None
