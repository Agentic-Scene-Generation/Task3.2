"""Engineering probes for source-aware obligations, safe proposals and release inputs."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
from scenesmith.scene_expert.joint_repair import Abstain, propose
from scenesmith.scene_expert.joint_memory import retrieve
from scenesmith.scene_expert.joint_release import checkpoint_files, train_lineage
from scenesmith.scene_expert.research_endpoint import research_view, preference_blocker


def native_report(prompt):
    geometry = [
        {"id": name + "_0", "category": name, "name": name, "object_type": "furniture"}
        for name in ("plant", "table", "screen")
    ]
    check = dict(
        check_id="observed",
        check_source="asset_explicit_target_relation",
        subject_id="plant_0",
        target_ids=["table_0"],
        relation_type="object_on_support",
        scoring_tier="core",
    )
    return dict(
        stage="furniture",
        case_pack=dict(
            original_task_instruction=prompt,
            scene_geometry={"objects": geometry},
            checks=[check],
        ),
        results=[
            dict(
                check_id="observed",
                scoring_tier="core",
                metric="functional_dependency",
                label="fail",
            )
        ],
    )


def test_explicit_support_requires_named_surface():
    r = native_report("A potted plant sits on the table.")
    before = deepcopy(r)
    view = research_view(r)
    assert view["rows"][0]["source"] == "prompt" and view["measured_failures"] == [
        "observed"
    ]
    assert not preference_blocker(r) and r == before
    r["case_pack"]["checks"][0]["target_ids"] = ["screen_0"]
    assert preference_blocker(r) == "unbound_catalog_support"


def test_477_real_wording_keeps_stage_and_missing_witnesses():
    from scenesmith.scene_expert.group_census import SOURCE, official_rows

    (row,) = [r for r in official_rows(Path(SOURCE)) if r["ID"] == "477"]
    view = research_view(native_report(row["Description"]))
    labels = {r["check_id"]: r for r in view["rows"]}
    assert labels["observed"]["source"] == "catalog_suggestion"
    assert (
        labels["plant_left_of_screen"]["label"]
        == labels["plant_actual_support"]["label"]
        == "unknown"
    )
    for key, count in (("bowl_on_table", 1), ("two_candles_on_table", 2)):
        assert labels[key]["label"] == "deferred_stage" and labels[key]["targets"] == [
            "table_0"
        ]
        assert labels[key]["expected_count"] == count
    r = native_report(row["Description"])
    r["results"] = []
    assert preference_blocker(r) == "unmeasured_core_obligation"


def fixture(names):
    target, *members = names
    obj = [
        dict(
            id=k,
            object_type="furniture",
            bbox_world={"min": [i, 1, 0], "max": [i + 0.4, 1.2, 1]},
        )
        for i, k in enumerate(members)
    ]
    obj.append(
        dict(
            id=target,
            object_type="furniture",
            bbox_world={"min": [0, 0, 0], "max": [1, 0.5, 1]},
            interaction_faces=[dict(name="front", normal_xy=[0, 1])],
        )
    )
    report = dict(
        results=[
            dict(
                check_id="access",
                metric="spatial_accessibility",
                primary_object=target,
                scoring_tier="core",
                blocking_objects=members,
                label="fail",
                diagnostics={"access_side": "front"},
            ),
            dict(
                check_id="ring",
                metric="geometry",
                relation_type="surround",
                primary_object=members[0],
                label="pass",
                scoring_tier="core",
                diagnostics={"subject_ids": members[1:]},
            ),
        ],
        case_pack={
            "scene_geometry": {
                "objects": obj,
                "rooms": [{"floor_polygon": [[-1, -1], [5, -1], [5, 3], [-1, 3]]}],
            }
        },
    )
    state = {
        "objects": {k: dict(object_type="furniture", immutable=False) for k in names}
    }
    return report, state


def test_rigid_operator_is_equivariant_to_renaming_and_order():
    old, raw = fixture(list("abcde"))
    other, state = fixture(list("rvtuz"))
    other["case_pack"]["scene_geometry"]["objects"].reverse()
    result = propose(old, raw)
    renamed = propose(other, state)
    assert result["delta_xy"] == renamed["delta_xy"] == [0, 0.9]
    assert result["members"] == list("bcde") and set(renamed["members"]) == set("vtuz")


@pytest.mark.parametrize(
    "condition,reason",
    [
        ("fixed", "fixed_or_attached_member"),
        ("attached", "attached_or_unbound_load"),
        ("rotated", "unsupported_face_axes"),
        ("slack", "no_positive_slack"),
        ("ambiguous", "ambiguous_blocking_group"),
    ],
)
def test_unproven_motion_abstains(condition, reason):
    r, s = fixture(list("abcde"))
    objs = r["case_pack"]["scene_geometry"]["objects"]
    if condition == "fixed":
        s["objects"]["b"]["immutable"] = True
    if condition == "attached":
        s["objects"]["load"] = {"object_type": "manipuland"}
    if condition == "rotated":
        objs[-1]["interaction_faces"][0]["normal_xy"] = [0.7, 0.7]
    if condition == "slack":
        objs[0]["bbox_world"]["max"][1] = 3
    if condition == "ambiguous":
        r["results"].append(deepcopy(r["results"][1]))
    with pytest.raises(Abstain, match=reason):
        propose(r, s)


def test_no_bank_does_not_grant_memory_credit(tmp_path):
    assert retrieve(tmp_path, {"arm": "off"}, {}, ["move"])["selected"] is None
    with pytest.raises(ValueError, match="duplicate"):
        retrieve(tmp_path, {"arm": "verified"}, {}, ["x", "x"])


def test_training_receipt_keeps_original_pair_and_row(tmp_path):
    import hashlib

    record = dict(
        pair_id="p",
        context_hash="c",
        leakage_group="family",
        chosen_trajectory_id="a",
        rejected_trajectory_id="b",
        provenance={"native_originals": {"chosen": {}, "rejected": {}}},
    )
    path = tmp_path / "train.jsonl"
    line = json.dumps(record).encode()
    path.write_bytes(line + b"\n")
    (row,) = train_lineage(path)
    assert (
        row["row_sha256"] == hashlib.sha256(line).hexdigest()
        and row["chosen_trajectory_id"] == "a"
    )
    with pytest.raises(ValueError):
        checkpoint_files(tmp_path)


def reference(root, name, value):
    import hashlib

    raw = json.dumps(value).encode()
    (root / name).write_bytes(raw)
    return {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}


def test_empty_frozen_bank_and_family_isolation(tmp_path):
    from scenesmith.scene_expert.joint_memory import freeze_index

    task = dict(
        namespace="sceneeval500",
        task_id="507",
        raw_row_sha256="r",
        family="held",
        split="development",
    )
    cohort = reference(tmp_path, "cohort", dict(tasks=[task]))
    source = reference(
        tmp_path,
        "source",
        dict(schema_version="sceneexpert.group_bank.v1", cohort=cohort, entries=[]),
    )
    index = tmp_path / "index"
    freeze_index(tmp_path, source, {}, index)
    freeze_index(tmp_path, source, {}, index)
    ref = reference(tmp_path, "frozen", json.loads(index.read_bytes()))
    wanted = dict(
        namespace="sceneeval500", id="507", row_sha256="r", split="development"
    )
    spec = dict(arm="verified", bank=ref, source_families=["other"])
    assert (
        retrieve(tmp_path, spec, wanted, ["move"])["reason"] == "no_eligible_experience"
    )
    with pytest.raises(ValueError, match="overlap"):
        retrieve(tmp_path, dict(spec, source_families=["held"]), wanted, ["move"])
    with pytest.raises(ValueError, match="does not belong"):
        freeze_index(tmp_path, source, {"unassigned": {}}, index)


def test_release_rejects_smoke_adapter_even_when_files_named_correctly(tmp_path):
    from scenesmith.scene_expert.joint_release import (
        validate_release,
        FURNITURE_INITIAL_SDK_SCOPE,
    )

    train = reference(tmp_path, "train", {"training_profile": "pipeline_smoke"})
    conversion = reference(tmp_path, "conversion", {})
    release = reference(
        tmp_path,
        "release",
        dict(
            schema_version="sceneexpert.joint_release.v1",
            training=train,
            conversion=conversion,
        ),
    )
    plan = dict(
        scene_rsi_release=release,
        contrast="C-D",
        start_mode="text",
        dataset_namespace="sceneeval500",
        adapter_intervention_scope=FURNITURE_INITIAL_SDK_SCOPE,
    )
    with pytest.raises(ValueError, match="training provenance"):
        validate_release(
            tmp_path,
            plan,
            {
                "base_model_sha256": "b" * 64,
                "adapter_route": {"adapter_sha256": "a" * 64},
            },
        )


@pytest.mark.skipif(
    not Path("/proc/self/maps").is_file(), reason="Linux service mapped-file check"
)
def test_service_requires_loaded_base_and_exact_inactive_adapter(tmp_path):
    import subprocess
    import sys
    from scenesmith.scene_expert.joint_release import file_hash, verify_loaded_service

    base = tmp_path / "base"
    adapter = tmp_path / "adapter"
    base.write_bytes(b"fixture base")
    adapter.write_bytes(b"fixture adapter")
    unmapped = tmp_path / "unmapped"
    unmapped.write_bytes(base.read_bytes())
    # The actual listening process maps the test file and exposes a test inventory.
    program = """import json,sys,mmap
from http.server import BaseHTTPRequestHandler,HTTPServer
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200);self.end_headers()
  self.wfile.write(json.dumps([{'path':sys.argv[2],'id':0,'scale':0}]).encode())
with open(sys.argv[1],'rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mapping:
 server=HTTPServer(('127.0.0.1',0),Handler)
 print(server.server_port,flush=True)
 server.serve_forever()
"""
    # Give the staged fixture and its reader distinct kernel start-time ticks.
    import os, time

    time.sleep(3 / os.sysconf("SC_CLK_TCK"))
    child = subprocess.Popen(
        [sys.executable, "-c", program, str(base), str(adapter)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        port = int(child.stdout.readline())
        service = dict(port=port, base_path="base", adapter_path="adapter")
        verify_loaded_service(tmp_path, service, file_hash(base), file_hash(adapter))
        with pytest.raises(ValueError, match="bytes differ"):
            verify_loaded_service(tmp_path, service, "0" * 64, file_hash(adapter))
        with pytest.raises(ValueError, match="not mapped"):
            verify_loaded_service(
                tmp_path,
                dict(service, base_path=unmapped.name),
                file_hash(unmapped),
                file_hash(adapter),
            )
        adapter.write_bytes(b"replacement")
        with pytest.raises(ValueError, match="predates"):
            verify_loaded_service(
                tmp_path, service, file_hash(base), file_hash(adapter)
            )
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_sealed_abstention_is_a_known_failure_even_with_missing_endpoints():
    from scenesmith.scene_expert.group_decision import outcome_bounds

    assert outcome_bounds([True, None], None)["selected"] == [0, 1]
    b = outcome_bounds([True, None], None, confirmed_no_choice=True)
    assert b["selected"] == [0, 0] and b["selection_loss"] == [1, 1]
    assert outcome_bounds([False, None], 1)["selected"] == [0, 1]
