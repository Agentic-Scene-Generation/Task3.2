"""Exercise plan dispatch, frozen sampling and error-path packaging without allocating GPUs."""

import hashlib
import json
from pathlib import Path
import asyncio
import httpx

from scenesmith.scene_expert import natural_visit, policy_pair
from scenesmith.scene_expert.bank_admission import selection_contract
from scenesmith.scene_expert.group_census import SOURCE, official_rows, row_sha256
from scenesmith.scene_expert.review_package import package_results, verify_package
from scenesmith.scene_expert.slow_memory.paired import digest
from scenesmith.scene_expert.slow_memory.repair_census import METADATA
from scenesmith.scene_expert.slow_memory.repair_policy import SCHEMA
from tests.unit.test_sceneexpert_review_revision import frozen_pair, _save_json, _ref


def test_public_visit_dispatch_and_package(frozen_pair, tmp_path, monkeypatch, capsys):
    plan_file, _ = frozen_pair
    plan = json.loads(plan_file.read_bytes())

    def ref(path, value):
        return _ref(tmp_path, _save_json(tmp_path / path, value))

    real = Path(__file__).resolve().parents[2]
    rows = official_rows(real / SOURCE)
    (tmp_path / SOURCE).write_bytes((real / SOURCE).read_bytes())
    row = next(r for r in rows if r["ID"] == "381")
    campaign = ref(
        "fixture/campaign.json",
        {"tasks": [dict(sceneeval_id=381, prompt=row["Description"], split="train")]},
    )
    metadata = ref(
        METADATA, dict(metadata_files={campaign["path"]: campaign["sha256"]})
    )
    monkeypatch.setattr(natural_visit, "METADATA_SHA", metadata["sha256"])
    target = dict(
        case_id="381",
        namespace="sceneeval500",
        family="office",
        parent_sha256="a" * 64,
        raw_row_sha256=row_sha256(row),
        prompt_sha256=hashlib.sha256(row["Description"].encode()).hexdigest(),
    )
    policy = dict(
        schema=SCHEMA,
        condition="base",
        base_model="cpu-fixture",
        base_sha256="a" * 64,
        fast_sha256=digest(plan["memory_sha256"]),
        processor_sha256="b" * 64,
    )
    plan.update(
        schema_version=natural_visit.SCHEMA,
        purpose="engineering_control",
        target=target,
        assignment_id="first",
        attempt_id="one",
        arm_order=["base"],
        inclusion_probability=[1, 1],
        policy_content_sha256=row_sha256(policy),
        behavior_policy=ref("policy.json", policy),
        service={"port": 8123, "base_path": "cpu.gguf"},
        minimum_free_bytes=1,
        checks={"returned": ["collision"], "final": ["payload"]},
        assessor_sha256="e" * 64,
    )
    for name in (
        "scenesmith/experiments/indoor_scene_generation.py",
        "scenesmith/scene_expert/natural_visit.py",
        "scenesmith/scene_expert/base_worker_observer.py",
        "scenesmith/scene_expert/slow_memory/visit_receipts.py",
        "scenesmith/scene_expert/slow_memory/repair_policy.py",
        "configurations/experiment/scene_rsi_community.yaml",
    ):
        if name not in {r["path"] for r in plan["source_files"]}:
            plan["source_files"].append(ref(name, "fixture"))
    cohort = dict(
        campaigns=[campaign],
        lineage={
            "381": target,
            "411": dict(family="protected", parent_sha256="c" * 64),
        },
        seed=42,
        eligible_by_family={"office": ["381"]},
        selection_contract=selection_contract(plan),
    )
    for key in natural_visit.EXPOSED | {"407", "477"}:
        cohort["lineage"][key] = dict(family="reserved", parent_sha256="c" * 64)
    plan["cohort_manifest"] = ref("cohort.json", cohort)
    ref("plan.json", plan)
    assert policy_pair.main(["--dry-run", "--plan", str(plan_file)]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["launch_preview"]["repair_policy"] == policy
    assert preview["scope"] == "dry_run" and preview["target"] == target
    assert policy_pair.main(["--run", "--arm", "base", "--plan", str(plan_file)]) == 2
    assert policy_pair.main(["--inspect", "--plan", str(plan_file)]) == 0
    assert json.loads(capsys.readouterr().out)["cross_table"]["unknown"]["unknown"] == 1
    run_id = plan["pair_id"] + "_base"
    output = tmp_path / "outputs/critic_probe" / run_id
    scene = output / preview["launch_preview"]["native_scene"]
    _save_json(scene / "scene_status.json", {"status": "failed"})
    archive = tmp_path / "pack.tar.gz"
    packed = package_results(
        project_root=tmp_path,
        run_id=run_id,
        output=archive,
        collection_root=output,
        plan=plan_file,
    )
    assert (
        verify_package(archive, plan=plan_file, project_root=tmp_path)[
            "visual_delivery"
        ]
        == packed["visual_delivery"]
    )
    cohort["lineage"]["411"]["parent_sha256"] = target["parent_sha256"]
    plan["cohort_manifest"] = ref("cohort.json", cohort)
    ref("plan.json", plan)
    assert policy_pair.main(["--dry-run", "--plan", str(plan_file)]) == 2


def test_failed_http_closed_negative_and_interruption(tmp_path, monkeypatch):
    from scenesmith.scene_expert.routing_dispatch import (
        CAPTURE_SCHEMA,
        async_dispatch_hooks,
        capture_files,
        routed_invocation,
    )
    from scenesmith.scene_expert.slow_memory.success_trajectory import role_reach

    launch = dict(
        plan_sha256="1" * 64,
        arm="base",
        job_uid="cpu",
        worker_uid="one",
        dispatch_capture=dict(
            schema_version=CAPTURE_SCHEMA, cases_by_scene={"scene_000": "case"}
        ),
    )
    _save_json(tmp_path / "policy_run_receipt.json", launch)
    monkeypatch.setenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT", str(tmp_path))
    scene = tmp_path / "scene_000"
    with routed_invocation(
        scene, stage="furniture", role="planner", event="coordinate_stage"
    ):
        pass
    assert role_reach(tmp_path, launch, "case") == ("unknown", False)
    _save_json(
        tmp_path / "policy_exit.json",
        dict(
            launch,
            process_exit_code=0,
            application_artifact_sha256={
                "case": capture_files(tmp_path, "case", scene)
            },
        ),
    )
    assert role_reach(tmp_path, launch, "case") == ("no", True)

    async def failed():
        hooks = async_dispatch_hooks()
        with routed_invocation(
            scene, stage="furniture", role="designer", event="request_design_change"
        ):
            request = httpx.Request(
                "POST", "http://fixture/v1/chat/completions", json={"model": "fixture"}
            )
            await hooks["request"][0](request)
            await hooks["response"][0](httpx.Response(503, request=request))

    asyncio.run(failed())
    assert role_reach(tmp_path, launch, "case") == ("yes", False)


def test_native_tool_returns_and_unanswered_moves(tmp_path):
    from scenesmith.scene_expert.slow_memory.success_trajectory import movement_counts

    moves = [dict(id=s, model_selected_coordinates=True) for s in ("a", "b", "c")]
    assistant = dict(role="assistant", tool_calls=[
        dict(id=a["id"], type="function", function=dict(name="move_furniture_tool", arguments="{}"))
        for a in moves
    ])
    call = dict(decision_id="one", actions=moves, prompt=[], assistant=assistant)
    feedback = [
        dict(role="tool", tool_call_id=k, content=json.dumps(dict(success=v)))
        for k, v in [("a", True), ("b", False)]
    ]
    assert movement_counts(
        [call, dict(decision_id="one", actions=[], prompt=feedback)],
        tmp_path, {}, "case",
    ) == dict(accepted=0, rejected=0, unknown=3)
    assert movement_counts(
        [call, dict(decision_id="one", actions=[], prompt=[assistant, *feedback])],
        tmp_path,
        {},
        "case",
    ) == dict(accepted=1, rejected=1, unknown=1)
