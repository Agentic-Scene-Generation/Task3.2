"""Fail-closed SceneRSI controls with minimal, offline native-shaped fixtures."""

import copy
import json
import math
from pathlib import Path

import pytest

from scenesmith.scene_expert import group_trial as trial
from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.group_census import SOURCE, census
from scenesmith.scene_expert.group_decision import outcome_bounds
from scenesmith.scene_expert.group_delivery import audit_files, binding
from scenesmith.scene_expert.group_evidence import endpoint
from scenesmith.scene_expert.slow_memory.paired import digest, write_json
from scenesmith.scenebenchmark_critic.core.surround import RULE

ROOT = Path(__file__).resolve().parents[2]


def write(root, name, value):
    path = root / name
    write_json(path, value)
    return reference(root, path)


def test_census_keeps_source_annotation():
    rows = census(ROOT / SOURCE)
    assert rows["hard_six_chairs_table_ids"] == ["396", "401", "406", "407", "433"]
    assert rows["rows"] == 500 and rows["hard_surround_rows"] == 17
    assert rows["id_gt_100"] == dict(easy=109, medium=160, hard=130)


def test_coupled_unknown_bounds_and_selector_loss():
    assert outcome_bounds([True, None], 1) == dict(
        oracle=[1, 1], selected=[0, 1], no_candidate=[0, 0], selection_loss=[0, 1]
    )
    assert outcome_bounds([False, True], 0)["selection_loss"] == [1, 1]
    assert outcome_bounds([False, False], 0)["no_candidate"] == [1, 1]
    assert outcome_bounds([None, False], 0)["selection_loss"] == [0, 0]
    with pytest.raises(ValueError):
        outcome_bounds([True], 1)


def group_fixture(radius=1):
    objects = []
    for i, key in enumerate(["table", "a", "b", "c"]):
        angle = math.tau * i / 3
        x, y = (radius * math.cos(angle), radius * math.sin(angle)) if i else (0, 0)
        category = "chair" if i else "table"
        objects.append(
            dict(
                id=key,
                category=category,
                category_norm=category,
                name=category,
                bbox_world=dict(
                    center=[x, y, 0],
                    min=[x - 0.4, y - 0.4, 0],
                    max=[x + 0.4, y + 0.4, 1],
                ),
            )
        )
    raw = {"objects": {o["id"]: o for o in objects}}
    rule = dict(
        constraint_id="ring",
        stage="furniture",
        relation="surround",
        strength="hard",
        source="explicit_prompt",
        subjects=dict(category="chair", count=3, quantifier="exactly"),
        targets=dict(category="table", count=1, quantifier="exactly"),
    )
    spec = dict(
        rule=RULE,
        constraint=rule,
        constraint_id="ring",
        protected_checks=["aisle"],
        max_horizontal_aabb_gap_m=0.5,
    )
    native = dict(
        evaluation_source="scenesmith_intent_contract",
        relation_type="surround",
        evidence=dict(intent_constraint=rule),
        scoring_tier="core",
        label="pass",
        contract_state="passed",
        primary_object="table",
        related_objects=["a", "b", "c"],
        check_id="intent_extension__ring__table",
    )
    report = dict(
        schema_version="scenesmith.scenebenchmark_critic.report.v2",
        stage="furniture",
        case_pack=dict(
            stage="furniture",
            intent_contract=dict(constraints=[rule]),
            scene_geometry={"objects": objects},
            physics_evidence=dict(
                available=True, collisions=[], raw_state_sha256=digest(raw)
            ),
        ),
        results=[
            native,
            dict(
                check_id="aisle",
                scoring_tier="core",
                label="pass",
                contract_state="passed",
            ),
        ],
    )
    return report, raw, spec


def test_scale_and_contrary_native_evidence():
    report, raw, spec = group_fixture(radius=1)
    assert endpoint(report, raw, spec)["target"] == "pass"
    report, raw, spec = group_fixture(radius=10)
    result = endpoint(report, raw, spec)
    assert result["geometry"]["label"] == "pass" and result["target"] == "fail"
    report["results"][0]["label"] = "fail"
    with pytest.raises(ValueError, match="conflicts"):
        endpoint(report, raw, spec)
    report["results"] = []
    assert endpoint(report, raw, spec)["target"] == "unknown"
    assert endpoint(report, raw, spec)["protected"] == {"aisle": "unknown"}


def source_plan(root, task_id=None):
    src = root / SOURCE
    src.parent.mkdir(parents=True)
    src.write_bytes((ROOT / SOURCE).read_bytes())
    candidates = census(src)["candidates"]
    item = next(r for r in candidates if task_id is None or r["task_id"] == task_id)
    task = dict(
        namespace="sceneeval500",
        task_id=item["task_id"],
        prompt=item["description"],
        raw_row_sha256=item["raw_row_sha256"],
        family="fixture_family",
        split="train",
        exposure="train",
    )
    roster = write(
        root,
        "inputs/cohort.json",
        dict(tasks=[task], assignments={"s1": ["source", task["family"], ["collect"]]}),
    )
    return dict(
        schema_version=trial.SCHEMA,
        pair_id="s1",
        kind="source",
        start={"mode": "text"},
        arm_order=["collect"],
        task=task,
        cohort=roster,
    )


def test_cohort_identity_and_exposure(tmp_path):
    plan = source_plan(tmp_path)
    trial.check_assignment(tmp_path, plan)
    bad = copy.deepcopy(plan)
    bad["task"]["family"] = "other"
    with pytest.raises(ValueError, match="outside"):
        trial.check_assignment(tmp_path, bad)
    bad["kind"] = "stream"
    with pytest.raises(ValueError, match="unsupported"):
        trial.check_assignment(tmp_path, bad)


def test_assigned_package_roundtrip_and_wrong_batch(tmp_path):
    from scenesmith.scene_expert.review_package import package_results, verify_package

    p = source_plan(tmp_path)
    ref = write(tmp_path, "inputs/p.json", p)
    plan = tmp_path / ref["path"]
    batch = dict(
        schema_version=trial.BATCH, kind="source", cohort=p["cohort"], plans=[ref]
    )
    a = tmp_path / "tmp/sceneexpert_loop/derived/audit"
    a.mkdir(parents=True)
    (a / "plan.json").write_bytes(plan.read_bytes())
    write_json(a / "batch.json", batch)
    (a / "worker_worker.exit").write_text("3")
    run = "s1_collect"
    coll = tmp_path / "outputs/slow_memory" / run
    write_json(coll / "launch.json", {"arm": "collect"})
    archive = tmp_path / "delivery.tgz"
    package_results(
        project_root=tmp_path, run_id=run, output=archive, plan=plan, audit_root=a
    )
    assert verify_package(archive, plan=plan, project_root=tmp_path)[
        "integrity_verified"
    ]
    with pytest.raises(ValueError):
        audit_files(tmp_path, a, plan, "s1_verified")
    batch["plans"] = []
    with pytest.raises(ValueError, match="roster"):
        binding(tmp_path, run, plan.read_bytes(), json.dumps(batch).encode())


def test_scene_replays_only_the_exact_registered_wire():
    from scenesmith.scene_expert.group_scene import Playback

    wire = {
        "model": "base",
        "messages": [{"role": "user", "content": "place"}],
        "tools": [{"name": "move"}],
    }
    hint = {"role": "user", "content": "inspect sector"}
    follow = {"role": "tool", "content": "moved", "tool_call_id": "native-id"}

    def request(*messages):
        return dict(wire, seed=3, messages=[*wire["messages"], hint, *messages])

    saved = [
        dict(request=request(), response={"id": "first"}),
        dict(request=request(follow), response={"id": "last"}),
    ]
    replay = Playback(saved, hint["content"], 3, wire)
    assert replay.reply(dict(wire, tools=[])) is None
    assert replay.reply(wire) == {"id": "first"}
    with pytest.raises(ValueError, match="follow-up"):
        replay.reply(
            dict(wire, messages=[*wire["messages"], dict(follow, content="failed")])
        )
    assert replay.reply(dict(wire, messages=[*wire["messages"], follow])) == {
        "id": "last"
    }
    with pytest.raises(ValueError, match="unregistered"):
        replay.reply(wire)


def ready_source(tmp_path, task_id=None):
    from scenesmith.scene_expert.slow_memory.paired import EXPECTED_MODEL

    p = source_plan(tmp_path, task_id)
    row = next(
        r
        for r in census(tmp_path / SOURCE)["candidates"]
        if r["task_id"] == p["task"]["task_id"]
    )
    _, _, spec = group_fixture()
    spec["constraint"]["subjects"]["category"] = "armchair"
    spec["constraint"]["targets"]["category"] = "coffee_table"
    spec["constraint"]["evidence_span"] = row["description"].split(".")[0]
    spec["official_group"] = row["groups"][0]["original"]
    refs = []
    for filename in sorted(trial.CODE | trial.EXECUTION_CODE):
        target = tmp_path / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / filename).read_bytes())
        refs.append(reference(tmp_path, target))
    p.update(
        spec=spec,
        source_files=refs,
        backbone=dict(
            base_model_alias=EXPECTED_MODEL,
            base_model_sha256="1" * 64,
            adapter_sha256=None,
        ),
        endpoint="http://localhost:8080/v1",
        budget=dict(
            tokens=10000,
            model_calls=10,
            tool_calls=10,
            wall_seconds=60,
            resample_slots=4,
            hint_chars=512,
            required_free_bytes=1,
        ),
        bank=write(
            tmp_path,
            "inputs/bank.json",
            dict(
                schema_version="sceneexpert.group_bank.v1",
                cohort=p["cohort"],
                entries=[],
            ),
        ),
    )
    return p, row


def test_normally_dispatched_source_and_missing_model_receipt(tmp_path, capsys):
    from types import SimpleNamespace

    p, row = ready_source(tmp_path)
    original = write(tmp_path, "inputs/source.json", p)
    args = SimpleNamespace(inspect=False, run=False, plan=tmp_path / original["path"])
    assert trial.dispatch(tmp_path, args, p, original["sha256"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert (
        dry["ready"]
        and dry["runs"][0][dry["runs"][0].index("--scenes") + 1] == row["task_id"]
    )
    changed = copy.deepcopy(p)
    changed["spec"]["constraint"]["subjects"]["count"] = 6
    with pytest.raises(ValueError, match="official annotation"):
        trial.preflight(tmp_path, changed)
    with pytest.raises(KeyError):
        trial.model_load(tmp_path, p, original["sha256"], "collect", {})
    with pytest.raises(ValueError, match="authorization"):
        trial.validate_launch(p, original["sha256"], "verified", {}, {})


def test_full_scene_keeps_failure_and_unreached_intervention(tmp_path):
    from scenesmith.scene_expert.group_scene import (
        assigned_scene,
        reviewed_scene,
        scene_artifacts,
    )

    p = dict(
        kind="scene",
        scope="frozen_decision_downstream_transfer",
        schema_version=trial.SCHEMA,
        arm_order=["verified", "resample"],
        pair_id="test",
        task=dict(task_id="406", prompt="fixture"),
    )
    case = assigned_scene(p)
    out = trial.output_dir(tmp_path, p, "verified")
    out.mkdir(parents=True)
    (out / "assigned_cases.csv").write_text(
        "batch_id,scene_index,prompt,case_id,critic_goal\nbatch_407,406,fixture,406,test\n"
    )
    write_json(
        case.artifacts(out)["status"],
        dict(scene_id=406, prompt="fixture", status="failed"),
    )
    arms = {
        "resample": dict(state="unknown"),
        "verified": dict(
            state="native_failure",
            terminal=dict(exit_code=5, artifacts=scene_artifacts(tmp_path, p, out)),
        ),
    }
    r = reviewed_scene(tmp_path, p, "a" * 64, arms, None)
    scores = r["primary"]["case_outcomes"]["406"]
    assert (
        scores["verified"]["passed"] is False and not r["arms"]["verified"]["deployed"]
    )
    assert scores["resample"]["passed"] is None and not r["ready"]


def fixture_allocation(tmp_path, p):
    task, spec = p["task"], p["spec"]
    out = trial.output_dir(tmp_path, p, "collect")
    ref = write(tmp_path, "inputs/allocation_plan.json", p)
    write_json(out / "plan.json", p)
    ids = dict(
        arm="collect",
        plan_sha256=ref["sha256"],
        worker_uid="fixture-worker",
        job_uid="fixture-job",
    )
    launch = dict(**ids, run_id=out.name)
    write_json(out / "launch.json", launch)
    write_json(
        out / "approval.json",
        dict(
            approved=True,
            scope="one_group_trial_arm_per_acp_job",
            authorized_arms=["collect"],
            plan_sha256=ref["sha256"],
        ),
    )
    load = write(
        tmp_path,
        "inputs/load.json",
        dict(
            **ids,
            **p["backbone"],
            endpoint=p["endpoint"],
            loaded=True,
            schema_version="sceneexpert.native_model_load.v1",
        ),
    )
    write_json(
        out / "allocation.json",
        dict(
            **ids,
            model_load=load,
            gpu_count=1,
            replicas=1,
            restarts=0,
            hard_limit_sec=50,
        ),
    )
    base = out / "windows/op"
    record = dict(
        schema_version="sceneexpert.group_window.v1",
        run_id=out.name,
        plan_sha256=ref["sha256"],
        task=task,
        spec=spec,
        rule=RULE,
    )
    return out, base, record, ref, launch


@pytest.mark.parametrize(
    "case",
    [
        "aligned",
        "wrong_member",
        "anchor_only",
        "stale_policy",
        "recertify",
        "eight_duplicates",
        "nine_duplicates",
        "nine_distinct",
    ],
)
def test_fixture_from_operation_to_immutable_bank_and_live_selection(tmp_path, case):
    """Construct software fixtures only, then exercise the same readers used on native runs."""
    from concurrent.futures import ThreadPoolExecutor
    from scenesmith.scene_expert.group_bank import freeze
    from scenesmith.scene_expert.group_memory import select_hints

    p, _ = ready_source(tmp_path)
    task, spec = p["task"], p["spec"]
    if case == "recertify":
        spec.pop("max_horizontal_aabb_gap_m")
    out, base, record, ref, launch = fixture_allocation(tmp_path, p)
    hashes = {}
    for side in ("before", "after"):
        report, raw, _ = group_fixture()
        objects = report["case_pack"]["scene_geometry"]["objects"]
        for o in objects:
            o["category"] = o["category_norm"] = (
                "armchair" if o["id"] != "table" else "coffee_table"
            )
        if side == "before":
            subset = objects[:1] if case == "anchor_only" else objects[1:]
            for j, o in enumerate(subset, 1):
                j += 4
                o["bbox_world"] = dict(
                    center=[j, 0, 0], min=[j - 0.4, -0.4, 0], max=[j + 0.4, 0.4, 1]
                )
        label = "fail" if side == "before" else "pass"
        report["case_pack"]["intent_contract"]["constraints"] = [spec["constraint"]]
        report["results"][0].update(
            evidence={"intent_constraint": spec["constraint"]},
            label=label,
            contract_state={"pass": "passed", "fail": "failed"}[label],
        )
        raw["objects"] = {o["id"]: o for o in objects}
        hashes[side] = digest(raw)
        case_pack = report["case_pack"]
        case_pack.update(original_task_instruction=task["prompt"], stage="furniture")
        physics = case_pack["physics_evidence"]
        physics.update(
            source_phase="sceneexpert_raw_candidate",
            raw_state_sha256=digest(raw),
            scene_hash=digest(objects),
        )
        proof = dict(
            report_sha256=digest(report),
            physics_sha256=digest(physics),
            raw_state_sha256=digest(raw),
            evaluation_state_sha256=digest(raw),
            scene_content_hash=digest(objects),
        )
        record[side] = {
            name: write(tmp_path, base / f"{side}_{name}.json", data)
            for name, data in (("state", raw), ("proof", proof), ("report", report))
        }
    tool = "move_furniture_tool"
    calls, replies = [], []
    affected = objects[:1] if case == "anchor_only" else objects[1:]
    for o in affected[:1] if case == "wrong_member" else affected:
        key = o["id"]
        x, y = o["bbox_world"]["center"][:2]
        fn = dict(name=tool, arguments=dict(object_id=key, x=x, y=y))
        calls.append(dict(id=key, function=fn))
        replies.append(dict(tool_call_id=key, output=dict(success=True, object_id=key)))
    payload = dict(
        stage="furniture",
        agent_role="designer",
        event="request_design_change",
        group_window=dict(**hashes, run_id=out.name, task=task["raw_row_sha256"]),
        agent_trace=dict(
            tool_calls=calls,
            tool_results=replies,
        ),
    )
    record.update(
        payload=write(tmp_path, base / "payload.json", payload),
        requests=[
            write(
                tmp_path,
                base / "request_0000.json",
                dict(
                    model=p["backbone"]["base_model_alias"],
                    messages=[{"role": "user", "content": "fixture"}],
                    tools=[{"type": "function", "function": {"name": tool}}],
                ),
            )
        ],
    )
    w = write(tmp_path, base / "window.json", record)
    window_refs = [w]
    if case in {"eight_duplicates", "nine_duplicates", "nine_distinct"}:
        for i in range(1, 8 if case == "eight_duplicates" else 9):
            from shutil import copytree

            wd = base.with_name(f"op_copy_{i}")
            copytree(base, wd)
            record_copy = json.loads(
                json.dumps(record).replace("/windows/op/", f"/windows/{wd.name}/")
            )
            duplicate = copy.deepcopy(payload)
            if case == "nine_distinct":
                state = json.loads((wd / "before_state.json").read_bytes())
                report = json.loads((wd / "before_report.json").read_bytes())
                proof = json.loads((wd / "before_proof.json").read_bytes())
                box = state["objects"]["a"]["bbox_world"]
                for field in ("min", "max", "center"):
                    box[field][0] += i * 0.04
                pack = report["case_pack"]
                items = pack["scene_geometry"]["objects"]
                next(o for o in items if o["id"] == "a")["bbox_world"] = box
                pack["physics_evidence"].update(
                    raw_state_sha256=digest(state), scene_hash=digest(items)
                )
                proof.update(
                    report_sha256=digest(report),
                    raw_state_sha256=digest(state),
                    evaluation_state_sha256=digest(state),
                    scene_content_hash=digest(items),
                    physics_sha256=digest(pack["physics_evidence"]),
                )
                duplicate["group_window"]["before"] = digest(state)
                for key, value in (
                    ("state", state),
                    ("report", report),
                    ("proof", proof),
                ):
                    record_copy["before"][key] = write(
                        tmp_path, wd / f"before_{key}.json", value
                    )
            for call, reply in zip(
                duplicate["agent_trace"]["tool_calls"],
                duplicate["agent_trace"]["tool_results"],
            ):
                call["id"] += str(i)
                reply["tool_call_id"] = call["id"]
            record_copy["payload"] = write(tmp_path, wd / "payload.json", duplicate)
            window_refs.append(write(tmp_path, wd / "window.json", record_copy))
    write_json(out / "terminal.json", dict(**launch, windows=window_refs, exit_code=0))
    manifest = tmp_path / "inputs/batch.json"
    write_json(
        manifest,
        dict(
            schema_version=trial.BATCH, kind="source", cohort=p["cohort"], plans=[ref]
        ),
    )
    if case == "recertify":
        batch = json.loads(manifest.read_bytes())
        batch["use_policies"] = write(
            tmp_path,
            "inputs/policies.json",
            {task["family"]: {"max_horizontal_aabb_gap_m": 0.5}},
        )
        write_json(manifest, batch)
    dest = tmp_path / "inputs/frozen.json"
    with ThreadPoolExecutor(max_workers=2) as workers:
        copies = list(workers.map(lambda _: freeze(tmp_path, manifest, dest), range(2)))
    assert copies[0] == copies[1] and len(copies[0]["entries"]) == (
        9 if case == "nine_distinct" else 1
    )
    assert len(copies[0]["windows"]) == len(window_refs)
    p = copy.deepcopy(p)
    if case in {"stale_policy", "recertify"}:
        p["spec"]["max_horizontal_aabb_gap_m"] = 0.5 if case == "recertify" else 0.1
    visible = select_hints(
        tmp_path, p, copies[0]["entries"], "verified", objects, {tool}
    )
    if case == "nine_distinct":
        assert visible["eligible_count"] == 9 and len(visible["pool_keys"]) == 8
        reverse = select_hints(
            tmp_path, p, copies[0]["entries"][::-1], "verified", objects, {tool}
        )
        assert reverse["selected"] == visible["selected"]
    if case in {"wrong_member", "stale_policy"}:
        assert not visible["selected"]
    else:
        assert visible["selected"] and "armchair" in visible["text"]
    assert not select_hints(
        tmp_path, p, copies[0]["entries"], "verified", objects, set()
    )["selected"]
    (base / "before_state.json").write_text("{}")
    with pytest.raises(ValueError, match="changed|sha|digest"):
        select_hints(tmp_path, p, copies[0]["entries"], "verified", objects, {tool})


def test_official_raw_group_and_wrong_house(tmp_path):
    from scenesmith.scene_expert.group_scene import official_relation

    cfg = write(tmp_path, "scorer.json", dict(metric="OORel", revision="fixture"))
    t = dict(arm="verified", run_id="mock_verified", plan_sha256="a" * 64)
    house = {"path": "fixture.blend", "sha256": "1" * 64}
    bind = write(tmp_path, "binding.json", {"house": house})
    group = "eq,1,surround,0,table,chair:0,chair:1,chair:2"
    p = dict(
        official_scorer=cfg, spec={"official_group": group}, task={"task_id": "fixture"}
    )
    data = write(tmp_path, "raw.json", {"data": {group: {"satisfied": False}}})
    record = dict(
        **t, task_id="fixture", house=house, raw_metric_result=data, scorer=cfg
    )
    terminal = dict(t, artifacts={"group_endpoint": bind})

    def inspect(item):
        return official_relation(
            tmp_path, p, "verified", terminal, write(tmp_path, "review.json", item)
        )

    assert inspect(record)["value"] is False
    missing = write(tmp_path, "skipped.json", {"data": {}})
    assert inspect(dict(record, raw_metric_result=missing))["value"] is None
    with pytest.raises(ValueError, match="house"):
        inspect(dict(record, house=dict(house, sha256="2" * 64)))


def test_sdk_meter_reserves_before_dispatch(tmp_path):
    import asyncio
    from types import SimpleNamespace

    pytest.importorskip("agents.models.interface")
    from scenesmith.scene_expert.group_meter import metered_provider, service_cost

    write_json(
        tmp_path / "reservation.json",
        dict(model_calls=2, tokens=16, tool_calls=2, model_context_tokens=12),
    )

    class Model:
        actual_calls = 0

        async def get_response(self):
            self.actual_calls += 1
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=8),
                output=[SimpleNamespace(type="function_call")],
            )

    model = Model()
    wrapper = metered_provider(
        SimpleNamespace(get_model=lambda alias: model), tmp_path
    ).get_model("fixture")
    asyncio.run(wrapper.get_response())
    with pytest.raises(ValueError, match="insufficient"):
        asyncio.run(wrapper.get_response())
    assert model.actual_calls == 1 and service_cost(tmp_path)["tokens"] == 8


def test_calibration_counts_reviewed_geometry_once(tmp_path):
    task = dict(prompt="software fixture", family="fixture", split="train")
    slices = []
    for i, radius in enumerate([0.91, 0.94, 0.97, 1, 3, 3.1, 3.2, 3.3]):
        report, state, spec = group_fixture(radius)
        report["case_pack"].update(
            stage="furniture", original_task_instruction=task["prompt"]
        )
        state_ref = write(tmp_path, f"state{i}.json", state)
        slices.append(
            dict(
                task=task,
                spec=spec,
                state=state_ref,
                checkpoint=state_ref,
                report=write(tmp_path, f"report{i}.json", report),
                origin="natural",
                reviewer="unit-test fixture",
                review_basis="synthetic ring and independently specified clearance",
                pi_label="pass" if i < 4 else "fail",
            )
        )

    def validate(rows):
        trial.validate_calibration(
            tmp_path, dict(tasks=[task]), spec, dict(slices=rows)
        )

    validate(slices)
    repeated = []
    for i, row in enumerate([slices[0]] * 4 + [slices[-1]] * 4):
        report = json.loads((tmp_path / row["report"]["path"]).read_bytes())
        state = json.loads((tmp_path / row["state"]["path"]).read_bytes())
        state["log_metadata"] = dict(sequence=i)
        (tmp_path / f"copy{i}.json").write_text(json.dumps(state, indent=i + 1))
        report["case_pack"]["physics_evidence"]["raw_state_sha256"] = digest(state)
        ref = reference(tmp_path, tmp_path / f"copy{i}.json")
        repeated.append(
            dict(
                row,
                state=ref,
                checkpoint=ref,
                report=write(tmp_path, f"copy_report{i}.json", report),
            )
        )
    with pytest.raises(ValueError, match="independent calibration"):
        validate(repeated)
    with pytest.raises(ValueError, match="provenance"):
        validate([dict(slices[0], reviewer=""), *slices[1:]])


def test_repair_calibration_rejects_distinct_checkpoints_from_one_family(tmp_path):
    tasks = [dict(family=f"family-{i}", split="train") for i in range(7)]
    slices = [
        dict(task=task, checkpoint=dict(sha256=f"{i:064x}"),
             pi_label="pass" if i < 4 else "fail")
        for i, task in enumerate([*tasks, tasks[0]])
    ]
    with pytest.raises(ValueError, match="independent TRAIN family"):
        trial.validate_calibration(
            tmp_path, dict(tasks=tasks), dict(repair_target={}), dict(slices=slices)
        )


def test_missing_seating_policy_is_unknown():
    report, state, spec = group_fixture()
    spec.pop("max_horizontal_aabb_gap_m")
    assert endpoint(report, state, spec)["target"] == "unknown"
    with pytest.raises(ValueError, match="exemption"):
        endpoint(
            report,
            state,
            dict(spec, distance_exemption="decorative", use_purpose="seating"),
        )


def test_budget_stop_requires_proof_before_dispatch(tmp_path):
    from scenesmith.scene_expert.group_decision import verified_budget_stop

    remaining = dict(tokens=3, model_calls=1, tool_calls=2)
    budget = dict(model_context_tokens=8)
    receipt = dict(
        reason="budget_exhausted",
        remaining=remaining,
        index=4,
        elapsed_sec=1,
        wall_limit=30,
    )
    write_json(tmp_path / "slot.json", receipt)

    def check(r):
        return verified_budget_stop(tmp_path, r, 4, remaining, budget, 30, 2)

    assert check(receipt)
    assert not check(dict(receipt, wall_limit=1))
    assert not check(dict(receipt, remaining=dict(remaining, tokens=30)))
    write_json(tmp_path / "reservation.json", remaining)
    assert not check(receipt)


@pytest.mark.parametrize(
    "field,value",
    [
        ("primary_object", "wrong"),
        ("related_objects", ["a", "b", "absent"]),
        ("contract_state", "failed"),
        ("evaluation_source", "other"),
        ("check_id", "intent_extension__ring__other"),
    ],
)
def test_conflicting_terminal_identity(field, value):
    report, raw, spec = group_fixture()
    report["results"][0][field] = value
    with pytest.raises(ValueError, match="conflicts"):
        endpoint(report, raw, spec)


def test_formal_state_and_unique_row_required():
    report, raw, spec = group_fixture()
    row = report["results"][0]
    for state in ("evaluated", "blocked", "pending", "degraded", None):
        row["contract_state"] = state
        assert endpoint(report, raw, spec)["target"] == "unknown"
    row["contract_state"] = "passed"
    report["schema_version"] = "intermediate"
    assert endpoint(report, raw, spec)["target"] == "unknown"
    report["schema_version"] = "scenesmith.scenebenchmark_critic.report.v2"
    report["results"].append(copy.deepcopy(row))
    with pytest.raises(ValueError, match="duplicate"):
        endpoint(report, raw, spec)
    report["results"].pop()
    spec.pop("max_horizontal_aabb_gap_m")
    assert endpoint(report, raw, spec)["target"] == "unknown"
    report["results"][1]["contract_state"] = "blocked"
    assert endpoint(report, raw, spec)["protected"] == {"aisle": "unknown"}


def test_source_start_modes(tmp_path):
    plan, _ = ready_source(tmp_path)
    assert "--scenes" in trial.command(tmp_path, plan, "collect")
    for invalid in (
        dict(plan, snapshot={}),
        {k: v for k, v in plan.items() if k != "start"},
    ):
        with pytest.raises(ValueError, match="source|start"):
            trial.preflight(tmp_path, invalid)
        with pytest.raises(ValueError, match="source|start"):
            trial.command(tmp_path, invalid, "collect")
    plan["start"] = {"mode": "exact_snapshot"}
    assert "scenesmith.scene_expert.group_source" in trial.command(
        tmp_path, plan, "collect"
    )


def test_477_native_restore_move_and_isolated_bank(tmp_path):
    """CPU integration using original TRAIN assets. The allocation and wire are test doubles."""
    from types import SimpleNamespace
    from scenesmith.scene_expert import group_source as source
    from scenesmith.scene_expert.group_bank import freeze
    from scenesmith.scene_expert.group_evidence import read_experience
    from scenesmith.scene_expert.group_memory import select_hints
    from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

    prefix = ROOT / "outputs/slow_memory"
    suffix = "runs/critic_on/batch_478/hydra/scene_477/room_meditation_den/scene_renders/furniture/renders_002/scene_state.json"
    positive = prefix / "qwen38_design_pairs_032/attempts/attempt_000" / suffix
    negative = prefix / "qwen38_design_pairs_027/attempts/attempt_001" / suffix
    if not positive.exists() or not negative.exists():
        pytest.skip("requires original AFS TRAIN checkpoints 032 and 027")
    from omegaconf import OmegaConf
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    plan, row = ready_source(tmp_path, "477")
    task = plan["task"]
    pp, _, _ = source.prepare(ROOT, positive, task, tmp_path / "positive")
    np, _, _ = source.prepare(ROOT, negative, task, tmp_path / "negative")
    assert (
        pp["state"]["sha256"]
        == "9f34d563097088e27d4e06b7371036784b4c824fc7c0d7b53bf73067cfb54c01"
    )
    assert (
        np["state"]["sha256"]
        == "1cc5dea603ac2baa4950781a1394c30201aba49d32b041b410e3186f657c2a55"
    )
    assert pp["restored_sha256"] != np["restored_sha256"]
    print(
        "restoration_receipts",
        json.dumps(
            [
                {
                    k: v
                    for k, v in dict(
                        b,
                        asset_count=len(b["assets"]),
                        asset_sha256=digest(b["assets"]),
                    ).items()
                    if k != "assets"
                }
                for b in (pp, np)
            ]
        ),
    )
    for binding in (pp, np):
        plan["start"] = binding
        restored, _ = source.restore(ROOT, plan, tmp_path / "isolated")
        out = tmp_path / binding["state"]["sha256"]
        out.mkdir()
        owner = SimpleNamespace(
            scene=restored,
            _exact_source_receipt={"restored_sha256": binding["restored_sha256"]},
        )
        source.verify_first_request(owner, out)
        assert (
            json.loads((out / "first_state.json").read_bytes())["restored_sha256"]
            == binding["restored_sha256"]
        )
    for key, corrupt in (
        ("state", pp["state"]),
        ("assets", {}),
        ("contract_sha256", "0" * 64),
    ):
        with pytest.raises(ValueError, match="differ"):
            source.restore(
                ROOT,
                dict(plan, start=dict(np, **{key: corrupt})),
                tmp_path / "isolated",
            )

    plan["start"] = {
        "mode": "text"
    }  # Synthetic allocation in the temporary test bank only.
    _, scene, cfg = source.prepare(ROOT, negative, task, tmp_path / "negative")
    rule = next(
        c
        for c in json.loads(positive.read_bytes())["metadata"][
            "scenebenchmark_intent_contract"
        ]["constraints"]
        if c["relation"] == "surround" and c["source"] == "explicit_prompt"
    )
    spec = plan["spec"] = dict(
        rule=RULE,
        constraint=rule,
        constraint_id=rule["constraint_id"],
        official_group=next(
            g["original"] for g in row["groups"] if "cushion" in g["original"].lower()
        ),
        protected_checks=["physics_collision__scene"],
        max_horizontal_aabb_gap_m=0.9,
        use_purpose="software_test_only",
    )
    cfg = OmegaConf.create(
        dict(
            cfg["furniture_agent"],
            scenebenchmark_critic=cfg["experiment"]["scenebenchmark_critic"],
        )
    )
    report, _ = score_raw_candidate(scene, cfg)
    assert endpoint(report, scene.to_state_dict(), spec)["target"] == "unknown"
    assert rule["evidence_span"] in task["prompt"]
    scene.metadata["scenebenchmark_intent_contract"]["constraints"].append(
        copy.deepcopy(rule)
    )
    reconstruction = dict(
        same_task_checkpoint=pp["state"],
        effective_state_sha256=source.scene_identity(scene),
    )
    replay, _ = source.restore(
        ROOT,
        dict(plan, start=np, contract_reconstruction=reconstruction),
        tmp_path / "reconstructed",
    )
    assert (
        source.scene_identity(replay)
        == source.scene_identity(scene)
        != np["restored_sha256"]
    )
    print("reconstructed_baseline_sha256", source.scene_identity(replay))
    scene = replay
    out, base, record, _, launch = fixture_allocation(tmp_path, plan)

    def observe(side):
        raw = scene.to_state_dict()
        report, proof = score_raw_candidate(scene, cfg)
        record[side] = {
            k: write(tmp_path, base / f"{side}_{k}.json", v)
            for k, v in (("state", raw), ("report", report), ("proof", proof))
        }
        return (
            endpoint(report, raw, spec),
            report["case_pack"]["scene_geometry"]["objects"],
        )

    before, objects = observe("before")
    assert before["target"] == "fail"
    bearings = sorted(before["bearings"].values())
    lo, hi = max(
        zip(bearings, bearings[1:] + [bearings[0] + math.tau]),
        key=lambda ab: ab[1] - ab[0],
    )
    theta = (lo + hi) / 2
    boxes = {o["id"]: o["bbox_world"]["center"][:2] for o in objects}
    member = "floor_cushion_1"
    anchor = boxes[before["geometry"]["target_ids"][0]]
    radius = math.dist(anchor, boxes[member])
    position = scene.to_state_dict()["objects"][member]["transform"]["translation"]
    args = dict(
        object_id=member,
        x=anchor[0] + radius * math.cos(theta) + position[0] - boxes[member][0],
        y=anchor[1] + radius * math.sin(theta) + position[1] - boxes[member][1],
        yaw=None,
    )
    tool = "move_furniture_tool"
    response = FurnitureTools(
        scene=scene, asset_manager=None, cfg=cfg
    )._move_furniture_impl(**args, z=0.0, roll=0.0, pitch=0.0)
    assert json.loads(response)["success"]
    after, _ = observe("after")
    assert after["target"] == "pass"
    payload = dict(
        stage="furniture",
        agent_role="designer",
        event="request_design_change",
        group_window=dict(
            before=before["raw_state_sha256"],
            after=after["raw_state_sha256"],
            run_id=out.name,
            task=task["raw_row_sha256"],
        ),
        agent_trace=dict(
            tool_calls=[dict(id="cpu", function=dict(name=tool, arguments=args))],
            tool_results=[dict(tool_call_id="cpu", output=response)],
        ),
    )
    record["payload"] = write(tmp_path, base / "payload.json", payload)
    record["requests"] = [
        write(
            tmp_path,
            base / "request_0000.json",
            dict(
                model=plan["backbone"]["base_model_alias"],
                messages=[{"role": "user", "content": "CPU test double"}],
                tools=[{"type": "function", "function": {"name": tool}}],
            ),
        )
    ]
    window = write(tmp_path, base / "window.json", record)
    write_json(out / "terminal.json", dict(**launch, windows=[window], exit_code=0))
    exp = read_experience(tmp_path, window, spec, task)
    assert exp["status"] == "positive" and exp["explained_ids"] == [member]
    manifest = tmp_path / "inputs/batch.json"
    write_json(
        manifest,
        dict(
            schema_version=trial.BATCH,
            kind="source",
            cohort=plan["cohort"],
            plans=[reference(tmp_path, tmp_path / "inputs/allocation_plan.json")],
        ),
    )
    bank = freeze(tmp_path, manifest, tmp_path / "inputs/frozen.json")
    assert len(bank["entries"]) == 1
    selected = select_hints(
        tmp_path, plan, bank["entries"], "verified", objects, {tool}
    )
    assert selected["selected"] == [exp["key"]]
    print(
        "isolated_bank", exp["status"], exp["explained_ids"], len(selected["selected"])
    )

    _exercise_mesh_bank(tmp_path, plan, np, reconstruction, record, objects)


def _exercise_mesh_bank(tmp_path, plan, start, reconstruction, old_record, objects):
    """Native mesh/software integration. Every signature and request lives inside pytest."""
    import shutil
    from scenesmith.scene_expert import group_guard as guard, group_source as source
    from scenesmith.scene_expert.group_capture import has_planner_wire
    from scenesmith.scene_expert.group_bank import freeze
    from scenesmith.scene_expert.group_memory import select_hints
    from scenesmith.scene_expert.group_geometry import use_policy

    project = tmp_path / "software_only"
    p, _ = ready_source(project, "477")
    p.update(start=start, contract_reconstruction=reconstruction)
    rule = dict(
        schema_version=guard.MODE,
        reviewer="pytest fixture only",
        split="train",
        seat_ids=[f"floor_cushion_{i}" for i in range(4)],
        altar_id="altar_table_0",
        rug_id="jute_rug_0",
        door_id="door_1",
        support="local_mesh_contact",
        walk_model="west_door_disk_rug_walkable",
        edge_range=[-5.0, 5.0],
        overlap_range=[0.0, 1.0],
        altar_center_tol_m=0.01,
        altar_min_overlap=0.99,
        position_tol_m=1e-6,
        rotation_tol_deg=1e-5,
        gap_tol_m=0.01,
        penetration_tol_m=0.01,
        disk_diameter_m=0.4,
        approach_slack_m=0.16,
    )
    roster = dict(
        custodian="fixture custodian",
        independent_readers=[rule["reviewer"], "fixture alternate"],
        frozen_before_candidate_disclosure=True,
    )
    p["reader_roster"] = write(project, "inputs/reader_roster.json", roster)
    software_control = {"scope": "synthetic guard unit test only"}
    control_ref = write(project, "inputs/calibration_control.json", software_control)
    calibration = dict(
        reviewer=rule["reviewer"],
        outcomes_unseen=True,
        disagreement_rule="unresolved remains unknown",
        controls=[dict(split="train", anonymous_id="fixture", source=control_ref)],
    )
    rule["calibration"] = write(project, "inputs/calibration.json", calibration)
    rubric = write(project, "inputs/test_rubric.json", rule)
    spec = p["spec"] = dict(plan["spec"], use_mode=guard.MODE, mesh_rubric=rubric)
    del spec["max_horizontal_aabb_gap_m"]
    assert use_policy(spec) != use_policy(
        dict(spec, mesh_rubric=dict(rubric, sha256="f" * 64))
    )

    def read(path):
        return json.loads(path.read_bytes())

    def raw(side):
        return read(tmp_path / old_record[side]["state"]["path"])

    states = {s: raw(s) for s in ("before", "after")}
    initial = states["before"]
    pose = initial["objects"][rule["altar_id"]]["transform"]

    def review(side, name=None):
        data = guard.packet(project, p, states[side])
        labels = guard.decide(rule, data["measurements"], pose)
        assert set(labels.values()) == {"pass"}, (labels, data["measurements"]["altar"])
        evidence = write(project, f"inputs/{name or side}_mesh.json", data)
        return dict(
            raw_state_sha256=digest(states[side]),
            rubric=rubric,
            reviewer="pytest fixture only",
            observations={
                k: dict(label=v, evidence=evidence) for k, v in labels.items()
            },
        )

    pre = dict(review("before"), reader_roster=p["reader_roster"])
    pre.update(
        schema_version="sceneexpert.group_prestate_review.v2",
        task=p["task"],
        start_sha256=digest(start),
        contract_reconstruction=reconstruction,
        effective_state_sha256=source.effective_identity(p),
        spec_sha256=digest(spec),
        prestate_only=True,
        outcomes_unseen=True,
        geometry="fail",
        eligible=True,
    )
    p["prestate_review"] = write(project, "inputs/pre.json", pre)
    out, base, record, plan_ref, launch = fixture_allocation(project, p)
    shutil.copytree(
        (tmp_path / old_record["payload"]["path"]).parent, base, dirs_exist_ok=True
    )
    for key in ("before", "after", "requests", "payload"):
        record[key] = old_record[key]
    window = write(project, base / "window.json", record)
    write_json(out / "terminal.json", dict(**launch, windows=[window], exit_code=0))
    assert digest(initial) == source.effective_identity(p)
    write_json(out / "initial_state.json", initial)
    receipt = dict(
        plan_sha256=plan_ref["sha256"],
        start_sha256=digest(start),
        restored_sha256=source.effective_identity(p),
        state=start["state"],
    )
    for name in ("restored_state", "first_state"):
        write_json(out / (name + ".json"), receipt)
    # Real Worker eligibility path, using the existing AFS root for native restoration.
    # Only the temporaries below are written, and no model service is started.
    import tempfile

    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/sceneexpert_loop") as scratch:
        run = Path(scratch)
        export = copy.deepcopy(p)

        def bind(name, value):
            return write(ROOT, run / name, value)

        relocated_control = dict(
            calibration["controls"][0], source=bind("control.json", software_control)
        )
        relocated_rule = dict(
            rule,
            calibration=bind(
                "calibration.json", dict(calibration, controls=[relocated_control])
            ),
        )
        export["spec"]["mesh_rubric"] = bind("rubric.json", relocated_rule)
        export["reader_roster"] = bind("reader_roster.json", roster)
        signed = dict(copy.deepcopy(pre), reader_roster=export["reader_roster"])
        signed.update(
            rubric=export["spec"]["mesh_rubric"], spec_sha256=digest(export["spec"])
        )
        evidence = bind(
            "measurement.json",
            dict(
                read(project / pre["observations"]["altar"]["evidence"]["path"]),
                rubric_sha256=export["spec"]["mesh_rubric"]["sha256"],
            ),
        )
        for obs in signed["observations"].values():
            obs["evidence"] = evidence
        export["prestate_review"] = bind("review.json", signed)
        _, _, verdict, _ = source.observe_start(ROOT, export, None, run)
        source.require_eligible(verdict)
        assert verdict["safeguards"] == dict.fromkeys(guard.FIELDS, "pass")
    assert not has_planner_wire(out, p, launch)
    planner = out / "planner/fixture/request_0000.json"
    write_json(
        planner,
        dict(
            model=p["backbone"]["base_model_alias"],
            messages=[{"role": "user", "content": "fixture"}],
            tools=[{"function": {"name": "request_initial_design"}}],
        ),
    )
    write_json(
        out / "first_planner_request.json",
        dict(launch=launch, request=reference(out, planner), state=receipt),
    )
    assert has_planner_wire(out, p, launch)
    manifest = project / "inputs/batch.json"
    parent = write(
        project,
        manifest,
        dict(
            schema_version=trial.BATCH,
            kind="source",
            cohort=p["cohort"],
            plans=[plan_ref],
        ),
    )
    # The test harness only creates an outcome annex after freezing the allocation.
    post = dict(review("after"), window=window, prestate_review=p["prestate_review"])

    def publish(name, change=None, annex_reviewer="pytest fixture only"):
        r = dict(post, **(change or {}))
        ann = project / ("inputs/" + name + "_outcomes.json")
        write_json(
            ann,
            dict(
                schema_version="sceneexpert.group_outcomes.v1",
                reviewer=annex_reviewer,
                parent_batch_sha256=parent["sha256"],
                post_reviews={
                    window["sha256"]: write(project, f"inputs/{name}_post.json", r)
                },
            ),
        )
        return freeze(
            project, manifest, project / f"inputs/{name}_bank.json", outcomes=ann
        )

    missing = freeze(project, manifest, project / "inputs/missing.json")
    assert missing["windows"][0]["status"] == "unknown" and not missing["entries"]
    native = missing["windows"][0]["before"]
    source.require_eligible(native)
    assert native["use_distance"] == "pass" and native["native_angle"] == "fail"
    blank = write(project, "inputs/blank.json", dict(measurements=[]))
    bad = publish(
        "empty",
        dict(
            observations={k: dict(label="pass", evidence=blank) for k in guard.FIELDS}
        ),
    )

    def selected(bank):
        return select_hints(
            project, p, bank["entries"], "verified", objects, {"move_furniture_tool"}
        )["selected"]

    assert not selected(bad) and bad["windows"][0]["status"] == "unknown"
    with pytest.raises(ValueError, match="rubric|state"):
        publish("wrong_state", dict(raw_state_sha256="1" * 64))
    with pytest.raises(ValueError, match="rubric"):
        publish("wrong_rubric", dict(rubric=blank))
    for name, signer, summary in (
        ("custodian", "fixture custodian", rule["reviewer"]),
        ("unlisted", "unlisted fixture", rule["reviewer"]),
        ("unsigned", "", rule["reviewer"]),
        ("summary", rule["reviewer"], "unlisted fixture"),
    ):
        with pytest.raises(ValueError, match="reader"):
            publish(name, {"reviewer": signer}, summary)
        assert not (project / f"inputs/{name}_bank.json").exists()
    with pytest.raises(ValueError, match="roster"):
        publish("other_roster", {"reader_roster": blank})
    bank = publish("valid", {"reviewer": "fixture alternate"})
    assert [bank["windows"][0]["key"]] == selected(bank)
    from scenesmith.scene_expert.group_transfer_shadow import read_operator

    learned = read_operator(project, bank["entries"][0])
    assert learned["window"] == window and learned["source_member"] in rule["seat_ids"]
    assert learned["payload"] == record["payload"] and learned["action"]["arguments"]
    assert learned["operation"]["arc_fraction"] == pytest.approx(0.5, abs=1e-5)
    expected_counts = dict(
        allocated=1,
        first_request=1,
        action_observed=1,
        determinate=1,
        safe_repaired=1,
        damage=0,
    )
    assert expected_counts.items() <= bank["counts"][p["pair_id"]].items()
    print(
        "exact_mesh_fixture",
        bank["counts"][p["pair_id"]],
        "empty_selected",
        len(selected(bad)),
    )
    # A real, small native translation keeps the angular failure. Its state is a different
    # starting point for the next window even when a later native move recovers the angle.
    from omegaconf import OmegaConf
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

    scene, cfg = source.restore(ROOT, p, tmp_path / "two_step")
    sc = OmegaConf.create(
        dict(
            cfg["furniture_agent"],
            scenebenchmark_critic=cfg["experiment"]["scenebenchmark_critic"],
        )
    )
    key = "floor_cushion_1"
    loc = scene.to_state_dict()["objects"][key]["transform"]["translation"]
    move = FurnitureTools(scene=scene, asset_manager=None, cfg=sc)._move_furniture_impl
    response = move(
        object_id=key, x=loc[0] + 0.02, y=loc[1], z=0.0, yaw=None, roll=0.0, pitch=0.0
    )
    assert json.loads(response)["success"]
    report, proof = score_raw_candidate(scene, sc)
    later_state = scene.to_state_dict()
    assert (
        digest(later_state) != digest(initial)
        and endpoint(report, later_state, spec)["native_angle"] == "fail"
    )
    later_dir = base.parent / "later"
    shutil.copytree(base, later_dir)
    later_record = copy.deepcopy(record)
    for side in ("before", "after"):
        for name in ("state", "proof", "report"):
            target = later_dir / (side + "_" + name + ".json")
            if side == "before":
                write_json(
                    target,
                    {"state": later_state, "proof": proof, "report": report}[name],
                )
            later_record[side][name] = reference(project, target)
    later_payload = read(later_dir / "payload.json")
    later_payload["group_window"]["before"] = digest(later_state)
    # Execute the absolute second move and require the actual after state to match.
    args = later_payload["agent_trace"]["tool_calls"][0]["function"]["arguments"]
    response = move(**args, z=0.0, roll=0.0, pitch=0.0)
    assert json.loads(response)["success"]
    actual_after = scene.to_state_dict()
    actual_report, actual_proof = score_raw_candidate(scene, sc)
    assert endpoint(actual_report, actual_after, spec)["native_angle"] == "pass"
    later_payload["group_window"]["after"] = digest(actual_after)
    later_payload["agent_trace"]["tool_results"][0]["output"] = response
    for name, value in (
        ("state", actual_after),
        ("report", actual_report),
        ("proof", actual_proof),
    ):
        later_record["after"][name] = write(
            project, later_dir / ("after_" + name + ".json"), value
        )
    later_record["payload"] = write(project, later_dir / "payload.json", later_payload)
    later_record["requests"] = [reference(project, later_dir / "request_0000.json")]
    second = write(project, later_dir / "window.json", later_record)
    states["after"] = actual_after
    signed_after = dict(
        review("after", "later"), window=second, prestate_review=p["prestate_review"]
    )
    annex = write(
        project,
        "inputs/later_annex.json",
        dict(
            schema_version="sceneexpert.group_outcomes.v1",
            reviewer="pytest fixture only",
            parent_batch_sha256=parent["sha256"],
            post_reviews={
                second["sha256"]: write(project, "inputs/later_post.json", signed_after)
            },
        ),
    )
    from scenesmith.scene_expert.group_evidence import read_experience

    later = read_experience(
        project,
        second,
        spec,
        p["task"],
        criteria=dict(batch=parent, outcome_annex=annex),
    )
    assert (
        later["before"]["native_angle"] == "fail"
        and later["after"]["native_angle"] == "pass"
    )
    assert (
        later["before"]["safeguards"] == guard.unknown()
        and later["status"] == "unknown"
    )
    obs = read(project / pre["observations"]["use_region"]["evidence"]["path"])[
        "measurements"
    ]
    assert (
        guard.decide(dict(rule, edge_range=[0, 1]), obs, pose)["use_region"] == "fail"
    )
    with pytest.raises(ValueError):
        source.require_eligible(dict(native, use_distance="fail"))
    from tests.unit.scene_rsi_477_native import exercise_worker

    for mode in ("repair", "later", "damage", "interrupted"):
        exercise_worker(ROOT, project, tmp_path / ("worker_" + mode), p, args, mode)


@pytest.mark.parametrize(
    "angle,explained", [("fail", None), ("fail", ["seat"]), ("pass", ["seat"])]
)
def test_mesh_damage_and_unreviewed_window(angle, explained):
    from scenesmith.scene_expert import group_guard as guard

    passed = {k: "pass" for k in guard.FIELDS}
    before = dict(
        native_angle="fail",
        safeguards=passed,
        physics="pass",
        protected={"collision": "pass"},
    )
    after = dict(before, native_angle=angle, safeguards=dict(passed, walkway="fail"))
    assert (
        guard.window_status(before, after, explained, bool(explained), []) == "damage"
    )
    assert (
        guard.window_status(
            dict(before, safeguards=guard.unknown()), after, explained, True, ["move"]
        )
        == "unknown"
    )
    assert (
        guard.window_status(
            dict(before, safeguards=dict(passed, altar="fail")),
            after,
            explained,
            True,
            ["move"],
        )
        == "inapplicable_protection"
    )
