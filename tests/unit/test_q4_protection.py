"""No network, launch, real grants or platform IDs. All controls live under tmp_path."""

import json
import os
from pathlib import Path
import shutil

import httpx
import pytest

from scenesmith.scene_expert import natural_visit as nv, policy_pair as pp
from scenesmith.scene_expert.geometry_lineage import geometry_digest, SHELL_VERSION
from scenesmith.scene_expert.qwen4 import (
    audit,
    contract as q,
    protection,
    service as backend,
    use,
    visit,
)
from scenesmith.scene_expert.slow_memory.repair_census import METADATA
from scenesmith.scene_expert.slow_memory.success_trajectory import export
from scenesmith.scene_expert.slow_memory.visit_receipts import (
    BLEND,
    SUFFIX,
    identity,
    seal_native_state,
)
from tests.unit.test_q4_use import _plan, save


def put(root, name, obj):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True), encoding="utf8")
    return dict(path=name, sha256=q.file_sha(path))


def shell(length):
    points = [[0, 0], [length, 0], [length, 3], [0, 3]]
    walls = [
        dict(start_point=a, end_point=b, openings=[])
        for a, b in zip(points, points[1:] + points[:1])
    ]
    return dict(layout=dict(wall_height=3, placed_rooms=[dict(walls=walls)]))


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    """Copy only checksum-referenced metadata and consumed layout JSON, never run outputs."""
    root = tmp_path_factory.mktemp("history")
    source = Path(
        os.getenv("Q4_HISTORY_ROOT", Path(__file__).resolve().parents[2])
    ).resolve()
    if (
        "Q4_HISTORY_ROOT" not in os.environ
        and not (source / protection.BASELINE["path"]).exists()
    ):
        pytest.skip("requires frozen campaign and consumed layout files")

    def copy(name):
        path = root / name
        assert path.resolve().is_relative_to(root) and (
            source / name
        ).resolve().is_relative_to(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, path)
        return path

    def read(ref):
        path = copy(ref["path"])
        assert q.file_sha(path) == ref["sha256"]
        return visit._json(path)

    copy(nv.SOURCE)
    copy(METADATA)
    plan = read(protection.BASELINE)
    old = read(plan["prior_assignment"]["plan"])
    read(plan["prior_assignment"]["approval"])
    for p in (old, plan):
        for name in (
            "cohort_manifest",
            "draw_seed",
            "source_authorization",
            "family_review",
        ):
            info = read(p[name])
    assert len(info["campaigns"]) == 55
    for ref in info["campaigns"]:
        read(ref)
    for entry in [*info["lineage"].values(), *info["fast_donors"]]:
        for row in entry["historical_inputs"]:
            if row["status"] in {"verified", "mismatch"}:
                copy(row["path"])
                copy(row["copy_path"])
    return root


@pytest.fixture
def roster(tmp_path, history):
    root = shutil.copytree(history, tmp_path / "sandbox")
    plan, entry = _plan(root)
    src = Path(use.__file__).with_name("development_preview.json")
    shutil.copyfile(src, root / "proposal.json")
    extra = shell(4.137)
    addition = dict(
        source_id="synthetic",
        house=put(root, "extra.json", extra),
        geometry_version=SHELL_VERSION,
        shell_sha256=geometry_digest(extra),
    )
    sources = dict(
        schema=protection.SCHEMA,
        geometry_version=SHELL_VERSION,
        baseline=protection.BASELINE,
        additions=[addition, dict(addition, source_id="duplicate_shell")],
    )
    ref = put(root, "sources.json", sources)
    keys, binding = protection.reconstruct(root, ref)
    assert len(keys) == 11 and keys == sorted(set(keys))
    prior = visit._json(root / protection.BASELINE["path"])["target"][
        "protected_geometry_sha256"
    ]
    assert sorted(prior + [geometry_digest(extra)]) == keys
    obj = dict(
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
        protected_geometry_sha256=keys,
        proposal=dict(path="proposal.json", sha256=use.PROPOSAL),
        protection_sources=ref,
        protection_binding=binding,
    )
    plan["service"] = dict(port=12345)
    plan["target"]["protected_geometry_sha256"] = keys
    plan["cohort_manifest"] = put(root, "roster.json", obj)
    return root, plan, obj


def test_files_and_command(roster, monkeypatch):
    root, plan, obj = roster
    starts = []

    def forbidden(*args, **kwargs):
        starts.append("process or socket")
        raise AssertionError("unexpected activation")

    monkeypatch.setattr("subprocess.Popen", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.socket.bind", forbidden)
    target, case = nv.selected_target(root, plan)
    assert (
        target["case_id"] == "461"
        and q.sha(case.prompt.encode()) == target["prompt_sha256"]
    )
    from scenesmith.scene_expert.bank_admission import canonical_budget

    admission = json.dumps(
        dict(selection_contract=dict(budget=canonical_budget({})))
    ).encode()
    argv, env, out = nv.visit_command(
        root,
        plan,
        q.digest(plan),
        root / "empty",
        visit._json(root / "policy.json"),
        admission,
        True,
    )
    visit.validate_roots(out, env)
    assert not out.exists() and not starts
    assert argv[argv.index("--scenes") + 1] == "461" and argv[
        argv.index("--prompt-csv") + 1
    ] == str(root / nv.SOURCE)
    assert env["PIPELINE_STOP_STAGE"] == q.STAGES[-1] == "manipuland"
    assert env["SCENEEXPERT_EVAL_START_MODE"] == "text" and not env["REPLAY_FROM_PATH"]
    assert env["SCENEEXPERT_COMPONENT_MEMORY_WRITER_ENABLED"] == "false"
    assert (
        env["SCENEEXPERT_MEMORY_READ_ONLY"] == "true" and env["MODEL_NAME"] == q.ALIAS
    )
    assert env["SCENE_RETRY_ATTEMPTS"] == "0"
    save(
        "development_preflight.json",
        dict(
            mode="fixture_command_only",
            approved=False,
            activation_attempts=starts,
            stage_order=q.STAGES,
            entry=obj["entry"],
            protection=obj["protection_binding"],
            historical_count=10,
            additional_unique_synthetic=1,
            argv=argv,
            controls=env,
            missing=[
                "production roster",
                "service review",
                "mapping review",
                "admission",
                "grant",
                "allocation",
            ],
        ),
    )
    assert protection.check_delivery(root, plan, shell(5)) == geometry_digest(shell(5))
    with pytest.raises(ValueError, match="reuses"):
        protection.check_delivery(root, plan, shell(4.137))


@pytest.mark.parametrize(
    "mode",
    [
        "omit",
        "empty",
        "replace",
        "extra",
        "version",
        "count",
        "source",
        "set",
        "edited",
        "history",
        "changed_house",
    ],
)
def test_reject(roster, mode):
    root, plan, obj = roster
    original = obj["protected_geometry_sha256"]
    keys = {
        "omit": original[1:],
        "empty": [],
        "replace": sorted(original[1:] + ["f" * 64]),
        "extra": sorted(original + ["e" * 64]),
    }.get(mode, original)
    plan["target"]["protected_geometry_sha256"] = obj["protected_geometry_sha256"] = (
        keys
    )
    binding = obj["protection_binding"]
    binding.update(count=len(keys), set_sha256=q.digest(keys))
    if mode == "version":
        sources = visit._json(root / "sources.json")
        sources["geometry_version"] = "legacy-room"
        obj["protection_sources"] = put(root, "sources.json", sources)
        binding["sources_sha256"] = obj["protection_sources"]["sha256"]
    if mode == "count":
        binding["count"] -= 1
    if mode == "source":
        binding["sources_sha256"] = "a" * 64
    if mode == "set":
        binding["set_sha256"] = "a" * 64
    plan["cohort_manifest"] = put(root, "roster.json", obj)
    if mode == "edited":
        put(root, "roster.json", {})
    if mode == "history":
        base = visit._json(root / protection.BASELINE["path"])
        lineage = visit._json(root / base["family_review"]["path"])["lineage"]
        row = next(
            r
            for l in lineage.values()
            for r in l["historical_inputs"]
            if r["status"] == "verified"
        )
        put(root, row["copy_path"], {})
    if mode == "changed_house":
        put(root, "extra.json", shell(9))
    with pytest.raises(ValueError):
        nv.selected_target(root, plan)


def _wire(run, launch):
    """Serialize a synthetic no-repair transcript. No sockets, requests or GPU processes."""
    case = launch["target"]["case_id"]
    spec = q.bundle()
    stamps = {str(q.ROOT / p["name"]): [0, 0, p["size"], 0, 0] for p in spec["parts"]}
    receipt = dict(
        identity=launch["identity"],
        pid=1,
        created=1,
        cold_seconds=0,
        argv=backend.service_command(spec, 12345),
        observed=sorted(stamps),
        stamps={**stamps, str(q.SERVER): [0] * 5},
    )
    for altered in (
        dict(receipt, observed=[]),
        dict(receipt, argv=[]),
        dict(receipt, fixture=True),
    ):
        with pytest.raises(ValueError):
            backend.validate_receipt(altered, launch["identity"], 12345)
    service = put(run, "q4_service/service.json", receipt)
    order = []
    roles = [(s, r) for s in q.STAGES for r in (*q.TEAM, "global_planner")]
    roles.extend([("task_compiler", "task_compiler"), ("scene", "intent_compiler")])
    for i, (stage, role) in enumerate(roles):
        rid, did = f"{2*i:032x}", f"{2*i+1:032x}"
        app = f"application_dispatch/{case}/"
        req = json.dumps(
            dict(
                model=q.ALIAS,
                messages=[dict(role="user", content="fixture")],
                **q.chat_template_kwargs_from_effort(q.effort(stage, role), q.ALIAS),
            )
        ).encode()
        response = httpx.Response(
            200,
            json=dict(
                id=rid,
                model=q.ALIAS,
                choices=[
                    dict(
                        message=dict(role="assistant", content="fixture"),
                        finish_reason="stop",
                    )
                ],
            ),
        )
        row = dict(
            schema_version=audit.CAPTURE_SCHEMA,
            case_id=case,
            decision_id=did,
            stage=stage,
            role=role,
            event="fixture",
            arm="base",
            **{k: launch[k] for k in ("job_uid", "worker_uid", "plan_sha256")},
        )
        for suffix, status in (("start", "started"), ("end", "completed")):
            put(run, app + did + f".decision_{suffix}.json", dict(row, state=status))
        row.update(request_id=rid, request_sha256=q.sha(req))
        put(run, app + rid + ".dispatch.json", row)
        put(
            run,
            app + rid + ".response.json",
            dict(
                case_id=case,
                request_id=rid,
                http_status=200,
                response_sha256=q.sha(response.content),
            ),
        )
        visit.record_response(run, row, response)
        order.append(
            dict(
                ordinal=i,
                request_sha256=q.sha(req),
                response_sha256=q.sha(response.content),
                response_id=rid,
                http_status=200,
            )
        )
        put(
            run,
            f"q8_private/{rid}.receipt.json",
            dict(
                row,
                **order[-1],
                service_sha256=service["sha256"],
                served_model=q.ALIAS,
                observation_sha256=q.sha(req),
                seconds=0,
                usage=None,
                timings=None,
                identity=launch["identity"],
            ),
        )
        for suffix, raw in (("request", req), ("response", response.content)):
            (run / f"q8_private/{rid}.{suffix}.bin").write_bytes(raw)
    put(
        run,
        "q4_order.json",
        dict(**identity(launch), identity=launch["identity"], requests=order),
    )


def test_development_accounting(roster, monkeypatch):
    """Replay file-format test vectors only. No live result or reusable authorization."""
    root, plan, obj = roster
    target, case = nv.selected_target(root, plan)
    plan["use_review"] = dict(
        binding=use.binding(plan), reviewer="fixture_reader", approved=True
    )
    run = root / "simulation_only"
    pin = put(run, "visit_plan.json", plan)["sha256"]
    item = nv.assignment_for(plan, pin, target)
    code = target["case_id"]
    policy = visit._json(root / "policy.json")
    admission = visit._json(root / "bank_admission.json")
    admission["targets"] = [target]
    put(run, "bank_admission.json", admission)
    common = dict(plan_sha256=pin, use_sha256=item["use_sha256"], fixture_only=True)
    allocation = dict(
        common,
        job_uid="mock",
        worker_uid="mock",
        gpu_count=1,
        replicas=1,
        restarts=0,
        hard_limit_sec=plan["hard_limit_sec"],
        arm="base",
    )
    launch = nv.launch_receipt(
        plan, pin, target, case, run, policy, allocation, admission
    )
    approval = dict(
        common,
        reviewer="fixture_reader",
        approved=True,
        scope=use.scope(plan),
        q4_scope=visit.VERSION,
        authorized_arms=["base"],
    )
    launch.update(
        approval_sha256=put(run, "approval.json", approval)["sha256"],
        allocation_receipt_sha256=put(run, "allocation.json", allocation)["sha256"],
    )
    put(run, "policy_run_receipt.json", launch)
    put(run, "assigned_first_visit.json", item)
    monkeypatch.setenv("SCENEEXPERT_NATURAL_VISIT_ROOT", str(run))
    visit.seal_bank(run, launch, root / "empty", plan["memory_sha256"], "before")
    _wire(run, launch)
    room = dict(objects={}, room_geometry=None)
    for stage, path, value in [
        (
            "returned",
            Path(launch["native_scene"]) / "room_0" / SUFFIX["returned"],
            room,
        ),
        (
            "final",
            Path(launch["native_scene"]) / SUFFIX["final"],
            dict(shell(5), rooms={"room_0": room}),
        ),
    ]:
        put(run, str(path), value)
        (run / path).with_name(BLEND[stage]).write_bytes(b"synthetic placeholder")
        seal_native_state(stage, run / path)
    visit.seal_bank(run, launch, root / "empty", plan["memory_sha256"], "after")
    put(
        run,
        launch["native_trace"],
        dict(
            status="completed",
            prompt=case.prompt,
            scene_id=case.scene_id,
            stages=[dict(stage=s, memory_pack=dict(selections=[])) for s in q.STAGES],
        ),
    )
    visit.finish(run, launch, root=root)
    pp._write_terminal(run, launch, 0, assigned={code: case})

    def ref(name):
        return dict(
            path=str((run / name).relative_to(root)), sha256=q.file_sha(run / name)
        )

    decision = dict(
        attempt_id=item["attempt_id"],
        launch=ref("policy_run_receipt.json"),
        terminal=ref("policy_exit.json"),
        worker_inventory=ref("worker_inventory.json"),
    )

    def result():
        data = export(
            root,
            dict(behavior_policy=plan["behavior_policy"], assignments=[item]),
            dict(attempts={item["assignment_id"]: decision}),
        )
        assert (
            not data["trajectories"]
            and not data["counts"]
            and data["recoverable_fraction"] is None
        )
        (row,) = data["ledger"]
        assert (
            not row["sft_eligible"]
            and not row["policy_training_allowed"]
            and row["delivery"] == "unknown"
        )
        return row

    complete = result()
    assert complete["execution"] == "complete" and complete["reach"] == "no", complete[
        "integrity_errors"
    ]
    assert (
        complete["complete_responses"] == 0
        and len(complete["stage_retrieval_counts"]) == 5
    )
    # Each negative starts from the original sealed file tree.
    for name in (
        "q4_service/service.json",
        "worker_inventory.json",
        "worker_states/returned.json",
        "worker_states/final.json",
        "q4_order.json",
        "q4_application.jsonl",
    ):
        path = run / name
        moved = path.with_suffix(".missing")
        path.rename(moved)
        try:
            missing = result()
            assert missing["execution"] == missing["reach"] == "unknown", name
            assert missing["integrity_errors"]
        finally:
            moved.rename(path)
    put(root, "extra.json", shell(7))
    changed = result()
    assert changed["execution"] == "unknown" and changed["integrity_errors"]
    save(
        "synthetic_accounting.json",
        dict(
            synthetic=True,
            live=False,
            training_rows=0,
            complete=complete,
            missing=missing,
            changed=changed,
        ),
    )


def test_frozen_baseline_alone(roster):
    root, plan, obj = roster
    sources = visit._json(root / "sources.json")
    sources["additions"] = []
    ref = put(root, "sources.json", sources)
    keys, binding = protection.reconstruct(root, ref)
    assert len(keys) == 10
    obj.update(
        protection_sources=ref,
        protection_binding=binding,
        protected_geometry_sha256=keys,
    )
    plan["target"]["protected_geometry_sha256"] = keys
    plan["cohort_manifest"] = put(root, "roster.json", obj)
    assert nv.selected_target(root, plan)[0]["case_id"] == "461"
    save(
        "baseline.json",
        dict(
            approved=False, scope="historical_lower_bound", binding=binding, prior=keys
        ),
    )
