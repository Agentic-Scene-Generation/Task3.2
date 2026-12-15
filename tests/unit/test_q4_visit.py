"""CPU only. A scripted backend, actual HTTP gateway, SDK, native tools and reader."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import httpx
import pytest
from scenesmith.scene_expert import (
    natural_visit as nv,
    policy_pair as pp,
    routing_dispatch as routing,
)
from scenesmith.scene_expert.qwen4 import visit, contract as q
from scenesmith.scene_expert.qwen4.service import record
from scenesmith.scene_expert.slow_memory import (
    repair_boundaries as rb,
    repair_event as re,
    repair_credit,
    repair_group as group,
    repair_policy,
)
from scenesmith.scene_expert.slow_memory.visit_receipts import SUFFIX, seal_native_state
from tests.unit.test_repair_boundaries import SPEC
from tests.unit.test_repair_index import _predicate

PROMPT = "a folding red stool stands near the door"
MOVES = [
    dict(object_id="stool_0", x=-0.75, y=0.0, yaw=12.0),
    dict(object_id="stool_1", x=0.3, y=0.5, yaw=0.0),
]


def _setup(output, mode):
    from scenesmith.scenebenchmark_critic.intent_schema import validate_intent_contract
    from scenesmith.scenebenchmark_critic.intent_contract import SCHEMA_VERSION

    pin = q.sha(PROMPT.encode())
    con = validate_intent_contract(
        dict(
            schema_version=SCHEMA_VERSION,
            prompt_sha256=pin,
            constraints=[
                dict(
                    relation="near",
                    subjects=dict(category="stool", count=1),
                    targets=dict(category="door", count=1),
                    source="explicit_prompt",
                    evidence_span=PROMPT,
                )
            ],
        )
    )
    spec = dict(
        SPEC,
        template_sha256=q.TEMPLATE_SHA,
        constraints={"primary": "opening"},
        prompt_sha256=pin,
        semantics=dict(
            primary=dict(predicate=_predicate(con["constraints"][0]), spans=[PROMPT])
        ),
    )
    case = pp.AssignedCase(0, PROMPT)
    from scenesmith.scene_expert.bank_admission import BANK_FILES, ADMISSION_SCHEMA
    from scenesmith.scene_expert.slow_memory.paired import digest

    bank = output / "empty"
    bank.mkdir()
    hashes = {}
    for name in BANK_FILES:
        path = bank / name
        path.write_bytes(b"{}" if name == "manifest.json" else b"")
        hashes[name] = q.file_sha(path)
    policy = dict(
        schema=repair_policy.SCHEMA,
        base_model=q.ALIAS,
        base_sha256=q.BUNDLE_SHA,
        processor_sha256="1" * 64,
        fast_sha256=digest(hashes),
        condition="base",
    )
    record(output / "policy.json", policy)
    plan = dict(
        memory_sha256=hashes,
        pair_id="test",
        fast_condition=None if mode == "unspecified" else "cold_empty",
        assignment_id="control",
        attempt_id=mode,
        behavior_policy=dict(
            path="policy.json", sha256=q.file_sha(output / "policy.json")
        ),
        purpose="engineering_control",
        policy_content_sha256=nv.row_sha256(policy),
        target=dict(case_id="control", prompt_sha256=pin),
        repair_observation=spec,
        q4_visit=dict(
            schema=visit.VERSION,
            profile=q.profile(),
            mapping=dict(
                gguf_bundle_sha256=q.BUNDLE_SHA,
                processor_sha256=policy["processor_sha256"],
                template_sha256=q.TEMPLATE_SHA,
                processor_template_sha256=q.TEMPLATE_SHA,
                base_source_sha256="b" * 64,
            ),
            stage_budget=nv.baseline_stage_budget(),
            training=False,
            attempts=1,
            render=dict(engine="EEVEE", pixels=1536, samples=4),
            views=["top", "side"],
        ),
    )
    if mode == "candidate_fixture":
        plan["fixture_use"] = "candidate_collection"
    record(output / "visit_plan.json", plan)
    admission = dict(
        schema_version=ADMISSION_SCHEMA,
        pair_id="test",
        memory_sha256=hashes,
        records={},
        targets=[dict(case_id="control", prompt_sha256=pin, raw_row_sha256="2" * 64)],
    )
    record(output / "bank_admission.json", admission)
    launch = nv.launch_receipt(
        plan,
        q.file_sha(output / "visit_plan.json"),
        plan["target"],
        case,
        output,
        policy,
        dict(job_uid="mock", worker_uid="mock"),
        admission,
    )
    if mode == "candidate_fixture":
        from scenesmith.scene_expert.qwen4.use import fixture_fields
        launch["fixture_use"] = fixture_fields(plan)
    return launch, case, con


def _native(p):
    from tests.unit.test_furniture_relation_repair import _scene, _object
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[2] / "configurations"),
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    p.mkdir(parents=True)
    (p / "room.sdf").write_text("<sdf/>")
    items = []
    for i in range(2):
        o = _object(f"stool_{i}", "stool", (float(i), 0.0, 0.0), (0.4, 0.4, 0.55))
        o.bbox_min[2] = 0.0
        o.bbox_max[2] = 0.55
        o.geometry_path = p / f"{i}.obj"
        o.geometry_path.write_text(f"# fixture {i}")
        items.append(o)
    scene = _scene(p, *items, text=PROMPT)
    for wall in scene.room_geometry.walls:
        scene.objects[wall.object_id] = wall
    return scene, cfg


def _visible():
    import base64, io
    from PIL import Image

    parts = [dict(type="input_text", text=PROMPT)]
    for view, color in (("top", "blue"), ("side", "green")):
        buf = io.BytesIO()
        Image.new("RGB", (1536, 1536), color=color).save(buf, format="PNG")
        parts.extend(
            [
                dict(type="input_text", text=view),
                dict(
                    type="input_image",
                    image_url="data:image/png;base64,"
                    + base64.b64encode(buf.getvalue()).decode(),
                    detail="auto",
                ),
            ]
        )
    return [dict(role="user", content=parts)]


async def _route(endpoint, p, s, cfg):
    from agents import Agent, RunConfig, ModelSettings
    from agents.models.openai_provider import OpenAIProvider
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    from scenesmith.agent_utils.base_stateful_agent import _invoke_routed_agent
    from scenesmith.agent_utils.stage_working_memory import StageWorkingMemory
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    # Synthetic role probes exercise the frozen gateway contract, not scene generation.
    roles = [(st, r) for st in q.STAGES for r in (*q.TEAM, "global_planner")] + [
        ("task_compiler", "task_compiler"),
        ("scene", "intent_compiler"),
    ]
    async with httpx.AsyncClient(
        event_hooks=routing.async_dispatch_hooks(), trust_env=False
    ) as http:
        for st, r in roles:
            if (st, r) == ("furniture", "designer"):
                continue
            with routing.routed_invocation(p.parent, stage=st, role=r, event="fixture"):
                reply = await http.post(
                    endpoint + "/chat/completions",
                    json=dict(
                        model=q.ALIAS,
                        messages=[dict(role="user", content=f"fixture {st} {r}")],
                        stream=False,
                        **q.chat_template_kwargs_from_effort(q.effort(st, r), q.ALIAS),
                    ),
                )
                reply.raise_for_status()
    owner = SimpleNamespace(
        scene=s,
        agent_type=SimpleNamespace(value="furniture"),
        logger=SimpleNamespace(output_dir=p.parent),
        _end_furniture_design_transaction=lambda: None,
        _restore_furniture_scene_state=lambda: None,
    )
    tools = [FurnitureTools(scene=s, asset_manager=None, cfg=cfg).tools[group.MOVE]]
    async with AsyncOpenAI(
        api_key="local",
        base_url=endpoint,
        max_retries=0,
        http_client=DefaultAsyncHttpxClient(
            event_hooks=routing.async_dispatch_hooks(), trust_env=False
        ),
    ) as client:

        async def request():
            event = "request_design_change"
            result, did = await _invoke_routed_agent(
                owner,
                role="designer",
                event=event,
                run_config=RunConfig(
                    model_provider=OpenAIProvider(
                        openai_client=client, use_responses=False
                    ),
                    tracing_disabled=True,
                ),
                starting_agent=Agent(
                    name="Designer",
                    instructions="Move the stool.",
                    tools=tools,
                    model=q.ALIAS,
                    model_settings=ModelSettings(
                        extra_body=q.chat_template_kwargs_from_effort("low", q.ALIAS)
                    ),
                ),
                input=_visible(),
                max_turns=4,
            )
            StageWorkingMemory(p, stage="furniture").record_llm_call(
                agent_role="designer",
                event=event,
                prompt=PROMPT,
                output=result.final_output,
                result=result,
                tools=tools,
                capture_replay=True,
                decision_id=did,
            )
            owner._end_furniture_design_transaction()
            return did

        async def initial():
            result, _ = await _invoke_routed_agent(
                owner, role="designer", event="request_initial_design",
                run_config=RunConfig(
                    model_provider=OpenAIProvider(openai_client=client, use_responses=False),
                    tracing_disabled=True,
                ),
                starting_agent=Agent(
                    name="Designer", instructions="fixture initial", tools=tools,
                    model=q.ALIAS, model_settings=ModelSettings(
                        extra_body=q.chat_template_kwargs_from_effort("low", q.ALIAS)
                    ),
                ),
                input="Inspect the room.", max_turns=1,
            )
            assert result.final_output == "stop"

        owner._request_initial_design_impl = initial
        owner._request_design_change_impl = request
        rb.install(owner)
        await owner._request_initial_design_impl()
        return await owner._request_design_change_impl()


@pytest.mark.parametrize("mode", ["single", "multi", "sequential", "failed"])
def test_q4_native(tmp_path, monkeypatch, mode):
    pytest.importorskip("pydrake")
    from scenesmith.scene_expert.slow_memory.repair_fork import replay_move, restore

    # Reconstruct historical wire records for the offline multi-edit exporter
    # using the still-supported initial batch rules. This fixture has static
    # user images only. Live repair admission is exercised in test_q4_writes.
    from scenesmith.scene_expert.qwen4 import designer_session as ds
    old = ds.run_designer

    async def historical(*args, **kwargs):
        return await old(*args, **dict(kwargs, initial=True))

    monkeypatch.setattr(ds, "run_designer", historical)
    launch, case, con = _setup(tmp_path, mode)
    p = tmp_path / launch["native_scene"] / "room_0"
    s, cfg = _native(p)
    s.metadata["scenebenchmark_intent_contract"] = con
    env = dict(
        SCENEEXPERT_NATURAL_VISIT_ROOT=str(tmp_path),
        SCENEEXPERT_ROUTING_CAPTURE_ROOT=str(tmp_path),
    )
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    replies = {
        "single": [MOVES[:1]],
        "multi": [MOVES],
        "sequential": [MOVES[:1], MOVES[1:]],
        "failed": [[dict(MOVES[0], x=100.0)]],
    }.get(mode, [MOVES])
    wire = []

    def handler(request):
        body = json.loads(request.content)
        actions = []
        if not body["messages"][0]["content"].startswith("fixture "):
            wire.append(body)
            if len(wire) <= len(replies):
                actions = replies[len(wire) - 1]
        msg = dict(role="assistant", content="stop")
        if actions:
            msg.update(
                content=None,
                tool_calls=[
                    dict(
                        id=f"move_{len(wire)}_{i}",
                        type="function",
                        function=dict(name=group.MOVE, arguments=json.dumps(a)),
                    )
                    for i, a in enumerate(actions)
                ],
            )
        return httpx.Response(
            200,
            json=dict(
                id="q" + q.sha(request.content),
                object="chat.completion",
                created=1,
                model=q.ALIAS,
                choices=[
                    dict(
                        index=0,
                        message=msg,
                        finish_reason="tool_calls" if actions else "stop",
                    )
                ],
            ),
        )

    from scenesmith.scene_expert.qwen4.mock import mock_service

    hashes = visit._json(tmp_path / "visit_plan.json")["memory_sha256"]
    visit.seal_bank(tmp_path, launch, tmp_path / "empty", hashes, "before")
    with (
        mock_service(handler) as (client, verify),
        visit.observe(tmp_path, launch, env, client, verify) as endpoint,
    ):
        rb.seal_contract(PROMPT, con)
        did = asyncio.run(_route(endpoint, p, s, cfg))
    for stage, path, row in [
        ("returned", p / SUFFIX["returned"], s.to_state_dict()),
        (
            "final",
            p.parent / SUFFIX["final"],
            dict(rooms={str(s.room_id): s.to_state_dict()}),
        ),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        record(path, row)
        seal_native_state(stage, path)
    if mode == "multi":
        manifest = tmp_path / "empty" / "manifest.json"
        frozen = manifest.read_bytes()
        try:
            manifest.write_bytes(b"[]")
            with pytest.raises(ValueError, match="frozen bank file changed"):
                visit.seal_bank(tmp_path, launch, tmp_path / "empty", hashes, "after")
            assert not (tmp_path / "q4_bank_after.json").exists()
        finally:
            manifest.write_bytes(frozen)
    visit.seal_bank(tmp_path, launch, tmp_path / "empty", hashes, "after")
    from scenesmith.scene_expert.trace_logger import TraceLogger
    from scenesmith.scene_expert.schemas import MemoryPack, RetrievedMemorySelection

    trace = tmp_path / launch["native_trace"]
    logger = TraceLogger(str(trace.parents[1]), case.scene_index, PROMPT)
    for name in q.STAGES:
        if mode == "missing_stage" and name == "wall_mounted":
            continue
        pack = MemoryPack()
        if mode == "unregistered" and name == "furniture":
            pack.selections.append(
                RetrievedMemorySelection(
                    memory_type="success",
                    memory_id="foreign",
                    rank=1,
                    content_hash="a" * 64,
                )
            )
        logger.log_stage(name, pack)
    assert logger.save() == trace
    visit.finish(tmp_path, launch)
    pp._write_terminal(tmp_path, launch, 0, assigned={"control": case})
    pin = q.file_sha(tmp_path / "policy_exit.json")
    _export(tmp_path, launch, mode)
    event = re.read_event(tmp_path, pin, did)
    assert len(event["turns"]) == len(wire) == len(replies) + 1
    assert len(event["calls"][0]["images"]) == 2
    assert event["calls"][0]["images"][0] != event["calls"][0]["images"][1]
    assert all(c["images"] == event["calls"][0]["images"] for c in event["calls"])
    assert not event["training_authorized"] and not event["bank_write"]
    assert (
        event["source"] == "engineering_control" and not event["calls"][-1]["actions"]
    )
    assert len(event["edits"]) == sum(map(len, replies))
    assert [e["status"] for e in event["edits"]] == [
        "no_edit" if mode == "failed" else "verified_edit"
    ] * sum(map(len, replies))
    if mode == "single":
        _tamper(tmp_path, pin, did, event)
    if mode == "failed":
        assert event["hashes"]["before"] == event["hashes"]["runner"]
        assert "position_out_of_bounds" in str(event["results"])
        assert "position_out_of_bounds" in str(wire[-1])
        return
    for i, args in enumerate(replies):
        row = repair_credit.reply_event(event, i)
        actions = row["calls"][0]["actions"]
        assert len(actions) == len(args)
        assert group.supported_group(row, ("stool_0", "door_0")) == (len(args) > 1)
        control = restore(row)
        before = control.to_state_dict()
        if len(args) == 1:
            assert asyncio.run(replay_move(row, cfg))
        report = asyncio.run(
            group.replay_reply_group(row, actions, row["edits"], furniture_cfg=cfg)
        )
        assert len(report["steps"]) == len(args)
        if mode == "candidate_fixture":
            from tests.unit.test_q4_use import check_reference
            check_reference(tmp_path, launch, row, report, pin)
        assert control.to_state_dict() == before


@pytest.mark.parametrize("mode", ["unspecified", "missing_stage", "unregistered"])
def test_export_controls(tmp_path, monkeypatch, mode):
    test_q4_native(tmp_path, monkeypatch, mode)


def _export(root, launch, mode):
    from scenesmith.scene_expert.slow_memory.success_trajectory import export

    def ref(name):
        return dict(path=name, sha256=q.file_sha(root / name))

    behavior = ref("policy.json")
    decision = dict(
        attempt_id=mode,
        launch=ref("policy_run_receipt.json"),
        terminal=ref("policy_exit.json"),
        worker_inventory=ref("worker_inventory.json"),
    )
    item = dict(
        assignment_id="control",
        attempt_id=mode,
        case_id="control",
        split="train",
        checks={"returned": ["control"], "final": ["control"]},
        namespace="engineering_control",
        task_id="control",
        family="fixture_only",
        provenance=launch["source"],
        fast_condition=launch["fast_condition"],
        raw_row_sha256="2" * 64,
        parent_sha256="3" * 64,
        prompt_sha256=launch["target"]["prompt_sha256"],
        launch_plan_sha256=launch["plan_sha256"],
        policy_sha256=behavior["sha256"],
    )

    def review(**change):
        result = export(
            root,
            dict(assignments=[item], behavior_policy=behavior),
            dict(attempts={"control": dict(decision, **change)}),
        )
        assert not result["trajectories"]
        (row,) = result["ledger"]
        assert (
            not row["sft_eligible"]
            and not row["policy_training_allowed"]
            and not row["inventory_complete"]
        )
        return row

    row = review()
    import os

    evidence = os.getenv("SCENERSI_Q4_TEST_EVIDENCE")
    if evidence:
        record(Path(evidence) / f"ledger_{mode}.json", row)
    assert row["verified_responses"] == (3 if mode == "sequential" else 2)
    assert row["coordinate_moves"] == (1 if mode in ("single", "failed") else 2)
    assert row["tool_returns"]["rejected"] == int(mode == "failed")
    if mode in ("unspecified", "missing_stage", "unregistered"):
        assert row["integrity_errors"] and row["retrieved_splits"] is None
        return
    assert not row["integrity_errors"], row
    assert row["retrieved_splits"] == [] and row["stage_retrieval_counts"] == [
        dict(stage=k, selected=0) for k in q.STAGES
    ]
    if mode == "multi":
        assert row["tool_returns"]["accepted"] == 2
        assert review(terminal=dict(decision["terminal"], sha256="0" * 64))[
            "integrity_errors"
        ]
        record(
            root / "other.json",
            dict(visit._json(root / "worker_inventory.json"), training_eligible=True),
        )
        assert review(worker_inventory=ref("other.json"))["coordinate_moves"] is None
        for name in (
            "q4_order.json",
            "policy_exit.json",
            "q4_bank_after.json",
            launch["native_trace"],
        ):
            path = root / name
            data = path.read_bytes()
            try:
                path.write_bytes(data + b" ")
                bad = review()
                assert bad["integrity_errors"] and bad["coordinate_moves"] in (None, 2)
            finally:
                path.write_bytes(data)


def _tamper(root, pin, did, event):
    """Each negative starts from a real sealed run; never generate a positive receipt by hand."""
    rid = event["calls"][0]["request_id"]
    app = root / "application_dispatch/control"
    files = [
        (app / f"{did}.decision_start.json", None),
        (app / f"{rid}.dispatch.json", dict(role="critic")),
        (root / f"repair_boundaries/control/{did}.runner.json", dict(state={})),
        (root / "policy_run_receipt.json", dict(attempt_id="foreign")),
        (root / "policy_exit.json", None),
        (root / f"q8_private/{rid}.receipt.json", dict(served_model="old")),
        (root / "q4_application.jsonl", None),
        (root / "q4_order.json", dict(requests=[])),
        (event["room"] / "0.obj", None),
        (root / f"repair_wire/control/{rid}.response.json", dict(choices=[])),
        (root / "worker_states/final.json", None),
    ]
    for path, patch in files:
        data = path.read_bytes()
        try:
            if patch is None:
                path.unlink()
            else:
                path.write_text(json.dumps({**json.loads(data), **patch}))
            with pytest.raises((ValueError, KeyError, OSError, RuntimeError)):
                re.read_event(root, pin, did)
        finally:
            path.write_bytes(data)
    # Even if an application writer sealed a faulty call list, the Worker must disagree.
    ledger = visit._ledger(root)
    item = next(row for row in ledger if row["request_id"] == rid)
    item["call_ids"] = []
    from scenesmith.scene_expert.qwen4.audit import read_ordered

    with pytest.raises(ValueError, match="ledger"):
        read_ordered(
            root,
            "control",
            visit._json(root / "policy_run_receipt.json")["identity"],
            inventory_sha256=q.file_sha(root / "worker_inventory.json"),
            ledger=ledger,
            offline=True,
        )
    assert re.read_event(root, pin, did)["event_id"] == event["event_id"]


def test_pre_service_rejection(tmp_path):
    launch, case, con = _setup(tmp_path, "guard")
    plan = visit._json(tmp_path / "visit_plan.json")
    env = dict(
        SCENEEXPERT_ROUTING_CAPTURE_ROOT=str(tmp_path),
        SCENEEXPERT_NATURAL_VISIT_ROOT=str(tmp_path / "other"),
    )
    with pytest.raises(ValueError, match="roots"):
        visit.validate_roots(tmp_path, env)
    for field, value in [
        ("attempts", True),
        ("training", True),
        ("views", ["side", "top"]),
        ("stage_budget", {}),
        ("profile", {}),
    ]:
        with pytest.raises(ValueError, match="binding"):
            visit.validate_binding(
                dict(plan, q4_visit=dict(plan["q4_visit"], **{field: value})),
                launch["repair_policy"],
            )

    with pytest.raises(ValueError, match="execution grant"):
        visit._check_grant(
            plan,
            launch,
            {},
            dict(approved=True, scope="one_natural_train_first_visit"),
            {},
        )
