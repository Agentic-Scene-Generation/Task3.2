"""Offline regressions for the pre-inference boundary and the allocation denominator."""

import asyncio
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
from threading import Thread
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert import (
    group_accounting as accounting,
    group_source,
    group_trial,
)
from scenesmith.scene_expert.slow_memory.paired import (
    EXPECTED_MODEL,
    digest,
    read_json,
    write_json,
)
from tests.unit.test_scene_rsi_group import fixture_allocation, ready_source, write


@pytest.mark.parametrize(
    "change",
    ["only_cache", "pose", "contract", "extra_cache", "second_pass", "unavailable"],
)
def test_full_state_fixed_point(change):
    original = dict(
        objects={"altar": [0, 0, 0]},
        contract="surround",
        metadata=dict(
            scenebenchmark_physics_evidence=dict(
                available=True, collisions=[], scene_hash="1" * 64
            )
        ),
    )
    state = deepcopy(original)
    scene = SimpleNamespace(to_state_dict=lambda: state, content_hash=lambda: "2" * 64)
    plan = dict(
        start=dict(state={"sha256": "3" * 64}),
        contract_reconstruction=dict(effective_state_sha256=digest(original)),
    )
    passes = 0

    def refresh():
        nonlocal passes
        passes += 1
        evidence = state["metadata"]["scenebenchmark_physics_evidence"]
        evidence["scene_hash"] = "2" * 64
        if change == "pose":
            state["objects"]["altar"][0] = 0.02
        if change == "contract":
            state["contract"] = "changed"
        if change == "extra_cache":
            evidence["extra"] = 1
        if change == "second_pass" and passes == 2:
            state["extra"] = 1
        if change == "unavailable":
            evidence["available"] = False

    if change != "only_cache":
        with pytest.raises(ValueError):
            group_source._bind_refreshed_state(plan, scene, refresh)
        return
    plan["executable_start"] = group_source._bind_refreshed_state(plan, scene, refresh)
    assert passes == 2 and group_source.effective_identity(plan) == digest(
        state
    ) != digest(original)
    plan["executable_start"]["source"] = {}
    with pytest.raises(ValueError, match="binding"):
        group_source.effective_identity(plan)


def test_allocated_before_failed_load(tmp_path):
    plan, _ = ready_source(tmp_path, "477")
    plan["spec"]["use_mode"] = "477_mesh.v1"
    out, _, _, ref, _ = fixture_allocation(tmp_path, plan)
    receipts = tmp_path / "scheduler_fixture"
    out.rename(receipts)
    args = SimpleNamespace(
        arm="collect",
        approval=receipts / "approval.json",
        allocation_receipt=receipts / "allocation.json",
    )

    def counts():
        return group_trial.inspect(tmp_path, plan, ref["sha256"])["arms"]["collect"][
            "counts"
        ]

    assert counts()["allocated"] == 0
    allocation = read_json(args.allocation_receipt)
    loaded = read_json(tmp_path / allocation["model_load"]["path"])
    allocation["model_load"] = write(
        tmp_path, "inputs/load_failed.json", dict(loaded, loaded=False)
    )
    write_json(args.allocation_receipt, allocation)
    for reason in ("service identity", "already failed"):
        with pytest.raises(ValueError, match=reason):
            group_trial.run(
                tmp_path, tmp_path / ref["path"], args, plan, ref["sha256"], []
            )
        actual = counts()
        assert actual["allocated"] == actual["startup_failed"] == 1
        assert (
            actual["action_observed"]
            == actual["safe_repaired"]
            == actual["client_attempts"]
            == 0
        )
    with pytest.raises(ValueError, match="conflicting"):
        accounting.register(
            out,
            plan,
            ref["sha256"],
            "collect",
            read_json(args.approval),
            dict(allocation, worker_uid="second-fixture"),
        )
    assert not out.exists()


@pytest.mark.parametrize("interrupt_at", ["request", "after_return", "failed_reply"])
def test_native_sdk_tool_receipt_before_designer_return(tmp_path, interrupt_at):
    from agents import Agent, FunctionTool
    from agents.tool_context import ToolContext

    state = {"x": 0.0}

    async def native(ctx, arguments):
        if interrupt_at == "request":
            raise TimeoutError()
        if interrupt_at == "failed_reply":
            return json.dumps({"success": False})
        state["x"] += 0.02
        return json.dumps({"success": True, "object_id": "seat"})

    agent = Agent(
        name="fixture",
        tools=[
            FunctionTool(
                name="move_furniture_tool",
                description="",
                params_json_schema={},
                on_invoke_tool=native,
            )
        ],
    )
    folder = tmp_path / "windows" / "op"
    audited = accounting.journal_agent(
        agent,
        SimpleNamespace(scene=SimpleNamespace(to_state_dict=lambda: state)),
        folder,
    )
    args = json.dumps({"object_id": "seat"})
    tool = audited.tools[0]
    context = ToolContext(
        context=None,
        tool_call_id="fixture-call",
        tool_name=tool.name,
        tool_arguments=args,
    )

    async def invoke():
        return await tool.on_invoke_tool(context, args)

    if interrupt_at == "request":
        with pytest.raises(TimeoutError):
            asyncio.run(invoke())
    else:
        asyncio.run(invoke())
    with pytest.raises(FileExistsError):
        asyncio.run(invoke())
    counts = accounting.action_counts(tmp_path, [])
    assert counts["interrupted_windows"] == 1
    assert (
        counts["successful_tool_calls"]
        == counts["action_observed"]
        == int(interrupt_at == "after_return")
    )
    assert counts["action_unknown"] == int(interrupt_at == "request")
    if interrupt_at == "after_return":
        path = next((folder / "tool_calls").iterdir())
        assert read_json(path / "request.json")["before_sha256"] == digest({"x": 0.0})
        assert read_json(path / "result.json")["after_sha256"] == digest({"x": 0.02})
        overlap = [
            dict(
                source=dict(path="windows/op/window.json"),
                actions=[dict(call_id="fixture-call")],
            )
        ]
        assert accounting.action_counts(tmp_path, overlap)["successful_tool_calls"] == 1


def test_planner_counts_actual_http_receipts(tmp_path, monkeypatch):
    import httpx
    from scenesmith.scene_expert.group_capture import record_planner
    from scenesmith.scene_expert.slow_memory.paired_wire import client_options

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.server.seen.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(json.dumps(self.server.body).encode())

    body = dict(
        model=EXPECTED_MODEL,
        messages=[{"role": "user", "content": "fixture"}],
        tools=[dict(function=dict(name="request_design_change"))],
    )
    complete = dict(
        object="chat.completion",
        model=EXPECTED_MODEL,
        choices=[
            dict(finish_reason="stop", message=dict(role="assistant", content="done"))
        ],
    )
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Server) as server,
        socket.socket() as refused,
    ):
        refused.bind(("127.0.0.1", 0))
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            for mode in (
                "noop",
                "success",
                "invalid",
                "http503",
                "client_abort",
                "refused",
            ):
                out = tmp_path / mode
                monkeypatch.setenv("SCENEEXPERT_GROUP_OUTPUT", str(out))
                write_json(out / "launch.json", dict(plan_sha256="0" * 64))
                write_json(out / "plan.json", dict(spec=dict(use_mode="477_mesh.v1")))
                write_json(out / "first_state.json", {})
                server.status = 503 if mode == "http503" else 200
                server.body = {} if mode == "invalid" else complete
                before = len(server.seen)

                async def abort(req):
                    raise TimeoutError()

                async def invoke(*args, **kwargs):
                    if mode == "noop":
                        return
                    port = (
                        refused.getsockname()[1]
                        if mode == "refused"
                        else server.server_port
                    )
                    hooks = dict(request=[abort]) if mode == "client_abort" else None
                    async with client_options(dispatch_hooks=hooks)[
                        "http_client"
                    ] as client:
                        await client.post(
                            f"http://127.0.0.1:{port}/v1/chat/completions",
                            json=body,
                            timeout=2,
                        )

                call = record_planner(
                    invoke, SimpleNamespace(), role="planner", event="fixture"
                )
                if mode in ("client_abort", "refused"):
                    with pytest.raises(
                        (httpx.ConnectError, httpx.ConnectTimeout, TimeoutError)
                    ):
                        asyncio.run(call)
                else:
                    asyncio.run(call)
                counts = accounting.transport_counts(out, EXPECTED_MODEL)
                expected = int(mode in ("success", "invalid", "http503"))
                assert server.seen[before:] == [body] * expected
                assert counts["http_responses"] == expected
                assert counts["response_statuses"] == (
                    {str(server.status): 1} if expected else {}
                )
                assert counts["client_attempts"] == int(mode != "noop")
                assert counts["receipt_unknown"] == int(
                    mode in ("client_abort", "refused")
                )
                assert (
                    counts["valid_model_outputs"]
                    == counts["valid_planner_outputs"]
                    == int(mode == "success")
                )
                assert counts["service_seconds"] is None
        finally:
            server.shutdown()


def test_header_without_complete_body_and_service_duration(tmp_path):
    directory = tmp_path / "planner" / "w"
    body = dict(model=EXPECTED_MODEL)
    write_json(directory / "request_0000.json", body)
    write_json(
        directory / "http_0000.json", dict(request_sha256=digest(body), status_code=200)
    )
    counts = accounting.transport_counts(tmp_path, EXPECTED_MODEL)
    assert (
        counts["http_responses"] == 1
        and counts["receipt_unknown"] == counts["valid_model_outputs"] == 0
    )
    allocation = dict(
        plan_sha256="a" * 64, arm="collect", job_uid="job", worker_uid="worker"
    )
    receipt = dict(
        **allocation,
        schema_version="sceneexpert.model_service_duration.v1",
        source="model_server",
        complete=True,
        service_seconds=1.5,
    )
    assert accounting.service_time(receipt, allocation) == 1.5
    for invalid in (
        dict(worker_uid="other"),
        dict(complete=False),
        dict(service_seconds=float("nan")),
    ):
        with pytest.raises(ValueError):
            accounting.service_time(dict(receipt, **invalid), allocation)


def test_control_packet_separates_readers_and_custodian(tmp_path):
    from PIL import Image
    from scenesmith.scene_expert.group_blind_controls import prepare_controls
    from scenesmith.scene_expert.group_capture import reference

    plan, _ = ready_source(tmp_path, "407")
    frame = (
        tmp_path
        / "outputs/control/hydra/scene_407/room_fixture/scene_renders/furniture/renders_000"
    )
    state = write(
        tmp_path,
        frame / "scene_state.json",
        dict(
            text_description=plan["task"]["prompt"],
            objects={
                "object": {"geometry_path": "a.obj"},
                "support": {"geometry_path": "b.obj"},
            },
        ),
    )
    views = {}
    for role, name in (
        ("top", "0_top.png"),
        ("side_1", "0_side.png"),
        ("side_2", "1_side.png"),
    ):
        Image.new("RGB", (2, 2)).save(frame / name)
        views[role] = reference(tmp_path, frame / name)
    control = dict(
        task_id="407",
        pre_intervention=True,
        visually_anonymous=True,
        state=state,
        views=views,
    )
    selection = tmp_path / "inputs/controls.json"

    def select(**changes):
        write_json(
            selection,
            dict(
                cohort=plan["cohort"],
                custodian="fixture",
                controls=[dict(control, **changes)],
            ),
        )

    select()
    out = tmp_path / "tmp/blind"
    prepare_controls(tmp_path, selection, out)
    assert {p.name for p in (out / "reader").iterdir()} == {
        f"control_01_{role}.png" for role in views
    }
    assert read_json(out / "custodian_only.json")["controls"][0]["source"] == control
    from scenesmith.scene_expert.group_calibration import THRESHOLDS, require_coverage
    from scenesmith.scene_expert.group_source import _asset_manifest

    room = (tmp_path / state["path"]).parents[3]
    mesh_paths = {room / "a.obj", room / "b.obj"}
    for mesh in mesh_paths:
        mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    rule = dict(
        schema_version="477_mesh.v1",
        reviewer="independent fixture reader",
        split="train",
        seat_ids=list("abcd"),
        altar_id="altar",
        rug_id="rug",
        door_id="door",
        support="local_mesh_contact",
        walk_model="west_door_disk_rug_walkable",
        edge_range=[0, 1],
        overlap_range=[0, 1],
        altar_center_tol_m=0.1,
        altar_min_overlap=0.9,
        position_tol_m=0.01,
        rotation_tol_deg=1,
        gap_tol_m=0.01,
        penetration_tol_m=0.01,
        disk_diameter_m=0.4,
        approach_slack_m=0.1,
    )
    cited = {"top": views["top"]["sha256"]}
    ratings = {}
    for field, keys in THRESHOLDS.items():
        basis = write(
            tmp_path,
            f"inputs/{field}.json",
            dict(
                field=field,
                anonymous_id="control_01",
                views=cited,
                rationale="synthetic basis",
                thresholds={k: rule[k] for k in keys},
            ),
        )
        ratings[field] = dict(
            status="applicable",
            reason="synthetic reader judgment",
            views=cited,
            threshold_source=basis,
        )
    ratings["altar"]["mesh_contact"] = write(
        tmp_path,
        "inputs/contact.json",
        dict(
            state=state,
            object_id="object",
            support_id="support",
            comparability_rationale="synthetic test",
            object_mesh=reference(tmp_path, room / "a.obj"),
            support_mesh=reference(tmp_path, room / "b.obj"),
            assets=_asset_manifest(tmp_path, mesh_paths),
            contact_points=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        ),
    )
    entry = dict(anonymous_id="control_01", split="train", source=state, fields=ratings)
    record = dict(
        reviewer=rule["reviewer"],
        outcomes_unseen=True,
        disagreement_rule="unresolved remains unknown",
        controls=[entry],
        packet=reference(tmp_path, out / "views.json"),
        custodian_key=reference(tmp_path, out / "custodian_only.json"),
    )
    target = dict(plan, task=dict(plan["task"], family="separate_477_fixture"))

    def check(data):
        rule["calibration"] = write(tmp_path, "inputs/ratings.json", data)
        target["spec"] = dict(
            use_mode="477_mesh.v1",
            mesh_rubric=write(tmp_path, "inputs/rubric.json", rule),
        )
        require_coverage(tmp_path, target)

    with pytest.raises(ValueError, match="three-view"):
        check({k: v for k, v in record.items() if k not in {"packet", "custodian_key"}})
    check(record)
    ratings["altar"]["status"] = "unclear"
    with pytest.raises(ValueError, match="unknown.*altar"):
        check(record)
    ratings["altar"]["status"] = "applicable"
    ratings["walkway"]["views"] = {"top": "0" * 64}
    with pytest.raises(ValueError, match="cited view"):
        check(record)
    ratings["walkway"]["views"] = cited
    ratings["use_region"]["threshold_source"] = ratings["walkway"]["threshold_source"]
    with pytest.raises(ValueError, match="threshold source"):
        check(record)
    for changes in (
        dict(task_id="433"),
        dict(task_id="401"),
        dict(pre_intervention=False),
        dict(views=dict(views, top=views["side_1"])),
    ):
        select(**changes)
        with pytest.raises(ValueError):
            prepare_controls(tmp_path, selection, tmp_path / "tmp/invalid")


@pytest.mark.parametrize(
    "scenario",
    [
        "normal",
        "missing_source",
        "failed_load",
        "scheduled_only",
        "copied_dry",
        "platform_exit",
    ],
)
def test_formal_477_delivery(tmp_path, monkeypatch, capsys, scenario):
    from tests.unit.scene_rsi_477_delivery_cases import check_worker

    check_worker(tmp_path, scenario, monkeypatch, capsys)


def test_designer_service_attribution(tmp_path):
    from tests.unit.scene_rsi_477_delivery_cases import check_attribution

    check_attribution(tmp_path)
