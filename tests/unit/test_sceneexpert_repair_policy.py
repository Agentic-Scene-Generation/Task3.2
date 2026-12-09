"""Regression tests for the repair-only wire boundary and assignment denominator."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from scenesmith.scene_expert.routing_dispatch import (
    CAPTURE_SCHEMA,
    async_dispatch_hooks,
    routed_invocation,
)
from scenesmith.scene_expert.slow_memory.repair_census import (
    cross_table,
    reach_interval,
)
from scenesmith.scene_expert.slow_memory.repair_policy import SCHEMA, model_for
from scenesmith.scene_expert.slow_memory.repair_wire import read_call


@pytest.fixture
def policy():
    return dict(
        schema=SCHEMA,
        base_model="base",
        condition="adapter",
        adapter_model="repair",
        base_sha256="a" * 64,
        fast_sha256="b" * 64,
        processor_sha256="c" * 64,
        adapter_sha256="d" * 64,
        adapter_scale=1,
    )


def launch(root, policy, monkeypatch):
    meta = dict(
        plan_sha256="0" * 64,
        arm="engineering",
        job_uid="fixture",
        worker_uid="cpu",
        repair_policy=policy,
        dispatch_capture=dict(
            schema_version=CAPTURE_SCHEMA, cases_by_scene={"scene_000": "T105"}
        ),
    )
    (root / "policy_run_receipt.json").write_text(json.dumps(meta))
    monkeypatch.setenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT", str(root))


def test_partial_identification():
    rows = [
        dict(family="a", reach="yes", delivery="failure"),
        dict(family="a", reach="unknown", delivery="success"),
        dict(family="a", reach="no", delivery="unknown"),
        dict(family="b", reach="unknown", delivery="unknown"),
    ]
    assert reach_interval(rows) == pytest.approx([1 / 6, 2 / 3])
    assert reach_interval([]) is None
    assert sum(sum(c.values()) for c in cross_table(rows).values()) == 4


def test_only_one_role_can_change(policy):
    for stage in ("furniture", "manipuland"):
        for role in ("designer", "critic", "planner"):
            for event in ("request_initial_design", "request_design_change"):
                expected = (
                    "repair"
                    if (stage, role, event)
                    == ("furniture", "designer", "request_design_change")
                    else "base"
                )
                assert model_for(policy, stage, role, event) == expected
                assert (
                    model_for(dict(policy, condition="base"), stage, role, event)
                    == "base"
                )


@pytest.mark.parametrize(
    "name,args,coordinate",
    [
        ("choose_joint_repair", {"option_id": "native_repair"}, False),
        ("choose_joint_repair", {"option_id": "rigid_front_clearance.v1"}, False),
        (
            "move_furniture_tool",
            {"object_id": "chair", "x": 1.0, "y": 2.0, "yaw": 0},
            True,
        ),
        ("observe_scene", {}, False),
    ],
)
def test_read_exact_response(tmp_path, monkeypatch, policy, name, args, coordinate):
    launch(tmp_path, policy, monkeypatch)
    hooks = async_dispatch_hooks()
    messages = [{"role": "user", "content": "Fix the chair."}]
    item = dict(
        id="call-1",
        type="function",
        function=dict(name=name, arguments=json.dumps(args)),
    )
    message = dict(role="assistant", content=None, tool_calls=[item])

    async def capture():
        with routed_invocation(
            tmp_path / "scene_000",
            stage="furniture",
            role="designer",
            event="request_design_change",
        ):
            req = httpx.Request(
                "POST",
                "https://fixture.invalid/v1/chat/completions",
                json=dict(model="repair", messages=messages, tools=[]),
            )
            await hooks["request"][0](req)
            rsp = httpx.Response(
                200,
                request=req,
                json=dict(
                    id="completion-1",
                    model="repair",
                    choices=[dict(finish_reason="tool_calls", message=message)],
                ),
            )
            await hooks["response"][0](rsp)

    asyncio.run(capture())
    d = tmp_path / "application_dispatch/T105"
    req = json.loads(next(d.glob("*.dispatch.json")).read_bytes())
    rsp = json.loads(next(d.glob("*.response.json")).read_bytes())
    row = read_call(tmp_path, req, rsp)
    assert (row["prompt"], row["assistant"]) == (messages, message)
    assert row["actions"][0]["model_selected_coordinates"] is coordinate
    (tmp_path / rsp["response_body"]["path"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="fingerprint"):
        read_call(tmp_path, req, rsp)


@pytest.mark.parametrize("first_visit", [False, True])
def test_normal_sdk_uses_scoped_served_alias(
    tmp_path, monkeypatch, policy, first_visit
):
    pytest.importorskip("pydrake")
    from agents import Agent, RunConfig
    from agents.models.openai_provider import OpenAIProvider
    from openai import AsyncOpenAI
    from scenesmith.agent_utils.base_stateful_agent import _run_routed_agent

    if first_visit:
        from scenesmith.scene_expert.natural_visit import launch_receipt
        from scenesmith.scene_expert.group_census import row_sha256
        from scenesmith.scene_expert.policy_pair import AssignedCase

        policy = {k: v for k, v in policy.items() if not k.startswith("adapter_")}
        policy["condition"] = "base"
        receipt = launch_receipt(
            dict(
                policy_content_sha256=row_sha256(policy),
                assignment_id="first",
                attempt_id="visit",
            ),
            "1" * 64,
            {"case_id": "T105"},
            AssignedCase(0, "CPU"),
            tmp_path,
            policy,
            dict(job_uid="sdk", worker_uid="cpu"),
            {"records": {}},
        )
        (tmp_path / "policy_run_receipt.json").write_text(json.dumps(receipt))
        monkeypatch.setenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT", str(tmp_path))
    else:
        launch(tmp_path, policy, monkeypatch)
    owner = SimpleNamespace(
        agent_type=SimpleNamespace(value="furniture"),
        logger=SimpleNamespace(output_dir=tmp_path / "scene_000"),
    )
    wire = []

    async def service(request):
        payload = json.loads(request.content)
        wire.append(payload["model"])
        return httpx.Response(
            200,
            json=dict(
                id="cpu-" + str(len(wire)),
                created=1,
                object="chat.completion",
                model=payload["model"],
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message=dict(role="assistant", content="Done"),
                    )
                ],
            ),
        )

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(service), event_hooks=async_dispatch_hooks()
        ) as http:
            client = AsyncOpenAI(
                base_url="https://fixture.invalid/v1",
                api_key="fixture",
                http_client=http,
            )
            provider = OpenAIProvider(openai_client=client, use_responses=False)
            config = RunConfig(model_provider=provider, tracing_disabled=True)
            for role, event in (
                ("designer", "request_initial_design"),
                ("designer", "request_design_change"),
                ("critic", "request_critique"),
                ("planner", "coordinate_stage"),
            ):
                result, key = await _run_routed_agent(
                    owner,
                    role=role,
                    event=event,
                    run_config=config,
                    starting_agent=Agent(name=role, model="base"),
                    input="CPU test",
                )
                assert result.final_output == "Done" and key
            assert config.model is None

    asyncio.run(exercise())
    assert wire == ["base", "base" if first_visit else "repair", "base", "base"]
    assert len(list((tmp_path / "repair_wire").rglob("*.request.json"))) == 1
    assert len(list((tmp_path / "repair_wire").rglob("*.response.json"))) == 1


@pytest.mark.parametrize("task", ["T105", "T106"])
def test_native_csv_carries_only_the_original(task, tmp_path):
    pytest.importorskip("pydrake")
    from pathlib import Path
    from scenesmith.experiments.indoor_scene_generation import _load_prompts_from_csv
    from scenesmith.scene_expert.prospective_sources import (
        training_sources,
        write_native_original,
    )

    root = Path.cwd()
    source = training_sources(root)[task]
    path = tmp_path / "native.csv"
    write_native_original(root, task, path)
    assert _load_prompts_from_csv(str(path)) == [
        (int(task[1:]), source["original"]["Description"])
    ]
    assert source["addition"] not in path.read_text(encoding="utf-8")
