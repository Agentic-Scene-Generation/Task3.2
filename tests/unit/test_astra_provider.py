"""Exercise the real SDK and both client entry points without sending any data."""

import asyncio
import json
import os
from types import SimpleNamespace

import openai
import httpx
import pytest

from scenesmith.scene_expert.astra.provider import (
    Runtime,
    agent_class,
    client_for,
    current,
    model_for,
    _history,
)
from scenesmith.scene_expert.astra.responses_wire import (
    BASE,
    MODEL,
    Ledger,
    decode,
    digest,
    parse,
    schema_check,
    validate_body,
)
from scenesmith.scene_expert.slow_memory.paired_wire import capture_wire


def limits():
    return dict(
        requests=8,
        input=500,
        output=20000,
        cost=50000,
        seconds=120,
        per_input=100,
        per_output=4096,
        input_price=2,
        cached_price=1,
        output_price=4,
        extras=1,
        roles={"designer": 4, "compiler": 4, "summary": 1, "task_compiler": 1},
    )


def response(n, out=None):
    if out is None:
        out = [
            dict(
                type="message",
                role="assistant",
                id=f"msg{n}",
                status="completed",
                content=[dict(type="output_text", text='{"ok":true}', annotations=[])],
            )
        ]
    return dict(
        id=f"r{n}",
        object="response",
        created_at=0,
        output=out,
        model="deployment-version",
        status="completed",
        usage=dict(
            input_tokens=7,
            output_tokens=3,
            total_tokens=10,
            input_tokens_details=dict(cached_tokens=2),
            output_tokens_details=dict(reasoning_tokens=1),
        ),
    )


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")


def test_native_hssd_stages_do_not_require_a_second_provider(tmp_path, monkeypatch):
    """Construct the four native managers with no general API key or image client."""
    from omegaconf import OmegaConf
    from scenesmith.agent_utils import asset_manager
    from scenesmith.agent_utils.room import AgentType
    from scenesmith.scene_expert.astra.x_release import native_config

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SCENEEXPERT_HSSD_DATA_DIR", str(tmp_path))
    config = native_config()
    sentinel = object()
    monkeypatch.setattr(asset_manager, "create_image_generator", lambda **kw: sentinel)
    rt = Runtime(Ledger(tmp_path / "asset.db", limits()), "offline", "X")

    def build(cfg, stage=AgentType.FURNITURE):
        return asset_manager.AssetManager(
            logger=SimpleNamespace(output_dir=tmp_path),
            vlm_service=None,
            blender_server=None,
            collision_client=None,
            cfg=cfg,
            agent_type=stage,
        )

    base = OmegaConf.create(config["furniture_agent"])
    assert build(base).image_generator is sentinel
    with rt.bind("offline", httpx.MockTransport(lambda req: pytest.fail("network"))):
        for name, stage in (
            ("furniture", AgentType.FURNITURE),
            ("wall", AgentType.WALL_MOUNTED),
            ("ceiling", AgentType.CEILING_MOUNTED),
            ("manipuland", AgentType.MANIPULAND),
        ):
            manager = build(OmegaConf.create(config[name + "_agent"]), stage)
            assert manager.hssd_client is not None and manager.image_generator is None
        for path, value in (
            ("asset_manager.general_asset_source", "generated"),
            ("context_image_generation.enabled", True),
            ("asset_manager.router.strategies.thin_covering.generator.enabled", True),
        ):
            changed = OmegaConf.create(config["furniture_agent"])
            OmegaConf.update(changed, path, value)
            with pytest.raises(ValueError, match="retrieval without image generation"):
                build(changed)


def test_native_designer_wire_matches_sdk_lookup(tmp_path):
    """Check the actual floor-plan tools before any network or renderer use."""
    from agents import Agent
    from agents.models.openai_responses import Converter
    from scenesmith.agent_utils.house import HouseLayout
    from scenesmith.agent_utils.workflow_tools import WorkflowTools
    from scenesmith.floor_plan_agents.tools.floor_plan_tools import FloorPlanTools
    from scenesmith.floor_plan_agents.tools.vision_tools import FloorPlanVisionTools
    from scenesmith.scene_expert.astra.responses_wire import tools_by_name

    layout = HouseLayout()
    floor = FloorPlanTools(layout=layout, mode="room")
    vision = FloorPlanVisionTools(layout, tmp_path, None)
    raw = [
        *floor.tools.values(),
        *vision.tools.values(),
        *WorkflowTools().tools.values(),
    ]
    expected = {tool.name: tool for tool in raw}
    assert len(expected) == len(raw) - 1
    assert expected["render_ascii"] is vision.tools["render_ascii"]
    with pytest.raises(ValueError, match="duplicate tool"):
        tools_by_name(Converter.convert_tools(raw, []).tools)
    agent = Agent(name="designer", tools=raw)
    runtime = Runtime(Ledger(tmp_path / "wire.db", limits()), "offline", "X")
    mapped = runtime.wrap_tools(agent, None)
    assert [t.name for t in mapped.tools] == list(expected)
    assert Converter.convert_tools(mapped.tools, []).tools == Converter.convert_tools(
        list(expected.values()), []
    ).tools
    assert set(tools_by_name(Converter.convert_tools(mapped.tools, []).tools)) == set(expected)
    with pytest.raises(ValueError, match="ambiguous native tool"):
        runtime.wrap_tools(agent.clone(tools=raw + [floor.tools["add_door"]]), None)


def test_direct_images_keep_bytes_and_match_native_encoding():
    from scenesmith.scene_expert.astra.provider import _inputs

    original = [
        "data:image/png;base64,/9j/4AAQ",
        "data:image/png;base64,iVBORw0KGgo=",
        "data:image/jpeg;base64,/9j/4AAQ",
    ]
    parts = [
        {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
        for url in original
    ]
    encoded = _inputs([{"role": "user", "content": parts}])[0]["content"]
    assert [item["image_url"] for item in encoded] == [
        original[2],
        original[1],
        original[2],
    ]
    assert all(item["detail"] == "high" for item in encoded)
    assert [item["image_url"]["url"] for item in parts] == original


def test_cold_release_admits_native_scene_analyzer(tmp_path):
    """Exercise both small-object selections through the real B request hook."""
    from scenesmith.agent_utils.vlm_service import VLMService
    from scenesmith.scene_expert.astra import x_release

    segments = x_release.limits("offline_roles")
    for arm in ("X", "Y"):
        assert sum(segments[arm].roles.values()) == 408
        assert segments[arm].roles["scene_analyzer"] == 16
    for arm in ("M", "P"):
        assert segments[arm].roles == {"designer": 1}
    segment = segments["X"]
    budget = limits()
    budget.update(roles=segment.roles, per_output=segment.per_output, cost=500000)
    budget["output"] = segment.per_output * 2
    ledger = Ledger(tmp_path / "analyzer.db", budget)
    runtime = Runtime(ledger, segment.run, "X")
    seen = []

    def wire(req):
        body = parse(req.content)
        assert body["text"]["format"] == {"type": "json_object"}
        seen.append(body)
        return httpx.Response(200, json=response(len(seen)))

    with runtime.bind("fake", httpx.MockTransport(wire)):
        service = VLMService(stage="manipuland")
        for event in ("select_furniture", "select_context_furniture"):
            text = service.create_completion(
                model=MODEL,
                messages=[{"role": "user", "content": "Return a JSON object."}],
                reasoning_effort="medium",
                verbosity="low",
                response_format={"type": "json_object"},
                event=event,
            )
            assert parse(text) == {"ok": True}
    with ledger.transaction() as db:
        entries = ledger.records(db)
    assert len(seen) == 2
    assert [(r["stage"], r["role"]) for r in entries if r["kind"] == "sent"] == [
        ("manipuland", "scene_analyzer")
    ] * 2
    assert sum(r["kind"] == "settled" for r in entries) == 2


def test_strict_compiler_uses_only_generated_fields(tmp_path):
    """Exercise the structured client through the SDK request hook and back."""
    from scenesmith.scene_expert.structured_llm import SceneExpertStructuredLLMClient
    from scenesmith.scene_expert.task_compiler import (
        TaskCompiler,
        _TASK_COMPILER_WIRE_FIELDS,
    )

    seen = []

    def wire(req):
        body = parse(req.content)
        validate_body(body, 4096)
        seen.append(body["text"]["format"]["schema"])
        payload = dict.fromkeys(_TASK_COMPILER_WIRE_FIELDS, [])
        payload.update(room_type="workshop", style="industrial")
        reply = response(1)
        reply["output"][0]["content"][0]["text"] = json.dumps(payload)
        return httpx.Response(200, json=reply)

    ledger = Ledger(tmp_path / "wire.db", limits())
    runtime = Runtime(ledger, "synthetic", "X")
    with runtime.bind("fake", httpx.MockTransport(wire)):
        client = SceneExpertStructuredLLMClient(
            model=MODEL, profiles={"task_compiler": {"max_tokens": 768}}
        )
        compiler = TaskCompiler(model=MODEL, llm_client=client)
        spec = compiler.compile("Industrial maintenance workshop")
    assert len(seen) == 1
    assert set(seen[0]["properties"]) == set(_TASK_COMPILER_WIRE_FIELDS)
    assert spec.compiler_status == "ok" and spec.requirement_sources == {}
    assert compiler.last_trace["status"] == "ok"
    assert ledger.report()["sent"] == ledger.report()["settled"] == 1


@pytest.mark.parametrize("case", ["461", "467"])
def test_agent_and_direct(tmp_path, case):
    from agents import Agent, Runner, RunConfig, ModelSettings, function_tool
    from scenesmith.scene_expert.task_compiler import TaskCompiler
    from scenesmith.agent_utils.thinking import thinking_directive_from_effort

    called = []
    sent = []

    @function_tool
    def observe() -> list:
        """Observe one ticket."""
        called.append(1)
        return [
            dict(type="text", text="observed"),
            dict(
                type="image",
                image_url="data:image/png;base64,YQ==",
                detail="auto",
            ),
        ]

    opaque = "opaque-test"

    def wire(req):
        b = parse(req.content)
        sent.append(b)
        from scenesmith.scene_expert.astra.responses_wire import sha

        with runtime.ledger.transaction() as db:
            assert runtime.ledger.records(db)[-1]["wire_sha"] == sha(req.content)
        assert str(req.url) == BASE + "/responses"
        if len(sent) == 1:
            return httpx.Response(
                200,
                json=response(
                    1,
                    [
                        dict(
                            type="reasoning",
                            id="rs",
                            summary=[],
                            encrypted_content=opaque,
                        ),
                        dict(
                            type="function_call",
                            id="item",
                            name="observe",
                            call_id="ticket",
                            arguments="{}",
                            status="completed",
                        ),
                    ],
                ),
            )
        return httpx.Response(200, json=response(len(sent)))

    runtime = None

    async def run():
        nonlocal runtime
        ledger = Ledger(tmp_path / "wire.db", limits())
        from tests.unit.test_astra_memory import compiled
        from scenesmith.scene_expert.astra import bank

        spec, prompt_text, contract = compiled(case)
        runtime = Runtime(ledger, "synthetic", "X")
        runtime.scope = dict(spec=spec, rejections=[], dir=str(tmp_path))
        pack = bank.planner_pack(runtime, "furniture", prompt_text, contract, {})
        assert not pack.selections and not pack.skill_texts
        scene = SimpleNamespace(
            scene_dir=tmp_path,
            room_id="one",
            to_state_dict=lambda: dict(objects={}, room_geometry=None),
        )
        with runtime.bind("fake", httpx.MockTransport(wire)):
            agent = runtime.wrap_tools(
                Agent(
                    name="agent",
                    model="other",
                    tools=[observe],
                    model_settings=ModelSettings(
                        temperature=0.3,
                        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
                        max_tokens=2048,
                    ),
                ),
                scene,
            )
            image = dict(
                type="input_image",
                image_url="data:image/png;base64,YWJj",
                detail="auto",
            )
            prompt = [
                dict(role="user", content=[dict(type="input_text", text="blue"), image])
            ]
            cfg = RunConfig(
                tracing_disabled=True,
                model=model_for(runtime, "furniture", "designer", "initial"),
            )
            result = await Runner.run(agent, input=prompt, run_config=cfg, max_turns=2)
            assert result.final_output == '{"ok":true}' and called == [1]
            assert sent[1]["input"][0]["content"][1] == image
            assert sent[1]["input"][1]["encrypted_content"] == opaque
            assert sent[1]["input"][-1]["call_id"] == "ticket"
            assert (
                sent[1]["input"][-1]["output"][1]["image_url"]
                == "data:image/png;base64,YQ=="
            )
            assert sent[0]["max_output_tokens"] == 2048
            assert not thinking_directive_from_effort("medium", MODEL)
            client = client_for("compiler", None)
            assert isinstance(TaskCompiler(model=MODEL)._client, type(client))
            got = client.chat.completions.create(
                messages=[dict(role="user", content="ok")],
                model="old",
                max_tokens=1024,
                response_format=dict(
                    type="json_schema",
                    json_schema=dict(
                        name="answer",
                        strict=True,
                        schema=dict(
                            type="object",
                            properties=dict(ok={"type": "boolean"}),
                            required=["ok"],
                            additionalProperties=False,
                        ),
                    ),
                ),
            )
            assert got.choices[0].message.content == '{"ok":true}'
            assert sent[2]["text"]["format"]["type"] == "json_schema"
            with ledger.transaction() as db:
                steps = [r for r in ledger.records(db) if r["kind"] == "frame"]
                assert [(r["phase"], r["seq"], r["call_id_ref"]) for r in steps] == [
                    ("before", 1, "ticket"),
                    ("runner", 1, "ticket"),
                ]
            assert ledger.report()["clean"] and ledger.report()["cost"] == 75
            with pytest.raises(ValueError):
                await agent.tools[0].on_invoke_tool(
                    SimpleNamespace(tool_call_id="ticket"), "{}"
                )
            assert called == [1]
            await runtime.aio.close()
        assert (
            not current() and opaque.encode() not in (tmp_path / "wire.db").read_bytes()
        )
        with pytest.raises(ValueError):
            with runtime.bind("fake", httpx.MockTransport(wire)):
                pass

    asyncio.run(run())


def test_default_and_exclusion(tmp_path):
    assert client_for("x", dict, value=1) == {"value": 1} and agent_class(str) is str
    with capture_wire(None, observer=object()), pytest.raises(ValueError):
        with Runtime(Ledger(tmp_path / "wire.db", limits()), "b", "H").bind(
            "fake", httpx.MockTransport(None)
        ):
            pass


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "incomplete"),
        ("usage", None),
        ("output", []),
        ("model", None),
        (
            "output",
            [dict(type="message", role="assistant", content=[dict(type="refusal")])],
        ),
        ("output", [dict(type="function_call", name="unknown", call_id="a")]),
    ],
)
def test_unusable(field, value):
    r = response(1)
    r[field] = value
    with pytest.raises(ValueError):
        decode({}, r)


def test_strict_paths_and_json():
    with pytest.raises(ValueError, match="required.*x"):
        schema_check(
            dict(type="object", properties={"x": {}}, additionalProperties=False)
        )
    for s in ('{"x":1,"x":null}', '{"x":1e500}', "NaN"):
        with pytest.raises(ValueError):
            parse(s)


def test_native_planner_pool_closes_before_loop_change(tmp_path):
    """Check normal, exceptional and subsequent loops with the actual SDK model."""
    from scenesmith.scene_expert.astra.provider import _stage_client

    rt = Runtime(Ledger(tmp_path / "session.db", limits()), "cold", "X")
    clients = []

    def factory(*, stage):
        assert stage
        client = openai.AsyncOpenAI(
            api_key="offline", max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(
                lambda req: pytest.fail("unexpected network")
            )),
        )
        clients.append(client)
        return client

    class Planner:
        async def _run_planner_workflow(self, *, fail=False):
            for role in ("planner", "designer", "critic"):
                model = model_for(rt, "furniture", role, "offline")
                assert model._client is clients[-1] and not model._client.is_closed()
            assert clients[-1] is not rt.aio
            if fail:
                raise ValueError("interrupted")
            return "returned"

    with rt.bind("offline", httpx.MockTransport(lambda req: pytest.fail("network"))):
        assert rt._stage_factory is None
        rt._stage_factory = factory
        planner = agent_class(Planner)()
        for fail in (False, True, False):
            if fail:
                with pytest.raises(ValueError, match="interrupted"):
                    asyncio.run(planner._run_planner_workflow(fail=True))
            else:
                assert asyncio.run(planner._run_planner_workflow()) == "returned"
            assert _stage_client.get() is None and clients[-1].is_closed()
        assert len(set(clients)) == 3 and not rt.aio.is_closed()
        asyncio.run(rt.aio.close())


def test_cold_transport_reports_phase_only(caplog):
    from scenesmith.scene_expert.astra.provider import _transport_status

    _transport_status(41, "connection.connect_tcp.failed", {
        "request": "sample-body", "exception": RuntimeError("sample-private-error")
    })
    assert "seq=41 phase=connection.connect_tcp.failed type=RuntimeError" in caplog.text
    assert "sample-body" not in caplog.text and "sample-private-error" not in caplog.text


def test_cold_wait_uses_signed_deadline_without_retries(tmp_path):
    from scenesmith.scene_expert.astra.x_release import limits as segments

    campaign = segments("offline")
    assert campaign["X"].request_seconds == campaign["Y"].request_seconds == 330
    for arm, expected in (("X", 300), ("M", 90), ("P", 90)):
        ledger = Ledger(tmp_path / (arm + ".db"), limits())
        ledger.seg = campaign[arm]
        with Runtime(ledger, "offline", arm).bind(
            "offline", httpx.MockTransport(lambda req: pytest.fail("network"))
        ) as rt:
            for client in (rt.sync, rt.aio):
                if arm == "X":
                    assert client.timeout.connect == 8 and client.timeout.read == expected
                else:
                    assert client.timeout == expected
            assert rt.sync.max_retries == rt.aio.max_retries == 0
            asyncio.run(rt.aio.close())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_cold_connect_recovery_never_replays_post(asynchronous, monkeypatch):
    """Use the installed HTTP stack with a local in-memory stream, no sockets."""
    import httpcore
    from scenesmith.scene_expert.astra.provider import _connection_transport

    transport = _connection_transport(asynchronous=asynchronous, cold=True)
    events = []

    def connect():
        events.append("tcp")
        if len(events) == 1:
            raise httpcore.ConnectError("offline first connect")

    def write(data):
        if data:
            events.append(data)

    def read():
        raise httpcore.ReadError("offline lost response")

    class SyncStream(httpcore.NetworkStream):
        def write(self, buffer, timeout=None):
            write(buffer)

        def read(self, max_bytes, timeout=None):
            read()

        def close(self):
            pass

    class AsyncStream(httpcore.AsyncNetworkStream):
        async def write(self, buffer, timeout=None):
            write(buffer)

        async def read(self, max_bytes, timeout=None):
            read()

        async def aclose(self):
            pass

    def connect_sync(**kw):
        connect()
        return SyncStream()

    async def connect_async(**kw):
        connect()
        return AsyncStream()

    monkeypatch.setattr(
        transport._pool._network_backend,
        "connect_tcp",
        connect_async if asynchronous else connect_sync,
    )
    url = "http://offline.invalid/test"

    async def send():
        async with httpx.AsyncClient(transport=transport) as client:
            await client.post(url, content=b"single-body")

    with pytest.raises(httpx.ReadError):
        if asynchronous:
            asyncio.run(send())
        else:
            with httpx.Client(transport=transport) as client:
                client.post(url, content=b"single-body")
    assert events[:2] == ["tcp", "tcp"]
    assert events[2].startswith(b"POST ") and events[3:] == [b"single-body"]


def test_timeout_does_not_retry_or_refund(tmp_path):
    hit = []

    def wire(req):
        hit.append(1)
        raise httpx.ReadTimeout("test")

    ledger = Ledger(tmp_path / "wire.db", limits())
    with Runtime(ledger, "b", "P").bind("fake", httpx.MockTransport(wire)) as rt:
        for _ in range(2):
            with pytest.raises(Exception):
                client_for("compiler", None).create(
                    messages=[dict(role="user", content="hi")]
                )
        asyncio.run(rt.aio.close())
    report = Ledger(tmp_path / "wire.db", limits()).report()
    assert hit == [1] and report["pending_unknown"] == 1 and not report["clean"]


def test_complete_history():
    marker = ("floor_plan", "designer")
    group = [
        dict(type="reasoning", id="r", encrypted_content="opaque"),
        dict(type="function_call", call_id="c"),
    ]
    image = [dict(type="input_image", image_url="data:image/png;base64,YQ==")]
    ret = dict(type="function_call_output", call_id="c", output=image)

    def check(items):
        _history(
            items,
            {"r": (marker, 1, list(map(digest, group)), ["c"])},
            {"c": digest(image)},
            marker,
        )

    check(group + [ret])
    check([dict(role="user", content="summary")])
    for broken in (
        group,
        [ret],
        group + [dict(ret, output=[])],
        group + [ret] + group + [ret],
    ):
        with pytest.raises(ValueError):
            check(broken)


def test_native_filter_rollbacks_and_summary(tmp_path):
    from omegaconf import OmegaConf
    from scenesmith.agent_utils.intra_turn_image_filter import IntraTurnImageFilter
    from scenesmith.scene_expert.astra.provider import filter_history, Direct

    runtime = Runtime(Ledger(tmp_path / "ledger", limits()), "mock", "H")
    cfg = OmegaConf.create(
        {
            "session_memory": {
                "intra_turn_observation_stripping": {
                    "enabled": True,
                    "keep_last_n_observations": 1,
                }
            }
        }
    )

    def image(i):
        return dict(
            type="function_call_output",
            call_id=i,
            output=[dict(type="input_image", image_url="data:image/png;base64,YQ==")],
        )

    a, b = image("a"), image("b")
    runtime.results = {item["call_id"]: digest(item["output"]) for item in (a, b)}

    def filtered(items):
        data = SimpleNamespace(
            model_data=SimpleNamespace(input=items, instructions="same")
        )
        return filter_history(runtime, IntraTurnImageFilter(cfg=cfg), data).input

    assert filtered([a, b])[0]["output"][0]["type"] == "input_text"
    assert filtered([a]) == [a]
    with pytest.raises(ValueError):
        filtered([dict(a, output=[])])

    def wire(req):
        body = parse(req.content)
        assert (
            body["model"] == MODEL
            and body["input"] == "public"
            and "previous_response_id" not in body
        )
        return httpx.Response(200, json=response(9))

    async def send():
        with runtime.bind("fake", httpx.MockTransport(wire)):
            await Direct(runtime, "furniture").summary(
                input="public", instructions="summarize"
            )
            assert runtime.ledger.report()["sdk"] == 1
            await runtime.aio.close()

    asyncio.run(send())


def test_cross_turn_vision_receipts_are_scoped_to_the_session_read(
    tmp_path, monkeypatch
):
    import tempfile

    from omegaconf import OmegaConf

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    runtime = Runtime(Ledger(tmp_path / "ledger", limits()), "mock", "H")
    cfg = OmegaConf.create(
        {
            "session_memory": {
                "enabled": True,
                "keep_last_n_turns": 1,
                "enable_summarization": False,
                "summarization_thinking": "none",
                "summarization_model": MODEL,
                "intra_turn_observation_stripping": {
                    "enabled": True,
                    "keep_last_n_observations": 1,
                },
            },
        }
    )
    text = {"type": "input_text", "text": "scene observed"}
    image = {"type": "input_image", "image_url": "data:image/png;base64,YQ=="}
    stripped = {"type": "input_text", "text": "[image removed]"}
    first = {
        "type": "function_call_output",
        "call_id": "a",
        "output": [image, image, text],
    }
    recent = dict(first, call_id="b")
    runtime.results = {cid: digest(first["output"]) for cid in ("a", "b")}

    async def run():
        with runtime.bind("fake", httpx.MockTransport(lambda _: pytest.fail("HTTP"))):
            agent = agent_class(SimpleNamespace)(
                cfg=cfg,
                agent_type=SimpleNamespace(value="furniture"),
                logger=SimpleNamespace(output_dir=tmp_path),
                _stage_execution_attempt=1,
            )
            agent.designer_session, agent.critic_session = agent._create_sessions()
            session = agent.critic_session
            config = agent._create_run_config(role="critic", event="request_critique")

            def filtered(items):
                data = SimpleNamespace(input=items, instructions="unchanged")
                return config.call_model_input_filter(
                    SimpleNamespace(model_data=data)
                ).input

            turn = {"role": "user", "content": "look"}
            await session.add_items([turn, first])
            assert filtered(await session.get_items())[1] == first
            await session.add_items([turn, recent])
            history = await session.get_items()
            assert filtered(history) == [
                turn,
                dict(first, output=[stripped, stripped, text]),
                turn,
                recent,
            ]
            assert runtime.filtered["a"] == digest(history[1]["output"])
            assert runtime.results["a"] == digest(first["output"])
            for bad in (
                [turn, first, turn, recent],
                [turn, dict(history[1], output=[stripped, text]), turn, recent],
                [turn, history[1], turn, dict(history[1], call_id="b")],
            ):
                with pytest.raises(ValueError, match="changed pre-filter return"):
                    filtered(bad)
            await session.pop_item()
            await session.pop_item()
            assert filtered(await session.get_items())[1] == first
            with pytest.raises(ValueError, match="changed pre-filter return"):
                filtered(history)
            await session.clear_session()
            forged = dict(image, image_url="data:image/png;base64,Yg==")
            await session.add_items(
                [turn, dict(first, output=[forged, image, text]), turn]
            )
            with pytest.raises(ValueError, match="changed stored return"):
                await session.get_items()
            await runtime.aio.close()

    asyncio.run(run())


def test_version_change_and_full_reservation(tmp_path):
    n = []

    def wire(req):
        n.append(1)
        return httpx.Response(
            200, json=dict(response(len(n)), model="model" + str(len(n)))
        )

    with Runtime(Ledger(tmp_path / "x", limits()), "r", "X").bind(
        "fake", httpx.MockTransport(wire)
    ) as rt:
        client = client_for("compiler", None)
        client.create(messages=[dict(role="user", content="one")])
        with pytest.raises(Exception):
            client.create(messages=[dict(role="user", content="two")])
        assert not rt.ledger.report()["clean"] and len(n) == 2
        asyncio.run(rt.aio.close())
    with Runtime(Ledger(tmp_path / "y", dict(limits(), cost=3)), "r", "X").bind(
        "fake", httpx.MockTransport(wire)
    ) as rt:
        with pytest.raises(Exception):
            client_for("compiler", None).create(
                messages=[dict(role="user", content="over")]
            )
        assert rt.ledger.report()["sent"] == 0 and len(n) == 2
        asyncio.run(rt.aio.close())
