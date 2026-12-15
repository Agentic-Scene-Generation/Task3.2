"""Frozen Worker inputs through the real application Runner to an in-memory peer."""

import asyncio
import json
import os
import runpy
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from scenesmith.scene_expert import routing_dispatch as rd
from scenesmith.scene_expert.prospective_sources import verified_bytes
from scenesmith.scene_expert.qwen4.contract import ALIAS, sha
from scenesmith.scene_expert.qwen4.designer_session import ACTIVE, FeedbackError
from scenesmith.scene_expert.qwen4.history_probe import INSTRUCTIONS
from scenesmith.scene_expert.qwen4.designer_intent import IntentError
from scenesmith.scene_expert.qwen4.visit import verify_dispatches
from scenesmith.scene_expert.slow_memory import repair_policy as policy
from scenesmith.scene_expert.slow_memory.repair_wire import read_call


@pytest.mark.skipif(not os.getenv("A_WORKER"), reason="needs pinned CCI controls")
def test_routed_designer(tmp_path, monkeypatch):
    from agents.exceptions import UserError
    from agents import SQLiteSession, Agent, FunctionTool, ModelSettings, RunConfig
    from agents.models.openai_provider import OpenAIProvider
    from openai import AsyncOpenAI, APIConnectionError
    from scenesmith.agent_utils.base_stateful_agent import _invoke_routed_agent
    from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
    from scenesmith.utils.openai import ReasoningPersistenceAsyncOpenAIClient

    geo = json.loads(
        verified_bytes(
            Path(os.environ["A_PI_ROOT"]) / "src/tmp/pi_public_3MusVZ1C/result.json",
            "8b8c780577aeca78b5a749b50e828cb87a871c90281da954043a8b61e9ecee21",
        )
    )
    worker = Path(os.environ["A_WORKER"])
    old = json.loads(
        verified_bytes(
            worker / "sdk.json",
            "fad68e244696232a11b1aee0a2dd5c898349e754eb8b034e0d62aa254652bf4a",
        )
    )["routes"]

    def packet(mode, i, kind):
        return verified_bytes(
            worker / f"private/{mode}{i}.{kind}.bin",
            old[mode][i]["response" if kind == "response" else "raw"],
        )

    replies = [packet("agents", i, "response") for i in range(2)]
    before = [packet("agents", i, "request") for i in range(2)]
    expected = [packet("chat", i, "request") for i in range(2)]
    assert before[0] == expected[0] and before[1] != expected[1]
    stripped = json.loads(expected[1])
    assert stripped["messages"][-2].pop("reasoning_content") == "AUDIT"
    assert (
        json.dumps(stripped, ensure_ascii=False, separators=(",", ":")).encode()
        == before[1]
    )
    hist, prompt, urls = runpy.run_path(
        str(Path(__file__).with_name("test_q4_history_probe.py"))
    )["inputs"]()
    content = [dict(type="input_text", text=prompt)] + [
        dict(type="input_image", image_url=u, detail="auto") for u in urls
    ]
    inputs = [*hist, dict(role="user", content=content)]
    case = "control"
    assigned = dict(
        schema=policy.SCHEMA,
        condition="base",
        base_model=ALIAS,
        base_sha256="a" * 64,
        processor_sha256="b" * 64,
        fast_sha256="c" * 64,
    )
    launch = dict(
        schema_version="scenersi.qwen4.inference.v1",
        plan_sha256="a" * 64,
        arm="base",
        job_uid="offline",
        worker_uid="offline",
        endpoint="http://offline.invalid/v1",
        repair_policy=assigned,
        q4_visit={},
        dispatch_capture=dict(
            schema_version=rd.CAPTURE_SCHEMA, cases_by_scene={"scene_000": case}
        ),
        target=dict(case_id=case),
    )
    for key in ("SCENEEXPERT_ROUTING_CAPTURE_ROOT", "SCENEEXPERT_NATURAL_VISIT_ROOT"):
        monkeypatch.setenv(key, str(tmp_path))
    (tmp_path / "policy_run_receipt.json").write_text(json.dumps(launch))
    owner = SimpleNamespace(
        agent_type=SimpleNamespace(value="furniture"),
        logger=SimpleNamespace(output_dir=tmp_path / "scene_000"),
    )
    report = {}
    app = tmp_path / "application_dispatch" / case

    async def exercise(mode):
        calls = []
        sent = []
        dispatches = []

        async def callback(ctx, arguments):
            assert arguments == json.dumps(geo["ordered_move_args"])
            if mode == "batch" and ctx.tool_call_id == "audit_move":
                await asyncio.sleep(0.05)
            if mode == "missing":
                return None
            calls.append(ctx.tool_call_id)
            return "synthetic result"

        async def handle(request):
            i = len(sent)
            rid = request.extensions[rd.CAPTURE_SCHEMA][1]
            d = json.loads((app / f"{rid}.dispatch.json").read_bytes())
            assert d["designer_binding"]["turn"] == i
            dispatches.append(d)
            sent.append(sha(request.content))
            if mode == "cancel":
                raise asyncio.CancelledError
            raw = replies[min(i, 1)]
            if mode == "triple" and i == 1:
                raw = (
                    replies[0]
                    .replace(b"audit_move", b"next_move")
                    .replace(b"AUDIT", b"SECOND")
                    .replace(b"fixture-0", b"fixture-mid")
                )
            if mode == "batch" and not i:
                obj = json.loads(raw)
                batch = obj["choices"][0]["message"]["tool_calls"]
                batch.append(dict(batch[0], id="second"))
                raw = json.dumps(obj).encode()
            if mode == "repeat" and i == 1:
                raw = replies[0]
            if mode == "nomarker" and not i:
                obj = json.loads(raw)
                del obj["choices"][0]["message"]["reasoning_content"]
                raw = json.dumps(obj).encode()
            if mode == "reuse":
                raw = raw.replace(
                    b"audit_move",
                    next(
                        e["call_id"] for e in hist if e.get("type") == "function_call"
                    ).encode(),
                )
            return httpx.Response(
                200, content=raw, headers={"content-type": "application/json"}
            )

        hooks = rd.async_dispatch_hooks()

        async def corrupt(request):
            if sent and mode in {"image", "args", "tools", "reasoning", "reorder"}:
                body = json.loads(request.content)
                if mode == "image":
                    parts = body["messages"][-3]["content"]
                    parts[1], parts[2] = parts[2], parts[1]
                elif mode == "reasoning":
                    body["messages"][-2]["reasoning_content"] = "changed"
                elif mode == "reorder":
                    fn = body["tools"][0]["function"]
                    fn["parameters"]["properties"] = dict(
                        reversed(list(fn["parameters"]["properties"].items()))
                    )
                elif mode == "args":
                    body["messages"][-2]["tool_calls"][0]["function"][
                        "arguments"
                    ] += " "
                else:
                    body["tools"][0]["function"]["description"] += " "
                request._content = json.dumps(body).encode()
            if sent and mode == "corrupt":
                request._content = request.content.replace(
                    b"synthetic result", b"different result"
                )

        hooks["request"].insert(0, corrupt)
        f = geo["move_schema"]["function"]
        tool = FunctionTool(
            name=f["name"],
            description=f["description"],
            params_json_schema=deepcopy(f["parameters"]),
            strict_json_schema=f["strict"],
            on_invoke_tool=callback,
        )
        async with AsyncOpenAI(
            api_key="local",
            base_url=launch["endpoint"],
            max_retries=0,
            http_client=httpx.AsyncClient(
                event_hooks=hooks,
                trust_env=False,
                transport=httpx.MockTransport(handle),
            ),
        ) as client:
            wrapped = ReasoningPersistenceAsyncOpenAIClient(client=client)
            config = RunConfig(
                model_provider=OpenAIProvider(
                    openai_client=wrapped, use_responses=False
                ),
                tracing_disabled=True,
            )
            agent = Agent(
                name="Designer",
                instructions=INSTRUCTIONS,
                model=ALIAS,
                tools=[tool],
                model_settings=ModelSettings(
                    extra_body=chat_template_kwargs_from_effort("low", ALIAS)
                ),
            )
            session = None
            if mode == "session":
                session = SQLiteSession("private", db_path=tmp_path / "session.db")
                await session.add_items(deepcopy(hist))
            if mode == "dynamic":
                from dataclasses import replace

                agent.tools.append(
                    replace(
                        tool,
                        name="second_tool",
                        is_enabled=lambda ctx, agent: bool(calls),
                    )
                )

            async def invoke():
                return await _invoke_routed_agent(
                    owner,
                    role="designer",
                    # Frozen wire control has no native scene or renderer.
                    event="request_initial_design",
                    run_config=config,
                    starting_agent=agent,
                    input=deepcopy(inputs if session is None else inputs[-1:]),
                    session=session,
                    max_turns=4,
                )

            if mode in {
                "cancel",
                "reuse",
                "corrupt",
                "missing",
                "args",
                "image",
                "tools",
                "repeat",
                "reasoning",
                "reorder",
            }:
                with pytest.raises(
                    asyncio.CancelledError
                    if mode == "cancel"
                    else (FeedbackError, APIConnectionError, UserError)
                ) as err:
                    await invoke()
                if isinstance(err.value, (APIConnectionError, UserError)):
                    assert isinstance(err.value.__cause__, (FeedbackError, IntentError))
                assert len(sent) == 1 + int(mode == "repeat") and len(calls) == int(
                    mode not in {"cancel", "reuse", "missing"}
                )
                cause = err.value.__cause__ or err.value
                failure = type(cause).__name__

            else:
                result, did = await invoke()
                failure = None
                assert result.final_output == "Done."
                if mode == "triple":
                    assert [
                        len(d["designer_binding"]["projected"]) for d in dispatches
                    ] == [0, 1, 2]
                if mode == "nomarker":
                    assert all(
                        not d["designer_binding"]["projected"] for d in dispatches
                    )
                assert calls == (
                    ["audit_move", "next_move"]
                    if mode == "triple"
                    else ["second", "audit_move"] if mode == "batch" else ["audit_move"]
                )
                assert sent[0] == sha(before[0])
                if mode == "dynamic":
                    assert (
                        dispatches[0]["designer_intent"]["tools_sha256"]
                        != dispatches[1]["designer_intent"]["tools_sha256"]
                    )
                if mode in ("baseline", "concurrent", "session"):
                    assert sent == [sha(raw) for raw in expected]
                rows = [
                    read_call(
                        tmp_path,
                        d,
                        json.loads(
                            (app / f"{d['request_id']}.response.json").read_bytes()
                        ),
                        audit_attempts=True,
                        q4_initial=True,
                    )
                    for d in dispatches
                ]
                outputs = {(did, cid): "synthetic result" for cid in calls}
                verify_dispatches(tmp_path, rows, dispatches, outputs, launch)
                with pytest.raises(ValueError):
                    verify_dispatches(tmp_path, rows, dispatches, {}, launch)
                broken = deepcopy(dispatches)
                broken[1]["designer_binding"]["previous_response_sha256"] = "0" * 64
                with pytest.raises(FeedbackError):
                    verify_dispatches(tmp_path, rows, broken, outputs, launch)
            assert ACTIVE.get() is None
            report[mode] = dict(
                failure=failure,
                sent=sent,
                callbacks=len(calls),
                decision=dispatches[0]["decision_id"],
                projected=[d["designer_binding"]["projected"] for d in dispatches],
            )

    async def check():
        await exercise("baseline")
        await asyncio.gather(exercise("concurrent"), exercise("cancel"))
        await exercise("reuse")
        for mode in (
            "corrupt",
            "args",
            "tools",
            "image",
            "missing",
            "repeat",
            "batch",
            "nomarker",
            "session",
            "dynamic",
            "triple",
            "reasoning",
            "reorder",
        ):
            await exercise(mode)

    asyncio.run(check())
    assert len(set(r["decision"] for r in report.values())) == len(report)
    if root := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        with (Path(root) / "runner.json").open("x") as out:
            json.dump(
                dict(
                    simulation=True,
                    history=len(hist),
                    images=len(urls),
                    before=[sha(b) for b in before],
                    reference=[sha(b) for b in expected],
                    controls=report,
                ),
                out,
                indent=2,
            )


def test_historical_batches_close_before_a_new_decision():
    from scenesmith.scene_expert.qwen4.designer_session import DesignerSession

    call = dict(type="function_call", name="observe_scene", call_id="a", arguments="{}")
    end = dict(type="function_call_output", call_id="a", output="ok")
    prompt = dict(role="user", content="next")
    other = dict(call, call_id="b")
    done = dict(end, call_id="b")
    for events in (
        [end],
        [call],
        [call, call, end, end],
        [call, other, done, end],
        [call, end, call, end],
        [call, dict(end, output="")],
        [dict(call, arguments='{"x":1,"x":2}'), end],
    ):
        with pytest.raises(FeedbackError):
            DesignerSession("decision", "test").start([*events, prompt])
    guard = DesignerSession("decision", "test")
    guard.start([call, other, end, done, prompt])
    assert guard.seen == {"a", "b"}
