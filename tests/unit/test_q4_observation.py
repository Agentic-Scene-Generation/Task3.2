"""Native Q4 history with renderer fixtures and offline Chat responses only."""

from __future__ import annotations
import asyncio
import base64
import json
import os
import runpy
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import pytest
from scenesmith.scene_expert.qwen4 import observation as v
from scenesmith.scene_expert.qwen4.contract import ALIAS, sha
from scenesmith.scene_expert.qwen4.designer_feedback import FeedbackError
from scenesmith.scene_expert import routing_dispatch as rd
from scenesmith.scene_expert.slow_memory import repair_policy as policy


@pytest.mark.skipif(not os.getenv("A_WORKER"), reason="pinned CPU fixture")
@pytest.mark.parametrize("reasoning", [True, False])
def test_continuous(tmp_path, monkeypatch, reasoning):
    from agents import Agent, ModelSettings, RunConfig, SQLiteSession
    from agents.models.openai_provider import OpenAIProvider
    from openai import AsyncOpenAI
    import httpx
    from scenesmith.agent_utils.base_stateful_agent import _invoke_routed_agent
    from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
    from scenesmith.utils.openai import ReasoningPersistenceAsyncOpenAIClient
    from scenesmith.furniture_agents.tools.vision_tools import VisionTools
    from scenesmith.agent_utils.turn_trimming_session import TurnTrimmingSession
    from scenesmith.agent_utils.intra_turn_image_filter import IntraTurnImageFilter
    from scenesmith.agent_utils.stage_working_memory import _extract_agent_result_trace
    from omegaconf import OmegaConf

    tmp_path = Path(os.getenv("SCENERSI_Q4_TEST_EVIDENCE", tmp_path)) / (
        "vision_" + str(int(reasoning))
    )
    tmp_path.mkdir()
    _, _, urls = runpy.run_path(
        str(Path(__file__).with_name("test_q4_history_probe.py"))
    )["inputs"]()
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
    app = tmp_path / "application_dispatch" / case

    cfg = OmegaConf.load("configurations/furniture_agent/base_furniture_agent.yaml")
    cfg.session_memory.summarization_model = ALIAS
    assert (
        cfg.session_memory.keep_last_n_turns == 1
        and not cfg.session_memory.enable_summarization
    )
    scene = SimpleNamespace(
        objects={}, room_geometry=None, content_hash=lambda: "offline-room"
    )
    owner.scene = scene
    directory = tmp_path / "render"
    directory.mkdir()
    for name, url in zip(v.VIEWS, urls, strict=True):
        (directory / f"{name}.png").write_bytes(base64.b64decode(url.split(",", 1)[1]))

    def render(*args, **kwargs):
        return directory

    observe = VisionTools(
        scene, SimpleNamespace(render_scene=render), None, None
    ).tools["observe_scene"]
    session = TurnTrimmingSession(
        SQLiteSession("private", db_path=tmp_path / "session.db"),
        cfg,
        stage="furniture",
        scene_path=tmp_path,
    )
    packets = []
    traces = []

    async def handle(request):
        i = len(packets)
        rid = request.extensions[rd.CAPTURE_SCHEMA][1]
        packets.append(rid)
        msg = dict(role="assistant", content="Done.")
        if reasoning:
            msg["reasoning_content"] = f"step-{i}"
        if i in (0, 2):
            msg.update(
                content=None,
                tool_calls=[
                    dict(
                        type="function",
                        id=f"observe_{i}",
                        function=dict(name="observe_scene", arguments="{}"),
                    )
                ],
            )
        return httpx.Response(
            200,
            json=dict(
                id=f"reply-{i}",
                created=1,
                object="chat.completion",
                model=ALIAS,
                choices=[
                    dict(
                        index=0,
                        message=msg,
                        finish_reason="tool_calls" if i in (0, 2) else "stop",
                    )
                ],
            ),
        )

    async def flow():
        async with AsyncOpenAI(
            api_key="offline",
            base_url=launch["endpoint"],
            max_retries=0,
            http_client=httpx.AsyncClient(
                event_hooks=rd.async_dispatch_hooks(),
                trust_env=False,
                transport=httpx.MockTransport(handle),
            ),
        ) as client:
            config = RunConfig(
                model_provider=OpenAIProvider(
                    openai_client=ReasoningPersistenceAsyncOpenAIClient(client=client),
                    use_responses=False,
                ),
                tracing_disabled=True,
                call_model_input_filter=IntraTurnImageFilter(cfg=cfg),
            )
            agent = Agent(
                name="Designer",
                instructions="Furniture Designer",
                model=ALIAS,
                tools=[observe],
                model_settings=ModelSettings(
                    extra_body=chat_template_kwargs_from_effort("low", ALIAS)
                ),
            )
            for step, prompt in enumerate(
                ["Inspect the scene.", "Inspect again.", "Confirm."]
            ):
                event = (
                    "request_initial_design" if not step else "request_design_change"
                )
                result, did = await _invoke_routed_agent(
                    owner,
                    role="designer",
                    event=event,
                    run_config=config,
                    starting_agent=agent,
                    input=prompt,
                    session=session,
                    max_turns=3,
                )
                assert result.final_output == "Done."
                trace = _extract_agent_result_trace(result, result.final_output)
                traces.append((did, event, trace["tool_results"]))
            events = await session.get_items()
            outputs = [
                e["output"] for e in events if e.get("type") == "function_call_output"
            ]
            assert [p["text"] for p in outputs[0][:2]] == ["[image removed]"] * 2
            assert [p["text"] for p in outputs[1][:2]] == ["[image removed]"] * 2
            native = await session.wrapped_session.get_items()
            assert [
                [p["image_url"] for p in e["output"][:2]]
                for e in native
                if e.get("type") == "function_call_output"
            ] == [urls, urls]
            # Raw SQLite is checked before any fourth request can leave.
            original = session.wrapped_session.get_items
            for fault in (["marker"] if reasoning else []) + [
                "result",
                "call_id",
                "image",
                "missing_view",
                "duplicate_view",
            ]:
                damaged = deepcopy(native)
                e = next(e for e in damaged if e.get("type") == "function_call_output")
                if fault == "marker":
                    next(it for it in damaged if it.get("type") == "reasoning")[
                        "summary"
                    ][0]["text"] = "foreign"
                if fault == "result":
                    e["output"][-1]["text"] = "changed"
                if fault == "call_id":
                    e["call_id"] = "foreign"
                if fault == "image":
                    e["output"][0], e["output"][1] = e["output"][1], e["output"][0]
                if fault == "missing_view":
                    e["output"].pop(0)
                if fault == "duplicate_view":
                    e["output"][0] = e["output"][1]

                async def corrupted():
                    return damaged

                monkeypatch.setattr(session.wrapped_session, "get_items", corrupted)
                with pytest.raises(FeedbackError):
                    await _invoke_routed_agent(
                        owner,
                        role="designer",
                        event="request_design_change",
                        run_config=config,
                        starting_agent=agent,
                        input="Confirm.",
                        session=session,
                        max_turns=3,
                    )
                assert len(packets) == 5
            monkeypatch.setattr(session.wrapped_session, "get_items", original)
            from scenesmith.scene_expert.qwen4.designer_session import DesignerSession

            changed = DesignerSession("different", "Furniture Designer")
            scene.content_hash = lambda: "changed-room"
            changed.resume(session, scene)
            assert changed.stale and not changed.live and not changed.urls
            changed.state = "sent"
            changed.rid = "ab"
            changed.enabled = {"move_furniture_tool"}
            edit = dict(
                type="function",
                id="bad_move",
                function=dict(name="move_furniture_tool", arguments="{}"),
            )
            with pytest.raises(FeedbackError):
                changed.receive(
                    "ab",
                    json.dumps(
                        dict(
                            choices=[
                                dict(
                                    finish_reason="tool_calls",
                                    message=dict(role="assistant", tool_calls=[edit]),
                                )
                            ]
                        )
                    ).encode(),
                )

    asyncio.run(flow())
    assert len(packets) == 5
    views = v.media(urls)
    rows = []
    for i, rid in enumerate(packets):
        dispatch = json.loads((app / f"{rid}.dispatch.json").read_bytes())
        raw = (tmp_path / dispatch["request_body"]["path"]).read_bytes()
        assert sha(raw) == dispatch["request_sha256"]
        messages = json.loads(raw)["messages"]
        ctx = dispatch["designer_context"]
        assert [
            m["reasoning_content"] for m in messages if "reasoning_content" in m
        ] == ([f"step-{j}" for j in range(i)] if reasoning else [])
        if i:
            slot = ctx["slot"]
            assert ctx["observation"]["views"] == views
            assert messages[slot] == v.carrier(urls)
            assert (
                messages[slot - 1]["tool_call_id"]
                == ctx["observation"]["call_id"]
                == ("observe_0" if i < 3 else "observe_2")
            )
        assert raw.count(b"data:image/") == 2 * bool(i)
        rows.append(
            dict(
                request_id=rid,
                sha=sha(raw),
                slot=ctx["slot"],
                turn=dispatch["designer_binding"]["turn"],
            )
        )
    (tmp_path / "packets.json").write_text(json.dumps(rows))
    assert [len(items) for _, _, items in traces] == [1, 1, 0]
    from scenesmith.scene_expert.slow_memory.repair_wire import (
        read_call,
        native_tool_results,
    )
    from scenesmith.scene_expert.qwen4.visit import verify_dispatches

    sealed = {}
    for did, event, items in traces:
        rel = f"scene_000/llm_payloads/{did}.json"
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(
            json.dumps(
                dict(
                    stage="furniture",
                    agent_role="designer",
                    event=event,
                    decision_id=did,
                    agent_trace=dict(tool_results=items),
                )
            )
        )
        sealed[rel] = sha(path.read_bytes())
    (tmp_path / "policy_exit.json").write_text(
        json.dumps(dict(application_artifact_sha256={case: sealed}))
    )
    ds = [json.loads((app / f"{rid}.dispatch.json").read_bytes()) for rid in packets]
    calls = [
        read_call(
            tmp_path,
            d,
            json.loads((app / f"{rid}.response.json").read_bytes()),
            audit_attempts=True,
            q4_initial=True,
        )
        for d, rid in zip(ds, packets, strict=True)
    ]
    assert [i for i, c in enumerate(calls) if c.get("initial_audit_only")] == [0, 1]
    returns = native_tool_results(calls, tmp_path, case, require_sdk=True)
    assert len(returns) == 2
    verify_dispatches(tmp_path, calls, ds, returns, launch)
    for field, value in (
        ("call_id", "other"),
        ("request_id", "0" * 32),
        ("views", views[::-1]),
    ):
        wrong = deepcopy(ds)
        wrong[1]["designer_context"]["observation"][field] = value
        with pytest.raises(FeedbackError):
            verify_dispatches(tmp_path, calls, wrong, returns, launch)
    with pytest.raises(FeedbackError):
        verify_dispatches(
            tmp_path, calls, ds, dict.fromkeys(returns, "wrong result"), launch
        )
    for k in (0, 1):
        changed = deepcopy(traces[k][2][0]["output"])
        changed[0], changed[1] = changed[1], changed[0]
        with pytest.raises(FeedbackError):
            v.sdk_confirmation(
                changed, ds[1 + k * 2]["designer_context"]["observation"]
            )


@pytest.mark.skipif(not os.getenv("A_VISION_RUN"), reason="needs native dispatches")
def test_encoded_observations():
    """Render the exact dispatched chat on CPU and independently reverse its image order."""
    mod = runpy.run_path(str(Path(__file__).with_name("test_q4_encoding.py")))
    encoder = mod["TwoViewEncoder"](
        Path(os.environ["Q4_PROCESSOR_ROOT"]) / "q4_processor/tokenizer-compat",
        mod["ROOT"],
        mod["BUNDLE_SHA"],
    )
    root = Path(os.environ["A_VISION_RUN"])
    records = []
    expected = None
    for prefix in ("vision_1", "vision_0"):
        run = root / prefix
        receipts = json.loads((run / "packets.json").read_bytes())
        assert len(receipts) == 5
        for packet in receipts[1:]:
            source = run / "repair_wire/control" / packet["request_id"]
            raw = source.with_suffix(".request.json").read_bytes()
            assert sha(raw) == packet["sha"]
            req = json.loads(raw)
            reply = json.loads(source.with_suffix(".response.json").read_bytes())[
                "choices"
            ][0]["message"]
            row = dict(
                prompt=req["messages"],
                tools=req["tools"],
                assistant=reply,
                images=mod["_images"](req["messages"]),
                chat_template_kwargs=req["chat_template_kwargs"],
            )
            check = mod["_measure"](encoder, row)
            check.pop("answer")
            assert (
                len(check["ranges"]) == 2
                and check["ranges"][0][1] < check["ranges"][1][0] < check["prefix"]
            )
            if expected is None:
                expected = check["pixels"]
            assert expected == check["pixels"] and expected[0] != expected[1]
            reverse = deepcopy(row)
            reverse["prompt"][packet["slot"]]["content"].reverse()
            with pytest.raises(ValueError):
                mod["_measure"](encoder, reverse)
            reverse["images"] = mod["_images"](reverse["prompt"])
            other = mod["_measure"](encoder, reverse)
            assert (
                other["pixels"] == expected[::-1] and other["ranges"] == check["ranges"]
            )
            records.append(
                dict(
                    mode=prefix,
                    packet=packet,
                    encoded=check,
                    reversed_pixels=other["pixels"],
                )
            )
    (root / "vision_encoding.json").write_text(
        json.dumps(dict(training=False, checks=records))
    )
