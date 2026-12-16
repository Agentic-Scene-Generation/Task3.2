"""Targeted tests for post-370 structured long-history, view-order and fault guards.

Offline CPU verification only; live service acceptance still requires 370 first.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import inspect
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from agents import FunctionTool
import httpx
from PIL import Image
import pytest

from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
from scenesmith.scene_expert.qwen4 import contract as q
from scenesmith.scene_expert.qwen4.history_probe import INSTRUCTIONS, _messages
from scenesmith.scene_expert.qwen4.long_probe import (
    CALIBRATION_370_PLAN_SHA,
    DesignerRunnerBridge,
    PROBE_SCOPES,
    ProbeFault,
    _encode_two_view_metrics,
    _template_messages,
    admit_probe,
    freeze_probe_plan,
    run_structured_history_decision,
    run_view_order_probe,
    seal_probe_inventory,
    verify_probe_task,
    _live_readonly_tools,
)
from scenesmith.scene_expert.qwen4.mock import mock_gateway
from scenesmith.scene_expert.qwen4.service import record
from scenesmith.scene_expert.routing_dispatch import CAPTURE_SCHEMA


def _png_data_url(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _prefix_events() -> list[dict]:
    events: list[dict] = [{"role": "user", "content": "Inspect initial room state."}]
    for i in range(3):
        events.extend(
            [
                {
                    "type": "function_call",
                    "name": f"prior_step_{i}",
                    "id": f"item_{i}",
                    "arguments": json.dumps({"step": i}),
                    "call_id": f"hist_call_{i}",
                },
                {
                    "type": "function_call_output",
                    "call_id": f"hist_call_{i}",
                    "output": f"Completed step {i}",
                },
            ]
        )
    return events


def _move_schema() -> dict:
    return {
        "name": "move_furniture_tool",
        "description": "Move one furniture object.",
        "parameters": {
            "type": "object",
            "properties": {
                "object_id": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
            },
            "required": ["object_id", "x", "y"],
            "additionalProperties": False,
        },
        "strict": True,
    }


def _inspect_schema() -> dict:
    return {
        "name": "inspect_clearance_tool",
        "description": "Read clearance around moved object.",
        "parameters": {
            "type": "object",
            "properties": {"object_id": {"type": "string"}},
            "required": ["object_id"],
            "additionalProperties": False,
        },
        "strict": True,
    }


class TestTemplateArguments(unittest.TestCase):
    def test_ordered_projection_preserves_wire_and_detaches_mapped_arguments(self) -> None:
        raw = ' { "z" : [{"second":2,"first":1}], "a":3 } '
        messages = [
            {"role": "user", "content": raw},
            {"role": "assistant", "tool_calls": [
                {"function": {"arguments": raw}},
                {"function": {"arguments": {"b": [1], "a": 2}}},
            ]},
        ]
        original = json.dumps(messages)
        projected = _template_messages(messages)
        first, second = [call["function"]["arguments"] for call in projected[1]["tool_calls"]]
        self.assertEqual(list(first), ["z", "a"])
        self.assertEqual(list(first["z"][0]), ["second", "first"])
        self.assertEqual(list(second), ["b", "a"])
        self.assertEqual(projected[0]["content"], raw)
        second["b"].append(2)
        self.assertEqual(json.dumps(messages), original)

    def test_invalid_arguments_stop_before_either_encoder(self) -> None:
        for raw in (
            '{"x":1,"x":2}', '{"items":[{"x":1,"x":2}]}', '[]', 'null',
            '{"a":[NaN]}', '{"a":{"b":1e400}}', {"nested": [float("-inf")]},
        ):
            with self.subTest(raw=raw):
                messages = [
                    {"role": "user", "content": "observe"},
                    {"role": "assistant", "tool_calls": [
                        {"function": {"arguments": "{}"}}, {"function": {"arguments": raw}},
                    ]},
                ]
                with self.assertRaises(ProbeFault) as caught:
                    _encode_two_view_metrics(Path("unused"), messages, [], [], {})
                self.assertEqual((caught.exception.category, caught.exception.position), ("encoding", 1))
                self.assertIn("tool_calls[1].function.arguments", caught.exception.reason)


class TestLongProbeGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.events = _prefix_events()
        self.prompt = "Adjust the chair in front of the desk without blocking clearance."
        self.urls = [_png_data_url((24, 48, 96)), _png_data_url((180, 90, 45))]
        self.move_args = json.dumps(
            {"object_id": "chair_0", "x": 1.25, "y": 0.85}, separators=(",", ":")
        )
        self.inspect_args = json.dumps(
            {"object_id": "chair_0"}, separators=(",", ":")
        )

    async def _execute_case(self, tag: str, *, turns: int = 2) -> dict:
        move_spec = _move_schema()
        inspect_spec = _inspect_schema()
        invoked: list[str] = []

        async def invoke_move(_ctx, raw_args: str):
            self.assertEqual(raw_args, self.move_args)
            invoked.append("move")
            if tag == "absent_receipt":
                return (None, "moved_ok")
            if tag == "result":
                return ("moved_ok", "tampered_sdk_return")
            return "moved_ok"

        async def invoke_inspect(_ctx, raw_args: str):
            self.assertEqual(raw_args, self.inspect_args)
            invoked.append("inspect")
            return "clearance_ok"

        move_tool = FunctionTool(
            name=move_spec["name"],
            description=move_spec["description"],
            params_json_schema=copy.deepcopy(move_spec["parameters"]),
            strict_json_schema=move_spec["strict"],
            on_invoke_tool=invoke_move,
        )
        inspect_tool = FunctionTool(
            name=inspect_spec["name"],
            description=inspect_spec["description"],
            params_json_schema=copy.deepcopy(inspect_spec["parameters"]),
            strict_json_schema=inspect_spec["strict"],
            on_invoke_tool=invoke_inspect,
        )

        def resolver(turn_idx: int) -> list[FunctionTool]:
            if turns == 3 and turn_idx == 1:
                return [inspect_tool]
            return [move_tool]

        replies: list[dict] = []
        for idx in range(turns - 1):
            is_second_tool = turns == 3 and idx == 1
            cid = f"new_call_{idx}"
            if tag.startswith("reuse"):
                cid = f"hist_call_{int(tag[-1])}"
            msg: dict = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": cid,
                        "function": {
                            "name": (
                                inspect_spec["name"]
                                if is_second_tool
                                else move_spec["name"]
                            ),
                            "arguments": (
                                self.inspect_args
                                if is_second_tool
                                else self.move_args
                            ),
                        },
                    }
                ],
                "reasoning_content": f"REASON_{idx}",
            }
            if tag == "empty_content":
                msg["content"] = ""
            elif tag == "absent_content":
                del msg["content"]
            elif tag == "blank_content":
                msg["content"] = " "
            elif tag == "mixed_content":
                msg["content"] = "unreviewed text"
            elif tag == "array_content":
                msg["content"] = []
            elif tag == "bool_content":
                msg["content"] = False
            if tag == "no_field":
                del msg["reasoning_content"]
            replies.append(msg)
        replies.append(
            {
                "role": "assistant",
                "content": "Placement verified.",
                **(
                    {}
                    if tag == "no_field"
                    else {"reasoning_content": "FINAL_CHECK"}
                ),
            }
        )

        wire_requests: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            idx = len(wire_requests)
            wire_requests.append(request.content)
            finish = "stop" if idx == turns - 1 else "tool_calls"
            if tag == "truncated" and idx == 0:
                return httpx.Response(
                    200,
                    json={
                        "id": "resp-trunc",
                        "created": 1,
                        "object": "chat.completion",
                        "model": q.ALIAS,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "cut"},
                                "finish_reason": "length",
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": f"resp-{idx}",
                    "created": 1,
                    "object": "chat.completion",
                    "model": q.ALIAS,
                    "choices": [
                        {
                            "index": 0,
                            "message": replies[idx],
                            "finish_reason": finish,
                        }
                    ],
                },
            )

        def mutator(turn_idx: int, kwargs: dict) -> None:
            if turn_idx == 1:
                if tag == "changed":
                    kwargs["messages"][-2]["reasoning_content"] = "TAMPERED"
                elif tag == "args":
                    kwargs["messages"][-2]["tool_calls"][0]["function"][
                        "arguments"
                    ] = "{}"
                elif tag == "image":
                    kwargs["messages"][-3]["content"][1:] = kwargs["messages"][-3][
                        "content"
                    ][1:][::-1]
                elif tag == "schema":
                    defs = copy.deepcopy(kwargs["tools"])
                    props = defs[0]["function"]["parameters"]["properties"]
                    defs[0]["function"]["parameters"]["properties"] = dict(
                        reversed(props.items())
                    )
                    kwargs["tools"] = defs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan_sha = "a" * 64
            session = q.identity(uuid4().hex, plan_sha)
            try:
                with (
                    mock_gateway(root, "long_probe", session, handler) as endpoint,
                    patch.dict(
                        os.environ,
                        {
                            "SCENEEXPERT_ROUTING_CAPTURE_ROOT": str(root),
                            "OPENAI_AGENTS_DISABLE_TRACING": "1",
                        },
                    ),
                ):
                    record(
                        root / "policy_run_receipt.json",
                        {
                            "schema_version": q.SCHEMA,
                            "arm": "base",
                            "plan_sha256": plan_sha,
                            "identity": session,
                            "endpoint": endpoint,
                            "job_uid": "offline",
                            "worker_uid": "cpu",
                            "dispatch_capture": {
                                "schema_version": CAPTURE_SCHEMA,
                                "cases_by_scene": {"scene_000": "long_probe"},
                            },
                        },
                    )
                    report = await run_structured_history_decision(
                        root,
                        endpoint,
                        case_id="long_probe",
                        instructions=INSTRUCTIONS,
                        events=self.events,
                        prompt=self.prompt,
                        urls=self.urls,
                        tool_resolver=resolver,
                        max_turns=turns,
                        reserve_tokens=(
                            31000 if tag == "budget_exceeded" else 2048
                        ),
                        wire_mutator=mutator,
                    )
                    inv = seal_probe_inventory(
                        root, "long_probe", session, offline=True
                    )
                    return {
                        "ok": True,
                        "report": report,
                        "inventory_requests": inv["requests"],
                        "wire_requests": wire_requests,
                        "invoked": invoked,
                    }
            except ProbeFault as fault:
                fault_json = json.loads((root / "first_fault.json").read_bytes())
                return {
                    "ok": False,
                    "fault": fault,
                    "fault_json": fault_json,
                    "wire_count": len(wire_requests),
                    "invoked": invoked,
                }

    def test_tool_only_content_serializations_and_rejections(self) -> None:
        for tag in ("kept", "empty_content", "absent_content"):
            with self.subTest(tag=tag):
                passed = asyncio.run(self._execute_case(tag, turns=2))
                self.assertTrue(passed["ok"])
                self.assertEqual(passed["inventory_requests"], 2)
                self.assertEqual(passed["invoked"], ["move"])
                self.assertEqual(passed["report"]["projected_reasoning_fields"], [0, 1])
        for tag in ("blank_content", "mixed_content", "array_content", "bool_content"):
            with self.subTest(tag=tag):
                rejected = asyncio.run(self._execute_case(tag, turns=2))
                self.assertFalse(rejected["ok"])
                self.assertEqual(rejected["wire_count"], 1)
                self.assertEqual(rejected["invoked"], [])
                self.assertEqual(
                    rejected["fault_json"]["reason"], "invalid_tool_call_turn"
                )

    def test_projection_rechecks_tool_only_content_without_mutating_reply(self) -> None:
        # Bypass reception here: a permissive projection must fail this test even
        # when the transport would have rejected the malformed reply first.
        initial = [{"role": "system", "content": "fixture"}, *_messages(self.events)]
        bridge = DesignerRunnerBridge(initial, lambda _: [])
        call = dict(id="fresh", type="function", function=dict(
            name="move_furniture_tool", arguments=self.move_args
        ))
        bridge.callback_outputs["fresh"] = "receipt"
        for content in (None, "", " ", "\t", "text", [], False, True, 0):
            with self.subTest(content=content):
                msg = dict(role="assistant", content=content,
                           reasoning_content="opaque", tool_calls=[call])
                bridge.received = [{"choices": [{"message": msg}]}]
                before = copy.deepcopy(bridge.received)
                if content in (None, ""):
                    rows, _, _ = bridge._project()
                    self.assertEqual(rows[:-2], initial)
                    self.assertEqual(rows[-2], dict(
                        role="assistant", reasoning_content="opaque", tool_calls=[call]
                    ))
                    self.assertEqual(rows[-1]["tool_call_id"], call["id"])
                else:
                    with self.assertRaisesRegex(ProbeFault, "unsupported_assistant_reply"):
                        bridge._project()
                self.assertEqual(bridge.received, before)

    def test_guard_runner_projection_dynamic_tools_and_isolation(self) -> None:
        kept = asyncio.run(self._execute_case("kept", turns=2))
        self.assertTrue(kept["ok"])
        self.assertEqual(kept["report"]["projected_reasoning_fields"], [0, 1])
        self.assertEqual(kept["inventory_requests"], 2)

        # Verify turn-2 wire payload matches explicit OpenAI Chat messages byte-for-byte.
        turn1_body = json.loads(kept["wire_requests"][1].decode("utf-8"))
        expected_msgs = [
            {"role": "system", "content": INSTRUCTIONS},
            *_messages(self.events),
            {
                "role": "user",
                "content": [{"type": "text", "text": self.prompt}]
                + [
                    {"type": "image_url", "image_url": {"url": u, "detail": "auto"}}
                    for u in self.urls
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "new_call_0",
                        "type": "function",
                        "function": {
                            "name": "move_furniture_tool",
                            "arguments": self.move_args,
                        },
                    }
                ],
                "reasoning_content": "REASON_0",
            },
            {
                "role": "tool",
                "tool_call_id": "new_call_0",
                "content": "moved_ok",
            },
        ]
        self.assertEqual(turn1_body["messages"], expected_msgs)
        self.assertEqual(
            turn1_body["chat_template_kwargs"],
            chat_template_kwargs_from_effort("low", q.ALIAS)["chat_template_kwargs"],
        )

        no_field = asyncio.run(self._execute_case("no_field", turns=2))
        self.assertTrue(no_field["ok"])
        self.assertEqual(no_field["report"]["projected_reasoning_fields"], [0, 0])
        self.assertNotIn(
            "reasoning_content",
            json.loads(no_field["wire_requests"][1].decode("utf-8"))["messages"][-2],
        )

        third = asyncio.run(self._execute_case("third", turns=3))
        self.assertTrue(third["ok"])
        self.assertEqual(third["report"]["projected_reasoning_fields"], [0, 1, 2])
        self.assertEqual(third["invoked"], ["move", "inspect"])
        t1_tools = [
            t["function"]["name"]
            for t in json.loads(third["wire_requests"][1].decode("utf-8"))["tools"]
        ]
        self.assertEqual(t1_tools, ["inspect_clearance_tool"])

        # Two turn-interleaved decisions sharing the same 1-slot gateway & capture root:
        # Decision B faults on historical ID reuse while Decision A is in its async tool
        # callback; Decision A then sends turn 2 and finishes completely unaffected.
        async def _interleaved_same_root() -> tuple[ProbeFault | None, dict]:
            move_spec = _move_schema()
            turn0_done = asyncio.Event()
            bad_done = asyncio.Event()

            async def slow_clean_move(_ctx, raw_args: str) -> str:
                self.assertEqual(raw_args, self.move_args)
                turn0_done.set()
                await bad_done.wait()
                return "clean_moved"

            async def never_called_move(_ctx, _raw_args: str) -> str:
                raise AssertionError("reused ID callback must not run")

            clean_tool = FunctionTool(
                name=move_spec["name"],
                description=move_spec["description"],
                params_json_schema=copy.deepcopy(move_spec["parameters"]),
                strict_json_schema=move_spec["strict"],
                on_invoke_tool=slow_clean_move,
            )
            bad_tool = FunctionTool(
                name=move_spec["name"],
                description=move_spec["description"],
                params_json_schema=copy.deepcopy(move_spec["parameters"]),
                strict_json_schema=move_spec["strict"],
                on_invoke_tool=never_called_move,
            )

            seq = 0

            def shared_handler(_request: httpx.Request) -> httpx.Response:
                nonlocal seq
                cur = seq
                seq += 1
                if cur == 0:
                    msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": "clean_call_0",
                                "function": {
                                    "name": move_spec["name"],
                                    "arguments": self.move_args,
                                },
                            }
                        ],
                        "reasoning_content": "CLEAN_R0",
                    }
                    fin = "tool_calls"
                elif cur == 1:
                    msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": "hist_call_1",
                                "function": {
                                    "name": move_spec["name"],
                                    "arguments": self.move_args,
                                },
                            }
                        ],
                        "reasoning_content": "BAD_REUSE",
                    }
                    fin = "tool_calls"
                else:
                    msg = {
                        "role": "assistant",
                        "content": "Clean decision done.",
                        "reasoning_content": "CLEAN_FINAL",
                    }
                    fin = "stop"
                return httpx.Response(
                    200,
                    json={
                        "id": f"shared-{cur}",
                        "created": 1,
                        "object": "chat.completion",
                        "model": q.ALIAS,
                        "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                    },
                )

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                session = q.identity(uuid4().hex, "e" * 64)
                with (
                    mock_gateway(root, "long_probe", session, shared_handler) as endpoint,
                    patch.dict(
                        os.environ,
                        {
                            "SCENEEXPERT_ROUTING_CAPTURE_ROOT": str(root),
                            "OPENAI_AGENTS_DISABLE_TRACING": "1",
                        },
                    ),
                ):
                    record(
                        root / "policy_run_receipt.json",
                        {
                            "schema_version": q.SCHEMA,
                            "arm": "base",
                            "plan_sha256": "e" * 64,
                            "identity": session,
                            "endpoint": endpoint,
                            "job_uid": "offline",
                            "worker_uid": "cpu",
                            "dispatch_capture": {
                                "schema_version": CAPTURE_SCHEMA,
                                "cases_by_scene": {"scene_000": "long_probe"},
                            },
                        },
                    )

                    async def run_bad() -> ProbeFault | None:
                        await turn0_done.wait()
                        try:
                            await run_structured_history_decision(
                                root,
                                endpoint,
                                case_id="long_probe",
                                instructions=INSTRUCTIONS,
                                events=self.events,
                                prompt=self.prompt,
                                urls=self.urls,
                                tool_resolver=lambda _t: [bad_tool],
                                max_turns=2,
                            )
                            return None
                        except ProbeFault as err:
                            return err
                        finally:
                            bad_done.set()

                    clean_task = asyncio.create_task(
                        run_structured_history_decision(
                            root,
                            endpoint,
                            case_id="long_probe",
                            instructions=INSTRUCTIONS,
                            events=self.events,
                            prompt=self.prompt,
                            urls=self.urls,
                            tool_resolver=lambda _t: [clean_tool],
                            max_turns=2,
                        )
                    )
                    bad_fault, clean_rep = await asyncio.gather(run_bad(), clean_task)
                    return bad_fault, clean_rep

        bad_fault, clean_rep = asyncio.run(_interleaved_same_root())
        self.assertIsNotNone(bad_fault)
        assert bad_fault is not None
        self.assertEqual(bad_fault.category, "reused_id")
        self.assertEqual(clean_rep["projected_reasoning_fields"], [0, 1])

    def test_mandatory_negative_controls_and_first_fault_capture(self) -> None:
        expected_categories = {
            "changed": ("echo", 1),
            "args": ("echo", 1),
            "result": ("result", 1),
            "absent_receipt": ("result", 1),
            "image": ("history", 1),
            "schema": ("schema", 1),
            "reuse0": ("reused_id", 1),
            "reuse1": ("reused_id", 1),
            "reuse2": ("reused_id", 1),
            "truncated": ("bad_response", 1),
            "budget_exceeded": ("budget_exceeded", 0),
        }
        for tag, (expected_cat, expected_wire) in expected_categories.items():
            out = asyncio.run(self._execute_case(tag, turns=2))
            self.assertFalse(out["ok"], msg=tag)
            self.assertEqual(out["fault"].category, expected_cat, msg=tag)
            self.assertEqual(out["fault_json"]["category"], expected_cat, msg=tag)
            self.assertFalse(out["fault_json"]["retry_attempted"], msg=tag)
            self.assertTrue(out["fault_json"]["denominator_preserved"], msg=tag)
            self.assertEqual(out["wire_count"], expected_wire, msg=tag)
            if tag.startswith("reuse") or tag in ("truncated", "budget_exceeded"):
                self.assertEqual(out["invoked"], [], msg=tag)

    def test_view_order_reversal_and_post_370_gate(self) -> None:
        async def _run_views(answers: tuple[str, str], target: str = "the oak desk") -> tuple[dict, bool]:
            idx = 0

            def handler(_request: httpx.Request) -> httpx.Response:
                nonlocal idx
                ans = answers[idx]
                idx += 1
                return httpx.Response(
                    200,
                    json={
                        "id": f"vo-{idx}",
                        "created": 1,
                        "object": "chat.completion",
                        "model": q.ALIAS,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": ans},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                session = q.identity(uuid4().hex, "b" * 64)
                with mock_gateway(root, "long_probe", session, handler) as endpoint:
                    record(
                        root / "policy_run_receipt.json",
                        {
                            "schema_version": q.SCHEMA,
                            "arm": "base",
                            "plan_sha256": "b" * 64,
                            "identity": session,
                            "endpoint": endpoint,
                            "job_uid": "offline",
                            "worker_uid": "cpu",
                            "dispatch_capture": {
                                "schema_version": CAPTURE_SCHEMA,
                                "cases_by_scene": {"scene_000": "long_probe"},
                            },
                        },
                    )
                    with patch.dict(
                        os.environ,
                        {
                            "SCENEEXPERT_ROUTING_CAPTURE_ROOT": str(root),
                            "OPENAI_AGENTS_DISABLE_TRACING": "1",
                        },
                    ):
                        rep = await run_view_order_probe(
                            root,
                            endpoint,
                            case_id="long_probe",
                            target_description=target,
                            urls_ab=self.urls,
                            expected_ab_one_based=2,
                        )
                        inv = seal_probe_inventory(root, "long_probe", session, offline=True)
                        if rep["passed"]:
                            verify_probe_task(root, inv, rep, self.urls)
                        else:
                            with self.assertRaises(ValueError):
                                verify_probe_task(root, inv, rep, self.urls)
                        return rep, (root / "first_fault.json").is_file()

        passed_rep, has_fault = asyncio.run(_run_views(("2", "1")))
        self.assertTrue(passed_rep["passed"])
        self.assertFalse(has_fault)
        self.assertEqual(passed_rep["verdict"], "passed_inverted")
        self.assertEqual(
            passed_rep["outcomes"],
            {
                "input_visibility_discriminated": True,
                "action_correct": None,
                "native_execution_landed": None,
                "delivery_preserved": None,
            },
        )

        biased_rep, has_fault = asyncio.run(_run_views(("1", "1")))
        self.assertFalse(biased_rep["passed"])
        self.assertTrue(has_fault)
        self.assertEqual(biased_rep["verdict"], "fixed_index_bias")

        ambig_rep, has_fault = asyncio.run(_run_views(("both 1 and 2", "1")))
        self.assertFalse(ambig_rep["passed"])
        self.assertTrue(has_fault)
        self.assertEqual(ambig_rep["verdict"], "refusal_or_ambiguous")

        with self.assertRaises(ValueError):
            asyncio.run(_run_views(("2", "1"), target="desk in 00_top.png"))

        # Verify post-370 admission gate requires approved 370 receipt first.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cal_path = root / "cal370.json"
            good_cal = {
                "scope": "q8_370_calibration_review",
                "approved": True,
                "reviewer": "PI",
                "calibration_plan_sha256": CALIBRATION_370_PLAN_SHA,
            }
            cal_path.write_text(json.dumps(good_cal), encoding="utf-8")
            cal_ref = {"path": "cal370.json", "sha256": q.file_sha(cal_path)}
            plan = freeze_probe_plan(
                {
                    "mode": "view_order",
                    "pair_id": "q8_probe_view_dev",
                    "calibration_370_receipt": cal_ref,
                    "case_id": "370",
                    "split": "development",
                    "render_manifest": {"path": "render_manifest.json", "sha256": "c" * 64},
                    "views": ["d" * 64, "e" * 64],
                    "raw_row_sha256": "f" * 64,
                    "target_description": "the oak desk",
                    "expected_ab_one_based": 2,
                }
            )
            plan_sha = q.sha(json.dumps(plan).encode("utf-8"))
            approval = {
                "approved": True,
                "training_authorized": False,
                "authorized_arms": ["base"],
                "scope": PROBE_SCOPES["view_order"],
                "reviewer": "PI",
                "plan_sha256": plan_sha,
                "pair_id": plan["pair_id"],
            }
            allocation = {
                "plan_sha256": plan_sha,
                "job_uid": "job_01",
                "worker_uid": "worker_01",
                "replicas": 1,
                "restarts": 0,
                "gpu_count": 1,
                "hard_limit_sec": 3600,
            }
            # A fabricated reviewer name and even a matching plan ID are insufficient.
            with self.assertRaises(ValueError):
                admit_probe(root, plan, plan_sha, approval, allocation)
            with patch("scenesmith.scene_expert.qwen4.long_probe.calibration.verify"):
                admit_probe(root,plan,plan_sha,approval,allocation)
                with self.assertRaises(ValueError):
                    admit_probe(root,plan,plan_sha,dict(approval,approved=False),allocation)

            # Unapproved 370 receipt must block post-370 probe admission.
            bad_cal = dict(good_cal, approved=False)
            cal_path.write_text(json.dumps(bad_cal), encoding="utf-8")
            bad_plan = dict(
                plan,
                calibration_370_receipt={
                    "path": "cal370.json",
                    "sha256": q.file_sha(cal_path),
                },
            )
            with self.assertRaises(ValueError):
                admit_probe(root, bad_plan, plan_sha, approval, allocation)


def validate_prefill_capture(
    sample: dict, request_sha: str, server_sha: str, views: list[str], count: int
) -> None:
    """Check a native trace export offline. Never infer positions from a token count.

    One entry per evaluated prompt slot. Use None only inside observed visual
    spans. Decode prefix includes every sampled token before the action. Link
    the sampler to its actual batch row, not the logical token offset.
    """
    def require(condition: bool, path: str) -> None:
        if not condition:
            raise ValueError(path)

    def natural(value: object, path: str) -> None:
        require(type(value) is int and value >= 0, path)

    def sequence(record: dict, key: str, path: str) -> list:
        values = record.get(key)
        require(isinstance(values, list), path)
        return values

    require(sample.get("request_sha256") == request_sha, "request_sha256")
    require(sample.get("server_sha256") == server_sha, "server_sha256")
    template = sample.get("rendered_template")
    require(isinstance(template, str), "rendered_template")
    require(q.sha(template.encode()) == sample.get("template_sha256"), "template_sha256")
    natural(count, "count")
    require(count > 0, "count")
    ids = sequence(sample, "ids", "ids")
    require(len(ids) == count, "ids")
    positions = sequence(sample, "positions", "positions")
    require(len(positions) == count, "positions")
    for i, vector in enumerate(positions):
        require(isinstance(vector, list) and len(vector) == len(positions[0]) > 0,
                f"positions[{i}]")
        for j, value in enumerate(vector):
            natural(value, f"positions[{i}][{j}]")

    occupied = set()
    last = 0
    require(len(views) == 2, "views")
    images = sequence(sample, "images", "images")
    require(len(images) == len(views), "images")
    for i, span in enumerate(images):
        path = f"images[{i}]"
        require(isinstance(span, dict), path)
        require(views[i] == span.get("sha256"), f"{path}.sha256")
        for key in ("start", "end", "count"):
            natural(span.get(key), f"{path}.{key}")
        start, end = span["start"], span["end"]
        require(last <= start < count, f"{path}.start")
        require(start < end <= count, f"{path}.end")
        require(end - start == span["count"], f"{path}.count")
        occupied.update(range(start, end))
        last = end
    for i, token in enumerate(ids):
        if i in occupied:
            require(token is None, f"ids[{i}]")
        else:
            natural(token, f"ids[{i}]")
    tail = sequence(sample, "template_tail_ids", "template_tail_ids")
    require(0 < len(tail) <= count - last, "template_tail_ids")
    for i, token in enumerate(tail):
        natural(token, f"template_tail_ids[{i}]")
        require(token == ids[count - len(tail) + i], f"template_tail_ids[{i}]")

    generated = sequence(sample, "generated_ids", "generated_ids")
    for i, token in enumerate(generated):
        natural(token, f"generated_ids[{i}]")
    index = sample.get("first_action_index")
    natural(index, "first_action_index")
    require(index < len(generated), "first_action_index")

    # Equal values can still be invalid on both sides (e.g. True == 1).
    for side in ("logits", "sampler"):
        record = sample.get(side)
        require(isinstance(record, dict), side)
        for key in ("step", "batch", "row"):
            natural(record.get(key), f"{side}.{key}")
    row, pick = sample["logits"], sample["sampler"]
    prefix = sequence(row, "prefix_ids", "logits.prefix_ids")
    for i, token in enumerate(prefix):
        natural(token, f"logits.prefix_ids[{i}]")
    natural(pick.get("token_id"), "sampler.token_id")

    require(row["step"] == index, "logits.step")
    require(pick["step"] == index, "sampler.step")
    # Batch and row are physical coordinates, independent of the decode index.
    require(pick["batch"] == row["batch"], "sampler.batch")
    require(pick["row"] == row["row"], "sampler.row")
    require(prefix == generated[:index], "logits.prefix_ids")
    require(pick["token_id"] == generated[index], "sampler.token_id")


@pytest.mark.parametrize("mode", ["normal", "optimized"])
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("original", None),
        ("short_ids", "ids"),
        ("no_positions", "positions"),
        ("swapped_views", "images[0].sha256"),
        ("wrong_tail", "template_tail_ids[0]"),
        ("action_zero", "logits.step"),
        ("logits_row_three", "sampler.row"),
        ("empty_prefix", "logits.prefix_ids"),
        ("wrong_token", "sampler.token_id"),
        ("both_rows_float", "logits.row"),
        ("both_batches_null", "logits.batch"),
        ("both_steps_bool", "logits.step"),
        ("sampler_step_bool", "sampler.step"),
        ("sampler_batch_negative", "sampler.batch"),
        ("sampler_row_float", "sampler.row"),
        ("float_count", "count"),
        ("bool_start", "images[0].start"),
        ("float_end", "images[0].end"),
        ("bool_span_count", "images[1].count"),
        ("bool_action", "first_action_index"),
        ("float_prefix", "logits.prefix_ids[0]"),
        ("float_sample", "sampler.token_id"),
        ("float_tail", "template_tail_ids[0]"),
        ("float_generated", "generated_ids[0]"),
        ("bool_position", "positions[1][0]"),
        ("wrong_placeholder", "ids[1]"),
    ],
)
def test_prefill_capture_contract(mode: str, case: str, expected: str | None) -> None:
    """Exercise the same validator and fresh six-slot fixture under both modes."""
    assert __debug__, "parent test must run without optimization"
    validate = validate_prefill_capture
    if mode == "optimized":
        scope = {"q": q}
        source = "debug_enabled = __debug__\n" + inspect.getsource(validate)
        exec(compile(source, __file__, "exec", optimize=1), scope)
        assert scope["debug_enabled"] is False
        validate = scope["validate_prefill_capture"]

    trace = dict(
        request_sha256="req", server_sha256="build",
        rendered_template="example", template_sha256=q.sha(b"example"),
        ids=[7, None, None, 5, None, 6], template_tail_ids=[6],
        positions=[[0, 0], [1, 1], [1, 2], [3, 3], [4, 4], [5, 5]],
        images=[dict(sha256="top", start=1, end=3, count=2),
                dict(sha256="side", start=4, end=5, count=1)],
        generated_ids=[8, 9], first_action_index=1,
        logits=dict(batch=4, row=2, step=1, prefix_ids=[8]),
        sampler=dict(batch=4, row=2, step=1, token_id=9),
    )
    logits, sampler = trace["logits"], trace["sampler"]
    top, side = trace["images"]
    changes = {
        "original": {},
        "short_ids": dict(ids=trace["ids"][1:]),
        "no_positions": dict(positions=[]),
        "swapped_views": dict(images=[side, top]),
        "wrong_tail": dict(template_tail_ids=[5]),
        "action_zero": dict(first_action_index=0),
        "logits_row_three": dict(logits=dict(logits, row=3)),
        "empty_prefix": dict(logits=dict(logits, prefix_ids=[])),
        "wrong_token": dict(sampler=dict(sampler, token_id=8)),
        "both_rows_float": dict(logits=dict(logits, row=2.5), sampler=dict(sampler, row=2.5)),
        "both_batches_null": dict(logits=dict(logits, batch=None), sampler=dict(sampler, batch=None)),
        "both_steps_bool": dict(logits=dict(logits, step=True), sampler=dict(sampler, step=True)),
        "sampler_step_bool": dict(sampler=dict(sampler, step=True)),
        "sampler_batch_negative": dict(sampler=dict(sampler, batch=-1)),
        "sampler_row_float": dict(sampler=dict(sampler, row=2.0)),
        "float_count": {},
        "bool_start": dict(images=[dict(top, start=True), side]),
        "float_end": dict(images=[dict(top, end=3.0), side]),
        "bool_span_count": dict(images=[top, dict(side, count=True)]),
        "bool_action": dict(first_action_index=True),
        "float_prefix": dict(logits=dict(logits, prefix_ids=[8.0])),
        "float_sample": dict(sampler=dict(sampler, token_id=9.0)),
        "float_tail": dict(template_tail_ids=[6.0]),
        "float_generated": dict(generated_ids=[8.0, 9]),
        "bool_position": dict(positions=[[0, 0], [True, 1], *trace["positions"][2:]]),
        "wrong_placeholder": dict(ids=[7, 0, *trace["ids"][2:]]),
    }
    sample = copy.deepcopy({**trace, **changes[case]})
    args = ("req", "build", ["top", "side"], 6.0 if case == "float_count" else 6)
    if expected is None:
        assert validate(sample, *args) is None
    else:
        with pytest.raises(ValueError) as error:
            validate(sample, *args)
        assert type(error.value) is ValueError
        assert error.value.args == (expected,)


def replay_hard370(plan_path: Path, output: Path) -> dict:
    """Replay only the byte-pinned first reply, with a synthetic terminal reply.

    Rebuild the public events from the request, never consult the original
    control inputs. The SDK item IDs below are local labels absent on the
    wire. Historical tool call IDs and argument strings are kept verbatim.
    """
    if not __debug__:
        raise RuntimeError("offline replay requires assertions")
    plan_raw = plan_path.read_bytes()
    assert q.sha(plan_raw) == "27e3eb2d48824697b4bbe98bcbb6e7732d6c6df4ddd200922799ad2d876b2547"
    plan = json.loads(plan_raw)
    private = output / "q8_private"
    (request,) = private.glob("*.request.bin")
    (response,) = private.glob("*.response.bin")
    wire, live = request.read_bytes(), response.read_bytes()
    assert q.sha(wire) == "770e4588522a79dbbe082813a774ef03ad5d26e5abd41e810dadf55906470a0e"
    assert q.sha(live) == "a09a097ccb375e0e65ad1445317b922b44c57cd06486520b9d68b5d71246b974"
    body = json.loads(wire)
    messages = body["messages"]
    assert messages[0]["content"] == plan["instructions"] and len(messages) == 9
    events = [messages[1]]
    for i in (2, 4, 6):
        (call,) = messages[i]["tool_calls"]
        result = messages[i + 1]
        assert call["id"] == result["tool_call_id"]
        events.extend([
            dict(type="function_call", id=f"offline_{i}", call_id=call["id"], **call["function"]),
            dict(type="function_call_output", call_id=result["tool_call_id"], output=result["content"]),
        ])
    assert _messages(events) == messages[1:-1]
    urls = []
    for name, pin in zip(("00_top.png", "01_side.png"), plan["views"], strict=True):
        png = (output / "q8_calibration_views" / name).read_bytes()
        assert q.sha(png) == pin and Image.open(io.BytesIO(png)).size == (1536, 1536)
        urls.append("data:image/png;base64," + base64.b64encode(png).decode("ascii"))
    msg = json.loads(live)["choices"][0]["message"]
    assert msg["content"] == ""
    (selected,) = msg["tool_calls"]
    synthetic = dict(
        id="offline-final", created=1, object="chat.completion", model=q.ALIAS,
        choices=[dict(index=0, finish_reason="stop",
                      message=dict(role="assistant", content=plan["expected_answer"]))],
    )
    sent = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req.content)
        if len(sent) == 1:
            assert sent[0] == wire
            return httpx.Response(200, content=live, headers={"Content-Type": "application/json"})
        assert len(sent) == 2
        return httpx.Response(200, json=synthetic)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pin = q.sha(b"offline-only-hard370")
        session = q.identity(uuid4().hex, pin)
        with mock_gateway(root, "long_probe", session, handler) as endpoint, patch.dict(
            os.environ, {"SCENEEXPERT_ROUTING_CAPTURE_ROOT": tmp}
        ):
            record(root / "policy_run_receipt.json", dict(
                schema_version=q.SCHEMA, arm="base", plan_sha256=pin, identity=session,
                endpoint=endpoint, job_uid="offline", worker_uid="cpu",
                dispatch_capture=dict(schema_version=CAPTURE_SCHEMA,
                                      cases_by_scene={"scene_000": "long_probe"}),
            ))
            rep = asyncio.run(run_structured_history_decision(
                root, endpoint, case_id="long_probe", instructions=plan["instructions"],
                events=events, prompt=messages[-1]["content"][0]["text"], urls=urls,
                tool_resolver=_live_readonly_tools(plan["views"]), max_turns=2,
                reserve_tokens=plan["reserve_tokens"], processor_path=None,
            ))
        inv = seal_probe_inventory(root, "long_probe", session, offline=True)
        verify_probe_task(root, inv, rep, urls, expected_answer=plan["expected_answer"])
        assert (root / "q8_private" / (rep["request_ids"][0] + ".response.bin")).read_bytes() == live
        assert rep["executed_tool_calls"] == 1 and rep["history_prefix_calls"] == 3
        expected = copy.deepcopy(body)
        expected["messages"].extend([
            dict(role="assistant", tool_calls=[selected], reasoning_content=msg["reasoning_content"]),
            dict(role="tool", tool_call_id=selected["id"], content=json.dumps(
                dict(top=plan["views"][0], side=plan["views"][1], status="verified")
            )),
        ])
        assert json.loads(sent[1]) == expected
        assert q.sha(sent[0]) == q.sha(request.read_bytes()) and live == response.read_bytes()
        return dict(
            offline=True, original_first_response=True, synthetic_terminal=True,
            real_second_replies=0, original_request_sha256=q.sha(wire),
            original_response_sha256=q.sha(live), events=len(events), pairs=3,
            sent=len(sent), feedback_sha256=q.sha(sent[1]), executions=1,
            ordered_views=plan["views"], same_id=True, reasoning_preserved=True,
            retries=rep["retries"], first_difference=None,
        )


if __name__ == "__main__":
    unittest.main()


def test_history_verdict() -> None:
    """Transport can succeed with no tool. Only a bound live loop may pass."""
    from tests.unit.test_q4_history_probe import inputs

    if os.getenv("Q4_ENGINEERING_PREFIX"):
        events, prompt, urls = inputs()
    else:
        events, prompt = _prefix_events(), "Check these views."
        urls = [_png_data_url(c, (1536, 1536)) for c in [(255, 0, 0), (0, 0, 255)]]
    hashes = [q.sha(base64.b64decode(u.split(",", 1)[1])) for u in urls]
    for skip in (True, False):

        def handler(request: httpx.Request) -> httpx.Response:
            messages = json.loads(request.content)["messages"]
            call = not skip and messages[-1]["role"] == "user"
            msg = dict(role="assistant", content="Done.")
            if call:
                msg.update(
                    content=None,
                    tool_calls=[
                        dict(
                            id="v1",
                            type="function",
                            function=dict(
                                name="verify_views", arguments='{"top":0,"side":1}'
                            ),
                        )
                    ],
                )
            return httpx.Response(
                200,
                json=dict(
                    id=f"test-{len(messages)}",
                    created=1,
                    object="chat.completion",
                    model=q.ALIAS,
                    choices=[
                        dict(
                            index=0,
                            message=msg,
                            finish_reason="tool_calls" if call else "stop",
                        )
                    ],
                ),
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            session = q.identity(uuid4().hex, "b" * 64)
            with mock_gateway(root, "long_probe", session, handler) as endpoint:
                record(
                    root / "policy_run_receipt.json",
                    dict(
                        schema_version=q.SCHEMA,
                        arm="base",
                        plan_sha256="b" * 64,
                        identity=session,
                        endpoint=endpoint,
                        job_uid="offline",
                        worker_uid="cpu",
                        dispatch_capture=dict(
                            schema_version=CAPTURE_SCHEMA,
                            cases_by_scene={"scene_000": "long_probe"},
                        ),
                    ),
                )
                with patch.dict(
                    os.environ,
                    {
                        "SCENEEXPERT_ROUTING_CAPTURE_ROOT": tmp,
                        "OPENAI_AGENTS_DISABLE_TRACING": "1",
                    },
                ):
                    rep = asyncio.run(
                        run_structured_history_decision(
                            root,
                            endpoint,
                            case_id="long_probe",
                            instructions="Verify views once and finish.",
                            events=events,
                            prompt=prompt,
                            urls=urls,
                            tool_resolver=_live_readonly_tools(hashes),
                            max_turns=2,
                            reserve_tokens=2048,
                            processor_path=None,
                        )
                    )
                inv = seal_probe_inventory(root, "long_probe", session, offline=True)
                if skip:
                    with unittest.TestCase().assertRaisesRegex(
                        ValueError, "two fault-free"
                    ):
                        verify_probe_task(root, inv, rep, urls, expected_answer="Done.")
                else:
                    verify_probe_task(root, inv, rep, urls, expected_answer="Done.")
                    with unittest.TestCase().assertRaisesRegex(
                        ValueError, "terminal answer"
                    ):
                        verify_probe_task(
                            root, inv, rep, urls, expected_answer="Different."
                        )
