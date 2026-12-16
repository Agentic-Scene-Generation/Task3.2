"""Targeted tests for post-370 structured long-history, view-order and fault guards.

Offline CPU verification only; live service acceptance still requires 370 first.
"""

from __future__ import annotations

import asyncio
import base64
import copy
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

from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
from scenesmith.scene_expert.qwen4 import contract as q
from scenesmith.scene_expert.qwen4.history_probe import INSTRUCTIONS, _messages
from scenesmith.scene_expert.qwen4.long_probe import (
    CALIBRATION_370_PLAN_SHA,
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
