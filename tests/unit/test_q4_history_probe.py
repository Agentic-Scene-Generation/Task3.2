"""Offline replay only. No model service, platform allocations or training records."""

import asyncio
import copy
import json
import os
import shutil
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx

from scenesmith.scene_expert.qwen4 import contract as q
from scenesmith.scene_expert.qwen4.audit import reconcile
from scenesmith.scene_expert.qwen4.history_probe import (
    freeze_prefix,
    history_items,
    read_probe,
    verify_turns,
)
from scenesmith.scene_expert.qwen4.mock import mock_gateway
from scenesmith.scene_expert.qwen4.probe import images, sdk_loop
from scenesmith.scene_expert.qwen4.service import record
from scenesmith.scene_expert.routing_dispatch import CAPTURE_SCHEMA


def fixture() -> list[dict]:
    events = [{"role": "user", "content": "Check a layout."}]
    for i in range(3):
        events.extend(
            [
                {
                    "type": "function_call",
                    "name": f"observe_{i}",
                    "id": f"item_{i}",
                    "arguments": "{}",
                    "call_id": f"c{i}",
                },
                {
                    "type": "function_call_output",
                    "call_id": f"c{i}",
                    "output": f"Observation {i}",
                },
            ]
        )
    return events


def inputs() -> tuple:
    """Read only the pre-approved, public engineering control when explicitly selected."""
    path = os.environ.get("Q4_ENGINEERING_PREFIX")
    if not path:
        return (
            fixture(),
            "Review.",
            ["data:image/png;base64," + v for v in ("YQ==", "Yg==")],
        )
    from scenesmith.scene_expert.group_census import SOURCE, official_rows, row_sha256

    root = Path(path)
    raw = (root / "control/PLAN.json").read_bytes()
    q.require(
        q.sha(raw)
        == "78bc7257c3f4c0cc8896e64d14895ff85db3f190ad6b7f6a6b1e35e48643807a",
        "wrong engineering plan",
    )
    plan = json.loads(raw)
    hist = history_items(
        (root / plan["history"]["path"]).read_bytes(), plan["history"]["sha256"]
    )
    urls = images(
        (root / plan["render_manifest"]["path"]).parent,
        plan["render_manifest"]["sha256"],
        plan["views"],
    )
    (row,) = [x for x in official_rows(root / SOURCE) if x["ID"] == plan["case_id"]]
    q.require(
        row_sha256(row) == plan["raw_row_sha256"] and len(hist) == 7, "prefix identity"
    )
    return hist, row["Description"], urls


class TestHistoryProbe(unittest.TestCase):
    def test_history_rejects_orphans_reuse_and_missing_pairs(self) -> None:
        events = fixture()

        def encode(data: list[dict]) -> bytes:
            return json.dumps(
                [{"role": "user", "content": "record\n" + json.dumps(data)}]
            ).encode()

        raw = encode(events)
        self.assertEqual(history_items(raw, q.sha(raw)), events)
        with self.assertRaises(ValueError):
            history_items(encode(events[:-2]), q.sha(raw))
        for changed in [
            events[:-1],
            events + [events[1], events[2]],
            events[:2] + [events[4]],
            events[:2] + [dict(events[2], output="")],
        ]:
            raw = encode(changed)
            with self.assertRaises(ValueError):
                history_items(raw, q.sha(raw))

    def test_read_only_sdk(self) -> None:
        events, prompt, urls = inputs()
        frozen = freeze_prefix(events, prompt, urls)
        pin = q.digest(frozen)
        session = q.identity(uuid4().hex, pin)
        pairs = []

        def reply(request: httpx.Request) -> httpx.Response:
            call = {
                "type": "function",
                "id": "audit_views",
                "function": {"name": "verify_views", "arguments": '{"top":0,"side":1}'},
            }
            message = (
                {"role": "assistant", "content": "Review clearance."}
                if pairs
                else {"role": "assistant", "content": None, "tool_calls": [call]}
            )
            response = {
                "id": f"offline-{len(pairs)}",
                "created": 1,
                "object": "chat.completion",
                "model": q.ALIAS,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "stop" if pairs else "tool_calls",
                    }
                ],
            }
            pairs.append((json.loads(request.content), response))
            return httpx.Response(200, json=response)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            record(root / "prefix.json", frozen)
            with mock_gateway(root, "calibration", session, reply) as endpoint:
                # Offline SDK capture labels only. No platform approval or allocation files.
                record(
                    root / "policy_run_receipt.json",
                    {
                        "schema_version": q.SCHEMA,
                        "identity": session,
                        "arm": "base",
                        "plan_sha256": pin,
                        "endpoint": endpoint,
                        "job_uid": "offline",
                        "worker_uid": "cpu",
                        "dispatch_capture": {
                            "schema_version": CAPTURE_SCHEMA,
                            "cases_by_scene": {"scene_000": "calibration"},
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
                    trial = asyncio.run(
                        sdk_loop(root, endpoint, urls, events, prompt, 0)
                    )
            inv = reconcile(root, "calibration", session, offline=True)

            def reread() -> dict:
                return read_probe(root, inv, session, trial, events, prompt, urls, pin)

            checked = reread()
            self.assertTrue(checked["offline"])
            self.assertFalse(checked["service_accepted"])
            self.assertEqual([r["messages"] for r in checked["turns"]], [9, 11])
            rejected = []

            def reject(name: str, fn: Callable) -> None:
                with self.assertRaises(ValueError, msg=name):
                    fn()
                rejected.append(name)

            def verify(p: list) -> dict:
                return verify_turns(
                    p, events, prompt, urls, prefix_sha256=pin, trial=trial
                )

            for name, change in [
                (
                    "shared_tool_description",
                    lambda a, f: f.update(description="Side only."),
                ),
                ("shared_strict_flag", lambda a, f: f.update(strict=False)),
                (
                    "shared_property_order",
                    lambda a, f: f["parameters"].update(
                        properties=dict(reversed(f["parameters"]["properties"].items()))
                    ),
                ),
                (
                    "shared_required_order",
                    lambda a, f: f["parameters"]["required"].reverse(),
                ),
                ("shared_sampling", lambda a, f: a.update(temperature=1.5)),
                (
                    "shared_template",
                    lambda a, f: a["chat_template_kwargs"].update(
                        preserve_thinking=False
                    ),
                ),
                ("shared_unknown", lambda a, f: a.update(custom_option=True)),
                ("shared_tool_choice", lambda a, f: a.update(tool_choice="auto")),
                ("extra_tool", lambda a, f: a["tools"].append(a["tools"][0])),
            ]:
                bad = copy.deepcopy(pairs)
                for req, _ in bad:
                    change(req, req["tools"][0]["function"])
                reject(name, lambda bad=bad: verify(bad))
            reject("missing_request", lambda: verify(pairs[:1]))
            reject("reversed_turns", lambda: verify(pairs[::-1]))
            reject("extra_request", lambda: verify(pairs + pairs[:1]))
            for name, change in [
                ("history_truncated", lambda m: m.pop(2)),
                (
                    "history_reordered",
                    lambda m: m.__setitem__(slice(2, 6), m[4:6] + m[2:4]),
                ),
                ("history_wrong_return", lambda m: m[3].update(content="replaced")),
                (
                    "history_wrong_action",
                    lambda m: m[2]["tool_calls"][0]["function"].update(
                        arguments='{"unbound":1}'
                    ),
                ),
                ("prompt_changed", lambda m: m[-1]["content"][0].update(text="other")),
                ("missing_image", lambda m: m[-1]["content"].pop()),
                (
                    "reversed_images",
                    lambda m: m[-1]["content"].__setitem__(
                        slice(1, 3), m[-1]["content"][1:][::-1]
                    ),
                ),
                ("system_changed", lambda m: m[0].update(content="other")),
            ]:
                bad = copy.deepcopy(pairs)
                # Apply the same wrong prefix to BOTH turns: pairwise agreement alone cannot detect this.
                change(bad[0][0]["messages"])
                bad[1][0]["messages"][:-2] = copy.deepcopy(bad[0][0]["messages"])
                reject(name, lambda bad=bad: verify(bad))
            for name, change in [
                (
                    "extra_assistant_text",
                    lambda p: p[1][0]["messages"][-2].update(content="extra"),
                ),
                (
                    "extra_reasoning",
                    lambda p: p[0][1]["choices"][0]["message"].update(
                        reasoning_content="hidden"
                    ),
                ),
                (
                    "extra_echo_field",
                    lambda p: p[1][0]["messages"][-2].update(refusal=None),
                ),
                (
                    "extra_tool_field",
                    lambda p: p[1][0]["messages"][-1].update(name="other"),
                ),
                (
                    "extra_final_field",
                    lambda p: p[1][1]["choices"][0]["message"].update(audio={}),
                ),
                (
                    "one_turn_tool_change",
                    lambda p: p[0][0]["tools"][0]["function"].update(
                        description="changed"
                    ),
                ),
                (
                    "wrong_schema",
                    lambda p: p[0][0]["tools"][0]["function"]["parameters"][
                        "properties"
                    ]["top"].update(type="string"),
                ),
                ("wrong_actor", lambda p: p[0][1].update(model="script")),
                (
                    "wrong_tool_id",
                    lambda p: p[1][0]["messages"][-1].update(tool_call_id="foreign"),
                ),
                (
                    "wrong_tool_output",
                    lambda p: p[1][0]["messages"][-1].update(content="wrong"),
                ),
                (
                    "changed_answer",
                    lambda p: p[1][1]["choices"][0]["message"].update(
                        content="changed"
                    ),
                ),
                ("forced", lambda p: p[0][0].update(tool_choice="required")),
                (
                    "truncated_answer",
                    lambda p: p[1][1]["choices"][0].update(finish_reason="length"),
                ),
            ]:
                bad = copy.deepcopy(pairs)
                change(bad)
                reject(name, lambda bad=bad: verify(bad))
            reject(
                "foreign_session",
                lambda: read_probe(
                    root,
                    inv,
                    dict(session, session=uuid4().hex),
                    trial,
                    events,
                    prompt,
                    urls,
                    pin,
                ),
            )
            target = (
                root / "q8_private" / (inv["index"][0]["request_id"] + ".response.bin")
            )
            before = target.read_bytes()
            try:
                target.write_bytes(before + b" ")
                reject("wire_drift", reread)
            finally:
                target.write_bytes(before)
            self.assertEqual(checked, reread())
            if os.environ.get("Q4_ENGINEERING_PREFIX") and os.environ.get(
                "Q4_PREFIX_RESULT"
            ):
                result = Path(os.environ["Q4_PREFIX_RESULT"])
                shutil.copytree(root, result.parent / "private_wire")
                record(
                    result,
                    {
                        "frozen": frozen,
                        "checks": checked,
                        "rejected": rejected,
                        "event_count": len(events),
                        "model_started": False,
                        "real_repairs": 0,
                        "training_targets": 0,
                    },
                )
