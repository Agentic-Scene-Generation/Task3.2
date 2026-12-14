"""Read-only Q4 Worker contract checks using the SDK and an independent HTTP ledger."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import httpx
from openai import OpenAI

from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
from scenesmith.scene_expert import routing_dispatch as sdk
from scenesmith.scene_expert.qwen4 import contract as q
from scenesmith.scene_expert.qwen4.audit import read_ordered, reconcile
from scenesmith.scene_expert.qwen4.mock import mock_gateway
from scenesmith.scene_expert.qwen4.service import record


class OrderedTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.session = q.identity("1" * 32, "2" * 64)
        self.case = "fixture"
        self.launch = {
            "schema_version": q.SCHEMA,
            "identity": self.session,
            "arm": "base",
            "plan_sha256": self.session["plan_sha256"],
            "assignment_id": "example",
            "attempt_id": "only",
            "source": "engineering_control",
            "job_uid": "offline",
            "worker_uid": "cpu",
            "dispatch_capture": {
                "schema_version": sdk.CAPTURE_SCHEMA,
                "cases_by_scene": {"scene_000": self.case},
            },
        }
        self.ledger = []
        self.order = []

    def _capture(self, groups: list[list[str]], *, fallback: bool = False) -> None:
        def backend(request: httpx.Request) -> httpx.Response:
            ids = groups[len(self.order)]
            calls = [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "inspect", "arguments": "{}"},
                }
                for cid in ids
            ]
            message = {"role": "assistant", "content": "complete"}
            if ids:
                message.update(content=None, tool_calls=calls)
            rid = f"chatcmpl-{len(self.order)}"
            response = httpx.Response(
                200,
                json={
                    "id": rid,
                    "object": "chat.completion",
                    "created": 1,
                    "model": "legacy" if fallback else q.ALIAS,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "tool_calls" if ids else "stop",
                        }
                    ],
                },
            )
            self.order.append(
                {
                    "ordinal": len(self.order),
                    "request_sha256": q.sha(request.content),
                    "response_sha256": q.sha(response.content),
                    "response_id": rid,
                    "http_status": 200,
                }
            )
            return response

        def record_sdk(response: httpx.Response) -> None:
            request = response.request
            headers = request.headers
            body = json.loads(response.read())
            if response.status_code != 200:
                return
            msg = body["choices"][0]["message"]
            self.ledger.append(
                {
                    "request_id": headers["x-sceneexpert-request-id"],
                    "decision_id": headers["x-sceneexpert-decision-id"],
                    "stage": headers["x-sceneexpert-stage"],
                    "role": headers["x-sceneexpert-role"],
                    "event": headers["x-sceneexpert-event"],
                    "request_sha256": q.sha(request.content),
                    "response_sha256": q.sha(response.content),
                    "call_ids": [c["id"] for c in msg.get("tool_calls", [])],
                }
            )

        env = {
            key: str(self.root)
            for key in (
                "SCENEEXPERT_ROUTING_CAPTURE_ROOT",
                "SCENEEXPERT_NATURAL_VISIT_ROOT",
            )
        }
        with (
            mock_gateway(self.root, self.case, self.session, backend) as endpoint,
            patch.dict(os.environ, env),
            patch.object(sdk, "uuid") as generator,
        ):
            # Deliberately reverse lexical order.
            generator.uuid4.side_effect = [UUID(int=i) for i in range(20, 0, -1)]
            record(
                self.root / "policy_run_receipt.json",
                dict(self.launch, endpoint=endpoint),
            )
            transport = sdk.sync_dispatch_options()["http_client"]
            transport.event_hooks["response"].append(record_sdk)
            with (
                OpenAI(
                    api_key="local",
                    base_url=endpoint,
                    http_client=transport,
                    max_retries=0,
                    timeout=10,
                ) as client,
                sdk.routed_invocation(
                    self.root / "scene_000",
                    stage="furniture",
                    role="designer",
                    event="request_design_change",
                ),
            ):
                history = [{"role": "user", "content": "Inspect the current layout."}]
                for _ in groups:
                    reply = (
                        client.chat.completions.create(
                            model=q.ALIAS,
                            messages=history,
                            tools=[
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "inspect",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {},
                                        },
                                    },
                                }
                            ],
                            tool_choice="auto",
                            extra_body=chat_template_kwargs_from_effort("low", q.ALIAS),
                        )
                        .choices[0]
                        .message
                    )
                    history.append(reply.model_dump(exclude_none=True))
                    for call in reply.tool_calls or []:
                        history.append(
                            {"role": "tool", "tool_call_id": call.id, "content": "ok"}
                        )

    def _seal(self) -> None:
        report = reconcile(self.root, self.case, self.session, offline=True)
        self.assertTrue(report["offline"] and report["missing"])
        self.assertFalse(report["training_eligible"])
        self.seal = q.file_sha(self.root / "worker_inventory.json")

    def _read(self, **kwargs) -> list[dict]:
        opts = {"inventory_sha256": self.seal, "ledger": self.ledger, "offline": True}
        return read_ordered(self.root, self.case, self.session, **{**opts, **kwargs})

    def test_service_order_and_independent_sdk_ledger(self) -> None:
        self._capture([["second", "first"], ["third"], []])
        self._seal()
        rows = self._read()
        self.assertEqual([r["ordinal"] for r in rows], [0, 1, 2])
        self.assertGreater(rows[0]["request_id"], rows[1]["request_id"])
        self.assertEqual(rows[0]["call_ids"], ["second", "first"])
        self.assertNotIn("messages", json.dumps(rows))
        with self.assertRaises(ValueError):
            self._read(offline=False)
        with self.assertRaises(ValueError):
            self._read(inventory_sha256="0" * 64)
        for ledger in (
            self.ledger[:-1],
            self.ledger[::-1],
            [dict(self.ledger[0], call_ids=["first", "second"]), *self.ledger[1:]],
            [dict(self.ledger[0], role="planner"), *self.ledger[1:]],
            [dict(self.ledger[0], response_sha256="0" * 64), *self.ledger[1:]],
        ):
            with self.assertRaises(ValueError):
                self._read(ledger=ledger)

    def test_cross_attempt_and_wire_tamper(self) -> None:
        self.launch["q4_visit"] = {"fixture": True}
        self._capture([["single"], []])
        fields = ("assignment_id", "attempt_id", "job_uid", "worker_uid", "plan_sha256")
        order = dict(
            identity=self.session,
            requests=self.order,
            **{k: self.launch[k] for k in fields},
        )
        order_path = self.root / "q4_order.json"
        record(order_path, order)
        self._seal()
        self.assertEqual(len(self._read()), 2)
        for change in ({"attempt_id": "foreign"}, {"requests": self.order[::-1]}):
            order_path.write_text(json.dumps({**order, **change}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self._read()
        order_path.write_text(json.dumps(order), encoding="utf-8")
        self._read()
        rid = self.ledger[0]["request_id"]
        path = self.root / "q8_private" / f"{rid}.receipt.json"
        receipt = json.loads(path.read_bytes())
        for change in ({"ordinal": 1}, {"role": "planner"}, {"seconds": 9999}):
            path.write_text(json.dumps({**receipt, **change}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self._read()

    def test_duplicate_call_across_requests(self) -> None:
        self._capture([["same"], ["same"], []])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self._seal()

    def test_rejected_service_stays_in_failure_denominator(self) -> None:
        from openai import InternalServerError

        with self.assertRaises(InternalServerError):
            self._capture([[]], fallback=True)
        self.assertEqual(
            len(list((self.root / "q8_private").glob("*.failure.json"))), 1
        )
        with self.assertRaises(ValueError):
            self._seal()
