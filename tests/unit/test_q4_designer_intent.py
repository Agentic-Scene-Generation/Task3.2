"""Designer pre-send contract tests, including real SDK serialization without network."""

import copy
import json
import unittest
from dataclasses import asdict

from scenesmith.scene_expert.qwen4.contract import ALIAS, sha
from scenesmith.scene_expert.qwen4.designer_intent import (
    IntentError,
    freeze_sdk_turn,
    freeze_turn,
    verify_request,
)


def _tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Look.",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            },
            "strict": False,
        },
    }


def _wire(body: dict) -> bytes:
    return json.dumps(body).encode()


class TestDesignerIntent(unittest.TestCase):
    def setUp(self) -> None:
        self.messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + token},
                    }
                    for token in ("YQ==", "Yg==")
                ],
            }
        ]
        self.tools = [_tool("one"), _tool("two")]
        self.intent = freeze_turn(self.messages, self.tools)
        self.body = {
            "messages": self.messages,
            "model": ALIAS,
            "tools": self.tools,
            "chat_template_kwargs": {
                "reasoning_effort": "low",
                "preserve_thinking": True,
            },
        }

    def test_freeze_before_mutation(self) -> None:
        raw = _wire(self.body)
        report = verify_request(self.intent, raw)
        self.assertEqual(report["request_sha256"], sha(raw))
        self.assertEqual([x[2] for x in report["images"]], [sha(b"a"), sha(b"b")])
        self.assertNotIn("data:image", json.dumps(asdict(self.intent)))
        self.messages[0]["content"].reverse()
        with self.assertRaises(IntentError) as ctx:
            verify_request(self.intent, _wire(self.body))
        self.assertEqual(
            (ctx.exception.category, ctx.exception.position), ("history", 0)
        )

    def test_schema_drift_and_dynamic_tools(self) -> None:
        for change in (
            lambda b: b.update(temperature=0),
            lambda b: b.update(tool_choice="auto"),
            lambda b: b.update(model="other"),
            lambda b: b["chat_template_kwargs"].update(reasoning_effort="off"),
            lambda b: b["tools"].reverse(),
            lambda b: b["tools"][0]["function"].update(strict=0),
            lambda b: b["tools"][0]["function"]["parameters"].update(
                properties={"y": {"type": "integer"}, "x": {"type": "integer"}}
            ),
        ):
            body = copy.deepcopy(self.body)
            change(body)
            with self.assertRaisesRegex(IntentError, "schema"):
                verify_request(self.intent, _wire(body))
        allowed = [self.tools[1]]
        later = freeze_turn(self.messages, allowed)
        raw = _wire(dict(self.body, tools=allowed))
        verify_request(later, raw)
        with self.assertRaisesRegex(IntentError, "schema"):
            verify_request(self.intent, raw)

    def test_fail_closed(self) -> None:
        for raw in (
            b"[]",
            b'{"model":"x","model":"x"}',
            b"\xff",
            _wire(dict(self.body, messages=[])),
        ):
            with self.assertRaises(IntentError):
                verify_request(self.intent, raw)
        with self.assertRaises(IntentError):
            freeze_turn(self.messages, self.tools * 2)
        with self.assertRaises(IntentError):
            freeze_turn(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": "https://invalid"}
                        ],
                    }
                ],
                self.tools,
            )

    def test_enabled_sdk_declarations(self) -> None:
        from agents import function_tool

        @function_tool
        def look(x: int, y: int) -> str:
            """Read position."""
            return "ok"

        intent = freeze_sdk_turn(self.messages, [look])
        self.assertNotEqual(intent, self.intent)
        look.params_json_schema["properties"].clear()
        self.assertNotEqual(intent, freeze_sdk_turn(self.messages, [look]))
