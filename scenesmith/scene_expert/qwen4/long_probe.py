"""Standalone post-370 Qwen4 Q8_0 probes and live machine dependency auditor.

Keeps the frozen 370 short service calibration untouched. Supports:
1. Read-only live machine dependency manifest generation (`depcheck`).
2. Structured multi-turn Designer history + dual-view + tool-feedback probe
   (`structured_history`) using the real Agents SDK Runner with a per-decision
   lossless reasoning-field bridge (`08_Guard`) and first-fault capture.
3. Two-session image-order reversal discrimination probe (`view_order`).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import dataclasses
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Callable
from uuid import uuid4

from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
from scenesmith.scene_expert.policy_pair import _safe_id, _verified_file
from scenesmith.scene_expert.routing_dispatch import (
    CAPTURE_SCHEMA,
    async_dispatch_hooks,
    routed_invocation,
)
from scenesmith.utils.openai import ReasoningPersistenceAsyncOpenAIClient

from .audit import _collect
from .contract import (
    ALIAS,
    ARGS,
    BASE,
    BUNDLE_SHA,
    CUDA,
    PROJECT,
    ROOT,
    SCHEMA,
    SERVER,
    SERVER_SHA,
    TEMPLATE_SHA,
    bundle,
    check_files,
    digest,
    effort,
    file_sha,
    identity,
    profile,
    require,
    sha,
    stamp,
)
from .designer_intent import IntentError, TurnIntent, freeze_sdk_turn, verify_request
from .history_probe import _messages, ordered_sha
from .launch import FREE, HSSD, PORT, source
from .probe import images
from .processor import COMPAT_SHA, FULL_SHA
from .service import (
    dependencies,
    environment,
    gateway,
    owned_service,
    record,
    validate_receipt,
)

TREE = Path(__file__).resolve().parents[3]
from . import calibration
CALIBRATION_370_PLAN_SHA = calibration.PLAN
LEGACY_370_PLAN_SHA = (
    "78bc7257c3f4c0cc8896e64d14895ff85db3f190ad6b7f6a6b1e35e48643807a"
)
PROBE_SCHEMA = "scenersi.qwen4.long_probe.v3"
PROBE_SCOPES = {
    "structured_history": "q8_long_history_probe",
    "view_order": "q8_view_order_probe",
}
CONTEXT_LIMIT = 32768
VIEW_ORDER_SYSTEM = (
    "Inspect the two attached room observations strictly in input order. "
    "Answer only with 1 or 2."
)
VIEW_ORDER_PROMPT_TEMPLATE = (
    "Which image shows the complete front of {target}? "
    "Return only its 1-based index in the input (1 or 2)."
)


class ProbeFault(ValueError):
    """Structured first-fault exception preserving category, index and wire digests."""

    def __init__(
        self,
        category: str,
        position: int,
        reason: str,
        *,
        turn: int | None = None,
        request_id: str | None = None,
        request_sha256: str | None = None,
        response_sha256: str | None = None,
    ) -> None:
        self.category = category
        self.position = position
        self.reason = reason
        self.turn = turn
        self.request_id = request_id
        self.request_sha256 = request_sha256
        self.response_sha256 = response_sha256
        super().__init__(f"{category} at {position}: {reason}")


def _raw(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _unique_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    mapping = dict(items)
    if len(mapping) != len(items):
        raise ValueError("duplicate JSON key")
    return mapping


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_pairs)


def _sdk_input_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert a validated public event list into Agents SDK Runner input items."""
    _messages(events)
    items: list[dict[str, Any]] = [
        {"role": "user", "content": events[0]["content"]},
    ]
    for call, output in zip(events[1::2], events[2::2], strict=True):
        items.append(copy.deepcopy(call))
        items.append(copy.deepcopy(output))
    return items


class DesignerRunnerBridge:
    """Per-decision Agents SDK Runner guard adopting PI's 08_Guard reference.

    1. Validates historical prefix tool_calls/tool outputs and seeds used call IDs.
    2. Freezes independent TurnIntent per turn from sealed prior responses and
       callback-bound native tool outputs, re-evaluating enabled FunctionTools.
    3. Restores dropped reasoning_content ONLY on verified tool-only assistant
       turns when all other ordered message bytes match; never fabricates fields.
    4. Verifies serialized HTTP request bytes before transmission and rejects
       reused or malformed tool_call IDs on response before callback execution.
    """

    def __init__(
        self,
        initial_messages: list[dict[str, Any]],
        tool_resolver: Callable[[int], list[Any]],
        *,
        initial_tool_choice: str | None = None,
    ) -> None:
        if (
            not isinstance(initial_messages, list)
            or len(initial_messages) < 2
            or initial_messages[0].get("role") != "system"
        ):
            raise ProbeFault("history", -1, "missing_system_or_user_prefix")
        self.initial = copy.deepcopy(initial_messages)
        calls: list[str] = []
        results: list[str] = []
        for idx, msg in enumerate(self.initial):
            role = msg.get("role")
            if role == "assistant" and "tool_calls" in msg:
                tcs = msg.get("tool_calls")
                if not isinstance(tcs, list) or not tcs:
                    raise ProbeFault("history", idx, "empty_historical_tool_calls")
                for tc in tcs:
                    cid = tc.get("id") if isinstance(tc, dict) else None
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if (
                        not isinstance(cid, str)
                        or not cid.strip()
                        or tc.get("type") != "function"
                        or not isinstance(fn, dict)
                        or not isinstance(fn.get("name"), str)
                        or not fn["name"].strip()
                        or not isinstance(fn.get("arguments"), str)
                    ):
                        raise ProbeFault("history", idx, "malformed_historical_call")
                    try:
                        parsed = json.loads(
                            fn["arguments"], object_pairs_hook=_unique_pairs
                        )
                    except ValueError as exc:
                        raise ProbeFault(
                            "history", idx, "invalid_historical_arguments"
                        ) from exc
                    if not isinstance(parsed, dict):
                        raise ProbeFault("history", idx, "non_object_historical_args")
                    calls.append(cid)
            elif role == "tool":
                cid = msg.get("tool_call_id")
                content = msg.get("content")
                if (
                    set(msg) != {"role", "tool_call_id", "content"}
                    or not isinstance(cid, str)
                    or not cid.strip()
                    or not isinstance(content, str)
                ):
                    raise ProbeFault("history", idx, "malformed_historical_result")
                results.append(cid)
        if len(calls) != len(set(calls)) or calls != results:
            raise ProbeFault("history", -1, "unpaired_or_duplicate_prefix_call_ids")
        self.history_call_ids = tuple(calls)
        self.used_call_ids: set[str] = set(calls)
        self.tool_resolver = tool_resolver
        self.initial_tool_choice = initial_tool_choice
        self.received: list[dict[str, Any]] = []
        self.received_shas: list[str] = []
        self.callback_outputs: dict[str, str] = {}
        self.outgoing_rids: list[str] = []
        self.enabled_names_by_turn: list[set[str]] = []
        self.pending_intent: TurnIntent | None = None
        self.projected_counts: list[int] = []
        self.first_fault: ProbeFault | None = None

    def record_fault(self, fault: ProbeFault) -> ProbeFault:
        if self.first_fault is None:
            self.first_fault = fault
        return fault

    def record_tool_output(self, tool_call_id: str, output: str) -> None:
        if (
            not isinstance(tool_call_id, str)
            or not tool_call_id.strip()
            or tool_call_id in self.callback_outputs
            or not isinstance(output, str)
        ):
            raise self.record_fault(
                ProbeFault(
                    "result",
                    len(self.initial),
                    "duplicate_or_invalid_callback_receipt",
                    turn=len(self.received),
                )
            )
        self.callback_outputs[tool_call_id] = output

    def _project(self) -> tuple[list[dict[str, Any]], set[int], set[int]]:
        result = copy.deepcopy(self.initial)
        fixable: set[int] = set()
        assistant_positions: set[int] = set()
        for turn_idx, resp in enumerate(self.received):
            message = resp["choices"][0]["message"]
            tcs = message.get("tool_calls") or []
            pos = len(result)
            if (
                not tcs
                or message.get("content") not in (None, "")
                or set(message) - {"role", "content", "reasoning_content", "tool_calls"}
            ):
                raise ProbeFault(
                    "echo", pos, "unsupported_assistant_reply", turn=turn_idx
                )
            row: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": call["type"],
                        "function": {
                            "name": call["function"]["name"],
                            "arguments": call["function"]["arguments"],
                        },
                    }
                    for call in tcs
                ],
            }
            if "reasoning_content" in message:
                if not isinstance(message["reasoning_content"], str):
                    raise ProbeFault(
                        "echo", pos, "non_string_reasoning_content", turn=turn_idx
                    )
                row["reasoning_content"] = message["reasoning_content"]
                fixable.add(pos)
            assistant_positions.add(pos)
            result.append(row)
            # Assemble strictly in issued tool_calls order, never completion order.
            for offset, call in enumerate(tcs, start=1):
                key = call["id"]
                if key not in self.callback_outputs:
                    raise ProbeFault(
                        "result",
                        pos + offset,
                        "missing_independent_tool_receipt",
                        turn=turn_idx,
                    )
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": key,
                        "content": self.callback_outputs[key],
                    }
                )
        return result, fixable, assistant_positions

    def prepare_turn(self, proposed: list[dict[str, Any]]) -> list[dict[str, Any]]:
        turn_idx = len(self.outgoing_rids)
        try:
            if self.pending_intent is not None or turn_idx != len(self.received):
                raise ProbeFault("history", -1, "out_of_order_sdk_send", turn=turn_idx)
            desired, fixable, assistant_positions = self._project()
            enabled = list(self.tool_resolver(turn_idx))
            choice = self.initial_tool_choice if turn_idx == 0 else None
            try:
                intent = freeze_sdk_turn(desired, enabled, tool_choice=choice)
            except IntentError as exc:
                raise ProbeFault(
                    exc.category, exc.position, "intent_freeze_failed", turn=turn_idx
                ) from exc
            if not isinstance(proposed, list):
                raise ProbeFault("history", -1, "invalid_proposed_messages", turn=turn_idx)
            actual = copy.deepcopy(proposed)
            restored = 0
            for idx, (act_msg, exp_msg) in enumerate(zip(actual, desired)):
                if idx in fixable and "reasoning_content" not in act_msg:
                    stripped = {
                        k: v for k, v in exp_msg.items() if k != "reasoning_content"
                    }
                    if _raw(act_msg) != _raw(stripped):
                        raise ProbeFault(
                            "echo", idx, "assistant_echo_drifted", turn=turn_idx
                        )
                    act_msg["reasoning_content"] = exp_msg["reasoning_content"]
                    restored += 1
                if _raw(act_msg) != _raw(exp_msg):
                    cat = (
                        "echo"
                        if idx in assistant_positions
                        else ("result" if exp_msg.get("role") == "tool" else "history")
                    )
                    raise ProbeFault(cat, idx, "message_mismatch", turn=turn_idx)
            if len(actual) != len(desired):
                pos = min(len(actual), len(desired))
                cat = (
                    "result"
                    if pos < len(desired) and desired[pos].get("role") == "tool"
                    else "history"
                )
                raise ProbeFault(cat, pos, "message_count_mismatch", turn=turn_idx)
            self.pending_intent = intent
            self.enabled_names_by_turn.append({tool.name for tool in enabled})
            self.projected_counts.append(restored)
            return actual
        except ProbeFault as fault:
            raise self.record_fault(fault)

    def bind_wire_request(
        self, probe_dir: Path, dispatch_row: dict[str, Any], raw_request: bytes
    ) -> None:
        turn_idx = len(self.outgoing_rids)
        rid = dispatch_row["request_id"]
        req_sha = sha(raw_request)
        try:
            if self.pending_intent is None:
                raise ProbeFault(
                    "schema",
                    -1,
                    "missing_pre_dispatch_intent",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                )
            try:
                checked = verify_request(self.pending_intent, raw_request)
            except IntentError as exc:
                raise ProbeFault(
                    exc.category,
                    exc.position,
                    "wire_intent_mismatch",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                ) from exc
            probe_dir.mkdir(parents=True, exist_ok=True)
            record(
                probe_dir / f"{rid}.turn.json",
                {
                    "schema": PROBE_SCHEMA,
                    "turn": turn_idx,
                    "decision_id": dispatch_row["decision_id"],
                    "request_id": rid,
                    "request_sha256": checked["request_sha256"],
                    "ordered_input_sha256": checked["ordered_input_sha256"],
                    "previous_response_sha256": (
                        self.received_shas[-1] if self.received_shas else None
                    ),
                    "projected_reasoning_fields": self.projected_counts[-1],
                    "designer_intent": dataclasses.asdict(self.pending_intent),
                },
            )
            self.outgoing_rids.append(rid)
            self.pending_intent = None
        except ProbeFault as fault:
            raise self.record_fault(fault)

    def inspect_wire_response(
        self, rid: str, status_code: int, raw_request: bytes, raw_response: bytes
    ) -> None:
        turn_idx = len(self.received)
        req_sha = sha(raw_request)
        resp_sha = sha(raw_response)
        try:
            if not self.outgoing_rids or self.outgoing_rids[-1] != rid:
                raise ProbeFault(
                    "service",
                    turn_idx,
                    "unbound_response_request_id",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                    response_sha256=resp_sha,
                )
            if status_code != 200:
                raise ProbeFault(
                    "bad_response",
                    turn_idx,
                    f"http_status_{status_code}",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                    response_sha256=resp_sha,
                )
            try:
                payload = json.loads(
                    raw_response.decode("utf-8"), object_pairs_hook=_unique_pairs
                )
            except (UnicodeDecodeError, ValueError) as exc:
                raise ProbeFault(
                    "bad_response",
                    turn_idx,
                    "invalid_response_json",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                    response_sha256=resp_sha,
                ) from exc
            choices = payload.get("choices") if isinstance(payload, dict) else None
            if (
                not isinstance(payload, dict)
                or payload.get("model") != ALIAS
                or not isinstance(payload.get("id"), str)
                or not payload["id"].strip()
                or not isinstance(choices, list)
                or len(choices) != 1
                or not isinstance(choices[0], dict)
                or choices[0].get("index") != 0
            ):
                raise ProbeFault(
                    "bad_response",
                    turn_idx,
                    "wrong_model_or_choice_envelope",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                    response_sha256=resp_sha,
                )
            finish = choices[0].get("finish_reason")
            message = choices[0].get("message")
            if finish not in ("tool_calls", "stop") or not isinstance(message, dict):
                raise ProbeFault(
                    "bad_response",
                    turn_idx,
                    f"finish_reason_{finish}",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                    response_sha256=resp_sha,
                )
            if (
                message.get("role") != "assistant"
                or set(message)
                - {"role", "content", "reasoning_content", "tool_calls"}
                or (
                    "reasoning_content" in message
                    and not isinstance(message["reasoning_content"], str)
                )
            ):
                raise ProbeFault(
                    "bad_response",
                    turn_idx,
                    "unsupported_response_message_fields",
                    turn=turn_idx,
                    request_id=rid,
                    request_sha256=req_sha,
                    response_sha256=resp_sha,
                )
            tcs = message.get("tool_calls") or []
            if finish == "tool_calls":
                # The native server may serialize absent text as "" or null.
                # Keep the wire bytes intact and never silently drop nonempty text.
                if (
                    not isinstance(tcs, list)
                    or not tcs
                    or message.get("content") not in (None, "")
                ):
                    raise ProbeFault(
                        "bad_response",
                        turn_idx,
                        "invalid_tool_call_turn",
                        turn=turn_idx,
                        request_id=rid,
                        request_sha256=req_sha,
                        response_sha256=resp_sha,
                    )
                batch_ids: list[str] = []
                enabled_names = self.enabled_names_by_turn[turn_idx]
                for call in tcs:
                    fn = call.get("function") if isinstance(call, dict) else None
                    cid = call.get("id") if isinstance(call, dict) else None
                    if (
                        not isinstance(call, dict)
                        or set(call) - {"id", "type", "function"}
                        or call.get("type") != "function"
                        or not isinstance(cid, str)
                        or not cid.strip()
                        or not isinstance(fn, dict)
                        or set(fn) != {"name", "arguments"}
                        or not isinstance(fn.get("name"), str)
                        or not isinstance(fn.get("arguments"), str)
                    ):
                        raise ProbeFault(
                            "bad_response",
                            turn_idx,
                            "malformed_tool_call_entry",
                            turn=turn_idx,
                            request_id=rid,
                            request_sha256=req_sha,
                            response_sha256=resp_sha,
                        )
                    if fn["name"] not in enabled_names:
                        raise ProbeFault(
                            "schema",
                            turn_idx,
                            "disabled_or_unknown_tool_called",
                            turn=turn_idx,
                            request_id=rid,
                            request_sha256=req_sha,
                            response_sha256=resp_sha,
                        )
                    try:
                        parsed_args = json.loads(
                            fn["arguments"], object_pairs_hook=_unique_pairs
                        )
                    except ValueError as exc:
                        raise ProbeFault(
                            "bad_response",
                            turn_idx,
                            "invalid_tool_call_json_arguments",
                            turn=turn_idx,
                            request_id=rid,
                            request_sha256=req_sha,
                            response_sha256=resp_sha,
                        ) from exc
                    if not isinstance(parsed_args, dict):
                        raise ProbeFault(
                            "bad_response",
                            turn_idx,
                            "non_object_tool_call_arguments",
                            turn=turn_idx,
                            request_id=rid,
                            request_sha256=req_sha,
                            response_sha256=resp_sha,
                        )
                    batch_ids.append(cid)
                if len(batch_ids) != len(set(batch_ids)) or any(
                    cid in self.used_call_ids for cid in batch_ids
                ):
                    raise ProbeFault(
                        "reused_id",
                        turn_idx,
                        "duplicate_or_historical_tool_call_id",
                        turn=turn_idx,
                        request_id=rid,
                        request_sha256=req_sha,
                        response_sha256=resp_sha,
                    )
                self.used_call_ids.update(batch_ids)
            else:
                content = message.get("content")
                if tcs or not isinstance(content, str) or not content.strip():
                    raise ProbeFault(
                        "bad_response",
                        turn_idx,
                        "empty_or_mixed_stop_turn",
                        turn=turn_idx,
                        request_id=rid,
                        request_sha256=req_sha,
                        response_sha256=resp_sha,
                    )
            self.received.append(payload)
            self.received_shas.append(resp_sha)
        except ProbeFault as fault:
            raise self.record_fault(fault)


def unwrap_probe_fault(error: BaseException) -> ProbeFault | None:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, ProbeFault):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def write_first_fault(
    path: Path,
    fault: ProbeFault,
    *,
    decision_id: str | None,
    consumed_requests: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Persist the exact first bad packet or pre-send fault without retrying."""
    payload = {
        "schema": PROBE_SCHEMA,
        "category": fault.category,
        "position": fault.position,
        "reason": fault.reason,
        "turn": fault.turn,
        "decision_id": decision_id,
        "request_id": fault.request_id,
        "request_sha256": fault.request_sha256,
        "response_sha256": fault.response_sha256,
        "consumed_requests": consumed_requests,
        "elapsed_seconds": elapsed_seconds,
        "retry_attempted": False,
        "denominator_preserved": True,
    }
    if not path.exists():
        record(path, payload)
    return payload


def _template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give the local template ordered argument objects on a private message copy."""
    projected = copy.deepcopy(messages)
    for position, message in enumerate(projected):
        for index, call in enumerate(message.get("tool_calls") or []):
            try:
                function = call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments, object_pairs_hook=_unique_pairs)
                if not isinstance(arguments, dict):
                    raise ValueError("expected a JSON object")
                # Also catches nested infinities from JSON exponents such as 1e400.
                _raw(arguments)
                function["arguments"] = arguments
            except (KeyError, TypeError, ValueError) as exc:
                raise ProbeFault(
                    "encoding", position, f"tool_calls[{index}].function.arguments: {exc}"
                ) from exc
    return projected


def _encode_two_view_metrics(
    processor_path: Path,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    raw_png_pair: list[bytes],
    params: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate TwoViewEncoder in transformers>=5 (.venv_dpo fallback when in .venv)."""
    template_messages = _template_messages(messages)
    tf_major = 0
    try:
        tf_major = int(metadata.version("transformers").split(".")[0])
    except (metadata.PackageNotFoundError, ValueError):
        tf_major = 0

    if tf_major >= 5:
        from PIL import Image

        from .encoding import TwoViewEncoder

        encoder = TwoViewEncoder(processor_path, ROOT, BUNDLE_SHA)
        pil_images = [
            Image.open(io.BytesIO(raw)).convert("RGB") for raw in raw_png_pair
        ]
        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            **params,
        }
        if tools:
            tpl_kwargs["tools"] = tools
        rendered = encoder.apply_chat_template(template_messages, **tpl_kwargs)
        batch = encoder(
            text=[rendered],
            images=pil_images,
            return_tensors="pt",
            add_special_tokens=False,
        )
        counts = batch["image_grid_thw"].prod(-1).tolist()
        pixels = [
            sha(chunk.detach().contiguous().cpu().numpy().tobytes())
            for chunk in batch["pixel_values"].split(counts)
        ]
        return {
            "prompt_tokens": int(batch["input_ids"].shape[1]),
            "prefix_sha256": sha(batch["input_ids"][0].contiguous().cpu().numpy().tobytes()),
            "image_grid_thw": batch["image_grid_thw"].tolist(),
            "pixel_sha256_order": pixels,
        }

    dpo_python = PROJECT / ".venv_dpo/bin/python"
    require(
        dpo_python.is_file(),
        "TokenizersBackend requires transformers>=5 (.venv_dpo/bin/python)",
    )
    helper = (
        "import base64, io, json, sys\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "from scenesmith.scene_expert.qwen4.contract import BUNDLE_SHA, ROOT, sha\n"
        "from scenesmith.scene_expert.qwen4.encoding import TwoViewEncoder\n"
        "req = json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
        "enc = TwoViewEncoder(Path(req['processor_path']), ROOT, BUNDLE_SHA)\n"
        "imgs = [Image.open(io.BytesIO(base64.b64decode(x))).convert('RGB') for x in req['images_b64']]\n"
        "kw = dict(tokenize=False, add_generation_prompt=True, **req['params'])\n"
        "if req['tools']: kw['tools'] = req['tools']\n"
        "rendered = enc.apply_chat_template(req['messages'], **kw)\n"
        "batch = enc(text=[rendered], images=imgs, return_tensors='pt', add_special_tokens=False)\n"
        "counts = batch['image_grid_thw'].prod(-1).tolist()\n"
        "pixels = [sha(c.detach().contiguous().cpu().numpy().tobytes()) for c in batch['pixel_values'].split(counts)]\n"
        "prefix = sha(batch['input_ids'][0].contiguous().cpu().numpy().tobytes())\n"
        "sys.stdout.write(json.dumps({'prompt_tokens': int(batch['input_ids'].shape[1]), 'prefix_sha256': prefix, 'image_grid_thw': batch['image_grid_thw'].tolist(), 'pixel_sha256_order': pixels}))\n"
    )
    sub_env = {
        **environment(),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": str(TREE),
    }
    payload = _raw(
        {
            "processor_path": str(processor_path),
            "messages": template_messages,
            "tools": tools,
            "images_b64": [
                base64.b64encode(raw).decode("ascii") for raw in raw_png_pair
            ],
            "params": params,
        }
    )
    completed = subprocess.run(
        [str(dpo_python), "-B", "-c", helper],
        input=payload,
        env=sub_env,
        capture_output=True,
        timeout=180,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            completed.stderr.decode("utf-8", errors="replace").strip()
            or f"TwoViewEncoder exited {completed.returncode}"
        )
    return json.loads(completed.stdout.decode("utf-8"))


def verify_context_budget(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    urls: list[str],
    *,
    reserve_tokens: int = 2048,
    processor_path: Path | None = None,
) -> dict[str, Any]:
    """Verify dual-view prompt fits inside 32,768 tokens without silent truncation."""
    from PIL import Image

    if reserve_tokens < 256 or reserve_tokens >= CONTEXT_LIMIT:
        raise ProbeFault("budget_exceeded", -1, "invalid_reserve_budget")
    raw_pngs = []
    view_sizes = []
    for idx, url in enumerate(urls):
        if not isinstance(url, str) or not url.startswith("data:image/png;base64,"):
            raise ProbeFault("encoding", idx, "expected_png_data_url")
        raw = base64.b64decode(url.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG":
                raise ProbeFault("encoding", idx, "non_png_observation")
            view_sizes.append(list(img.size))
        raw_pngs.append(raw)
    if len(raw_pngs) != 2:
        raise ProbeFault("encoding", -1, "expected_two_views")
    params = chat_template_kwargs_from_effort(
        effort("furniture", "designer"), ALIAS
    )["chat_template_kwargs"]
    if processor_path is not None:
        encoded = _encode_two_view_metrics(
            processor_path, messages, tools, raw_pngs, params
        )
        prompt_tokens = int(encoded["prompt_tokens"])
        grid = encoded["image_grid_thw"]
        exact = True
    else:
        # Conservative char/3 + 2x2304 image-grid lower/upper estimate when unstaged.
        text_bytes = sum(
            len(_raw(m))
            for m in messages
            if not isinstance(m.get("content"), list)
        ) + len(_raw(tools))
        for msg in messages:
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if part.get("type") == "text":
                        text_bytes += len(part.get("text", "").encode("utf-8"))
        prompt_tokens = (text_bytes // 3) + 4608 + 256
        grid = None
        exact = False
    remaining = CONTEXT_LIMIT - prompt_tokens
    if remaining < reserve_tokens:
        raise ProbeFault(
            "budget_exceeded",
            -1,
            f"prompt_tokens_{prompt_tokens}_leaves_{remaining}_below_{reserve_tokens}",
        )
    return {
        "context_limit": CONTEXT_LIMIT,
        "prompt_tokens": prompt_tokens,
        "reserve_tokens": reserve_tokens,
        "remaining_tokens": remaining,
        "exact_processor_count": exact,
        "image_grid_thw": grid,
        "view_resolutions": view_sizes,
    }


def _initial_context(
    events: list[dict],
    instructions: str,
    prompt: str,
    urls: list[str],
    tool_resolver: Callable,
    reserve_tokens: int,
    processor_path: Path | None,
) -> tuple:
    from agents import FunctionTool

    initial_messages = [
        {"content": instructions, "role": "system"},
        *_messages(events),
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}]
            + [
                {"type": "image_url", "image_url": {"url": u, "detail": "auto"}}
                for u in urls
            ],
        },
    ]
    first_tools = list(tool_resolver(0))
    if not first_tools or not all(isinstance(t, FunctionTool) for t in first_tools):
        raise ProbeFault("schema", 0, "expected_enabled_function_tools")
    first_tool_defs = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.params_json_schema,
                "strict": t.strict_json_schema,
            },
        }
        for t in first_tools
    ]
    budget = verify_context_budget(
        initial_messages,
        first_tool_defs,
        urls,
        reserve_tokens=reserve_tokens,
        processor_path=processor_path,
    )
    return initial_messages, first_tools, budget


async def run_structured_history_decision(
    output: Path,
    endpoint: str,
    *,
    case_id: str,
    instructions: str,
    events: list[dict[str, Any]],
    prompt: str,
    urls: list[str],
    tool_resolver: Callable[[int], list[Any]],
    max_turns: int = 3,
    reserve_tokens: int = 2048,
    processor_path: Path | None = None,
    initial_tool_choice: str | None = None,
    wire_mutator: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute one structured multi-turn Designer decision via real Agents SDK Runner."""
    from agents import (
        Agent,
        FunctionTool,
        ModelSettings,
        OpenAIChatCompletionsModel,
        RunConfig,
        Runner,
    )
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    started = time.monotonic()
    decision_id: str | None = None
    bridge: DesignerRunnerBridge | None = None
    try:
        sdk_history = _sdk_input_from_events(events)
        initial_messages, _, budget = _initial_context(
            events,
            instructions,
            prompt,
            urls,
            tool_resolver,
            reserve_tokens,
            processor_path,
        )
        bridge = DesignerRunnerBridge(
            initial_messages,
            tool_resolver,
            initial_tool_choice=initial_tool_choice,
        )
        probe_dir = output / "probe_turns"
        app_dir = output / "application_dispatch" / case_id
        hooks = async_dispatch_hooks()
        require(bool(hooks), "routing capture must be active before Runner launch")
        base_req_hooks = list(hooks["request"])
        base_resp_hooks = list(hooks["response"])

        async def on_request(request: Any) -> None:
            assert bridge is not None
            for fn in base_req_hooks:
                await fn(request)
            receipt = request.extensions.get(CAPTURE_SCHEMA)
            if receipt is not None:
                _, rid = receipt
                dispatch_row = _read_json(app_dir / f"{rid}.dispatch.json")
                bridge.bind_wire_request(probe_dir, dispatch_row, request.content)

        async def on_response(response: Any) -> None:
            assert bridge is not None
            for fn in base_resp_hooks:
                await fn(response)
            receipt = response.request.extensions.get(CAPTURE_SCHEMA)
            if receipt is not None:
                _, rid = receipt
                bridge.inspect_wire_response(
                    rid,
                    response.status_code,
                    response.request.content,
                    response.content,
                )

        params = chat_template_kwargs_from_effort(
            effort("furniture", "designer"), ALIAS
        )
        invocations_completed = 0

        def wrap_tool(tool: FunctionTool) -> FunctionTool:
            original = tool.on_invoke_tool

            async def wrapped(ctx: Any, raw_args: str) -> Any:
                nonlocal invocations_completed
                assert bridge is not None
                try:
                    res = await original(ctx, raw_args)
                    if (
                        isinstance(res, tuple)
                        and len(res) == 2
                        and (res[0] is None or isinstance(res[0], str))
                    ):
                        recorded, returned = res
                    else:
                        recorded = returned = res
                    if recorded is not None:
                        bridge.record_tool_output(ctx.tool_call_id, str(recorded))
                    return returned
                finally:
                    invocations_completed += 1

            return FunctionTool(
                name=tool.name,
                description=tool.description,
                params_json_schema=copy.deepcopy(tool.params_json_schema),
                on_invoke_tool=wrapped,
                strict_json_schema=tool.strict_json_schema,
                is_enabled=tool.is_enabled,
            )

        all_seen_tools: dict[str, FunctionTool] = {}
        for turn_idx in range(max_turns):
            for candidate in tool_resolver(turn_idx):
                if candidate.name not in all_seen_tools:
                    wt = wrap_tool(candidate)

                    def make_predicate(name: str) -> Callable[[Any, Any], bool]:
                        def _enabled(_ctx: Any, _agent: Any) -> bool:
                            assert bridge is not None
                            issued = sum(
                                len(r["choices"][0]["message"].get("tool_calls") or [])
                                for r in bridge.received
                            )
                            sdk_turn = (
                                max(0, len(bridge.received) - 1)
                                if invocations_completed < issued
                                else len(bridge.received)
                            )
                            names = {t.name for t in tool_resolver(sdk_turn)}
                            return name in names

                        return _enabled

                    wt.is_enabled = make_predicate(candidate.name)
                    all_seen_tools[candidate.name] = wt

        async with AsyncOpenAI(
            api_key="local",
            base_url=endpoint,
            max_retries=0,
            timeout=630,
            http_client=DefaultAsyncHttpxClient(
                event_hooks={"request": [on_request], "response": [on_response]},
                trust_env=False,
                timeout=630,
            ),
        ) as client:
            router = ReasoningPersistenceAsyncOpenAIClient(client=client)
            raw_create = router.chat.completions.create

            async def guarded_create(*args: Any, **kwargs: Any) -> Any:
                turn_idx = len(bridge.outgoing_rids)
                proposed = copy.deepcopy(kwargs["messages"])
                if wire_mutator is not None:
                    wire_mutator(turn_idx, kwargs)
                    proposed = copy.deepcopy(kwargs["messages"])
                kwargs["messages"] = bridge.prepare_turn(proposed)
                return await raw_create(*args, **kwargs)

            router.chat.completions.create = guarded_create  # type: ignore[method-assign]
            model = OpenAIChatCompletionsModel(model=ALIAS, openai_client=router)
            settings = (
                ModelSettings(tool_choice=initial_tool_choice, extra_body=params)
                if initial_tool_choice is not None
                else ModelSettings(extra_body=params)
            )
            agent = Agent(
                name="Furniture Designer Long History Probe",
                model=model,
                tools=list(all_seen_tools.values()),
                instructions=instructions,
                model_settings=settings,
            )
            content = [{"type": "input_text", "text": prompt}] + [
                {"type": "input_image", "image_url": url, "detail": "auto"}
                for url in urls
            ]
            with routed_invocation(
                output / "scene_000",
                stage="furniture",
                role="designer",
                event="request_design_change",
            ) as did:
                decision_id = did
                run_result = await Runner.run(
                    agent,
                    [*sdk_history, {"role": "user", "content": content}],
                    run_config=RunConfig(tracing_disabled=True),
                    max_turns=max_turns,
                )
    except BaseException as exc:
        fault = (
            bridge.first_fault if bridge is not None else None
        ) or unwrap_probe_fault(exc)
        received_count = len(bridge.received) if bridge is not None else 0
        consumed_count = len(bridge.outgoing_rids) if bridge is not None else 0
        if fault is None:
            fault = ProbeFault(
                "service",
                received_count,
                type(exc).__name__,
                turn=received_count,
            )
        write_first_fault(
            output / "first_fault.json",
            fault,
            decision_id=decision_id,
            consumed_requests=consumed_count,
            elapsed_seconds=time.monotonic() - started,
        )
        raise fault from exc

    if (
        not isinstance(run_result.final_output, str)
        or not run_result.final_output.strip()
        or len(bridge.outgoing_rids) != len(bridge.received)
    ):
        fault = ProbeFault(
            "bad_response",
            len(bridge.received),
            "missing_terminal_output",
            turn=len(bridge.received),
        )
        write_first_fault(
            output / "first_fault.json",
            fault,
            decision_id=decision_id,
            consumed_requests=len(bridge.outgoing_rids),
            elapsed_seconds=time.monotonic() - started,
        )
        raise fault

    report = {
        "schema": PROBE_SCHEMA,
        "mode": "structured_history",
        "decision_id": decision_id,
        "turns": len(bridge.outgoing_rids),
        "request_ids": list(bridge.outgoing_rids),
        "projected_reasoning_fields": list(bridge.projected_counts),
        "history_prefix_calls": len(bridge.history_call_ids),
        "executed_tool_calls": len(bridge.callback_outputs),
        "context_budget": budget,
        "answer_sha256": sha(run_result.final_output.encode("utf-8")),
        "elapsed_seconds": time.monotonic() - started,
        "retries": 0,
    }
    record(output / "probe_report.json", report)
    return report


def _parse_one_based_index(text: str) -> tuple[int | None, str]:
    cleaned = text.strip()
    if not cleaned:
        return None, "refusal"
    if cleaned in ("1", "2"):
        return int(cleaned), "exact"
    tokens = re.findall(r"\d+", cleaned)
    if len(tokens) == 1 and tokens[0] in ("1", "2") and len(cleaned) <= 8:
        return int(tokens[0]), "numeric"
    return None, "ambiguous"


async def run_view_order_probe(
    output: Path,
    endpoint: str,
    *,
    case_id: str,
    target_description: str,
    urls_ab: list[str],
    expected_ab_one_based: int,
    processor_path: Path | None = None,
) -> dict[str, Any]:
    """Run two isolated empty sessions swapping only image order (AB vs BA)."""
    from agents import (
        Agent,
        ModelSettings,
        OpenAIChatCompletionsModel,
        RunConfig,
        Runner,
    )
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    from PIL import Image

    from ..choice_fork import embedded_images

    started = time.monotonic()
    require(
        expected_ab_one_based in (1, 2)
        and isinstance(target_description, str)
        and target_description.strip()
        and len(urls_ab) == 2,
        "invalid view-order target or expected index",
    )
    for forbidden_hint in ("00_top", "01_side", ".png", "top_view", "side_view"):
        require(
            forbidden_hint not in target_description.casefold(),
            "view-order target description must not leak filename or camera hints",
        )
    hashes_ab = []
    sizes = []
    for url in urls_ab:
        require(url.startswith("data:image/png;base64,"), "expected raw PNG data URL")
        raw = base64.b64decode(url.split(",", 1)[1], validate=True)
        hashes_ab.append(sha(raw))
        with Image.open(io.BytesIO(raw)) as img:
            require(img.format == "PNG", "expected PNG format")
            sizes.append(img.size)
    require(
        len(set(hashes_ab)) == 2 and sizes[0] == sizes[1],
        "view_order requires two distinct same-resolution raw PNG views",
    )

    prompt = VIEW_ORDER_PROMPT_TEMPLATE.format(target=target_description.strip())
    params = chat_template_kwargs_from_effort(
        effort("furniture", "designer"), ALIAS
    )
    sessions_out: dict[str, Any] = {}
    orders = [("order_ab", list(urls_ab)), ("order_ba", [urls_ab[1], urls_ab[0]])]
    app_dir = output / "application_dispatch" / case_id
    journal_dir = output / "q8_private"
    try:
        for label, ordered_urls in orders:
            async with AsyncOpenAI(
                api_key="local",
                base_url=endpoint,
                max_retries=0,
                timeout=630,
                http_client=DefaultAsyncHttpxClient(
                    event_hooks=async_dispatch_hooks(),
                    trust_env=False,
                    timeout=630,
                ),
            ) as client:
                model = OpenAIChatCompletionsModel(
                    model=ALIAS,
                    openai_client=ReasoningPersistenceAsyncOpenAIClient(client=client),
                )
                agent = Agent(
                    name=f"View Order {label}",
                    model=model,
                    tools=[],
                    instructions=VIEW_ORDER_SYSTEM,
                    model_settings=ModelSettings(extra_body=params),
                )
                content = [{"type": "input_text", "text": prompt}] + [
                    {"type": "input_image", "image_url": u, "detail": "auto"}
                    for u in ordered_urls
                ]
                with routed_invocation(
                    output / "scene_000",
                    stage="furniture",
                    role="designer",
                    event=label,
                ) as did:
                    res = await Runner.run(
                        agent,
                        [{"role": "user", "content": content}],
                        run_config=RunConfig(tracing_disabled=True),
                        max_turns=1,
                    )
            ans_text = res.final_output if isinstance(res.final_output, str) else ""
            parsed_idx, parse_status = _parse_one_based_index(ans_text)
            expected_hashes = [
                sha(base64.b64decode(u.split(",", 1)[1], validate=True))
                for u in ordered_urls
            ]
            dispatches = [
                _read_json(p)
                for p in app_dir.glob("*.dispatch.json")
                if _read_json(p).get("decision_id") == did
            ]
            require(len(dispatches) == 1, "expected exactly one request per view-order session")
            rid = dispatches[0]["request_id"]
            wire_raw = (journal_dir / f"{rid}.request.bin").read_bytes()
            wire_body = json.loads(wire_raw.decode("utf-8"), object_pairs_hook=_unique_pairs)
            require(
                "tools" not in wire_body
                and len(wire_body["messages"]) == 2
                and wire_body["messages"][0]
                == {"role": "system", "content": VIEW_ORDER_SYSTEM},
                "unexpected wire envelope in view-order session",
            )
            wire_imgs = list(embedded_images(wire_body["messages"]))
            wire_hashes = [ref["sha256"] for _, _, ref in wire_imgs]
            require(
                wire_hashes == expected_hashes,
                "wire image order did not match requested session order",
            )
            pixel_digests = None
            if processor_path is not None:
                encoded = _encode_two_view_metrics(
                    processor_path,
                    wire_body["messages"],
                    None,
                    [img_bytes for _, img_bytes, _ in wire_imgs],
                    params["chat_template_kwargs"],
                )
                pixel_digests = encoded["pixel_sha256_order"]
            sessions_out[label] = {
                "decision_id": did,
                "request_id": rid,
                "request_sha256": sha(wire_raw),
                "image_sha256_order": wire_hashes,
                "pixel_sha256_order": pixel_digests,
                "parsed_index": parsed_idx,
                "parse_status": parse_status,
                "answer_sha256": sha(ans_text.encode("utf-8")),
            }
    except BaseException as exc:
        fault = ProbeFault("view_order", len(sessions_out), type(exc).__name__)
        write_first_fault(
            output / "first_fault.json",
            fault,
            decision_id=None,
            consumed_requests=len(sessions_out),
            elapsed_seconds=time.monotonic() - started,
        )
        raise fault from exc

    require(
        sessions_out["order_ab"]["image_sha256_order"]
        == sessions_out["order_ba"]["image_sha256_order"][::-1],
        "session image digests failed to invert",
    )
    if (
        sessions_out["order_ab"]["pixel_sha256_order"] is not None
        and sessions_out["order_ba"]["pixel_sha256_order"] is not None
    ):
        require(
            sessions_out["order_ab"]["pixel_sha256_order"]
            == sessions_out["order_ba"]["pixel_sha256_order"][::-1],
            "per-image float32 pixel digests failed to invert",
        )

    ans_ab = sessions_out["order_ab"]["parsed_index"]
    ans_ba = sessions_out["order_ba"]["parsed_index"]
    expected_ba = 3 - expected_ab_one_based
    if ans_ab is None or ans_ba is None:
        verdict = "refusal_or_ambiguous"
        passed = False
    elif ans_ab == ans_ba:
        verdict = "fixed_index_bias"
        passed = False
    elif ans_ab == expected_ab_one_based and ans_ba == expected_ba:
        verdict = "passed_inverted"
        passed = True
    else:
        verdict = "inverted_wrong_target"
        passed = False

    report = {
        "schema": PROBE_SCHEMA,
        "mode": "view_order",
        "resolution": list(sizes[0]),
        "expected": {"order_ab": expected_ab_one_based, "order_ba": expected_ba},
        "sessions": sessions_out,
        "verdict": verdict,
        "passed": passed,
        "outcomes": {
            "input_visibility_discriminated": passed,
            "action_correct": None,
            "native_execution_landed": None,
            "delivery_preserved": None,
        },
        "elapsed_seconds": time.monotonic() - started,
        "retries": 0,
    }
    record(output / "view_order_report.json", report)
    if not passed:
        write_first_fault(
            output / "first_fault.json",
            ProbeFault("view_order", -1, verdict),
            decision_id=sessions_out["order_ba"]["decision_id"],
            consumed_requests=2,
            elapsed_seconds=report["elapsed_seconds"],
        )
    return report


def _mount_sources() -> dict[str, str]:
    mounts: dict[str, str] = {}
    proc_mounts = Path("/proc/mounts")
    if proc_mounts.is_file():
        for line in proc_mounts.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 3:
                mounts[parts[1]] = f"{parts[0]} ({parts[2]})"
    return mounts


def inspect_dependencies(*, hash_weights: bool = False) -> dict[str, Any]:
    """Build a complete, read-only machine dependency manifest without starting Q8."""
    started = time.monotonic()
    runtime = _read_json(Path(__file__).with_name("runtime.json"))
    mounts = _mount_sources()

    # 1. Interpreter and container tools
    exe = Path(sys.executable)
    resolved_exe = exe.resolve() if exe.exists() else exe
    afs_python_backup = PROJECT / ".venv_dpo_python/bin/python3.11"
    pkg_names = (
        "openai",
        "openai-agents",
        "httpx",
        "psutil",
        "pillow",
        "pydantic",
        "numpy",
        "torch",
        "transformers",
        "tokenizers",
        "bpy",
        "drake",
        "trimesh",
        "open_clip_torch",
        "FlagEmbedding",
    )
    packages: dict[str, str | None] = {}
    for name in pkg_names:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    commands = {
        cmd: shutil.which(cmd)
        for cmd in (
            "nvidia-smi",
            "ldd",
            "xvfb-run",
            "Xvfb",
            "ffmpeg",
            "tar",
            "sha256sum",
        )
    }

    # 2. Server binary & dynamic shared libraries
    server_exists = SERVER.is_file()
    server_sha = file_sha(SERVER) if server_exists else None
    lib_rows: dict[str, Any] = {}
    ldd_ok = False
    if server_exists and commands["ldd"]:
        ldd_text = subprocess.check_output(
            ["ldd", str(SERVER)], env=environment(), text=True
        )
        found = {
            n: Path(p).resolve()
            for n, p in re.findall(r"^\s*(\S+) => (/\S+)", ldd_text, re.MULTILINE)
        }
        for name, expected_sha in runtime["dependencies"].items():
            resolved = found.get(name)
            actual_sha = (
                file_sha(resolved) if resolved is not None and resolved.is_file() else None
            )
            res_str = str(resolved) if resolved is not None else None
            if res_str and res_str.startswith(str(CUDA)):
                origin = "afs_venv_dpo_cu13"
            elif res_str and res_str in mounts:
                origin = f"host_driver_bind_mount:{mounts[res_str]}"
            else:
                origin = "container_image_os"
            lib_rows[name] = {
                "resolved_path": res_str,
                "bytes": resolved.stat().st_size if resolved and resolved.is_file() else None,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "matched": actual_sha == expected_sha,
                "origin": origin,
            }
        ldd_ok = (
            "not found" not in ldd_text
            and set(found) == set(runtime["dependencies"])
            and all(item["matched"] for item in lib_rows.values())
        )

    # 3. Q8_0 GGUF model & projector bundle
    spec = bundle()
    q8_parts = []
    q8_present = ROOT.is_dir() and ROOT.resolve() == ROOT
    exact_member_set = (
        {p.name for p in ROOT.iterdir()} == {p["name"] for p in spec["parts"]}
        if q8_present
        else False
    )
    for part in spec["parts"]:
        p = ROOT / part["name"]
        exists = p.is_file() and p.resolve() == p
        size = p.stat().st_size if exists else None
        part_sha = file_sha(p) if (exists and hash_weights) else None
        q8_parts.append(
            {
                "name": part["name"],
                "role": part["role"],
                "exists": exists,
                "expected_bytes": part["size"],
                "actual_bytes": size,
                "size_matched": size == part["size"],
                "expected_sha256": part["sha256"],
                "actual_sha256": part_sha,
                "sha256_checked": hash_weights,
            }
        )

    # 4. Staged processor & mapping runtime
    local_proc = TREE / "q4_processor/tokenizer-compat"
    staged_ok = False
    if local_proc.is_dir():
        from .processor import verify as verify_processor

        try:
            verify_processor(TREE, "q4_processor/tokenizer-compat")
            staged_ok = True
        except ValueError:
            staged_ok = False
    afs_reference_proc = (
        PROJECT / "tmp/sceneexpert_loop/a_export_ajADsx7f/src/q4_processor"
    )
    bge_weights = Path("/mnt/afs/task3_2/share_model/Memory/bge-m3/model.safetensors")

    # 5. Pinned runtime.json data assets
    asset_rows: dict[str, Any] = {}
    for raw_path, pin in runtime["assets"].items():
        p = Path(raw_path)
        exists = p.is_file()
        size = p.stat().st_size if exists else None
        digest_ok = (
            size == pin["bytes"] and file_sha(p) == pin["sha256"] if exists else False
        )
        asset_rows[raw_path] = {
            "exists": exists,
            "expected_bytes": pin["bytes"],
            "actual_bytes": size,
            "sha256_matched": digest_ok,
        }
    hssd_objects = (HSSD / "hssd-models/objects").is_dir()

    # 6. Storage, port, GPU visibility, and frozen 370 non-interference check
    free_bytes = shutil.disk_usage(TREE).free if TREE.exists() else 0
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", PORT))
        except OSError:
            port_free = False
        else:
            port_free = True
    cuda_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus: list[str] = []
    if cuda_mask != "" and commands["nvidia-smi"]:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=8,
            )
            gpus = [line.strip() for line in out.splitlines() if line.strip()]
        except ( subprocess.SubprocessError, OSError ):
            gpus = []

    frozen_370_root = PROJECT / "tmp/sceneexpert_loop/q8_20261214_0df3f8f/src"
    frozen_370_status: dict[str, Any] = {"present": frozen_370_root.is_dir()}
    if frozen_370_root.is_dir():
        plan_file = frozen_370_root / "control/PLAN.json"
        run_370 = "q8_dev370_20261214_0df3f8f_base"
        frozen_370_status.update(
            plan_sha256=file_sha(plan_file) if plan_file.is_file() else None,
            plan_matches_pin=(
                file_sha(plan_file) == LEGACY_370_PLAN_SHA
                if plan_file.is_file()
                else False
            ),
            untouched=not any(
                (frozen_370_root / rel).exists()
                for rel in (
                    "control/APPROVAL.json",
                    "control/ALLOCATION.json",
                    f"outputs/critic_probe/{run_370}",
                    f"tmp/acp_logs/{run_370}",
                )
            ),
        )

    ready_370_cpu = (
        server_sha == SERVER_SHA
        and ldd_ok
        and exact_member_set
        and all(p["size_matched"] for p in q8_parts)
        and hssd_objects
        and all(a["sha256_matched"] for a in asset_rows.values())
        and free_bytes >= FREE
        and port_free
        and frozen_370_status.get("plan_matches_pin", False)
        and frozen_370_status.get("untouched", False)
    )
    return {
        "schema": "scenersi.qwen4.dependency_manifest.v1",
        "profile": profile(),
        "interpreter": {
            "python_version": sys.version.split()[0],
            "executable": str(exe),
            "resolved_executable": str(resolved_exe),
            "resolved_on_container_root": not str(resolved_exe).startswith("/mnt/afs/"),
            "resolved_sha256": (
                file_sha(resolved_exe) if resolved_exe.is_file() else None
            ),
            "afs_python_backup_exists": afs_python_backup.is_file(),
            "afs_python_backup_sha256": (
                file_sha(afs_python_backup) if afs_python_backup.is_file() else None
            ),
            "packages": packages,
            "commands": commands,
        },
        "server_and_libraries": {
            "binary": str(SERVER),
            "expected_sha256": SERVER_SHA,
            "actual_sha256": server_sha,
            "cuda13_dir": str(CUDA),
            "ldd_all_matched": ldd_ok,
            "libraries": lib_rows,
        },
        "model_bundle": {
            "root": str(ROOT),
            "bundle_sha256": BUNDLE_SHA,
            "template_sha256": TEMPLATE_SHA,
            "exact_member_set": exact_member_set,
            "total_expected_bytes": sum(p["size"] for p in spec["parts"]),
            "parts": q8_parts,
        },
        "processor_and_mapping": {
            "expected_full_sha256": FULL_SHA,
            "expected_compat_sha256": COMPAT_SHA,
            "staged_in_current_tree": staged_ok,
            "afs_reference_source_exists": afs_reference_proc.is_dir(),
            "bge_m3_weights_exists": bge_weights.is_file(),
            "bge_m3_weights_bytes": (
                bge_weights.stat().st_size if bge_weights.is_file() else None
            ),
        },
        "data_assets": {
            "hssd_objects_dir": hssd_objects,
            "pinned_assets": asset_rows,
        },
        "resources_and_gates": {
            "tree": str(TREE),
            "free_bytes": free_bytes,
            "minimum_free_bytes": FREE,
            "free_space_ok": free_bytes >= FREE,
            "port": PORT,
            "loopback_port_free": port_free,
            "cuda_visible_devices_env": cuda_mask,
            "visible_gpus": gpus,
            "frozen_370": frozen_370_status,
            "cpu_side_370_dependencies_ready": ready_370_cpu,
            "model_started": False,
            "platform_queried": False,
            "elapsed_seconds": time.monotonic() - started,
        },
    }


def freeze_probe_plan(inputs: dict[str, Any]) -> dict[str, Any]:
    """Freeze a separate post-370 structured-history or view-order probe plan."""
    mode = inputs.get("mode")
    common = {"mode", "pair_id", "calibration_370_receipt"}
    specific = (
        {
            "case_id",
            "raw_row_sha256",
            "split",
            "render_manifest",
            "views",
            "structured_history",
            "instructions",
            "reserve_tokens",
            "processor_path",
            "expected_answer",
        }
        if mode == "structured_history"
        else {
            "case_id",
            "split",
            "render_manifest",
            "views",
            "target_description",
            "raw_row_sha256",
            "expected_ab_one_based",
        }
    )
    require(
        mode in PROBE_SCOPES
        and set(inputs) == common | specific
        and _safe_id(inputs["pair_id"])
        and inputs["pair_id"].startswith("q8_probe_")
        and inputs["split"] == "development",
        "invalid post-370 probe inputs",
    )
    return dict(
        inputs,
        schema_version=PROBE_SCHEMA,
        arm_order=["base"],
        profile=profile(),
        bundle=bundle(),
        source_sha256=digest(source()),
        replicas=1,
        restarts=0,
        gpu_count=1,
        minimum_free_bytes=FREE,
        hard_limit_sec=3600,
        port=PORT,
    )


def admit_probe(
    root: Path,
    plan: dict[str, Any],
    plan_sha: str,
    approval: dict[str, Any],
    allocation: dict[str, Any],
) -> None:
    """Require an approved 370 receipt PLUS fresh PI approval and ACP allocation."""
    calibration.verify(root,plan)
    require(
        approval.get("approved") is True
        and approval.get("training_authorized") is False
        and approval.get("authorized_arms") == ["base"]
        and approval.get("scope") == PROBE_SCOPES[plan["mode"]]
        and bool(str(approval.get("reviewer", "")).strip())
        and approval.get("plan_sha256") == plan_sha
        and approval.get("pair_id") == plan["pair_id"]
        and allocation.get("plan_sha256") == plan_sha
        and all(_safe_id(allocation[k]) for k in ("job_uid", "worker_uid"))
        and all(
            type(allocation.get(k)) is int and allocation[k] == plan[k]
            for k in ("replicas", "restarts", "gpu_count", "hard_limit_sec")
        ),
        "missing fresh PI probe approval or matching ACP allocation",
    )


def seal_probe_inventory(
    output: Path, case_id: str, session: dict[str, Any], *, offline: bool
) -> dict[str, Any]:
    """Seal single-decision Designer probe wire receipts without 5-stage role requirements."""
    report = _collect(output.resolve(), case_id, session)
    require(
        report["offline"] is offline
        and set(report["counts"]) <= {"furniture/designer", "repair"}
        and report["counts"].get("furniture/designer", 0) >= 1,
        "unexpected role routing or service mode in Designer probe",
    )
    record(output / "worker_inventory.json", report)
    return report


def _live_readonly_tools(hashes: list[str]) -> Callable[[int], list[Any]]:
    from agents import function_tool

    called: list[str] = []

    @function_tool(failure_error_function=None)
    def verify_views(top: int, side: int) -> str:
        """Read the two supplied observations by zero-based top and side indices."""
        require(
            not called and (top, side) == (0, 1),
            "wrong view indices or duplicate execution",
        )
        receipt = json.dumps(
            {"top": hashes[top], "side": hashes[side], "status": "verified"}
        )
        called.append(receipt)
        return receipt

    return lambda _turn: [verify_views]


def verify_probe_task(
    output: Path,
    inventory: dict,
    report: dict,
    urls: list[str],
    *,
    expected_answer: str | None = None,
) -> None:
    """Evaluate a sealed probe separately from transport and SDK completion."""
    from .probe import check_loop

    rows = inventory["index"]
    require(
        not (output / "first_fault.json").exists()
        and not list(output.glob("q8_private/*.failure.json"))
        and len(rows) == 2
        and [r["ordinal"] for r in rows] == [0, 1],
        "expected two fault-free requests",
    )
    exchanges = []
    for row in rows:
        pair = []
        for kind in ("request", "response"):
            path = output / "q8_private" / f"{row['request_id']}.{kind}.bin"
            raw = path.read_bytes()
            require(sha(raw) == row[kind + "_sha256"], "changed wire bytes")
            pair.append(json.loads(raw, object_pairs_hook=_unique_pairs))
        exchanges.append(pair)
    (first, reply), (second, end) = exchanges
    if report["mode"] == "view_order":
        require(
            report["passed"] is True
            and report["verdict"] == "passed_inverted"
            and rows[0]["decision_id"] != rows[1]["decision_id"],
            "failed view-order task",
        )
        for (request, response), order, views in zip(
            exchanges, ("order_ab", "order_ba"), (urls, urls[::-1]), strict=True
        ):
            actual = [
                p["image_url"]["url"]
                for p in request["messages"][-1]["content"]
                if p["type"] == "image_url"
            ]
            choice = response["choices"][0]
            require(
                actual == views
                and choice["finish_reason"] == "stop"
                and not choice["message"].get("tool_calls")
                and _parse_one_based_index(choice["message"]["content"])[0]
                == report["expected"][order],
                "view or answer drift",
            )
        return
    require(
        report["mode"] == "structured_history"
        and report["turns"] == 2
        and report["request_ids"] == [r["request_id"] for r in rows]
        and all(r["decision_id"] == report["decision_id"] for r in rows)
        and report["executed_tool_calls"] == 1
        and report["history_prefix_calls"] > 0
        and len(second["messages"]) == len(first["messages"]) + 2,
        "missing live loop",
    )
    hashes = [sha(base64.b64decode(u.split(",", 1)[1], validate=True)) for u in urls]
    receipt = json.dumps(dict(top=hashes[0], side=hashes[1], status="verified"))
    answer = end["choices"][0]["message"]["content"]
    require(
        isinstance(expected_answer, str)
        and expected_answer.strip()
        and answer == expected_answer
        and sha(answer.encode()) == report["answer_sha256"],
        "terminal answer mismatch",
    )
    check_loop(exchanges, urls, receipt, answer)
    call = reply["choices"][0]["message"]["tool_calls"][0]
    args = json.loads(call["function"]["arguments"], object_pairs_hook=_unique_pairs)
    require(
        all(type(v) is int for v in args.values())
        and all(
            t.get("id") != call["id"]
            for m in first["messages"]
            for t in (m.get("tool_calls") or [])
        ),
        "invalid indices or reused call ID",
    )


def _probe_inputs(plan: dict, *, metrics:dict|None=None) -> tuple:
    """Verify the actual selected source, images and context before opening a service."""
    from scenesmith.scene_expert.group_census import SOURCE, official_rows, row_sha256

    (row,) = (x for x in official_rows(TREE / SOURCE) if x["ID"] == plan["case_id"])
    require(
        row_sha256(row) == plan["raw_row_sha256"]
        and int(row["ID"]) > 100
        and row["Difficulty"].lower() == "hard"
        and plan["split"] == "development",
        "invalid probe assignment",
    )
    views = _verified_file(TREE, plan["render_manifest"])
    urls = images(views.parent, plan["render_manifest"]["sha256"], plan["views"])
    hashes = [sha(base64.b64decode(u.split(",", 1)[1], validate=True)) for u in urls]
    require(len(set(hashes)) == len(hashes) == 2, "duplicate views")
    if plan["mode"] == "view_order":
        require(
            type(plan["expected_ab_one_based"]) is int
            and plan["expected_ab_one_based"] in (1, 2)
            and plan["target_description"].strip(),
            "view-order target",
        )
        return urls, hashes, row, None, None
    events = json.loads(
        _verified_file(TREE, plan["structured_history"]).read_bytes(),
        object_pairs_hook=_unique_pairs,
    )
    from .processor import verify as verify_processor

    verify_processor(TREE, plan["processor_path"])
    proc = (TREE / plan["processor_path"]).resolve(strict=True)
    require(
        proc.is_relative_to(TREE)
        and type(plan["reserve_tokens"]) is int
        and plan["reserve_tokens"] > 0
        and plan["instructions"].strip()
        and plan["expected_answer"].strip()
        and any(m.get("tool_calls") for m in _messages(events)),
        "missing probe inputs",
    )
    _sdk_input_from_events(events)
    _, _, budget = _initial_context(
        events,
        plan["instructions"],
        row["Description"],
        urls,
        _live_readonly_tools(hashes),
        plan["reserve_tokens"],
        proc,
    )
    require(budget["exact_processor_count"], "processor required")
    if metrics is not None:
        metrics.update(budget)
    return urls, hashes, row, events, proc


def run_live_probe(
    plan: dict[str, Any],
    plan_sha: str,
    allocation: dict[str, Any],
    output: Path,
    log: Path,
) -> None:
    """Execute one approved post-370 live GPU probe and stop on first fault."""

    started = time.monotonic()
    session = identity(uuid4().hex, plan_sha)
    case_id = "long_probe"
    terminal: dict[str, Any] = {
        "identity": session,
        "status": "failed",
        "mode": plan["mode"],
        "attempts": 1,
    }
    log.mkdir(parents=True, exist_ok=False)
    try:
        record(log / "plan.json", plan)
        record(log / "allocation.json", allocation)
        output.mkdir(parents=True, exist_ok=False)
        urls, hashes, row, events, proc_path = _probe_inputs(plan)
        view_dir = output / "q8_calibration_views"
        view_dir.mkdir()
        for name, url in zip(("00_top.png", "01_side.png"), urls, strict=True):
            with (view_dir / name).open("xb") as stream:
                stream.write(base64.b64decode(url.split(",", 1)[1], validate=True))
        with (
            owned_service(log, plan["port"], session) as (client, verify),
            gateway(output, case_id, session, client, verify) as endpoint,
        ):
            launch = {
                "schema_version": SCHEMA,
                "arm": "base",
                "plan_sha256": plan_sha,
                "identity": session,
                "endpoint": endpoint,
                "job_uid": allocation["job_uid"],
                "worker_uid": allocation["worker_uid"],
                "dispatch_capture": {
                    "schema_version": CAPTURE_SCHEMA,
                    "cases_by_scene": {"scene_000": case_id},
                },
            }
            record(output / "policy_run_receipt.json", launch)
            os.environ["SCENEEXPERT_ROUTING_CAPTURE_ROOT"] = str(output)
            if plan["mode"] == "structured_history":
                report = asyncio.run(
                    run_structured_history_decision(
                        output,
                        endpoint,
                        case_id=case_id,
                        instructions=plan["instructions"],
                        events=events,
                        prompt=row["Description"],
                        urls=urls,
                        tool_resolver=_live_readonly_tools(hashes),
                        max_turns=2,
                        reserve_tokens=int(plan["reserve_tokens"]),
                        processor_path=proc_path,
                    )
                )
            else:
                report = asyncio.run(
                    run_view_order_probe(
                        output,
                        endpoint,
                        case_id=case_id,
                        target_description=plan["target_description"],
                        urls_ab=urls,
                        expected_ab_one_based=int(plan["expected_ab_one_based"]),
                    )
                )
        inv = seal_probe_inventory(output, case_id, session, offline=False)
        validate_receipt(_read_json(log / "service.json"), session, plan["port"])
        require(
            inv["service_sha256"] == file_sha(log / "service.json")
            and digest(source()) == plan["source_sha256"],
            "service receipt or runtime source drifted",
        )
        terminal["wire_verified"] = True
        terminal["task_passed"] = False
        try:
            verify_probe_task(
                output, inv, report, urls, expected_answer=plan.get("expected_answer")
            )
        except Exception as exc:
            terminal["task_fault"] = type(exc).__name__
            raise
        terminal["task_passed"] = True
        terminal["status"] = "task_verified_pending_review"
    finally:
        terminal["elapsed_seconds"] = time.monotonic() - started
        terminal["attempted_requests"] = len(
            list(output.glob("application_dispatch/*/*.dispatch.json"))
        )
        terminal["first_fault_present"] = (output / "first_fault.json").is_file()
        terminal["worker_failures"] = len(
            list(output.glob("q8_private/*.failure.json"))
        )
        record(log / "exit_status.json", terminal)


def main() -> None:
    """Zero-Git CLI entry point for dependency audit, preflight, run and pack."""
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["depcheck", "freeze", "preflight", "run", "pack"]
    )
    parser.add_argument("plan", type=Path, nargs="?")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--hash-weights", action="store_true")
    args = parser.parse_args()

    if args.action == "depcheck":
        manifest = inspect_dependencies(hash_weights=args.hash_weights)
        if args.output_json is not None:
            record(args.output_json, manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    if args.action == "freeze":
        require(args.plan is not None and args.inputs is not None, "plan and inputs required")
        record(args.plan, freeze_probe_plan(_read_json(args.inputs)))
        print(file_sha(args.plan))
        return

    require(args.plan is not None, "plan path required")
    raw = args.plan.read_bytes()
    plan, plan_sha = json.loads(raw), sha(raw)
    require(
        plan.get("schema_version") == PROBE_SCHEMA
        and _safe_id(plan["pair_id"])
        and plan["pair_id"].startswith("q8_probe_"),
        "invalid probe plan",
    )
    run_id = plan["pair_id"] + "_base"
    output = TREE / "outputs/critic_probe" / run_id
    log = TREE / "tmp/acp_logs" / run_id

    if args.action == "pack":
        from scenesmith.scene_expert.review_package import (
            package_results,
            verify_package,
        )

        require(
            args.archive is not None and _read_json(log / "plan.json") == plan,
            "archive path and matching log/plan.json required",
        )
        package_results(
            project_root=TREE,
            run_id=run_id,
            output=args.archive,
            collection_root=output,
            log_root=log,
            max_file_bytes=16 << 20,
            max_total_bytes=96 << 20,
            require_final_views=False,
            plan=None,
        )
        verify_package(args.archive, plan=None, project_root=TREE)
        print(file_sha(args.archive))
        return

    generated = {
        "schema_version",
        "arm_order",
        "profile",
        "bundle",
        "source_sha256",
        "replicas",
        "restarts",
        "gpu_count",
        "minimum_free_bytes",
        "hard_limit_sec",
        "port",
    }
    require(
        digest(freeze_probe_plan({k: v for k, v in plan.items() if k not in generated}))
        == digest(plan),
        "frozen probe profile, code or input drift",
    )
    require(not output.exists() and not log.exists(), "probe run ID already consumed")
    require(shutil.disk_usage(TREE).free >= FREE, "output reserve exhausted")
    history,request=calibration.verify(TREE,plan)
    processor=plan.get("processor_path","q4_processor/tokenizer-compat")
    require(processor=="q4_processor/tokenizer-compat","unreviewed processor path")
    native=calibration.native_check(TREE/processor,history,request)
    if args.action == "preflight":
        budget={}
        _probe_inputs(plan,metrics=budget)
        check_files(ROOT, bundle())
        print(
            json.dumps(
                {
                    "plan_sha256": plan_sha,
                    "mode": plan["mode"],
                    "launch": False,
                    "calibration_verified": True,"budget":budget,"native":native,"weights_verified":True,
                }
            )
        )
        return

    require(
        args.approval is not None and args.allocation is not None,
        "approval and allocation required for live probe",
    )
    allocation = _read_json(args.allocation)
    admit_probe(TREE, plan, plan_sha, _read_json(args.approval), allocation)
    sizes = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).split()
    require(
        len(sizes) == 1 and int(sizes[0]) >= 76000, "one 80GB-class GPU required"
    )
    check_files(ROOT, bundle())
    run_live_probe(plan, plan_sha, allocation, output, log)


if __name__ == "__main__":
    main()
