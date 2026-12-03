import asyncio
import base64
import contextvars
import json
import logging
import os
import re
import sqlite3
import threading
import time
from uuid import uuid4

from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np

from openai import APIConnectionError, AsyncOpenAI, Omit, OpenAI
from PIL import Image

from scenesmith.agent_utils.thinking import openrouter_extra_body
from scenesmith.utils.tool_response_integrity import (
    ToolResponseIntegrityError,
    validate_tool_response,
)

console_logger = logging.getLogger(__name__)

_VALID_PERSISTENCE_PROVIDERS = {
    "qwen",
    "openrouter",
    "openai",
    "auto",
    "disabled",
}
_reasoning_persistence_enabled = False
_reasoning_persistence_provider = "disabled"


def resolve_reasoning_provider(
    provider: str,
    *,
    model_id: str | None,
    base_url: str | None,
) -> str:
    """Resolve the provider contract used for reasoning requests/responses."""
    normalized = str(provider or "disabled").strip().lower()
    if normalized not in _VALID_PERSISTENCE_PROVIDERS:
        console_logger.warning(
            "Unknown reasoning provider %r; disabling provider-specific handling",
            provider,
        )
        return "disabled"
    if normalized != "auto":
        return normalized

    url = str(base_url or "").strip().lower()
    model = str(model_id or "").strip().lower()
    if "openrouter.ai" in url:
        return "openrouter"
    if "api.openai.com" in url:
        return "openai"
    if "qwen" in model:
        return "qwen"
    model_leaf = model.rsplit("/", 1)[-1]
    if model_leaf.startswith("gpt-") or re.match(r"^o\d", model_leaf):
        return "openai"

    console_logger.warning(
        "Could not unambiguously infer reasoning provider "
        "(model=%r, base_url=%r); disabling provider-specific handling",
        model_id,
        base_url,
    )
    return "disabled"


def configure_reasoning_persistence(
    *,
    enabled: bool,
    provider: str,
    model_id: str | None = None,
    base_url: str | None = None,
) -> str:
    """Configure process-wide passive reasoning persistence.

    This setting only selects how already-returned responses are parsed and
    which SQLite table receives them. It never changes model request arguments.

    Returns:
        The resolved provider name.
    """
    global _reasoning_persistence_enabled
    global _reasoning_persistence_provider

    resolved = resolve_reasoning_provider(
        provider,
        model_id=model_id,
        base_url=base_url,
    )
    _reasoning_persistence_enabled = bool(enabled) and resolved != "disabled"
    _reasoning_persistence_provider = (
        resolved if _reasoning_persistence_enabled else "disabled"
    )
    console_logger.info(
        "Reasoning persistence: enabled=%s provider=%s",
        _reasoning_persistence_enabled,
        _reasoning_persistence_provider,
    )
    return _reasoning_persistence_provider


def reasoning_persistence_enabled() -> bool:
    return _reasoning_persistence_enabled


def reasoning_persistence_provider() -> str:
    return _reasoning_persistence_provider


def should_use_reasoning_stream() -> bool:
    """Check if streaming should be used to capture reasoning artifacts.

    Controlled by SCENEEXPERT_REASONING_STREAM environment variable:
    - "true": always use streaming
    - "false": never use streaming
    - "auto" or unset: auto-detect based on provider/model (default: false)

    Currently only OpenRouter GPT-5.6 Luna Pro requires streaming to get reasoning.
    """
    env_value = os.environ.get("SCENEEXPERT_REASONING_STREAM", "false").strip().lower()
    if env_value in ("true", "1", "yes", "on"):
        return True
    if env_value in ("false", "0", "no", "off"):
        return False
    # "auto" mode: could add model-specific detection here
    return False


def should_use_chat_completions_stream() -> bool:
    """Return whether non-streaming Chat Completions should use SSE transport.

    The library default stays disabled so unrelated callers retain their
    existing transport contract. Operational runners can opt in with
    SCENEEXPERT_CHAT_COMPLETIONS_STREAM. Invalid values fail before a request
    is sent instead of silently selecting the wrong timeout behavior.
    """
    raw_value = os.environ.get("SCENEEXPERT_CHAT_COMPLETIONS_STREAM", "false")
    normalized = raw_value.strip().lower()
    if normalized in ("true", "1", "yes", "y", "on"):
        return True
    if normalized in ("false", "0", "no", "n", "off", ""):
        return False
    raise ValueError(
        "SCENEEXPERT_CHAT_COMPLETIONS_STREAM must be true or false; "
        f"got {raw_value!r}"
    )


@dataclass(frozen=True)
class ReasoningPersistenceContext:
    """Active Agent session whose response artifacts should be persisted."""

    session_id: str
    db_path: Path


@dataclass(frozen=True)
class QwenThinkingRecord:
    thinking: str
    content_preview: str | None


@dataclass(frozen=True)
class OnlineReasoningRecord:
    provider: str
    source_type: str
    model: str | None
    response_id: str | None
    summary: str | None
    raw_json: str
    content_preview: str | None
    metadata_json: str | None


_reasoning_persistence_ctx: contextvars.ContextVar[
    ReasoningPersistenceContext | None
] = contextvars.ContextVar("_reasoning_persistence_ctx", default=None)

_initialized_schema_keys: set[tuple[Path, str]] = set()
_initialized_schema_keys_lock = threading.Lock()
_SQLITE_TIMEOUT_SECONDS = 1.0

_QWEN_THINKING_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_thinking (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT    NOT NULL,
    thinking        TEXT    NOT NULL,
    content_preview TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""

_ONLINE_REASONING_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_reasoning_artifacts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT    NOT NULL,
    provider        TEXT    NOT NULL,
    source_type     TEXT    NOT NULL,
    model           TEXT,
    response_id     TEXT,
    summary         TEXT,
    raw_json        TEXT,
    content_preview TEXT,
    metadata_json   TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""


def _connect_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=_SQLITE_TIMEOUT_SECONDS)
    conn.execute(f"PRAGMA busy_timeout={int(_SQLITE_TIMEOUT_SECONDS * 1000)}")
    return conn


def _ensure_reasoning_schema(db_path: Path, provider: str) -> None:
    """Best-effort idempotent schema creation; never raises."""
    schema_provider = "qwen" if provider == "qwen" else "online"
    key = (db_path, schema_provider)
    with _initialized_schema_keys_lock:
        if key in _initialized_schema_keys:
            return
        try:
            with _connect_sqlite(db_path) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    _QWEN_THINKING_SCHEMA
                    if provider == "qwen"
                    else _ONLINE_REASONING_SCHEMA
                )
                conn.commit()
            _initialized_schema_keys.add(key)
        except Exception as exc:
            console_logger.warning(
                "Failed to initialize reasoning persistence schema (%s): %s",
                db_path,
                exc,
            )


@asynccontextmanager
async def reasoning_persistence_context(
    session_id: str,
    db_path: str | Path | None,
) -> AsyncIterator[None]:
    """Scope passive response persistence to one Agent session.

    ContextVar values are isolated per asyncio Task and copied into
    ``asyncio.to_thread`` calls. Missing or in-memory paths are no-ops.
    """
    provider = reasoning_persistence_provider()
    if db_path is None or str(db_path) == ":memory:":
        yield
        return

    path = Path(db_path)
    # These are tiny, bounded SQLite operations (1s busy timeout). Running them
    # inline avoids an observed CPython/Blender runtime failure where
    # ``asyncio.to_thread`` completes the worker call but never wakes the loop.
    if reasoning_persistence_enabled() and provider != "disabled":
        _ensure_reasoning_schema(path, provider)
    token = _reasoning_persistence_ctx.set(
        ReasoningPersistenceContext(session_id=session_id, db_path=path)
    )
    try:
        yield
    finally:
        _reasoning_persistence_ctx.reset(token)


def _read_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _to_jsonable(model_dump())
    if hasattr(value, "__dict__"):
        return {
            key: _to_jsonable(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(_to_jsonable(value), ensure_ascii=False, sort_keys=True)


def _extract_readable_text(value: Any) -> str | None:
    """Best-effort extraction of readable text from reasoning detail objects."""
    jsonable = _to_jsonable(value)
    parts: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for key in ("summary", "text", "content"):
                child = item.get(key)
                if isinstance(child, str) and child.strip():
                    parts.append(child.strip())
                elif isinstance(child, (dict, list)):
                    visit(child)
            for key, child in item.items():
                if key not in {"summary", "text", "content"} and isinstance(
                    child, (dict, list)
                ):
                    visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, str) and item.strip():
            parts.append(item.strip())

    visit(jsonable)
    if not parts:
        return None
    return "\n".join(dict.fromkeys(parts))


def _has_meaningful_artifact(value: Any) -> bool:
    """Return whether a provider field contains a non-empty artifact."""
    jsonable = _to_jsonable(value)
    if jsonable is None:
        return False
    if isinstance(jsonable, str):
        return bool(jsonable.strip())
    if isinstance(jsonable, (int, float, bool)):
        return True
    if isinstance(jsonable, list):
        return any(_has_meaningful_artifact(item) for item in jsonable)
    if isinstance(jsonable, dict):
        return any(_has_meaningful_artifact(item) for item in jsonable.values())
    return False


def _content_preview(content: Any, limit: int = 200) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content[:limit]
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = _read_field(item, "text")
            if not isinstance(text, str):
                text = _read_field(item, "content")
            if isinstance(text, str):
                parts.append(text)
        if parts:
            return " ".join(parts)[:limit]
    try:
        return _json_dumps(content)[:limit]
    except Exception:
        return None


def extract_qwen_thinking(message: Any) -> str | None:
    """Extract Qwen thinking without mutating the response message."""
    for field in ("reasoning", "reasoning_content"):
        value = _read_field(message, field)
        if isinstance(value, str) and value.strip():
            return value.strip()

    content = _read_field(message, "content")
    if not isinstance(content, str) or "</think>" not in content:
        return None
    head = content.split("</think>", 1)[0]
    cleaned = re.sub(r"^\s*<think>\s*", "", head, flags=re.DOTALL).strip()
    return cleaned or None


def _extract_qwen_chat_records(response: Any) -> list[QwenThinkingRecord]:
    records: list[QwenThinkingRecord] = []
    for choice in _read_field(response, "choices", []) or []:
        message = _read_field(choice, "message")
        if message is None:
            continue
        thinking = extract_qwen_thinking(message)
        if not thinking:
            continue
        records.append(
            QwenThinkingRecord(
                thinking=thinking,
                content_preview=_content_preview(_read_field(message, "content")),
            )
        )
    return records


def _extract_online_chat_records(
    response: Any,
    provider: str,
) -> list[OnlineReasoningRecord]:
    records: list[OnlineReasoningRecord] = []
    response_id = _read_field(response, "id")
    model = _read_field(response, "model")
    for fallback_index, choice in enumerate(_read_field(response, "choices", []) or []):
        message = _read_field(choice, "message")
        if message is None:
            continue
        reasoning = _read_field(message, "reasoning")
        reasoning_content = _read_field(message, "reasoning_content")
        reasoning_details = _read_field(message, "reasoning_details")
        if (
            not _has_meaningful_artifact(reasoning)
            and not _has_meaningful_artifact(reasoning_content)
            and not _has_meaningful_artifact(reasoning_details)
        ):
            continue

        summary = (
            reasoning.strip()
            if isinstance(reasoning, str) and reasoning.strip()
            else (
                reasoning_content.strip()
                if isinstance(reasoning_content, str) and reasoning_content.strip()
                else _extract_readable_text(reasoning_details)
            )
        )
        raw_json = _json_dumps(
            {
                "reasoning": reasoning,
                "reasoning_content": reasoning_content,
                "reasoning_details": reasoning_details,
            }
        )
        if summary is None and raw_json in ("", "null", "{}"):
            continue
        message_jsonable = _to_jsonable(message)
        metadata_json = _json_dumps(
            {
                "choice_index": _read_field(choice, "index", fallback_index),
                "finish_reason": _read_field(choice, "finish_reason"),
                "native_finish_reason": _read_field(choice, "native_finish_reason"),
                "message_keys": (
                    sorted(message_jsonable.keys())
                    if isinstance(message_jsonable, dict)
                    else []
                ),
            }
        )
        records.append(
            OnlineReasoningRecord(
                provider=provider,
                source_type=(
                    f"{provider}_reasoning_details"
                    if reasoning_details is not None
                    else (
                        f"{provider}_reasoning"
                        if reasoning is not None
                        else f"{provider}_reasoning_content"
                    )
                ),
                model=model,
                response_id=response_id,
                summary=summary,
                raw_json=raw_json,
                content_preview=_content_preview(_read_field(message, "content")),
                metadata_json=metadata_json,
            )
        )
    return records


def _extract_online_responses_records(
    response: Any,
    provider: str,
) -> list[OnlineReasoningRecord]:
    records: list[OnlineReasoningRecord] = []
    response_id = _read_field(response, "id")
    model = _read_field(response, "model")
    for fallback_index, item in enumerate(_read_field(response, "output", []) or []):
        item_type = str(_read_field(item, "type", "") or "").lower()
        if "reasoning" not in item_type:
            continue
        summary_value = _read_field(item, "summary")
        if summary_value is None:
            summary_value = _read_field(item, "summary_text")
        summary = _extract_readable_text(summary_value)
        raw_json = _json_dumps(item)
        if summary is None and raw_json in ("", "null", "{}"):
            continue
        records.append(
            OnlineReasoningRecord(
                provider=provider,
                source_type=f"{provider}_responses_reasoning",
                model=model,
                response_id=response_id,
                summary=summary,
                raw_json=raw_json,
                content_preview=_content_preview(_read_field(response, "output_text")),
                metadata_json=_json_dumps(
                    {
                        "output_index": fallback_index,
                        "item_type": item_type,
                    }
                ),
            )
        )
    return records


def _extract_records(
    response: Any,
    *,
    api_kind: str,
    capture_online: bool,
) -> tuple[list[QwenThinkingRecord], list[OnlineReasoningRecord]]:
    provider = reasoning_persistence_provider()
    if provider == "qwen":
        if api_kind != "chat":
            return [], []
        return _extract_qwen_chat_records(response), []
    if provider in {"openrouter", "openai"} and capture_online:
        if api_kind == "responses":
            return [], _extract_online_responses_records(response, provider)
        return [], _extract_online_chat_records(response, provider)
    return [], []


def _write_qwen_records(
    db_path: Path,
    session_id: str,
    records: list[QwenThinkingRecord],
) -> None:
    if not records:
        return
    try:
        _ensure_reasoning_schema(db_path, "qwen")
        with _connect_sqlite(db_path) as conn:
            conn.executemany(
                "INSERT INTO agent_thinking "
                "(session_id, thinking, content_preview) VALUES (?, ?, ?)",
                [
                    (session_id, record.thinking, record.content_preview)
                    for record in records
                    if record.thinking.strip()
                ],
            )
            conn.commit()
    except Exception as exc:
        console_logger.warning("Failed to write Qwen thinking artifact: %s", exc)


def _write_online_records(
    db_path: Path,
    session_id: str,
    records: list[OnlineReasoningRecord],
) -> None:
    if not records:
        return
    try:
        _ensure_reasoning_schema(db_path, "online")
        with _connect_sqlite(db_path) as conn:
            conn.executemany(
                """
                INSERT INTO agent_reasoning_artifacts (
                    session_id, provider, source_type, model, response_id,
                    summary, raw_json, content_preview, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        record.provider,
                        record.source_type,
                        record.model,
                        record.response_id,
                        record.summary,
                        record.raw_json,
                        record.content_preview,
                        record.metadata_json,
                    )
                    for record in records
                    if record.summary is not None
                    or record.raw_json not in ("", "null", "{}")
                ],
            )
            conn.commit()
    except Exception as exc:
        console_logger.warning("Failed to write online reasoning artifact: %s", exc)


def _persist_response_sync(
    response: Any,
    *,
    api_kind: str,
    session_id_override: str | None,
    capture_online: bool,
) -> None:
    """Best-effort synchronous response persistence; never raises."""
    try:
        ctx = _reasoning_persistence_ctx.get()
        if (
            ctx is None
            or not reasoning_persistence_enabled()
            or reasoning_persistence_provider() == "disabled"
        ):
            return
        qwen_records, online_records = _extract_records(
            response,
            api_kind=api_kind,
            capture_online=capture_online,
        )
        session_id = session_id_override or ctx.session_id
        if qwen_records:
            _write_qwen_records(ctx.db_path, session_id, qwen_records)
        if online_records:
            _write_online_records(ctx.db_path, session_id, online_records)
    except Exception as exc:
        console_logger.warning("Reasoning persistence hook failed: %s", exc)


async def _persist_response_async(
    response: Any,
    *,
    api_kind: str,
    session_id_override: str | None,
    capture_online: bool,
) -> None:
    """Best-effort async response persistence with bounded SQLite writes."""
    try:
        ctx = _reasoning_persistence_ctx.get()
        if (
            ctx is None
            or not reasoning_persistence_enabled()
            or reasoning_persistence_provider() == "disabled"
        ):
            return
        qwen_records, online_records = _extract_records(
            response,
            api_kind=api_kind,
            capture_online=capture_online,
        )
        session_id = session_id_override or ctx.session_id
        if qwen_records:
            _write_qwen_records(ctx.db_path, session_id, qwen_records)
        if online_records:
            _write_online_records(ctx.db_path, session_id, online_records)
    except Exception as exc:
        console_logger.warning("Reasoning persistence hook failed: %s", exc)


class _ChatStreamAccumulator:
    """Collect Chat Completions deltas without changing the client contract."""

    def __init__(self) -> None:
        self.reasoning_chunks: list[str] = []
        self.reasoning_content_chunks: list[str] = []
        self.reasoning_details: list[Any] = []
        self.content_chunks: list[str] = []
        self.tool_calls_buffer: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.native_finish_reason: str | None = None
        self.usage: Any = None
        self.response_id: str | None = None
        self.model: str | None = None
        self.role: str | None = None
        self.created: int | None = None
        self.system_fingerprint: str | None = None
        self.service_tier: str | None = None

    def consume(self, chunk: Any) -> None:
        """Consume one OpenAI-compatible ChatCompletionChunk."""
        if self.response_id is None:
            self.response_id = _read_field(chunk, "id")
        if self.model is None:
            self.model = _read_field(chunk, "model")
        if self.created is None:
            created = _read_field(chunk, "created")
            if created is not None:
                self.created = int(created)
        if self.system_fingerprint is None:
            self.system_fingerprint = _read_field(chunk, "system_fingerprint")
        if self.service_tier is None:
            self.service_tier = _read_field(chunk, "service_tier")

        choices = _read_field(chunk, "choices", []) or []
        if choices:
            choice = choices[0]
            delta = _read_field(choice, "delta")
            if delta is not None:
                role = _read_field(delta, "role")
                if role:
                    self.role = str(role)

                reasoning = _read_field(delta, "reasoning")
                if isinstance(reasoning, str):
                    self.reasoning_chunks.append(reasoning)
                reasoning_content = _read_field(delta, "reasoning_content")
                if isinstance(reasoning_content, str):
                    self.reasoning_content_chunks.append(reasoning_content)
                details = _read_field(delta, "reasoning_details")
                if isinstance(details, list):
                    self.reasoning_details.extend(_to_jsonable(details))
                elif details is not None:
                    self.reasoning_details.append(_to_jsonable(details))

                content = _read_field(delta, "content")
                if isinstance(content, str):
                    self.content_chunks.append(content)

                for tool_call in _read_field(delta, "tool_calls", []) or []:
                    index = int(_read_field(tool_call, "index", 0) or 0)
                    buffered = self.tool_calls_buffer.setdefault(
                        index,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    tool_call_id = _read_field(tool_call, "id")
                    if tool_call_id:
                        buffered["id"] = str(tool_call_id)
                    tool_call_type = _read_field(tool_call, "type")
                    if tool_call_type:
                        buffered["type"] = str(tool_call_type)
                    function = _read_field(tool_call, "function")
                    if function is not None:
                        name = _read_field(function, "name")
                        if name:
                            buffered["function"]["name"] += str(name)
                        arguments = _read_field(function, "arguments")
                        if arguments:
                            buffered["function"]["arguments"] += str(arguments)

            finish_reason = _read_field(choice, "finish_reason")
            if finish_reason:
                self.finish_reason = str(finish_reason)
            native_finish_reason = _read_field(choice, "native_finish_reason")
            if native_finish_reason:
                self.native_finish_reason = str(native_finish_reason)

        usage = _read_field(chunk, "usage")
        if usage is not None:
            self.usage = usage

    def build(self) -> Any:
        """Return an actual OpenAI ChatCompletion for Agents SDK compatibility."""
        from openai.types.chat import ChatCompletion

        message: dict[str, Any] = {
            "role": self.role or "assistant",
            "content": "".join(self.content_chunks) or None,
        }
        reasoning = "".join(self.reasoning_chunks)
        if reasoning:
            message["reasoning"] = reasoning
        reasoning_content = "".join(self.reasoning_content_chunks)
        if reasoning_content:
            message["reasoning_content"] = reasoning_content
        if self.reasoning_details:
            message["reasoning_details"] = self.reasoning_details
        if self.tool_calls_buffer:
            message["tool_calls"] = [
                self.tool_calls_buffer[index]
                for index in sorted(self.tool_calls_buffer)
            ]

        choice: dict[str, Any] = {
            "index": 0,
            "message": message,
            "finish_reason": self.finish_reason,
        }
        if self.native_finish_reason is not None:
            choice["native_finish_reason"] = self.native_finish_reason

        response: dict[str, Any] = {
            "id": self.response_id or "chatcmpl-stream-assembled",
            "object": "chat.completion",
            "created": self.created or int(time.time()),
            "model": self.model or "unknown",
            "choices": [choice],
        }
        if self.usage is not None:
            response["usage"] = _to_jsonable(self.usage)
        if self.system_fingerprint is not None:
            response["system_fingerprint"] = self.system_fingerprint
        if self.service_tier is not None:
            response["service_tier"] = self.service_tier
        return ChatCompletion.model_validate(response)


def _assemble_stream_response(stream: Any) -> Any:
    """Consume a sync stream and return a standard ChatCompletion."""
    accumulator = _ChatStreamAccumulator()
    for chunk in stream:
        accumulator.consume(chunk)
    return _build_completed_stream_response(accumulator, stream)


async def _assemble_async_stream_response(stream: Any) -> Any:
    """Consume an async stream and return a standard ChatCompletion."""
    accumulator = _ChatStreamAccumulator()
    async for chunk in stream:
        accumulator.consume(chunk)
    return _build_completed_stream_response(accumulator, stream)


def _build_completed_stream_response(
    accumulator: _ChatStreamAccumulator,
    stream: Any,
) -> Any:
    """Reject a clean-but-incomplete SSE body instead of returning partial data."""
    if accumulator.finish_reason is None:
        message = "Chat Completions stream ended before a finish_reason was received"
        response = getattr(stream, "response", None)
        request = getattr(response, "request", None)
        if request is not None:
            raise APIConnectionError(message=message, request=request)
        raise RuntimeError(message)
    return accumulator.build()


def _enable_stream_usage_options(kwargs: dict[str, Any]) -> None:
    """Request usage in the final chunk while preserving caller options."""
    stream_options = kwargs.get("stream_options")
    if isinstance(stream_options, dict):
        kwargs["stream_options"] = {**stream_options, "include_usage": True}
    else:
        kwargs["stream_options"] = {"include_usage": True}


def _named_function_tool_choice(choice: Any) -> str:
    """Validate and return a standard named function tool choice."""
    if not isinstance(choice, Mapping) or set(choice) != {"type", "function"}:
        raise ValueError(
            "tool_choice object must have exactly 'type' and 'function' fields"
        )
    function = choice.get("function")
    if choice.get("type") != "function" or not isinstance(function, Mapping):
        raise ValueError(
            "tool_choice object must select a function with a non-empty name"
        )
    if set(function) != {"name"}:
        raise ValueError(
            "tool_choice.function must have exactly one non-empty 'name' field"
        )
    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "tool_choice.function must have exactly one non-empty 'name' field"
        )
    return name


def _normalize_named_tool_choice(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Map a named function choice to llama.cpp-compatible equivalent kwargs.

    Current llama.cpp accepts only string tool choices. Restricting the tools
    to the uniquely selected function and sending ``required`` preserves the
    standard named-function semantics without mutating caller-owned payloads.
    """
    choice = kwargs.get("tool_choice")
    if choice is None or isinstance(choice, (str, Omit)):
        return kwargs

    name = _named_function_tool_choice(choice)
    tools = kwargs.get("tools")
    if not isinstance(tools, (list, tuple)):
        raise ValueError(
            f"named tool_choice {name!r} requires a concrete tools sequence"
        )

    matches = [
        tool
        for tool in tools
        if isinstance(tool, Mapping)
        and tool.get("type") == "function"
        and isinstance(tool.get("function"), Mapping)
        and tool["function"].get("name") == name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"named tool_choice {name!r} must match exactly one function tool; "
            f"found {len(matches)}"
        )

    normalized = dict(kwargs)
    normalized["tools"] = [matches[0]]
    normalized["tool_choice"] = "required"
    return normalized


def _forced_chat_completions_stream_reason(
    kwargs: dict[str, Any],
    *,
    capture_online: bool,
) -> str | None:
    """Return the policy that requires an assembled stream, if any."""
    if kwargs.get("stream") is True:
        return None
    if should_use_chat_completions_stream():
        return "SCENEEXPERT_CHAT_COMPLETIONS_STREAM=true"
    if (
        should_use_reasoning_stream()
        and reasoning_persistence_enabled()
        and reasoning_persistence_provider() == "openrouter"
        and capture_online
    ):
        return "SCENEEXPERT_REASONING_STREAM=true"
    return None


def _transient_stream_retry_delays() -> tuple[float, ...]:
    """Return configured delays for retrying interrupted streamed responses.

    The OpenAI SDK can retry failures that happen while opening a request, but
    it cannot transparently replay a stream that is interrupted while its body
    is being consumed.  Keep this opt-in so non-streaming and unrelated clients
    retain their existing behavior.
    """
    raw = os.environ.get("SCENEEXPERT_OPENAI_TRANSIENT_RETRY_DELAYS", "").strip()
    if not raw:
        return ()

    delays: list[float] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            delay = float(item)
        except ValueError:
            console_logger.warning(
                "Ignoring invalid OpenAI transient retry delay %r", item
            )
            continue
        if delay < 0:
            console_logger.warning(
                "Ignoring negative OpenAI transient retry delay %r", item
            )
            continue
        delays.append(delay)
    return tuple(delays)


def _is_transient_stream_error(error: BaseException) -> bool:
    """Return whether replaying an interrupted model stream is safe to try."""
    transient_names = {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "ConnectTimeout",
        "ConnectionError",
        "PoolTimeout",
        "RateLimitError",
        "ReadError",
        "ReadTimeout",
        "RemoteProtocolError",
        "TimeoutError",
        "WriteError",
        "WriteTimeout",
    }
    current: BaseException | None = error
    while current is not None:
        if type(current).__name__ in transient_names:
            return True
        current = current.__cause__ or current.__context__

    message = str(error).lower()
    transient_markers = (
        "incomplete chunked read",
        "peer closed connection",
        "connection reset",
        "connection aborted",
        "server disconnected",
        "temporarily unavailable",
        "timed out",
        "timeout",
        "rate limit",
        "status code: 429",
        "status_code=429",
    )
    return any(marker in message for marker in transient_markers)


def _stream_retry_warning(
    error: BaseException,
    *,
    attempt: int,
    max_attempts: int,
    delay: float,
) -> None:
    console_logger.warning(
        "Transient OpenAI stream failure (%s: %s); retrying the same model "
        "request in %.1fs (attempt %d/%d)",
        type(error).__name__,
        error,
        delay,
        attempt + 2,
        max_attempts,
    )


def _guard_native_chat_response(response: Any, kwargs: dict[str, Any]) -> None:
    """Quarantine invalid responses before the SDK appends or dispatches them."""
    ctx = _reasoning_persistence_ctx.get()
    tools = kwargs.get("tools")
    if ctx is None or not isinstance(tools, (list, tuple)) or not tools:
        return
    try:
        validate_tool_response(response)
    except ToolResponseIntegrityError as exc:
        path = (
            ctx.db_path.parent / "quarantined_chat_completions" / f"{uuid4().hex}.json"
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as handle:
                json.dump(
                    {
                        "schema_version": "sceneexpert.quarantined_chat_completion.v1",
                        "session_id": ctx.session_id,
                        "error": str(exc),
                        "dispatch": "rejected_before_tool_dispatch",
                        "response": _to_jsonable(response),
                    },
                    handle,
                    ensure_ascii=False,
                    default=str,
                )
        except (OSError, ValueError, TypeError) as write_error:
            console_logger.warning(
                "Saving quarantined tool response failed: %s",
                type(write_error).__name__,
            )
            raise exc from write_error
        raise ToolResponseIntegrityError(f"{exc}; quarantined_response={path}") from exc


class _SyncCompletionsWrapper:
    def __init__(
        self,
        completions: Any,
        *,
        session_id_override: str | None,
        capture_online: bool,
    ):
        self._completions = completions
        self._session_id_override = session_id_override
        self._capture_online = capture_online

    def create(self, *args: Any, **kwargs: Any) -> Any:
        kwargs = _normalize_named_tool_choice(kwargs)
        routed_extra_body = openrouter_extra_body(kwargs.get("extra_body"))
        if routed_extra_body or "extra_body" in kwargs:
            kwargs["extra_body"] = routed_extra_body
        stream_reason = _forced_chat_completions_stream_reason(
            kwargs,
            capture_online=self._capture_online,
        )
        if stream_reason is not None:
            kwargs["stream"] = True
            _enable_stream_usage_options(kwargs)
            console_logger.debug(
                "Forcing stream=True and assembling ChatCompletion (%s)",
                stream_reason,
            )
            retry_delays = _transient_stream_retry_delays()
            max_attempts = len(retry_delays) + 1
            for attempt in range(max_attempts):
                try:
                    stream = self._completions.create(*args, **kwargs)
                    response = _assemble_stream_response(stream)
                    break
                except Exception as exc:
                    if attempt >= len(retry_delays) or not _is_transient_stream_error(
                        exc
                    ):
                        raise
                    delay = retry_delays[attempt]
                    _stream_retry_warning(
                        exc,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        delay=delay,
                    )
                    time.sleep(delay)
        else:
            response = self._completions.create(*args, **kwargs)

        if stream_reason is not None or kwargs.get("stream") is not True:
            _guard_native_chat_response(response, kwargs)
        _persist_response_sync(
            response,
            api_kind="chat",
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


class _AsyncCompletionsWrapper:
    def __init__(
        self,
        completions: Any,
        *,
        session_id_override: str | None,
        capture_online: bool,
    ):
        self._completions = completions
        self._session_id_override = session_id_override
        self._capture_online = capture_online

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        kwargs = _normalize_named_tool_choice(kwargs)
        routed_extra_body = openrouter_extra_body(kwargs.get("extra_body"))
        if routed_extra_body or "extra_body" in kwargs:
            kwargs["extra_body"] = routed_extra_body
        stream_reason = _forced_chat_completions_stream_reason(
            kwargs,
            capture_online=self._capture_online,
        )
        if stream_reason is not None:
            kwargs["stream"] = True
            _enable_stream_usage_options(kwargs)
            console_logger.debug(
                "Forcing async stream=True and assembling ChatCompletion (%s)",
                stream_reason,
            )
            retry_delays = _transient_stream_retry_delays()
            max_attempts = len(retry_delays) + 1
            for attempt in range(max_attempts):
                try:
                    stream = await self._completions.create(*args, **kwargs)
                    response = await _assemble_async_stream_response(stream)
                    break
                except Exception as exc:
                    if attempt >= len(retry_delays) or not _is_transient_stream_error(
                        exc
                    ):
                        raise
                    delay = retry_delays[attempt]
                    _stream_retry_warning(
                        exc,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        delay=delay,
                    )
                    await asyncio.sleep(delay)
        else:
            response = await self._completions.create(*args, **kwargs)
        if stream_reason is not None or kwargs.get("stream") is not True:
            _guard_native_chat_response(response, kwargs)
        await _persist_response_async(
            response,
            api_kind="chat",
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


class _ChatWrapper:
    def __init__(
        self,
        chat: Any,
        *,
        async_mode: bool,
        session_id_override: str | None,
        capture_online: bool,
    ):
        self._chat = chat
        wrapper_cls = (
            _AsyncCompletionsWrapper if async_mode else _SyncCompletionsWrapper
        )
        self.completions = wrapper_cls(
            chat.completions,
            session_id_override=session_id_override,
            capture_online=capture_online,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chat, name)


class _SyncResponsesWrapper:
    def __init__(
        self,
        responses: Any,
        *,
        session_id_override: str | None,
        capture_online: bool,
    ):
        self._responses = responses
        self._session_id_override = session_id_override
        self._capture_online = capture_online

    def create(self, *args: Any, **kwargs: Any) -> Any:
        response = self._responses.create(*args, **kwargs)
        _persist_response_sync(
            response,
            api_kind="responses",
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._responses, name)


class _AsyncResponsesWrapper:
    def __init__(
        self,
        responses: Any,
        *,
        session_id_override: str | None,
        capture_online: bool,
    ):
        self._responses = responses
        self._session_id_override = session_id_override
        self._capture_online = capture_online

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        response = await self._responses.create(*args, **kwargs)
        await _persist_response_async(
            response,
            api_kind="responses",
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._responses, name)


class ReasoningPersistenceOpenAIClient:
    """Transparent sync OpenAI client with passive response persistence hooks."""

    def __init__(
        self,
        client: OpenAI | None = None,
        *,
        session_id_override: str | None = None,
        capture_online: bool = True,
        **kwargs: Any,
    ):
        self._session_id_override = session_id_override
        self._capture_online = capture_online
        self._client = client or OpenAI(**kwargs)
        self._wrap_namespaces()

    def _wrap_namespaces(self) -> None:
        self.chat = _ChatWrapper(
            self._client.chat,
            async_mode=False,
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )
        self.responses = _SyncResponsesWrapper(
            self._client.responses,
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )

    def with_options(self, **kwargs: Any) -> "ReasoningPersistenceOpenAIClient":
        return self.__class__._from_client(
            self._client.with_options(**kwargs),
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )

    @classmethod
    def _from_client(
        cls,
        client: OpenAI,
        *,
        session_id_override: str | None,
        capture_online: bool,
    ) -> "ReasoningPersistenceOpenAIClient":
        instance = cls.__new__(cls)
        instance._session_id_override = session_id_override
        instance._capture_online = capture_online
        instance._client = client
        instance._wrap_namespaces()
        return instance

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class ReasoningPersistenceAsyncOpenAIClient:
    """Transparent async OpenAI client with passive response persistence hooks."""

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        *,
        session_id_override: str | None = None,
        capture_online: bool = True,
        **kwargs: Any,
    ):
        self._session_id_override = session_id_override
        self._capture_online = capture_online
        self._client = client or AsyncOpenAI(**kwargs)
        self._wrap_namespaces()

    def _wrap_namespaces(self) -> None:
        self.chat = _ChatWrapper(
            self._client.chat,
            async_mode=True,
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )
        self.responses = _AsyncResponsesWrapper(
            self._client.responses,
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )

    def with_options(self, **kwargs: Any) -> "ReasoningPersistenceAsyncOpenAIClient":
        return self.__class__._from_client(
            self._client.with_options(**kwargs),
            session_id_override=self._session_id_override,
            capture_online=self._capture_online,
        )

    @classmethod
    def _from_client(
        cls,
        client: AsyncOpenAI,
        *,
        session_id_override: str | None,
        capture_online: bool,
    ) -> "ReasoningPersistenceAsyncOpenAIClient":
        instance = cls.__new__(cls)
        instance._session_id_override = session_id_override
        instance._capture_online = capture_online
        instance._client = client
        instance._wrap_namespaces()
        return instance

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def encode_image_to_base64(image: np.ndarray | str | Path) -> str:
    """Encodes an image to a base64 string.

    Args:
        image: Either a numpy array of shape (H, W, 3) in RGB format, a path string,
            or a Path object to an image file.

    Returns:
        str: The base64 encoded image string.
    """
    if isinstance(image, (str, Path)):
        # Read image directly from path.
        with Image.open(image) as img:
            # Convert to RGB in case it's not.
            img = img.convert("RGB")
            # Save to bytes.
            buffer = BytesIO()
            img.save(buffer, format="JPEG")
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
    else:
        # Convert numpy array to PIL Image.
        img = Image.fromarray(image)
        buffer = BytesIO()
        img.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
