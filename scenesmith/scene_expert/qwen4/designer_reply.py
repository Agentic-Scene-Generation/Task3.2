"""Bounded synthetic Designer grammar. No default answer or production permit."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from dataclasses import dataclass
import json
import random

import numpy as np

from . import binding_v2 as b
from .contract import digest, require, sha
from .decision_spans import segment_reply
from .score_adapter import V

ADD = "add_furniture_to_scene_tool"
TOOLS = (ADD, "observe_scene", "list_available_assets")
TERMINAL = b"<|im_end|>"
ROW_BYTES = 4 * V


@dataclass(frozen=True)
class FullReply:
    """Single-tool, integer-coordinate grammar. Sampling starts at token zero."""

    seed: int
    max_selected: int = 16

    def context(self, source: b.FrozenSource, history: tuple, terminal: str) -> tuple[str, ...]:
        return verify_context(source, history, terminal)

    def origins(self, vocab: b.FrozenVocabulary, view: b.Expansion,
                source: b.FrozenSource) -> tuple[str, ...]:
        return input_origins(vocab, view, source.registry)

    def choices(self, vocab: b.FrozenVocabulary, names: tuple[str, ...]) -> Generator[Choice, int, str]:
        return grammar(vocab, names)

    def pin(self) -> str:
        """Bind the grammar, seed and per-pass row budget before sampling."""
        require(type(self.seed) is int and type(self.max_selected) is int
                and 1 <= self.max_selected <= 16, "row budget")
        return digest(["cpu-empty-v1", TOOLS, [-9, 9], [0, 359], self.seed, self.max_selected])


def verify_context(source: b.FrozenSource, history: tuple, terminal: str) -> tuple[str, ...]:
    """Require the actual list response, a linked call and an ordered fresh image pair."""
    require(source.reply == b"" and terminal.encode() == TERMINAL, "prefilled or wrong terminal")
    messages = json.loads(source.messages)
    require(len(messages) >= 3 and all(m["role"] in ("system", "user") for m in messages[:-3]),
            "history order")
    assistant, result, user = messages[-3:]
    require(assistant["role"] == "assistant" and assistant.get("content") == ""
            and len(assistant["tool_calls"]) == 1 and user["role"] == "user"
            and [item["type"] for item in user["content"]] == ["text", "image", "image"]
            and len(source.images) == 2, "history role")
    call, = assistant["tool_calls"]
    require(call["type"] == "function"
            and call["function"] == {"name": "list_available_assets", "arguments": {}}
            and call["id"] and result["role"] == "tool" and result["tool_call_id"] == call["id"]
            and result["content"].encode() == source.registry, "list linkage")
    require(history == ((digest(call), sha(source.registry), digest(list(map(sha, source.images)))),),
            "history or image drift")
    require(tuple(t["function"]["name"] for t in json.loads(source.tools)) == TOOLS, "tool set")
    names = tuple(json.loads(source.registry)["available_assets"])
    require(len(set(names)) == len(names) >= 2, "no object choice")
    return names


def input_origins(vocab: b.FrozenVocabulary, view: b.Expansion, registry: bytes) -> tuple[str, ...]:
    """Mark each expanded prompt position. Refuse a fused boundary around the tool result."""
    start = view.wire.index(b"<|im_start|>tool\n") + len(b"<|im_start|>tool\n")
    require(view.wire.count(registry) == 1 and view.wire[start:].startswith(registry),
            "tool result not visible")
    left = vocab.encode(view.wire[:start].decode())
    body = vocab.encode(registry.decode())
    right = vocab.encode(view.wire[start + len(registry):].decode())
    require(left + body + right == vocab.encode(view.wire.decode())
            and len(left) + len(body) <= view.views[0].start, "tool boundary")
    return tuple("image" if x is None else
                 "tool_result" if len(left) <= i < len(left) + len(body) else "template_history"
                 for i, x in enumerate(view.prompt))


Choice = tuple[str, tuple[int, ...]]


def choose(vocab: b.FrozenVocabulary, field: str, variants: Iterable[str]) -> Generator[Choice, int, str]:
    paths = [(vocab.encode(value), value) for value in variants]
    while paths and paths[0][0]:
        require(all(ids for ids, _ in paths), "ambiguous boundary")
        allowed = tuple(sorted({ids[0] for ids, _ in paths}))
        token = yield field, allowed
        paths = [(ids[1:], value) for ids, value in paths if ids[0] == token]
    require(len(paths) == 1 and not paths[0][0], "invalid grammar choice")
    return paths[0][1]


def grammar(vocab: b.FrozenVocabulary, names: tuple[str, ...]) -> Generator[Choice, int, str]:
    """Advance a prefix tree one token at a time. A singleton is never a model choice."""
    header = yield from choose(vocab, "tool", ("</think>\n<tool_call>\n<function=" + t + ">\n"
                                        for t in TOOLS))
    if header.endswith("=" + ADD + ">\n"):
        for field, values in (("asset_id", names), ("x", range(-9, 10)),
                              ("y", range(-9, 10)), ("yaw", range(360))):
            yield from choose(vocab, "syntax", [f"<parameter={field}>\n"])
            yield from choose(vocab, "asset" if field == "asset_id" else field,
                              (str(v) + "\n" for v in values))
            yield from choose(vocab, "syntax", ["</parameter>\n"])
    yield from choose(vocab, "syntax", ["</function>\n</tool_call>" + TERMINAL.decode()])
    return header


class Decoder:
    """Recorder-owned empty state. Keep only one full raw logit row in transit."""

    def __init__(self, spec: FullReply, vocab: b.FrozenVocabulary, names: tuple[str, ...],
                 length: int, limit: int) -> None:
        require(0 < length and 0 < limit <= 32768 - length, "context budget")
        self.vocab = vocab
        self.length, self.limit = length, limit
        self.random = random.Random(spec.seed)
        self.stream = spec.choices(vocab, names)
        self.pending = next(self.stream)
        self.ids: list[int] = []
        self.trace: list[tuple] = []

    def step(self, position: int, prefix: str, row: np.ndarray) -> tuple[int, bool]:
        """Validate the preceding causal row and commit its digest before masking."""
        i = len(self.ids)
        require(type(position) is int and i < self.limit and position == self.length + i - 1
                and prefix == digest(self.ids), "generation offset or budget")
        require(row.dtype == np.float32 and row.shape == (V,) and np.isfinite(row).all(),
                "raw vocabulary")
        pin = sha(row.tobytes())
        field, allowed = self.pending
        token = allowed[0]
        if len(allowed) > 1:
            logits = row[list(allowed)].astype(np.float64)
            token = self.random.choices(allowed, weights=np.exp(logits - logits.max()))[0]
        self.ids.append(token)
        self.trace.append((position, token, field, len(allowed), pin))
        try:
            self.pending = self.stream.send(token)
            return token, False
        except StopIteration:
            return token, True

    def raw(self) -> bytes:
        """Require an exact round trip of every token including closure and EOS."""
        ids = tuple(self.ids)
        raw = self.vocab.decode(ids)
        self.vocab.recover(ids, raw)
        require(raw.endswith(TERMINAL), "incomplete reply")
        return raw


def audit_attempt(raw: bytes, pieces: tuple[bytes, ...], names: frozenset[str],
                  executed: bytes | None = None) -> str:
    """One outcome per attempt, including rejected cases. No teaching authority."""
    if executed is not None and executed != raw:
        return "EXECUTOR_REWRITE"
    try:
        segments = segment_reply(raw, pieces, assets=names, observed=True, terminal=TERMINAL)
    except ValueError as exc:
        return "MISSING_FIELD" if "missing ADD field" in str(exc) else "UNPARSEABLE"
    if not segments:
        return "NO_ACTION"
    if any(s.call for s in segments):
        return "MULTI_ACTION"
    if segments[0].kind != "write":
        return "READ_ONLY"
    if not {"asset", "x", "y", "yaw"} <= {s.kind for s in segments}:
        return "MISSING_FIELD"
    return "REJECTED_FIELD" if any(s.reason for s in segments) else "PARSED_WRITE"
