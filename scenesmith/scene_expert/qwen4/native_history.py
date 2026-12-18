"""Offline adapter for one native Designer list/observe turn and a bounded CPU decoder."""
from __future__ import annotations

import base64
from collections.abc import Generator
from dataclasses import dataclass
import json
import re

from . import binding_v2 as b
from .contract import digest, require, sha
from .designer_reply import ADD, TERMINAL, Choice, FullReply, audit_attempt, choose

READS = {"observe_scene", "list_available_assets", "get_current_scene_state",
         "check_physics", "check_reachability", "check_facing_tool"}
CALLS = ("list_available_assets", "observe_scene")


def _unique(items: list[tuple]) -> dict:
    data = dict(items)
    require(len(data) == len(items), "duplicate JSON key")
    return data


@dataclass(frozen=True)
class NativeInput:
    """Immutable wire capture, independently pinned SDK schemas and observation image pair."""

    wire: bytes
    schema_sha: str
    images: tuple[str, str]

    def project(self, control: bytes, card: bytes) -> tuple[b.FrozenSource, tuple]:
        """Convert string arguments and image URLs only at the template boundary."""
        body = json.loads(self.wire, object_pairs_hook=_unique)
        tools, messages = body["tools"], body["messages"]
        encoded_tools = json.dumps(tools, ensure_ascii=False).encode()
        require(sha(encoded_tools) == self.schema_sha and len(tools) == 13, "schema drift")
        require([m["role"] for m in messages] ==
                ["system", "user", "assistant", "tool", "assistant", "tool", "user"], "history order")
        require(all(isinstance(m["content"], str) for m in messages[:2]), "initial messages")
        ids = set()
        history = []
        for i, expected in enumerate(CALLS):
            turn, result = messages[2 + 2*i:4 + 2*i]
            require(turn.get("content") in (None, "") and len(turn["tool_calls"]) == 1,
                    "history call")
            call, = turn["tool_calls"]
            fn = call["function"]
            cid = call["id"]
            require(isinstance(cid, str) and cid and cid not in ids
                    and result["tool_call_id"] == cid and call["type"] == "function"
                    and fn["name"] == expected, "call linkage")
            ids.add(cid)
            require(isinstance(fn["arguments"], str) and json.loads(fn["arguments"]) == {},
                    "native arguments")
            require(isinstance(result["content"], str) and result["content"].strip(), "empty result")
            history.append((digest(call), digest(result), digest(self.images) if i else digest([])))
            fn["arguments"] = {}  # Original argument spelling remains in wire and receipt.
        registry = json.loads(messages[3]["content"], object_pairs_hook=_unique)
        names = [a["id"] for a in registry["assets"]]
        require(registry["success"] is True and registry["count"] == len(names) >= 2
                and len(set(names)) == len(names) and all(isinstance(n, str) and n for n in names),
                "asset result")
        parts = messages[-1]["content"]
        require(len(parts) == 2 and all(p["type"] == "image_url" for p in parts), "image order")
        images = []
        for part in parts:
            image = part["image_url"]
            head, sep, payload = image["url"].partition(",")
            require(head == "data:image/png;base64" and sep and image.get("detail", "auto") == "auto",
                    "image carrier")
            images.append(base64.b64decode(payload, validate=True))
        require(tuple(map(sha, images)) == self.images and len(set(self.images)) == 2, "image drift")
        messages[-1]["content"] = [{"type": "text", "text": ""}, {"type": "image"}, {"type": "image"}]
        # The old observation type needs a sidecar. Never substitute it for either visible receipt.
        roster = dict(protocol="scenersi.f1.v2", version=1, status="success", available_assets=names)
        return (b.FrozenSource(json.dumps(messages).encode(), encoded_tools, tuple(images),
                               json.dumps(roster, separators=(",", ":")).encode(),
                               control, card, b""), tuple(history))


def receipt_ranges(vocab: b.FrozenVocabulary, view: b.Expansion, source: b.FrozenSource) -> list:
    """Map both visible tool result byte intervals to actual prompt token intervals."""
    messages = json.loads(source.messages)
    results = []
    for pos in (3, 5):
        value = messages[pos]["content"].encode()
        marker = b"<|im_start|>tool\n"
        needle = marker + value + b"\n<|im_end|>"
        require(view.wire.count(needle) == 1, "result visibility")
        left = view.wire.index(needle) + len(marker)
        end = left + len(value)
        prefix = vocab.encode(view.wire[:left].decode())
        ids = vocab.encode(value.decode())
        require(prefix + ids + vocab.encode(view.wire[end:].decode()) == vocab.encode(view.wire.decode())
                and len(prefix) + len(ids) < view.views[0].start, "result token boundary")
        results.append((messages[pos]["tool_call_id"], left, end, len(prefix), len(prefix) + len(ids)))
    return results


def _values(name: str, assets: tuple[str, ...]) -> tuple[str, ...]:
    if name in ("x", "y", "yaw", "scale_factor"):
        whole = range(1, 10) if name == "scale_factor" else range(-9, 10)
        return tuple(str(i) + suffix for i in whole for suffix in ("", ".2", ".5"))
    if name == "asset_id":
        return assets
    if name == "desired_dimensions":
        return ("[[1,1,1]]", "[[2,1,1]]")
    if name in ("short_names", "object_descriptions"):
        return ('["chair"]', '["desk"]')
    if name == "direction":
        return ("toward", "away")
    if name == "orientation":
        return ("keep", "align")
    return ("chair", "desk")


@dataclass(frozen=True)
class NativeReply(FullReply):
    """All enabled tools remain selectable. Only supported, attributable ADDs reach paired replay."""

    capture: NativeInput | None = None

    def pin(self) -> str:
        require(self.capture is not None, "missing wire")
        return digest(["synthetic-native-v1", super().pin(), sha(self.capture.wire),
                       self.capture.schema_sha, self.capture.images])

    def context(self, source: b.FrozenSource, history: tuple, terminal: str) -> tuple[str, ...]:
        actual, known = self.capture.project(source.control, source.card)
        require(actual == source and history == known and terminal.encode() == TERMINAL,
                "native source drift")
        return tuple(json.loads(source.registry)["available_assets"])

    def origins(self, vocab: b.FrozenVocabulary, view: b.Expansion,
                source: b.FrozenSource) -> tuple[str, ...]:
        labels = ["image" if token is None else "template_history" for token in view.prompt]
        for cid, _, _, left, right in receipt_ranges(vocab, view, source):
            labels[left:right] = ["tool:" + cid] * (right-left)
        return tuple(labels)

    def choices(self, vocab: b.FrozenVocabulary, names: tuple[str, ...]) -> Generator[Choice, int, str]:
        schemas = {t["function"]["name"]: t["function"]["parameters"]
                   for t in json.loads(self.capture.wire)["tools"]}
        prefix = "</think>\n<tool_call>\n"
        for turn in range(2):
            headers = {prefix + "<function=" + name + ">\n": name for name in schemas}
            header = yield from choose(vocab, "tool", headers)
            name = headers[header]
            for key in schemas[name].get("properties", {}):
                yield from choose(vocab, "syntax", [f"<parameter={key}>\n"])
                field = "asset" if key == "asset_id" else key
                yield from choose(vocab, field, (v + "\n" for v in _values(key, names)))
                yield from choose(vocab, "syntax", ["</parameter>\n"])
            yield from choose(vocab, "syntax", ["</function>\n</tool_call>"])
            more = "\n<tool_call>\n"
            ending = yield from choose(vocab, "syntax", [TERMINAL.decode(), more] if turn == 0
                                       else [TERMINAL.decode()])
            if ending != more:
                break
            prefix = ""
        return name

    def classify(self, raw: bytes, ids: tuple[int, ...], vocab: b.FrozenVocabulary,
                 names: tuple[str, ...], executed: bytes | None = None) -> str:
        """Retain every generated termination; rewritten proposals have no supervised fields."""
        if executed is not None and executed != raw:
            return "EXECUTOR_REWRITE"
        if not raw.endswith(TERMINAL):
            return "INCOMPLETE"
        pieces = vocab.recover(ids, raw)
        calls = re.findall(rb"<tool_call>\n<function=([^>]+)>\n", raw)
        if len(calls) > 1:
            return "MULTI_CALL"
        if len(calls) != 1:
            return "UNPARSEABLE"
        tool = calls[0].decode()
        if tool == ADD:
            label = audit_attempt(raw, pieces, frozenset(names))
            return "SINGLE_ADD" if label == "PARSED_WRITE" else label
        return "READ_ONLY" if tool in READS else "OTHER_TOOL"
