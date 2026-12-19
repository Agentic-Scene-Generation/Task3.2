"""Offline projection and execution checks for a controlled native Designer visit."""
from __future__ import annotations

import base64
from collections.abc import Generator
from dataclasses import asdict, dataclass
import json
import math
import re

from . import binding_v2 as b
from .contract import digest, require, sha
from .designer_reply import ADD, TERMINAL, Choice, FullReply, audit_attempt, choose
from .native_replay import Journal, Replay

READS = {"observe_scene", "list_available_assets", "get_current_scene_state",
         "check_physics", "check_reachability", "check_facing_tool"}
CALLS = ("list_available_assets", "observe_scene")


def _unique(items: list[tuple]) -> dict:
    data = dict(items)
    require(len(data) == len(items), "duplicate JSON key")
    return data


@dataclass(frozen=True)
class ToolEvent:
    """Callback provenance captured outside the next request, including actual arguments."""

    turn_sha: str
    result_sha: str
    arguments: str
    version: int
    images: tuple[str, ...] = ()


@dataclass(frozen=True)
class VisitLedger:
    """The fixed initial messages and append-only events visible at this request."""

    initial_sha: str
    events: tuple[ToolEvent, ...]


def _arguments(raw: str) -> dict:
    require(isinstance(raw, str), "native arguments")
    value = json.loads(raw, object_pairs_hook=_unique)
    require(type(value) is dict, "argument object")
    return value


def _number(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _exact_placement(args: dict, actual: str, response: str, names: tuple[str, ...]) -> None:
    """Identity executor for the earlier synthetic controls and strict supervision only."""
    require(set(args) == {"asset_id", "x", "y", "yaw"} and args["asset_id"] in names
            and all(_number(args[key]) for key in ("x", "y", "yaw")), "placement arguments")
    require(digest(args) == digest(_arguments(actual)), "executor rewrite")
    result = _arguments(response)
    require(result.get("success") is True and result.get("asset_id") == args["asset_id"]
            and isinstance(result.get("object_id"), str) and result["object_id"], "placement result")
    position, rotation = result.get("position"), result.get("rotation")
    require(isinstance(position, dict) and isinstance(rotation, dict), "executed pose")
    values = (position.get("x"), position.get("y"), rotation.get("yaw"))
    require(all(map(_number, values)) and values == (args["x"], args["y"], args["yaw"]),
            "executed pose")
    for pose, field in ((position, "z"), (rotation, "roll"), (rotation, "pitch")):
        require(_number(pose.get(field)) and pose[field] == 0, "executor correction")


@dataclass(frozen=True)
class Execution:
    """Raw offline invocation/result independently tied to one sampled reply."""
    draw_pin: str
    arguments: str
    result: str

    def check(self, pin: str, raw: bytes, names: tuple[str, ...]) -> None:
        require(self.draw_pin == pin, "execution binding")
        # Only reached after the decoder's full SINGLE_ADD parse and sample receipt.
        fields = re.findall(rb"<parameter=(asset_id|x|y|yaw)>\n([^<>\n]+)\n</parameter>", raw)
        args = {k.decode(): v.decode() if k == b"asset_id" else json.loads(v) for k,v in fields}
        require(len(fields) == len(args) and "yaw" in args, "missing explicit field")
        _exact_placement(args, self.arguments, self.result, names)


@dataclass(frozen=True)
class NativeExecution(Execution):
    """Extra callback evidence for journal-backed draws only."""

    call_id: str
    transition_sha: str


@dataclass(frozen=True)
class NativeInput:
    """Immutable wire capture, independently pinned SDK schemas and observation image pair."""

    wire: bytes
    schema_sha: str
    images: tuple[str, str]

    ledger: VisitLedger | None = None
    journal: Journal | None = None

    def project(self, control: bytes, card: bytes) -> tuple[b.FrozenSource, tuple]:
        """Convert string arguments and image URLs only at the template boundary."""
        source, history, _ = self._project(control, card)
        return source, history

    def restore(self, *, observe: bool = False) -> Replay:
        """Recreate the validated SDK prefix on an isolated scene."""
        _, _, room = self._project(b"", b"", observe=observe)
        require(room is not None, "missing journal")
        return room

    def _project(self, control: bytes, card: bytes, *, observe: bool = False
                 ) -> tuple[b.FrozenSource, tuple, Replay | None]:
        body = json.loads(self.wire, object_pairs_hook=_unique)
        tools, messages = body["tools"], body["messages"]
        encoded_tools = json.dumps(tools, ensure_ascii=False).encode()
        require(sha(encoded_tools) == self.schema_sha and len(tools) == 13, "schema drift")
        require(len(messages) >= 7 and len(messages) % 2 == 1 and
                [m.get("role") for m in messages] == ["system", "user"] +
                ["assistant", "tool"] * ((len(messages)-3)//2) + ["user"], "history order")
        require(all(isinstance(m["content"], str) for m in messages[:2]), "initial messages")
        ledger = self.ledger
        count = (len(messages)-3)//2
        if ledger is None:
            require(count == 2, "missing visit ledger")
        else:
            require(ledger.initial_sha == digest(messages[:2]) and len(ledger.events) == count,
                    "history prefix")
        journal = self.journal
        replay = None
        if journal is not None:
            require(ledger is not None, "missing native ledger")
            replay = Replay(journal.settings, observe=observe)
        ids = set()
        version = 1
        last_observation = None
        history = []
        names = ()
        for i in range(count):
            turn, result = messages[2 + 2*i:4 + 2*i]
            require(turn.get("content") in (None, "") and len(turn["tool_calls"]) == 1,
                    "history call")
            call, = turn["tool_calls"]
            fn, cid = call["function"], call["id"]
            name = fn["name"]
            require(isinstance(cid, str) and cid and cid not in ids and result["tool_call_id"] == cid
                    and call["type"] == "function" and (i != 0 or name == CALLS[0]), "call linkage")
            ids.add(cid)
            require(name in (*CALLS, ADD), "unsupported historical tool")
            args = _arguments(fn["arguments"])
            content = result["content"]
            require(isinstance(content, str) and content.strip(), "empty result")
            require("<|" not in json.dumps([turn, result], ensure_ascii=False), "reserved marker")
            frames = ()
            event = ledger.events[i] if ledger else None
            if event:
                require(event.turn_sha == digest(turn) and event.result_sha == digest(result),
                        "callback binding")
                require(type(event.version) is int, "callback version")
            if name == CALLS[0]:
                require(i == 0 and args == {}, "catalog call")
                registry = _arguments(content)
                if replay is not None:
                    restored = _arguments(replay.tools._list_available_assets_impl())
                    require(journal.catalog == digest(registry) == digest(restored),
                            "native catalog")
                names = tuple(a["id"] for a in registry["assets"])
                require(registry["success"] is True and type(registry["count"]) is int
                        and registry["count"] == len(names) >= 2 and len(set(names)) == len(names)
                        and all(isinstance(n, str) and n for n in names), "asset result")
            elif name == CALLS[1]:
                require(args == {} and names, "observe call")
                frames = event.images if event else self.images
                require(len(frames) == 2 and len(set(frames)) == 2
                        and all(re.fullmatch("[0-9a-f]{64}", h) for h in frames), "frame pair")
                last_observation = version
            else:
                require(event is not None and last_observation == version, "unobserved placement")
                if replay is None:
                    _exact_placement(args, event.arguments, content, names)
                else:
                    require(replay.index < len(journal.writes), "missing native transition")
                    replay.verify(journal.writes[replay.index], cid, fn["arguments"],
                                  event.arguments, content, version + 1)
                version += 1
            if event:
                require(event.version == version and event.images == frames, "callback version")
                if name != ADD:
                    require(_arguments(event.arguments) == args, "executor rewrite")
            history.append((digest(call), digest(result), digest(frames)))
            fn["arguments"] = args
        if replay is not None:
            require(replay.index == len(journal.writes), "unused native transition")
        require(name == CALLS[1] and frames == self.images, "missing or stale observation")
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
        roster = dict(protocol="scenersi.f1.v2", version=version, status="success", available_assets=names)
        return (b.FrozenSource(json.dumps(messages).encode(), encoded_tools, tuple(images),
                               json.dumps(roster, separators=(",", ":")).encode(),
                               control, card, b""), tuple(history), replay)


def receipt_ranges(vocab: b.FrozenVocabulary, view: b.Expansion, source: b.FrozenSource) -> list:
    """Bind ordered tool results to byte and unpadded token intervals."""
    marker = b"<|im_start|>tool\n"
    starts = [m.end() for m in re.finditer(re.escape(marker), view.wire)]
    returns = [m for m in json.loads(source.messages) if m["role"] == "tool"]
    require(len(starts) == len(returns), "tool segment count")
    results = []
    for left, reply in zip(starts, returns, strict=True):
        value = reply["content"].encode()
        end = left + len(value)
        require(view.wire[left:].startswith(value + b"\n<|im_end|>"), "result visibility")
        prefix = vocab.encode(view.wire[:left].decode())
        ids = vocab.encode(value.decode())
        right = len(prefix) + len(ids)
        require(view.prompt[:right] == prefix + ids and right < view.views[0].start
                and vocab.decode(view.prompt[len(prefix):right]) == value, "result token boundary")
        results.append((reply["tool_call_id"], left, end, len(prefix), right))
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
        if self.capture.journal is not None:
            require(self.capture.ledger is not None, "missing native ledger")
            return digest(["synthetic-native-replay-v1", super().pin(), sha(self.capture.wire),
                           self.capture.schema_sha, self.capture.images, asdict(self.capture.ledger),
                           self.capture.journal.model_dump()])
        if self.capture.ledger is not None:
            return digest(["synthetic-visit-v2", super().pin(), sha(self.capture.wire),
                           self.capture.schema_sha, self.capture.images, asdict(self.capture.ledger)])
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
