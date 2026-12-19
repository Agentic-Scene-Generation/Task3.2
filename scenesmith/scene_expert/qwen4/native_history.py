"""Offline projection and execution checks for a controlled native Designer visit."""
from __future__ import annotations

import base64
from collections.abc import Generator
from dataclasses import asdict, dataclass
import json
import math
import re

from typing import Literal

from .add_gate import Pin, StrictRecord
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


@dataclass(frozen=True)
class ReadTurn:
    """One independently sealed reply and the next binding's ordered results hash."""

    position: int
    decision_id: str
    turn: int
    request_id: str
    response_sha256: Pin
    previous_response_sha256: Pin | None
    results_sha256: Pin
    raw: bytes


class InitialReads(StrictRecord):
    """Signed as part of the C prefix. No inference of answer boundaries from SDK rows."""

    protocol: Literal["scenersi.initial-reads.v1"]
    decision_id: str
    items_sha256: Pin
    pending_sha256: Pin
    turns: tuple[ReadTurn, ...]
    observation: bytes  # unmodified designer_context.observation

    def rebuild(self, instructions: str, items: bytes, catalog: bytes, state: str) -> tuple:
        """Reconcile raw answers, SDK callbacks and the observation of the untouched floor."""
        from . import designer_session as sdk, observation as vision
        from .designer_feedback import _hash, validated_batch

        require(re.fullmatch("[0-9a-f]{64}", state) and self.decision_id.strip() and 1 <= len(self.turns) <= 2
                and sha(items) == self.items_sha256, "unbound initial reads")
        events = json.loads(items, object_pairs_hook=_unique)
        assets = json.loads(catalog, object_pairs_hook=_unique)
        require(isinstance(events, list) and events and isinstance(assets, list), "initial inputs")
        names = tuple(row["id"] for row in assets)
        require(len(names) == len(set(names)) >= 2
                and all(isinstance(n, str) and n for n in names), "asset inventory")
        initial = events[0]
        require(initial.get("role") == "user" and isinstance(initial["content"], str), "task")
        expected = sdk.initial_messages(instructions, [initial])
        observation = json.loads(self.observation, object_pairs_hook=_unique)
        seen, requests, used = set(), set(), set()
        previous, live = None, None
        history = []
        cursor = 1
        for turn, ref in enumerate(self.turns):
            require(ref.decision_id == self.decision_id and ref.turn == turn
                    and ref.position == len(expected), "foreign answer position")
            require(re.fullmatch("[0-9a-f]{32}", ref.request_id) and ref.request_id not in requests
                    and ref.previous_response_sha256 == previous
                    and sha(ref.raw) == ref.response_sha256, "broken response chain")
            requests.add(ref.request_id)
            previous = ref.response_sha256
            (choice,) = json.loads(ref.raw, object_pairs_hook=_unique)["choices"]
            msg = choice["message"]
            require(choice["finish_reason"] == "tool_calls" and "content" in msg
                    and msg["content"] in (None, "") and "<|" not in json.dumps(msg)
                    and not set(msg) - {"role", "content", "tool_calls", "reasoning_content"},
                    "non-tool reply")
            position = len(expected)
            calls = validated_batch(msg, set(CALLS), seen, position)
            order = tuple(name for _, name, _ in calls)
            require(order in (CALLS, CALLS[::-1], CALLS[:1], CALLS[1:])
                    and not used.intersection(order) and live is None, "invalid read order")
            used.update(order)
            if "reasoning_content" in msg:
                text = msg["reasoning_content"]
                require(text and text == text.strip() and cursor < len(events)
                        and events[cursor].get("type") == "reasoning", "reasoning mismatch")
                cursor += 1
            expected.append(vision.echo(msg))
            require(cursor + 2 * len(calls) <= len(events), "incomplete batch")
            for cid, name, args in calls:
                call = events[cursor]
                require(call["type"] == "function_call" and call["call_id"] == cid
                        and call["name"] == name and call["arguments"] == args
                        and _arguments(args) == {}, "call boundary or arguments")
                cursor += 1
            outputs = []
            frames = ()
            for cid, name, _ in calls:
                result = events[cursor]
                cursor += 1
                require(result["type"] == "function_call_output" and result["call_id"] == cid,
                        "callback order")
                value = result["output"]
                if name == CALLS[0]:
                    data = _arguments(value)
                    require(data["success"] is True and type(data["count"]) is int
                            and data["count"] == len(names) and digest(data["assets"]) == digest(assets),
                            "wrong catalog")
                else:
                    first, second, confirmation = value
                    urls = [first["image_url"], second["image_url"]]
                    media = vision.media(urls)
                    frames = tuple(row["sha256"] for row in media)
                    value = confirmation["text"]
                    live = cid
                    observed = observation["observed_ns"]
                    require(type(observed) is int and observed > 0 and digest(observation) == digest(dict(
                        position=position, decision_id=self.decision_id, request_id=ref.request_id,
                        turn=turn, response_sha256=previous, call_id=cid, observed_ns=observed,
                        scene_sha256=state, views=media, confirmation_sha256=_hash(value),
                    )), "foreign or stale observation")
                require(isinstance(value, str) and value.strip() and "<|" not in value, "result text")
                outputs.append((cid, value))
                expected.append(dict(role="tool", tool_call_id=cid, content=value))
            require(_hash(outputs) == ref.results_sha256, "unbound batch results")
            history.append((previous, ref.results_sha256, digest(frames)))
        require(cursor == len(events) and live is not None, "missing observation or extra item")
        require(CALLS[0] in used or catalog.decode() in initial["content"]
                or catalog.decode() in instructions, "no inline catalog")
        normalized = vision.normalized(events, {live: observation}, live, allow_trim=False)
        actual = sdk.initial_messages(instructions, normalized, require_user=False)
        require(_hash(expected) == _hash(actual), "SDK projection drift")
        actual.append(vision.carrier(urls))
        return actual, media, tuple(history), names


@dataclass(frozen=True, kw_only=True)
class InitialInput(NativeInput):
    """Opt-in prefix only. History has one entry per answer, never one per tool."""

    reads: InitialReads
    items: bytes
    catalog: bytes
    state: str
    instructions: str
    pending: bytes

    def _project(self, control: bytes, card: bytes, *, observe: bool = False) -> tuple:
        require(not observe and self.ledger is None and self.journal is None, "mixed history")
        body = json.loads(self.wire, object_pairs_hook=_unique)
        tools = json.dumps(body["tools"], ensure_ascii=False).encode()
        enabled = tuple(t["function"]["name"] for t in body["tools"])
        require(sha(tools) == self.schema_sha and len(enabled) == len(set(enabled)) == 13
                and {ADD, *CALLS} <= set(enabled), "schema drift")
        messages, media, history, names = self.reads.rebuild(
            self.instructions, self.items, self.catalog, self.state
        )
        pending = json.loads(self.pending, object_pairs_hook=_unique)
        require(sha(self.pending) == self.reads.pending_sha256
                and json.dumps(pending["messages"]) == json.dumps(messages)
                and json.dumps(pending["tools"], ensure_ascii=False).encode() == tools, "pending request drift")
        require(set(body) == {"messages", "tools"} and json.dumps(body["messages"]) == json.dumps(messages)
                and tuple(row["sha256"] for row in media) == self.images, "native history drift")
        for m in messages:
            for call in m.get("tool_calls", ()):
                fn = call["function"]
                fn["arguments"] = _arguments(fn["arguments"])
        images = tuple(base64.b64decode(part["image_url"]["url"].split(",", 1)[1], validate=True)
                       for part in messages[-1]["content"])
        messages[-1]["content"] = [{"type": "text", "text": ""}, {"type": "image"}, {"type": "image"}]
        roster = dict(protocol="scenersi.f1.v2", version=1, status="success", available_assets=names)
        source = b.FrozenSource(json.dumps(messages).encode(), tools, images,
                                json.dumps(roster, separators=(",", ":")).encode(), control, card, b"")
        return source, history, None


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
        if isinstance(self.capture, InitialInput):
            require(self.capture.ledger is None and self.capture.journal is None, "mixed history")
            return digest([self.capture.reads.protocol, super().pin(), sha(self.capture.wire),
                           self.capture.schema_sha, self.capture.images, self.capture.state,
                           sha(self.capture.catalog), sha(self.capture.reads.model_dump_json().encode())])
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
