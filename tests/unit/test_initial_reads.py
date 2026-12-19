"""CPU public fixtures for the signed initial C read protocol. No model or live tools."""
from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import zlib

import pytest

# This also lets the exported patch run under --noconftest, outside the source tree.
ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "control/c_receiver.py").exists():
    sys.path.insert(0, str(ROOT))

from control import c_receiver as rx
from scenesmith.scene_expert.qwen4 import decision_spans as spans
from scenesmith.scene_expert.qwen4 import native_history as nh
from scenesmith.scene_expert.qwen4.designer_feedback import _hash
from scenesmith.scene_expert.slow_memory.opsd import c_bf16 as bridge, c_capture as capture

c, f, g = rx.c, rx.f, rx.c.geometry
raw, sha = rx._raw, nh.sha
L, O = nh.CALLS
W = nh.ADD
ARGS = dict(asset_id="bench", x=2, y=3, yaw=90)
CATALOG = [dict(id=name, name=name, type="furniture", scale_factor=1,
                dimensions=dict(width=1.0, depth=1.0)) for name in ("bench", "stool")]
LISTED = raw(dict(success=True, count=2, assets=CATALOG)).decode()
PROMPT = "Place a bench and a stool."
SCENE = sha(b"synthetic-empty-C-frame")
DECISION = "b12-public"
VERSION = "scenersi.initial-reads.v1"
PAIRS = [(seq, content) for seq in ("OL", "LO", "L/O", "O") for content in (None, "")]


def tools() -> list:
    """Public tool shapes. Unused schemas are inert synthetic controls."""
    out = []
    for name in (L, O, W, *(f"unused_{k}" for k in range(10))):
        fields = {k: {"type": "string" if k == "asset_id" else "number"} for k in ARGS}
        props = fields if name == W else {}
        schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
        out.append(dict(type="function", function=dict(name=name, parameters=schema)))
    return out


@lru_cache(None)
def images(seed: int = 0) -> tuple:
    """In-memory PNG test buffers only. C requires two distinct decoded 1536-square inputs."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    urls = []
    for view in (0, 1):
        row = b"\0" + bytes([20 + seed, 23 + 77 * view, 76]) * 1536
        header = struct.pack(">IIBBBBB", 1536, 1536, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        png += chunk(b"IDAT", zlib.compress(row * 1536, 6)) + chunk(b"IEND", b"")
        urls.append(rx.vision.PNG + base64.b64encode(png).decode())
    return tuple(urls), rx.vision.media(urls)


def setup_floor() -> dict:
    """One fabricated shell, two distinct future placements and no prior edit."""
    mat = tuple(float(i % 5 == 0) for i in range(16))
    shell = tuple(f.Instance(identity=a, asset=a, matrix=mat, scale=1.) for a in ("floor", "wall"))
    state = f.Snapshot(version=0, state=SCENE, objects=shell)
    frame = c.SceneFrame(coordinates=sha(b"local"), boundary=sha(rx.Taxonomy().boundary.encode()),
                         room=(8., 6.), axes="xy-center-z-up", lengths="m", yaw="ccw-degrees", shell=shell)

    def rect(name, x, y):
        return g.Box(key=name, asset=name, size=(1., 1.), pose=(x, y, 0.), z=0., roll=0., pitch=0.)

    layout = g.Layout(reader="upright-rect.v1", frame_sha=frame.pin, pre_sha=state.state,
                      obligation_sha=sha(PROMPT.encode()), room=frame.room, fixed=(),
                      openings=(rect("door", 0.5, 0.5),), passages=(rect("path", 2., 0.5),),
                      target=rect("bench", 2., 3.).part, required=(rect("stool", 4., 3.).part,),
                      candidates=((rect("stool", 4., 3.),), (rect("stool", 6., 3.),)))
    return dict(state=state, frame=frame, layout=layout, duties=("a bench", "a stool"),
                menu=((2., 3., 90.), (4., 3., 90.)), policy=sha(b"public mock"),
                seed=9, remaining=c.Budget(calls=3, tokens=512, milliseconds=2000),
                equivalent=False, rendered_sha=sha(b"untested renderer"))


def assistant(calls, content, reasoning=False):
    msg = dict(role="assistant", content=content, tool_calls=calls)
    if reasoning:
        msg["reasoning_content"] = "Check placement."
    return raw(dict(choices=[dict(index=0, message=msg, finish_reason="tool_calls")]))


def fixture(plan="OL", content=None, *, reasoning=False, seed=0, inline=None):
    """Build independent raw replies, SDK events, session binding and next wire."""
    if inline is None:
        inline = plan == "O"
    instructions = "Initial floor." + (" " + raw(CATALOG).decode() if inline else "")
    items = [dict(role="user", content=PROMPT)]
    messages = [dict(content=instructions, role="system"), items[0]]
    urls, views = images(seed)
    previous = None
    turns = []
    observation = None
    for i, group in enumerate(plan.split("/")):
        rid = sha(f"request:{i}:{seed}".encode())[:32]
        position = len(messages)
        calls = []
        if reasoning:
            items.append(dict(type="reasoning", id=f"rs_{i}",
                              summary=[dict(type="summary_text", text="Check placement.")]))
        for j, key in enumerate(group):
            cid = f"call_{i}_{j}_{key}"
            name = {"L": L, "O": O, "W": W, "X": "check_physics"}[key]
            arguments = raw(ARGS).decode() if key == "W" else ("{ }" if key == "L" else "{}")
            calls.append(dict(id=cid, type="function", function=dict(name=name, arguments=arguments)))
            items.append(dict(type="function_call", id=f"fc_{i}_{j}", call_id=cid, name=name,
                              arguments=arguments, status="completed"))
        response = assistant(calls, content, reasoning)
        echo = dict(role="assistant", tool_calls=deepcopy(calls))
        if reasoning:
            echo["reasoning_content"] = "Check placement."
        messages.append(echo)
        outputs = {}
        for call in calls:
            cid = call["id"]
            value = text = LISTED
            if call["function"]["name"] == O:
                text = "Observation completed."
                value = [dict(type="input_image", image_url=url, detail="auto") for url in urls]
                value.append(dict(type="input_text", text=text))
                ref = dict(position=position, decision_id=DECISION, request_id=rid,
                           turn=i, response_sha256=sha(response))
                observation = dict(**ref, call_id=cid, observed_ns=8100+i, scene_sha256=SCENE,
                                   views=deepcopy(views), confirmation_sha256=_hash(text))
            outputs[cid] = text
            items.append(dict(type="function_call_output", call_id=cid, output=value))
            messages.append(dict(role="tool", tool_call_id=cid, content=text))
        turns.append(dict(position=position, turn=i, decision_id=DECISION,
                          request_id=rid, response_sha256=sha(response),
                          previous_response_sha256=previous, results_sha256=_hash(list(outputs.items())),
                          raw=response))
        previous = sha(response)
    messages.append(rx.vision.carrier(list(urls)))
    pending = dict(model=rx.contract.ALIAS, messages=messages, tools=tools(),
                   chat_template_kwargs=dict(reasoning_effort="low", preserve_thinking=True))
    return dict(instructions=instructions, items=items, pending=pending,
                turns=turns, observation=observation)


def prefix(data, extended=True):
    args = dict(prompt=PROMPT, instructions=data["instructions"], items=raw(data["items"]),
                tools=raw(data["pending"]["tools"]), pending=raw(data["pending"]),
                catalog=raw(CATALOG), **setup_floor())
    if not extended:
        return rx.Prefix(**args)
    evidence = nh.InitialReads(protocol=VERSION, decision_id=DECISION,
                               items_sha256=sha(args["items"]), pending_sha256=sha(args["pending"]),
                               turns=tuple(nh.ReadTurn(**x) for x in data["turns"]),
                               observation=raw(data["observation"]))
    return rx.ReadPrefix(**args, reads=evidence)


def compact(data) -> bytes:
    return raw(dict(messages=data["pending"]["messages"], tools=data["pending"]["tools"]))


def native_args(data):
    wire = compact(data)
    schema = sha(json.dumps(data["pending"]["tools"], ensure_ascii=False).encode())
    pair = tuple(m["sha256"] for m in data["observation"]["views"])
    return wire, schema, pair


def native_input(p, data):
    return nh.InitialInput(*native_args(data), reads=p.reads, items=p.items, catalog=p.catalog,
                           state=p.state.state, instructions=p.instructions, pending=p.pending)


def check_prefix(data):
    p = prefix(data)
    decoded = rx.decode_prefix(p.encode())
    assert decoded.pin == p.pin and decoded == p
    items = json.loads(p.items)
    messages, media = rx._history(decoded, items)
    assert raw(messages) == raw(data["pending"]["messages"])
    observed, slots = rx.observe(decoded, items)
    assert slots and observed.current == 0 and observed.pending
    assert observed.pre.images == tuple(m["sha256"] for m in media)
    assert rx.request(decoded, "N", b"") == p.pending
    cap = native_input(decoded, data)
    source, history = cap.project(b"", b"")
    assert bridge._native_prefix(decoded, *native_args(data)) == source
    assert f.Registry.decode(source.registry).available_assets == observed.registry.available_assets
    reply = nh.NativeReply(9, capture=cap)
    names = reply.context(source, history, nh.TERMINAL.decode())
    assert names == ("bench", "stool")
    assert len(history) == len(data["turns"])
    actual = json.loads(source.messages)
    assert [m["role"] for m in actual] == [m["role"] for m in messages]
    assert [m for m in actual if m["role"] == "tool"] == [m for m in messages if m["role"] == "tool"]
    assert sum(m["role"] == "assistant" for m in actual) == len(history)
    assert [part["type"] for part in actual[-1]["content"]] == ["text", "image", "image"]
    assert source.reply == b""
    return p, source, history, reply, names


class ByteCodec:
    """Only a synthetic sampler for checking exact byte spans."""
    @staticmethod
    def recover(ids, sample):
        assert tuple(sample) == ids
        return tuple(bytes([i]) for i in ids)

    @staticmethod
    def encode(text):
        return tuple(text.encode())

    @staticmethod
    def decode(ids):
        return bytes(ids)


def raw_read(calls):
    blocks = [f"<tool_call>\n<function={row['function']['name']}>\n</function>\n</tool_call>"
              for row in calls]
    return ("</think>\n" + "\n".join(blocks)).encode() + nh.TERMINAL


# Separate sampler literal, not transcribed from the SDK receipt or an outcome.
WRITE = (b"</think>\n<tool_call>\n<function=add_furniture_to_scene_tool>\n"
         b"<parameter=asset_id>\nbench\n</parameter>\n<parameter=x>\n2\n</parameter>\n"
         b"<parameter=y>\n3\n</parameter>\n<parameter=yaw>\n90\n</parameter>\n"
         b"</function>\n</tool_call><|im_end|>")


def successor(p, previous, reply, names, *, args=ARGS, identity=None):
    """Only the already verified pending request gets this synthetic, independent ADD."""
    last = p.reads.turns[-1]
    assert previous == sha(last.raw)
    rid = sha(raw([p.pin, sha(p.pending), previous, len(p.reads.turns)]))
    assert rid not in {r.request_id for r in p.reads.turns}
    call = dict(id=identity or rid, type="function",
                function=dict(name=W, arguments=json.dumps(args)))
    draw = capture.Draw(arm="N", request=rid, sdk_reply=assistant([call], None),
                        original=WRITE, token_ids=tuple(WRITE), captured_ns=19000)
    (seen,) = draw.calls(tuple, require_sample=True)
    assert seen == call and reply.classify(WRITE, tuple(WRITE), ByteCodec(), names) == "SINGLE_ADD"
    fields = spans.segment_reply(WRITE, ByteCodec.recover(tuple(WRITE), WRITE),
                                 assets=frozenset(names), observed=True, terminal=nh.TERMINAL)
    assert [s.kind for s in fields] == ["write", "asset", "x", "y", "yaw"]
    assert not any(s.reason for s in fields) and not spans.loss_mask(fields, frozenset())
    return dict(id=rid, previous=previous, turn=len(p.reads.turns), request_sha=sha(p.pending),
                original=WRITE.decode(), response=draw.sdk_reply.decode(), label="SINGLE_ADD",
                mask=[], decision="NO_UPDATE")


def receipt(plan, content, reasoning=False):
    data = fixture(plan, content, reasoning=reasoning)
    p, source, history, reply, names = check_prefix(data)
    reads = []
    for t, event in zip(p.reads.turns, history, strict=True):
        msg = json.loads(t.raw)["choices"][0]["message"]
        assert msg["content"] == content and event[0] == sha(t.raw)
        calls = msg["tool_calls"]
        sample = raw_read(calls)
        pieces = ByteCodec.recover(tuple(sample), sample)
        kind = reply.classify(sample, tuple(sample), ByteCodec(), names)
        segments = spans.segment_reply(sample, pieces, assets=frozenset(names), observed=False,
                                       terminal=nh.TERMINAL)
        if len(calls) == 2:
            assert kind == "MULTI_CALL"
            assert nh.audit_attempt(sample, pieces, frozenset(names)) == "MULTI_ACTION"
            assert all(s.reason == "AMBIGUOUS_BATCH" and not s.indices for s in segments)
            assert not spans.loss_mask(segments, spans.KINDS)
        else:
            assert kind == "READ_ONLY"
        draw = capture.Draw(arm="N", request=t.response_sha256, sdk_reply=t.raw,
                            original=sample, token_ids=tuple(sample), captured_ns=7500)
        with pytest.raises(ValueError):
            draw.calls(tuple, require_sample=True)
        reads.append(dict(request=t.request_id, turn=t.turn, position=t.position,
                          previous=t.previous_response_sha256, raw_response=t.raw.decode(),
                          result_hash=t.results_sha256, response_hash=sha(t.raw), history=event,
                          label=kind, mask=[]))
    next_write = successor(p, history[-1][0], reply, names)
    messages = data["pending"]["messages"]
    assert len(messages) == 3 + len(reads) + len(plan.replace("/", ""))
    assert all("content" not in m for m in messages if m["role"] == "assistant")
    assert [m["role"] for m in messages[-2:]] == ["tool", "user"]
    # Retain roles, tool IDs, original argument spelling, output text and view digests.
    displayed = deepcopy(messages)
    displayed[-1]["content"] = data["observation"]["views"]
    return dict(plan=plan, content=content, reasoning=reasoning, prefix=p.pin,
                sdk=sha(p.items), pending=sha(p.pending), visible=displayed,
                observation=data["observation"], source=source.pin(), reply_pin=reply.pin(),
                tool_schema=reply.capture.schema_sha, reads=reads, next_write=next_write)


@pytest.mark.parametrize("plan,content", PAIRS)
def test_read_then_single_write(plan, content):
    result = receipt(plan, content)
    assert len(result["reads"]) == 1 + plan.count("/")


@pytest.mark.parametrize("plan", ["OL", "LO", "L/O", "O"])
def test_encoding_preserves_original_boundary(plan):
    a, b = [prefix(fixture(plan, v)) for v in (None, "")]
    assert a.items == b.items and a.pending == b.pending and a.pin != b.pin
    for x, y in zip(a.reads.turns, b.reads.turns, strict=True):
        assert x.raw != y.raw and x.response_sha256 != y.response_sha256
    assert rx._history(a, json.loads(a.items)) == rx._history(b, json.loads(b.items))


def test_reasoning_is_bound_to_the_answer():
    r = receipt("OL", "", True)
    assert r["visible"][2]["reasoning_content"] == "Check placement."


def legacy(plan):
    data = fixture(plan)
    old = prefix(data, False)
    encoded = old.encode()
    original = rx.Prefix.decode(encoded)
    assert original.encode() == encoded
    if hasattr(rx, "decode_prefix"):
        assert type(rx.decode_prefix(encoded)) is rx.Prefix
        assert rx.decode_prefix(encoded).encode() == encoded
    log = dict(plan=plan, prefix=old.pin, items=sha(old.items), pending=sha(old.pending))
    try:
        messages, _ = rx._history(original, json.loads(old.items))
        log["history"] = sha(raw(messages))
        obs, _ = rx.observe(original, json.loads(old.items))
        log["observation"] = obs.pin
    except ValueError as exc:
        log["history"] = str(exc)
    native = nh.NativeInput(*native_args(data))
    try:
        source, events = native.project(b"", b"")
        log.update(native=source.pin(), events=events, sampler=nh.NativeReply(9, capture=native).pin())
        if hasattr(bridge, "_native_prefix"):
            assert bridge._native_prefix(old, *native_args(data)) == source
    except ValueError as exc:
        log["native"] = str(exc)
    return log


@pytest.mark.parametrize("plan", ["OL", "LO", "L/O", "O"])
def test_original_interfaces(plan):
    row = legacy(plan)
    assert ("observation" in row) == (plan in ("L/O", "O"))
    assert ("events" in row) == (plan == "L/O")
    if plan in ("OL", "LO"):
        assert row["history"] == "skipped or foreign action"
        assert row["native"] == "history order"


def test_no_relabel_or_journal_upgrade():
    data = fixture("OL")
    p, source, history, reply, names = check_prefix(data)
    with pytest.raises(ValueError, match="native source drift"):
        reply.context(source, history * 2, nh.TERMINAL.decode())
    with pytest.raises(ValueError, match="missing journal"):
        reply.capture.restore()
    with pytest.raises(ValueError, match="mixed history"):
        replace(reply.capture, ledger=nh.VisitLedger("a"*64, ())).project(b"", b"")
    with pytest.raises(ValueError, match="proposal drift"):
        successor(p, history[-1][0], reply, names, args=dict(ARGS, x=7))
    with pytest.raises(ValueError, match="proposal drift"):
        successor(p, history[-1][0], reply, names, identity="foreign")


def test_multiple_receipts_have_distinct_token_owners():
    data = fixture("OL")
    _, source, _, reply, _ = check_prefix(data)
    # Diagnostic receipt envelope, not a BF16 tokenizer or chat template.
    slots = [m for m in json.loads(source.messages) if m["role"] == "tool"]
    wire = b"".join(b"<|im_start|>tool\n" + s["content"].encode() + b"\n<|im_end|>\n" for s in slots)
    view = SimpleNamespace(wire=wire, prompt=tuple(wire), views=[SimpleNamespace(start=len(wire))])
    labels = reply.origins(ByteCodec(), view, source)
    for s in slots:
        assert labels.count("tool:" + s["tool_call_id"]) == len(s["content"].encode())


NEGATIVES = (
    "swap_outputs", "missing_output", "missing_call", "replay_output", "wrong_id",
    "call_reorder", "wrong_sdk_arguments", "wrong_raw_arguments", "duplicate_json_key",
    "split_in_items", "split_in_pending", "split_in_both", "combined_two_answers",
    "broken_previous", "foreign_decision", "missing_turn", "wrong_position", "reused_request",
    "foreign_observation_ref", "wrong_observer", "borrowed_images", "wrong_view_order",
    "duplicate_pixels", "stale_view", "scene_version", "stale_snapshot", "wrong_confirmation",
    "mid_batch_image", "empty_content_visible", "null_visible", "missing_image",
    "tampered_catalog", "missing_catalog", "fake_catalog_count", "bad_text", "omitted_content",
    "mixed_write", "premature_write", "nonread", "extra_arguments", "second_observation",
    "duplicate_list", "duplicate_id", "reversed_visible_results", "extra_history", "bad_stop",
    "unsealed_raw", "forged_binding", "unknown_protocol", "missing_raw_sidecar", "no_turns",
    "lost_reasoning", "changed_pending", "no_observation", "inconsistent_reply",
    "tampered_items_pin", "foreign_observation_time", "unbound_successor", "bad_legacy_null",
)


def invalid(name):
    """Alter one evidence channel. Re-seal the outer test record for internal checks."""
    separate = {"broken_previous", "foreign_decision", "missing_turn", "wrong_position",
                "reused_request", "combined_two_answers"}
    shape = dict(mixed_write="OW", premature_write="W/O", nonread="XO",
                 second_observation="OO", duplicate_list="LL/O", missing_catalog="O",
                 no_observation="L")
    plan = shape.get(name, "L/O" if name in separate else "OL")
    data = fixture(plan, "" if name == "empty_content_visible" else None,
                   reasoning=name == "lost_reasoning", inline=False)
    items = data["items"]
    messages = data["pending"]["messages"]
    obs = data["observation"]
    first, last = data["turns"][0], data["turns"][-1]
    original = json.loads(first["raw"])
    msg = original["choices"][0]["message"]
    if name == "swap_outputs":
        items[3], items[4] = items[4], items[3]
    elif name == "missing_output":
        items.pop(3)
    elif name == "missing_call":
        items.pop(2)
    elif name == "replay_output":
        items.append(deepcopy(items[-1]))
    elif name == "wrong_id":
        items[3]["call_id"] = "x"
    elif name == "call_reorder":
        items[1], items[2] = items[2], items[1]
    elif name == "wrong_sdk_arguments":
        items[2]["arguments"] = "{}"
    elif name == "wrong_raw_arguments":
        msg["tool_calls"][0]["function"]["arguments"] = "{ }"
    elif name == "duplicate_json_key":
        first["raw"] = first["raw"].replace(b'"content":null', b'"content":null,"content":null')
    elif name in {"split_in_items", "split_in_pending", "split_in_both"}:
        if name != "split_in_pending":
            items[2], items[3] = items[3], items[2]
        if name != "split_in_items":
            second = messages[2]["tool_calls"].pop()
            messages.insert(4, {"role": "assistant", "tool_calls": [second]})
    elif name == "combined_two_answers":
        items[2], items[3] = items[3], items[2]
    elif name == "broken_previous":
        last["previous_response_sha256"] = sha(b"other")
    elif name == "foreign_decision":
        first["decision_id"] = "other"
    elif name == "missing_turn":
        data["turns"].pop(0)
    elif name == "wrong_position":
        last["position"] -= 1
    elif name == "reused_request":
        last["request_id"] = first["request_id"]
    elif name == "foreign_observation_ref":
        data["observation"] = fixture("LO")["observation"]
    elif name == "wrong_observer":
        obs["call_id"] = items[2]["call_id"]
    elif name == "borrowed_images":
        other = fixture("OL", seed=3)
        items[3] = other["items"][3]
        messages[-1] = other["pending"]["messages"][-1]
        data["observation"] = other["observation"]
    elif name == "wrong_view_order":
        items[3]["output"][:2] = items[3]["output"][:2][::-1]
    elif name == "duplicate_pixels":
        items[3]["output"][1] = items[3]["output"][0]
    elif name == "stale_view":
        obs["scene_sha256"] = sha(b"old")
    elif name == "wrong_confirmation":
        items[3]["output"][-1]["text"] = "other"
    elif name == "mid_batch_image":
        messages.insert(4, messages.pop())
    elif name in {"empty_content_visible", "null_visible"}:
        messages[2]["content"] = msg["content"]
    elif name == "missing_image":
        messages[-1]["content"].pop()
    elif name == "tampered_catalog":
        items[4]["output"] = LISTED.replace("stool", "other")
    elif name == "fake_catalog_count":
        items[4]["output"] = LISTED.replace('"count":2', '"count":2.0')
    elif name == "bad_text":
        msg["content"] = " "
    elif name == "omitted_content":
        del msg["content"]
    elif name == "extra_arguments":
        msg["tool_calls"][0]["function"]["arguments"] = items[1]["arguments"] = '{"k":1}'
    elif name == "duplicate_id":
        msg["tool_calls"][1]["id"] = msg["tool_calls"][0]["id"]
    elif name == "reversed_visible_results":
        messages[3], messages[4] = messages[4], messages[3]
    elif name == "extra_history":
        messages.insert(1, dict(role="user", content="extra"))
    elif name == "bad_stop":
        original["choices"][0]["finish_reason"] = "length"
    elif name == "unsealed_raw":
        first["raw"] += b" "
    elif name == "forged_binding":
        first["results_sha256"] = sha(b"other")
    elif name == "no_turns":
        data["turns"].clear()
    elif name == "lost_reasoning":
        items.pop(1)
    elif name == "no_observation":
        data["observation"] = fixture("O")["observation"]
    elif name == "foreign_observation_time":
        obs["observed_ns"] = False
    elif name not in (set(shape) | {"scene_version", "stale_snapshot", "unknown_protocol",
                     "missing_raw_sidecar", "changed_pending", "inconsistent_reply",
                     "tampered_items_pin", "unbound_successor", "bad_legacy_null"}):
        raise AssertionError(name)
    if name != "unsealed_raw":
        if name != "duplicate_json_key":
            first["raw"] = raw(original)
        first["response_sha256"] = sha(first["raw"])
    p = prefix(data)
    if name in {"scene_version", "stale_snapshot"}:
        p = p.model_copy(update={"state": p.state.model_copy(update=(
            {"version": 1} if name == "scene_version" else {"state": sha(b"stale")}))})
    if name == "unknown_protocol":
        return "decode", lambda: rx.decode_prefix(p.encode().replace(VERSION.encode(), b"bad-version"))
    if name == "missing_raw_sidecar":
        return "decode", lambda: rx.ReadPrefix.decode(prefix(data, False).encode())
    if name == "bad_legacy_null":
        return "decode", lambda: rx.decode_prefix(raw(dict(json.loads(p.encode()), reads=None)))
    if name in {"changed_pending", "tampered_items_pin"}:
        field = "pending_sha256" if name == "changed_pending" else "items_sha256"
        p = p.model_copy(update={"reads": p.reads.model_copy(update={field: sha(b"foreign")})})
    if name == "inconsistent_reply":
        cap = replace(native_input(p, data), wire=compact(fixture("LO")))
        return "native", lambda: cap.project(b"", b"")
    if name == "unbound_successor":
        cap = replace(native_input(p, data), pending=p.pending+b" ")
        return "native", lambda: cap.project(b"", b"")
    return "C", lambda: rx._history(rx.decode_prefix(p.encode()), items)


def rejected(name):
    layer, probe = invalid(name)
    with pytest.raises(ValueError) as err:
        probe()
    return dict(case=name, layer=layer, status="REJECT", reason=str(err.value).splitlines()[0])


@pytest.mark.parametrize("name", NEGATIVES)
def test_reject(name):
    rejected(name)


def test_no_inference_from_flat_split():
    """A re-serialized fake split can resemble an old prefix. The new pin is mandatory."""
    d = fixture("LO")
    events, messages = d["items"], d["pending"]["messages"]
    events[2], events[3] = events[3], events[2]
    second = messages[2]["tool_calls"].pop()
    messages.insert(4, {"role": "assistant", "tool_calls": [second]})
    old = prefix(d, False)
    assert rx._history(old, events)[0] == messages  # legacy behavior, no proof of raw grouping
    extended = prefix(d)
    assert old.pin != extended.pin
    with pytest.raises(ValueError, match="call boundary"):
        rx._history(extended, events)
    with pytest.raises(ValueError):
        rx.ReadPrefix.decode(old.encode())


def test_visible_collision_cannot_swap_raw_history():
    a, b = fixture("LO"), fixture("LO", "")
    p = prefix(a)
    source, hist = native_input(p, a).project(b"", b"")
    other = nh.NativeReply(9, capture=native_input(prefix(b), b))
    with pytest.raises(ValueError, match="native source drift"):
        other.context(source, hist, nh.TERMINAL.decode())


@pytest.mark.parametrize("plan,content", PAIRS)
def test_sdk_shape_and_sealed_results(plan, content):
    """Independently check the public OpenAI SDK type and session binding convention."""
    from openai.types.responses.response_input_param import ResponseInputParam
    from pydantic import TypeAdapter

    data = fixture(plan, content)
    assert TypeAdapter(ResponseInputParam).validate_python(data["items"], strict=True) == data["items"]
    prefix_record = prefix(data)
    msgs = data["pending"]["messages"]
    for answer in prefix_record.reads.turns:
        msg = json.loads(answer.raw)["choices"][0]["message"]
        first = answer.position + 1
        outputs = {m["tool_call_id"]: m["content"] for m in msgs[first:first+len(msg["tool_calls"])]}
        dispatch = dict(plan_sha256=sha(b"mock"), arm="N", job_uid="mock", worker_uid="mock",
                        case_id="mock", decision_id=DECISION, request_id="a"*32,
                        request_sha256=sha(b"test"), designer_intent={})
        bound = rx.sdk.binding(dispatch, answer.turn+1, sha(answer.raw), outputs, [])
        assert bound["results_sha256"] == answer.results_sha256
        assert bound["previous_response_sha256"] == answer.response_sha256


@pytest.mark.parametrize("plan", ["OL", "LO", "L/O", "O"])
def test_complete_history_rejected_without_evidence(plan):
    data = fixture(plan)
    p = prefix(data)
    for field in ("turns", "observation", "items_sha256", "pending_sha256"):
        payload = json.loads(p.encode())
        del payload["reads"][field]
        with pytest.raises(ValueError):
            rx.decode_prefix(raw(payload))
    assert type(rx.decode_prefix(prefix(data, False).encode())) is rx.Prefix


def test_new_read_count_is_not_the_old_event_count():
    a = fixture("LO")
    p = prefix(a)
    source, history = native_input(p, a).project(b"", b"")
    assert len(history) == 1 and len(json.loads(source.messages)[2]["tool_calls"]) == 2
    body = json.loads(p.pending)
    body["messages"][2]["content"] = ""
    with pytest.raises(ValueError):
        bridge._native_prefix(p.model_copy(update={"pending": raw(body)}), *native_args(a))


def test_closed_observation_binding():
    """Even when both the SDK and next wire are changed together, keep the old view pin."""
    a = fixture("OL")
    foreign = fixture("OL", seed=4)
    a["items"][3] = foreign["items"][3]
    a["pending"]["messages"][-1] = foreign["pending"]["messages"][-1]
    p = prefix(a)
    with pytest.raises(ValueError, match="foreign or stale observation"):
        rx._history(p, a["items"])
    with pytest.raises(ValueError):
        native_input(p, a).project(b"", b"")


def test_duty_binding_retains_raw_differences():
    a, b = [prefix(fixture("OL", v)) for v in (None, "")]
    x, y = [rx.observe(obj, json.loads(obj.items))[0] for obj in (a, b)]
    assert x.pre.history_sha == y.pre.history_sha and x.pre.images == y.pre.images
    assert x.pre.duty_sha != y.pre.duty_sha and x.pin != y.pin
