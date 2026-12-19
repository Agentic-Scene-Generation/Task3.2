"""One offline visit; use actual sampled ADDs as history for requests five and seven."""

from __future__ import annotations

import base64
from dataclasses import asdict, replace
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image, ImageDraw
import pytest

from scenesmith.scene_expert.qwen4 import bf16_readonly as ro, binding_v2 as b
from scenesmith.scene_expert.qwen4 import native_history as nh, tensor_reader as tr
from scenesmith.scene_expert.qwen4.contract import digest, sha
from scenesmith.scene_expert.qwen4.tensor_recorder import Recorder
from tests.unit.test_f1_worker import _full_case, _native_input, processor_root


def _save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def _frames(placements: list[dict]) -> tuple[bytes, ...]:
    """Render two distinct synthetic rasters from the actually recorded placements."""
    result = []
    for flip, color in enumerate(("navy", "green")):
        image = Image.new("RGB", (1536, 1536), color)
        draw = ImageDraw.Draw(image)
        instances = {}
        for placement in placements:
            pos = placement["position"]
            x, y = [int(768 + 65 * pos[k]) for k in ("x", "y")]
            if flip:
                x, y = y, 1536 - x
            # Show repeated placements at one coordinate as concentric outlines.
            instances[x, y] = instances.get((x, y), 0) + 1
            radius = 12 * instances[x, y]
            draw.rectangle(
                (x - radius, y - radius, x + radius, y + radius), outline="white", width=3
            )
        buf = BytesIO()
        image.save(buf, format="PNG")
        result.append(buf.getvalue())
    return tuple(result)


class Visit:
    def __init__(self) -> None:
        capture, self.empty, _ = _native_input()
        self.tools = json.loads(capture.wire)["tools"]
        self.schema = capture.schema_sha
        self.messages = json.loads(capture.wire)["messages"][:2]
        self.initial = digest(self.messages)
        self.events: list[nh.ToolEvent] = []
        self.placements: list[dict] = []
        self.version = 1
        roster = json.loads(capture.wire)["messages"][3]["content"]
        self.append(nh.CALLS[0], "{ }", roster, "{ }")
        self.observe()

    def append(
        self, name: str, proposal: str, response: str, invoked: str, frames: tuple[str, ...] = ()
    ) -> None:
        cid = f"visit-{len(self.events)+1}"
        turn = dict(
            role="assistant",
            tool_calls=[
                dict(id=cid, type="function", function=dict(name=name, arguments=proposal))
            ],
        )
        receipt = dict(role="tool", tool_call_id=cid, content=response)
        self.events.append(
            nh.ToolEvent(digest(turn), digest(receipt), invoked, self.version, frames)
        )
        self.messages.extend([turn, receipt])

    def observe(self) -> None:
        self.images = _frames(self.placements)
        self.append(nh.CALLS[1], "{}", "Two views attached.", "{}", tuple(map(sha, self.images)))

    def snapshot(self) -> nh.NativeInput:
        carrier = [
            dict(
                type="image_url",
                image_url=dict(
                    detail="auto", url="data:image/png;base64," + base64.b64encode(im).decode()
                ),
            )
            for im in self.images
        ]
        wire = json.dumps(
            dict(messages=self.messages + [dict(role="user", content=carrier)], tools=self.tools)
        ).encode()
        return nh.NativeInput(
            wire,
            self.schema,
            tuple(map(sha, self.images)),
            nh.VisitLedger(self.initial, tuple(self.events)),
        )

    def advance(self, receipt: nh.Execution) -> None:
        self.version += 1
        self.placements.append(json.loads(receipt.result))
        self.append(nh.ADD, receipt.arguments, receipt.result, receipt.arguments)
        self.observe()


def _execute(draw: ro.Draw, *, rewrite: bool) -> nh.Execution:
    """Synthetic dispatch. Decode field lines separately from the recorder's byte matcher."""
    lines = draw.raw.decode().splitlines()
    assert lines.count("<function=add_furniture_to_scene_tool>") == 1
    proposed = {
        line[11:-1]: lines[i + 1] for i, line in enumerate(lines) if line.startswith("<parameter=")
    }
    actual = {k: v if k == "asset_id" else json.loads(v) for k, v in proposed.items()}
    if rewrite:
        actual["x"] += 1
    placement = dict(
        success=True,
        asset_id=actual["asset_id"],
        object_id=draw.request,
        position=dict(x=actual["x"], y=actual["y"], z=0),
        rotation=dict(roll=0, pitch=0, yaw=actual["yaw"]),
    )
    return nh.Execution(draw.pin(), json.dumps(actual), json.dumps(placement))


def _draw(
    root: Path,
    out: Path,
    capture: nh.NativeInput,
    source: b.FrozenSource,
    history: tuple,
    model: tr.TinyAttention,
    seed: int,
    rewrite: bool,
) -> tuple:
    spec = nh.NativeReply(seed, capture=capture)
    plan, grant, _, _ = _full_case(tr.fingerprint(model), seed)
    grant = grant.model_copy(
        update=dict(
            receiver=grant.receiver.model_copy(update={"tools": sha(source.tools)}),
            donor_tools=sha(source.tools),
        )
    )
    version = capture.ledger.events[-1].version
    plan = plan.model_copy(
        update=dict(
            current=version,
            turn=len(history) + 1,
            history=history,
            source=source.pin(),
            input_pin=sha(capture.wire),
            state_sha=digest(history),
            job=digest(["worker-long-cpu", seed, len(history), rewrite]),
            sampling_sha=spec.pin(),
            grant=grant.pin(),
            max_tokens=192,
        )
    )
    out.mkdir()
    invoked = []

    def executor(draw: ro.Draw) -> nh.Execution:
        receipt = _execute(draw, rewrite=rewrite)
        invoked.append(receipt)
        return receipt

    args = out / "read.db", root, plan, grant, source, spec
    paired = []
    with Recorder(*args) as book:
        reader = tr.TensorReader(root, model, book, source.card, spec, execution=executor)
        try:
            result = ro.collect(root, plan, plan.pin(), source, grant, reader, book)
        except ValueError as exc:
            if str(exc) == "executor rewrite" and rewrite:
                label = "EXECUTOR_REWRITE"
            elif str(exc).startswith("native outcome "):
                label = str(exc).removeprefix("native outcome ")
            else:
                raise
        else:
            label = "SINGLE_ADD"
            student, teacher = result.pairs
            for i, s, t in zip(student.identity.mask(), student.rows, teacher.rows, strict=True):
                assert (
                    s.causal == len(student.trace.prompt) + i - 1
                    and t.causal == len(teacher.trace.prompt) + i - 1
                )
                assert all(np.array_equal(x.incremental, x.forced) for x in (s, t))
                paired.append(
                    [i, s.causal, t.causal, sha(s.forced.tobytes()), sha(t.forced.tobytes())]
                )
    with Recorder(*args) as restart:
        assert not restart.claim(plan.key())
    with sqlite3.connect(args[0]) as db:
        event, pid = db.execute(
            "select raw,pid from evidence where kind='native_attempt'"
        ).fetchone()
    reply, trace, _, _ = json.loads(event)
    assert pid == book.pid != os.getpid() and all(
        not cache.count_nonzero() for cache in reader.caches
    )
    record = dict(
        turn=plan.turn,
        seed=seed,
        label=label,
        proposal=reply,
        trace=trace,
        paired=paired,
        input=plan.input_pin,
        source=source.pin(),
        intent=plan.key(),
        reservation=plan.pin(),
        runtime=grant.receiver.runtime,
        recorder=pid,
        inference=os.getpid(),
        restart_refused=True,
    )
    _save(out / "rows.json", record)
    logging.info("VISIT turn=%s seed=%s outcome=%s paired=%s", plan.turn, seed, label, len(paired))
    return record, invoked


def _guards(capture, source, controls, vocab, view):
    def attempt(label, expected, fn):
        with pytest.raises(ValueError, match=expected) as err:
            fn()
        logging.info("REFUSED %s %s", label, err.value)
        controls[label] = str(err.value)

    def changed(label, expected, edit, reseal=False):
        data = json.loads(capture.wire)
        messages = data["messages"]
        edit(messages)
        ledger = capture.ledger
        if reseal:
            ev = list(ledger.events)
            for i in range(len(ev)):
                ev[i] = replace(
                    ev[i],
                    turn_sha=digest(messages[2 + 2 * i]),
                    result_sha=digest(messages[3 + 2 * i]),
                )
            ledger = replace(ledger, events=tuple(ev))
        c = replace(capture, wire=json.dumps(data).encode(), ledger=ledger)
        attempt(label, expected, lambda: c.project(source.control, source.card))

    changed("missing pair", "history prefix", lambda m: m.__delitem__(slice(4, 6)))
    changed("historical text", "callback binding", lambda m: m[5].update(content="different"))
    changed("forged marker", "reserved marker", lambda m: m[5].update(content="<|im_start|>tool"))
    changed("wrong id", "call linkage", lambda m: m[5].update(tool_call_id="wrong"))

    def duplicate(m):
        m[4]["tool_calls"][0]["id"] = m[5]["tool_call_id"] = m[3]["tool_call_id"]

    changed("duplicate id", "call linkage", duplicate, True)
    changed(
        "unknown tool",
        "unsupported historical tool",
        lambda m: m[6]["tool_calls"][0]["function"].update(name="unknown"),
        True,
    )
    changed(
        "out of scope tool",
        "unsupported historical tool",
        lambda m: m[6]["tool_calls"][0]["function"].update(name="move_furniture_tool"),
        True,
    )
    changed(
        "argument spelling",
        "callback binding",
        lambda m: m[2]["tool_calls"][0]["function"].update(arguments="{}"),
    )
    changed(
        "unbound asset",
        "placement arguments",
        lambda m: m[6]["tool_calls"][0]["function"].update(
            arguments='{"asset_id":"lost","x":1,"y":1,"yaw":0}'
        ),
        True,
    )
    changed(
        "boolean coordinate",
        "placement arguments",
        lambda m: m[6]["tool_calls"][0]["function"].update(
            arguments='{"asset_id":"desk","x":true,"y":1,"yaw":0}'
        ),
        True,
    )
    changed(
        "missing required yaw",
        "placement arguments",
        lambda m: m[6]["tool_calls"][0]["function"].update(
            arguments='{"asset_id":"desk","x":1,"y":1}'
        ),
        True,
    )
    changed(
        "changed executed pose",
        "executed pose",
        lambda m: m[7].update(
            content=json.dumps({**json.loads(m[7]["content"]), "position": {"x": 987, "y": 654}})
        ),
        True,
    )
    data = json.loads(capture.wire)
    data["tools"].reverse()
    attempt(
        "schema order",
        "schema drift",
        lambda: replace(capture, wire=json.dumps(data).encode()).project(
            source.control, source.card
        ),
    )
    data = json.loads(capture.wire)
    del data["messages"][-3:-1]
    truncated = replace(
        capture,
        wire=json.dumps(data).encode(),
        ledger=replace(capture.ledger, events=capture.ledger.events[:-1]),
    )
    attempt(
        "missing last observation",
        "stale observation",
        lambda: truncated.project(source.control, source.card),
    )
    changed("role", "history order", lambda m: m[6].update(role="user"))
    changed("reverse images", "image drift", lambda m: m[-1]["content"].reverse())
    ev = capture.ledger.events
    assert len({e.images for e in ev if e.images}) == 3
    for label, events, expected in (
        ("image epoch", ev[:-1] + (replace(ev[-1], version=1),), "callback version"),
        ("call order", (ev[1], ev[0]) + ev[2:], "callback binding"),
    ):
        c = replace(capture, ledger=replace(capture.ledger, events=events))
        attempt(label, expected, lambda: c.project(source.control, source.card))
    stale = replace(capture, images=ev[1].images)
    attempt(
        "stale capture", "stale observation", lambda: stale.project(source.control, source.card)
    )
    left = nh.receipt_ranges(vocab, view, source)[-1][3]
    corrupt = replace(view, prompt=view.prompt[:left] + (0,) + view.prompt[left + 1 :])
    attempt("token drift", "token boundary", lambda: nh.receipt_ranges(vocab, corrupt, source))


def test_long_visit(processor_root: Path, tmp_path: Path) -> None:
    root = processor_root
    visit = Visit()
    model = tr.TinyAttention()
    vocab = b.FrozenVocabulary(root)
    previous = []
    for turn in (3, 5, 7):
        directory = tmp_path / f"request-{turn}"
        directory.mkdir()
        capture = visit.snapshot()
        source, history = capture.project(visit.empty.control, visit.empty.card)
        assert (
            len(history) == turn - 1
            and json.loads(capture.wire)["messages"][: len(previous)] == previous
        )
        previous = json.loads(capture.wire)["messages"][:-1]
        views = b.prepare_views(root, source, source.pin())
        assert len({v.layout.pixels_sha for v in views}) == 1
        arms = {}
        for arm, v in zip(("P", "Z", "M"), views, strict=True):
            prefix, suffix = (
                views[0].wire[: views[0].byte_offset],
                views[0].wire[views[0].byte_offset :],
            )
            addition = {"P": b"", "Z": source.control, "M": source.card}[arm]
            assert v.wire == prefix + addition + suffix
            ranges = nh.receipt_ranges(vocab, v, source)
            assert len(ranges) == turn - 1 and [x[0] for x in ranges] == [
                m["tool_call_id"] for m in previous if m["role"] == "tool"
            ]
            assert sum(x is None for x in v.prompt) == 4608
            (directory / (arm + ".txt")).write_bytes(v.wire)
            arms[arm] = dict(
                ids=v.prompt,
                receipts=ranges,
                pixels=v.layout.pixels_sha,
                spans=[s.model_dump() for s in v.views],
            )
        (directory / "sdk.json").write_bytes(capture.wire)
        _save(directory / "ledger.json", asdict(capture.ledger))
        _save(directory / "mapping.json", arms)
        if turn == 7:
            controls = {}
            _guards(capture, source, controls, vocab, views[0])
            _save(directory / "negative.json", controls)
        # Mechanism coverage: start with the previously recorded smoke-test seed 2.
        # Keep every rejected branch; cap before sampling and preserve raw evidence on exhaustion.
        for seed in range(2, 98):
            record, invoked = _draw(
                root, directory / f"seed-{seed}", capture, source, history, model, seed, False
            )
            if record["label"] != "SINGLE_ADD":
                continue
            args = json.loads(invoked[0].arguments)
            if turn < 7:
                visit.advance(invoked[0])
                break
            if any(float(args[k]) % 1 for k in ("x", "y", "yaw")):
                negative, _ = _draw(
                    root, directory / "rewrite", capture, source, history, model, seed, True
                )
                assert (
                    negative["label"] == "EXECUTOR_REWRITE"
                    and negative["proposal"] == record["proposal"]
                )
                assert not negative["paired"]
                break
        else:
            pytest.fail(f"preregistered seed cap reached at request {turn}")
