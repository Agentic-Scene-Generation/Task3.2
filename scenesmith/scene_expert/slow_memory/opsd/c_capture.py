"""Single-use C evidence at the sampler / SDK / recorder boundaries. No transport."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field

from ...qwen4 import native_attribution as attribution
from . import calibration_v2 as c
from . import fast_v2 as f
from .schema import Hash, Job, Nat, check, digest


class Draw(f.F1):
    """Capture before SDK execution. Keep sampler bytes separate from the translated response."""

    arm: c.ArmName
    request: Hash
    sdk_reply: bytes
    original: bytes | None
    token_ids: tuple[Nat, ...] = ()
    captured_ns: Nat

    def calls(self, encode: c.Encoder, *, require_sample: bool) -> list:
        """Reconcile the exact selected tokens with the ordered SDK call."""
        reply = f._read_json(self.sdk_reply)
        (choice,) = reply["choices"]
        msg = choice["message"]
        calls = msg["tool_calls"]
        check(
            msg["role"] == "assistant"
            and choice["finish_reason"] == "tool_calls"
            and calls
            and f.unique(tuple(v["id"] for v in calls)),
            "invalid SDK reply",
        )
        if self.original is None:
            check(not require_sample and not self.token_ids, "missing BF16 sample")
            return calls
        check(
            self.token_ids
            and self.token_ids == encode(self.original)
            and len(calls) == 1,
            "reply token drift",
        )
        (call,) = calls
        fn = call["function"]
        sample = attribution.Sample(
            self.request, digest(self.original), self.original, (), ()
        )
        args = fn["arguments"]
        actual = f._read_json(args.encode()) if isinstance(args, str) else args
        check(
            call["id"] == self.request
            and fn["name"] == f.ADD
            and f._read_json(sample.proposal().encode()) == actual,
            "raw proposal drift",
        )
        return calls


class Callback(f.F1):
    """Independent recorder sidecar. An arm commits to its raw bytes via arm.log."""

    request: Hash
    draw: Hash
    call_ids: tuple[str, ...] = Field(min_length=1)
    origin: Literal["designer", "controller", "unknown"]
    motion: Literal[
        "xy_yaw", "fallback_opening", "fallback_bounds", "controller", "unknown"
    ]
    dispatch: Hash
    receipts: Hash
    transition: Hash
    readers: tuple[Hash, Hash]
    immediate: Hash
    delivery: Hash
    captured_ns: Nat

    @classmethod
    def record(
        cls, draw: Draw, trace: f.Trace, record: c.GeometryRecord, captured_ns: int
    ) -> Callback:
        """Seal SDK callback bytes and independent inventory reads at delivery."""
        check(
            draw.arm == record.arm
            and trace.dispatch
            and trace.receipts
            and trace.immediate
            and trace.delivery,
            "incomplete capture",
        )
        return cls(
            request=draw.request,
            draw=draw.pin,
            captured_ns=captured_ns,
            call_ids=tuple(v["id"] for v in f._read_json(trace.dispatch)),
            origin=trace.origin,
            motion=record.motion,
            dispatch=digest(trace.dispatch),
            receipts=digest(trace.receipts),
            transition=record.pin,
            readers=tuple(v.reader for v in trace.immediate.reads),
            immediate=record.immediate.pin,
            delivery=record.delivery.pin,
        )


class Material(f.F1):
    """Raw records sealed with the archive. Never derive these from an outcome."""

    draw: Draw
    recorder: bytes


def request_pin(scope: Hash, arm: c.ArmName, job: Job, pre: Hash, wire: Hash) -> Hash:
    """Bind one independent launch to the frozen plan, observation and ordered input."""
    return digest(
        b"/".join(
            (scope.encode(), arm.encode(), job.wire(), pre.encode(), wire.encode())
        )
    )


def claim(directory: Path, request: Hash) -> None:
    """Consume one request before any draw. Interrupted claims are never retried."""
    check(len(request) == 64 and set(request) <= set("0123456789abcdef"), "request id")
    with (directory / request).open("xb") as stream:
        stream.write(request.encode())
        stream.flush()
        os.fsync(stream.fileno())


def verify(
    scope: Hash,
    cal: c.Calibration,
    records: tuple[c.GeometryRecord, ...],
    readers: tuple[Hash, Hash],
    materials: tuple[Material, ...],
    encode: c.Encoder,
) -> tuple[Hash, ...]:
    """Check all raw inputs before geometry review. No asserted outcome is accepted."""
    reg = cal.registration
    obs = reg.observations[-1]
    c_order = tuple(m.draw.arm for m in materials)
    check(
        c_order
        == tuple(r.arm for r in records)
        == tuple(a.arm for a in cal.arms)
        == c.ARMS
        and f.unique(readers),
        "missing or reordered material",
    )
    seen = set()
    for a, wire, r, m in zip(cal.arms, reg.sent, records, materials, strict=True):
        t, draw = a.trace, m.draw
        check(
            a.job
            and a.sent
            and digest(a.sent) == wire
            and a.pre == obs.pin
            and t
            and t.observation == obs.pin
            and t.dispatch
            and t.receipts
            and t.immediate
            and t.delivery,
            "incomplete capture",
        )
        key = request_pin(scope, a.arm, a.job, a.pre, wire)
        cb = Callback.decode(m.recorder)
        check(
            digest(m.recorder) == a.log
            and cb.request == draw.request == key
            and cb.draw == draw.pin
            and a.start <= draw.captured_ns <= cb.captured_ns <= a.end,
            "recorder drift",
        )
        calls = draw.calls(encode, require_sample=reg.source.domain == "open")
        ids = tuple(row["id"] for row in calls)
        check(
            calls == f._read_json(t.proposal) == f._read_json(t.dispatch)
            and cb.call_ids == ids
            and not seen.intersection(ids)
            and cb.origin == t.origin == "designer"
            and t.action(obs)
            and cb.motion == r.motion == "xy_yaw"
            and cb.dispatch == digest(t.dispatch)
            and cb.receipts == digest(t.receipts) == r.receipt
            and cb.transition == r.pin
            and cb.readers == readers
            and all(
                tuple(v.reader for v in out.reads) == readers
                for out in (t.immediate, t.delivery)
            )
            and cb.immediate == r.immediate.pin
            and cb.delivery == r.delivery.pin,
            "unattributed action or snapshot drift",
        )
        seen.update(ids)
    return tuple(m.pin for m in materials)
