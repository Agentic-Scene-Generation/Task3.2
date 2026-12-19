"""Independent CPU consumer of synthetic C material. No model or production authority."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from ..slow_memory.opsd import calibration_v2 as c
from ..slow_memory.opsd import fast_v2 as f
from .add_gate import Index, Pin
from .bf16_ingress import DOMAIN, Registration
from .binding_v2 import FrozenVocabulary
from .contract import require, sha
from .native_attribution import Sample


class Draw(f.F1):
    """Public sampler format. Null means unavailable, never reconstruct from the action."""

    arm: c.ArmName
    request: Pin
    sdk_reply: bytes
    original: bytes | None
    token_ids: tuple[Index, ...] = ()
    captured_ns: Index


class Callback(f.F1):
    """Ordered public recorder fields. Decode before trusting any individual digest."""

    request: Pin
    draw: Pin
    call_ids: tuple[str, ...] = Field(min_length=1)
    origin: Literal["designer", "controller", "unknown"]
    motion: Literal[
        "xy_yaw", "fallback_opening", "fallback_bounds", "controller", "unknown"
    ]
    dispatch: Pin
    receipts: Pin
    transition: Pin
    readers: tuple[Pin, Pin]
    immediate: Pin
    delivery: Pin
    captured_ns: Index


class Material(f.F1):
    """Wire-compatible with C. Keep recorder bytes separate from the original answer."""

    draw: Draw
    recorder: bytes


@dataclass(frozen=True)
class Capture:
    """Three separate inputs. Their pins must come from an independent evidence manifest."""

    material: bytes
    arm: bytes
    geometry: bytes


class Scope(f.F1):
    """Synthetic-only expected bindings. No production issuer or signing mechanism."""

    domain: Literal["worker.synthetic.ingress.1"]
    registration: Pin
    scope: Pin
    pre: Pin
    readers: tuple[Pin, Pin]
    pins: tuple[tuple[Pin, Pin, Pin], ...] = Field(min_length=4, max_length=4)


def _proposal(draw: Draw, trace: f.Trace, vocab: FrozenVocabulary) -> str:
    require(
        draw.original
        and draw.token_ids
        and draw.token_ids == vocab.encode(draw.original.decode()),
        "missing or altered sampler bytes",
    )
    vocab.recover(draw.token_ids, draw.original)
    proposal = Sample(
        draw.request, sha(draw.original), draw.original, (), ()
    ).proposal()
    response = f._read_json(draw.sdk_reply)
    (choice,) = response["choices"]
    msg = choice["message"]
    calls = msg["tool_calls"]
    (call,) = calls
    require(
        choice["finish_reason"] == "tool_calls"
        and msg["role"] == "assistant"
        and call.get("type", "function") == "function"
        and call["function"]["name"] == f.ADD
        and type(call["id"]) is str
        and call["id"] == draw.request
        and calls == f._read_json(trace.proposal)
        and trace.proposal == trace.dispatch,
        "SDK dispatch mismatch",
    )
    args = call["function"]["arguments"]
    actual = f._read_json(args.encode()) if isinstance(args, str) else args
    require(
        type(actual) is dict
        and all(type(actual.get(k)) in (int, float) for k in ("x", "y", "yaw"))
        and f._read_json(proposal.encode()) == actual,
        "original proposal mismatch",
    )
    (receipt,) = f._read_json(trace.receipts)
    require(
        receipt["tool_call_id"] == call["id"] and receipt.get("output"),
        "receipt mismatch",
    )
    result = receipt["output"]
    if isinstance(result, str):
        result = f._read_json(result.encode())
    require(
        result.get("success") is True
        and result.get("asset_id") == actual["asset_id"]
        and result.get("object_id")
        and result["object_id"] in trace.immediate.instances
        and result["object_id"] in trace.delivery.instances,
        "unbound object",
    )
    return call["id"]


def consume(
    scope: Scope,
    registration: Registration,
    items: tuple[Capture, ...],
    vocab: FrozenVocabulary,
    *,
    expected: str,
) -> tuple[str, ...]:
    """Check all four independent envelopes. Return pins only, never eligibility or R input."""
    scope = Scope.model_validate(scope)
    require(
        scope.domain == DOMAIN
        and scope.pin == expected
        and len(items) == 4
        and f.unique(scope.readers),
        "capture scope",
    )
    registration.check(scope.registration)
    keys, ids, caches, sessions, materials = set(), set(), set(), set(), []
    for item, render, pins in zip(items, registration.renders, scope.pins, strict=True):
        require(
            (sha(item.material), sha(item.arm), sha(item.geometry)) == pins,
            "external evidence",
        )
        m = Material.decode(item.material)
        a = c.Arm.decode(item.arm)
        r = c.GeometryRecord.decode(item.geometry)
        d, cb, t = m.draw, Callback.decode(m.recorder), a.trace
        require(
            render.arm == a.arm == r.arm == d.arm
            and a.job
            and a.missing is None
            and a.sent
            and sha(a.sent) == render.wire_sha
            and a.pre == scope.pre
            and a.cache not in caches
            and a.session not in sessions
            and t
            and t.observation == scope.pre
            and t.immediate
            and t.delivery
            and t.dispatch
            and t.receipts,
            "missing or stale C arm",
        )
        key = sha(
            b"/".join(
                (
                    scope.scope.encode(),
                    a.arm.encode(),
                    a.job.wire(),
                    scope.pre.encode(),
                    render.wire_sha.encode(),
                )
            )
        )
        require(
            key == d.request == cb.request
            and key not in keys
            and a.log == sha(m.recorder)
            and d.pin == cb.draw
            and a.start <= d.captured_ns <= cb.captured_ns <= a.end,
            "capture identity or time",
        )
        require(
            t.origin == cb.origin == "designer"
            and cb.motion == r.motion == "xy_yaw"
            and cb.dispatch == sha(t.dispatch)
            and cb.receipts == r.receipt == sha(t.receipts)
            and cb.transition == r.pin
            and cb.readers == scope.readers
            and cb.immediate == r.immediate.pin
            and cb.delivery == r.delivery.pin,
            "attribution or snapshot seal",
        )
        try:
            call_id = _proposal(d, t, vocab)
        except (TypeError, KeyError, AttributeError, IndexError) as exc:
            raise ValueError("invalid SDK record") from exc
        require(
            cb.call_ids == (call_id,) and call_id not in ids, "reused or reordered call"
        )
        for outcome, snapshot in ((t.immediate, r.immediate), (t.delivery, r.delivery)):
            require(
                tuple(x.reader for x in outcome.reads) == scope.readers
                and outcome.state == snapshot.state
                and outcome.instances == snapshot.ids
                and outcome.version == snapshot.version,
                "reader or state drift",
            )
        require(
            t.immediate.version == registration.target.scene_version + 1
            and t.subsequent is not None
            and t.delivery.version == t.immediate.version + len(t.subsequent),
            "missing or stale delivery",
        )
        chain = r.immediate
        for write in t.subsequent:
            require(write.before == chain, "disconnected delivery")
            chain = write.after
        require(chain == r.delivery, "delivery divergence")
        keys.add(key)
        ids.add(call_id)
        caches.add(a.cache)
        sessions.add(a.session)
        materials.append(m.pin)
    return tuple(materials)
