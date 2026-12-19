"""Synthetic C wire tests. The four structural fixtures have no scientific verdict."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from scenesmith.scene_expert.qwen4 import bf16_capture as gate
from scenesmith.scene_expert.qwen4.contract import sha
from scenesmith.scene_expert.slow_memory.opsd import calibration_v2 as c
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.schema import Job
from tests.unit.test_f1_worker_ingress import pin, registration


def wire(value: object) -> bytes:
    return json.dumps(value).encode()


def fixtures(
    fault: str = "",
    *,
    reg: gate.Registration | None = None,
    wires: tuple[bytes, ...] = (),
    tokenizer: gate.FrozenVocabulary | None = None,
) -> tuple:
    """Build a new envelope and fresh pins, even for inconsistent independent sources."""
    reg = reg or registration()
    pre, scope = pin(80), pin(81)
    readers = (pin(82), pin(83))
    items = []
    for i, arm in enumerate("NPZM"):
        last = i == 3

        def bad(k: str, last: bool = last) -> bool:
            return last and k == fault

        job = Job(run="synthetic", job=arm, worker="Worker")
        request = sha(
            b"/".join(
                (
                    scope.encode(),
                    arm.encode(),
                    job.wire(),
                    pre.encode(),
                    reg.renders[i].wire_sha.encode(),
                )
            )
        )
        args = {"asset_id": "stand", "x": 1.25, "y": 2.0, "yaw": -0.5}
        raw = (
            "</think>\n<tool_call>\n<function="
            + f.ADD
            + ">\n"
            + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
            + "</function>\n</tool_call><|im_end|>"
        ).encode()
        if bad("rewrite"):
            args["x"] = 1.8
        call_id = request
        if bad("reuse"):
            call_id = gate.Material.decode(items[0].material).draw.request
        if bad("unbound_call"):
            call_id = arm
        calls = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": f.ADD, "arguments": json.dumps(args)},
            }
        ]
        sdk = wire(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "tool_calls": calls},
                    }
                ]
            }
        )
        draw = gate.Draw(
            arm=arm,
            request=pin(99) if bad("request") else request,
            sdk_reply=sdk,
            original=None if bad("null") else raw,
            token_ids=()
            if bad("token")
            else tokenizer.encode(raw.decode())
            if tokenizer
            else tuple(raw),
            captured_ns=2,
        )
        obj = f.Instance(
            identity="object0",
            asset="stand",
            matrix=tuple(float(k % 5 == 0) for k in range(16)),
            scale=1.0,
        )
        snap = f.Snapshot(
            version=reg.target.scene_version + 1, state=pin(89), objects=(obj,)
        )
        guards = f.Guards(
            collision=None, support=None, passage=None, quantity=None, constraints=None
        )
        readings = tuple(
            f.Reading(
                reader=r,
                state=snap.state,
                target=None,
                retained=None,
                guards=guards,
                survivors=None,
            )
            for r in readers
        )
        outcome = f.Outcome(
            state=snap.state,
            version=snap.version,
            instances=snap.ids,
            pose=None,
            reads=readings,
        )
        results = wire(
            [
                {
                    "tool_call_id": "wrong" if bad("call") else call_id,
                    "output": {
                        "success": True,
                        "object_id": "object0",
                        "asset_id": "stand",
                    },
                }
            ]
        )
        trace = f.Trace(
            observation=pre,
            proposal=wire(calls),
            dispatch=wire(calls),
            receipts=results,
            origin="designer",
            immediate=outcome,
            delivery=None if bad("missing") else outcome,
            subsequent=None if bad("chain") else (),
        )
        geometry = c.GeometryRecord(
            arm=arm,
            receipt=sha(results),
            attempted=(1.25, 2.0, -0.5),
            motion="fallback_bounds" if bad("fallback") else "xy_yaw",
            immediate=snap,
            delivery=snap.model_copy(update={"state": pin(90)})
            if bad("delivery")
            else snap,
        )
        cb = gate.Callback(
            request=request,
            draw=draw.pin,
            call_ids=(call_id,),
            origin="designer",
            motion=geometry.motion,
            dispatch=sha(trace.dispatch),
            receipts=sha(results),
            transition=geometry.pin,
            readers=readers[::-1] if bad("reader") else readers,
            immediate=snap.pin,
            delivery=geometry.delivery.pin,
            captured_ns=1 if bad("clock") else 3,
        )
        mat = gate.Material(draw=draw, recorder=cb.encode())
        a = c.Arm(
            arm=arm,
            job=job,
            start=1,
            end=4,
            pre=pre,
            cache=pin(100 if bad("cache") else 100 + i),
            session=pin(110 if bad("session") else 110 + i),
            rng=pin(120 + i),
            log=sha(cb.encode()),
            sent=wires[i] if wires else str(i + 10).encode(),
            trace=trace,
            cost=c.Budget(calls=1, tokens=100, milliseconds=2),
            missing=None,
        )
        items.append(gate.Capture(mat.encode(), a.encode(), geometry.encode()))
    manifest = gate.Scope(
        domain=gate.DOMAIN,
        registration=sha(reg.model_dump_json().encode()),
        scope=scope,
        pre=pre,
        readers=readers,
        pins=tuple((sha(x.material), sha(x.arm), sha(x.geometry)) for x in items),
    )
    vocab = Mock()
    vocab.encode.side_effect = lambda s: tuple(s.encode())
    return manifest, reg, tuple(items), tokenizer or vocab


def test_material_only() -> None:
    scope, reg, items, vocab = fixtures()
    assert gate.consume(scope, reg, items, vocab, expected=scope.pin) == tuple(
        sha(x.material) for x in items
    )
    vocab.recover.assert_called()
    for changed in (
        items[::-1],
        items[:-1],
        (*items[:-1], replace(items[-1], material=items[-1].material + b" ")),
    ):
        with pytest.raises(ValueError):
            gate.consume(scope, reg, changed, vocab, expected=scope.pin)


@pytest.mark.parametrize(
    "fault",
    [
        "request",
        "rewrite",
        "null",
        "token",
        "call",
        "unbound_call",
        "reuse",
        "missing",
        "chain",
        "fallback",
        "delivery",
        "reader",
        "clock",
        "cache",
        "session",
    ],
)
def test_resealed_conflicts(fault: str) -> None:
    scope, reg, items, vocab = fixtures(fault)
    with pytest.raises(ValueError):
        gate.consume(scope, reg, items, vocab, expected=scope.pin)
