"""F1 synthetic round-trip using public B and Worker APIs and A-only fixtures."""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from scenesmith.scene_expert.memory import experience_v2 as api
from scenesmith.scene_expert.qwen4 import add_gate as gate
from scenesmith.scene_expert.qwen4 import binding_v2 as binding
from scenesmith.scene_expert.qwen4 import contract
from scenesmith.scene_expert.qwen4 import native_score_v2 as w
from scenesmith.scene_expert.qwen4 import score_adapter as adapter
from scenesmith.scene_expert.slow_memory.opsd import calibration_v2 as c
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as entry
from scenesmith.scene_expert.slow_memory.opsd.schema import V, digest

from .test_f1_a import (
    assignment,
    donor,
    edit,
    encode,
    h,
    job,
    observation,
    review,
    trace,
    trial,
)


def streams(plan: c.Trial, stream: str, empty: bool = False) -> binding.Trace:
    """Use the public parameter tokens, invented assets, images and positions."""
    obs = plan.observations[0]
    asset = encode(b"seat")
    snapshot = gate.AddSnapshot(
        role="furniture/designer",
        observed_version=obs.current,
        current_version=obs.current,
        assets=(asset,),
        registry_sha=obs.registry.pin,
        tokenizer_sha=adapter.TOKENIZER,
    )
    header = gate.ADD + gate.ASSET + asset + adapter._END
    tags = {v: k for k, v in adapter.FIELDS.items()}
    reply = (
        header
        + tags["x"]
        + (16,)
        + adapter._END
        + tags["y"]
        + (17,)
        + adapter._END
        + gate.CLOSE
    )
    payload = api.visible(plan.bank.card.kind) if stream == "teacher" else b""
    inserted = encode(payload)
    base = c.PROGRAM
    wire = base + payload + b"images"
    prompt = encode(base) + inserted + (None, None)
    views = tuple(
        binding.Span(image_sha=img, start=len(prompt) - 2 + j, end=len(prompt) - 1 + j)
        for j, img in enumerate(obs.pre.images)
    )
    return binding.Trace(
        origin="synthetic",
        stream=stream,
        role=obs.pre.role,
        policy_sha=obs.pre.policy_sha,
        controller_sha=h("controller"),
        tools_sha=obs.pre.tools_sha,
        history_sha=obs.pre.history_sha,
        cache_sha=h(stream),
        observation=snapshot,
        wire=wire,
        wire_sha=digest(wire),
        byte_offset=len(base),
        card=payload,
        token_offset=len(encode(base)),
        inserted=inserted,
        prompt=prompt,
        coordinates=tuple((i, i, i) for i in range(len(prompt))),
        views=views,
        reply=(17,) if empty else reply,
        clipped=False,
    )


def capture(tr: binding.Trace, signal: bool = True) -> w.Capture:
    """Full-width artificial raw rows. Only x receives a teacher difference."""
    sites = gate.positions(tr.reply, tr.observation)
    if not sites:
        return w.Capture(tr, ())
    mat = np.zeros((len(sites), V), dtype="<f4")
    meta = []
    for i, s in enumerate(sites):
        mat[i, 16] = 10
        if tr.stream == "teacher" and s.field == "x" and signal:
            mat[i, 17] = 11
        meta.append(
            w.ScoreRow(
                j=s.j,
                logical=len(tr.prompt) + s.j - 1,
                batch=0,
                row=i,
                token=tr.reply[s.j],
                field=s.field,
                prefix_sha=contract.digest(tr.reply[: s.j]),
                support=s.support,
                support_sha=contract.digest(s.support),
                raw_sha=digest(mat[i].tobytes()),
            )
        )
    return w.Capture(
        tr,
        (
            w.ScoreBlock(
                trace_sha=tr.identity(),
                stream=tr.stream,
                policy_sha=tr.policy_sha,
                controller_sha=tr.controller_sha,
                tokenizer_sha=adapter.TOKENIZER,
                domain=w.DOMAIN,
                precision=w.PRECISION,
                shape=mat.shape,
                rows=tuple(meta),
                raw=mat.tobytes(),
                raw_sha=digest(mat.tobytes()),
            ),
        ),
    )


def build(empty: bool = False, signal: bool = True) -> entry.Batch:
    plan = trial()
    tr = streams(plan, "student", empty)
    s = entry.collect(plan, plan.pin, encode, 0, tr, 25, plan.collect_job)
    student = capture(tr)
    repeat = capture(streams(plan, "repeat", empty))
    noise = entry.readout(
        plan,
        plan.pin,
        encode,
        0,
        s,
        student,
        (repeat,),
        job("score"),
        26,
        kl_error=0.0,
        gradient_error=0.0,
    )
    teacher = None if empty else capture(streams(plan, "teacher"), signal)
    v = entry.Streams(s, student, (repeat,), noise, teacher, 27)
    ticket = entry.Ticket(
        version=api.VERSION,
        purpose="synthetic",
        plan=plan.pin,
        streams=(v.pin,),
        scoring=job("score"),
        update=job("update"),
        restart=job("restart"),
        start=28,
        expiry=100,
    )
    return entry.Batch(plan, (v,), ticket, ticket.pin, encode)


def test_roundtrip() -> None:
    batch = build()
    v = batch.streams[0]
    assert [s.field for s in v.sample.steps if s.active] == ["x"]
    with entry.Sandbox() as sandbox:
        res = sandbox.update(batch, job("update"), 29)
        assert (
            res.status == "REFERENCE_ONLY" and not res.promoted and not res.authorized
        )
        assert res.before > res.after and res.fp32_before > res.fp32_after
        with pytest.raises(FileExistsError):
            sandbox.update(batch, job("update"), 30)
        with pytest.raises(ValueError):
            sandbox.reload(batch, res, job("collect"), 31)
        weights = sandbox.reload(batch, res, job("restart"), 31)
        # Fresh interpreter, independent rebuild of the synthetic input only.
        child = """
from pathlib import Path
import sys
from tests.unit.test_f1_joint import build,entry,job
b=build()
with entry.Sandbox() as reader:
    reader._root=Path(sys.argv[1])
    result=entry.Result.decode((reader._root/b.ticket.plan/"result").read_bytes())
    if result.pin!=sys.argv[2]:
        raise ValueError("replaced result")
    reader.reload(b,result,job("restart"),31)
"""
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-c",
                child,
                str(sandbox._root),
                res.pin,
            ],
            check=True,
            timeout=90,
        )
        row, z = next(v.student.rows())
        tr = v.student.trace

        def hook(u, role="furniture.designer"):
            return w.before_sampling(z, u, role, tr.reply[: row.j], tr.observation)

        assert not np.array_equal(hook(weights), z)
        assert np.array_equal(hook(None), z) and np.array_equal(
            hook(weights, "planner"), z
        )
        assert np.array_equal(hook(weights, "critic"), z)
        val = entry.Validation(
            ticket=batch.pin,
            assignment=assignment("V"),
            next_source=assignment("R2"),
            candidate=res.candidate,
            bank=batch.plan.bank.pin,
            completed=35,
            outcomes=tuple(trace(observation("V"), x=k).delivery for k in (1, 2, 3, 4)),
        )
        win = edit(donor("R2", res.candidate), completed=38)
        rev = review(win, val.bank)

        def commit(v=val, w=win, r=rev):
            return sandbox.writeback(batch, res, v, w, r, r.pin, 41)

        with pytest.raises(ValueError):
            commit(w=donor("V"))
        with pytest.raises(ValueError):
            commit(
                v=edit(
                    val,
                    outcomes=(
                        val.outcomes[0],
                        trace(observation("V"), harm=True).delivery,
                        *val.outcomes[2:],
                    ),
                )
            )
        assert commit(r=edit(rev, parent=h("stale"))) == "STALE_PARENT"
        assert commit() == "ISOLATED"
        assert commit() == "DUPLICATE"
        assert batch.plan.bank.pin == val.bank
        logging.getLogger(__name__).info(
            "CPU synthetic %s fresh_interpreter=ok parent_restored=ok writeback=isolated",
            res.model_dump(exclude={"ticket", "manifest", "candidate"}),
        )


@pytest.mark.parametrize(
    "empty,signal,status", [(True, False, "NOOP_EMPTY"), (False, False, "NOOP_NOISE")]
)
def test_no_update(empty: bool, signal: bool, status: str) -> None:
    b = build(empty, signal)
    with entry.Sandbox() as sandbox:
        res = sandbox.update(b, b.ticket.update, 29)
        assert res.status == status and res.candidate is None


def test_blocked_score() -> None:
    b = build()
    v = b.streams[0]
    for tr in (v.student, v.teacher, v.repeats[0]):
        with pytest.raises(ValueError, match="BLOCKED_SCORE"):
            w.Capture(tr.trace, ()).verify()
        with pytest.raises(ValueError):
            edit(tr.blocks[0], domain="top_k")
        with pytest.raises(ValueError):
            edit(tr.blocks[0], raw=tr.blocks[0].raw[4:])
    with pytest.raises(ValueError, match="BLOCKED_SCORE"):
        entry.readout(
            b.plan,
            b.plan.pin,
            encode,
            0,
            v.sample,
            w.Capture(v.student.trace, ()),
            v.repeats,
            b.ticket.scoring,
            26,
            kl_error=0.0,
            gradient_error=0.0,
        )
    with pytest.raises(ValueError):
        entry.load_batch(b, b.ticket.expiry)
    with pytest.raises(ValueError):
        entry.load_batch(replace(b, streams=(replace(v, scored=24),)), 29)
    with pytest.raises(ValueError):
        entry.load_batch(replace(b, plan=edit(b.plan, version="opsd.plan.v1")), 29)


def test_binding_drift() -> None:
    plan = trial()
    tr = streams(plan, "student")
    for kw in (
        {"history_sha": h("future")},
        {"wire": tr.wire + b"future", "wire_sha": digest(tr.wire + b"future")},
        {"controller_sha": h("unapproved")},
        {"prompt": (12,) + tr.prompt[1:]},
        {"tools_sha": h("new tools")},
        {
            "views": tuple(
                edit(x, image_sha=y.image_sha) for x, y in zip(tr.views, tr.views[::-1])
            )
        },
        {"observation": edit(tr.observation, assets=((777,),))},
        {"observation": edit(tr.observation, registry_sha=h("other"))},
    ):
        with pytest.raises(ValueError):
            entry.collect(
                plan, plan.pin, encode, 0, edit(tr, **kw), 25, plan.collect_job
            )
    with pytest.raises(ValueError):
        entry.collect(plan, plan.pin, encode, 0, tr, 25, job("restart"))
