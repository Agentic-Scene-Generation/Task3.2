"""Read-only Q8 free-generation diagnostic. Never turn resampling into forced targets."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np

from ...qwen4 import score_adapter as adapter
from . import collect, reencode, teacher
from .schema import (
    Hash,
    Key,
    Nat,
    Plan,
    Prompt,
    Record,
    Sample,
    Token,
    V,
    check,
    digest,
    read,
)


class Readback(Record):
    """Private, sparse observations at the actual pre-token rows of one response."""

    class Score(Record):
        j: Nat
        row: Nat
        effective_prefix: Hash
        generated_prefix: Hash
        # Pairs preserve duplicate identifiers for rejection at the boundary.
        logp: tuple[tuple[Token, float], ...]

    role: Literal["student", "repeat", "teacher"]
    attempt: Key
    sample: Hash
    policy: Hash
    prompt: Hash
    tools: Hash
    observation: Hash
    encoding: Hash | None
    generated: tuple[Token, ...]
    domain: Literal[adapter.RAW, adapter.LOCAL]
    scores: tuple[Score, ...]


class Pins(Record):
    """An independently approved index. No fields in the result confer approval."""

    plan: Hash
    sample: Hash
    encoding: Hash
    student: Hash
    repeat: Hash
    teacher: Hash


def _positions(trace: Readback, prompt: Prompt) -> dict[int, adapter.Position]:
    check(len(prompt.ids) + len(trace.generated) <= 32768, "context limit")
    indices = [r.j for r in trace.scores]
    check(
        indices == sorted(set(indices))
        and (not indices or indices[-1] < len(trace.generated)),
        "score indices",
    )
    by_index = {r.j: r for r in trace.scores}
    observed = {}
    for j, prefix in enumerate(collect.prefixes(prompt, trace.generated)):
        if j not in by_index:
            continue
        row = by_index[j]
        check(
            row.row == len(prompt.ids) + j - 1 and row.effective_prefix == prefix,
            "wrong score position",
        )
        lp = dict(row.logp)
        check(len(lp) == len(row.logp) > 0, "duplicate or empty scores")
        point = adapter.Position(
            trace.generated[j], lp, trace.domain, row.generated_prefix
        )
        point.validate(trace.generated[:j])
        if len(lp) == V and trace.domain == adapter.RAW:
            check(adapter._full(point), "unnormalized vocabulary")
        observed[j] = point
    return observed


def _score(
    p: adapter.Position, q: adapter.Position, legal: tuple[int, ...]
) -> dict | None:
    """Return KL(q||p) conditional on joint legal support. Never fill absent scores."""
    ids = sorted(p.logp.keys() & q.logp.keys() & set(legal))
    if len(ids) < 2 or p.token not in ids or q.token not in ids:
        return None
    lp, _ = adapter._conditional(p, ids)
    lq, _ = adapter._conditional(q, ids)
    kl = float(np.exp(lq) @ (lq - lp))
    check(math.isfinite(kl) and kl >= -1e-10, "conditional KL")
    gap = float(
        lq[ids.index(q.token)]
        - lq[ids.index(p.token)]
        - (lp[ids.index(q.token)] - lp[ids.index(p.token)])
    )
    check(math.isfinite(gap), "margin")
    unique = np.count_nonzero(lp == lp.max()) == np.count_nonzero(lq == lq.max()) == 1
    return dict(
        common=len(ids),
        complete_legal=len(ids) == len(legal),
        conditional_kl=max(kl, 0.0),
        common_top_changed=bool(lp.argmax() != lq.argmax()) if unique else None,
        full_normalizer=adapter._full(p) and adapter._full(q),
        sampled_margin_shift=gap if p.token != q.token else None,
    )


def _contrast(sample: Sample, alternative: Readback, first: dict, second: dict) -> dict:
    # All valid student tokens stay in the denominator, even beyond the split,
    # beyond the optimizer's mask cap, or where neither service returned scores.
    legal = {j: s for j, s in enumerate(sample.steps) if s.active}
    x, y = sample.generated, alternative.generated
    stop = min(len(x), len(y))
    split = next((j for j in range(stop) if x[j] != y[j]), None)
    kind = "same" if len(x) == len(y) else "unequal_length"
    if split is not None:
        kind = (
            "legal_split"
            if split in legal and y[split] in legal[split].legal
            else "outside_gate"
        )
        stop = split + 1
    rows = []
    for j, s in legal.items():
        if j >= stop or y[j] not in s.legal or j not in first or j not in second:
            continue
        scores = _score(first[j], second[j], s.legal)
        if scores is not None:
            rows.append(dict(j=j, field=s.field, **scores))
    return dict(
        student_legal=len(legal),
        covered=len(rows),
        uncovered=len(legal) - len(rows),
        generation=kind,
        first_difference=split,
        field=legal[split].field if kind == "legal_split" else None,
        changed_common_top=sum(r["common_top_changed"] is True for r in rows),
        score_rows=rows,
    )


def inspect_readout(root: Path, index: int, pins: Pins) -> dict:
    """Check sealed inputs and report only aggregates and positions, never raw traces."""
    plan = read(root / "plan.json", pins.plan, Plan)
    sample = read(root / f"{index}.student", pins.sample, Sample)
    enc = read(root / f"{index}.teacher", pins.encoding, teacher.Encoding)
    card = read(root / "card.json", plan.card, teacher.Card)
    teacher.approve(
        plan,
        card,
        read(root / "calibration.json", plan.calibration, teacher.Calibration),
    )
    collect.validate(plan, sample, index, root)
    offline = plan.purpose == "opsd_offline_control"
    if offline:
        collect.check_native_mask(sample, root / "q4_processor/tokenizer-compat")
    check(
        sample.observation is not None
        and sample.pin == pins.sample
        and enc.pin == pins.encoding
        and plan.pin == pins.plan,
        "observation or canonical seal",
    )
    check(enc.payload_sha256 == digest(card.visible()), "wrong public card")
    native, tools = reencode.verify_layout(root, index, sample, enc, card.visible())
    check(
        tools == plan.policy.tools and (offline or native),
        "tools or position provenance",
    )
    # Exhaust align even if no scores were returned. Includes spans, history,
    # visible state, receipt identity and the exact insertion relative to y[:j].
    for _ in teacher.align(sample, enc, card.pin):
        pass
    streams = {}
    scores = {}
    for role in ("student", "repeat", "teacher"):
        trace = read(root / f"{index}.{role}.scores", getattr(pins, role), Readback)
        prompt = enc.prompt if role == "teacher" else sample.prompt
        check(
            (
                trace.role,
                trace.sample,
                trace.policy,
                trace.prompt,
                trace.tools,
                trace.observation,
                trace.encoding,
            )
            == (
                role,
                pins.sample,
                sample.policy,
                prompt.pin,
                tools,
                sample.observation.pin,
                pins.encoding if role == "teacher" else None,
            ),
            "score binding",
        )
        streams[role] = trace
        scores[role] = _positions(trace, prompt)
    check(
        streams["student"].generated == sample.generated
        and len({t.domain for t in streams.values()}) == 1
        and len({t.attempt for t in streams.values()}) == 3,
        "response, score domain or attempt",
    )
    repeat = _contrast(sample, streams["repeat"], scores["student"], scores["repeat"])
    comparison = _contrast(
        sample, streams["teacher"], scores["student"], scores["teacher"]
    )
    # Even a deterministic, single-legal-token step needs its score for the null
    # check, but cannot yield a two-way KL. Compare support and absolute values.
    repeat_checked = sum(
        j in scores["student"]
        and j in scores["repeat"]
        and sample.generated[j] in scores["student"][j].logp
        and sample.generated[j] in scores["repeat"][j].logp
        for j, step in enumerate(sample.steps)
        if step.active
    )
    zero = (
        repeat["generation"] == "same"
        and repeat["student_legal"] > 0
        and repeat_checked == repeat["student_legal"]
        and scores["student"] == scores["repeat"]
    )
    return dict(
        offline=offline,
        domain=streams["student"].domain,
        repeat=repeat,
        teacher=comparison,
        repeat_checked=repeat_checked,
        zero_signal=zero,
        score_scope="common_legal_conditional",
        execution_status="unobserved",
        execution_evidence=None,
        improved=None,
        worsened=None,
        training_rows=0,
        training_authorized=False,
        promoted=False,
    )
