"""F2 synthetic-only A consumer. No optimizer, model loader, service or promotion."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ...qwen4 import add_gate, contract
from ...qwen4 import bf16_runtime as bf
from ...qwen4 import decision_spans as spans
from . import calibration_v2 as c
from . import fast_v2 as f
from .entry_v2 import _prompt, claim_once
from .schema import Assignment, Hash, Job, Nat, check, digest


class Policy(f.F1):
    """Unlike GGUF traces, this namespace identifies the BF16 reference stack."""

    revision: Literal[bf.REVISION]
    index: Literal[bf.INDEX_SHA]
    role: Literal["furniture.designer"]
    parent: Hash
    sampling: Hash
    processor: Hash
    runtime: Hash


class Ticket(f.F1):
    """An isolated CPU replay key. It cannot authorize a live update."""

    purpose: Literal["synthetic"]
    trial: Hash
    policy: Policy
    library: Hash
    code: Hash
    batch: tuple[Hash, ...]
    grant: Hash | None = None
    reads: tuple[Hash, ...] = ()

    @property
    def key(self) -> str:
        # Cache, replay, candidate and measured loss must never create new draws.
        return contract.digest(
            [self.trial, self.policy.parent, self.library, self.code]
        )


@dataclass(frozen=True)
class Decision:
    family: str
    reply: str
    call: int
    kind: str
    indices: tuple[int, ...]


def weights(items: tuple[Decision, ...]) -> dict[tuple[str, int], float]:
    """Equal mass per family, reply, decision and finally supervised token."""
    families = {k.family for k in items}
    replies = {(k.family, k.reply) for k in items}
    check(len(replies) == len({r for _, r in replies}), "shared reply")
    count = Counter(k for k, _ in replies)
    decisions = Counter(k.reply for k in items)
    check(
        f.unique(tuple((k.reply, k.call, k.kind) for k in items)), "duplicate decision"
    )
    out = {}
    for k in items:
        check(
            k.indices and all(type(i) is int and i >= 0 for i in k.indices),
            "empty decision",
        )
        mass = 1 / (
            len(families) * count[k.family] * decisions[k.reply] * len(k.indices)
        )
        for i in k.indices:
            check((k.reply, i) not in out, "overlapping decisions")
            out[k.reply, i] = mass
    check(not items or math.isclose(math.fsum(out.values()), 1.0), "loss mass")
    return out


@dataclass(frozen=True)
class Evidence:
    ticket: Ticket
    coverage: tuple[dict, ...]
    weights: dict[tuple[str, int], float]
    loss: float | None
    score_pin: str


@dataclass(frozen=True)
class Sample:
    """Independent immutable sampling receipt. The source is never used as a prompt."""

    read: bf.StudentRead
    source: bf.FrozenSource
    sampled: int
    root: Path | None = None


def _verify_sample(
    plan: c.Trial, ticket: Ticket, k: int, sample: Sample, stream: bf.ScoreStream
) -> None:
    grant = plan.transfer.grant
    r = grant.receiver
    source = sample.source
    raw = stream.identity.raw
    old = {
        digest(t.proposal)
        for t in (*plan.window.traces, *(a.trace for a in plan.calibration.arms))
        if t
    }
    check(
        plan.start <= sample.sampled < plan.expiry
        and r.runtime == ticket.policy.runtime
        and r.adapter == ticket.policy.parent
        and r.processor == ticket.policy.processor
        and r.policy == ticket.policy.pin
        and sample.read.sample
        == contract.digest(
            [plan.collect_job.pin, plan.inputs[k].pin, sample.sampled, digest(raw)]
        )
        and sample.read.sample not in old
        and digest(raw) not in old
        and tuple(digest(img) for img in source.images)
        == plan.observations[k].pre.images
        and source.registry == plan.observations[k].registry.encode()
        and (sample.root is not None or source.messages == stream.trace.wire)
        and source.control == c.CONTROL[plan.observations[k].pre.kind],
        "stale sample or receiver",
    )
    bf.verify_transfer(
        grant,
        sample.read,
        stream.identity,
        source,
        grant_pin=ticket.grant,
        read_pin=ticket.reads[k],
    )


def evaluate(
    plan: c.Trial,
    ticket: Ticket,
    pinned: str,
    pairs: tuple[tuple[bf.ScoreStream, bf.ScoreStream], ...],
    encode: c.Encoder,
    *,
    samples: tuple[Sample, ...] = (),
) -> Evidence:
    """Rebuild action scopes from C, verify BOTH causal prefixes, stream FP32 KL."""
    check(
        ticket.pin == pinned
        and ticket.library == plan.bank.pin
        and ticket.batch
        and len(ticket.batch) == len(pairs) == len(plan.observations)
        and f.unique(ticket.batch),
        "batch scope",
    )
    q = c.approve_v2(plan, ticket.trial, encode, grant_pin=ticket.grant)
    check(
        (plan.transfer is None and not samples and not ticket.reads)
        or (
            plan.transfer is not None
            and len(samples) == len(ticket.reads) == len(pairs)
            and f.unique(ticket.reads)
            and f.unique(tuple(item.read.sample for item in samples))
        ),
        "missing independent sampling receipt",
    )
    policy = ticket.policy
    check(
        q.policy == policy.pin
        and plan.calibration.registration.observations[-1].pre.template_sha
        == bf.EFFECTIVE_SHA,
        "requires same-precision BF16 calibration",
    )
    family = f.component(plan.roster[-1], "synthetic")
    decisions = []
    counts = []
    losses = {}
    hashes = []
    for k, (s, t) in enumerate(pairs):
        ctx = s.identity
        tr = s.trace
        obs = plan.observations[k]
        prefix = plan.inputs[k]
        p = obs.pre
        check(
            ctx.fingerprint() == ticket.batch[k]
            and ctx.approved == frozenset(q.parameters)
            and ctx.family_sha == family.family_sha
            and ctx.parent_house_sha == family.parent_house_sha
            and ctx.turn == p.opportunity
            and ctx.library_sha == plan.bank.pin
            and ctx.processor_sha == policy.processor
            and ctx.adapter_sha == policy.parent
            and ctx.sampling_sha == policy.sampling
            and ctx.policy_sha == p.policy_sha == policy.pin
            and ctx.state_sha == p.observation_sha
            and ctx.budget_sha == p.budget_sha
            and ctx.instance_sha == p.instances_sha
            and ctx.registry_sha == p.assets_sha
            and ctx.assets == frozenset(obs.registry.available_assets)
            and ctx.observed == obs.eligible
            and tr.observation.current_version == obs.current
            and tr.observation.assets
            == tuple(encode(a.encode()) for a in obs.registry.available_assets)
            and tr.history_sha == p.history_sha
            and tr.tools_sha == p.tools_sha
            and tr.controller_sha == prefix.controller
            and tr.byte_offset == prefix.byte_offset
            and tr.token_offset == prefix.token_offset
            and tr.wire_sha == prefix.request
            and tr.wire[: tr.byte_offset].endswith(c.PROGRAM)
            and not any(z in tr.wire for z in c.CONTROL.values())
            and _prompt(tr, obs).pin == prefix.expanded
            and tuple(v.image_sha for v in tr.views) == p.images
            and t.trace.card == plan.bank.retrieve(family, obs)
            and t.trace.inserted == encode(t.trace.card),
            "unbound student or teacher",
        )
        if samples:
            _verify_sample(plan, ticket, k, samples[k], s)
        segments = spans.segment_reply(
            ctx.raw,
            ctx.pieces,
            assets=ctx.assets,
            observed=ctx.observed,
            terminal=ctx.terminal,
        )
        eligible = frozenset(q.parameters)
        mask = spans.loss_mask(segments, eligible)
        old = add_gate.positions(tr.reply, tr.observation)
        reply = ticket.batch[k]
        # Compare the SAME raw reply, including terminal bytes. Count decisions,
        # not individual digits. A crossing token stays in the denominator.
        for part in segments:
            teach = part.reason is None and part.kind in eligible
            old_sites = {x.j for x in old if x.field == part.kind}
            legacy = bool(old_sites) and old_sites == set(part.indices) and teach
            counts.append(
                {
                    "family": family.family_sha,
                    "role": ctx.role,
                    "turn": ctx.turn,
                    "call": part.call,
                    "kind": part.kind,
                    "opportunity": obs.eligible,
                    "aligned": part.reason is None,
                    "approved": teach,
                    "legacy": legacy,
                    "tokens": len(part.indices) if teach else 0,
                    "reason": part.reason or (None if teach else "NO_C_DIRECTION"),
                }
            )
            if teach:
                decisions.append(
                    Decision(
                        family.family_sha, reply, part.call, part.kind, part.indices
                    )
                )
        if not segments:
            counts.append(
                {
                    "family": family.family_sha,
                    "role": ctx.role,
                    "turn": ctx.turn,
                    "kind": None,
                    "opportunity": obs.eligible,
                    "aligned": False,
                    "approved": False,
                    "legacy": False,
                    "tokens": 0,
                    "reason": "NO_ACTION",
                }
            )
        if tr.layout is not None or t.trace.layout is not None:
            check(samples and samples[k].root is not None, "frozen replay required")
            sample = samples[k]
            rows = bf.frozen_pair_scores(
                s,
                t,
                mask,
                root=sample.root,
                source=sample.source,
                grant=plan.transfer.grant,
                read=sample.read,
                grant_pin=ticket.grant,
                read_pin=ticket.reads[k],
            )
        else:
            check(not samples or samples[k].root is None, "missing frozen layout")
            rows = bf.pair_scores(s, t, mask)
        for i, student, teacher in rows:
            losses[reply, i] = float(bf.forward_kl(student, teacher))
            hashes.append(
                (reply, i, digest(student.tobytes()), digest(teacher.tobytes()))
            )
    mass = weights(tuple(decisions))
    check(mass.keys() == losses.keys(), "mask drift")
    value = math.fsum(mass[i] * v for i, v in losses.items()) if mass else None
    return Evidence(ticket, tuple(counts), mass, value, contract.digest(hashes))


class Candidate(f.F1):
    """A precomputed synthetic post-step measurement, never a PEFT checkpoint."""

    ticket: Hash
    baseline: Hash
    adapter: Hash
    after: float
    b_gradients: tuple[float, float, float, float]
    base_frozen: bool
    isolated: bool
    protected: bool


def check_fit(
    proof: Evidence,
    model: bf.Adapter,
    pairs: tuple[tuple[bf.ScoreStream, bf.ScoreStream], ...],
    score: Callable[[bf.Adapter, bf.ScoreStream, int], np.ndarray],
) -> float:
    """Recompute post-candidate KL on the sealed baseline's exact positions."""
    check(len(pairs) == len(proof.ticket.batch), "post batch")
    hashes = []
    values = {}
    original = {}
    for name, (s, t) in zip(proof.ticket.batch, pairs, strict=True):
        check(s.identity.fingerprint() == name, "post identity")
        for i, old, teacher in bf.pair_scores(s, t, s.identity.mask()):
            hashes.append((name, i, digest(old.tobytes()), digest(teacher.tobytes())))
            original[name, i] = float(bf.forward_kl(old, teacher))
            after = score(model, s, i)
            check(not np.shares_memory(after, teacher), "teacher alias")
            values[name, i] = float(bf.forward_kl(after, teacher))
    check(
        contract.digest(hashes) == proof.score_pin
        and values.keys() == proof.weights.keys()
        and all(v > 0 for v in proof.weights.values())
        and math.isclose(math.fsum(proof.weights.values()), 1.0)
        and math.fsum(proof.weights[key] * value for key, value in original.items())
        == proof.loss,
        "fixed batch drift",
    )
    return math.fsum(proof.weights[key] * v for key, v in values.items())


def consume(
    root: Path,
    proof: Evidence,
    candidate: Candidate,
    raw: bytes,
    *,
    expected: str,
    pairs: tuple[tuple[bf.ScoreStream, bf.ScoreStream], ...],
    score: Callable[[bf.Adapter, bf.ScoreStream, int], np.ndarray],
) -> str:
    """Atomically consume an isolated batch, including no-ops and failed candidates."""
    ticket = proof.ticket
    check(
        candidate.pin == expected
        and candidate.ticket == ticket.pin
        and candidate.baseline == proof.score_pin,
        "post-step provenance",
    )
    path = claim_once(root, ticket.key, ticket.pin)
    (path / "ticket").write_bytes(ticket.encode())
    (path / "measurement").write_bytes(candidate.encode())
    status = "ROLLBACK"
    try:
        if (
            proof.loss is None
            or proof.loss <= 0
            or all(v == 0 for v in candidate.b_gradients)
        ):
            status = "NO_UPDATE"
        elif (
            math.isfinite(proof.loss)
            and 0 <= candidate.after < proof.loss
            and candidate.base_frozen
            and candidate.isolated
            and candidate.protected
            and all(math.isfinite(v) and v > 0 for v in candidate.b_gradients)
        ):
            model = bf.Adapter(raw, parent=ticket.policy.parent, pin=candidate.adapter)
            check(
                all(np.any(a) and np.any(b) for a, b in model.factors.values()),
                "empty factor",
            )
            check(
                check_fit(proof, model, pairs, score) == candidate.after,
                "post loss drift",
            )
            (path / "reference").write_bytes(raw)
            status = "REFERENCE_ONLY"
    except ValueError:
        status = "ROLLBACK"
    (path / "outcome").write_text(status, encoding="ascii")
    return status


def reload_reference(root: Path, ticket: Ticket, expected: str) -> bf.Adapter:
    """Independent readback requires the original ticket, measurement and bytes."""
    path = root / ticket.key
    check(
        (path / "intent").read_bytes() == ticket.pin.encode()
        and (path / "ticket").read_bytes() == ticket.encode()
        and (path / "outcome").read_bytes() == b"REFERENCE_ONLY",
        "uncommitted reference",
    )
    note = Candidate.decode((path / "measurement").read_bytes())
    check(note.pin == expected and note.ticket == ticket.pin, "measurement drift")
    return bf.Adapter(
        (path / "reference").read_bytes(), parent=ticket.policy.parent, pin=note.adapter
    )


class VArm(f.F1):
    """One separately executed synthetic validation arm, never a training row."""

    job: Job
    receipt: Hash
    adapter: Hash
    library: Hash | None
    pre: Hash
    source: Hash
    sent: bytes
    trace: f.Trace
    cost: c.Budget
    started: Nat
    finished: Nat


def validation(
    root: Path,
    ticket: Ticket,
    expected: str,
    plan: c.Trial,
    source: Assignment,
    obs: f.Observation,
    budget: c.Budget,
    original: bytes,
    offset: int,
    arms: tuple[VArm, ...],
    pins: tuple[str, ...],
) -> dict:
    """Compare U0/off, U1/off, U0/on, U1/on in order. Read only, no R2."""
    model = reload_reference(root, ticket, expected)
    check(
        plan.pin == ticket.trial
        and plan.bank.pin == ticket.library
        and len(arms) == 4
        and len(pins) == 4
        and tuple(a.pin for a in arms) == pins
        and obs.pre.budget_sha == budget.pin
        and obs.pre.policy_sha == ticket.policy.pin
        and f.unique(tuple(a.receipt for a in arms))
        and all(
            f.unique(tuple(getattr(a.job, k) for a in arms))
            for k in ("job", "worker", "run")
        ),
        "validation receipts",
    )
    f.isolate((*plan.roster, source), "V")
    payload = plan.bank.retrieve(f.component(source, "synthetic"), obs)
    check(payload, "validation class")
    start = plan.start
    harm = False
    values = ["", ""]
    for i, a in enumerate(arms):
        check(
            a.adapter == (model.pin if i % 2 else ticket.policy.parent)
            and a.library == (ticket.library if i >= 2 else None)
            and a.pre == a.trace.observation == obs.pin
            and a.source == source.pin
            and a.sent == c.inject(original, offset, "M" if i >= 2 else "P", payload)
            and start <= a.started < a.finished
            and all(v <= getattr(budget, k) for k, v in a.cost.model_dump().items()),
            "validation scope",
        )
        start = a.finished
        harm |= a.trace.harm(obs)
        try:
            native = a.trace.action(obs)
        except (ValueError, TypeError, KeyError):
            native = None
        for j, x in enumerate((a.trace.immediate, a.trace.delivery)):
            values[j] += (
                x.y
                if native
                and x
                and (x.y != "1" or all(r.retained is True for r in x.reads))
                else "?"
            )
    out = {}
    for name, row in zip(("immediate", "delivery"), values, strict=True):
        harm |= any(
            row[i] == "1" and row[j] == "0" for i, j in ((0, 1), (2, 3), (0, 2), (1, 3))
        )

        def delta(i: int, j: int, row: str = row) -> int | None:
            return None if "?" in (row[i], row[j]) else int(row[j]) - int(row[i])

        out[name] = {
            "y": row,
            "off": delta(0, 1),
            "old_memory": delta(0, 2),
            "new_memory": delta(1, 3),
        }
    out["status"] = (
        "STOP_HARM" if harm else "UNKNOWN" if "?" in "".join(values) else "READ_ONLY"
    )
    return out
