"""Explicit F1 CPU reference entry. Never loads a model or issues a native permit."""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

import numpy as np
from pydantic import Field

from ...memory import experience_v2 as api
from ...qwen4 import add_gate as gate
from ...qwen4 import binding_v2 as binding
from ...qwen4 import native_score_v2 as worker
from ...qwen4 import score_adapter as adapter
from . import calibration_v2 as c
from . import fast_v2 as f
from . import loss
from .collect import prefixes
from .schema import (
    Assignment,
    Hash,
    Job,
    Key,
    Nat,
    Prompt,
    Step,
    Token,
    V,
    check,
    digest,
)
from .teacher import Encoding, Request, align

_LOG = logging.getLogger(__name__)


class Student(f.F1):
    """Never serialize synthetic evidence as a native V1 Sample."""

    version: Literal["scenersi.f1.v2"]
    purpose: Literal["synthetic"]
    plan: Hash
    job: Job
    task: Hash
    decision: Key
    sampled: Nat
    request: Hash
    observation: Hash
    policy: Hash
    controller: Hash
    retrieval: Literal["off"]
    prompt: Prompt
    generated: tuple[Token, ...] = Field(min_length=1)
    steps: tuple[Step, ...]
    mask: tuple[Nat, ...]


def _prompt(trace: binding.Trace, obs: f.Observation) -> Prompt:
    # The arithmetic view uses zero at an image slot. The original None markers,
    # native positions and image spans remain mandatory in the Worker binding.
    check(all(len(x) == 3 for x in trace.coordinates), "coordinate dimensions")
    return Prompt(
        ids=tuple(0 if i is None else i for i in trace.prompt),
        positions=trace.coordinates,
        views=tuple(v.image_sha for v in trace.views),
        spans=tuple((v.start, v.end) for v in trace.views),
        public_state=obs.pre.observation_sha,
        history=trace.history_sha,
        receipts=obs.pre.assets_sha,
    )


def collect(
    plan: c.Trial,
    pin: str,
    encode: c.Encoder,
    index: int,
    trace: binding.Trace,
    sampled: int,
    job: Job,
) -> Student:
    """Freeze the complete registered student reply using the Worker pre-token gate."""
    q = c.approve_v2(plan, pin, encode)
    check(
        0 <= index < len(plan.observations)
        and job == plan.collect_job
        and plan.start <= sampled < plan.expiry,
        "collection job or time",
    )
    obs = plan.observations[index]
    registered = plan.inputs[index]
    trace = binding.Trace.model_validate(trace.model_dump())
    snap = trace.observation
    check(
        trace.stream == "student"
        and trace.wire_sha == registered.request
        and trace.controller_sha == registered.controller
        and trace.byte_offset == registered.byte_offset
        and trace.token_offset == registered.token_offset
        and trace.origin == "synthetic"
        and trace.tools_sha == obs.pre.tools_sha
        and trace.history_sha == obs.pre.history_sha
        and trace.policy_sha == q.policy
        and snap.role == gate.map_role(obs.pre.role)
        and snap.current_version == snap.observed_version == obs.current
        and snap.registry_sha == obs.pre.assets_sha == obs.registry.pin
        and snap.assets
        == tuple(encode(a.encode()) for a in obs.registry.available_assets)
        and tuple(v.image_sha for v in trace.views) == obs.pre.images
        and trace.wire.count(c.PROGRAM) == 1
        and not any(z in trace.wire for z in c.CONTROL.values()),
        "student binding",
    )
    p = _prompt(trace, obs)
    check(p.pin == registered.expanded, "student prompt drift")
    sites = {s.j: s for s in gate.positions(trace.reply, snap)}
    steps = []
    mask = []
    for j, prefix in enumerate(prefixes(p, trace.reply)):
        active = j in sites and sites[j].field in q.parameters
        field, legal = gate.gate_add(trace.reply[:j], snap) if active else (None, ())
        if active:
            check(
                field == sites[j].field
                and legal == sites[j].support
                and trace.reply[j] in legal,
                "ADD support drift",
            )
            mask.append(j)
        steps.append(
            Step(
                prefix=prefix,
                segment="parameter" if active else "format",
                support=digest(b"".join(i.to_bytes(4, "little") for i in legal)),
                active=active,
                field=field,
                legal=legal,
            )
        )
    return Student(
        version=f.VERSION,
        purpose="synthetic",
        plan=pin,
        job=job,
        task=plan.roster[-1].task.pin,
        decision=plan.roster[-1].decisions[index],
        sampled=sampled,
        request=trace.wire_sha,
        observation=obs.pin,
        policy=q.policy,
        controller=trace.controller_sha,
        retrieval="off",
        prompt=p,
        generated=trace.reply,
        steps=tuple(steps),
        mask=tuple(mask),
    )


class Noise(f.F1):
    sample: Hash
    measured: Nat
    scoring: Job
    lock: worker.NoiseLock | None


def readout(
    plan: c.Trial,
    pin: str,
    encode: c.Encoder,
    index: int,
    s: Student,
    student: worker.Capture,
    repeats: tuple[worker.Capture, ...],
    scoring: Job,
    measured: int,
    *,
    kl_error: float,
    gradient_error: float,
) -> Noise:
    """Bind a noise floor before exposing any teacher. Missing rows fail closed."""
    check(
        collect(plan, pin, encode, index, student.trace, s.sampled, s.job) == s
        and s.sampled < measured < plan.expiry
        and repeats,
        "unsealed student or repeat",
    )
    for capture in (student, *repeats):
        capture.verify()
    for r in repeats:
        check(r.trace.stream == "repeat", "no-card repeat")
        binding.align(student.trace, r.trace)
    lock = (
        worker.lock_noise(
            student, repeats, kl_error=kl_error, gradient_error=gradient_error
        )
        if s.mask
        else None
    )
    return Noise(sample=s.pin, measured=measured, scoring=scoring, lock=lock)


@dataclass(frozen=True)
class Streams:
    """Private immutable inputs. No row data enters the review bundle."""

    sample: Student
    student: worker.Capture
    repeats: tuple[worker.Capture, ...]
    noise: Noise
    teacher: worker.Capture | None
    scored: int

    @property
    def pin(self) -> str:
        values = [
            self.sample.pin,
            self.noise.pin,
            self.student.fingerprint(),
            *(r.fingerprint() for r in self.repeats),
        ]
        if self.teacher:
            values.append(self.teacher.fingerprint())
        return digest(("".join(values) + str(self.scored)).encode())


class Ticket(f.F1):
    """Single use test allocation. Not compatible with an ACP grant."""

    version: Literal["scenersi.f1.v2"]
    purpose: Literal["synthetic"]
    plan: Hash
    streams: tuple[Hash, ...]
    scoring: Job
    update: Job
    restart: Job
    start: Nat
    expiry: Nat


@dataclass(frozen=True)
class Batch:
    plan: c.Trial
    streams: tuple[Streams, ...]
    ticket: Ticket
    pin: str
    encode: c.Encoder


def _encoding(
    streams: Streams, obs: f.Observation, bank: f.Bank, encode: c.Encoder
) -> Encoding:
    s = streams.sample
    t = streams.teacher.trace
    binding.align(streams.student.trace, t)
    check(
        t.stream == "teacher"
        and t.card == api.visible(bank.card.kind)
        and t.inserted == encode(t.card),
        "wrong teacher payload",
    )
    enc = Encoding(
        sample=s.pin,
        card=bank.pin,
        policy=s.policy,
        offset=t.token_offset,
        card_ids=t.inserted,
        prompt=_prompt(t, obs),
        encoding_receipt=digest(b""),
        payload_sha256=digest(t.card),
        worker_binding=t.identity(),
    )
    return Encoding.model_validate(
        {**enc.model_dump(), "encoding_receipt": enc.commitment(s.prompt)}
    )


def load_batch(batch: Batch, now: int) -> tuple[tuple[Student, Encoding], ...]:
    """Replay stage admission, complete roster, seals, clocks and score coverage."""
    plan = batch.plan
    ticket = Ticket.decode(batch.ticket.encode())
    c.approve_v2(plan, ticket.plan, batch.encode)
    check(
        ticket.pin == batch.pin
        and ticket.start <= now < ticket.expiry <= plan.expiry
        and ticket.expiry - ticket.start <= 5400
        and len(batch.streams) == len(plan.observations)
        and ticket.streams == tuple(s.pin for s in batch.streams),
        "ticket, coverage or expiry",
    )
    jobs = (plan.collect_job, ticket.scoring, ticket.update, ticket.restart)
    check(
        all(
            f.unique(tuple(getattr(job, k) for job in jobs))
            for k in ("job", "worker", "run")
        ),
        "job reuse",
    )
    sampled = tuple(s.sample.sampled for s in batch.streams)
    check(
        sampled == tuple(sorted(set(sampled)))
        and max(sampled) < min(s.noise.measured for s in batch.streams)
        and max(s.noise.measured for s in batch.streams)
        < min(s.scored for s in batch.streams)
        and f.unique(tuple(s.sample.request for s in batch.streams)),
        "unsealed batch",
    )
    rows = []
    for index, v in enumerate(batch.streams):
        lock = v.noise.lock
        check(
            v.scored < ticket.start
            and v.noise
            == readout(
                plan,
                ticket.plan,
                batch.encode,
                index,
                v.sample,
                v.student,
                v.repeats,
                ticket.scoring,
                v.noise.measured,
                kl_error=lock.kl_error if lock else 0.0,
                gradient_error=lock.gradient_error if lock else 0.0,
            ),
            "noise or score chronology",
        )
        if not v.sample.mask:
            check(v.teacher is None, "teacher on empty mask")
            continue
        check(v.teacher and lock, "BLOCKED_SCORE: missing teacher")
        enc = _encoding(v, plan.observations[index], plan.bank, batch.encode)
        worker.compare_teacher(v.student, v.repeats, v.teacher, lock)
        rows.append((v.sample, enc))
    return tuple(rows)


class FrozenScores:
    """Adapt exact, immutable Worker rows to the legacy full-vocabulary arithmetic."""

    def __init__(self, batch: Batch, now: int) -> None:
        self._rows = {}
        streams = {v.sample.pin: v for v in batch.streams}
        for sample, enc in load_batch(batch, now):
            v = streams[sample.pin]
            for req in align(sample, enc, batch.plan.bank.pin):
                self._rows[req] = (
                    self._select(req, v.student, False),
                    self._select(req, v.teacher, True),
                )

    @staticmethod
    def _select(req: Request, cap: worker.Capture, teacher: bool) -> loss.Scores:
        by_j = {r.j: (r, data) for r, data in cap.rows()}
        logits = []
        for expected in req.rows:
            row, z = by_j[expected.j]
            check(
                row.logical
                == (expected.teacher_row if teacher else expected.student_row)
                and digest(b"".join(t.to_bytes(4, "little") for t in row.support))
                == expected.support,
                "BLOCKED_SCORE: row drift",
            )
            logits.append(z)
        return loss.Scores(
            req.policy,
            tuple(r.teacher_row if teacher else r.student_row for r in req.rows),
            tuple(r.teacher_prefix if teacher else r.student_prefix for r in req.rows),
            tuple(r.support for r in req.rows),
            np.stack(logits),
            "raw_q8_before_head",
        )

    def __call__(self, req: Request) -> tuple[loss.Scores, loss.Scores]:
        check(req in self._rows, "unregistered score request")
        return self._rows[req]


class Result(f.F1):
    status: Literal["NOOP_EMPTY", "NOOP_NOISE", "ROLLBACK", "REFERENCE_ONLY"]
    ticket: Hash
    candidate: Hash | None = None
    manifest: Hash | None = None
    updated: Nat
    before: float | None = None
    after: float | None = None
    fp32_before: float | None = None
    fp32_after: float | None = None
    promoted: Literal[False] = False
    authorized: Literal[False] = False


class Sandbox:
    """One campaign in a new temporary directory, never a production ledger."""

    def __init__(self) -> None:
        self._tmp = TemporaryDirectory(prefix="scenersi-f1-")
        self._root = Path(self._tmp.name)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._tmp.cleanup()

    def update(self, batch: Batch, job: Job, now: int) -> Result:
        """Consume once and recompute at both precisions on identical frozen rows."""
        check(job == batch.ticket.update, "update job")
        pairs = load_batch(batch, now)
        path = self._root / batch.ticket.plan
        path.mkdir(exist_ok=False)
        (path / "ticket").write_bytes(batch.ticket.encode())
        if not pairs:
            return Result(status="NOOP_EMPTY", ticket=batch.pin, updated=now)
        parent = np.zeros((V, adapter.RANK), dtype="<f4")
        check(
            digest(parent.tobytes()) == batch.plan.window.parent_u,
            "reference requires zero parent",
        )
        scores = FrozenScores(batch, now)

        def evaluate(u: np.ndarray) -> loss.Result:
            return loss.evaluate(
                pairs, batch.plan.bank.pin, loss.projection(), parent, u, scores
            )

        start = evaluate(parent)
        locks = [s.noise.lock for s in batch.streams if s.noise.lock]
        kl_floor = max(x.kl_floor for x in locks)
        grad_floor = max(x.gradient_floor for x in locks)
        if (
            start.bound <= 0
            or np.linalg.norm(start.gradient) <= grad_floor
            or min(start.kl, start.rounded_kl) <= kl_floor
        ):
            return Result(status="NOOP_NOISE", ticket=batch.pin, updated=now)
        u = (parent - start.gradient / start.bound).astype("<f4")
        end = evaluate(u)
        check(start.score_sha == end.score_sha, "nonrepeatable scores")
        if min(start.kl - end.kl, start.rounded_kl - end.rounded_kl) <= kl_floor:
            return Result(status="ROLLBACK", ticket=batch.pin, updated=now)
        tr = batch.streams[0].student.trace
        manifest = worker.ReferenceHead(
            purpose="synthetic",
            policy_sha=tr.policy_sha,
            controller_sha=tr.controller_sha,
            tools_sha=tr.tools_sha,
            projection_sha=adapter.PERMUTATION,
            tokenizer_sha=adapter.TOKENIZER,
            weights_sha=digest(u.tobytes()),
            shape=u.shape,
            precision=worker.PRECISION,
        )
        (path / "weights").write_bytes(u.tobytes())
        (path / "manifest").write_bytes(manifest.model_dump_json().encode())
        result = Result(
            status="REFERENCE_ONLY",
            ticket=batch.pin,
            candidate=manifest.weights_sha,
            updated=now,
            manifest=digest(manifest.model_dump_json().encode()),
            before=start.kl,
            after=end.kl,
            fp32_before=start.rounded_kl,
            fp32_after=end.rounded_kl,
        )
        (path / "result").write_bytes(result.encode())
        return result

    def reload(self, batch: Batch, result: Result, job: Job, now: int) -> np.ndarray:
        """Reopen the reference artifact, independently verify and reproduce its loss."""
        pairs = load_batch(batch, now)
        path = self._root / batch.ticket.plan
        check(
            job == batch.ticket.restart
            and result.ticket == batch.pin
            and result.updated < now
            and result.status == "REFERENCE_ONLY"
            and (path / "ticket").read_bytes() == batch.ticket.encode()
            and (path / "result").read_bytes() == result.encode(),
            "restart identity",
        )
        raw = (path / "manifest").read_bytes()
        head = worker.ReferenceHead.from_bytes(raw)
        check(
            head.weights_sha == result.candidate and result.manifest == digest(raw),
            "candidate drift",
        )
        weights = head.load(
            (path / "weights").read_bytes(),
            result.manifest,
            batch.streams[0].student.trace,
        )
        rebuilt = loss.evaluate(
            pairs,
            batch.plan.bank.pin,
            loss.projection(),
            np.zeros_like(weights),
            weights,
            FrozenScores(batch, now),
        )
        check(
            (rebuilt.kl, rebuilt.rounded_kl) == (result.after, result.fp32_after),
            "restart drift",
        )
        return weights

    def writeback(
        self,
        batch: Batch,
        result: Result,
        validation: Validation,
        window: f.Window,
        review: f.Review,
        review_pin: str,
        now: int,
    ) -> str:
        """Isolated R2 compare-and-swap. V may veto but can never supply a card."""
        self.reload(batch, result, batch.ticket.restart, now)
        plan = batch.plan
        f.isolate((*plan.roster, validation.assignment, validation.next_source), "R2")
        check(
            window.source == f.component(validation.next_source, "synthetic")
            and window.parent_u == result.candidate == validation.candidate
            and validation.bank == plan.bank.pin
            and validation.ticket == batch.pin
            and result.updated < validation.completed < window.completed < now
            and review.published <= now
            and validation.safe(),
            "unverified or unsafe writeback",
        )
        if review.parent != plan.bank.pin:
            return "STALE_PARENT"
        outcome = f.extract(window)
        if outcome.status == "STOP_HARM":
            return "STOP_HARM"
        if not outcome.event:
            return "NOOP"
        child = f.snapshot(window, review, review_pin)
        path = self._root / batch.ticket.plan / "child"
        # Publish only complete files. A racing reader can never see partial JSON.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(child.encode())
        try:
            os.link(out.name, path)
        except FileExistsError:
            existing = f.Bank.decode(path.read_bytes())
            return (
                "DUPLICATE"
                if existing.card.event_sha == child.card.event_sha
                else "STALE_PARENT"
            )
        check(f.Bank.decode(path.read_bytes()) == child, "isolated readback")
        return "ISOLATED"


class Validation(f.F1):
    """Synthetic paired U0/U1 off and on observations, in schedule order."""

    ticket: Hash
    assignment: Assignment
    next_source: Assignment
    candidate: Hash
    bank: Hash
    completed: Nat
    outcomes: tuple[f.Outcome, f.Outcome, f.Outcome, f.Outcome]

    def safe(self) -> bool:
        """Reject unknown, harmed or deteriorated validation before any R2 write."""
        a, b, d, e = self.outcomes
        return (
            all(x.y != "?" and not x.harm for x in self.outcomes)
            and a.y <= b.y
            and d.y <= e.y
        )


def main() -> int:
    """Reserve the native command shape without granting a production operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kind", "run_id", "plan", "approval", "allocation"):
        parser.add_argument(name)
    parser.parse_args()
    _LOG.error(
        "F1 CPU reference only. No independently issued native runner or permit."
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
