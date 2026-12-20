"""F1 CPU reference and separately authorized cold D capture. No publication."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, Self

import numpy as np
from pydantic import Field

from ...memory import experience_v2 as api
from ...qwen4 import add_gate as gate
from ...qwen4 import binding_v2 as binding
from ...qwen4 import contract
from ...qwen4 import native_score_v2 as worker
from ...qwen4 import observation as vision
from ...qwen4 import score_adapter as adapter
from ...qwen4.designer_session import DesignerSession
from . import calibration_v2 as c
from . import fast_v2 as f
from . import loss, sources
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


class ColdPlan(f.F1):
    """PI release for one initial Q8 D. No bank, adapter or command override."""

    schema_id: Literal["scenersi.f2.cold.2", "scenersi.f2.cold.3"]
    visit: Hash
    channel: Literal["base"]
    prompt: Hash
    rendered: Hash
    provider: Hash
    kind: Literal["f1_d"]
    owner: Literal["A"]
    job: Job
    assignment: Assignment
    audit: Hash
    parent_u: Hash
    bundle: Literal[contract.BUNDLE_SHA]
    policy: Hash
    tools: Hash
    source: Hash
    driver: Hash
    entry: Hash
    inputs: Hash
    readers: tuple[Hash, Hash]
    budget: c.Budget
    free_bytes: Nat
    start_ns: Nat
    expiry_ns: Nat


class Allocation(f.F1):
    job: Job
    replicas: Literal[1]
    restarts: Literal[0]
    gpu: Literal[1]
    gpu_gb: Literal[80]
    deadline_ns: Nat


class ColdGrant(f.F1):
    order: Literal["SR-20261217-BF16-F2"]
    purpose: Literal["f1_d"]
    plan: Hash
    allocation: Hash
    signature_hex: str = Field(pattern=r"^[0-9a-f]{128}$")

    def verify(self, public_key: bytes) -> None:
        """The launch environment mounts the independent PI verification key."""
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        message = f"{self.order}/{self.purpose}/{self.plan}/{self.allocation}".encode()
        try:
            Ed25519PublicKey.from_public_bytes(public_key).verify(
                bytes.fromhex(self.signature_hex), message
            )
        except InvalidSignature as error:
            raise ValueError("untrusted approval") from error


class RecoveryPlan(ColdPlan):
    """Same-room D only. Bind the PI-reviewed replay material into the signed plan."""

    schema_id: Literal["scenersi.f2.cold.3"]
    kind: Literal["f1_d_recover"]
    recovery: Hash


class RecoveryGrant(ColdGrant):
    """A fresh signature, never interchangeable with a normal first visit."""

    order: Literal["SR-20261220-D108-RESUME"]
    purpose: Literal["f1_d_recover"]


def cold_gate(
    plan: ColdPlan, grant: ColdGrant, allocation: Allocation, job: Job, now: int
) -> int:
    """Verify the external bindings again before accessing any source material."""
    a = plan.assignment
    check(
        grant.purpose == plan.kind
        and grant.plan == plan.pin
        and grant.allocation == allocation.pin
        and job == plan.job == allocation.job
        and f.unique(plan.readers)
        and a.role == "D"
        and a.task.namespace == sources.NAMESPACE
        and a.task.case == "108"
        and (a.task.raw_row, a.task.family) == sources.CANDIDATES["108"]
        and all(plan.budget.model_dump().values())
        and plan.free_bytes > 0,
        "cold assignment or allocation",
    )
    f.check_parent(a.task.parent, frozenset({3045}), frozenset())
    end = min(
        plan.expiry_ns, allocation.deadline_ns, now + plan.budget.milliseconds * 10**6
    )
    check(
        plan.start_ns <= now < end and 0 < plan.budget.milliseconds <= 14370000,
        "expired or invalid budget",
    )
    return end


def claim_once(directory: Path, key: str, pin: str) -> Path:
    """Create before work. Even an interrupted claim requires reconciliation."""
    check(
        re.fullmatch(r"[A-Za-z0-9_-]{1,72}", key)
        and re.fullmatch(r"[a-f0-9]{64}", pin),
        "claim identity",
    )
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / key
    path.mkdir(mode=0o700, exist_ok=False)
    with (path / "intent").open("xb") as stream:
        stream.write(pin.encode())
        stream.flush()
        os.fsync(stream.fileno())
    return path


def _wire(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


Instance = f.Instance


class Snapshot(f.Snapshot):
    """Read full immutable frames for the native callback journal."""

    @classmethod
    def read(cls, scene: Any, version: int, resolve: Any) -> Snapshot:
        """Capture all objects, including unrelated furniture, in stable order."""
        state = vision.version(scene)
        objects = []
        for obj in scene.objects.values():
            matrix = np.array(obj.transform.GetAsMatrix4(), dtype=float, copy=True)
            check(
                matrix.shape == (4, 4) and np.array_equal(matrix[3], [0, 0, 0, 1]),
                "invalid transform",
            )
            objects.append(
                Instance(
                    identity=str(obj.object_id),
                    asset=resolve(obj),
                    scale=float(obj.scale_factor),
                    matrix=tuple(map(float, matrix.flat)),
                )
            )
        snap = cls(
            state=state,
            version=version,
            objects=tuple(sorted(objects, key=lambda obj: obj.identity)),
        )
        check(
            f.unique(snap.ids) and vision.version(scene) == state, "unstable inventory"
        )
        return snap


def _scene_read(scene: Any, frame: f.Outcome) -> None:
    """Bind the independent state reader to the actual live transform inventory."""
    check(scene is not None and vision.version(scene) == frame.state, "foreign state")
    objects = {str(x.object_id): x for x in scene.objects.values()}
    check(
        len(objects) == len(scene.objects) and set(objects) == set(frame.instances),
        "scene inventory",
    )
    if frame.pose is None or not frame.instance_id:
        return
    check(
        frame.instance_id in objects and len(objects) == len(scene.objects),
        "missing instance",
    )
    matrix = objects[frame.instance_id].transform.GetAsMatrix4()
    xyz = tuple(float(v) for v in matrix[:3, 3])
    expected = (
        xyz
        if frame.serializer == "native"
        else (round(xyz[0], 4), round(xyz[1], 4), xyz[2])
    )
    check((frame.pose.x, frame.pose.y, frame.pose.z) == expected, "foreign translation")
    # The callback uses XYZ Euler angles in degrees. Compare rotations at
    # double-precision roundoff, never at the scale of the placement noise.
    a, b, g = np.deg2rad([frame.pose.roll, frame.pose.pitch, frame.pose.yaw])
    x, y, z = np.cos([a, b, g])
    u, v, w = np.sin([a, b, g])
    rotation = [
        [z * y, z * v * u - w * x, z * v * x + w * u],
        [w * y, w * v * u + z * x, w * v * x - z * u],
        [-v, y * u, y * x],
    ]
    check(
        np.allclose(matrix[:3, :3], rotation, rtol=0.0, atol=32 * np.finfo(float).eps),
        "foreign rotation",
    )


class ColdCapture:
    """Observer for a single release. The native runner owns the SDK and scene.

    Wrap tools *inside* DesignerSession.wrap. Record at dispatch and after all
    callbacks, before the next prepare. Neither evidence nor hints enter prompts.
    """

    def __init__(
        self, plan: ColdPlan, private: Path, deadline: int, *, rehearsal: bool = False
    ):
        self.rehearsal = rehearsal
        self.plan = plan
        self.reader_pins = plan.readers
        self.prefix_only = False
        self.private = private
        self.deadline = deadline
        self.observations: list[f.Observation] = []
        self.traces: list[f.Trace] = []
        self.requests: set[str] = set()
        self.calls: list[dict] = []
        self.active: DesignerSession | None = None
        self.spent = 0
        self.halted = False
        self.terminal = False
        self.history: list[Snapshot] = []
        self.writes: list[f.Write] = []
        self.evidence: dict[str, str] = {}
        self.seal: str | None = None
        self.inventory: bytes | None = None
        self.catalog_calls: dict[str, str | None] = {}
        self.disclosure: dict | None = None
        self.attempt: dict | None = None
        self.interval: f.Interval | None = None
        self.incomplete: str | None = None
        self.trace_turns: list[int] = []
        self.frames: dict[str, tuple[Snapshot, tuple[str, ...], int]] = {}
        self.failed_callback = False
        self.on_change = None
        self.clock = 0
        self.decision = None

    def bind(self, source: str, launch: dict, resolve: Any) -> None:
        """One-way signed D -> pinned visit -> native launch. Never relabel the receipt."""
        p = self.plan
        check(
            not hasattr(self, "launch")
            and digest(source.encode()) == p.prompt
            and launch["arm"] == p.channel
            and launch["plan_sha256"] == p.visit
            and launch["assignment_id"] == p.assignment.pin
            and launch["attempt_id"] == p.job.run
            and launch["job_uid"] == p.job.job
            and launch["worker_uid"] == p.job.worker
            and launch["target"]["case_id"] == p.assignment.task.case
            and launch["target"]["prompt_sha256"] == p.prompt
            and launch["fast_condition"] == "cold_empty"
            and launch["identity"]
            == contract.identity(launch["identity"]["session"], p.visit),
            "foreign visit",
        )
        self.launch = digest(_wire(launch))
        self.resolve = resolve
        self._save(
            "link.json",
            _wire(
                {
                    "outer": p.pin,
                    "role": p.assignment.role,
                    "visit": p.visit,
                    "launch": self.launch,
                    "source": p.prompt,
                    "rendered": p.rendered,
                    "channel": p.channel,
                    "job": p.job.model_dump(),
                }
            ),
        )

    def snapshot(self) -> Snapshot:
        """Read the current scene, rejecting any mutation outside the observer."""
        now = Snapshot.read(self.scene, self.history[-1].version, self.resolve)
        check(now == self.history[-1], "unlogged change")
        return now

    def transition(self, call_id: str, version: int) -> None:
        """Observe every native write immediately, including delivery-time changes."""
        self._live()
        previous = self.history[-1]
        after = Snapshot.read(self.scene, version, self.resolve)
        affected = previous.changes(after)
        check(
            version == previous.version + 1
            and call_id not in {x.call_id for x in self.writes},
            "write order",
        )
        self._save(f"scene.{version}.json", after.encode())
        self.history.append(after)
        event = f.Write(
            version=version,
            call_id=call_id,
            affected=affected,
            before=previous,
            after=after,
        )
        self.writes.append(event)
        self._save(f"event.{version}.json", event.encode())
        if self.on_change and affected:
            self.on_change(after)

    def _live(self) -> None:
        check(not self.halted and time.time_ns() < self.deadline, "cold stop")

    def _save(self, name: str, data: bytes) -> None:
        with (self.private / name).open("xb") as out:
            out.write(data)
        self.evidence[name] = digest(data)

    def native(self, path: Path) -> bytes:
        """Pin original SDK files on first use, independently of our decoded copies."""
        name = path.relative_to(self.private).as_posix()
        check(path.resolve() == path and self.seal is None, "unbound evidence")
        data = path.read_bytes()
        pin = digest(data)
        check(self.evidence.setdefault(name, pin) == pin, "evidence drift")
        return data

    def _full_inventory(self, text: str) -> bool:
        try:
            data = f._read_json(text.encode())
        except (ValueError, TypeError):
            return False
        if isinstance(data, dict):
            if (
                data.get("success") is not True
                or type(data.get("count")) is not int
                or not isinstance(data.get("assets"), list)
                or data["count"] != len(data["assets"])
            ):
                return False
            data = data["assets"]
        return bool(data) and _wire(data) == self.inventory

    def visible_catalog(self, raw: bytes) -> dict | None:
        """Only a complete catalog in the actual outgoing messages can unlock ADD."""
        proof = None
        before_reply = True
        linked = set()
        for message in f._read_json(raw)["messages"]:
            role = message["role"]
            if role == "assistant":
                before_reply = False
                for call in message.get("tool_calls") or ():
                    if call["function"]["name"] == "list_available_assets":
                        linked.add(call["id"])
            content = message.get("content")
            if (
                before_reply
                and role in ("system", "developer", "user")
                and isinstance(content, str)
            ):
                for line in content.splitlines():
                    if line.lstrip().startswith(("[", "{")) and self._full_inventory(
                        line
                    ):
                        proof = {"via": "initial", "sha256": digest(line.encode())}
            if (
                role == "tool"
                and (cid := message["tool_call_id"]) in self.catalog_calls
            ):
                accepted = self.catalog_calls[cid]
                if (
                    cid not in linked
                    or not accepted
                    or not isinstance(content, str)
                    or digest(content.encode()) != accepted
                ):
                    proof = None
                else:
                    proof = {"via": "tool", "call_id": cid, "sha256": accepted}
        return proof

    def record_attempt(self, reason: str, response: str) -> None:
        """Pin the first attempted edit before executing it, including denied calls."""
        if self.attempt is None:
            self.attempt = {
                "turn": len(self.requests) - 1,
                "time_ns": time.time_ns(),
                "reason": reason,
                "response_sha256": response,
                "callbacks_sha256": digest(_wire(self.calls)),
            }
            self._save("attempt.json", _wire(self.attempt))

    def interrupt(self) -> None:
        """Preserve an unfinished dispatch without manufacturing a successful window."""
        status = "INCOMPLETE"
        if self.halted:
            status = "STOP_HARM"
        elif self.attempt and self.attempt["reason"] == "BLIND_WRITE":
            status = "BLIND_WRITE"
        elif (
            len(self.requests) >= self.plan.budget.calls
            or self.spent >= self.plan.budget.tokens
            or time.time_ns() >= self.deadline
        ):
            status = "BUDGET"
        # Some SDK rejections occur before any callback. Account only for a
        # response actually bound to the current request, never a prior turn.
        outstanding = None
        session = self.active
        if session is not None and session.rid in self.requests:
            from ...group_accounting import MUTATIONS

            path = (
                self.private
                / "repair_wire"
                / self.plan.assignment.task.case
                / (session.rid + ".response.json")
            )
            if path.is_file():
                reply = path.read_bytes()
                if digest(reply) == session.previous:
                    try:
                        body = f._read_json(reply)
                        proposal = body["choices"][0]["message"].get("tool_calls") or ()
                        if any(
                            call["function"]["name"] in MUTATIONS for call in proposal
                        ):
                            self.record_attempt("REJECTED", session.previous)
                        tokens = body["usage"]["completion_tokens"]
                        if type(tokens) is int and tokens >= 0:
                            outstanding = {
                                "response": session.previous,
                                "tokens": tokens,
                            }
                    except (IndexError, KeyError, TypeError, ValueError):
                        outstanding = None
        self.incomplete = status
        row = {
            "status": status,
            "requests": len(self.requests),
            "attempt": self.attempt,
            "time_ns": time.time_ns(),
            "last_response": outstanding,
            "completion_tokens": self.spent,
            "callbacks": self.calls,
            "version": self.history[-1].version if self.history else None,
        }
        self._save("interval.interruption.json", _wire(row))

    def _seal(self) -> None:
        """Read back the whole chain before allowing a completed window."""
        check(self.seal is None and self.evidence, "missing or sealed evidence")
        for name, pin in self.evidence.items():
            path = self.private / name
            check(
                path.is_file()
                and path.resolve() == path
                and digest(path.read_bytes()) == pin,
                "evidence drift",
            )
        raw = _wire(self.evidence)
        self._save("evidence.sha256.json", raw)
        self.seal = digest(raw)

    def sent(
        self,
        session: DesignerSession,
        obs: f.Observation | None,
        request: bytes,
        row: dict,
    ) -> None:
        """Capture the actual serialized SDK request, including ineligible turns."""
        self._live()
        k = len(self.requests)
        check(
            self.active is None
            and session.initial
            and session.state == "sent"
            and session.rid not in self.requests
            and not self.terminal
            and hasattr(self, "launch")
            and session.turn == k
            and (k == 0 or self.decision == session.decision)
            and row["plan_sha256"] == self.plan.visit
            and row["arm"] == self.plan.channel
            and row["case_id"] == self.plan.assignment.task.case
            and row["stage"] == "furniture"
            and row["role"] == "designer"
            and row["event"] == "request_initial_design"
            and row["job_uid"] == self.plan.job.job
            and row["worker_uid"] == self.plan.job.worker
            and row["decision_id"] == session.decision
            and row["request_id"] == session.rid
            and row["request_sha256"] == digest(request)
            and row["designer_binding"]["turn"] == session.turn
            and k < self.plan.budget.calls
            and session.intent.tools_sha256 == self.plan.tools
            and session.intent.template_sha256 == contract.TEMPLATE_SHA
            and self.spent < self.plan.budget.tokens,
            "cold context",
        )
        self._save(f"{k}.request", request)
        self._save(f"{k}.dispatch", _wire(row))
        if k == 0:
            self.scene = session.scene
            self.decision = session.decision
            check(
                session.intent.messages_sha256 == self.plan.rendered, "template source"
            )
            initial = Snapshot.read(self.scene, session.writes.epoch, self.resolve)
            self.history.append(initial)
            self._save(f"scene.{initial.version}.json", initial.encode())
        current = self.snapshot()
        check(current.version == session.writes.epoch, "wrong epoch")
        self._save(
            f"{k}.join",
            _wire(
                {
                    "source": self.plan.prompt,
                    "template": self.plan.rendered,
                    "projected": session.intent.messages_sha256,
                    "request": digest(request),
                    "scene": current.pin,
                }
            ),
        )
        check(
            session.scene is not None and self.scene is session.scene,
            "scene replacement",
        )
        self._save(
            f"{k}.begin",
            _wire(
                {
                    "turn": k,
                    "time_ns": time.time_ns(),
                    "request": digest(request),
                    "request_id": session.rid,
                    "version": current.version,
                    "snapshot": current.pin,
                    "catalog": self.disclosure,
                    "live": session.live,
                    "pre": obs.pin if obs else None,
                    "ready": bool(obs and obs.eligible),
                    "budget": self.plan.budget.model_dump(),
                    "spent_before": self.spent,
                }
            ),
        )
        self.pending = obs
        self.bound = None
        if obs is None:
            check(self.prefix_only or not session.live, "unrecorded live observation")
            self._save(f"{k}.ineligible", b"no current observation")
        else:
            p = obs.pre
            check(
                p.prompt_sha == self.plan.prompt
                and obs.instances == current.ids
                and obs.geometry == current.pin
                and p.observation_sha == current.state
                and session.live in self.frames
                and self.frames[session.live]
                == (
                    current,
                    p.images,
                    session.observations[session.live]["observed_ns"],
                )
                and obs.current == current.version
                and p.scene_version == current.version
                and p.opportunity == len(self.traces)
                and p.policy_sha == self.plan.policy
                and p.template_sha == contract.TEMPLATE_SHA
                and p.tools_sha == self.plan.tools
                and p.budget_sha == self.plan.budget.pin
                and (
                    not obs.eligible
                    or p.context is not None
                    and p.context.applicability is not None
                ),
                "cold pre-state",
            )
            self._save(f"{k}.pre", obs.encode())
            self.observations.append(obs)
            if obs.eligible:
                self.bound = f.observe(session, obs, request, digest(request))
                self._save(f"{k}.binding", self.bound.encode())
        self.active = session
        self.requests.add(session.rid)
        self.calls = []

    def watch(self, tool: Any) -> Any:
        """Observe the actual ID, tool and argument text at execution, not the proposal."""

        async def invoke(ctx: Any, arguments: str) -> Any:
            self._live()
            cid = ctx.tool_call_id
            check(
                self.active is not None and cid in self.active.started,
                "foreign callback",
            )
            from ...group_accounting import MUTATIONS

            # Inspect the complete SDK batch before dispatching even its first read.
            # A rejected write still consumes the first attempt at the D boundary.
            calls = self.active.calls
            if len(calls) > 1 and any(name in MUTATIONS for name, _ in calls.values()):
                self.record_attempt("REJECTED", self.active.previous)
                raise ValueError("D mutation must be the only call")
            row = {
                "id": cid,
                "type": "function",
                "function": {"name": tool.name, "arguments": arguments},
            }
            self._save(
                f"{len(self.requests) - 1}.{len(self.calls)}.callback", _wire(row)
            )

            self.calls.append(row)
            if tool.name in MUTATIONS:
                blind = (
                    self.pending is None
                    or self.pending.required_observation
                    or self.pending.current != self.pending.pre.scene_version
                    or self.disclosure is None
                )
                if not self.prefix_only:
                    self.record_attempt(
                        "BLIND_WRITE" if blind else "ATTEMPT", self.active.previous
                    )
                    check(not blind, "unobserved mutation")
            before = self.snapshot()
            try:
                result = await tool.on_invoke_tool(ctx, arguments)
            except BaseException:
                self.failed_callback = True
                if tool.name in MUTATIONS:
                    self.transition(cid, self.active.writes.epoch)
                raise
            if tool.name in MUTATIONS:
                self.transition(cid, self.active.writes.epoch)
            else:
                check(self.snapshot() == before, "read changed scene")
            return result

        return replace(tool, on_invoke_tool=invoke)

    def _read(self, snapshot: f.Outcome | None) -> None:
        if snapshot:
            check(
                {r.reader for r in snapshot.reads} == set(self.reader_pins),
                "unassigned reader",
            )
            if snapshot.harm:
                self.halted = True
            else:
                current = self.snapshot()
                check(current.version == snapshot.version, "snapshot time")
                _scene_read(self.scene, snapshot)
                if snapshot.pose:
                    check(
                        any(
                            o.identity == snapshot.instance_id
                            and o.asset == snapshot.pose.asset_id
                            for o in current.objects
                        ),
                        "asset substitution",
                    )

    def returned(
        self, session: DesignerSession, reply: bytes, immediate: f.Outcome | None
    ) -> None:
        """Bind the reobserved state while the sealed response is still current."""
        k = len(self.requests) - 1
        self._save(f"{k}.reply", reply)
        check(
            self.active is session
            and session.previous == digest(reply)
            and session.state in ("tools", "done"),
            "response drift",
        )
        self._live()
        self.terminal = session.state == "done"
        if session.live and session.live not in self.frames:
            frame = session.observations[session.live]
            current = self.snapshot()
            images = tuple(v["sha256"] for v in vision.media(session.urls))
            when = frame["observed_ns"]
            check(
                self.clock < when <= time.time_ns()
                and frame["scene_sha256"] == current.state
                and session.live in session.results
                and session.calls[session.live][0] == "observe_scene"
                and not any(
                    pic == images and prev != current
                    for prev, pic, _ in self.frames.values()
                ),
                "stale render",
            )
            self.frames[session.live] = (current, images, when)
            self.clock = when
            self._save(
                f"{k}.render",
                _wire({"scene": current.pin, "frame": frame, "images": images}),
            )
        self._read(immediate)
        body = f._read_json(reply)
        tokens = body["usage"]["completion_tokens"]
        check(type(tokens) is int and tokens >= 0, "unknown usage")
        self.spent += tokens
        check(self.spent <= self.plan.budget.tokens, "token budget")
        (choice,) = body["choices"]
        proposed = choice["message"].get("tool_calls") or []
        ids = [x["id"] for x in self.calls]
        check(
            f.unique(tuple(ids))
            and (
                not proposed
                or set(ids)
                == session.started
                == set(session.calls)
                == set(session.results)
            ),
            "missing callback",
        )
        receipts = [
            {"tool_call_id": cid, "output": session.results[cid]} for cid in ids
        ]
        obs = self.pending
        for row in self.calls:
            if row["function"]["name"] == "list_available_assets":
                cid = row["id"]
                output = session.results[cid]
                check(cid not in self.catalog_calls, "duplicate catalog call")
                self.catalog_calls[cid] = (
                    digest(output.encode())
                    if _wire(proposed) == _wire(self.calls)
                    and f._read_json(row["function"]["arguments"].encode()) == {}
                    and isinstance(output, str)
                    and output.lstrip().startswith("{")
                    and self._full_inventory(output)
                    else None
                )
        self._save(
            f"{k}.end",
            _wire(
                {
                    "turn": k,
                    "time_ns": time.time_ns(),
                    "version": self.history[-1].version,
                    "response": digest(reply),
                    "callbacks": ids,
                    "receipts": digest(_wire(receipts)),
                    "completion_tokens": tokens,
                    "spent": self.spent,
                }
            ),
        )
        if obs is None:
            self._save(f"{k}.receipts", _wire(receipts))
            check(
                immediate is None and _wire(proposed) == _wire(self.calls),
                "unbound initial observation",
            )
            self.active = None
            return
        trace = f.Trace(
            observation=obs.pin,
            proposal=_wire(proposed),
            dispatch=_wire(self.calls),
            receipts=_wire(receipts),
            origin="designer" if _wire(proposed) == _wire(self.calls) else "unknown",
            immediate=immediate,
            delivery=None,
        )
        self._save(f"{k}.instant", trace.encode())
        if trace.harm(obs):
            self.halted = True
        elif (
            self.bound
            and trace.origin == "designer"
            and trace.execution(obs, final=False)
        ):
            check(
                session.writes.epoch == immediate.version,
                "unobserved intervening mutation",
            )
            f.verify_exchange(session, self.bound, reply, obs, trace)
        if not self.halted and immediate and trace.execution(obs, final=False):
            check(
                self.writes
                and self.writes[-1].version == immediate.version
                and self.writes[-1].affected == (immediate.instance_id,)
                and self.writes[-1].call_id == trace.execution(obs, final=False)[2],
                "unexpected ADD effects",
            )
        self.trace_turns.append(k)
        self.traces.append(trace)
        self.active = None

    def finish(
        self, deliveries: dict[int, tuple[f.Outcome, tuple[f.Write, ...]]]
    ) -> f.Window | None:
        """Require terminal evidence for credit. Keep refusals and unknowns."""
        check(
            self.active is None
            and self.requests
            and (self.terminal or self.halted)
            and set(deliveries) <= set(range(len(self.traces))),
            "incomplete window",
        )
        rows = list(self.traces)
        latest = max((o.current for o in self.observations), default=0)
        for k, (out, writes) in deliveries.items():
            self._read(out)
            instant = rows[k].immediate
            check(
                instant
                and out.version >= latest
                and out.version >= instant.version
                and writes
                == tuple(w for w in self.writes if w.version > instant.version),
                "stale terminal snapshot",
            )
            rows[k] = f.Trace.model_validate(
                {**rows[k].model_dump(), "delivery": out, "subsequent": writes}
            )
        if not self.halted:
            self.snapshot()
            check(
                len(self.history) == len(self.writes) + 1
                and all(
                    w.before.encode() == a.encode() and w.after.encode() == b.encode()
                    for w, a, b in zip(
                        self.writes, self.history[:-1], self.history[1:], strict=True
                    )
                ),
                "broken journal",
            )
        now = time.time_ns()
        check(now < self.deadline or self.halted, "expired window")
        if not rows or self.halted:
            self.incomplete = "STOP_HARM" if self.halted else "NO_OPPORTUNITY"
            self._save(
                "interval.json",
                _wire({"status": self.incomplete, "attempt": self.attempt}),
            )
            if not self.halted:
                self._seal()
            return None
        window = f.Window(
            source=f.component(
                self.plan.assignment, "synthetic" if self.rehearsal else "open"
            ),
            parent_u=self.plan.parent_u,
            observations=tuple(self.observations),
            traces=tuple(rows),
            completed=now,
        )
        self.interval = f.first_attempt(
            window,
            tuple(self.trace_turns),
            tuple(self.evidence[f"{turn}.instant"] for turn in self.trace_turns),
            self.attempt["turn"] if self.attempt else None,
        )
        self._save("interval.json", self.interval.encode())
        self._seal()
        return window


def _pinned(path: Path, pin: str) -> bytes:
    check(path.resolve() == path and path.is_file(), "missing or linked release file")
    data = path.read_bytes()
    check(digest(data) == pin, "release drift")
    return data


def _d_review(
    directory: Path, plan: ColdPlan, capture: ColdCapture, result: f.Extraction | None
) -> None:
    status = (
        result.status if result else "STOP_HARM" if capture.halted else "INCOMPLETE"
    )
    directory.mkdir(mode=0o700)
    entries = {
        "config.json": {
            "release": plan.pin,
            "source": plan.source,
            "job": plan.job.model_dump(),
            "purpose": plan.kind,
        },
        "summary.json": {
            "status": status,
            "promoted": False,
            "complete": result is not None,
        },
        "metrics.json": {
            "turns": len(capture.requests),
            "unobserved": len(capture.requests) - len(capture.traces),
            "completion_tokens": capture.spent,
        },
        "audit.json": {
            "candidate": result.pin if result and result.event else None,
            "private_evidence_sha256": capture.seal,
            "bank_writes": 0,
            "experience_use": capture.use.status
            if getattr(capture, "use", None)
            else None,
            "use_sha256": capture.use.pin if getattr(capture, "use", None) else None,
            "members": getattr(capture, "member_summary", None),
        },
        "trace.json": {
            "rejected": result.rejected if result else None,
            "observed_requests": len(capture.requests),
            "first_attempt_diagnostic": capture.interval.status
            if capture.interval
            else capture.incomplete,
        },
        "run.log": status + "\n",
    }
    hashes = {}
    for name, value in entries.items():
        raw = value.encode() if isinstance(value, str) else _wire(value)
        (directory / name).write_bytes(raw)
        hashes[name] = digest(raw)
    (directory / "evidence_index.json").write_bytes(
        _wire(
            {
                "files": hashes,
                "omitted": [
                    "private SDK traffic, scene, blind reads, weights and raw scores remain restricted"
                ],
            }
        )
    )


def run_cold(tree: Path, job: Job, *, recover: bool = False) -> f.Extraction:
    """Only the independently signed D release may supply a live scene binding."""
    import signal

    from .schema import read

    root = tree / "control"
    plan_type, grant_type = (
        (RecoveryPlan, RecoveryGrant) if recover else (ColdPlan, ColdGrant)
    )
    release = plan_type.decode(_pinned(root / "PLAN.json", os.environ["PI_PLAN_SHA"]))
    grant = grant_type.decode(
        _pinned(root / "APPROVAL.json", os.environ["PI_APPROVAL_SHA"])
    )
    allocation = Allocation.decode(
        _pinned(root / "ALLOCATION.json", os.environ["PI_ALLOCATION_SHA"])
    )
    public_key = (tree.parent / "pi_f2_ed25519.pub").read_bytes()
    grant.verify(public_key)
    cold_gate(release, grant, allocation, job, time.time_ns())
    check(
        release.entry == os.environ["PI_ENTRY_SHA"]
        and release.source == os.environ["PI_SOURCE_SHA"]
        and str(tree) == os.environ["RELEASE_TREE"],
        "release identity",
    )
    _pinned(root / "source.sha256", release.source)
    _pinned(root / "entry.sh", release.entry)
    _pinned(root / "d_native.py", release.driver)
    _pinned(root / "d_provider.py", release.provider)
    data = _pinned(tree / "private" / "inputs.json", release.inputs)
    audit = read(tree / "private" / "audit.json", release.audit, sources.Audit)
    prompts = f.intake(
        tree,
        audit,
        release.audit,
        (release.assignment,),
        "D",
        parent_u=release.parent_u,
    )
    recovery = None
    if recover:
        from control import d_resume
        recovery = d_resume.authorize(tree, release, data, time.time_ns())
    output = tree / "outputs" / "scenersi" / job.run
    check(
        not output.exists()
        and output.resolve() == output
        and shutil.disk_usage(tree).free >= release.free_bytes,
        "destination or space",
    )
    from control import d_native

    check(Path(d_native.__file__).resolve() == root / "d_native.py", "driver path")
    from control import d_render

    if release.schema_id == "scenersi.f2.cold.3":
        from control import d_cold_visit

        d_cold_visit.origin(tree, release, prompts[release.assignment.pin], data)
    else:
        d_render.before_claim(tree, release, prompts[release.assignment.pin], data)
    deadline = cold_gate(release, grant, allocation, job, time.time_ns())
    if recovery is not None:
        deadline = min(deadline, recovery.deadline)
        check(time.time_ns() < deadline, "expired recovery")
    claim_once(tree.parent / "opsd_ledger" / "cold", job.run, release.pin)
    private = output / "private"
    private.mkdir(parents=True, mode=0o700)
    capture = ColdCapture(release, private, deadline)
    capture.prefix_authority = (grant.pin, allocation.pin, public_key)
    if recovery is not None:
        capture.recovery = recovery
    result = None

    def stop(*_: object) -> None:
        raise TimeoutError("cold deadline")

    old = signal.signal(signal.SIGALRM, stop)
    try:
        remaining = (deadline - time.time_ns()) / 1e9
        check(remaining > 0, "expired after claim")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        deliveries = d_native.run(capture, prompts[release.assignment.pin], data)
        window = capture.finish(deliveries) if not capture.incomplete else None
        if window is not None:
            capture._save("window.json", window.encode())
            result = f.extract(window)
            capture.use = f.audit_use(window)
            capture._save("experience_use.json", capture.use.encode())
            if release.schema_id == "scenersi.f2.cold.3":
                from control import d_registered

                # Never label a partial or inconsistent post-run recomputation complete.
                candidate, result = result, None
                audit = d_registered.member_audit(
                    tree / "private", private, data, window
                )
                check(
                    audit is not None or candidate.event is None,
                    "missing member accounting",
                )
                if audit is not None:
                    capture._save("members.json", _wire(audit))
                    capture.member_summary = d_registered.public_counts(audit)
                result = candidate
        else:
            result = f.Extraction(
                status="STOP_HARM" if capture.halted else "UNKNOWN",
                event=None,
                rejected=(),
            )
        capture._save("extraction.json", result.encode())
        return result
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        _d_review(output / "review", release, capture, result)


def main() -> int:
    """Route authorized cold D and isolated synthetic C through independent gates."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kind", "run_id", "plan", "approval", "allocation"):
        parser.add_argument(name)
    args = parser.parse_args()
    if args.kind == "f1_r":
        from ...qwen4.readonly_entry import main as read_only

        return read_only(args.run_id, args.plan, args.approval, args.allocation)
    offline_c = args.kind in {f"f1_c_{k.lower()}" for k in c.ARMS}
    if (args.kind not in ("f1_d", "f1_d_recover") and not offline_c) or (
        args.plan,
        args.approval,
        args.allocation,
    ) != (
        "control/PLAN.json",
        "control/APPROVAL.json",
        "control/ALLOCATION.json",
    ):
        return 2
    try:
        job = Job(
            run=args.run_id,
            job=os.environ["ACP_JOB_UID"],
            worker=os.environ["ACP_WORKER_UID"],
        )
        if offline_c:
            from . import c_offline

            c_offline.run(Path.cwd().resolve(), args.kind, job)
            return 0
        result = run_cold(Path.cwd().resolve(), job, recover=args.kind == "f1_d_recover")
        return 0 if result.event else 3
    except (ValueError, KeyError, OSError, ImportError) as exc:
        _LOG.error("Stage unavailable (%s)", type(exc).__name__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
