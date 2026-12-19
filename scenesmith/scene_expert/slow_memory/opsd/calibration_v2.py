"""F1 four-way calibration. No V1 grant or verdict is accepted as evidence."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from ...memory import experience_v2 as api
from ...memory import retention_geometry as geometry
from ...qwen4 import bf16_runtime as bf
from ...qwen4 import binding_v2, contract
from . import fast_v2 as f
from .schema import Assignment, Hash, Job, Nat, check, digest
from .sources import Audit

if TYPE_CHECKING:
    from .internal_lora import Evidence

Slots = frozenset[str] | None
Reason = Literal["rescue", "local", "tie", "unmatched", "unknown", "loss", "no_gain"]
Status = Literal[
    "FAST_ONLY", "STOP_HARM", "UNKNOWN", "QUALIFY_LOCAL", "QUALIFY_RESCUE", "FALLBACK"
]


class Verdict(f.F1):
    """Logical eligibility is distinct from authorization and publication."""

    status: Status
    vs_p: Reason
    vs_z: Reason
    strict_rescue: bool
    authorized: Literal[False] = False
    promoted: Literal[False] = False


def classify(
    y: str, slots: tuple[Slots, Slots, Slots], matched: tuple[bool, bool], *, harm: bool
) -> Verdict:
    """Apply the partial order only to already paired, adjudicated observations."""
    check(
        len(y) == 4
        and set(y) <= set("01?")
        and len(slots) == 3
        and len(matched) == 2
        and all(type(x) is bool for x in (*matched, harm)),
        "invalid vector",
    )
    m = y[-1]

    def contrast(i: int) -> Reason:
        other = y[i + 1]
        if "?" in (m, other):
            return "unknown"
        if m == "0":
            return "loss" if other == "1" else "no_gain"
        if not matched[i]:
            return "unmatched"
        if other == "0":
            return "rescue"
        left, right = slots[2], slots[i]
        if left is None or right is None:
            return "unknown"
        if api.compare(left, right) == "superset":
            return "local"
        return "tie" if left == right else "no_gain"

    p, z = contrast(0), contrast(1)
    status: Status
    if harm or (m == "0" and "1" in y[:3]):
        status = "STOP_HARM"
    elif "?" in y or "unknown" in (p, z):
        status = "UNKNOWN"
    elif p == z == "rescue":
        status = "QUALIFY_RESCUE"
    elif {p, z} <= {"local", "rescue"}:
        status = "QUALIFY_LOCAL"
    else:
        status = "FAST_ONLY"
    return Verdict(
        status=status, vs_p=p, vs_z=z, strict_rescue=status == "QUALIFY_RESCUE"
    )


ArmName = Literal["N", "P", "Z", "M"]
Encoder = Callable[[bytes], tuple[int, ...]]
ARMS = ("N", "P", "Z", "M")
# Frozen, non-actionable controls; exact token parity is checked, never padded
# after outcomes. A native tokenizer mismatch blocks this registration.
CONTROL = {
    "joint": b'{"condition":"archive_file_summary","relation":"catalog_entry","procedure":"describe_record_type","boundary":"record_type_only","reobserve":true}',
    "access": b'{"condition":"archive_file_type_summary","relation":"metadata","procedure":"describe_record_type","boundary":"record_type_only","reobserve":true}',
}
PROGRAM = b"Check the public obligations, geometry, support, collisions and access; reobserve after a change.\n"


class Budget(f.F1):
    calls: Nat
    tokens: Nat
    milliseconds: Nat


class Feasibility(f.F1):
    """Frozen CPU geometry for translated footprints with orientation-independent clearance.

    A cell is the precomputed closed region of first-object centers compatible
    with one remaining witness. Non-rectangular regions are unions of cells.
    This fixture cannot certify an arbitrary native room.
    """

    kind: Literal["synthetic-translation-v1"]
    frame: Hash
    obligation: Hash
    tolerance: Hash
    asset: str
    readers: tuple[Hash, Hash]
    cells: tuple[tuple[Hash, tuple[tuple[float, float, float, float], ...]], ...]

    def verify(self, obs: f.Observation) -> None:
        """Pin the entire witness universe before arm assignment."""
        check(
            self.pin == obs.witnesses.generator_sha
            and self.obligation == obs.pre.obligation_sha
            and self.frame == obs.pre.observation_sha
            and self.tolerance == obs.witnesses.tolerance_sha
            and f.unique(self.readers)
            and tuple(key for key, _ in self.cells) == obs.witnesses.members
            and all(
                x0 <= x1 and y0 <= y1
                for _, regions in self.cells
                for x0, y0, x1, y1 in regions
            ),
            "unbound witness geometry",
        )

    def compute(self, obs: f.Observation, out: f.Outcome) -> Slots:
        """Recompute from the measured center, independently of reported survivors."""
        self.verify(obs)
        p = out.pose
        if (
            not p
            or p.asset_id != self.asset
            or not self.cells
            or set(out.instances) != set(obs.instances) | {out.instance_id}
            or {r.reader for r in out.reads} != set(self.readers)
        ):
            return None
        return frozenset(
            key
            for key, areas in self.cells
            if any(x0 <= p.x <= x1 and y0 <= p.y <= y1 for x0, y0, x1, y1 in areas)
        )


class Registration(f.F1):
    """Pre-commit all four sends; neither outcomes nor a chosen arm are inputs."""

    version: Literal["scenersi.f1.v2"]
    source: api.Source
    observations: tuple[f.Observation, ...]
    budget: Budget
    bank: Hash
    offset: Nat
    original: bytes
    control: Hash
    encoder: Hash
    issued: Nat
    sent: tuple[Hash, Hash, Hash, Hash]
    fit: Feasibility | None = None


def inject(base: bytes, offset: int, arm: ArmName, payload: bytes) -> bytes:
    """Return a new byte stream; Z has no card or bank identity."""
    kind = api.parse_visible(payload)
    check(
        arm in ARMS
        and 0 <= offset <= len(base)
        and base
        and PROGRAM not in base
        and all(api.visible(k) not in base and CONTROL[k] not in base for k in CONTROL),
        "unsafe insertion",
    )
    addition = {
        "N": b"",
        "P": PROGRAM,
        "Z": PROGRAM + CONTROL[kind],
        "M": PROGRAM + payload,
    }[arm]
    return base[:offset] + addition + base[offset:]


def coverage(
    bank: f.Bank, source: api.Source, observations: tuple[f.Observation, ...]
) -> Literal["NO_OPPORTUNITY", "REDUNDANT", "FALLBACK", "HIT"]:
    """Keep the assigned denominator when there is no applicable nonredundant card."""
    obs = f.first(observations)
    if not obs:
        return "NO_OPPORTUNITY"
    if obs.program_equivalent:
        return "REDUNDANT"
    return "HIT" if bank.retrieve(source, obs) is not None else "FALLBACK"


def prepare(
    bank: f.Bank,
    source: api.Source,
    observations: tuple[f.Observation, ...],
    budget: Budget,
    original: bytes,
    offset: int,
    issued: int,
    encoder: Hash,
    encode: Encoder,
    fit: Feasibility | None = None,
) -> Registration | None:
    """Use only the first pre-action opportunity. No card means fallback to P."""
    obs = f.first(observations)
    if coverage(bank, source, observations) != "HIT":
        return None
    check(
        obs == observations[-1]
        and obs.pre.budget_sha == budget.pin
        and issued > bank.card.published_at_ns
        and source.purpose == "C",
        "calibration opportunity",
    )
    if fit:
        check(source.domain == "synthetic", "synthetic geometry only")
        fit.verify(obs)
    payload = bank.retrieve(source, obs)
    check(payload is not None, "lost registered card")
    z = CONTROL[obs.pre.kind]
    wires = tuple(inject(original, offset, k, payload) for k in ARMS)
    binding_v2.check_slots(
        lambda s: encode(s.encode()),
        (original[:offset] + PROGRAM).decode(),
        original[offset:].decode(),
        z,
        payload,
    )
    return Registration(
        version=f.VERSION,
        source=source,
        observations=observations,
        budget=budget,
        bank=bank.pin,
        offset=offset,
        original=original,
        control=digest(z),
        encoder=encoder,
        issued=issued,
        sent=tuple(map(digest, wires)),
        fit=fit,
    )


class Arm(f.F1):
    arm: ArmName
    job: Job | None
    start: Nat
    end: Nat
    pre: Hash
    cache: Hash
    session: Hash
    rng: Hash
    log: Hash
    sent: bytes | None
    trace: f.Trace | None
    cost: Budget
    missing: (
        Literal[
            "not_run", "no_action", "missing_receipt", "no_observation", "interrupted"
        ]
        | None
    )


class Calibration(f.F1):
    registration: Registration
    arms: tuple[Arm, Arm, Arm, Arm]
    completed: Nat


class Qualification(f.F1):
    version: Literal["scenersi.f1.v2"]
    donor: Hash
    bank: Hash
    calibration: Hash
    policy: Hash
    source: Hash
    immediate: str = Field(pattern=r"^[01?]{4}$")
    delivery: str = Field(pattern=r"^[01?]{4}$")
    protected: bool | None
    native: tuple[bool, bool, bool, bool]
    verdict: Verdict
    completed: Nat
    parameters: tuple[Literal["x", "y", "yaw"], ...]
    issues: tuple[str, ...]
    static_input: Hash
    static_comparison: str


def validate_arms(cal: Calibration, bank: f.Bank, encode: Encoder) -> None:
    """Resolve every send from the frozen slot, including session and cost isolation."""
    r = cal.registration
    check(
        prepare(
            bank,
            r.source,
            r.observations,
            r.budget,
            r.original,
            r.offset,
            r.issued,
            r.encoder,
            encode,
            r.fit,
        )
        == r,
        "registration drift",
    )
    check(tuple(a.arm for a in cal.arms) == ARMS, "arm order")
    for field in ("cache", "session", "rng", "log"):
        check(f.unique(tuple(getattr(a, field) for a in cal.arms)), "shared arm state")
    for field in ("job", "worker", "run"):
        check(
            f.unique(tuple(getattr(a.job, field) for a in cal.arms if a.job)),
            "shared job",
        )
    last = r.issued
    halted = False
    obs = r.observations[-1]
    for a, expected in zip(cal.arms, r.sent, strict=True):
        check(
            (not halted or a.missing == "not_run")
            and (a.job is not None or a.missing == "not_run")
            and (
                a.missing != "not_run"
                or (
                    a.job is None
                    and a.sent is None
                    and not any(a.cost.model_dump().values())
                )
            ),
            "dispatch after stop",
        )
        check(
            last <= a.start <= a.end <= cal.completed
            and all(
                cost <= limit
                for cost, limit in zip(
                    a.cost.model_dump().values(),
                    r.budget.model_dump().values(),
                    strict=True,
                )
            ),
            "arm chronology or cost",
        )
        last = a.end
        check(
            (a.sent is not None or a.trace is None)
            and (a.sent is None or digest(a.sent) == expected),
            "actual send mismatch",
        )
        check(
            (a.trace is None or a.trace.delivery is None) == (a.missing is not None),
            "missing reason",
        )
        halted = (
            halted
            or a.pre != obs.pin
            or bool(a.trace and (a.trace.observation != obs.pin or a.trace.harm(obs)))
        )


def _differences(a: f.Pose, b: f.Pose) -> set[str]:
    """Compare the executed defaults, without labelling an omitted argument."""
    result = {k for k in ("x", "y") if getattr(a, k) != getattr(b, k)}
    if not f.same_angle(a.yaw or 0.0, b.yaw or 0.0):
        result.add("yaw")
    return result


def _check_effects(
    cal: Calibration,
    obs: f.Observation,
    valid: list[bool],
    *,
    measured: tuple[PhaseRead, ...] = (),
) -> tuple[set[str], list[Slots]]:
    """One state has one answer per preregistered reader and witness plan."""
    seen = {}
    receipts = set()
    issues = set()
    slots = []
    fit = cal.registration.fit
    if measured:
        check(
            fit is None
            and cal.registration.source.domain == "synthetic"
            and all(valid)
            and tuple((r.arm, r.phase) for r in measured)
            == tuple((k, p) for k in ARMS for p in ("instant", "delivery")),
            "incomplete probe",
        )
    rows = iter(measured)
    for ok, arm in zip(valid, cal.arms, strict=True):
        t = arm.trace
        if not ok:
            slots.append(None)
            continue
        receipt = digest(
            json.dumps(
                f._read_json(t.receipts), sort_keys=True, separators=(",", ":")
            ).encode()
        )
        if receipt in receipts:
            issues.add("reused_receipt")
        receipts.add(receipt)
        for phase, out in (("instant", t.immediate), ("delivery", t.delivery)):
            observed = out.slots(obs)
            expected = (
                fit.compute(obs, out)
                if fit and not (phase == "delivery" and t.subsequent)
                else None
            )
            if measured:
                row = next(rows)
                check(
                    row.status == "MATCHED"
                    and row.recomputed is not None
                    and row.readers == tuple(r.survivors for r in out.reads),
                    "unconfirmed probe",
                )
                expected = frozenset(row.recomputed)
            if phase == "instant":
                slots.append(expected)
            if observed is None or expected is None or expected != observed:
                issues.add("witness_conflict")
            key = (
                out.state,
                obs.pre.obligation_sha,
                obs.pre.witnesses_sha,
                tuple(sorted(r.reader for r in out.reads)),
            )
            evidence = (observed, out.y, out.instance_id, out.pose)
            prior = seen.setdefault(key, evidence)
            if (
                prior[:3] != evidence[:3]
                or not prior[3].same_decision(out.pose)
                or prior[3].z != out.pose.z
                or not f.same_angle(prior[3].roll, out.pose.roll)
                or not f.same_angle(prior[3].pitch, out.pose.pitch)
            ):
                issues.add("state_conflict")
    return issues, slots


def qualify(cal: Calibration, bank: f.Bank, encode: Encoder) -> Qualification:
    """Rebuild Y and action differences; there are no caller-supplied win flags."""
    validate_arms(cal, bank, encode)
    return _adjudicate(cal, bank)


def _adjudicate(
    cal: Calibration, bank: f.Bank, *, measured_phases: tuple[PhaseRead, ...] = ()
) -> Qualification:
    """Common comparator. Only the isolated synthetic probe supplies reconstructed phases."""
    r = cal.registration
    obs = r.observations[-1]
    harm = False
    immediate = delivery = ""
    poses = []
    valid = []
    for a in cal.arms:
        t = a.trace
        harm |= bool(t and t.harm(obs))
        aligned = t is not None and a.pre == obs.pin == t.observation
        i = t.immediate if aligned else None
        d = t.delivery if aligned else None
        try:
            immediate_link = t.execution(obs, final=False) if aligned else None
            pair = t.execution(obs) if immediate_link else None
        except (ValueError, TypeError, KeyError):
            immediate_link = pair = None
        if pair and any(
            x.y == "1" and not all(v.retained is True for v in x.reads) for x in (i, d)
        ):
            pair = None
        immediate += i.y if immediate_link else "?"
        delivery += d.y if pair else "?"
        native = pair and t.origin == "designer" and t.dispatch == t.proposal
        poses.append(pair[0] if native else None)
        valid.append(bool(pair))
    issues, slots = _check_effects(cal, obs, valid, measured=measured_phases)
    m = poses[-1]
    diffs = []
    ties = []
    measured = cal.arms[-1].trace
    identifiable = True
    for arm, p in zip(cal.arms[1:3], poses[1:3], strict=True):
        diff = set()
        tied = False
        if m and p and m.asset_id == p.asset_id:
            a, b = arm.trace.immediate, measured.immediate
            if a.instance_id != b.instance_id or a.serializer != b.serializer:
                issues.add("unmatched_execution")
            else:
                requested = _differences(p, m)
                actual = _differences(a.pose, b.pose)
                tied = not actual
                if tied and (a.y != b.y or arm.trace.delivery.y != measured.delivery.y):
                    issues.add("effect_conflict")
                diff = requested & actual
                if (
                    len(requested) != 1
                    or actual != requested
                    or any(
                        getattr(p, k) is None or getattr(m, k) is None
                        for k in requested
                    )
                ):
                    identifiable = False
        ties.append(tied)
        diffs.append(diff)
    y = "".join(
        "?" if "?" in (i, d) else "1" if i == d == "1" else "0"
        for i, d in zip(immediate, delivery, strict=True)
    )
    if any(values[-1] == "0" and "1" in values[:3] for values in (immediate, delivery)):
        harm = True
    protected = False if harm else None if "?" in immediate + delivery else True
    verdict = classify(y, tuple(slots[1:]), tuple(bool(x) for x in diffs), harm=harm)
    if not harm and issues:
        verdict = Verdict(
            status="UNKNOWN", vs_p="unknown", vs_z="unknown", strict_rescue=False
        )
        protected = None
    elif verdict.status == "FAST_ONLY":
        verdict = verdict.model_copy(
            update={
                k: "tie"
                for k, equal in zip(("vs_p", "vs_z"), ties, strict=True)
                if equal
            }
        )
    fixed = inject(r.original, r.offset, "M", api.visible(obs.pre.kind))

    return Qualification(
        version=f.VERSION,
        donor=bank.card.event_sha,
        bank=bank.pin,
        calibration=cal.pin,
        policy=obs.pre.policy_sha,
        source=digest(r.source.encode()),
        immediate=immediate,
        delivery=delivery,
        verdict=verdict,
        completed=cal.completed,
        protected=protected,
        native=tuple(x is not None for x in poses),
        # A label needs both controls. Disjoint differences cannot identify a parameter.
        parameters=tuple(sorted(set.intersection(*diffs)))
        if identifiable and verdict.status.startswith("QUALIFY_")
        else (),
        issues=tuple(sorted(issues)),
        static_input=digest(fixed),
        static_comparison=api.compare_inputs(cal.arms[3].sent, fixed)
        if cal.arms[3].sent
        else "UNKNOWN",
    )


def paired_report(groups: Iterable[Qualification]) -> dict:
    """Pair each endpoint separately. Require one outcome per assigned family."""
    rows = tuple(groups)
    check(f.unique(tuple(q.source for q in rows)), "duplicate calibration family")
    return {
        name: {
            arm: transitions((getattr(q, name)[j], getattr(q, name)[3]) for q in rows)
            for j, arm in enumerate(ARMS[:3])
        }
        for name in ("immediate", "delivery")
    }


def transitions(pairs: Iterable[tuple[str, str]]) -> dict:
    """One pair per assigned family, including non-triggers and unknown outcomes."""
    counts = {k: 0 for k in ("00", "01", "10", "11", "unknown")}
    for a, b in pairs:
        check(a in ("0", "1", "?") and b in ("0", "1", "?"), "outcome")
        counts["unknown" if "?" in (a, b) else a + b] += 1
    n = sum(counts.values())
    u = counts["unknown"]
    delta = counts["01"] - counts["10"]
    pos = counts["11"] + counts["10"]
    neg = counts["01"] + counts["00"]
    return {
        "counts": counts,
        "total": n,
        "known": n - u,
        "correction": counts["01"] / neg if neg else None,
        "protection": counts["11"] / pos if pos else None,
        "damage": counts["10"] / pos if pos else None,
        "net": delta / (n - u) if n > u else None,
        "bounds": ((delta - u) / n, (delta + u) / n) if n else None,
    }


class Input(f.F1):
    """Sealed before a student is sampled. Contains no generated token."""

    request: Hash
    observation: Hash
    controller: Hash
    byte_offset: Nat
    token_offset: Nat
    expanded: Hash


class Transfer(f.F1):
    """A synthetic, independently pinned D -> BF16 card grant, without response data."""

    grant: bf.CardGrant
    lineage: Audit


class Trial(f.F1):
    """A sealed CPU-only proof. It cannot be cast to a native run permit."""

    version: Literal["scenersi.f1.v2"]
    purpose: Literal["synthetic"]
    roster: tuple[Assignment, Assignment, Assignment]
    window: f.Window
    review: f.Review
    bank: f.Bank
    calibration: Calibration
    qualification: Qualification
    observations: tuple[f.Observation, ...]
    inputs: tuple[Input, ...]
    collect_job: Job
    transfer: Transfer | None = None
    start: Nat
    expiry: Nat


def _transfer(
    plan: Trial, event: api.Event, q: Qualification, grant_pin: str | None
) -> None:
    """Keep Q8 lineage independent of BF16 execution identity and use permissions."""
    proof = plan.transfer
    donor = event.pre
    student = plan.calibration.registration.observations[-1].pre
    if proof is None:
        check(
            grant_pin is None
            and donor.policy_sha == q.policy
            and donor.template_sha == student.template_sha,
            "policy or class drift",
        )
        return
    g = proof.grant
    a = proof.lineage
    r = g.receiver
    source = plan.roster[0]
    check(
        g.pin() == grant_pin
        and g.review == plan.review.pin == plan.bank.review
        and g.donor_event == plan.bank.card.event_sha
        and g.donor_policy == donor.policy_sha
        and g.donor_tools == donor.tools_sha == r.tools == student.tools_sha
        and g.donor_sample == event.proposal_sha
        and g.card == plan.bank.card.visible_sha
        and g.calibration == plan.calibration.pin
        and g.fields == q.parameters
        and g.calibration_sample == digest(plan.calibration.arms[-1].trace.proposal)
        and r.policy == q.policy
        and r.template == student.template_sha
        and g.donor_sample != g.calibration_sample,
        "unapproved transfer",
    )
    check(
        a.assignments == (source.pin,)
        and a.fresh_geometry
        and a.public_roles_verified
        and a.protected_components
        and not set(a.protected_components + a.protected_shells).intersection(
            {
                source.task.component,
                source.task.shell,
                *(node.artifact for node in a.graph),
            }
        ),
        "donor source",
    )
    a.pure(
        {
            source.task.raw_row,
            source.task.shell,
            source.task.component,
            plan.window.parent_u,
            donor.policy_sha,
            event.proposal_sha,
        }
    )
    # This external graph schema can only certify Q8 ancestry. Equal-precision
    # synthetic trials follow the original fully matched route above.
    check(
        g.donor_precision == "Q8"
        and donor.template_sha == contract.TEMPLATE_SHA
        and donor.policy_sha != r.policy,
        "Q8 identity",
    )


def approve_v2(
    plan: Trial, external_pin: str, encode: Encoder, *, grant_pin: str | None = None
) -> Qualification:
    """Re-derive the entire D/C/R proof before each use, including reload."""
    check(type(plan) is Trial and plan.pin == external_pin, "unbound F1 plan")
    plan = Trial.decode(plan.encode())
    f.isolate(plan.roster, "R")
    d, c, r = (f.component(a, "synthetic") for a in plan.roster)
    cal = plan.calibration
    reg = cal.registration
    check(
        d == plan.window.source
        and c == reg.source
        and f.snapshot(plan.window, plan.review, plan.bank.review) == plan.bank,
        "donor or calibration drift",
    )
    q = qualify(cal, plan.bank, encode)
    event = f.extract(plan.window).event
    obs = reg.observations[-1]
    check(
        q == plan.qualification
        and q.verdict.status in ("QUALIFY_LOCAL", "QUALIFY_RESCUE")
        and q.protected is True
        and q.parameters
        and q.completed < plan.start < plan.expiry
        and len(plan.observations) == len(plan.inputs) == len(plan.roster[-1].decisions)
        and f.unique(tuple(x.request for x in plan.inputs))
        and len({x.controller for x in plan.inputs}) == 1,
        "no calibrated advantage",
    )
    check(
        event
        and event.pre.tools_sha == obs.pre.tools_sha
        and event.pre.kind == obs.pre.kind,
        "donor tool semantics",
    )
    _transfer(plan, event, q, grant_pin)
    for item in (o.pre for o in plan.observations):
        check(
            (item.policy_sha, item.tools_sha, item.template_sha, item.kind)
            == (q.policy, obs.pre.tools_sha, obs.pre.template_sha, obs.pre.kind),
            "policy or class drift",
        )
    for o, item in zip(plan.observations, plan.inputs, strict=True):
        check(
            o.pin == item.observation and plan.bank.retrieve(r, o) is not None,
            "unobservable R class",
        )
    # Keep reporting independent. Only a fully revalidated Trial can teach.
    from .c_members import check_native_choices

    check_native_choices(cal, q)
    return q


def assigned_report(
    assigned: tuple[api.Source, ...],
    groups: Iterable[Qualification],
    missing: dict[
        str, Literal["NO_OPPORTUNITY", "REDUNDANT", "FALLBACK", "NOT_RUN", "FAILED"]
    ],
) -> dict:
    """Left join calibration outcomes; never silently shrink the family denominator."""
    keys = tuple(digest(s.encode()) for s in assigned)
    check(
        all(s.purpose == "C" for s in assigned)
        and f.unique(keys)
        and f.unique(tuple(s.family_sha for s in assigned)),
        "assigned families",
    )
    rows = {}
    for q in groups:
        check(
            q.source in keys and q.source not in rows,
            "unassigned or duplicate calibration",
        )
        rows[q.source] = q
    check(
        set(missing) <= set(keys) - rows.keys()
        and all(
            v in ("NO_OPPORTUNITY", "REDUNDANT", "FALLBACK", "NOT_RUN", "FAILED")
            for v in missing.values()
        ),
        "missing classification",
    )

    def endpoints(name: str) -> list[str]:
        return [getattr(rows[key], name) if key in rows else "????" for key in keys]

    return {
        "outcomes": {
            key: rows[key].verdict.status
            if key in rows
            else missing.get(key, "NOT_RUN")
            for key in keys
        },
        **{
            name: {
                arm: transitions((v[i], v[3]) for v in endpoints(name))
                for i, arm in enumerate(ARMS[:3])
            }
            for name in ("immediate", "delivery")
        },
    }


def history_check(
    bank: f.Bank | None,
    source: api.Source,
    obs: f.Observation,
    original: bytes,
    offset: int,
    fixed: bytes | None,
) -> tuple[bytes, str]:
    """Compare complete historical and static sends independently of efficacy."""
    payload = bank.retrieve(source, obs) if bank is not None else None
    sent = inject(
        original,
        offset,
        "M" if payload is not None else "P",
        payload or api.visible(obs.pre.kind),
    )
    return sent, api.compare_inputs(sent, fixed)


# F2 is a read-only parallel analysis. Neither result type is a Trial or a grant.
Noise = Literal["natural", "perfect", "off"]
XYZ = tuple[float, float, float]


def _xyz(p: f.Pose) -> XYZ:
    return p.x, p.y, p.yaw or 0.0


def _attempt(p: f.Pose, profile: Noise) -> XYZ:
    """Replay only an upright, ground-origin ADD, before any fallback."""
    from pydrake.all import RigidTransform, RollPitchYaw

    from ....agent_utils.placement_noise import apply_placement_noise

    xy, angle = {"natural": (0.03, 1.0), "perfect": (0.001, 0.1), "off": (0.0, 0.0)}[
        profile
    ]
    base = RigidTransform(
        rpy=RollPitchYaw(0.0, 0.0, math.radians(p.yaw or 0.0)), p=[p.x, p.y, 0.0]
    )
    attempted = apply_placement_noise(base, xy, angle)
    x, y, _ = attempted.translation()
    return (
        float(x),
        float(y),
        math.degrees(RollPitchYaw(attempted.rotation()).yaw_angle()),
    )


def _candidate(
    proposals: tuple[f.Pose, ...], realized: tuple[f.Measured, ...]
) -> str | None:
    """A diagnostic field name only, never a teaching target or offset."""
    a, b = (_differences(u, proposals[-1]) for u in proposals[1:3])
    if len(a) != 1 or a != b:
        return None
    field = next(iter(a))
    if any(getattr(u, field) is None for u in proposals[1:]):
        return None
    return (
        field
        if all(a <= _differences(v, realized[-1]) for v in realized[1:3])
        else None
    )


class ReplayRow(f.F1):
    """NPZM matched survivors for either the actual observation or one common residual."""

    offset: XYZ | None
    sets: tuple[tuple[Hash, ...], ...] = Field(min_length=4, max_length=4)

    @property
    def differences(self) -> tuple[geometry.RetentionDelta, ...]:
        """Compute losses before considering a surplus over the two reminders."""
        matched = frozenset(self.sets[-1])
        rows = []
        for arm, items in zip(ARMS[:3], self.sets[:3], strict=True):
            prior = frozenset(items)
            lost, gained = (
                tuple(sorted(prior - matched)),
                tuple(sorted(matched - prior)),
            )
            loss = "none"
            if lost:
                loss = "last" if not matched else "exchange" if gained else "partial"
            rows.append(
                geometry.RetentionDelta(
                    control=arm,
                    relation=api.compare(matched, prior),
                    gained=gained,
                    lost=lost,
                    loss=loss,
                )
            )
        return tuple(rows)

    @property
    def strict(self) -> bool:
        n, p, z = self.differences
        return n.loss == "none" and p.relation == z.relation == "superset"


class ComparisonRow(f.F1):
    """Serialized pointwise audit. These rows cannot enter qualify or approve_v2."""

    offset: XYZ | None
    differences: tuple[
        geometry.RetentionDelta, geometry.RetentionDelta, geometry.RetentionDelta
    ]


class TranslationAudit(f.F1):
    """Numeric control only. No orientation-dependent clearance is inferred here."""

    official: Qualification
    status: Literal[
        "STOP_HARM",
        "UNKNOWN",
        "NO_GAIN",
        "JOINT_OR_IMPLICIT",
        "TRADEOFF",
        "UNSTABLE",
        "STABLE_LOCAL",
    ]
    rows: tuple[ReplayRow, ...] = Field(max_length=5)
    comparisons: tuple[ComparisonRow, ...] = ()
    candidate: Literal["x", "y", "yaw"] | None
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"


def translation_audit(
    cal: Calibration, bank: f.Bank, encode: Encoder, profile: Noise
) -> TranslationAudit:
    """Repeat the PI's translated-cell control on *synthetic* evidence only."""
    r = cal.registration
    check(
        r.source.domain == "synthetic" and r.fit is not None, "translation fixture only"
    )
    obs = r.observations[-1]
    q = qualify(cal, bank, encode)
    rows = []
    actual = None

    def result(status: str, field: str | None = None) -> TranslationAudit:
        return TranslationAudit(
            official=q,
            status=status,
            rows=tuple(rows),
            candidate=field,
            comparisons=tuple(
                ComparisonRow(offset=r.offset, differences=r.differences)
                for r in (actual, *rows)
                if r is not None
            ),
        )

    if q.verdict.status == "STOP_HARM":
        return result("STOP_HARM")
    if (
        q.issues
        or q.protected is not True
        or not all(q.native)
        or q.immediate != "1111"
        or q.delivery != "1111"
    ):
        return result("UNKNOWN")
    proposals = []
    measured = []
    offsets = []
    for arm in cal.arms:
        t = arm.trace
        p = t.action(obs)[0]
        v = t.immediate.pose
        if (
            t.subsequent
            or v.z
            or v.roll
            or v.pitch
            or t.immediate.serializer != "native"
            or _attempt(p, profile) != _xyz(v)
        ):
            return result("UNKNOWN")
        proposals.append(p)
        measured.append(v)
        offsets.append(
            (v.x - p.x, v.y - p.y, math.remainder(v.yaw - (p.yaw or 0.0), 360.0))
        )
    actual = ReplayRow(
        offset=None,
        sets=tuple(tuple(sorted(arm.trace.immediate.slots(obs))) for arm in cal.arms),
    )
    field = _candidate(tuple(proposals), tuple(measured))
    for residual in dict.fromkeys(((0.0, 0.0, 0.0), *offsets)):
        surviving = []
        for arm, p, v, own in zip(cal.arms, proposals, measured, offsets, strict=True):
            pose = (
                v
                if residual == own
                else v.model_copy(
                    update={
                        k: z + d
                        for k, z, d in zip(
                            ("x", "y", "yaw"), _xyz(p), residual, strict=True
                        )
                    }
                )
            )
            slots = r.fit.compute(
                obs, arm.trace.immediate.model_copy(update={"pose": pose})
            )
            check(slots is not None, "missing geometric evidence")
            surviving.append(tuple(sorted(slots)))
        rows.append(ReplayRow(offset=residual, sets=tuple(surviving)))
    if q.verdict.vs_p != "local" or q.verdict.vs_z != "local":
        return result("NO_GAIN")
    if not actual.strict:
        return result("TRADEOFF")
    if not field:
        return result("JOINT_OR_IMPLICIT")
    if not all(row.strict for row in rows):
        return result("UNSTABLE")
    return result("STABLE_LOCAL", field)


class GeometryRecord(f.F1):
    """Signed with the C archive, separately from the preregistered layout."""

    arm: ArmName
    receipt: Hash
    attempted: XYZ
    motion: Literal[
        "xy_yaw", "fallback_opening", "fallback_bounds", "unknown", "controller"
    ]
    immediate: f.Snapshot
    delivery: f.Snapshot


class SceneFrame(f.F1):
    """Bound by Layout.frame_sha before any proposal. Only floor and wall are structural."""

    coordinates: Hash
    boundary: Hash
    room: tuple[float, float]
    axes: Literal["xy-center-z-up"]
    lengths: Literal["m"]
    yaw: Literal["ccw-degrees"]
    shell: tuple[f.Instance, ...]

    def verify(self, layout: geometry.Layout, obs: f.Observation) -> None:
        """Bind the exact room and its shell to the preregistered witness inventory."""
        check(
            self.pin == layout.frame_sha
            and self.room == layout.room
            and obs.pre.context
            and obs.pre.context.applicability
            and self.boundary == obs.pre.context.applicability.boundary_sha,
            "foreign coordinate frame or boundary",
        )
        keys = tuple(x.identity for x in self.shell)
        check(
            keys == tuple(sorted(set(keys)))
            and all(x.asset in ("wall", "floor") and x.scale == 1.0 for x in self.shell)
            and not set(keys).intersection(b.key for b in layout.fixed),
            "invalid shell inventory",
        )


class PhaseRead(f.F1):
    """Actual values and both blinded results indexed by arm and phase."""

    arm: ArmName
    phase: Literal["instant", "delivery"]
    snapshot: Hash
    recomputed: tuple[Hash, ...] | None
    readers: tuple[tuple[Hash, ...] | None, tuple[Hash, ...] | None]
    status: Literal[
        "MATCHED",
        "STOP_HARM",
        "MISSING_READ",
        "WITNESS_CONFLICT",
        "UNSUPPORTED_GEOMETRY",
    ]


class RangeAudit(f.F1):
    """Continuous geometry is independent of field attribution and formal scoring."""

    bounds: geometry.ResidualBox | None
    strict: bool | None
    radius_m: float | None
    roundoff_m: float | None
    margins: tuple[geometry.ArmMargin, ...]
    issues: tuple[str, ...]


class SceneComparison(f.F1):
    """A separate diagnostic with full per-option margins. Never grants a label."""

    official: Qualification
    diagnostic: geometry.Diagnostic | None
    range_audit: RangeAudit | None = None
    status: str
    phases: tuple[PhaseRead, ...] = ()
    comparisons: tuple[ComparisonRow, ...] = ()
    candidate: Literal["x", "y", "yaw"] | None = None
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"


class UnsupportedGeometry(ValueError):
    """An unmodelled footprint is not evidence of disagreement between readers."""


def _project(
    snapshot: f.Snapshot,
    layout: geometry.Layout,
    subject: str | None,
    binding: SceneFrame | None = None,
) -> geometry.Group:
    """Reject unregistered geometry, unsupported tilts, scale or unexplained changes."""
    from control.d_provider import poses

    table = poses(snapshot.encode())
    fixed = {item.key: item for item in layout.fixed}
    structure = {x.identity: x for x in binding.shell} if binding else {}
    check(
        all(
            x.asset not in ("floor", "wall")
            for x in (*layout.fixed, layout.target, *layout.required)
        ),
        "unregistered structure",
    )
    expected = set(fixed) | set(structure)
    if subject is not None:
        check(subject not in expected, "existing subject")
        expected.add(subject)
    check(snapshot.ids == tuple(sorted(expected)), "incomplete footprint inventory")
    boxes = []
    for item in snapshot.objects:
        if item.identity in structure:
            check(item == structure[item.identity], "changed shell")
            continue
        pose = table[item.identity]
        target = item.identity == subject
        part = layout.target if target else fixed[item.identity]
        check(item.asset == part.asset, "foreign geometry")
        if (
            item.scale != 1.0
            or pose.z
            or math.remainder(pose.roll, 360.0)
            or math.remainder(pose.pitch, 360.0)
        ):
            raise UnsupportedGeometry("unsupported scale, support or tilt")
        box = geometry.Box(
            key=item.identity,
            asset=item.asset,
            size=part.size,
            pose=_xyz(pose),
            z=pose.z,
            roll=pose.roll,
            pitch=pose.pitch,
        )
        check(target or box == part, "changed fixed object")
        boxes.append(box)
    return tuple(boxes)


def _paired_frame(
    layout: geometry.Layout,
    snap: f.Snapshot,
    out: f.Outcome,
    readers: tuple[str, str],
    binding: SceneFrame | None = None,
) -> tuple[geometry.Snapshot, geometry.Guards]:
    ident = out.instance_id
    check(
        ident
        and (snap.version, snap.state, snap.ids)
        == (out.version, out.state, out.instances)
        and {a.reader for a in out.reads} == set(readers)
        and f.unique(readers)
        and out.serializer == "native"
        and out.y == "1"
        and all(a.retained is True for a in out.reads),
        "unconfirmed phase",
    )
    frame = geometry.Snapshot(
        layout_sha=layout.pin,
        state_sha=out.state,
        subject_id=ident,
        instances=_project(snap, layout, ident, binding),
    )
    placed = next(b for b in frame.instances if b.key == ident)
    p = out.pose
    check(
        p.asset_id == placed.asset
        and _xyz(p) == placed.pose
        and (p.z, p.roll, p.pitch) == (placed.z, placed.roll, placed.pitch),
        "pose mismatch",
    )
    guard = geometry.Guards(**out.reads[0].guards.model_dump(), target_retained=True)
    return frame, guard


def read_actual_geometry(
    layout: geometry.Layout,
    frame: geometry.Snapshot,
    out: f.Outcome,
    arm: ArmName,
    phase: Literal["instant", "delivery"],
    snapshot: Hash,
    *,
    additions: geometry.Group = (),
) -> PhaseRead:
    """Independently recompute all options. A missing set is not an empty set."""
    reading = geometry.read_geometry(layout, frame, additions=additions)
    actual = reading.slots
    first, second = (r.survivors for r in out.reads)
    if not reading.safe:
        status = "STOP_HARM"
    elif actual is None:
        status = "UNSUPPORTED_GEOMETRY"
    elif first is None or second is None:
        status = "MISSING_READ"
    elif actual != set(first) or actual != set(second):
        status = "WITNESS_CONFLICT"
    else:
        status = "MATCHED"
    return PhaseRead(
        arm=arm,
        phase=phase,
        snapshot=snapshot,
        recomputed=None if actual is None else tuple(sorted(actual)),
        readers=(first, second),
        status=status,
    )


def compare_geometry(
    cal: Calibration,
    bank: f.Bank,
    encode: Encoder,
    *,
    layout: geometry.Layout,
    pre: f.Snapshot,
    records: tuple[GeometryRecord, ...],
    readers: tuple[Hash, Hash],
    profile: Noise,
    binding: SceneFrame | None = None,
    bounds: geometry.ResidualBox | None = None,
) -> SceneComparison:
    """The unsigned public rehearsal accepts synthetic inputs only."""
    check(
        cal.registration.source.domain == bank.card.source.domain == "synthetic",
        "signed C archive required",
    )
    return _compare_geometry(
        cal,
        bank,
        encode,
        layout=layout,
        pre=pre,
        records=records,
        readers=readers,
        profile=profile,
        binding=binding,
        bounds=bounds,
    )


def _compare_geometry(
    cal: Calibration,
    bank: f.Bank,
    encode: Encoder,
    *,
    layout: geometry.Layout,
    pre: f.Snapshot,
    records: tuple[GeometryRecord, ...],
    readers: tuple[Hash, Hash],
    profile: Noise,
    binding: SceneFrame | None,
    bounds: geometry.ResidualBox | None,
) -> SceneComparison:
    """Join the four receipts to public geometry. The official missing-fit veto stays intact."""
    q = qualify(cal, bank, encode)
    phases = []

    def stop(reason: str) -> SceneComparison:
        return SceneComparison(
            official=q, status=reason, diagnostic=None, phases=tuple(phases)
        )

    if q.verdict.status == "STOP_HARM":
        return stop("STOP_HARM")
    reg = cal.registration
    obs = reg.observations[-1]
    check(
        reg.fit is None
        and obs.geometry == pre.pin
        and obs.pre.obligation_sha == layout.obligation_sha
        and obs.witnesses == layout.witnesses
        and len(obs.witnesses.members) >= 2
        and layout.pre_sha == obs.pre.observation_sha == pre.state
        and pre.version == obs.current
        and pre.ids == obs.instances
        and tuple(x.arm for x in records) == ARMS,
        "unbound pre-state or roster",
    )
    if binding is not None:
        binding.verify(layout, obs)
    elif reg.source.domain != "synthetic":
        return stop("UNSUPPORTED_GEOMETRY")
    try:
        _project(pre, layout, None, binding)
    except UnsupportedGeometry:
        return stop("UNSUPPORTED_GEOMETRY")
    # The official comparator deliberately has no native reader. Recompute its
    # missing evidence independently below; no override is passed to qualify().
    if q.immediate != "1111" or q.delivery != "1111" or not all(q.native):
        return stop("UNKNOWN")
    runs = []
    proposals = []
    measured = []
    for arm, record in zip(cal.arms, records, strict=True):
        t = arm.trace
        p, ident, _, _ = t.action(obs)
        if t.subsequent and (
            any(w.affected for w in t.subsequent)
            or t.subsequent[0].before != record.immediate
            or t.subsequent[-1].after != record.delivery
        ):
            return stop("UNSUPPORTED_WRITES")
        check(
            (t.subsequent or record.immediate == record.delivery)
            and ident == t.delivery.instance_id
            and p.asset_id == layout.target.asset
            and digest(t.receipts) == record.receipt
            and pre.changes(record.immediate) == (ident,),
            "foreign event or receipt",
        )
        try:
            now, guard = _paired_frame(
                layout, record.immediate, t.immediate, readers, binding
            )
            final, last = _paired_frame(
                layout, record.delivery, t.delivery, readers, binding
            )
        except UnsupportedGeometry:
            return stop("UNSUPPORTED_GEOMETRY")
        for phase, frame, out, snap in (
            ("instant", now, t.immediate, record.immediate),
            ("delivery", final, t.delivery, record.delivery),
        ):
            read = read_actual_geometry(layout, frame, out, arm.arm, phase, snap.pin)
            phases.append(read)
            if read.status == "STOP_HARM":
                return stop(read.status)
        if _attempt(p, profile) != record.attempted:
            return stop("UNVERIFIED_MOTION")
        proposals.append(p)
        measured.append(t.immediate.pose)
        runs.append(
            geometry.Execution(
                arm=arm.arm,
                receipt_sha=record.receipt,
                proposal=_xyz(p),
                yaw_explicit=p.yaw is not None,
                attempted=record.attempted,
                motion=record.motion,
                immediate=now,
                delivery=final,
                now=guard,
                final=last,
            )
        )
    for phase_read in phases:
        if phase_read.status != "MATCHED":
            return stop(phase_read.status)
    # A missing survivor at just one phase may also produce a legacy state
    # conflict. Explain that first, while keeping every unrelated veto in force.
    if set(q.issues) - {"witness_conflict"}:
        return stop("UNKNOWN")
    # Never estimate a range from these observations. A failed range proof
    # is distinct from a measured collision or an identified teaching field.
    envelope = geometry.check_envelope(layout, tuple(runs), bounds)
    diag = envelope.point
    field = _candidate(tuple(proposals), tuple(measured))
    stable = diag.status == "STABLE_LOCAL"
    check(not stable or field is not None, "ambiguous field")
    return SceneComparison(
        official=q,
        diagnostic=diag,
        range_audit=RangeAudit(
            bounds=envelope.bounds,
            strict=envelope.strict,
            radius_m=envelope.rho_m,
            roundoff_m=envelope.roundoff_m,
            margins=envelope.margins,
            issues=envelope.issues,
        ),
        phases=tuple(phases),
        comparisons=tuple(
            ComparisonRow(offset=row.residual, differences=row.differences)
            for row in (diag.observed, *diag.trials)
        ),
        status=diag.status,
        candidate=field if stable else None,
    )


class CPlan(f.F1):
    """Pre-action signed scope. Sole purpose is a read-only comparison, never sampling."""

    order: Literal["SR-20261217-BF16-F2"]
    purpose: Literal["C-readonly-Q8-to-BF16"]
    roster: tuple[Assignment, Assignment]
    audit: Hash
    window: Hash
    review: Hash
    bank: Hash
    registration: Hash
    layout: Hash
    readers: tuple[Hash, Hash]
    receiver: bf.Receiver
    jobs: tuple[Job, Job, Job, Job]
    noise: Literal["natural", "perfect"]
    signed_ns: Nat
    expiry_ns: Nat


class BoundedCPlan(CPlan):
    """An optional residual range signed with the plan, never the post-action archive."""

    bounds: geometry.ResidualBox


class CapturedCPlan(BoundedCPlan):
    """Preregistered BF16 C. Each pin refers to an independently regenerated input."""

    protocol: Literal["C-captured-v1"]
    q8_tools: Hash
    scope: Hash
    basis: Hash
    text_scope: Hash
    expansion: Hash


class CArchive(f.F1):
    """Independently sealed post-action inputs. No success flags or field labels."""

    audit: Audit
    window: f.Window
    review: f.Review
    calibration: Calibration
    layout: geometry.Layout
    pre: f.Snapshot
    records: tuple[GeometryRecord, GeometryRecord, GeometryRecord, GeometryRecord]


class FramedCArchive(CArchive):
    """The signed layout precommits this descriptor. Legacy archives stay readable."""

    binding: SceneFrame


class CapturedCArchive(FramedCArchive):
    """No phase tables or awards. Read original bytes after authenticating both signatures."""

    prefix: bytes
    range_basis: bytes
    materials: tuple[bytes, bytes, bytes, bytes]


class CSeal(f.F1):
    """Separate signatures prevent a calibration result from serving as registration."""

    plan: Hash
    evidence: Hash
    seal_ns: Nat
    before_hex: str = Field(pattern=r"^[0-9a-f]{128}$")
    after_hex: str = Field(pattern=r"^[0-9a-f]{128}$")

    def verify(self, key: bytes) -> None:
        """Only the independently mounted PI key is trusted by review_c."""
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        pk = Ed25519PublicKey.from_public_bytes(key)
        prefix = f"SR-20261217-BF16-F2/C-readonly-Q8-to-BF16/{self.plan}"
        try:
            pk.verify(bytes.fromhex(self.before_hex), prefix.encode())
            pk.verify(
                bytes.fromhex(self.after_hex),
                f"{prefix}/{self.evidence}/{self.seal_ns}".encode(),
            )
        except InvalidSignature as ex:
            raise ValueError("untrusted C evidence") from ex


def review_c(tree: Path, encode: Encoder) -> SceneComparison:
    """Read a signed C archive on the PI-mounted release only. Never run an arm."""
    import os

    from .entry_v2 import _pinned
    from .sources import NAMESPACE

    check(
        tree == tree.resolve()
        and tree == Path.cwd()
        and str(tree) == os.environ.get("RELEASE_TREE"),
        "foreign C root",
    )
    key = tree.parent / "pi_f2_ed25519.pub"
    seal_path = tree / "control/C_SEAL.json"
    seal = CSeal.decode(_pinned(seal_path, os.environ["PI_C_SEAL_SHA"]))
    seal.verify(_pinned(key, os.environ["PI_C_KEY_SHA"]))
    plan_bytes = _pinned(tree / "control/C_PLAN.json", seal.plan)
    keys = f._read_json(plan_bytes)
    plan_type = (
        CapturedCPlan
        if "protocol" in keys
        else BoundedCPlan
        if "bounds" in keys
        else CPlan
    )
    plan = plan_type.decode(plan_bytes)
    bounds = plan.bounds if isinstance(plan, BoundedCPlan) else None
    check(bounds is None or bounds.layout_sha == plan.layout, "foreign residual range")
    now = time.time_ns()
    check(plan.signed_ns < seal.seal_ns <= now < plan.expiry_ns, "expired C evidence")
    blob = _pinned(tree / "private/C_ARCHIVE.json", seal.evidence)
    if isinstance(plan, CapturedCPlan):
        archive = CapturedCArchive.decode(blob)
    else:
        archive = (
            FramedCArchive if "binding" in f._read_json(blob) else CArchive
        ).decode(blob)
    d, c = plan.roster
    cal = archive.calibration
    reg = cal.registration
    w = archive.window
    check(
        w.source == f.component(d, "open")
        and reg.source == f.component(c, "open")
        and d.task.namespace == c.task.namespace == NAMESPACE
        and (d.task.case, c.task.case) == ("108", "105")
        and w.pin == plan.window
        and archive.review.pin == plan.review
        and archive.audit.pin == plan.audit
        and reg.pin == plan.registration
        and reg.fit is None
        and archive.layout.pin == plan.layout
        and f.unique(plan.readers)
        and tuple(a.job for a in cal.arms) == plan.jobs
        and archive.review.published < reg.issued <= plan.signed_ns < cal.arms[0].start
        and cal.completed < seal.seal_ns,
        "unapproved C scope",
    )
    bank = f.snapshot(w, archive.review, plan.review)
    check(bank.pin == plan.bank == reg.bank, "foreign C card")
    # The original graph certifies the donor only. BF16 identity is signed
    # separately via Receiver. Never relabel BF16 data as Q8 ancestry.
    prompts = f.intake(
        tree,
        archive.audit,
        plan.audit,
        plan.roster,
        "C",
        parent_u=w.parent_u,
        bank=plan.bank,
        card=bank.card.event_sha,
    )
    event = f.extract(w).event
    donor = event.pre
    check(reg.observations, "missing C observations")
    target = reg.observations[-1].pre
    rx = plan.receiver
    archive.audit.pure(
        {d.task.raw_row, d.task.component, donor.policy_sha, event.proposal_sha}
    )
    check(
        donor.prompt_sha == digest(prompts[d.pin].encode())
        and target.prompt_sha == digest(prompts[c.pin].encode())
        and donor.template_sha == contract.TEMPLATE_SHA
        and donor.policy_sha != rx.policy == target.policy_sha
        and rx.tools == target.tools_sha
        and donor.tools_sha
        == (plan.q8_tools if isinstance(plan, CapturedCPlan) else rx.tools)
        and rx.template == target.template_sha
        and target.context
        and api.matches(bank.card.applicability, target.context.applicability)
        and all(
            a.trace and digest(a.trace.proposal) != event.proposal_sha for a in cal.arms
        ),
        "donor or receiver drift",
    )
    if isinstance(plan, CapturedCPlan):
        from . import calibration_probe as probe

        return probe._review_authenticated(
            plan, archive, bank, Path(os.environ["C_PROCESSOR_ROOT"])
        )
    return _compare_geometry(
        cal,
        bank,
        encode,
        layout=archive.layout,
        pre=archive.pre,
        records=archive.records,
        readers=plan.readers,
        profile=plan.noise,
        bounds=bounds,
        binding=archive.binding if isinstance(archive, FramedCArchive) else None,
    )


def opportunity_report(
    window: f.Window | None,
    *,
    bank: f.Bank | None = None,
    calibration: Calibration | None = None,
    encode: Encoder | None = None,
    score: tuple[Trial, Evidence] | None = None,
) -> dict:
    """Single assigned opportunity. Never count missing stages or diagnostics as wins."""
    stages = (
        "opportunity",
        "receipt",
        "safe_pair",
        "matched",
        "advantage",
        "field",
        "score",
        "update",
        "retained",
    )
    values = []
    if window is not None:
        locked = f.first(window.observations)
        extraction = f.extract(window)
        values.append(("PASS" if locked else "NO_OPPORTUNITY", window.pin))
        if locked:
            t = window.traces[locked.pre.opportunity]
            identified = (
                t.origin == "designer"
                and t.dispatch == t.proposal
                and t.execution(locked, final=False)
            )
            values.append(("PASS" if identified else "UNATTRIBUTED", t.pin))
            values.append(
                ("PASS" if extraction.event else extraction.status, extraction.pin)
            )
        if calibration is not None:
            check(
                extraction.event
                and bank
                and encode
                and bank.card.event_sha == digest(extraction.event.encode()),
                "foreign funnel",
            )
            reg = calibration.registration
            match = coverage(bank, reg.source, reg.observations)
            values.append(("PASS" if match == "HIT" else match, reg.pin))
            if match == "HIT":
                q = qualify(calibration, bank, encode)
                eligible = (
                    q.verdict.status.startswith("QUALIFY_")
                    and all(q.native)
                    and q.protected is True
                )
                reason = q.verdict.status
                if eligible:
                    reason = "PASS"
                elif q.issues and reason == "UNKNOWN":
                    reason = "UNKNOWN/" + ",".join(q.issues)
                elif reason.startswith("QUALIFY_"):
                    reason = "NON_NATIVE"
                values.append((reason, calibration.pin))
                values.append(
                    ("PASS" if q.parameters else "NO_IDENTIFIABLE_FIELD", q.pin)
                )
                if score is not None:
                    plan, proof = score
                    ticket = proof.ticket
                    check(
                        window.source.domain == "synthetic"
                        and q.parameters
                        and eligible
                        and ticket.trial == plan.pin
                        and plan.window == window
                        and plan.bank == bank
                        and plan.calibration == calibration
                        and ticket.policy.pin == q.policy
                        and approve_v2(
                            plan, ticket.trial, encode, grant_pin=ticket.grant
                        )
                        == q,
                        "no approved scoring evidence",
                    )
                    active = (
                        bool(proof.weights)
                        and proof.loss is not None
                        and math.isfinite(proof.loss)
                    )
                    values.append(
                        ("PASS" if active else "NO_VALID_SEGMENT", proof.score_pin)
                    )
    if score is not None:
        check(len(values) == 7, "unbound score")
    if calibration is not None:
        check(window is not None, "missing D window")
    rows = []
    passed = None if window is None else 1
    failure = None
    for i, name in enumerate(stages):
        if i < len(values) and passed == 1:
            reason, pin = values[i]
            n = int(reason == "PASS")
            if not n:
                failure = reason
        else:
            reason, pin, n = "NOT_RUN", None, None
        rows.append(
            {
                "stage": name,
                "numerator": n,
                "denominator": passed,
                "reason": reason,
                "sha256": pin,
            }
        )
        passed = n
    return {
        "domain": window.source.domain if window else None,
        "first_failure": failure,
        "rows": rows,
    }
