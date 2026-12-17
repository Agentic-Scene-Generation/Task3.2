"""F1 four-way calibration. No V1 grant or verdict is accepted as evidence."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Literal

from pydantic import Field

from ...memory import experience_v2 as api
from ...qwen4 import bf16_runtime as bf
from ...qwen4 import binding_v2, contract
from . import fast_v2 as f
from .schema import Assignment, Hash, Job, Nat, check, digest
from .sources import Audit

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
    cal: Calibration, obs: f.Observation, valid: list[bool]
) -> tuple[set[str], list[Slots]]:
    """One state has one answer per preregistered reader and witness plan."""
    seen = {}
    receipts = set()
    issues = set()
    slots = []
    fit = cal.registration.fit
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
    issues, slots = _check_effects(cal, obs, valid)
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
