"""Synthetic, non-issuing C qualification rehearsal. No job, data or update entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from . import calibration_v2 as c
from . import fast_v2 as f
from .schema import Hash, Job, check, digest

g = c.geometry


def _program() -> str:
    """Bind the executing geometry, frame decoder, motion and comparator source files."""
    from control import d_provider

    from ....agent_utils import placement_noise

    files = (
        __file__,
        c.__file__,
        f.__file__,
        g.__file__,
        c.api.__file__,
        d_provider.__file__,
        placement_noise.__file__,
    )
    return digest(b"".join(digest(Path(p).read_bytes()).encode() for p in files))


class ProbePlan(f.F1):
    """Freeze only inputs known before any proposal. No acceptance flags or outcomes."""

    purpose: Literal["synthetic-C-readonly"] = "synthetic-C-readonly"
    registration: Hash
    bank: Hash
    jobs: tuple[Job, Job, Job, Job]
    layout: g.Layout
    binding: c.SceneFrame
    pre: f.Snapshot
    readers: tuple[Hash, Hash]
    profile: c.Noise
    bounds: g.ResidualBox
    program: Hash


class Result(f.F1):
    """Diagnostic report, deliberately incompatible with authorization or training inputs."""

    plan: Hash | None
    calibration: Hash
    legacy_status: c.Status
    status: str
    phases: tuple[c.PhaseRead, ...] = ()
    contrast: c.Verdict | None = None
    envelope: c.RangeAudit | None = None
    consumed: tuple[Hash, ...] = ()
    test_field: Literal["x", "y", "yaw"] | None = None
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"


def freeze(
    reg: c.Registration,
    bank: f.Bank,
    *,
    jobs: tuple[Job, ...],
    layout: g.Layout,
    binding: c.SceneFrame,
    pre: f.Snapshot,
    readers: tuple[Hash, Hash],
    profile: c.Noise,
    bounds: g.ResidualBox,
) -> ProbePlan:
    """Call before creating arms and retain the returned pin independently."""
    obs = reg.observations[-1]
    check(
        reg.source.domain == bank.card.source.domain == "synthetic"
        and reg.fit is None
        and reg.bank == bank.pin
        and reg.source.purpose == "C",
        "synthetic registration required",
    )
    check(
        layout.witnesses == obs.witnesses
        and len(obs.witnesses.members) >= 2
        and layout.obligation_sha == obs.pre.obligation_sha
        and pre.pin == obs.geometry
        and pre.ids == obs.instances
        and pre.version == obs.current
        and pre.state == layout.pre_sha == obs.pre.observation_sha
        and f.unique(readers)
        and bounds.layout_sha == layout.pin
        and bounds.pivot == "footprint_center",
        "unbound scope",
    )
    binding.verify(layout, obs)
    c._project(pre, layout, None, binding)
    # A change of object labels alone must not generate another physical option.
    groups = {
        tuple(sorted((b.asset, b.size, b.pose[:2], b.pose[2] % 360) for b in group))
        for group in layout.candidates
    }
    check(
        len(groups) == len(layout.candidates) == len(obs.witnesses.members),
        "duplicate options",
    )
    check(
        all(
            f.unique(tuple(getattr(j, k) for j in jobs))
            for k in ("job", "run", "worker")
        ),
        "shared jobs",
    )
    return ProbePlan(
        registration=reg.pin,
        bank=bank.pin,
        jobs=jobs,
        layout=layout,
        binding=binding,
        pre=pre,
        readers=readers,
        profile=profile,
        bounds=bounds,
        program=_program(),
    )


def _additions(
    plan: ProbePlan, trace: f.Trace, record: c.GeometryRecord
) -> tuple[g.Group, Hash]:
    """Prove a complete surviving arrangement was actually placed, with no substitutions."""
    from control.d_provider import poses

    writes = trace.subsequent
    check(
        writes
        and writes[0].before == record.immediate
        and writes[-1].after == record.delivery,
        "write endpoints",
    )
    for w in writes:
        check(
            set(w.affected) == set(w.after.ids) - set(w.before.ids)
            and (not w.affected or w.before.state != w.after.state),
            "nonadditive write",
        )
    before, end = record.immediate, record.delivery
    added = [x for x in end.objects if x.identity not in before.ids]
    check(
        before.state != end.state and len(added) == len(plan.layout.required),
        "incomplete consumption",
    )
    actual = poses(end.encode())
    check(
        all(
            x.scale == 1
            and not any(
                (
                    actual[x.identity].z,
                    actual[x.identity].pitch,
                    actual[x.identity].roll,
                )
            )
            for x in added
        ),
        "unsupported addition",
    )

    def key(asset: str, xyz: c.XYZ) -> tuple:
        return (asset, xyz[0], xyz[1], xyz[2] % 360.0)

    table = {key(x.asset, c._xyz(actual[x.identity])): x.identity for x in added}
    check(len(table) == len(added), "duplicate additions")
    matches = [
        group
        for group in plan.layout.candidates
        if {key(b.asset, b.pose) for b in group} == set(table)
    ]
    check(len(matches) == 1, "unbound additions")
    group = matches[0]
    return tuple(
        b.model_copy(update={"key": table[key(b.asset, b.pose)]}) for b in group
    ), g._key(group)


def _consumption(
    plan: ProbePlan, cal: c.Calibration, records: tuple[c.GeometryRecord, ...]
) -> tuple:
    """A later legal use explains disappearing space. It never licenses a teaching field."""
    phases = []
    consumed = []
    obs = cal.registration.observations[-1]
    for arm, r in zip(cal.arms, records, strict=True):
        t = arm.trace
        proposal, ident, _, _ = t.action(obs)
        check(
            plan.pre.changes(r.immediate) == (ident,)
            and r.receipt == digest(t.receipts)
            and r.motion == "xy_yaw"
            and proposal.asset_id == plan.layout.target.asset
            and r.attempted == c._attempt(proposal, plan.profile)
            and g.same_pose(r.attempted, c._xyz(t.immediate.pose)),
            "unbound event",
        )
        now, _ = c._paired_frame(
            plan.layout, r.immediate, t.immediate, plan.readers, plan.binding
        )
        i = c.read_actual_geometry(
            plan.layout, now, t.immediate, arm.arm, "instant", r.immediate.pin
        )
        phases.append(i)
        if i.status != "MATCHED":
            return i.status, phases, ()
        extra = ()
        member = None
        if any(w.affected for w in t.subsequent):
            extra, member = _additions(plan, t, r)
            out = t.delivery
            check(
                out.serializer == "native"
                and out.pose == t.immediate.pose
                and out.instance_id == ident
                and out.y == "1"
                and (out.state, out.version, out.instances)
                == (r.delivery.state, r.delivery.version, r.delivery.ids)
                and {x.reader for x in out.reads} == set(plan.readers),
                "unconfirmed consumed state",
            )
            last = now.model_copy(
                update={"instances": (*now.instances, *extra), "state_sha": out.state}
            )
        else:
            check(
                (
                    r.immediate == r.delivery
                    if not t.subsequent
                    else t.subsequent[0].before == r.immediate
                    and t.subsequent[-1].after == r.delivery
                ),
                "unlogged write",
            )
            last, _ = c._paired_frame(
                plan.layout, r.delivery, t.delivery, plan.readers, plan.binding
            )
        d = c.read_actual_geometry(
            plan.layout,
            last,
            t.delivery,
            arm.arm,
            "delivery",
            r.delivery.pin,
            additions=extra,
        )
        phases.append(d)
        if d.status != "MATCHED":
            return d.status, phases, ()
        if member is not None:
            check(
                member in i.recomputed
                and member not in d.recomputed
                and set(d.recomputed) < set(i.recomputed),
                "unproved use",
            )
            consumed.append(member)
        else:
            check(i.recomputed == d.recomputed, "unlogged drift")
    check(bool(consumed), "missing consumed member")
    return "CONSUMED", phases, consumed


def evaluate(
    plan: ProbePlan | None,
    expected: Hash | None,
    cal: c.Calibration,
    bank: f.Bank,
    encode: c.Encoder,
    records: tuple[c.GeometryRecord, ...],
) -> Result:
    """Recompute the original comparator from raw records, never accepting a supplied score."""
    check(
        cal.registration.source.domain == bank.card.source.domain == "synthetic"
        and cal.registration.fit is None,
        "not a synthetic geometry rehearsal",
    )
    legacy = c.qualify(cal, bank, encode)

    def report(status: str, **details: object) -> Result:
        return Result(
            plan=expected,
            calibration=cal.pin,
            legacy_status=legacy.verdict.status,
            status=status,
            **details,
        )

    if legacy.verdict.status == "STOP_HARM":
        return report("STOP_HARM")
    if plan is None:
        return report("MISSING_PROGRAM")
    check(
        plan.pin == expected and plan.program == _program(),
        "changed program or preregistration",
    )
    args = {
        "layout": plan.layout,
        "pre": plan.pre,
        "binding": plan.binding,
        "readers": plan.readers,
        "profile": plan.profile,
        "bounds": plan.bounds,
    }
    check(
        freeze(cal.registration, bank, jobs=tuple(a.job for a in cal.arms), **args)
        == plan,
        "unbound trial",
    )
    check(tuple(r.arm for r in records) == c.ARMS, "missing or reordered snapshots")
    if (
        not all(legacy.native)
        or legacy.immediate != "1111"
        or legacy.delivery != "1111"
    ):
        return report("UNKNOWN")
    for a, r in zip(cal.arms, records, strict=True):
        trace = a.trace
        check(digest(trace.receipts) == r.receipt, "receipt substitution")
        if not any(w.affected for w in trace.subsequent):
            check(
                r.immediate.objects == r.delivery.objects
                and r.immediate.state == r.delivery.state,
                "unlogged drift",
            )
            left, right = (
                {
                    v.reader: frozenset(v.survivors)
                    if v.survivors is not None
                    else None
                    for v in x.reads
                }
                for x in (trace.immediate, trace.delivery)
            )
            if left != right and None not in (*left.values(), *right.values()):
                return report("UNLOGGED_DRIFT")
    if any(any(w.affected for w in a.trace.subsequent) for a in cal.arms):
        if set(legacy.issues) - {"witness_conflict"}:
            return report("UNKNOWN")
        status, rows, used = _consumption(plan, cal, records)
        return report(status, phases=tuple(rows), consumed=tuple(used))
    audit = c.compare_geometry(cal, bank, encode, records=records, **args)
    rows = audit.phases
    if audit.diagnostic is None:
        return report(audit.status, phases=rows)
    check(
        len(rows) == 8
        and all(
            row.snapshot == snap.pin and row.status == "MATCHED"
            for row, snap in zip(
                rows,
                (s for r in records for s in (r.immediate, r.delivery)),
                strict=True,
            )
        ),
        "unbound phase",
    )
    result = c._adjudicate(cal, bank, measured_phases=rows)
    info = {"phases": rows, "contrast": result.verdict, "envelope": audit.range_audit}
    if result.issues or result.protected is not True:
        return report("UNKNOWN", **info)
    if audit.diagnostic.observed.differences[0].loss != "none":
        return report("NATIVE_LOSS", **info)
    if result.verdict.status != "QUALIFY_LOCAL":
        return report("FAST_ONLY", **info)
    if audit.range_audit.strict is not True:
        return report("UNPROVED_RANGE", **info)
    # Seeded noise may move other coordinates. The same single proposal field must
    # separate both controls even under a common residual and the full signed box.
    if (
        audit.status != "STABLE_LOCAL"
        or not audit.candidate
        or not audit.diagnostic.observed.strict
    ):
        return report("UNIDENTIFIED", **info)
    return report("TEST_CANDIDATE", test_field=audit.candidate, **info)
