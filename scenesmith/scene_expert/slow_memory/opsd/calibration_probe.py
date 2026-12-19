"""Read-only paired reconstruction. Public rehearsals remain synthetic only."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from . import calibration_v2 as c
from . import fast_v2 as f
from .schema import Hash, Job, check, digest

g = c.geometry


def _program() -> str:
    """Bind the executing geometry, frame decoder, motion and comparator source files."""
    from control import c_receiver, d_provider

    from ....agent_utils import placement_noise
    from ...qwen4 import bf16_ingress
    from . import c_bf16, c_capture

    files = (
        __file__,
        c.__file__,
        f.__file__,
        g.__file__,
        c.api.__file__,
        d_provider.__file__,
        c_receiver.__file__,
        c_capture.__file__,
        c_bf16.__file__,
        c_bf16.codec.__file__,
        c_bf16.ro.__file__,
        c_bf16.native_history.__file__,
        c_bf16.native_replay.__file__,
        c_capture.attribution.__file__,
        bf16_ingress.__file__,
        placement_noise.__file__,
    )
    return digest(b"".join(digest(Path(p).read_bytes()).encode() for p in files))


class ProbePlan(f.F1):
    """Freeze only inputs known before any proposal. No acceptance flags or outcomes."""

    purpose: Literal["synthetic-C-readonly", "open-C-readonly"] = "synthetic-C-readonly"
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
    review_field: Literal["x", "y", "yaw"] | None = None
    teachable: Literal[False] = False
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"


class CapturedComparison(c.SceneComparison):
    """Legacy and reviewed decisions are distinct, with no grant or classifier override."""

    comparison: Result
    material_pins: tuple[Hash, ...]


def _review_authenticated(
    plan: c.CapturedCPlan, archive: c.CapturedCArchive, bank: f.Bank, root: Path
) -> CapturedComparison:
    """Only review_c calls this after verifying the separate plan and archive signatures."""
    from . import c_bf16 as b
    from . import c_capture as capture

    cal = archive.calibration
    reg = cal.registration
    check(
        reg.source.domain == bank.card.source.domain == "open"
        and root.is_absolute()
        and root.resolve() == root
        and archive.range_basis.strip()
        and digest(archive.range_basis) == plan.basis
        and plan.noise == "natural",
        "unverified calibration inputs",
    )
    args = {
        "layout": archive.layout,
        "binding": archive.binding,
        "pre": archive.pre,
        "readers": plan.readers,
        "profile": plan.noise,
        "bounds": plan.bounds,
    }
    scope = _scope(reg, bank, jobs=plan.jobs, **args)
    check(scope.pin == plan.scope, "pre-action scope drift")
    text, source = b.reconstruct(
        root, archive.prefix, bank, reg.source, reg.issued, plan.receiver
    )
    check(
        text.registration == reg
        and text.pin == plan.text_scope
        and text.q8_tools == plan.q8_tools
        and text.initial == archive.pre,
        "foreign BF16 registration",
    )
    expanded = b.expand(root, text, source, plan.text_scope)
    check(expanded.pin == plan.expansion, "visual evidence drift")
    vocab = b.codec.FrozenVocabulary(root)

    def encode(raw: bytes) -> tuple[int, ...]:
        return vocab.encode(raw.decode())

    official = c.qualify(cal, bank, encode)
    pins = ()
    # A missing response or a known harm cannot become a positive comparison.
    if (
        official.verdict.status != "STOP_HARM"
        and all(official.native)
        and official.immediate == official.delivery == "1111"
    ):
        pins = capture.verify(
            plan.pin,
            cal,
            archive.records,
            plan.readers,
            tuple(capture.Material.decode(v) for v in archive.materials),
            encode,
        )
    result = _reconstruct(scope, plan.scope, cal, bank, encode, archive.records)
    check(not result.review_field or len(pins) == 4, "unbound candidate")
    legacy = c._compare_geometry(cal, bank, encode, records=archive.records, **args)
    return CapturedComparison(
        **legacy.model_dump(), comparison=result, material_pins=pins
    )


def freeze(reg: c.Registration, bank: f.Bank, **inputs: object) -> ProbePlan:
    """Freeze a synthetic rehearsal before creating any arms."""
    check(
        reg.source.domain == bank.card.source.domain == "synthetic",
        "synthetic registration required",
    )
    return _scope(reg, bank, **inputs)


def _scope(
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
        reg.source.domain == bank.card.source.domain
        and reg.fit is None
        and reg.bank == bank.pin
        and reg.source.purpose == "C",
        "unbound registration",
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
        purpose=f"{reg.source.domain}-C-readonly",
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
    return _reconstruct(plan, expected, cal, bank, encode, records)


def _reconstruct(
    plan: ProbePlan | None,
    expected: Hash | None,
    cal: c.Calibration,
    bank: f.Bank,
    encode: c.Encoder,
    records: tuple[c.GeometryRecord, ...],
) -> Result:
    """Rebuild both phases from independently captured snapshots, never supplied phase rows."""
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
        _scope(cal.registration, bank, jobs=tuple(a.job for a in cal.arms), **args)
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
    audit = c._compare_geometry(cal, bank, encode, records=records, **args)
    rows = audit.phases
    if audit.diagnostic is None:
        return report(audit.status, phases=rows)
    check(
        len(rows) == 8
        and all(
            row.arm == arm
            and row.phase == phase
            and row.snapshot == snap.pin
            and row.status == "MATCHED"
            and row.recomputed is not None
            and row.readers == tuple(v.survivors for v in out.reads)
            for row, (arm, phase, snap, out) in zip(
                rows,
                (
                    (a.arm, phase, getattr(r, name), getattr(a.trace, name))
                    for a, r in zip(cal.arms, records, strict=True)
                    for phase, name in (
                        ("instant", "immediate"),
                        ("delivery", "delivery"),
                    )
                ),
                strict=True,
            )
        ),
        "unbound phase",
    )
    # Derive a separate contrast. The official missing-fit veto and training
    # comparator are not relaxed, even for a validly signed archive.
    phases = tuple(
        c.ReplayRow(offset=None, sets=tuple(row.recomputed for row in rows[i::2]))
        for i in (0, 1)
    )
    poses = [a.trace.action(cal.registration.observations[-1])[0] for a in cal.arms]
    changed = tuple(bool(c._differences(p, poses[-1])) for p in poses[1:3])
    verdicts = tuple(
        c.classify("1111", tuple(map(frozenset, phase.sets[1:])), changed, harm=False)
        for phase in phases
    )
    info = {"phases": rows, "contrast": verdicts[0], "envelope": audit.range_audit}
    if set(legacy.issues) - {"witness_conflict"} or verdicts[0] != verdicts[1]:
        return report("UNKNOWN", **info)
    if any(v.differences[0].loss != "none" for v in phases):
        return report("NATIVE_LOSS", **info)
    if verdicts[0].status != "QUALIFY_LOCAL" or not all(v.strict for v in phases):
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
    if plan.purpose == "open-C-readonly":
        return report("REVIEW_CANDIDATE", review_field=audit.candidate, **info)
    return report("TEST_CANDIDATE", test_field=audit.candidate, **info)
