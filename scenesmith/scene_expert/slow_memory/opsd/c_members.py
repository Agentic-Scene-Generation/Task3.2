"""Side-by-side C diagnostics. Never substitute a set comparison for a qualification."""

from __future__ import annotations

from typing import Literal

from . import calibration_v2 as c
from . import fast_v2 as f
from .schema import Hash, check

Members = tuple[Hash, ...]


class Change(f.F1):
    """Absolute movement in one frozen witness universe. Gains never pay for losses."""

    lost: Members
    gained: Members
    consumed: Members


def change(before: Members, after: Members, consumed: Members = ()) -> Change:
    """Subtract only exact, verified, persistent writes from the corresponding loss."""
    check(
        all(f.unique(s) for s in (before, after, consumed))
        and set(consumed) <= set(before) - set(after),
        "invalid membership",
    )
    return Change(
        lost=tuple(sorted(set(before) - set(after) - set(consumed))),
        gained=tuple(sorted(set(after) - set(before))),
        consumed=consumed,
    )


class Retention(f.F1):
    """One arm at the first opportunity, immediate state and delivery."""

    arm: c.ArmName
    initial: Members
    instant: Members | None
    delivery: Members | None
    first_change: Change | None
    final_change: Change | None


class MemberReport(f.F1):
    """The legacy status remains unchanged, including local wins with exchanges."""

    qualification: Hash
    legacy: c.Status
    instant: c.ReplayRow | None
    delivery: c.ReplayRow | None
    history: tuple[Retention, ...]
    member_status: Literal[
        "UNKNOWN", "STOP_HARM", "NO_GAIN", "TRADEOFF", "STRICT_LOCAL"
    ]
    p_equals_m: bool | None
    fixed_equals_m: str
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"


def _retention(a: c.Arm, obs: f.Observation, native: bool) -> Retention:
    initial = obs.witnesses.members
    t = a.trace
    now = final = spent = None
    if native and t and t.observation == obs.pin == a.pre and not t.harm(obs):
        i, d = t.immediate, t.delivery
        if {r.reader for r in i.reads} == {r.reader for r in d.reads} and len(
            {r.reader for r in i.reads}
        ) == 2:

            def kept(o: f.Outcome) -> Members | None:
                values = o.slots(obs)
                if (
                    values is None
                    or o.y != "1"
                    or not all(r.retained is True for r in o.reads)
                ):
                    return None
                return tuple(sorted(values))

            now, final = kept(i), kept(d)
            if now is not None and final is not None:
                # Never credit a move, deletion or write not preserved at delivery.
                spent = ()
                added = []
                for w in t.subsequent:
                    if set(w.affected) != set(w.after.ids) - set(w.before.ids):
                        spent = None
                        break
                    added.extend(x for x in w.after.objects if x.identity in w.affected)
                if added and spent is not None:
                    key = f.joint_member(tuple(added))
                    spent = (
                        (key,)
                        if key in set(now) - set(final)
                        and set(final) < set(now)
                        and i.state != d.state
                        else None
                    )
                elif now != final or i.state != d.state:
                    spent = None
    return Retention(
        arm=a.arm,
        initial=initial,
        instant=now,
        delivery=final,
        first_change=change(initial, now) if now is not None else None,
        final_change=change(now, final, spent) if spent is not None else None,
    )


def check_native_choices(cal: c.Calibration, q: c.Qualification) -> None:
    """Veto teaching after qualify, without requiring P and Z to succeed."""
    check(all(q.native), "non-native calibration")
    obs = cal.registration.observations[-1]
    n = _retention(cal.arms[0], obs, q.native[0])
    m = _retention(cal.arms[3], obs, q.native[3])
    trace = cal.arms[0].trace
    for out, before, after in (
        (trace.immediate, n.instant, m.instant),
        (trace.delivery, n.delivery, m.delivery),
    ):
        if out.y == "0":
            # Failed N has no retained target. Its geometry, already verified by
            # _check_effects, can still veto a rescue but cannot prove retention.
            slots = out.slots(obs)
            before = tuple(slots) if slots is not None else None
        check(before is not None and after is not None, "unverified native choices")
        check(not change(before, after).lost, "native choice loss")


def compare(cal: c.Calibration, bank: f.Bank, encode: c.Encoder) -> MemberReport:
    """Recheck both endpoints against the original N, including unknowns."""
    q = c.qualify(cal, bank, encode)
    obs = cal.registration.observations[-1]
    rows = tuple(
        _retention(a, obs, native) for a, native in zip(cal.arms, q.native, strict=True)
    )

    def point(phase: str) -> c.ReplayRow | None:
        sets = tuple(getattr(row, phase) for row in rows)
        if any(s is None for s in sets) or q.issues:
            return None
        return c.ReplayRow(offset=None, sets=sets)

    immediate, delivery = point("instant"), point("delivery")
    if q.verdict.status == "STOP_HARM":
        status = "STOP_HARM"
    elif (
        immediate is None
        or delivery is None
        or not all(q.native)
        or q.verdict.status == "UNKNOWN"
        or len({frozenset(r.reader for r in a.trace.immediate.reads) for a in cal.arms})
        != 1
        or q.protected is not True
        or any(row.final_change is None for row in rows)
    ):
        status = "UNKNOWN"
    elif any(r.differences[0].lost for r in (immediate, delivery)):
        status = "TRADEOFF"
    elif q.verdict.status == "QUALIFY_LOCAL" and immediate.strict and delivery.strict:
        status = "STRICT_LOCAL"
    else:
        status = "NO_GAIN"
    p, m = cal.arms[1].sent, cal.arms[3].sent
    return MemberReport(
        qualification=q.pin,
        legacy=q.verdict.status,
        instant=immediate,
        delivery=delivery,
        history=rows,
        member_status=status,
        p_equals_m=None if p is None or m is None else p == m,
        fixed_equals_m=q.static_comparison,
    )
