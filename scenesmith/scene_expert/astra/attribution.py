"""B-only paired accounting. Consume independent PI pins, never issue them.

Assignment membership is fixed before outcomes. A text label or a matching
pair of protocol strings is insufficient. No function here grants permission.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .responses_wire import digest, require

Pin = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, Field(min_length=1)]
ARMS = ("p", "m", "lookup")

# Frozen PI exclusions are checked at admission, never used for scoring.
# Graph reconstructed independently in fork_review from the PI metadata.
ISOLATED = frozenset(("390", "394", "422", "424"))


def text_only(source: tuple[str, str, str]) -> bool:
    """Withhold this entire unapproved component, including protected 424."""
    return (
        source[0].strip().casefold() == "sceneeval500"
        and source[1].strip().lstrip("0") in ISOLATED
    )


class _Frozen(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


class Choices(_Frozen):
    """Digests of native tool actions fixed before revealing the continuation."""

    p0: Pin
    p: Pin
    lookup: Pin
    m: Pin
    removed: Pin
    shuffled: Pin


class Registration(_Frozen):
    """Public observation and protocol, without any first-step choice."""

    family: Name
    group: Pin
    source: tuple[Name, Name, Pin]
    pre: Pin
    tools: Pin
    observation: Pin
    pool: Pin
    budget: Pin
    seed: int
    render: Pin
    continuation_policy: Pin


class Decision(Registration):
    """Independent preregistration with the public pre-action lock attached."""

    safe_actions: tuple[Pin, ...]
    choices: Choices | None
    selection: Pin

    def protocol(self, key: str) -> str:
        """Bind the decision ID as well as its complete before-action contract."""
        return digest([key, self.model_dump()])


class Delivery(_Frozen):
    """One actual native action with post-state, full continuation and review."""

    protocol: Pin
    action: Pin
    native: Pin | None = None
    post: Pin | None = None
    continuation: Pin | None = None
    final: Pin | None = None
    review: Pin | None = None
    target: bool | None
    protected: bool | None

    def complete(self) -> bool:
        """Check completeness only, never authenticity."""
        return None not in (
            self.native,
            self.post,
            self.continuation,
            self.final,
            self.review,
            self.target,
            self.protected,
        )


class Observation(_Frozen):
    """One receipt row, including failed or partial attempts and total resource use."""

    family: Name
    visible: bool
    safe_count: int = Field(ge=0)
    p: Delivery | None = None
    m: Delivery | None = None
    lookup: Delivery | None = None
    m_not_executed: bool = False
    cost: float | None = Field(default=None, ge=0)
    calls: int | None = Field(default=None, ge=0)
    seconds: float | None = Field(default=None, ge=0)


def roster_digest(roster: dict[str, Decision]) -> str:
    """Preserve preregistration order, including decisions with no observation."""
    return digest([d.protocol(key) for key, d in roster.items()])


def receipt_digest(protocol: str, row: Observation) -> str:
    """Pin each named arm, native receipt, delivery, adjudication and resource use."""
    return digest(["receipt", protocol, row.model_dump()])


def shared_digest(protocol: str, row: Observation, arms: tuple[str, ...]) -> str:
    """Separate PI confirmation of a single replay shared by named arms."""
    return digest(
        [
            "same_replay",
            protocol,
            [(a, getattr(row, a).model_dump()) for a in sorted(arms)],
        ]
    )


def _reuse(roster: dict, rows: dict[str, Observation]) -> set[str]:
    owners = defaultdict(set)
    for key, entry in roster.items():
        if isinstance(entry, Decision):
            owners[("pre", entry.pre)].add(key)
    for key, row in rows.items():
        for arm in ARMS:
            result = getattr(row, arm)
            if result:
                if result.post and result.continuation:
                    owners[("replay", result.post, result.continuation)].add(key)
                for pin in (result.native, result.review, result.final):
                    if pin:
                        owners[("receipt", pin)].add(key)
    return {key for keys in owners.values() if len(keys) > 1 for key in keys}


def _validate(
    key: str, plan: Decision, row: Observation, verified: frozenset[str]
) -> str:
    protocol = plan.protocol(key)
    if text_only(plan.source):
        return "isolated_text_only"
    if receipt_digest(protocol, row) not in verified:
        return "unverified_row"
    if row.m_not_executed and row.m:
        return "execution_conflict"
    if row.safe_count != len(plan.safe_actions) or row.safe_count != len(
        set(plan.safe_actions)
    ):
        return "pool_mismatch"
    choices = plan.choices
    if choices is None:
        return "unlocked" if any(getattr(row, k) for k in ARMS) else ""
    if not row.visible or not set(choices.model_dump().values()) <= set(
        plan.safe_actions
    ):
        return "unsafe_choice"
    if choices.removed != choices.p:
        return "history_removal_not_baseline"
    if row.lookup and (
        choices.lookup not in (choices.p, choices.m)
        or not any(r and r.action == row.lookup.action for r in (row.p, row.m))
    ):
        return "unregistered_control_execution"
    shared = defaultdict(list)
    used = {}
    for arm in ARMS:
        r = getattr(row, arm)
        if not r:
            continue
        if r.protocol != protocol or r.action != getattr(choices, arm) or not r.native:
            return "action_or_protocol_mismatch"
        for pin in (r.native, r.review, r.final):
            if pin and used.setdefault(pin, r.action) != r.action:
                return "receipt_bound_to_multiple_actions"
        shared[r.action].append(arm)
    for arms in shared.values():
        if len(arms) < 2:
            continue
        receipts = [getattr(row, k) for k in arms]
        if (
            not all(r.complete() for r in receipts)
            or len(
                {
                    (r.native, r.post, r.continuation, r.final, r.target, r.protected)
                    for r in receipts
                }
            )
            != 1
            or shared_digest(protocol, row, tuple(arms)) not in verified
        ):
            return "shared_execution_unproven"
    return ""


def daily(
    roster: dict[str, Decision | str],
    rows: dict[str, Observation],
    *,
    roster_sha256: str | None = None,
    verified: frozenset[str] = frozenset(),
) -> dict:
    """Compute attribution over the full roster, retaining every invalid row.

    The caller supplies the independently frozen roster digest, PI-checked
    receipt digests and any separate replay-equivalence confirmations. Old
    family-only entries are diagnostic only. No inputs imply authority.
    """
    n = len(roster)
    families = [d.family if isinstance(d, Decision) else d for d in roster.values()]
    groups = [d.group for d in roster.values() if isinstance(d, Decision)]
    submitted = [d.source[:2] for d in roster.values() if isinstance(d, Decision)]
    require(
        len(set(submitted)) == len(submitted)
        and rows.keys() <= roster.keys()
        and len(set(families)) == n
        and all(families)
        and all(roster)
        and len(set(groups)) == len(groups),
        "invalid family roster",
    )
    locked = (
        len(groups) == n
        and roster_sha256 is not None
        and roster_sha256 == roster_digest(roster)
    )
    conflicts = _reuse(roster, rows)
    scores = {k: Counter() for k in ("p", "lookup")}
    rejected = {}
    visible = multi = changed = damage = safe = unexecuted = discrepancies = 0
    damage_alerts = []
    for key, entry in roster.items():
        row = rows.get(key)
        if not row:
            rejected[key] = "missing_row"
            continue
        family = entry.family if isinstance(entry, Decision) else entry
        require(
            family == row.family and (row.visible or not row.safe_count),
            "unbound family or safety check",
        )
        m = row.m
        if m:
            if m.protected is False:
                damage_alerts.append(key)
            discrepancies += any(
                c
                and c.action == m.action
                and (
                    (
                        c.target is not None
                        and m.target is not None
                        and c.target != m.target
                    )
                    or (
                        c.protected is not None
                        and m.protected is not None
                        and c.protected != m.protected
                    )
                )
                for c in (row.p, row.lookup)
            )
        reason = (
            "reused_evidence"
            if key in conflicts
            else (
                "unverified_roster"
                if not locked
                else _validate(key, entry, row, verified)
            )
        )
        if reason:
            rejected[key] = reason
            continue
        visible += row.visible
        multi += row.safe_count > 1
        if not m:
            unexecuted += row.m_not_executed
            continue
        damage += m.protected is False
        safe += m.protected is True and m.complete()
        for arm, counts in scores.items():
            control = getattr(row, arm)
            if not control:
                continue
            if control.action != m.action and arm == "p":
                changed += 1
            if control.complete() and m.complete():
                # Equal actions can get here only via a verified common replay.
                delta = int(m.target and m.protected) - int(
                    control.target and control.protected
                )
                counts[delta] += 1

    def summary(counts: Counter) -> dict:
        w, t, l = counts[1], counts[0], counts[-1]
        u = n - w - t - l
        return {
            "w": w,
            "t": t,
            "l": l,
            "u": u,
            "judged": n - u,
            "bounds": [(w - l - u) / n, (w - l + u) / n] if n else None,
        }

    totals = {}
    for name in ("cost", "calls", "seconds"):
        values = [
            getattr(row, name)
            for key, row in rows.items()
            if key not in rejected and getattr(row, name) is not None
        ]
        totals[name + "_known"] = sum(values)
        totals["missing_" + name] = n - len(values)
    return {
        "assigned": n,
        "visible": visible,
        "multi": multi,
        "changed": changed,
        "reported_damage_ids": damage_alerts,
        "m_damage": damage,
        "m_safe": safe,
        "m_not_executed": unexecuted,
        "m_unknown_protection": n - damage - safe - unexecuted,
        "vs_p": summary(scores["p"]),
        "vs_lookup": summary(scores["lookup"]),
        "same_action_conflicts": discrepancies,
        "rejected": rejected,
        "trainable_b": 0,
        **totals,
    }
