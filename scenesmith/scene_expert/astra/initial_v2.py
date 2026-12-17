"""Explicit F1 initial-design adapter. No client, runner, shared bank or implicit upgrade.

All bytes below are internal UTF-8 evidence records from the observing process.
They do not stand in for a provider request, a geometry engine or an approval.
The only writer in this module is a synthetic, isolated CPU test store.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import Field

from scenesmith.scene_expert.memory.experience_v2 import (
    VERSION,
    CardEnvelope,
    Count,
    Event,
    Identifier,
    Kind,
    Pre,
    Record,
    Sha,
    Source,
    WitnessPlan,
    compare,
    digest,
    visible,
)

ADD = "add_furniture_to_scene_tool"
EMPTY = digest(b"scenersi.f1.v2/synthetic/initial/empty")
Pose = tuple[float, float, float]


class Asset(Record):
    """An observed registry entry. A display name never identifies the asset."""

    asset_id: Identifier
    name_sha: Sha
    available: bool
    legal_poses: tuple[Pose, ...]


class Instance(Record):
    """One physical instance and its role in the scene."""

    instance_id: Identifier
    asset_id: Identifier
    duty_sha: Sha
    pose: Pose


class Observation(Record):
    """Only facts observable before sampling, including a frozen geometric menu."""

    schema_id: Literal["scenersi.f1.v2"] = Field(alias="schema")
    role: Literal["furniture.designer"]
    stage: Literal["furniture"]
    phase: Literal["request_initial_design"]
    decision: Count
    observed_version: Count
    scene_version: Count
    prompt_sha: Sha
    tools_sha: Sha
    template_sha: Sha
    history_sha: Sha
    policy_sha: Sha
    images: tuple[Sha, Sha]
    budget_sha: Sha
    assets: tuple[Asset, ...]
    instances: tuple[Instance, ...]
    candidates: tuple[Identifier, ...]
    duty_sha: Sha
    prior_adds_for_duty: Count
    kind: Kind | None
    # A verified object obligation takes precedence over a route obligation.
    object_obligation_sha: Sha | None
    route_obligation_sha: Sha | None
    plan: WitnessPlan


class Call(Record):
    """Original argument binding for a read or a candidate write."""

    call_id: Identifier
    name: Literal[
        "observe", "add_furniture_to_scene_tool", "move_furniture_tool", "keep"
    ]
    asset_id: Identifier | None
    pose: Pose | None


class Receipt(Record):
    """A tool return committed to its exact arguments, order and input version."""

    call_id: Identifier
    call_sha: Sha
    pre_sha: Sha
    index: Count
    before: Count
    after: Count
    success: bool
    instance_id: Identifier | None
    asset_id: Identifier | None


class Step(Record):
    """Original byte records, including unexecuted or interrupted steps."""

    proposal: bytes
    dispatch: bytes | None
    receipt: bytes | None
    actor: Literal["model", "controller", "human", "replay"]


class Guards(Record):
    """None means unobserved, never a successful protection check."""

    collision_free: bool | None
    supported: bool | None
    access: bool | None
    counts: bool | None
    constraints: bool | None


class Frame(Record):
    """Re-observation or final projection, independent of the tool's success bit."""

    phase: Literal["immediate", "delivery"]
    receipt_sha: Sha
    scene_version: Count
    instances: tuple[Instance, ...]
    relation: bool | None
    guards: Guards
    retained_without_override: bool | None


class Alternative(Record):
    """One same-prestate local copy, evaluated under the original witness plan."""

    pre_sha: Sha
    witnesses_sha: Sha
    actual_sha: Sha
    immediate_sha: Sha
    asset_id: Identifier
    alternate_pose: Pose
    actual: tuple[Sha, ...] | None
    alternate: tuple[Sha, ...] | None
    legal_now: bool | None


class Window(Record):
    """One bounded decision. Missing artifacts can be archived but cannot be credited."""

    schema_id: Literal["scenersi.f1.v2"] = Field(alias="schema")
    source: Source
    parent_sha: Sha
    observations: tuple[bytes, ...]
    pre_sha: Sha
    proposed_ids: tuple[Identifier, ...]
    steps: tuple[Step, ...]
    interrupted: bool
    immediate: bytes | None
    delivery: bytes | None
    alternative: bytes | None


class Finding(NamedTuple):
    """A candidate carries one credit only, regardless of its prevention annotation."""

    status: str
    reason: str
    event: Event | None = None


def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _index(rows: tuple[Instance, ...]) -> dict[str, Instance]:
    instances = {item.instance_id: item for item in rows}
    _check(len(instances) == len(rows), "duplicate instance")
    return instances


def _list_hash(items: tuple[Asset, ...] | tuple[Instance, ...]) -> str:
    return digest(b"[" + b",".join(item.encode() for item in items) + b"]")


def lock_first(observations: tuple[bytes, ...]) -> Pre | None:
    """Stop at the earliest public opportunity. No result, card or future argument."""
    for index, raw in enumerate(observations):
        obs = Observation.decode(raw)
        _check(obs.decision == index, "noncontiguous observations")
        assets = {item.asset_id: item for item in obs.assets}
        _check(len(assets) == len(obs.assets), "duplicate asset identifier")
        _index(obs.instances)
        obligation = obs.object_obligation_sha or obs.route_obligation_sha
        if (
            not obligation
            or obs.observed_version != obs.scene_version
            or obs.prior_adds_for_duty
            or any(row.duty_sha == obs.duty_sha for row in obs.instances)
            or not obs.candidates
            or any(
                key not in assets or not assets[key].available for key in obs.candidates
            )
            or obs.kind is None
        ):
            continue
        _check(
            obs.kind == ("joint" if obs.object_obligation_sha else "access"),
            "duty priority",
        )
        _check(obs.plan.obligation_sha == obligation, "witness obligation")
        _check(len(set(obs.candidates)) == len(obs.candidates), "duplicate candidate")
        return Pre(
            schema=VERSION,
            role=obs.role,
            stage=obs.stage,
            phase=obs.phase,
            prompt_sha=obs.prompt_sha,
            tools_sha=obs.tools_sha,
            template_sha=obs.template_sha,
            policy_sha=obs.policy_sha,
            observation_sha=digest(raw),
            history_sha=obs.history_sha,
            images=obs.images,
            scene_version=obs.scene_version,
            assets_sha=_list_hash(obs.assets),
            instances_sha=_list_hash(obs.instances),
            candidates_sha=digest(b"\0".join(s.encode() for s in obs.candidates)),
            budget_sha=obs.budget_sha,
            opportunity=index,
            duty_sha=obs.duty_sha,
            obligation_sha=obligation,
            witnesses_sha=digest(obs.plan.encode()),
            kind=obs.kind,
        )
    return None


def _prevention(w: Window, obs: Observation, action: Call, call_sha: str) -> Sha | None:
    if w.alternative is None or not obs.plan.members:
        return None
    alt = Alternative.decode(w.alternative)
    if action.pose is None or alt.asset_id != action.asset_id:
        return None
    asset = next(a for a in obs.assets if a.asset_id == action.asset_id)
    # The menu is frozen per asset. A full rotation is the same heading.
    other = next(
        (
            p
            for p in asset.legal_poses
            if p[:2] != action.pose[:2] or p[2] % 360 != action.pose[2] % 360
        ),
        None,
    )
    if (
        alt.pre_sha != w.pre_sha
        or alt.witnesses_sha != digest(obs.plan.encode())
        or alt.actual_sha != call_sha
        or not w.immediate
        or alt.immediate_sha != digest(w.immediate)
        or alt.legal_now is not True
        or alt.alternate_pose != other
        or alt.actual is None
        or alt.alternate is None
    ):
        return None
    for kept in (alt.actual, alt.alternate):
        if len(set(kept)) != len(kept) or not set(kept).issubset(obs.plan.members):
            return None
    if compare(frozenset(alt.actual), frozenset(alt.alternate)) != "superset":
        return None
    return digest(w.alternative)


def extract(raw: bytes) -> Finding:
    """Rebuild the initial window from bytes. No repair, replay or inferred write."""
    w = Window.decode(raw)
    _check(w.source.domain in ("synthetic", "closed"), "unexpected provider domain")
    pre = lock_first(w.observations)
    if pre is None:
        return Finding("UNKNOWN", "no_opportunity")
    if pre.opportunity + 1 != len(w.observations) or w.pre_sha != digest(pre.encode()):
        return Finding("UNKNOWN", "opportunity_mismatch")
    obs = Observation.decode(w.observations[-1])
    if w.interrupted or not w.steps or len(w.proposed_ids) != len(w.steps):
        return Finding("UNKNOWN", "incomplete_batch")
    if len(set(w.proposed_ids)) != len(w.steps):
        return Finding("UNKNOWN", "duplicate_call")
    calls = [Call.decode(step.proposal) for step in w.steps]
    if tuple(c.call_id for c in calls) != w.proposed_ids:
        return Finding("UNKNOWN", "call_sequence")
    writes = [i for i, c in enumerate(calls) if c.name != "observe"]
    if len(writes) != 1 or calls[writes[0]].name != ADD:
        return Finding("UNKNOWN", "not_single_initial_add")
    index = writes[0]
    receipts = []
    for j, (step, call) in enumerate(zip(w.steps, calls, strict=True)):
        if (
            step.actor != "model"
            or step.dispatch != step.proposal
            or step.receipt is None
        ):
            return Finding("UNKNOWN", "unattributed")
        receipt = Receipt.decode(step.receipt)
        receipts.append(receipt)
        if (
            receipt.index != j
            or receipt.call_id != call.call_id
            or receipt.call_sha != digest(step.dispatch)
            or receipt.pre_sha != w.pre_sha
            or receipt.before != pre.scene_version + int(j > index)
            or not receipt.success
        ):
            return Finding("UNKNOWN", "invalid_receipt")
        if call.name == "observe" and (
            receipt.after != receipt.before
            or receipt.instance_id is not None
            or receipt.asset_id is not None
            or call.asset_id is not None
            or call.pose is not None
        ):
            return Finding("UNKNOWN", "intervening_write")
    # Read-only calls may surround the one write. Bind both frames to that write.
    step, call, receipt = w.steps[index], calls[index], receipts[index]
    if (
        call.asset_id not in obs.candidates
        or receipt.asset_id != call.asset_id
        or call.pose is None
        or not receipt.instance_id
        or receipt.after != receipt.before + 1
        or receipt.instance_id in _index(obs.instances)
    ):
        return Finding("UNKNOWN", "asset_instance_binding")
    frames = []
    for phase, data in (("immediate", w.immediate), ("delivery", w.delivery)):
        if data is None:
            continue
        frame = Frame.decode(data)
        if frame.phase != phase or frame.receipt_sha != digest(step.receipt):
            return Finding("UNKNOWN", "frame_binding")
        if frame.scene_version < receipt.after or (
            phase == "immediate" and frame.scene_version != receipt.after
        ):
            return Finding("UNKNOWN", "frame_version")
        if False in frame.guards.model_dump().values():
            return Finding("STOP_HARM", "protection_failed")
        frames.append(frame)
    if len(frames) != 2:
        return Finding("UNKNOWN", "missing_frame")
    immediate, delivery = frames
    target = Instance(
        instance_id=receipt.instance_id,
        asset_id=call.asset_id,
        duty_sha=obs.duty_sha,
        pose=call.pose,
    )
    if _index(immediate.instances) != {
        **_index(obs.instances),
        target.instance_id: target,
    }:
        return Finding("UNKNOWN", "unexpected_delta")
    for frame in (immediate, delivery):
        if (
            _index(frame.instances).get(target.instance_id) != target
            or frame.retained_without_override is not True
            or frame.relation is not True
        ):
            return Finding("UNKNOWN", "not_retained")
        if None in frame.guards.model_dump().values():
            return Finding("UNKNOWN", "missing_protection")
    event = Event(
        schema=VERSION,
        source=w.source,
        pre=pre,
        decision=obs.decision,
        batch_index=index,
        call_id=call.call_id,
        asset_id=target.asset_id,
        instance_id=target.instance_id,
        window_sha=digest(raw),
        proposal_sha=digest(step.proposal),
        dispatch_sha=digest(step.dispatch),
        receipt_sha=digest(step.receipt),
        immediate_sha=digest(w.immediate),
        delivery_sha=digest(w.delivery),
        immediate_guards_sha=digest(immediate.guards.encode()),
        delivery_guards_sha=digest(delivery.guards.encode()),
        prevention_sha=_prevention(w, obs, call, digest(step.proposal)),
    )
    return Finding("first_placement", "retained_add", event)


class Reading(Record):
    """Separate blind reading of the same two projected states."""

    reviewer_sha: Sha
    immediate_sha: Sha
    delivery_sha: Sha
    verdict: Literal["retain", "reject", "unknown"]


class Review(Record):
    """Offline test adjudication, pinned independently of the proposed envelope."""

    schema_id: Literal["scenersi.f1.v2"] = Field(alias="schema")
    domain: Literal["synthetic"]
    event_sha: Sha
    parent_sha: Sha
    face_sha: Sha
    issued_ns: Count
    expires_ns: Count
    readings: tuple[Reading, Reading]


def _reviewed(
    event: Event, parent: str, review: bytes, pin: str, at: int
) -> CardEnvelope:
    _check(digest(review) == pin, "review pin")
    signed = Review.decode(review)
    _check(signed.issued_ns <= at < signed.expires_ns, "expired review")
    _check(event.source.domain == signed.domain, "cross-domain")
    _check(
        signed.event_sha == digest(event.encode()) and signed.parent_sha == parent,
        "review scope",
    )
    _check(len({r.reviewer_sha for r in signed.readings}) == 2, "same reader")
    for reading in signed.readings:
        _check(
            reading.verdict == "retain"
            and reading.immediate_sha == event.immediate_sha
            and reading.delivery_sha == event.delivery_sha,
            "blind mismatch",
        )
    first, second = signed.readings
    return CardEnvelope(
        schema=VERSION,
        source=event.source,
        event_sha=signed.event_sha,
        credit="first_placement",
        kind=event.pre.kind,
        visible_sha=signed.face_sha,
        duty_sha=event.pre.duty_sha,
        obligation_sha=event.pre.obligation_sha,
        evidence_sha=event.window_sha,
        prevention_sha=event.prevention_sha,
        blind_reads=(digest(first.encode()), digest(second.encode())),
        parent_sha=parent,
        published_at_ns=at,
        approval_sha=pin,
    )


class _Entry(Record):
    event: Event
    review: bytes
    card: CardEnvelope


def _key(event: Event) -> tuple[str, str, str, int, str]:
    # Re-evaluating the same call with an alternate must not create another success.
    src = event.source
    return (
        src.namespace,
        src.parent_house_sha,
        src.shell_sha,
        event.decision,
        event.call_id,
    )


class SyntheticBank:
    """Test-only single-domain store. A parent has exactly one immutable child slot."""

    def __init__(self, root: Path) -> None:
        self.path = root / VERSION / "synthetic"
        _check(self.path.absolute() == self.path.resolve(), "bank redirect")

    def _read(self, version: str | None = None) -> tuple[str, list[_Entry]]:
        _check(self.path.absolute() == self.path.resolve(), "bank redirect")
        current = EMPTY
        rows: list[_Entry] = []
        seen = set()
        while current != version:
            path = self.path / current
            _check(not path.is_symlink(), "bank link")
            if not path.exists():
                break
            raw = path.read_bytes()
            item = _Entry.decode(raw)
            card = item.card
            expected = _reviewed(
                item.event,
                current,
                item.review,
                card.approval_sha,
                card.published_at_ns,
            )
            _check(card == expected and _key(item.event) not in seen, "bank integrity")
            rows.append(item)
            seen.add(_key(item.event))
            current = digest(raw)
        _check(version is None or version == current, "missing or corrupt version")
        return current, rows

    def load(self, version: str) -> tuple[CardEnvelope, ...]:
        """Only read the named prefix, including after a concurrent append."""
        _check(type(version) is str, "pinned version required")
        return tuple(row.card for row in self._read(version)[1])

    def append(
        self, raw: bytes, review: bytes, *, approved_review_sha: str
    ) -> tuple[str, str]:
        """Check the frozen parent and original bytes. Never authorize native use."""
        w = Window.decode(raw)
        _check(
            w.source.domain == "synthetic" and w.source.purpose in ("D", "R2"),
            "ineligible source",
        )
        result = extract(raw)
        current, rows = self._read()
        if result.event is None:
            return result.status, current
        event = result.event
        card = _reviewed(
            event, w.parent_sha, review, approved_review_sha, time.time_ns()
        )
        if any(_key(row.event) == _key(event) for row in rows):
            return "DUPLICATE", current
        if current != w.parent_sha:
            return "STALE_PARENT", current
        data = _Entry(event=event, review=review, card=card).encode()
        self.path.mkdir(parents=True, exist_ok=True)
        # A completed, fsynced sibling is linked atomically without replacing a winner.
        with tempfile.TemporaryDirectory(dir=self.path) as stage:
            tmp = Path(stage) / "entry"
            with tmp.open("xb") as temp:
                temp.write(data)
                temp.flush()
                os.fsync(temp.fileno())
            try:
                os.link(tmp, self.path / current)
            except FileExistsError:
                head, winners = self._read()
                duplicate = any(_key(row.event) == _key(event) for row in winners)
                return ("DUPLICATE" if duplicate else "STALE_PARENT"), head
        return "STORED", digest(data)


class ArmInput(NamedTuple):
    """Synthetic slot comparison only. No provider encoding, execution or teacher grant."""

    arm: Literal["N", "P", "Z", "M"]
    pre: Pre
    program: bytes
    slot: bytes
    status: str


# Neutral fixture for slot isolation only. Native token equality remains unverified.
_NEUTRAL = b'{"condition":"calendar","relation":"weekday","procedure":"read_day","boundary":"unknown_date","reobserve":true}'
_PROGRAM = (
    b"Check public duties, geometry, clearance, support and access before placing."
)


def synthetic_arms(
    observations: tuple[bytes, ...],
    target: Source,
    bank: SyntheticBank,
    version: str,
    *,
    program_kind: Kind | None = None,
) -> tuple[ArmInput, ...]:
    """Construct four immutable input projections from a fixed pre-action prefix.

    The synthetic obligation hash identifies a public duty class, never source
    coordinates. Witness, asset and scene identities remain local to each case.
    """
    target = Source.model_validate(target)
    _check(
        target.domain == "synthetic" and target.purpose == "C", "test calibration only"
    )
    pre = lock_first(observations)
    if pre is None:
        return ()
    cards = bank.load(version)
    eligible = [
        card
        for card in cards
        if card.source.domain == target.domain
        and card.source.family_sha != target.family_sha
        and card.source.component_sha != target.component_sha
        and card.source.parent_house_sha != target.parent_house_sha
        and card.source.shell_sha != target.shell_sha
        and card.kind == pre.kind
        and card.duty_sha == pre.duty_sha
        and card.obligation_sha == pre.obligation_sha
    ]
    program = (
        _PROGRAM if program_kind is None else _PROGRAM + b"\n" + visible(program_kind)
    )
    status, slot = "FALLBACK", b""
    if eligible:
        # All matches have equal specificity. Prefer witnessed prevention, then stable identity.
        best = min(eligible, key=lambda c: (c.prevention_sha is None, c.event_sha))
        if program_kind == best.kind:
            status = "REDUNDANT"
        else:
            status, slot = "MATCH", visible(best.kind)
    return (
        ArmInput("N", pre, b"", b"", "NATIVE"),
        ArmInput("P", pre, program, b"", "PROGRAM"),
        ArmInput("Z", pre, program, _NEUTRAL, "TOKEN_LENGTH_UNVERIFIED"),
        ArmInput("M", pre, program, slot, status),
    )
