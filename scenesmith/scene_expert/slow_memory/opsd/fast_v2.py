"""F1 immutable decision evidence. No agent, service, assignment or dataset I/O."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field, model_validator

from ...memory import experience_v2 as api
from ...memory.placement_execution import DesignerAudit, furniture_mutations
from ..repair_wire import _read_json
from .schema import Assignment, Hash, Key, Nat, check, digest
from .sources import Audit

if TYPE_CHECKING:
    from ...qwen4.designer_session import DesignerSession

VERSION = api.VERSION
ADD = "add_furniture_to_scene_tool"
Purpose = Literal["D", "C", "R", "V", "R2"]


class F1(api.Record):
    """Canonical internal evidence. The original wire bytes are separate fields."""

    @property
    def pin(self) -> str:
        return digest(self.encode())


def unique(items: tuple) -> bool:
    """Do not collapse duplicates into a set when validating evidence."""
    return len(items) == len(set(items))


def component(a: Assignment, domain: Literal["open", "synthetic"]) -> api.Source:
    """Derive the envelope source from the audited assignment."""
    t = a.task
    return api.Source(
        domain=domain,
        namespace=t.namespace,
        purpose=a.role,
        family_sha=digest(t.family.strip().casefold().encode()),
        parent_house_sha=digest(t.parent.casefold().encode()),
        component_sha=t.component,
        shell_sha=t.shell,
    )


def isolate(roster: tuple[Assignment, ...], stage: Purpose) -> None:
    """Admit a prefix of the schedule without inventing future artifacts."""
    order = ("D", "C", "R", "V", "R2")
    check(
        tuple(a.role for a in roster) == order[: order.index(stage) + 1], "stage roster"
    )
    seen = set()
    for a in roster:
        Assignment.model_validate(a.model_dump())
        t = a.task
        for k in (
            (t.namespace, t.case),
            t.raw_row,
            t.component,
            t.family.strip().casefold(),
            t.parent.casefold(),
            t.shell,
            *a.decisions,
        ):
            check(k and k not in seen, "shared source or decision")
            seen.add(k)
        if t.namespace != "sceneeval500":
            check(a.role in ("D", "C"), "extension role")


def check_parent(parent: str, blocked: frozenset[int], prior: frozenset[str]) -> None:
    """Apply the PI parent exclusions before generating a shell. No grant follows."""
    check(
        bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", parent))
        and parent.casefold() not in {p.casefold() for p in prior}
        and not blocked.intersection(map(int, re.findall(r"[0-9]+", parent))),
        "prior parent",
    )


def intake(
    root: Path,
    audit: Audit,
    audit_pin: str,
    roster: tuple[Assignment, ...],
    stage: Purpose,
    *,
    parent_u: str,
    bank: str | None = None,
    card: str | None = None,
    calibration: str | None = None,
) -> dict[str, str]:
    """Repeat the existing source audit once each actual shell is known."""
    isolate(roster, stage)
    check(
        audit.pin == audit_pin
        and (bank is not None) == (stage != "D")
        and (card is not None) == (stage != "D")
        and (calibration is not None) == (stage in ("R", "V", "R2")),
        "stage evidence",
    )
    roots = {parent_u, *(a.task.shell for a in roster)}
    roots.update(v for v in (bank, card, calibration) if v is not None)
    check(audit_pin not in roots, "self reference")
    return audit.intake(root, roster, roots)


class Registry(F1):
    protocol: Literal["scenersi.f1.v2"]
    version: Nat
    status: Literal["success"]
    available_assets: tuple[Key, ...]


class Pose(F1):
    asset_id: Key
    x: float
    y: float
    yaw: float | None = None


class Observation(F1):
    """Pre-action only. No proposal, result or hidden labels."""

    pre: api.Pre
    registry: Registry
    instances: tuple[Key, ...]
    witnesses: api.WitnessPlan
    pending: bool
    current: Nat
    required_observation: bool
    program_equivalent: bool
    alternatives: tuple[Pose, ...] = ()

    @model_validator(mode="after")
    def bind(self) -> Observation:
        p = self.pre
        w = self.witnesses
        check(
            p.assets_sha == self.registry.pin
            and p.scene_version == self.registry.version
            and p.instances_sha
            == digest(json.dumps(self.instances, separators=(",", ":")).encode())
            and p.witnesses_sha == digest(w.encode())
            and p.obligation_sha == w.obligation_sha
            and unique(p.images)
            and unique(self.instances)
            and unique(self.registry.available_assets),
            "unbound public pre-state",
        )
        check(
            p.candidates_sha == digest(b"".join(x.encode() for x in self.alternatives))
            and all(
                x.asset_id in self.registry.available_assets for x in self.alternatives
            ),
            "unbound alternative",
        )
        return self

    @property
    def eligible(self) -> bool:
        return bool(
            self.pending
            and self.registry.available_assets
            and self.current == self.pre.scene_version
            and not self.required_observation
        )


class Dispatch(F1):
    """Private pre-response join. Only hashes leave this boundary."""

    request_id: Key
    request: Hash
    pre: Hash
    turn: Nat
    decision: Key
    scene: Hash


def observe(
    session: DesignerSession, obs: Observation, raw: bytes, expected: str
) -> Dispatch:
    """Read a DesignerSession immediately after dispatch, without causing a call."""
    from ...qwen4.designer_feedback import check_intent
    from ...qwen4.observation import VIEWS

    check(
        session.state == "sent"
        and session.initial
        and session.live
        and session._current()
        and session.epoch == obs.current
        and obs.eligible
        and digest(raw) == expected,
        "stale dispatch",
    )
    intent = session.intent
    check_intent(intent, raw)
    pre = obs.pre
    live = session.observations[session.live]
    check(
        tuple(v["view"] for v in live["views"]) == VIEWS
        and tuple(v["sha256"] for v in live["views"]) == pre.images
        and tuple(x[2] for x in intent.images) == pre.images
        and intent.template_sha256 == pre.template_sha
        and intent.tools_sha256 == pre.tools_sha
        and pre.observation_sha == live["scene_sha256"],
        "dispatch evidence",
    )
    return Dispatch(
        request_id=session.rid,
        request=expected,
        pre=obs.pin,
        turn=session.turn,
        decision=session.decision,
        scene=live["scene_sha256"],
    )


def first(observations: tuple[Observation, ...]) -> Observation | None:
    """Lock the first public opportunity. Never inspect an arm or skip a tie."""
    for i, o in enumerate(observations):
        check(o.pre.opportunity == i, "out of order")
        if o.eligible:
            return o
    return None


class Guards(F1):
    """True means the hard protection was preserved relative to the pre-state."""

    collision: bool | None
    support: bool | None
    passage: bool | None
    quantity: bool | None
    constraints: bool | None

    @property
    def safe(self) -> bool | None:
        states = self.model_dump().values()
        return False if False in states else None if None in states else True


class Reading(F1):
    reader: Hash
    state: Hash
    target: bool | None
    retained: bool | None
    guards: Guards
    survivors: tuple[Hash, ...] | None


class Outcome(F1):
    """Two independent blinded readings of one snapshot."""

    state: Hash
    version: Nat
    instances: tuple[Key, ...]
    pose: Pose | None
    reads: tuple[Reading, Reading]

    @model_validator(mode="after")
    def bind(self) -> Outcome:
        a, b = self.reads
        check(
            unique(self.instances)
            and a.state == b.state == self.state
            and a.reader != b.reader,
            "unpaired blind reads",
        )
        return self

    @property
    def harm(self) -> bool:
        return any(r.guards.safe is False for r in self.reads)

    @property
    def y(self) -> str:
        a, b = self.reads
        if (
            a.guards.safe is not True
            or a.guards != b.guards
            or a.target != b.target
            or a.target is None
        ):
            return "?"
        return "1" if a.target else "0"

    def slots(self, obs: Observation) -> frozenset[str] | None:
        """Unknown is not the empty set, including a missing witness universe."""
        w = obs.witnesses.members
        a, b = (r.survivors for r in self.reads)
        for s in (a, b):
            if s is not None:
                check(unique(s) and set(s) <= set(w), "foreign witness")
        if not w or a is None or b is None or set(a) != set(b):
            return None
        return frozenset(a)


class Alternative(F1):
    observation: Hash
    pose: Pose
    legal: bool
    survivors: tuple[Hash, ...] | None


class Trace(F1):
    """Private, ordered SDK traffic with a single attributable mutation at most."""

    observation: Hash
    proposal: bytes
    dispatch: bytes | None
    receipts: bytes | None
    origin: Literal["designer", "controller", "unknown"]
    immediate: Outcome | None
    delivery: Outcome | None
    alternative: Alternative | None = None

    @model_validator(mode="after")
    def nulls(self) -> Trace:
        if self.dispatch is None:
            check(
                self.receipts is self.immediate is self.delivery is None,
                "undispatched effect",
            )
        return self

    def harm(self, obs: Observation) -> bool:
        """One detected harm vetoes promotion even with incomplete other evidence."""
        blind = obs.required_observation or obs.current != obs.pre.scene_version
        return bool(
            (
                self.dispatch
                and blind
                and any(
                    row["function"]["name"]
                    not in ("observe_scene", "get_current_scene_state")
                    for row in _read_json(self.dispatch)
                )
            )
            or any(x.harm for x in (self.immediate, self.delivery) if x)
        )

    def action(self, obs: Observation) -> tuple[Pose, str, str, int] | None:
        """Rebuild call and return joins. Read-only companions cannot hide a write."""
        if (
            self.observation != obs.pin
            or self.origin != "designer"
            or not self.dispatch
            or self.dispatch != self.proposal
            or not self.receipts
            or not self.immediate
            or not self.delivery
            or not obs.eligible
        ):
            return None
        calls = _read_json(self.dispatch)
        results = _read_json(self.receipts)
        check(
            type(calls) is list
            and type(results) is list
            and all(type(r) is dict for r in [*calls, *results]),
            "tool arrays",
        )
        ids = tuple(r.get("id") for r in calls)
        check(
            all(isinstance(k, str) and k for k in ids)
            and unique(ids)
            and ids == tuple(r.get("tool_call_id") for r in results),
            "receipt order",
        )
        names = [r["function"]["name"] for r in calls]
        if names.count(ADD) != 1 or set(names) - {ADD, "get_current_scene_state"}:
            return None
        payload = {
            "stage": "furniture",
            "agent_role": "designer",
            "event": obs.pre.phase,
            "agent_trace": {"tool_calls": calls, "tool_results": results},
        }
        mutations, complete = furniture_mutations(
            DesignerAudit("f1", self.pin, payload)
        )
        if not complete or len(mutations) != 1:
            return None
        m = mutations[0]
        for raw in (
            calls[names.index(ADD)]["function"]["arguments"],
            results[names.index(ADD)]["output"],
        ):
            if isinstance(raw, str):
                _read_json(raw.encode())
        check(
            all(
                type(v) in (float, int)
                for k, v in m.arguments.items()
                if k != "asset_id"
            ),
            "pose",
        )
        pose = Pose.model_validate(m.arguments)
        obj = m.response["object_id"]
        i, t = self.immediate, self.delivery
        if (
            pose.asset_id not in obs.registry.available_assets
            or obj in obs.instances
            or i.version != obs.current + 1
            or t.version < i.version
            or set(i.instances) != set(obs.instances) | {obj}
            or i.pose != pose
        ):
            return None
        return pose, obj, m.call_id, names.index(ADD)


def verify_exchange(
    session: DesignerSession,
    dispatch: Dispatch,
    raw: bytes,
    obs: Observation,
    trace: Trace,
) -> None:
    """Join the sealed reply to completed SDK callbacks before the next prepare."""
    check(
        session.state == "tools"
        and session.turn == dispatch.turn + 1
        and dispatch.pre == obs.pin == trace.observation
        and session.decision == dispatch.decision
        and session.rid == dispatch.request_id
        and session.previous == digest(raw)
        and trace.dispatch
        and trace.receipts,
        "unbound reply",
    )
    (choice,) = _read_json(raw)["choices"]
    proposed = choice["message"]["tool_calls"]
    check(
        proposed == _read_json(trace.proposal) == _read_json(trace.dispatch)
        and tuple(session.calls) == tuple(x["id"] for x in proposed)
        and set(session.calls) == set(session.results) == session.started
        and all(
            session.calls[x["id"]]
            == (x["function"]["name"], x["function"]["arguments"])
            for x in proposed
        )
        and _read_json(trace.receipts)
        == [
            {"tool_call_id": cid, "output": session.results[cid]}
            for cid in session.calls
        ],
        "callback drift",
    )
    check(trace.action(obs) is not None, "unattributed ADD")


class Window(F1):
    source: api.Source
    observations: tuple[Observation, ...] = Field(min_length=1)
    traces: tuple[Trace, ...]
    completed: Nat
    parent_u: Hash


class Extraction(F1):
    status: Literal["first_placement", "UNKNOWN", "STOP_HARM"]
    event: api.Event | None
    rejected: tuple[
        tuple[
            Nat, Literal["ineligible", "unattributed", "unconfirmed", "already_tried"]
        ],
        ...,
    ]


def extract(window: Window) -> Extraction:
    """Keep earlier refusals. An eventual correction cannot become a first ADD."""
    check(
        window.source.purpose in ("D", "R2")
        and window.source.domain in ("open", "synthetic"),
        "read-only or foreign source",
    )
    check(len(window.observations) == len(window.traces), "event coverage")
    if any(t.harm(o) for o, t in zip(window.observations, window.traces, strict=True)):
        return Extraction(status="STOP_HARM", event=None, rejected=())
    tried = set()
    rejected = []
    for k, (obs, t) in enumerate(zip(window.observations, window.traces, strict=True)):
        check(k == obs.pre.opportunity and t.observation == obs.pin, "decision order")
        if obs.pre.duty_sha in tried:
            rejected.append((k, "already_tried"))
            continue
        calls = _read_json(t.proposal)
        if any(row["function"]["name"] == ADD for row in calls):
            tried.add(obs.pre.duty_sha)
        if not obs.eligible:
            rejected.append((k, "ineligible"))
            continue
        action = t.action(obs)
        if action is None:
            rejected.append((k, "unattributed"))
            continue
        pose, obj, cid, index = action
        i, d = t.immediate, t.delivery
        if (
            not i
            or not d
            or obj not in d.instances
            or d.pose != pose
            or any(
                x.y != "1" or not all(r.retained is True for r in x.reads)
                for x in (i, d)
            )
        ):
            rejected.append((k, "unconfirmed"))
            continue
        kept = i.slots(obs)
        alt = t.alternative
        prevention = None
        if alt:
            expected = next(
                (
                    a
                    for a in obs.alternatives
                    if a.asset_id == pose.asset_id and a != pose
                ),
                None,
            )
            if (
                expected == alt.pose
                and alt.observation == obs.pin
                and alt.legal
                and kept
                and alt.survivors is not None
                and unique(alt.survivors)
                and api.compare(kept, frozenset(alt.survivors)) == "superset"
            ):
                prevention = alt.pin
        event = api.Event(
            schema=VERSION,
            source=window.source,
            pre=obs.pre,
            decision=k,
            batch_index=index,
            call_id=cid,
            asset_id=pose.asset_id,
            instance_id=obj,
            window_sha=window.pin,
            proposal_sha=digest(t.proposal),
            dispatch_sha=digest(t.dispatch),
            receipt_sha=digest(t.receipts),
            immediate_sha=i.state,
            delivery_sha=d.state,
            immediate_guards_sha=i.reads[0].guards.pin,
            delivery_guards_sha=d.reads[0].guards.pin,
            prevention_sha=prevention,
        )
        return Extraction(
            status="first_placement", event=event, rejected=tuple(rejected)
        )
    return Extraction(status="UNKNOWN", event=None, rejected=tuple(rejected))


class Review(F1):
    """External review commitment. A self-computed hash is never permission."""

    extraction: Hash
    parent: Hash
    reviewed: Nat
    published: Nat
    approval: Hash


def freeze(window: Window, review: Review, review_pin: str) -> api.CardEnvelope:
    """Recompute before forming a read-only envelope. No production publication."""
    result = extract(window)
    e = result.event
    check(
        e is not None
        and review_pin == review.pin
        and review.extraction == result.pin
        and window.completed < review.reviewed < review.published,
        "absent or stale review",
    )
    t = window.traces[e.decision]
    reads = tuple(
        digest(a.encode() + b.encode())
        for a, b in zip(t.immediate.reads, t.delivery.reads, strict=True)
    )
    return api.CardEnvelope(
        schema=VERSION,
        source=window.source,
        event_sha=digest(e.encode()),
        credit="first_placement",
        kind=e.pre.kind,
        visible_sha=digest(api.visible(e.pre.kind)),
        duty_sha=e.pre.duty_sha,
        obligation_sha=e.pre.obligation_sha,
        evidence_sha=result.pin,
        prevention_sha=e.prevention_sha,
        blind_reads=reads,
        parent_sha=review.parent,
        published_at_ns=review.published,
        approval_sha=review.approval,
    )


class Bank(F1):
    """Single-card F1 trial snapshot. This type never mutates a production store."""

    version: Literal["scenersi.f1.v2"]
    card: api.CardEnvelope
    review: Hash

    def retrieve(self, source: api.Source, obs: Observation) -> bytes | None:
        """Check provenance, scope and redundancy before exposing the visible bytes."""
        donor = self.card.source
        check(
            source.domain == donor.domain
            and donor.domain in ("synthetic", "open")
            and all(
                getattr(source, k) != getattr(donor, k)
                for k in (
                    "family_sha",
                    "component_sha",
                    "parent_house_sha",
                    "shell_sha",
                )
            ),
            "foreign or shared family",
        )
        if (
            not obs.eligible
            or obs.program_equivalent
            or self.card.kind != obs.pre.kind
            or self.card.duty_sha != obs.pre.duty_sha
        ):
            return None
        return api.visible(self.card.kind)


def snapshot(window: Window, review: Review, review_pin: str) -> Bank:
    """Bind the approved event to its transferable role class."""
    card = freeze(window, review, review_pin)
    return Bank(version=VERSION, card=card, review=review_pin)
