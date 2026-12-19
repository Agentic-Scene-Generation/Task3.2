"""F1 immutable decision evidence. No agent, service, assignment or dataset I/O."""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field, model_validator

from ...memory import experience_v2 as api
from ...memory.placement_execution import DesignerAudit, _same_xy, furniture_mutations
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

    def same_decision(self, other: Pose) -> bool:
        """Omitted yaw executes as zero degrees, without creating a label."""
        return (
            self.asset_id == other.asset_id
            and self.x == other.x
            and self.y == other.y
            and same_angle(self.yaw or 0.0, other.yaw or 0.0)
        )


def same_angle(a: float, b: float) -> bool:
    """Compare rotations modulo turns, allowing only floating point wrap error."""
    return api.same_pose((0.0, 0.0, a), (0.0, 0.0, b))


class Measured(Pose):
    """A full native transform, never reconstructed from requested defaults."""

    yaw: float
    z: float
    roll: float
    pitch: float


class Instance(F1):
    """Canonical transform and asset as read from the native registry."""

    identity: Key
    asset: Key
    matrix: tuple[float, ...] = Field(min_length=16, max_length=16)
    scale: float = Field(gt=0)


class Snapshot(F1):
    """Immutable raw evidence shared by the readers, never inferred from a tool result."""

    version: Nat
    state: Hash
    objects: tuple[Instance, ...]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(item.identity for item in self.objects)

    def changes(self, other: Snapshot) -> tuple[str, ...]:
        """Additions, removals, transforms, scales and asset substitutions."""
        a, b = ({o.identity: o for o in s.objects} for s in (self, other))
        return tuple(sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)))


class Write(F1):
    """A consecutive native callback. Even a no-op needs two complete frames."""

    version: Nat
    call_id: Key
    affected: tuple[Key, ...]
    before: Snapshot
    after: Snapshot

    @model_validator(mode="after")
    def validate_delta(self) -> Write:
        check(
            self.after.version == self.version == self.before.version + 1
            and all(
                unique(s.ids) and tuple(sorted(s.ids)) == s.ids
                for s in (self.before, self.after)
            )
            and self.affected == self.before.changes(self.after)
            and (
                bool(self.affected)
                or self.before.model_copy(update={"version": self.version}).encode()
                == self.after.encode()
            ),
            "invalid callback evidence",
        )
        return self


def view_pin(
    instances: tuple[str, ...],
    state: str,
    epoch: int,
    registry: str,
    images: tuple[str, ...],
    geometry: str | None = None,
) -> str:
    """Bind both camera receipts to a single scene revision and catalog."""
    return digest(
        json.dumps(
            [instances, state, epoch, registry, images, geometry], separators=(",", ":")
        ).encode()
    )


class Observation(F1):
    """Pre-action only. No proposal, result or hidden labels."""

    pre: api.Pre
    geometry: Hash | None = None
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
            == view_pin(
                self.instances,
                p.observation_sha,
                p.scene_version,
                p.assets_sha,
                p.images,
                self.geometry,
            )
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
    instance_id: Key | None = None
    pose: Measured | None
    serializer: Literal["native", "xy4"] = "native"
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

    def matches(self, obj: str, actual: Measured) -> bool:
        """Allow four-place XY serialization only when it reproduces both bytes' values."""
        p = self.pose
        if (
            not p
            or self.instance_id != obj
            or obj not in self.instances
            or p.asset_id != actual.asset_id
        ):
            return False
        xy = (p.x, p.y)
        ref = (actual.x, actual.y)
        exact = (
            xy == ref
            if self.serializer == "native"
            else (xy == tuple(round(x, 4) for x in ref) and _same_xy(xy, ref))
        )
        return (
            exact
            and p.z == actual.z
            and all(
                same_angle(getattr(p, k), getattr(actual, k))
                for k in ("yaw", "roll", "pitch")
            )
        )

    @property
    def harm(self) -> bool:
        return (
            api.protection_status(
                tuple(r.guards.safe for r in self.reads), incomplete=False
            )
            == "STOP_HARM"
        )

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
    subsequent: tuple[Write, ...] | None = None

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
        if any(x.harm for x in (self.immediate, self.delivery) if x):
            return True
        blind = obs.required_observation or obs.current != obs.pre.scene_version
        return bool(
            self.dispatch
            and blind
            and any(
                row["function"]["name"]
                not in (
                    "observe_scene",
                    "get_current_scene_state",
                    "list_available_assets",
                )
                for row in _read_json(self.dispatch)
            )
        )

    def action(self, obs: Observation) -> tuple[Pose, str, str, int] | None:
        """Only unchanged native proposals can earn Designer credit."""
        if self.origin != "designer" or self.dispatch != self.proposal:
            return None
        return self.execution(obs)

    def execution(
        self, obs: Observation, *, final: bool = True
    ) -> tuple[Pose, str, str, int] | None:
        """Reconcile the actual callback independently of model attribution."""
        if (
            self.observation != obs.pin
            or not self.dispatch
            or not self.receipts
            or not self.immediate
            or (final and not self.delivery)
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
        if not ids or any(
            not isinstance(r.get("function"), dict)
            or not isinstance(r["function"].get("name"), str)
            or r.get("type", "function") != "function"
            for r in calls
        ):
            return None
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
        result = m.response
        obj = result["object_id"]
        pos, rot = result.get("position"), result.get("rotation")
        if (
            result.get("has_geometry") is not True
            or result.get("error_type") is not None
            or result.get("asset_id") != pose.asset_id
            or not isinstance(pos, dict)
            or not isinstance(rot, dict)
            or set(pos) != {"x", "y", "z"}
            or set(rot) != {"roll", "pitch", "yaw"}
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in (*pos.values(), *rot.values())
            )
        ):
            return None
        actual = Measured(asset_id=pose.asset_id, **pos, **rot)
        i, t = self.immediate, self.delivery
        if (
            pose.asset_id not in obs.registry.available_assets
            or obj in obs.instances
            or i.version != obs.current + 1
            or set(i.instances) != set(obs.instances) | {obj}
            or not i.matches(obj, actual)
        ):
            return None
        if final:
            writes = self.subsequent
            if (
                not t.matches(obj, actual)
                or writes is None
                or not (set(t.instances) ^ set(i.instances))
                <= {k for w in writes for k in w.affected}
                or t.version != i.version + len(writes)
                or (not writes and (t.state != i.state or t.instances != i.instances))
                or (
                    writes
                    and (
                        (writes[0].before.state, writes[0].before.ids)
                        != (i.state, i.instances)
                        or (writes[-1].after.state, writes[-1].after.ids)
                        != (t.state, t.instances)
                        or any(
                            a.after != b.before for a, b in itertools.pairwise(writes)
                        )
                    )
                )
                or not unique((m.call_id, *(w.call_id for w in writes)))
                or any(
                    w.version != v or obj in w.affected or not unique(w.affected)
                    for v, w in enumerate(writes, i.version + 1)
                )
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
    check(
        trace.origin == "designer"
        and trace.proposal == trace.dispatch
        and trace.execution(obs, final=trace.delivery is not None) is not None,
        "unattributed ADD",
    )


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
    locked = first(window.observations)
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
        if not obs.eligible or obs != locked:
            rejected.append((k, "ineligible"))
            continue
        # A historical D packet may contain a real ADD beside a state read.
        # Preserve its attempted duty, but never credit it as a standalone action.
        if window.source.purpose == "D" and len(calls) != 1:
            rejected.append((k, "unattributed"))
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
            # A lossy XY serializer must not create a counterfactual that
            # coincides with the unrounded action recorded by the tool.
            receipt = _read_json(t.receipts)[index]["output"]
            if isinstance(receipt, str):
                receipt = _read_json(receipt.encode())
            measured = Measured(
                asset_id=pose.asset_id, **receipt["position"], **receipt["rotation"]
            )
            expected = next(
                (
                    a
                    for a in obs.alternatives
                    if a.asset_id == pose.asset_id and not a.same_decision(pose)
                ),
                None,
            )
            if (
                expected == alt.pose
                and i.pose is not None
                and not alt.pose.same_decision(i.pose)
                and not alt.pose.same_decision(measured)
                and alt.observation == obs.pin
                and alt.legal
                and kept
                and alt.survivors is not None
                and set(alt.survivors) <= set(obs.witnesses.members)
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


def joint_member(objects: tuple[Instance, ...]) -> str:
    """Commit to a complete simultaneous placement, independent of assigned instance IDs."""
    check(bool(objects), "empty joint option")
    poses = sorted((o.asset, o.scale, o.matrix) for o in objects)
    return digest(
        json.dumps(
            ["joint-world-v1", poses], allow_nan=False, separators=(",", ":")
        ).encode()
    )


class UseAudit(F1):
    """Transferability of one sealed event. Never an authorization or a new score."""

    window: Hash
    status: Literal[
        "NO_EVENT",
        "ACCESS",
        "MISSING",
        "CONFLICT",
        "FOREIGN",
        "NO_SPACE",
        "DRIFT",
        "MANUAL",
        "CONSUMED",
        "ELIGIBLE",
    ]
    instant: tuple[Hash, ...] | None = None
    delivery: tuple[Hash, ...] | None = None
    writes: tuple[Hash, ...] = ()
    consumed: Hash | None = None


def audit_use(window: Window) -> UseAudit:
    """Audit both witness sets in the original universe, even after a successful ADD."""
    result = extract(window)
    if result.event is None:
        return UseAudit(window=window.pin, status="NO_EVENT")
    index = result.event.decision
    obs, trace = window.observations[index], window.traces[index]
    if obs.pre.kind == "access":
        return UseAudit(window=window.pin, status="ACCESS")
    i, d = trace.immediate, trace.delivery
    errors = []
    slots = []
    for out in (i, d):
        try:
            kept = out.slots(obs)
        except ValueError:
            errors.append("FOREIGN")
            kept = None
        else:
            if kept is None:
                errors.append(
                    "MISSING"
                    if not obs.witnesses.members
                    or any(r.survivors is None for r in out.reads)
                    else "CONFLICT"
                )
        slots.append(None if kept is None else tuple(sorted(kept)))
    start, end = slots
    writes = trace.subsequent
    evidence = {
        "window": window.pin,
        "instant": start,
        "delivery": end,
        "writes": tuple(w.pin for w in writes),
    }
    if {r.reader for r in i.reads} != {r.reader for r in d.reads}:
        errors.append("FOREIGN")
    if errors:
        return UseAudit(
            status="FOREIGN" if "FOREIGN" in errors else errors[0], **evidence
        )
    if not start:
        return UseAudit(status="NO_SPACE", **evidence)
    # extract already checks adjacency, IDs, poses and every call. A signed
    # candidate can only be consumed by exact, persistent native additions.
    added = []
    for w in writes:
        if not w.affected:
            continue
        if set(w.affected) != set(w.after.ids) - set(w.before.ids):
            return UseAudit(status="MANUAL", **evidence)
        added.extend(x for x in w.after.objects if x.identity in w.affected)
    if added:
        member = joint_member(tuple(added))
        if (
            member in start
            and member not in end
            and set(end) < set(start)
            and i.state != d.state
        ):
            return UseAudit(status="CONSUMED", consumed=member, **evidence)
        return UseAudit(status="MANUAL", **evidence)
    return UseAudit(
        status="ELIGIBLE" if start == end and i.state == d.state else "DRIFT",
        **evidence,
    )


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
    check(
        audit_use(window).status in {"ACCESS", "ELIGIBLE", "CONSUMED"},
        "unverified experience use",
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
        applicability=e.pre.context.applicability if e.pre.context else None,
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
            or api.select_history(obs.pre, source, (self.card,)) is None
        ):
            return None
        return api.visible(self.card.kind)


def snapshot(window: Window, review: Review, review_pin: str) -> Bank:
    """Bind the approved event to its transferable role class."""
    card = freeze(window, review, review_pin)
    return Bank(version=VERSION, card=card, review=review_pin)


class Interval(F1):
    """A parallel count only. This type cannot become a card, review or grant."""

    window: Hash
    status: Literal[
        "NO_OPPORTUNITY",
        "STOP_HARM",
        "UNKNOWN",
        "CHANGED",
        "ENDED",
        "FIRST_WRITE_SUCCESS",
    ]
    first_ready: Nat | None
    attempted: Nat | None
    eligible_for_training: Literal[False] = False


def first_attempt(
    window: Window,
    turns: tuple[int, ...],
    immediate_pins: tuple[str, ...],
    attempted: int | None,
) -> Interval:
    """Reconcile the sealed prefix, without altering the locked first-decision result."""
    obs, traces = window.observations, window.traces
    start = first(obs)
    check(
        len(obs) == len(traces) == len(turns) == len(immediate_pins)
        and tuple(sorted(set(turns))) == turns,
        "unbound interval",
    )
    opening = turns[start.pre.opportunity] if start else None

    def report(status: str) -> Interval:
        return Interval(
            window=window.pin, status=status, first_ready=opening, attempted=attempted
        )

    if any(t.harm(o) for o, t in zip(obs, traces, strict=True)):
        return report("STOP_HARM")
    if not start:
        return report("NO_OPPORTUNITY")

    # Only time/history and opportunity ordinal may differ between read-only turns.
    def frozen(o: Observation) -> bytes:
        pre = o.pre.model_copy(
            update={"opportunity": 0, "history_sha": start.pre.history_sha}
        )
        return o.model_copy(update={"pre": pre}).encode()

    seen = set()
    for i, (turn, o, t, pin) in enumerate(
        zip(turns, obs, traces, immediate_pins, strict=True)
    ):
        if (
            t.observation != o.pin
            or o.pre.opportunity != i
            or t.model_copy(update={"delivery": None, "subsequent": None}).pin != pin
            or t.origin != "designer"
            or t.dispatch != t.proposal
            or not t.receipts
        ):
            return report("UNKNOWN")
        calls = _read_json(t.proposal)
        receipts = _read_json(t.receipts)
        if (
            not isinstance(calls, list)
            or not isinstance(receipts, list)
            or len(calls) != len(receipts)
            or not all(isinstance(v, dict) for v in calls + receipts)
        ):
            return report("UNKNOWN")
        if turn >= opening and (
            not o.eligible
            or frozen(o) != frozen(start)
            or (turn > opening and turns[i - 1] + 1 != turn)
        ):
            return report("CHANGED")
        if not calls:
            return report("ENDED" if attempted is None else "UNKNOWN")
        if len(calls) != 1:
            return report("UNKNOWN")
        call = calls[0]
        receipt = receipts[0]
        cid = call.get("id")
        if (
            not isinstance(cid, str)
            or not cid
            or cid in seen
            or not isinstance(call.get("function"), dict)
            or receipt.get("tool_call_id") != cid
            or not receipt.get("output")
        ):
            return report("UNKNOWN")
        seen.add(cid)
        name = call["function"].get("name")
        if name in (
            "list_available_assets",
            "get_current_scene_state",
            "observe_scene",
        ):
            if (
                turn == attempted
                or t.immediate
                or t.delivery
                or t.subsequent is not None
            ):
                return report("UNKNOWN")
            if name != "observe_scene":
                value = receipt["output"]
                if isinstance(value, str):
                    try:
                        value = _read_json(value.encode())
                    except ValueError:
                        return report("UNKNOWN")
                if not isinstance(value, dict) or value.get("success") is not True:
                    return report("UNKNOWN")
            continue
        if turn != attempted or turn < opening or name != ADD:
            return report("UNKNOWN")
        # A failed first ADD consumes the interval. Never scan for a later winner.
        if t.action(o) and all(
            frame.y == "1" and all(r.retained is True for r in frame.reads)
            for frame in (t.immediate, t.delivery)
        ):
            return report("FIRST_WRITE_SUCCESS")
        return report("UNKNOWN")
    return report("ENDED" if attempted is None else "UNKNOWN")
