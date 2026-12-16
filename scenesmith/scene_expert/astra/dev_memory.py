"""B-only development evidence. No production bank, ranking or training import."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from .bank import EMPTY, EXTEND, GUIDE, REDUCE, geometry_program
from .campaign_budget import Frozen, Pin
from .oriented import assess
from .responses_wire import digest, require, sha

PROTECTIONS = (
    "workbench_window",
    "cabinet_door",
    "passage",
    "downstream_support",
    "collision",
)

Kind = Literal["first_placement", "net_repair"]
Event = Literal["request_initial_design", "request_design_change"]


# An order is an information-gathering choice, never a signed displacement.
READ_FIRST = (
    "Before deciding whether to move or keep the subject, request the current "
    "scene state and compare neighboring footprints with the door approach."
)
PLACE_FIRST = (
    "Before deciding whether to place the subject, request the current scene "
    "state and compare neighboring footprints with the door approach."
)
ACCESS = "check_reachability"
ACCESS_FIRST = (
    "Before deciding whether to keep or move the subject, check reachability "
    "and review the door approach alongside neighboring footprints."
)
READ = "get_current_scene_state"
MOVE = "move_furniture_tool"
ADD = "add_furniture_to_scene_tool"


class PublicOptions(Frozen):
    """Available inspection orders, constrained before seeing either reply."""

    orders: list[Literal["read_first", "access_first", "use_views"]]
    door_observed: bool
    support_observed: bool
    neighbor_observed: bool
    state_already_checked: bool
    tools: list[str]
    access_already_checked: bool = False


def offsets(anchor: list, subject: list, front: list) -> tuple[float, float]:
    """Boundary separation and signed transverse centre offset of visible footprints."""
    require(len(front) == 2 and all(math.isfinite(x) for x in front), "front")
    length = math.hypot(*front)
    require(0 < length < math.inf, "degenerate front")
    x, y = (a / length for a in front)

    def span(poly: list, u: float, v: float) -> tuple[float, float]:
        require(len(poly) >= 3, "missing footprint")
        projected = [a * u + b * v for a, b in poly]
        require(
            all(map(math.isfinite, projected)) and min(projected) < max(projected),
            "unknown projection",
        )
        return min(projected), max(projected)

    left = span(anchor, -y, x)
    right = span(subject, -y, x)
    return (
        span(subject, x, y)[0] - span(anchor, x, y)[1],
        (sum(right) - sum(left)) / 2,
    )


class Observation(Frozen):
    """Only information available before the first irreversible tool call."""

    subject_unique: bool
    anchor_unique: bool
    visible_front: bool | None
    geometry_complete: bool
    safe: bool
    front_gap: float | None
    lateral_offset: float | None
    min_gap: float | None
    max_gap: float | None
    options: PublicOptions | None = None

    def permits(self, kind: str) -> bool:
        """Ordering needs observed bindings. Directional moves also need a visible front."""
        if not (
            self.subject_unique
            and self.anchor_unique
            and self.geometry_complete
            and self.safe
        ):
            return False
        if kind == "first_placement":
            return self.visible_front is True
        return (
            self.visible_front is True
            and self.front_gap is not None
            and self.lateral_offset is not None
            and (
                self.min_gap is not None
                and self.max_gap is not None
                and 0 <= self.min_gap <= self.max_gap
            )
        )

    def program(self) -> str:
        return geometry_program(self.model_dump())


class Reading(Frozen):
    """Independent anonymous readings of the native return and final house."""

    reader: Pin
    immediate: Pin
    delivery: Pin
    immediate_pass: bool | None
    delivery_pass: bool | None
    protected: bool | None


class Review(Frozen):
    """A pair of independently pinned reviews, never inferred from response text."""

    evidence: Pin
    readers: tuple[Reading, Reading]

    def verdict(self) -> bool | None:
        a, b = self.readers
        if a.reader == b.reader or a.model_dump(exclude={"reader"}) != b.model_dump(
            exclude={"reader"}
        ):
            return None
        if None in (a.immediate_pass, a.delivery_pass, a.protected):
            return None
        return a.delivery_pass and a.protected


class Card(Frozen):
    """Only the procedure leaves the private evidence store."""

    kind: Kind
    instruction: str
    evidence: Pin
    control_supported: bool

    @model_validator(mode="after")
    def reviewed_vocabulary(self) -> Card:
        """Reject answer leakage and mismatched procedural labels."""
        # Load archived directional stimuli for diagnosis, never project them.
        options = (
            {READ_FIRST, ACCESS_FIRST, EXTEND, REDUCE}
            if self.kind == "net_repair"
            else {PLACE_FIRST}
        )
        require(
            self.instruction in options
            and (not self.control_supported or self.kind == "net_repair"),
            "outside reviewed vocabulary",
        )
        return self

    @property
    def event(self) -> str:
        return (
            "request_design_change"
            if self.kind == "net_repair"
            else "request_initial_design"
        )


def project(
    card: Card, observation: Observation, public_options: PublicOptions | None
) -> Literal["unknown", "conflict", "redundant", "eligible"]:
    """Apply the same strict subset test at selection, reception and emission."""
    o, p = observation, public_options
    if (
        not o.permits(card.kind)
        or not p
        or not (p.door_observed and p.support_observed and p.neighbor_observed)
    ):
        return "unknown"
    action = MOVE if card.kind == "net_repair" else ADD
    if action not in p.tools or not p.orders:
        return "unknown"
    if card.instruction in (EXTEND, REDUCE):
        if (o.front_gap < o.min_gap and card.instruction == REDUCE) or (
            o.front_gap > o.max_gap and card.instruction == EXTEND
        ):
            return "conflict"
        return "redundant"
    feasible = set(p.orders)
    if READ not in p.tools:
        feasible.discard("read_first")
    if ACCESS not in p.tools:
        feasible.discard("access_first")
    if not feasible:
        return "unknown"
    access = card.instruction == ACCESS_FIRST
    if p.access_already_checked if access else p.state_already_checked:
        return "redundant"
    preferred = feasible & ({"access_first"} if access else {"read_first"})
    if not preferred:
        return "conflict"
    return "eligible" if preferred < feasible else "redundant"


def witnessed_order(
    rows: list[dict], seq: int, run: str, arm: str, kind: str, *, tool: str = READ
) -> bool:
    """A successful read must immediately precede the credited, same-state write."""
    from .audit import _reply

    if seq < 2:
        return False
    try:
        seen, ((start, pre, post, end),) = _reply(rows, seq - 1, run, arm)
        used, ((action, before, _, _),) = _reply(rows, seq, run, arm)
    except (ValueError, KeyError, IndexError):
        return False
    return bool(
        seen["decision"] == used["decision"]
        and tool in (READ, ACCESS)
        and start["name"] == tool
        and end.get("read_success") is True
        and pre["state"] == post["state"] == before["state"]
        and [start["call_id"], end["result"]] in used["feedback"]
        and action["name"] == (MOVE if kind == "net_repair" else ADD)
        and used["event"]
        == (
            "request_design_change"
            if kind == "net_repair"
            else "request_initial_design"
        )
    )


def _source_order(event: dict, kind: str, obs: Observation) -> str:
    import sqlite3
    from contextlib import closing
    from .responses_wire import Ledger

    path = Path(event["archive"]) / "wire.db"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = Ledger.records(db)
    require(digest(rows) == event["ledger"], "changed trajectory")
    if (path.parent.parent / "campaign.db").exists():
        # Project the choice *before* the read, not after discovering the write.
        candidate = [
            r
            for r in rows
            if r["kind"] == "sent" and r["seq"] == event["group"]["seq"] - 1
        ]
        if not candidate or candidate[0].get("public_sha") != digest(obs.model_dump()):
            return ""
    if kind == "net_repair" and witnessed_order(
        rows, event["group"]["seq"], event["run"], event["arm"], kind, tool=ACCESS
    ):
        return ACCESS_FIRST
    if not witnessed_order(
        rows, event["group"]["seq"], event["run"], event["arm"], kind
    ):
        return ""
    return READ_FIRST if kind == "net_repair" else PLACE_FIRST


def select_card(
    events: list[dict], reviews: list[Review], *, arm: str, approved: str
) -> Card | None:
    """Choose the earliest reviewed repair, then the earliest witnessed order.

    The independent pin covers all events, pre-action readings and keep controls.
    A successful move alone cannot justify a causal repair claim.
    """
    require(
        arm in ("X", "M")
        and approved == digest([arm, events, [r.model_dump() for r in reviews]]),
        "unreviewed evidence",
    )
    first = None
    last = 0
    for row, review in zip(events, reviews, strict=True):
        event = row["event"]
        seq = event["group"]["seq"]
        require(
            event["arm"] == arm
            and event["split"] == "development"
            and seq > last
            and review.evidence == digest(event),
            "unbound or unordered evidence",
        )
        last = seq
        evidence = {frame["phase"]: frame["pin"] for frame in event["frames"]}
        require(
            review.readers[0].immediate == evidence.get("runner")
            and review.readers[0].delivery == evidence.get("final"),
            "unbound blind states",
        )
        obs = Observation.model_validate(row["public"])
        if review.verdict() is not True or not review.readers[0].immediate_pass:
            continue
        reading = assess(event)
        if (
            reading["credit"] not in ("net_repair", "first_placement")
            or not reading["Y"]
        ):
            continue
        if not set(PROTECTIONS) <= set(event["guards"]):
            continue
        step = _source_order(event, reading["credit"], obs)
        if not step:
            continue
        # The control must match the pre-state, policy, seed, budget and blind delivery.
        keep = row.get("keep")
        causal = False
        if keep is not None:
            control = Review.model_validate(keep["review"])
            causal = (
                reading["credit"] == "net_repair"
                and keep["action"] == "hold"
                and set(row["protocol"]) == {"policy", "seed", "budget", "config"}
                and keep["protocol"] == row["protocol"]
                and control.readers[0].immediate == keep["trace"]["immediate"]
                and control.readers[0].delivery == keep["trace"]["delivery"]
                and keep["pre"] == event["calls"][0]["pre"]
                and control.evidence == digest(keep["trace"])
                and control.verdict() is False
                and control.readers[0].protected is True
            )
        card = Card(
            kind=reading["credit"],
            instruction=step,
            evidence=digest([row, review.model_dump()]),
            control_supported=causal,
        )
        if project(card, obs, obs.options) != "eligible":
            continue
        if card.kind == "net_repair":
            return card
        if first is None:
            first = card
    return first


class Opportunity(Frozen):
    """One observed event, before its potential action. No future state fields."""

    index: int
    event: Event
    pre: Pin
    observation: Observation
    already_placed: bool
    indivisible_batch: bool


def first_opportunity(card: Card, stream: list[Opportunity]) -> Opportunity | None:
    """Consume the ordered public prefix. Never choose a later better-looking fork."""
    for index, item in enumerate(stream):
        require(item.index == index, "missing earlier event")
        o = item.observation
        if card.kind == "first_placement" and (
            item.already_placed or item.indivisible_batch
        ):
            return None
        if item.event != card.event or item.indivisible_batch:
            continue
        if card.kind == "net_repair" and not item.already_placed:
            continue
        if project(card, o, o.options) != "eligible":
            continue
        return item
    return None


def slots(card: Card, point: Opportunity) -> dict[str, str]:
    """Geometry is shared. No identifiers, private metadata, coordinates or answers."""
    require(
        point.event == card.event
        and point.already_placed == (card.kind == "net_repair")
        and not point.indivisible_batch
        and project(card, point.observation, point.observation.options) == "eligible",
        "redundant card",
    )
    program = point.observation.program()
    base = program + ("" if GUIDE in program else " " + GUIDE) + "\n"
    neutral = {
        READ_FIRST: "Consider the current observations carefully and review all the stated requirements before deciding exactly how to proceed in the present scene.",
        PLACE_FIRST: "Consider the current observations carefully and review all the stated requirements before deciding how to proceed in this present scene.",
        ACCESS_FIRST: "Consider the current observation carefully and review all the stated requirements before deciding how to proceed in the present scene.",
    }[card.instruction]
    # UTF-8 equality is verifiable locally. Token matching needs actual usage.
    require(
        len(neutral.encode()) == len(card.instruction.encode()), "unmatched control"
    )
    return {"P": base + neutral, "M": base + card.instruction}


class Version(Frozen):
    """Only immutable development events. A NOOP never starts Y."""

    development_only: Literal[True]
    training: Literal[False]
    official_test: Literal[False]
    arm: Literal["X", "M"]
    provenance: Literal["synthetic", "reviewed_native"] = "synthetic"
    parent: Pin
    review: Pin
    card: Card | None
    reason: Literal["accepted", "no_transfer", "no_increment"]


def publish(
    root: Path, v: Version, *, approved: str, branches: dict[str, Review] | None = None
) -> str:
    """Atomic create-if-absent. The frozen M branch alone may contribute a next event."""
    require(
        root.name == "b461_dev_cycle_v1" and root.resolve() == root.absolute(),
        "not an isolated bank",
    )
    proof = {k: r.model_dump() for k, r in (branches or {}).items()}
    require(
        approved == digest([v.model_dump(), proof])
        and (v.card is None) == (v.reason != "accepted"),
        "unapproved development event",
    )
    if v.arm == "X":
        require(
            v.parent == EMPTY and not branches and v.reason != "no_increment",
            "cold version",
        )
    else:
        base = read_version(root, v.parent)
        require(
            base.card is not None
            and base.provenance == v.provenance
            and v.reason != "no_transfer"
            and branches
            and set(branches) == {"M", "P"}
            and branches["M"].evidence != branches["P"].evidence
            and all(b.verdict() is not None for b in branches.values()),
            "missing paired review",
        )
        if v.card:
            require(
                v.card.instruction != base.card.instruction
                and branches["M"].verdict() is True
                and branches["M"].readers[0].immediate_pass
                and v.review == branches["M"].evidence,
                "not a new verified M record",
            )
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = json.dumps(v.model_dump(), sort_keys=True, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.link(out.name, root / (v.arm + ".json"))
    finally:
        Path(out.name).unlink()
    return sha(data)


def read_version(root: Path, pin: str) -> Version:
    """Read X by externally frozen identity. No mutable latest pointer."""
    path = root / "X.json"
    require(
        root.name == "b461_dev_cycle_v1" and path.resolve() == path.absolute(),
        "foreign bank",
    )
    b = path.read_bytes()
    require(sha(b) == pin, "changed bank")
    v = Version.model_validate_json(b)
    require(v.parent == EMPTY and v.arm == "X", "bad parent")
    return v


def reviewed_version(
    events: list[dict],
    reviews: list[Review],
    *,
    arm: str,
    parent: Version | None,
    parent_pin: str,
    approved: str,
    source_spec: dict,
    paired: dict[str, Review] | None = None,
) -> Version:
    """Project the independently sealed timeline into at most one isolated record."""
    require(
        events
        and len(events) == len(reviews)
        and len({(e["event"]["run"], e["event"]["ledger"]) for e in events}) == 1
        and all(
            e["event"]["complete"] is True
            and e["event"]["spec"] == source_spec
            and e["event"]["scene_passed"] is True
            for e in events
        ),
        "unsealed delivery",
    )
    card = select_card(events, reviews, arm=arm, approved=approved)
    if arm == "X":
        require(
            parent is None and parent_pin == EMPTY and not paired,
            "invalid cold ancestry",
        )
        proof = approved
    else:
        require(
            parent
            and parent.card
            and parent.arm == "X"
            and parent.provenance == "reviewed_native"
            and parent_pin
            == sha(
                json.dumps(
                    parent.model_dump(), sort_keys=True, allow_nan=False
                ).encode()
            )
            and paired
            and set(paired) == {"M", "P"}
            and paired["M"] in reviews
            and paired["P"].evidence not in {r.evidence for r in reviews}
            and all(r.verdict() is not None for r in paired.values()),
            "unreviewed branches",
        )
        proof = paired["M"].evidence
        if card and (
            card.instruction == parent.card.instruction
            or not paired["M"].verdict()
            or not any(
                card.evidence == digest([row, paired["M"].model_dump()])
                for row in events
            )
        ):
            card = None
    return Version(
        arm=arm,
        parent=parent_pin,
        provenance="reviewed_native",
        development_only=True,
        training=False,
        official_test=False,
        card=card,
        review=proof,
        reason="accepted" if card else "no_transfer" if arm == "X" else "no_increment",
    )
