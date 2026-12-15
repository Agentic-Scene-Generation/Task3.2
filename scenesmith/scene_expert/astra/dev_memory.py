"""B-only development evidence. No production bank, ranking or training import."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from .bank import EMPTY, EXTEND, GUIDE, REDUCE, geometry_program, procedure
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
            return True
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
        options = (
            {EXTEND, REDUCE}
            if self.kind == "net_repair"
            else {
                procedure({"observed_order": order}, {"credit": "first_placement"})
                for order in (
                    ["anchor", "subject", "dependent"],
                    ["anchor", "peer", "subject"],
                )
            }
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
        step = procedure(event, reading)
        if not step or step in obs.program() or not obs.permits(reading["credit"]):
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
        if item.event != card.event:
            continue
        if card.kind == "net_repair" and not item.already_placed:
            continue
        if not o.permits(card.kind) or card.instruction in o.program():
            continue
        return item
    return None


def slots(card: Card, point: Opportunity) -> dict[str, str]:
    """Geometry is shared. No identifiers, private metadata, coordinates or answers."""
    require(
        point.event == card.event
        and point.observation.permits(card.kind)
        and card.instruction not in point.observation.program(),
        "redundant card",
    )
    base = point.observation.program() + " " + GUIDE + "\n"
    candidates = (
        "Consider the current observation and the stated requirements before proceeding.",
        "Read the current observation carefully and consider all stated requirements before proceeding.",
        "Consider the current observation and all the stated requirements carefully before deciding how to proceed.",
    )
    neutral = min(
        candidates, key=lambda s: abs(len(s.split()) - len(card.instruction.split()))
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
