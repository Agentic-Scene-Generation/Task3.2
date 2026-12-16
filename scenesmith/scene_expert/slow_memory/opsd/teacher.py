"""Teacher forcing from sealed native pre-action records, no tool invocation."""

from __future__ import annotations

from typing import Literal
from pathlib import Path
from collections.abc import Iterator
from dataclasses import dataclass

from .schema import Hash, Nat, Plan, Prompt, Record, Sample, Token, check, digest
from .collect import prefixes


class Card(Record):
    """Bounded relational vocabulary. No free-form annotation, IDs or coordinates."""

    donor: Hash
    bank: Hash
    published: Nat
    lineage: Literal["verified_pure_q8"]
    evidence: Hash
    condition: Literal["anchor_visible", "opening_unverified", "roles_unbound"]
    relation: Literal["access", "near", "facing", "support"]
    procedure: Literal[
        "observe_first", "reserve_access", "verify_anchor", "check_joint_fit"
    ]
    boundary: Literal["unknown_direction", "blocked_path", "ambiguous_role"]
    reobserve: Literal[True]

    def visible(self) -> bytes:
        """The only payload a Worker may tokenize, stripped of provenance IDs."""
        return self.model_dump_json(
            include={"condition", "relation", "procedure", "boundary", "reobserve"}
        ).encode()


class Calibration(Record):
    task: Hash
    policy: Hash
    card: Hash
    matched_state_budget: Hash
    blind_reviews: Hash
    terminal_pcm: tuple[bool, bool, bool]
    safe_known: bool
    natural_action_difference: bool
    completed: Nat


def approve(plan: Plan, card: Card, cal: Calibration) -> None:
    """Independent prior P/C/M calibration gates a class, never weights a rollout."""
    roles = {a.role: a.task.pin for a in plan.roster}
    check(
        card.pin == plan.card == cal.card
        and card.bank == plan.policy.bank
        and cal.pin == plan.calibration
        and cal.policy == plan.policy.pin
        and (card.donor, cal.task) == (roles["D"], roles["C"])
        and card.published <= cal.completed < plan.start,
        "foreign or future card",
    )
    check(
        cal.safe_known
        and cal.natural_action_difference
        and cal.terminal_pcm == (False, False, True),
        "no calibrated advantage",
    )


class Encoding(Record):
    """Worker-verified encoding of only the pre-registered card slot."""

    sample: Hash
    card: Hash
    policy: Hash
    # Insert before the first image, preserving all other token IDs.
    offset: Nat
    card_ids: tuple[Token, ...]
    prompt: Prompt
    encoding_receipt: Hash
    payload_sha256: Hash
    worker_binding: Hash | None = None

    def commitment(self, student: Prompt) -> str:
        """Commit both prompt layouts and the insertion, including the original proof."""
        import json

        return digest(
            json.dumps(
                [
                    self.card,
                    self.policy,
                    self.payload_sha256,
                    student.pin,
                    self.offset,
                    self.card_ids,
                    self.prompt.pin,
                    self.worker_binding,
                ],
                separators=(",", ":"),
            ).encode()
        )


def verify_payload(
    root: Path, index: int, plan: Plan, sample: Sample, enc: Encoding, card: Card
) -> None:
    """Rebuild from the independent card before any scorer sees the batch."""
    payload = card.visible()
    check(
        card.pin == plan.card == enc.card and digest(payload) == enc.payload_sha256,
        "card payload",
    )
    if plan.purpose == "opsd_offline_control" and enc.worker_binding is None:
        check(enc.card_ids == tuple(payload), "control byte codec")
    else:
        from .reencode import verify_binding

        verify_binding(root, index, sample, enc, payload)


@dataclass(frozen=True)
class Row:
    j: int
    student_row: int
    teacher_row: int
    student_prefix: str
    teacher_prefix: str
    support: str


@dataclass(frozen=True)
class Request:
    """Only prefix through the last requested prediction, no target or suffix."""

    policy: str
    sample: str
    student: Prompt
    teacher: Prompt
    forced: tuple[int, ...]
    rows: tuple[Row, ...]


def align(s: Sample, enc: Encoding, card_pin: str) -> Iterator[Request]:
    """Use actual expanded sequence lengths. Keep reasoning private in forced input."""
    p, t = s.prompt, enc.prompt
    check(
        (enc.sample, enc.card, enc.policy) == (s.pin, card_pin, s.policy),
        "teacher binding",
    )
    check(enc.commitment(p) == enc.encoding_receipt, "card encoding commitment")
    n, k = enc.offset, len(enc.card_ids)
    check(k and n <= len(p.ids) and all(n <= a for a, _ in p.spans), "card slot")
    check(
        t.ids == p.ids[:n] + enc.card_ids + p.ids[n:]
        and len(t.ids) + len(s.generated) <= 32768,
        "teacher prompt drift",
    )
    check(
        (t.views, t.receipts, t.history, t.public_state)
        == (p.views, p.receipts, p.history, p.public_state)
        and t.spans == tuple((a + k, b + k) for a, b in p.spans),
        "teacher history drift",
    )
    check(
        t.positions
        == p.positions[:n]
        + tuple((n + i,) * 3 for i in range(k))
        + tuple(tuple(x + k for x in xyz) for xyz in p.positions[n:]),
        "position drift",
    )
    indices = set(s.mask)
    group = []
    for j, tp in enumerate(prefixes(t, s.generated)):
        if j in indices:
            step = s.steps[j]
            group.append(
                Row(
                    j,
                    len(p.ids) + j - 1,
                    len(t.ids) + j - 1,
                    step.prefix,
                    tp,
                    step.support,
                )
            )
            if len(group) == 16 or j == s.mask[-1]:
                yield Request(s.policy, s.pin, p, t, s.generated[:j], tuple(group))
                group = []
