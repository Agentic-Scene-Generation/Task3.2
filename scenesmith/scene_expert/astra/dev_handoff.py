"""One-way, digest-only B -> independent Worker -> A handoff.

This producer cannot grant a route or construct a Worker signature. A synthetic
rehearsal or decision-only receipt has no real terminal and cannot be promoted.
"""

from __future__ import annotations

from pathlib import Path

from ..slow_memory.opsd import receive as receiver
from ..slow_memory.opsd.schema import read
from .dev_cycle import ASSIGNMENT, registration_source
from .responses_wire import MODEL, digest, require, sha


def write_review(
    dest: Path,
    *,
    allocation: Path,
    allocation_sha: str,
    rows: tuple[receiver.Event, ...],
    accounting: receiver.Accounting,
    evidence: tuple[str, ...],
    approved_content: str,
    now: int,
) -> str:
    """Export only externally authorized audit metadata. Never export a prompt or reply."""
    a = read(allocation, allocation_sha, receiver.Allocation)
    original = registration_source()
    require(
        a.start <= now < a.expiry
        and a.retention
        and a.purpose == ASSIGNMENT
        and a.route == "audit_only"
        and a.split == "development"
        and a.deployment == MODEL
        and a.task.case == original["case_id"]
        and a.task.namespace == original["namespace"]
        and a.task.raw_row == original["row_sha256"],
        "unapproved handoff",
    )
    events = receiver.Events(
        version="astra.events.v1", job=a.job, task=a.task, allocation=a.pin, rows=rows
    )
    require(
        events.pin == sha(events.wire())
        and a.pin == allocation_sha
        and approved_content
        == digest([allocation_sha, events.pin, accounting.pin, evidence]),
        "unapproved content",
    )
    require(
        len(rows) == 2
        and len(set(a.registered_events)) == 2
        and tuple(e.event for e in rows)
        == a.registered_events
        == tuple(r.event for r in accounting.rows)
        and accounting.outstanding == 0
        and sum(r.fee_micros for r in accounting.rows) == accounting.total_micros
        and all(
            r.calls > 0 and r.cached_tokens <= r.input_tokens for r in accounting.rows
        ),
        "incomplete accounting",
    )
    require({e.arm for e in rows} == {"P", "M"}, "paired audit only")
    m, p = sorted(rows, key=lambda e: e.arm)
    require(
        m.pre == p.pre
        and m.step == p.step
        and m.episode != p.episode
        and m.request != p.request
        and m.response != p.response
        and m.intervention
        and p.intervention
        and m.intervention != p.intervention
        and m.exposed
        and m.card_source
        and not p.exposed
        and not p.card_source,
        "unmatched intervention",
    )
    for row in rows:
        t, u, v = row.sequence
        require(
            a.start <= t < u < v <= now
            and row.deployment == MODEL
            and row.returned == a.returned
            and row.provenance_chain
            and len(set(row.pre.ordered_pixels)) == 2
            and len(set(row.reviews)) == len(set(row.reviewers)) == 2
            and row.sampled_ids is None,
            "incomplete evidence",
        )
    index = receiver.Index(
        version="astra.index.v1",
        events=events.pin,
        accounting=accounting.pin,
        allowed_evidence=evidence,
        omitted=("private", "rights"),
    )
    require(dest.resolve() == dest.absolute(), "unsafe review directory")
    dest.mkdir(mode=0o700)
    for name, rec in (
        ("events", events),
        ("accounting", accounting),
        ("evidence_index", index),
    ):
        with (dest / (name + ".json")).open("xb") as f:
            f.write(rec.wire())
    return index.pin
