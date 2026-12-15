"""Air-gapped B -> A metadata reader. Never import a trajectory or contact a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Literal


from .schema import Hash, Job, Key, Nat, Record, Task, Views, check, read

Use = Literal["audit_only", "mixed_inference", "mixed_training"]


class Pre(Record):
    state: Hash
    ordered_pixels: Views
    public_history: Hash
    tool_schema: Hash
    budget: Hash
    policy: Hash
    bank: Hash
    stripped_request: Hash
    role: Literal["furniture.designer"]
    target_visible: bool


class Event(Record):
    event: Key
    episode: Key
    decision: Key
    step: Nat
    arm: Literal["X", "Y", "P", "M"]
    pre: Pre
    intervention: Hash | None
    provider: Literal["astra"]
    deployment: Key
    returned: Key
    request: Hash
    response: Hash
    sampled_ids: Hash | None
    intent: Hash
    approved: bool
    native_tool: Key | None
    native_args: Hash | None
    execution: Literal["executed", "failed", "substituted", "not_executed"]
    result: Hash
    version_after: Hash
    observed_after: Hash | None
    sequence: tuple[Nat, Nat, Nat]
    immediate: Hash
    terminal: Hash
    obligations: Hash
    protection: Literal["pass", "fail", "unknown"]
    reviewers: tuple[Key, Key]
    reviews: Views
    verdict: Literal["pass", "fail", "unknown"]
    attribution: Literal["initial", "repair", "unknown"]
    child_bank: Hash
    card_source: Hash | None
    exposed: bool
    noop: Key | None
    provenance_chain: tuple[Hash, ...]


class Events(Record):
    version: Literal["astra.events.v1"]
    job: Job
    task: Task
    allocation: Hash
    rows: tuple[Event, ...]


class Cost(Record):
    event: Key
    calls: Nat
    input_tokens: Nat
    cached_tokens: Nat
    output_tokens: Nat
    fee_micros: Nat
    elapsed_ms: Nat
    termination: Key


class Accounting(Record):
    currency: Key
    rows: tuple[Cost, ...]
    total_micros: Nat
    outstanding: Nat


class Index(Record):
    version: Literal["astra.index.v1"]
    events: Hash
    accounting: Hash
    allowed_evidence: tuple[Hash, ...]
    omitted: tuple[Literal["private", "rights", "size", "missing"], ...]


class Allocation(Record):
    version: Literal["astra.transfer.v1"]
    job: Job
    task: Task
    split: Literal["development", "train"]
    purpose: Literal["b461_dev_cycle_v1", "astra_mixed_source_v1"]
    route: Use
    deployment: Key
    returned: Key
    start: Nat
    expiry: Nat
    retention: bool
    # Independent collection-time rights. No retroactive grants.
    collection_grant: Hash
    registered_events: tuple[Key, ...]


class Replay(Record):
    """Signed separately by Worker after native mapping and dual-state replay."""

    allocation: Hash
    index: Hash
    verified_events: tuple[Hash, ...]
    allowed_evidence: tuple[Hash, ...]
    native_mapping: bool
    state_replay: bool
    rights_checked: bool
    slot_equivalence: bool


def audit(package: Path, a: Allocation, w: Replay, now: int) -> dict:
    """Reconcile all rows before producing any routing recommendation."""
    check(
        a.start <= now < a.expiry and a.retention and w.allocation == a.pin,
        "allocation",
    )
    check(w.native_mapping and w.state_replay and w.rights_checked, "unverified replay")
    idx = read(package / "evidence_index.json", w.index, Index)
    check(idx.allowed_evidence == w.allowed_evidence, "unapproved references")
    events = read(package / "events.json", idx.events, Events)
    bill = read(package / "accounting.json", idx.accounting, Accounting)
    check(
        (events.job, events.task, events.allocation) == (a.job, a.task, a.pin),
        "unbound package",
    )
    check(
        a.task.namespace == "sceneeval500"
        and a.task.case.isdigit()
        and str(int(a.task.case)) == a.task.case
        and 100 < int(a.task.case) <= 500,
        "source",
    )
    dev = a.task.case == "461"
    if dev:
        check(
            a.task.raw_row
            == "386f12dafc0425f2c5ea5af02b4157c41a028879aa6bdf58825f2155aa53ded4",
            "development source mismatch",
        )
    else:
        check(
            a.task.case
            not in "467 468 434 447 464 370 179 325 334 473 474 478".split(),
            "protected source",
        )
    check(
        (a.purpose, a.split)
        == (
            ("b461_dev_cycle_v1", "development")
            if dev
            else ("astra_mixed_source_v1", "train")
        )
        and not (dev and a.route == "mixed_training"),
        "purpose",
    )
    rows = events.rows
    names = tuple(e.event for e in rows)
    check(
        names
        and names == a.registered_events == tuple(c.event for c in bill.rows)
        and tuple(e.pin for e in rows) == w.verified_events,
        "incomplete replay",
    )
    for keys in (
        names,
        tuple(e.response for e in rows),
        tuple(e.request for e in rows),
        tuple((e.episode, e.decision, e.step) for e in rows),
    ):
        check(len(set(keys)) == len(rows), "duplicate event")
    check(
        not bill.outstanding
        and sum(c.fee_micros for c in bill.rows) == bill.total_micros
        and all(c.cached_tokens <= c.input_tokens and c.calls > 0 for c in bill.rows),
        "cost mismatch",
    )
    pairs = {}
    result = []
    for e in rows:
        check(
            e.deployment == a.deployment
            and e.returned == a.returned
            and e.provenance_chain
            and len(set(e.reviewers))
            == len(set(e.reviews))
            == len(set(e.pre.ordered_pixels))
            == 2,
            "identity or reviewer",
        )
        t, u, v = e.sequence
        check(a.start <= t < u < v <= now, "time")
        if e.arm in ("P", "M"):
            check(e.arm not in pairs and w.slot_equivalence, "unpaired fork")
            pairs[e.arm] = e
        if e.exposed:
            check(e.arm == "M" and e.card_source and e.intervention, "exposure")
        useful = (
            e.execution == "executed"
            and e.approved
            and e.native_args
            and e.native_tool
            and e.observed_after
            and e.pre.target_visible
            and e.protection == "pass"
            and e.verdict == "pass"
            and e.attribution != "unknown"
            and not e.noop
        )
        route = a.route if useful or a.route == "audit_only" else "rejected"
        result.append(
            dict(
                event=e.event,
                route=route,
                reason="verified" if route != "rejected" else "ineligible",
            )
        )
    if pairs:
        check(
            set(pairs) == {"P", "M"}
            and pairs["P"].pre == pairs["M"].pre
            and pairs["P"].episode != pairs["M"].episode
            and pairs["P"].step == pairs["M"].step
            and pairs["M"].exposed
            and not pairs["P"].exposed
            and pairs["P"].intervention != pairs["M"].intervention,
            "fork mismatch",
        )
    return dict(index=w.index, rows=result, imported=0, training_rows=0)


def receive(
    package: Path,
    destination: Path,
    *,
    allocation: Path | None = None,
    pi_sha: str | None = None,
    replay: Path | None = None,
    worker_sha: str | None = None,
) -> dict:
    """The source is read-only. An identical invocation cannot create another entry."""
    check(
        not destination.resolve().is_relative_to(package.resolve()),
        "separate receipt root",
    )
    try:
        if not (allocation and pi_sha and replay and worker_sha):
            raise ValueError("no allocation")
        for p in (allocation, replay):
            check(
                not p.resolve().is_relative_to(package.resolve()), "self-authorization"
            )
        a = read(allocation, pi_sha, Allocation)
        w = read(replay, worker_sha, Replay)
        report = audit(package, a, w, int(time.time()))
    except (OSError, ValueError, RecursionError):
        # Do not copy model output or untrusted exception strings into a receipt.
        report = dict(
            route="rejected",
            reason="missing_or_invalid_proof",
            imported=0,
            training_rows=0,
        )
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = destination / "receipt.json"
    data = json.dumps(report, sort_keys=True).encode()
    try:
        with path.open("xb") as f:
            f.write(data)
    except FileExistsError:
        check(not path.is_symlink() and path.read_bytes() == data, "receipt conflict")
    return report


def main() -> None:
    """Read preapproved indexes only. No delivery or bank-writing option."""
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("destination", type=Path)
    for key in ("allocation", "replay"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--pi-sha")
    parser.add_argument("--worker-sha")
    result = receive(**vars(parser.parse_args()))
    if result.get("route") == "rejected" or any(
        e["route"] == "rejected" for e in result["rows"]
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
