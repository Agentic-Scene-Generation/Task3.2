"""Private replay of signed W2 score blocks. Never launch generation here."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np

from ...prospective_sources import verified_bytes
from .loss import Scores
from .schema import Hash, Job, Nat, Record, V, check, read
from .teacher import Request, align
from .update import Permit, load_batch, update


class Side(Record):
    rows: tuple[Nat, ...]
    prefixes: tuple[Hash, ...]
    support: tuple[Hash, ...]
    raw_f32le: Hash


class Block(Record):
    student: Side
    teacher: Side


class ScoreIndex(Record):
    version: Literal["opsd.w2.v1"]
    job: Job
    plan: Hash
    policy: Hash
    domain: Literal["raw_q8_before_head"]
    forced_student_ids: Literal[True]
    online_gate_verified: Literal[True]
    masked_private_reasoning: Literal[True]
    blocks: tuple[Block, ...]


class EngineCheck(Record):
    policy: Hash
    controlled_role: Literal["furniture.designer"]
    full_vocabulary: Literal[True]
    zero_equivalent: Literal[True]
    nonzero_above_noise: Literal[True]
    restart_reproduced: Literal[True]
    unload_equivalent: Literal[True]
    other_roles_unchanged: Literal[True]
    proof: Hash


class FrozenScores:
    """Read only matching private blobs. No path is supplied by a scorer."""

    def __init__(self, root: Path, permit: Permit) -> None:
        plan, _, batch = load_batch(root, permit)
        self.permit = permit.pin
        self.root = root
        proof = read(root / "engine.json", permit.worker_reload, EngineCheck)
        index = read(root / "scores.json", permit.worker_alignment, ScoreIndex)
        check(
            proof.policy == index.policy == plan.policy.pin
            and index.job == plan.job
            and index.plan == plan.pin,
            "worker mismatch",
        )
        self.index = index
        self.mapping = {}
        requests = (
            req for sample, enc in batch for req in align(sample, enc, plan.card)
        )
        for req, block in zip(requests, index.blocks, strict=True):
            key = (req.sample, tuple(row.student_prefix for row in req.rows))
            check(key not in self.mapping, "reused score prefix")
            self.mapping[key] = block

    def __call__(self, request: Request) -> tuple[Scores, Scores]:
        block = self.mapping[
            request.sample, tuple(row.student_prefix for row in request.rows)
        ]

        def fetch(side: Side) -> Scores:
            path = self.root / (side.raw_f32le + ".f32")
            check(
                not path.is_symlink()
                and path.stat().st_size == 4 * V * len(request.rows),
                "score block size",
            )
            raw = verified_bytes(path, side.raw_f32le)
            return Scores(
                self.index.policy,
                side.rows,
                side.prefixes,
                side.support,
                np.frombuffer(raw, dtype="<f4").reshape(-1, V),
                self.index.domain,
            )

        return fetch(block.student), fetch(block.teacher)


class Release(Record):
    version: Literal["opsd.release.v1"]
    owner: Literal["A"]
    kind: Literal["a_update"]
    job: Job
    permit: Hash
    source: Hash
    approval: Hash
    allocation: Hash
    destination: str


class Authorization(Record):
    owner: Literal["A"]
    purpose: Literal["opsd_update"]
    permit: Hash
    job: Job
    reviewer: str
    approved: Literal[True]
    start: Nat
    expiry: Nat


def execute(tree: Path, kind: str, job: Job, pin: str) -> dict:
    """Inner ACP entry after the independent PI launcher verifies source.sha256."""
    control = tree / "control"
    release = read(control / "PLAN.json", pin, Release)
    check(kind == release.kind and release.job == job, "unassigned run")
    verified_bytes(control / "source.sha256", release.source)
    auth = read(control / "APPROVAL.json", release.approval, Authorization)
    allocation = read(control / "ALLOCATION.json", release.allocation, Job)
    out = tree / "outputs" / "scenersi" / job.run
    check(
        allocation == auth.job == job
        and auth.reviewer.strip()
        and auth.permit == release.permit
        and str(out.resolve()) == release.destination
        and not out.exists(),
        "unapproved destination",
    )
    root = tree / "private"
    permit = read(root / "permit.json", auth.permit, Permit)
    check(
        permit.purpose == auth.purpose
        and permit.job == job
        and auth.start <= permit.start < permit.expiry <= auth.expiry,
        "purpose or time",
    )
    # Shared campaign ledger across releases prevents re-issuing a consumed batch.
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    review = out / "review"
    review.mkdir(mode=0o700)
    try:
        result = update(root, tree.parent / "opsd_ledger", auth.permit, job)
    except Exception as exc:
        (review / "run.log").write_text("blocked " + type(exc).__name__ + "\n")
        raise
    import json

    (review / "summary.json").write_text(json.dumps(result, allow_nan=False))
    return result


if __name__ == "__main__":
    import sys

    kind, run = sys.argv[1:]
    execute(
        Path.cwd(),
        kind,
        Job(
            run=run, job=os.environ["ACP_JOB_UID"], worker=os.environ["ACP_WORKER_UID"]
        ),
        os.environ["PI_PLAN_SHA"],
    )
