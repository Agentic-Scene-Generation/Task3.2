"""One registered step. No service startup, network calls, deployment or promotion."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable, Literal

import numpy as np
from pydantic import Field

from ...qwen4 import score_adapter
from ...prospective_sources import verified_bytes
from .collect import reload_samples
from .loss import NORMALIZATION, PERMUTATION, RANK, Scorer, evaluate, projection
from .schema import Hash, Job, Nat, Plan, Record, V, check, digest, read
from .teacher import Calibration, Card, Encoding, approve


class Permit(Record):
    """PI-pinned post-collection index. Sampling alone grants no update rights."""

    version: Literal["opsd.update.v1"]
    purpose: Literal["opsd_update", "opsd_offline_control"]
    job: Job
    plan: Hash
    samples: tuple[Hash, ...]
    encodings: tuple[Hash, ...]
    worker_alignment: Hash
    worker_reload: Hash
    noise_kl: float = Field(ge=0)
    noise_gradient: float = Field(ge=0)
    start: Nat
    expiry: Nat


def load_batch(root: Path, permit: Permit) -> tuple:
    """Recheck all source files on every pass, including the parent and bank."""
    plan = read(root / "plan.json", permit.plan, Plan)
    check(
        plan.pin == permit.plan and plan.policy.projection == PERMUTATION, "plan drift"
    )
    check(
        (permit.purpose, plan.purpose)
        in (
            ("opsd_offline_control", "opsd_offline_control"),
            ("opsd_update", "opsd_rollout"),
        ),
        "cross-purpose",
    )
    from .sources import verify_sources

    verify_sources(root, plan)
    card = read(root / "card.json", plan.card, Card)
    cal = read(root / "calibration.json", plan.calibration, Calibration)
    approve(plan, card, cal)
    samples = reload_samples(root, plan, permit.samples)
    check(samples[-1].sampled <= permit.start, "premature update")
    enc = tuple(
        read(root / f"{i}.teacher", pin, Encoding)
        for i, pin in enumerate(permit.encodings)
    )
    from .teacher import verify_payload

    for i, (sample, encoding) in enumerate(zip(samples, enc, strict=True)):
        verify_payload(root, i, plan, sample, encoding, card)
    u = np.frombuffer(
        verified_bytes(root / "parent.f32", plan.policy.parent_u), dtype="<f4"
    ).reshape(V, RANK)
    check(plan.policy.generation > 0 or not u.any(), "nonzero initial head")
    return plan, u, tuple(zip(samples, enc, strict=True))


def verify(root: Path, manifest: str) -> None:
    """Fresh interpreter checks byte order, size, completeness and unloadability."""
    m = json.loads(verified_bytes(root / "candidate.json", manifest))
    check(
        m["normalization"] == NORMALIZATION and m["projection"] == PERMUTATION,
        "projection metadata",
    )
    verified_bytes(root / "projection.i32", PERMUTATION)
    for name in ("parent", "candidate"):
        u = np.frombuffer(verified_bytes(root / (name + ".f32"), m[name]), dtype="<f4")
        check(u.shape == (V * RANK,) and np.isfinite(u).all(), "invalid head file")
    check(m["parent"] != m["candidate"] and m["after"] < m["before"], "not a candidate")
    permit = read(root / "permit.json", m["permit"], Permit)
    check(permit.plan == m["plan"], "manifest mismatch")
    head = score_adapter.load_head(root, m["head"], m["tools"], m["controller"])
    check(digest(head.tobytes()) == m["candidate"], "adapter reload")


def update(
    root: Path,
    ledger: Path,
    approval: str,
    job: Job,
    scorer: Scorer | None = None,
    *,
    clock: Callable[[], float] = time.time,
) -> dict:
    """Run under a single campaign ledger owned by A. A crash consumes the slot."""
    permit = read(root / "permit.json", approval, Permit)
    check(permit.pin == approval and permit.job == job, "update identity")

    def authorized() -> None:
        check(
            permit.start <= clock() < permit.expiry
            and permit.expiry - permit.start <= 5400,
            "update window",
        )

    authorized()
    plan, parent, batch = load_batch(root, permit)
    if permit.purpose == "opsd_update":
        from .entry import FrozenScores

        check(scorer is None, "unverified live scorer")
        scorer = FrozenScores(root, permit)
    if scorer is None:
        raise ValueError("no score provider")
    out = ledger / plan.pin
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "permit.json").write_bytes(permit.wire())
    ids = projection()

    def finish(reason: str, **metadata: object) -> dict:
        result = dict(status=reason, promoted=False, **metadata)
        result.update(native_action_changed=None, delivered=None)
        with (out / "receipt.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        return result

    def forward(weights: np.ndarray):
        authorized()
        _, u, rows = load_batch(root, permit)
        return evaluate(rows, plan.card, ids, u, weights, scorer)

    start = evaluate(batch, plan.card, ids, parent, parent, scorer)
    authorized()
    if not start.tokens:
        return finish("noop_empty")
    norm = float(np.linalg.norm(start.gradient))
    check(np.isfinite(norm), "gradient norm")
    if start.bound <= 0 or norm <= permit.noise_gradient or start.kl <= permit.noise_kl:
        return finish("noop_noise", kl=start.kl, norm=norm, positions=start.positions)
    candidate = (parent - start.gradient / start.bound).astype("<f4")
    end = forward(candidate)
    check(start.score_sha == end.score_sha, "nonrepeatable scores")
    if min(start.kl - end.kl, start.rounded_kl - end.rounded_kl) <= permit.noise_kl:
        return finish(
            "rollback_no_descent",
            before=start.kl,
            after=end.kl,
            positions=end.positions,
        )
    for key, data in (
        ("parent.f32", parent),
        ("candidate.f32", candidate),
        ("projection.i32", ids),
    ):
        with (out / key).open("xb") as f:
            f.write(data.tobytes())
    head = json.dumps(
        dict(
            binding=score_adapter.binding(plan.policy.tools, plan.policy.controller),
            weights=digest(candidate.tobytes()),
        ),
        sort_keys=True,
    ).encode()
    (out / "head.json").write_bytes(head)
    meta = dict(
        head=digest(head),
        tools=plan.policy.tools,
        controller=plan.policy.controller,
        plan=plan.pin,
        permit=approval,
        projection=PERMUTATION,
        normalization=NORMALIZATION,
        parent=plan.policy.parent_u,
        candidate=digest(candidate.tobytes()),
        before=start.kl,
        after=end.kl,
        fp32_before=start.rounded_kl,
        fp32_after=end.rounded_kl,
        L=start.bound,
        gradient_norm=norm,
        positions=end.positions,
        teacher_gap_before=sum(row["teacher_gap_before"] for row in end.positions),
        student_flip_after=sum(row["student_flip_after"] for row in end.positions),
        native_action_changed=None,
        delivered=None,
        tokens=start.tokens,
        scores=start.score_sha,
    )
    raw = json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    (out / "candidate.json").write_bytes(raw)
    pin = digest(raw)
    authorized()
    subprocess.run(
        [sys.executable, "-B", "-m", __spec__.name, str(out), pin],
        check=True,
        timeout=min(90, max(1, permit.expiry - clock())),
    )
    for name, target in (("candidate", end), ("parent", start)):
        reload = np.frombuffer(
            verified_bytes(out / (name + ".f32"), meta[name]), dtype="<f4"
        ).reshape(V, RANK)
        proof = forward(reload)
        check(
            proof.score_sha == start.score_sha
            and proof.kl == target.kl
            and proof.rounded_kl == target.rounded_kl
            and proof.positions == target.positions,
            "reload or rollback failure",
        )
    authorized()
    load_batch(root, permit)
    return finish(
        (
            "offline_candidate"
            if permit.purpose == "opsd_offline_control"
            else "candidate_pending_review"
        ),
        manifest=pin,
        **meta,
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
