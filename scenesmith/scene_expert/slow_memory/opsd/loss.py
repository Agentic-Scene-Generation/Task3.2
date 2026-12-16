"""Full pre-filter T=1 forward KL on the exact forced student prefix."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable

import numpy as np

from .schema import V, Sample, check, digest
from .teacher import Encoding, Request, align

from ...qwen4.score_adapter import (
    PERMUTATION,
    RANK,
    features,
    permutation as projection,
    project,
)

NORMALIZATION = "int32le[8,2,15520]; sum(positive-negative)/sqrt(31040)"


def feature(z: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Use the Worker's exact pre-sampler projection for the frozen table."""
    check(
        ids is projection() or np.array_equal(ids, projection()), "projection mismatch"
    )
    return project(z)


def logp(z: np.ndarray) -> np.ndarray:
    """Stable log probabilities, without decoding penalties or truncation."""
    shifted = z - z.max()
    return shifted - np.log(np.exp(shifted).sum())


@dataclass(frozen=True)
class Scores:
    policy: str
    rows: tuple[int, ...]
    prefixes: tuple[str, ...]
    supports: tuple[str, ...]
    # Unmodified raw scores. Exactly one rank correction is applied here.
    logits: np.ndarray
    domain: str

    def verify(self, request: Request, teacher: bool) -> None:
        """Validate the coordinates returned by each side independently."""
        rows = request.rows
        check(
            self.policy == request.policy and self.domain == "raw_q8_before_head",
            "wrong policy or score domain",
        )
        check(
            self.rows
            == tuple(r.teacher_row if teacher else r.student_row for r in rows)
            and self.prefixes
            == tuple(r.teacher_prefix if teacher else r.student_prefix for r in rows)
            and self.supports == tuple(r.support for r in rows),
            "row, prefix or support mismatch",
        )
        check(
            0 < len(rows) <= 16
            and self.logits.shape == (len(rows), V)
            and self.logits.dtype == np.dtype("<f4")
            and np.isfinite(self.logits).all(),
            "incomplete or nonfinite logits",
        )


Scorer = Callable[[Request], tuple[Scores, Scores]]


@dataclass(frozen=True)
class Result:
    kl: float
    rounded_kl: float
    gradient: np.ndarray
    bound: float
    score_sha: str
    tokens: int
    positions: tuple[dict, ...]


def _effect(
    before: np.ndarray, after: np.ndarray, teacher: np.ndarray, legal: tuple[int, ...]
) -> dict:
    """Fixed-prefix readout. Margins follow the same teacher choice on both sides."""
    preferred = int(teacher.argmax())
    effect = dict(
        teacher_gap_before=int(before.argmax()) != preferred,
        student_flip_after=int(before.argmax()) != int(after.argmax()),
        student_before=int(before.argmax()),
        student_after=int(after.argmax()),
        teacher_preferred=preferred,
        teacher_logp_delta=float(after[preferred] - before[preferred]),
        legal_margin_before=None,
        legal_margin_after=None,
        legal_margin_delta=None,
        legal_teacher_preferred=None,
        margin_missing="one_branch" if legal else "unrestricted_control",
    )
    if len(legal) > 1:
        options = np.asarray(sorted(legal))
        choice = int(options[teacher[options].argmax()])
        rivals = options[options != choice]
        a = float(before[choice] - before[rivals].max())
        b = float(after[choice] - after[rivals].max())
        effect.update(
            legal_teacher_preferred=choice,
            legal_margin_before=a,
            legal_margin_after=b,
            legal_margin_delta=b - a,
            margin_missing=None,
        )
    return effect


def evaluate(
    batch: tuple[tuple[Sample, Encoding], ...],
    card: str,
    ids: np.ndarray,
    parent: np.ndarray,
    student: np.ndarray,
    scorer: Scorer,
) -> Result:
    """Accumulate family -> response -> position means in bounded space."""
    check(
        ids.shape == (RANK, 2, V // 16) and digest(ids.tobytes()) == PERMUTATION,
        "wrong projection",
    )
    for u in (parent, student):
        check(
            u.shape == (V, RANK)
            and u.dtype == np.dtype("<f4")
            and np.isfinite(u).all(),
            "invalid head",
        )
    counts = {}
    for s, _ in batch:
        if s.mask:
            counts[s.task] = counts.get(s.task, 0) + 1
    grad = np.zeros_like(student, dtype=np.float64)
    loss = rounded = bound = 0.0
    positions = []
    tokens = 0
    fingerprint = hashlib.sha256()
    # Float64 work vectors, FP32 artifacts. Teacher always uses the frozen parent.
    u, t = student.astype(np.float64), parent.astype(np.float64)
    for sample, enc in batch:
        for request in align(sample, enc, card):
            a, b = scorer(request)
            a.verify(request, False)
            b.verify(request, True)
            weight = 1 / (len(counts) * counts[sample.task] * len(sample.mask))
            for row, z, zt in zip(request.rows, a.logits, b.logits, strict=True):
                fingerprint.update(z.tobytes())
                fingerprint.update(zt.tobytes())
                r = feature(z, ids)
                step = sample.steps[row.j]
                # Apply the same diagonal gate on both heads and the Jacobian.
                # The softmax denominator always covers the whole vocabulary.
                gate = 1.0
                if step.legal:
                    gate = np.zeros(V, dtype=np.float64)
                    gate[list(step.legal)] = 1.0
                parent_z = z + gate * (t @ r)
                student_z = z + gate * (u @ r)
                teacher_z = zt + gate * (t @ feature(zt, ids))
                lp = logp(student_z)
                lq = logp(teacher_z)
                # Worker hands FP32 scores to the sampler. Require descent there too.
                rp = logp(student_z.astype("<f4").astype(np.float64))
                rq = logp(teacher_z.astype("<f4").astype(np.float64))
                rounded += weight * float(np.exp(rq) @ (rq - rp))
                q = np.exp(lq)
                positions.append(
                    dict(
                        sample=request.sample,
                        j=row.j,
                        segment=step.segment,
                        field=step.field,
                        branches=len(step.legal),
                        native_action_changed=None,
                        delivered=None,
                        **_effect(logp(parent_z), lp, lq, step.legal),
                        fp32=_effect(
                            logp(parent_z.astype("<f4").astype(np.float64)),
                            rp,
                            rq,
                            step.legal,
                        ),
                    )
                )
                loss += weight * float(q @ (lq - lp))
                grad += weight * (gate * (np.exp(lp) - q))[:, None] * r
                bound += weight * float(r @ r) / 2
                tokens += 1
            del a, b, z, zt
    check(
        np.isfinite(grad).all() and np.isfinite([loss, rounded, bound]).all(),
        "nonfinite objective",
    )
    return Result(
        loss,
        rounded,
        grad,
        bound,
        fingerprint.hexdigest(),
        tokens,
        tuple(positions),
    )


def restricted_delta(p: np.ndarray, q: np.ndarray, bias: np.ndarray) -> float:
    """Diagnostic W3 only. Inputs must be full-normalizer masses on the fixed D."""
    p, q, bias = (np.asarray(a, dtype=np.float64) for a in (p, q, bias))
    check(
        p.shape == q.shape == bias.shape
        and p.ndim == 1
        and 1 <= p.size <= 2
        and np.isfinite([p, q, bias]).all()
        and min(p.min(), q.min()) > 0
        and max(p.sum(), q.sum()) < 1,
        "missing or renormalized support",
    )
    if np.max(np.abs(bias)) <= 1:
        return float(np.log1p(p @ np.expm1(bias)) - q @ bias)
    # Include the complement explicitly to avoid overflow for large offsets.
    return float(
        np.logaddexp.reduce(np.r_[np.log1p(-p.sum()), np.log(p) + bias]) - q @ bias
    )


def restricted_step(
    p: np.ndarray, q: np.ndarray, visible: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, float]:
    """W3 CPU control on jointly covered prefixes with preassigned macro weights.

    Features are observation, joint target/anchor uniqueness and pending support.
    The reply-wide effect (including reasoning) still needs native verification.
    """
    check(
        p.ndim == 2
        and p.shape == q.shape
        and weights.shape == (len(p),)
        and visible.shape == (len(p), 3)
        and visible.dtype == np.bool_
        and np.isfinite(weights).all()
        and (weights > 0).all()
        and abs(float(weights.sum()) - 1) < 1e-12,
        "restricted coverage",
    )
    phi = np.stack([features(*row) for row in visible.tolist()])
    g = ((p - q) * weights[:, None]).T @ phi
    bound = float(weights @ (phi * phi).sum(axis=1)) / 2
    check(np.isfinite(g).all() and np.linalg.norm(g) > 0, "no restricted gradient")
    delta = -g / bound
    change = sum(
        float(w) * restricted_delta(a, b, delta @ x)
        for a, b, x, w in zip(p, q, phi, weights, strict=True)
    )
    check(np.isfinite(change) and change < 0, "no restricted descent")
    return delta, change
