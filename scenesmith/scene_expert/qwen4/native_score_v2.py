"""F1 W2 CPU reference. No network, optimizer, production mount or approval."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Annotated, Iterator, Literal

import numpy as np
from pydantic import Field, model_validator

from .add_gate import (
    MAX_POSITIONS, AddSnapshot, Index, Pin, StrictRecord, Token, Tokens, gate_add, map_role, positions,
)
from .binding_v2 import Trace, align
from .contract import digest, require, sha
from .score_adapter import PERMUTATION, RANK, TOKENIZER, V, project

STATUS = "REFERENCE_ONLY"
DOMAIN = "raw_before_sampling_T1"
PRECISION = "little_endian_fp32"


class ScoreRow(StrictRecord):
    """Physical sampler coordinates and independent logical position for one token."""

    j: Index
    logical: Index
    batch: Index
    row: Index
    token: Token
    field: Literal["x", "y", "yaw"]
    prefix_sha: Pin
    support: Tokens
    support_sha: Pin
    raw_sha: Pin


class ScoreBlock(StrictRecord):
    """Private contiguous row-major matrix. Never put raw bytes in review logs."""

    trace_sha: Pin
    stream: Literal["student", "repeat", "teacher"]
    policy_sha: Pin
    controller_sha: Pin
    tokenizer_sha: Literal[TOKENIZER]
    domain: Literal["raw_before_sampling_T1"]
    precision: Literal["little_endian_fp32"]
    shape: tuple[Index, Index]
    rows: Annotated[tuple[ScoreRow, ...], Field(min_length=1, max_length=16)]
    raw: bytes
    raw_sha: Pin

    @model_validator(mode="after")
    def validate_matrix(self) -> ScoreBlock:
        """Reject sparse/top-k data, nonfinite values and row or block drift."""
        require(self.shape == (len(self.rows), V) and len(self.raw) == len(self.rows) * V * 4
                and sha(self.raw) == self.raw_sha, "BLOCKED_SCORE: matrix")
        require(np.isfinite(self.matrix()).all(), "BLOCKED_SCORE: nonfinite")
        for row, data in zip(self.rows, self.matrix(), strict=True):
            require(sha(data.tobytes()) == row.raw_sha, "BLOCKED_SCORE: row hash")
        return self

    def matrix(self) -> np.ndarray:
        """Return an immutable view on the little-endian FP32 rows."""
        return np.frombuffer(self.raw, dtype="<f4").reshape(self.shape)


@dataclass(frozen=True)
class Capture:
    """One forced scoring stream, validated against the exact generated prefix."""

    trace: Trace
    blocks: tuple[ScoreBlock, ...]

    def verify(self) -> str:
        """Return NOOP_EMPTY only for an empty selection with no score rows."""
        trace = Trace.model_validate(self.trace)
        selected = positions(trace.reply, trace.observation)
        require(type(self.blocks) is tuple and len(self.blocks) <= MAX_POSITIONS,
                "BLOCKED_SCORE: blocks")
        trace_sha = trace.identity()
        physical = set()
        n = 0
        for item in self.blocks:
            block = ScoreBlock.model_validate(item)
            require(block.trace_sha == trace_sha and block.stream == trace.stream
                    and block.policy_sha == trace.policy_sha
                    and block.controller_sha == trace.controller_sha,
                    "BLOCKED_SCORE: identity")
            for row in block.rows:
                require(n < len(selected), "BLOCKED_SCORE: excess")
                site = selected[n]
                j = site.j
                require(row.j == j and row.logical == len(trace.prompt) + j - 1
                        and row.token == trace.reply[j] and row.field == site.field
                        and row.prefix_sha == digest(trace.reply[:j])
                        and row.support == site.support and row.support_sha == digest(site.support),
                        "BLOCKED_SCORE: alignment")
                pair = (row.batch, row.row)
                require(pair not in physical, "BLOCKED_SCORE: reused physical row")
                physical.add(pair)
                n += 1
        require(n == len(selected), "BLOCKED_SCORE: missing row")
        return "NOOP_EMPTY" if not n else STATUS

    def fingerprint(self) -> str:
        """Bind all rows, their independent byte hashes, order and stream."""
        return digest([self.trace.identity(),
                       [b.model_dump(exclude={"raw"}) for b in self.blocks]])

    def rows(self) -> Iterator[tuple[ScoreRow, np.ndarray]]:
        """Yield row metadata and immutable scores after verification."""
        for block in self.blocks:
            yield from zip(block.rows, block.matrix(), strict=True)


def _probability(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = raw.astype(np.float64)
    z -= z.max()
    logp = z - math.log(float(np.exp(z).sum()))
    return np.exp(logp), logp


def _difference(student: Capture, other: Capture) -> tuple[float, float]:
    """Maximum same-position KL(other||student) and masked rank-eight gradient norm."""
    align(student.trace, other.trace)
    require(student.verify() == other.verify() == STATUS, "NOOP_EMPTY")
    kl = gradient = 0.0
    for (row, z), (_, t) in zip(student.rows(), other.rows(), strict=True):
        p, lp = _probability(z)
        q, lq = _probability(t)
        kl = max(kl, float(np.sum(q * (lq - lp))))
        delta = (p - q)[list(row.support)]
        gradient = max(gradient, float(np.linalg.norm(np.outer(delta, project(z)))))
    return kl, gradient


class NoiseLock(StrictRecord):
    """Bound to fixed student, repeats and measured numerical upper bounds."""

    precision: Literal["little_endian_fp32"]
    student_sha: Pin
    repeat_shas: Annotated[tuple[Pin, ...], Field(min_length=1)]
    kl_error: Annotated[float, Field(ge=0)]
    gradient_error: Annotated[float, Field(ge=0)]
    kl_floor: Annotated[float, Field(ge=0)]
    gradient_floor: Annotated[float, Field(ge=0)]


def lock_noise(
    student: Capture, repeats: tuple[Capture, ...], *, kl_error: float, gradient_error: float
) -> NoiseLock:
    """Freeze no-card repeat maxima before teacher access. No confidence claim."""
    require(bool(repeats) and all(r.trace.stream == "repeat" for r in repeats)
            and len({r.trace.cache_sha for r in repeats}) == len(repeats), "repeat cache")
    for bound in (kl_error, gradient_error):
        require(type(bound) is float and math.isfinite(bound) and bound >= 0, "error bound")
    measurements = [_difference(student, r) for r in repeats]
    return NoiseLock(
        precision=PRECISION, student_sha=student.fingerprint(),
        repeat_shas=tuple(r.fingerprint() for r in repeats),
        kl_error=kl_error, gradient_error=gradient_error,
        kl_floor=max(kl_error, *(m[0] for m in measurements)),
        gradient_floor=max(gradient_error, *(m[1] for m in measurements)),
    )


def compare_teacher(
    student: Capture, repeats: tuple[Capture, ...], teacher: Capture, lock: NoiseLock
) -> tuple[float, float]:
    """Reference diagnostics only. An external ledger must enforce real chronology."""
    require(teacher.trace.stream == "teacher" and all(
        teacher.trace.cache_sha != r.trace.cache_sha for r in repeats), "teacher cache")
    require(lock == lock_noise(student, repeats, kl_error=lock.kl_error,
                               gradient_error=lock.gradient_error), "noise drift")
    return _difference(student, teacher)


class ReferenceHead(StrictRecord):
    """Isolated CPU weight bytes. The manifest pin comes from outside the artifact."""

    purpose: Literal["synthetic"]
    policy_sha: Pin
    controller_sha: Pin
    tools_sha: Pin
    projection_sha: Literal[PERMUTATION]
    tokenizer_sha: Literal[TOKENIZER]
    weights_sha: Pin
    shape: tuple[Index, Index]
    precision: Literal["little_endian_fp32"]

    def load(self, weights: bytes, manifest_pin: str, trace: Trace) -> np.ndarray:
        """Reload only the exact approved reference shape and policy binding."""
        ReferenceHead.model_validate(self)
        Trace.model_validate(trace)
        require(sha(self.model_dump_json().encode()) == manifest_pin
                and self.shape == (V, RANK) and type(weights) is bytes
                and len(weights) == V * RANK * 4 and self.weights_sha == sha(weights)
                and self.policy_sha == trace.policy_sha
                and self.controller_sha == trace.controller_sha
                and self.tools_sha == trace.tools_sha, "head binding")
        matrix = np.frombuffer(weights, dtype="<f4").reshape(self.shape)
        require(np.isfinite(matrix).all(), "nonfinite weights")
        return matrix


def before_sampling(
    z: np.ndarray, head: np.ndarray | None, role: str, prefix: Tokens, snapshot: AddSnapshot
) -> np.ndarray:
    """Reference hook for raw logits only. Pass None to unload without changing z."""
    if head is None or map_role(role) is None:
        return z
    _, support = gate_add(prefix, snapshot)
    if not support:
        return z
    require(z.shape == (V,) and z.dtype == np.dtype("<f4")
            and head.shape == (V, RANK) and head.dtype == z.dtype
            and np.isfinite(head).all(), "head input")
    out = z.copy()
    rows = list(support)
    out[rows] = z[rows] + head[rows] @ project(z)
    require(np.isfinite(out).all(), "nonfinite output")
    return out


def main() -> int:
    """Fail closed for the reserved W2 launch interface until a real hook exists."""
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="F1 W2 capability boundary")
    parser.add_argument("kind", choices=["f1_w_native"])
    for arg in ("run_id", "plan", "approval", "allocation"):
        parser.add_argument(arg)
    parser.parse_args()
    logging.getLogger(__name__).error(
        "REFERENCE_ONLY: native export, pre-sampler mount and signed W2 runner unavailable"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
