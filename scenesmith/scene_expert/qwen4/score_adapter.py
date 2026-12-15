"""CPU references for a pre-sampler hook and sparse diagnostics. No deployment authority."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from .contract import BUNDLE_SHA, SERVER_SHA, TEMPLATE_SHA, digest, require, sha

V = 248320
RANK = 8
PERMUTATION = "123acc28355f7e40f7644d5d9e90ec4cccb5f7c7d691027a06f1f267ef36505a"
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
# Exact tokenization of "<tool_call>\n<function=" under the pinned vocabulary.
CHOICE = (248058, 198, 27, 1628, 28)
D = (3288, 5231)  # move, remove. "add" is fused with '=' and is NOT a peer.
FIELDS = {
    (27, 15704, 28, 1640, 816, 29, 198): "object_id",
    (27, 15704, 24582, 29, 198): "x",
    (27, 15704, 28408, 29, 198): "y",
    (27, 15704, 28408, 654, 29, 198): "yaw",
}
RAW = "full_normalizer_before_sampling_T1"
LOCAL = "post_sampling_conditional_T1"


def action_field(prefix: tuple[int, ...]) -> str | None:
    """Online mask for the next token only. Never inspect the target or a suffix."""
    # Require explicit end of thought. One canonical first tool only.
    if 248069 not in prefix or prefix.count(248058) != 1:
        return None
    start = prefix.index(248058)
    if (
        prefix[:start].count(248069) != 1
        or 248068 in prefix[prefix.index(248069) + 1 : start]
        or 248059 in prefix[:start]
        or any(t in (248059, 248068, 248069) for t in prefix[start:])
    ):
        return None
    tail = prefix[start:]
    if tail == CHOICE:
        return "verb"
    if tail[:5] != CHOICE or len(tail) < 11 or tail[5] not in D:
        return None
    if tail[6:11] != (736, 23802, 22076, 29, 198):
        return None
    # Walk exact parameter boundaries. Malformed or repeated fields stop coverage.
    tail = tail[11:]
    seen = set()
    while tail:
        name = next(
            (name for tag, name in FIELDS.items() if tail[: len(tag)] == tag), None
        )
        if (
            name is None
            or name in seen
            or (prefix[start + 5] == D[1] and name != "object_id")
        ):
            return None
        seen.add(name)
        key = next(tag for tag, field in FIELDS.items() if name == field)
        tail = tail[len(key) :]
        if not tail:
            return name
        if 198 not in tail:
            return None
        stop = tail.index(198)
        if not stop or tail[stop : stop + 5] != (198, 510, 15704, 29, 198):
            return None
        tail = tail[stop + 5 :]
    return None


@lru_cache(maxsize=1)
def permutation() -> np.ndarray:
    """Reproduce PI's control, pin all bytes, and export the actual table for readers."""
    rng = np.random.default_rng(20261216)
    rng.normal(size=V)
    raw = rng.permutation(V).astype("<i4").tobytes()
    require(sha(raw) == PERMUTATION, "projection drift")
    return np.frombuffer(raw, dtype="<i4").reshape(RANK, 2, -1)


def project(z: np.ndarray) -> np.ndarray:
    """Balanced signed projection of raw logits, before any sampler transforms."""
    require(
        z.shape == (V,) and z.dtype.kind == "f" and np.isfinite(z).all(), "raw logits"
    )
    ids = permutation()
    x = z.astype(np.float64, copy=False)
    return (x[ids[:, 0]] - x[ids[:, 1]]).sum(axis=1) / math.sqrt(V // RANK)


def binding(tool_sha: str, source_sha: str) -> dict:
    """Bind a head to the runtime, mask source, tool schema and exact arithmetic."""
    for h in (tool_sha, source_sha):
        require(
            len(h) == 64 and all(c in "0123456789abcdef" for c in h), "runtime digest"
        )
    return dict(
        bundle=BUNDLE_SHA,
        server=SERVER_SHA,
        tokenizer=TOKENIZER,
        template=TEMPLATE_SHA,
        source=source_sha,
        tools=tool_sha,
        projection=PERMUTATION,
        mask="first_move_remove_v1",
        vocab=V,
        rank=RANK,
        normalization="int32le[8,2,15520]; sum(positive-negative)/sqrt(31040)",
    )


def load_head(
    root: Path, manifest_pin: str, tool_sha: str, source_sha: str
) -> np.ndarray:
    """Load an isolated reference head. The manifest pin must come from outside root."""
    raw = (root / "head.json").read_bytes()
    require(sha(raw) == manifest_pin, "unapproved head")
    meta = json.loads(raw)
    table = (root / "projection.i32").read_bytes()
    weights = (root / "candidate.f32").read_bytes()
    require(
        meta == dict(binding=binding(tool_sha, source_sha), weights=sha(weights))
        and table == permutation().tobytes()
        and len(weights) == V * RANK * 4,
        "head binding, projection or size",
    )
    u = np.frombuffer(weights, dtype="<f4").reshape(V, RANK)
    require(np.isfinite(u).all(), "nonfinite head")
    return u


def raw_hook(
    z: np.ndarray, u: np.ndarray | None, role: str, prefix: tuple[int, ...]
) -> np.ndarray:
    """Reference computation only, not evidence that llama-server installed a hook."""
    if u is None or role != "furniture/designer" or not action_field(prefix):
        return z
    require(
        z.dtype == np.dtype("<f4")
        and u.shape == (V, RANK)
        and u.dtype == z.dtype
        and np.isfinite(u).all(),
        "head input",
    )
    out = (z + u @ project(z)).astype("<f4")
    require(np.isfinite(out).all(), "score overflow")
    return out


@dataclass(frozen=True)
class Position:
    """One position, with actual generated ID and observed candidate log probabilities."""

    token: int
    logp: dict[int, float]
    domain: str
    prefix_sha: str

    def validate(self, prefix: tuple[int, ...]) -> None:
        """Reject guessed token identities, invalid mass, unknown domain and prefix drift."""
        require(
            self.domain in (RAW, LOCAL)
            and self.prefix_sha == digest(list(prefix))
            and all(type(i) is int and 0 <= i < V for i in [self.token, *self.logp])
            and all(
                type(v) in (float, int) and math.isfinite(v) and v <= 0
                for v in self.logp.values()
            )
            and sum(math.exp(v) for v in self.logp.values()) <= 1.000001,
            "score semantics",
        )


def _conditional(scores: Position, ids: list[int]) -> tuple[np.ndarray, float | None]:
    x = np.array([scores.logp[i] for i in ids], dtype=np.float64)
    log_mass = np.logaddexp.reduce(x)
    return x - log_mass, (float(np.exp(log_mass)) if scores.domain == RAW else None)


def compare(student: list[Position], teacher: list[Position]) -> dict:
    """Compare q against p on shared candidates until the first generated split inclusive."""
    prefix = ()
    rows = []
    actions = 0
    aligned = True
    eligible = []
    for i, p in enumerate(student):
        p.validate(prefix)
        field = action_field(prefix)
        actions += int(field is not None)
        if aligned and i < len(teacher):
            q = teacher[i]
            q.validate(prefix)
            require(q.domain == p.domain, "mixed score semantics")
            ids = sorted(p.logp.keys() & q.logp.keys())
            row = dict(
                position=i,
                field=field,
                common=len(ids),
                conditional_kl=None,
                p_missing=None,
                q_missing=None,
                diverged=p.token != q.token,
            )
            if len(ids) >= 2:
                lp, mp = _conditional(p, ids)
                lq, mq = _conditional(q, ids)
                row["conditional_kl"] = float(np.exp(lq) @ (lq - lp))
                if mp is not None:
                    row.update(p_missing=1 - mp, q_missing=1 - mq)
            if field == "verb" and p.domain == RAW and set(D) <= set(ids):
                eligible.append(i)
            rows.append(row)
            aligned = p.token == q.token
        prefix += (p.token,)
    return dict(
        reply=len(student),
        action=actions,
        aligned=len(rows),
        rows=rows,
        diagnostic=sum(r["conditional_kl"] is not None for r in rows),
        eligible=eligible,
        training_authorized=False,
    )


def features(new_view: bool, unique: bool, unbound: bool) -> np.ndarray:
    """Response-constant, pre-reply public flags. No IDs, text, coordinates or labels."""
    require(
        all(type(v) is bool for v in (new_view, unique, unbound)), "unknown features"
    )
    phi = np.array([1, new_view, unique, unbound], dtype=np.float64)
    return phi / np.linalg.norm(phi)


def reply_bias(
    matrix: np.ndarray, flags: tuple[bool, bool, bool], role: str
) -> dict[int, float]:
    """Compute once per reply. These values also affect reasoning and formatting."""
    if role != "furniture/designer":
        return {}
    require(
        matrix.shape == (len(D), 4)
        and matrix.dtype.kind == "f"
        and np.isfinite(matrix).all(),
        "bias matrix",
    )
    values = matrix @ features(*flags)
    require(np.isfinite(values).all(), "bias overflow")
    return dict(zip(D, values.tolist(), strict=True))


def bias_audit(
    prefix: tuple[int, ...], observations: list[Position], amount: float = 0.1
) -> dict:
    """Require zero/zero, + and - per ID, then unload at a frozen prefix."""
    require(
        len(observations) == 3 + 2 * len(D)
        and 0 < amount <= 0.25
        and action_field(prefix) == "verb",
        "bias controls",
    )
    common = set.intersection(*(set(v.logp) for v in observations))
    require(set(D) <= common and len(common - set(D)) >= 2, "missing probabilities")
    ids = [*D, *sorted(common - set(D))]
    for obs in observations:
        obs.validate(prefix)
        require(obs.domain == RAW, "truncated or unknown normalizer")
    values = np.array([[obs.logp[i] for i in ids] for obs in observations])
    delta = values - values[0]
    noise = float(np.max(np.abs(delta[1])))
    tolerance = max(1e-6, 4 * noise)
    require(
        tolerance < amount / 8 and np.max(np.abs(delta[-1])) <= tolerance,
        "noise or unload",
    )
    errors = []
    for k, change in enumerate(delta[2:-1]):
        index = k // 2
        b = amount if k % 2 == 0 else -amount
        expected = np.zeros(len(ids))
        expected[index] = b
        expected -= math.log1p(math.exp(values[0, index]) * math.expm1(b))
        error = float(np.max(np.abs(change - expected)))
        require(
            error <= tolerance
            and abs(change[index] - change[-1]) > tolerance
            and np.ptp(change[len(D) :]) <= tolerance,
            "ignored or nonlinear bias",
        )
        errors.append(error)
    return dict(
        noise=noise,
        errors=errors,
        untouched=len(common) - len(D),
        training_authorized=False,
    )
