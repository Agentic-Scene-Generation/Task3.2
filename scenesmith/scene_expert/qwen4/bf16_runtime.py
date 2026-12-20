"""Isolated F2 CPU reference. No generation, updates, global role switch or service."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Callable, Iterator, Literal, Mapping

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .add_gate import Pin, StrictRecord, Tokens
from .binding_v2 import (
    CONFIG_SHA, PROCESSOR_SHA, FrozenSource, FrozenVocabulary, Trace, align, card_bytes,
    rebuild_views,
)
from .contract import EFFECTIVE_SHA, digest, require, sha
from .decision_spans import loss_mask, segment_reply
from .score_adapter import TOKENIZER, V

REVISION = "be841953a262e728c8cee0ce171d052a070ad512"
INDEX_SHA = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
DESIGNER = "furniture.designer"
TARGETS = MappingProxyType({
    f"model.language_model.layers.{layer}.self_attn.{proj}_proj": (width, 2048)
    for layer in (35, 39) for proj, width in (("q", 8192), ("v", 512))
})
RANK, ALPHA = 8, 16


class PairIdentity(BaseModel):
    """Bind a synthetic student decision and its read-only same-parent teacher."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, revalidate_instances="always")
    origin: Literal["synthetic"]
    revision: Literal[REVISION]
    index_sha: Literal[INDEX_SHA]
    role: Literal["furniture.designer"]
    family_sha: Pin
    parent_house_sha: Pin
    purpose: Literal["R-reference"]
    turn: int = Field(ge=0)
    library_sha: Pin
    state_sha: Pin
    budget_sha: Pin
    instance_sha: Pin
    policy_sha: Pin
    adapter_sha: Pin
    sampling_sha: Pin
    processor_sha: Pin
    history: tuple[tuple[Pin, Pin, Pin], ...]  # call, receipt, reobservation
    raw: bytes
    pieces: tuple[bytes, ...]
    reply_ids: Tokens
    registry_sha: Pin
    assets: frozenset[str]
    observed: bool
    terminal: bytes
    approved: frozenset[str]

    @model_validator(mode="after")
    def check(self) -> PairIdentity:
        """Reject duplicate calls and malformed byte partitions even on replay."""
        require(len({row[0] for row in self.history}) == len(self.history), "duplicate call")
        require(len({row[1] for row in self.history}) == len(self.history), "duplicate receipt")
        require(len(self.reply_ids) == len(self.pieces), "token offsets")
        vocabulary = {}
        for token, piece in zip(self.reply_ids, self.pieces, strict=True):
            require(vocabulary.setdefault(token, piece) == piece, "token byte drift")
        self.mask()
        return self

    def mask(self) -> tuple[int, ...]:
        """Apply only the caller's simulated calibration scope."""
        spans = segment_reply(self.raw, self.pieces, assets=self.assets,
                              observed=self.observed, terminal=self.terminal)
        return loss_mask(spans, self.approved)

    def verify_assets(self, trace: Trace) -> None:
        """Cross-check each aligned public reference against the pre-turn token table."""
        spans = segment_reply(self.raw, self.pieces, assets=self.assets,
                              observed=self.observed, terminal=self.terminal)
        for span in spans:
            if span.kind == "asset" and not span.reason:
                ids = tuple(self.reply_ids[i] for i in span.indices)
                require(ids in trace.observation.assets, "unverified public asset")
        if self.observed and any(s.kind == "write" for s in spans):
            require(bool(self.history), "missing observation receipt")

    def fingerprint(self) -> str:
        """Bind raw bytes, token boundaries, scope and all decision metadata."""
        meta = self.model_dump(exclude={"raw", "pieces", "assets", "terminal", "approved"})
        return digest([meta, sha(self.raw), list(map(len, self.pieces)), sorted(self.assets),
                       sha(self.terminal), sorted(self.approved)])


@dataclass(frozen=True)
class ScoreRow:
    """An actual previous-row index plus two independent T=1 full-vocabulary reads."""

    i: int
    causal: int
    prefix_sha: str
    incremental: np.ndarray
    forced: np.ndarray


@dataclass(frozen=True)
class ScoreStream:
    """Synthetic private data only. Do not export rows to the review package."""

    trace: Trace
    identity: PairIdentity
    rows: tuple[ScoreRow, ...]


def prefix_pin(trace: Trace, identity: PairIdentity, i: int) -> str:
    """Bind the expanded input and previous reply IDs without the token being scored."""
    require(type(i) is int and 0 <= i < len(trace.reply), "reply offset")
    prior = identity.model_dump(exclude={"raw", "pieces", "assets", "terminal", "approved",
                                         "reply_ids"})
    return digest([prior, sorted(identity.assets), trace.wire_sha, trace.policy_sha, trace.cache_sha,
                   trace.controller_sha, trace.tools_sha, trace.history_sha,
                   [v.model_dump() for v in trace.views], trace.prompt, trace.coordinates,
                   trace.reply[:i]])


def _verify_stream(stream: ScoreStream, indices: tuple[int, ...]) -> None:
    t = Trace.model_validate(stream.trace)
    ctx = PairIdentity.model_validate(stream.identity)
    ctx.verify_assets(t)
    require(ctx.mask() == indices and ctx.policy_sha == t.policy_sha
            and digest(ctx.history) == t.history_sha
            and t.observation.registry_sha == ctx.registry_sha
            and t.reply == ctx.reply_ids, "decision drift")
    require(type(stream.rows) is tuple and len(stream.rows) == len(indices), "missing row")
    for row, i in zip(stream.rows, indices, strict=True):
        require(type(row.i) is int and row.i == i and type(row.causal) is int
                and row.causal == len(t.prompt) + i - 1, "causal offset")
        require(row.prefix_sha == prefix_pin(t, ctx, i), "prefix drift")
        for z in (row.incremental, row.forced):
            require(isinstance(z, np.ndarray) and z.shape == (V,) and z.dtype == np.float32
                    and np.isfinite(z).all(), "raw FP32 vocabulary")
        require(not np.shares_memory(row.incremental, row.forced)
                and np.array_equal(row.incremental, row.forced), "incremental drift")


def pair_scores(
    student: ScoreStream, teacher: ScoreStream, indices: tuple[int, ...]
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Legacy abstract vectors only. Captured layouts require independent replay."""
    require(student.trace.layout is None and teacher.trace.layout is None,
            "use frozen_pair_scores")
    return _checked_rows(student, teacher, indices)


def _checked_rows(
    student: ScoreStream, teacher: ScoreStream, indices: tuple[int, ...]
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Check every selected position before exposing any raw pair to the consumer."""
    require(type(indices) is tuple and all(type(i) is int for i in indices), "indices")
    require(teacher.trace.stream == "teacher" and student.identity == teacher.identity,
            "teacher identity")
    align(student.trace, teacher.trace)
    for stream in (student, teacher):
        _verify_stream(stream, indices)
    for s, t in zip(student.rows, teacher.rows, strict=True):
        require(not np.shares_memory(s.forced, t.forced), "shared scores")
    return ((s.i, s.forced, t.forced) for s, t in zip(student.rows, teacher.rows, strict=True))


def forward_kl(student: np.ndarray, teacher: np.ndarray) -> np.float32:
    """Compute KL(teacher || student) with a full-vocabulary FP32 input and result."""
    def logp(z: np.ndarray) -> np.ndarray:
        require(z.dtype == np.float32 and z.shape == (V,) and np.isfinite(z).all(), "logits")
        shifted = z.astype(np.float64)
        shifted -= shifted.max()
        return shifted - np.log(np.exp(shifted).sum())

    log_p, log_q = logp(student), logp(teacher)
    # Add sum(p - q) = 0. Each term q * (exp(r) - 1 - r) is nonnegative,
    # avoiding cancellation across tokens for nearly identical score rows.
    r = log_p - log_q
    small = r <= 1.0
    x = r[small]
    value = np.sum(np.exp(log_q[small]) * (np.expm1(x) - x))
    # exp(r) can overflow when the student puts mass on a rare teacher token.
    large = ~small
    value += np.sum(np.exp(log_p[large]) - np.exp(log_q[large]) * (1.0 + r[large]))
    require(bool(0.0 <= value <= float(np.finfo(np.float32).max)), "nonfinite KL")
    return np.float32(value)


def validate_targets(
    shapes: Mapping[str, tuple[int, int]], *, rank: int = RANK, alpha: int = ALPHA,
    dropout: float = 0.0, bias: str = "none",
) -> int:
    """Check complete target paths and shapes; parameter count alone is insufficient."""
    require(type(rank) is int and rank == RANK and type(alpha) is int and alpha == ALPHA
            and type(dropout) is float and dropout == 0.0 and bias == "none", "LoRA configuration")
    require(set(shapes) == set(TARGETS), "target paths")
    for name, shape in shapes.items():
        require(type(shape) is tuple and all(type(d) is int for d in shape)
                and shape == TARGETS[name], "target shape")
    return sum(rank * (out_dim + in_dim) for out_dim, in_dim in shapes.values())


def adapter_pin(raw: bytes, parent: str) -> str:
    """Fingerprint a flat reference artifact in 35q,35v,39q,39v A/B order."""
    return digest([REVISION, INDEX_SHA, parent, list(TARGETS.items()), RANK, ALPHA,
                   "fp32le-A-B", sha(raw)])


@dataclass(frozen=True, init=False)
class Adapter:
    """Read-only CPU fixture matrices. The real PEFT artifact is a separate format."""

    factors: Mapping[str, tuple[np.ndarray, np.ndarray]]
    pin: str
    parent: str

    def __init__(self, raw: bytes, *, parent: str, pin: str) -> None:
        require(type(raw) is bytes and len(raw) == validate_targets(TARGETS) * 4
                and adapter_pin(raw, parent) == pin, "adapter binding")
        weights = np.frombuffer(raw, dtype="<f4")
        require(bool(np.isfinite(weights).all()), "adapter nonfinite")
        offset = 0
        factors = {}
        for name, (out_dim, in_dim) in TARGETS.items():
            mid = offset + RANK * in_dim
            end = mid + RANK * out_dim
            factors[name] = (weights[offset:mid].reshape(RANK, in_dim),
                             weights[mid:end].reshape(out_dim, RANK))
            offset = end
        object.__setattr__(self, "factors", MappingProxyType(factors))
        object.__setattr__(self, "pin", pin)
        object.__setattr__(self, "parent", parent)


class SerialRuntime:
    """Per-process synthetic adapter probe with exclusive, expiring role scopes."""

    def __init__(self, parent: str) -> None:
        self.parent = parent
        self._busy = Lock()
        self._kv: dict[str, bytes] = {}

    @contextmanager
    def turn(
        self, role: str, adapter: Adapter | None, *, expected: str | None,
    ) -> Iterator[tuple[Callable[[str, np.ndarray, np.ndarray], np.ndarray], dict[str, bytes]]]:
        """Give one turn a fresh cache and an adapter-local projection function."""
        require(role in {DESIGNER, "furniture.planner", "furniture.critic"}, "unknown role")
        require(self._busy.acquire(blocking=False), "concurrent role switch")
        self._kv = {}
        cache = self._kv
        active = True
        try:
            if adapter is not None:
                require(role == DESIGNER and adapter.pin == expected
                        and adapter.parent == self.parent, "adapter scope")
            else:
                require(expected is None, "missing adapter")

            def apply(name: str, x: np.ndarray, frozen: np.ndarray) -> np.ndarray:
                require(active and name in TARGETS, "expired or unknown projection")
                out_dim, in_dim = TARGETS[name]
                require(x.shape == (in_dim,) and frozen.shape == (out_dim,)
                        and x.dtype == frozen.dtype == np.float32
                        and np.isfinite(x).all() and np.isfinite(frozen).all(), "projection input")
                if adapter is None:
                    return frozen
                a, b = adapter.factors[name]
                result = frozen + (ALPHA / RANK) * (b @ (a @ x))
                require(bool(np.isfinite(result).all()), "projection output")
                return result

            yield apply, cache
        finally:
            active = False
            cache.clear()
            self._busy.release()


def host_lookup(shards: tuple[np.ndarray, ...], ids: np.ndarray) -> np.ndarray:
    """Gather host-resident rows as if concatenated on axis 0, without copying the table."""
    require(len(shards) == 128 and shards[0].ndim == 2
            and all(s.ndim == 2 and len(s) > 0 and s.shape[1] == shards[0].shape[1]
                    and s.dtype == shards[0].dtype for s in shards), "embedding shards")
    ends = np.cumsum([len(s) for s in shards])
    require(ids.ndim == 1 and ids.dtype.kind in "iu" and np.all(ids >= 0)
            and np.all(ids < ends[-1]), "embedding index")
    shard_ids = np.searchsorted(ends, ids, side="right")
    result = np.empty((len(ids), shards[0].shape[1]), dtype=shards[0].dtype)
    for k in np.unique(shard_ids):
        mask = shard_ids == k
        local = ids[mask].astype(np.int64) - (ends[k - 1] if k else 0)
        result[mask] = shards[k][local]
    return result


PROCESSOR_PIN = digest([TOKENIZER, EFFECTIVE_SHA, CONFIG_SHA, PROCESSOR_SHA, "5.27.1", "0.23.3"])


class Receiver(StrictRecord):
    """Identity shared by calibration and the current BF16 sampling process."""

    precision: Literal["BF16"]
    parent: Literal[INDEX_SHA]
    adapter: Pin
    policy: Pin
    runtime: Pin
    processor: Literal[PROCESSOR_PIN]
    template: Literal[EFFECTIVE_SHA]
    tools: Pin


class CardGrant(StrictRecord):
    """Synthetic upstream decision. Nothing here signs or authorizes a real sample."""

    purpose: Literal["synthetic-card-only"]
    donor_precision: Literal["Q8", "BF16"]
    donor_policy: Pin
    donor_event: Pin
    donor_lineage: Literal["pure-qwen"]
    donor_tools: Pin
    donor_sample: Pin
    card: Pin
    review: Pin
    calibration: Pin
    calibration_sample: Pin
    receiver: Receiver
    fields: tuple[str, ...]

    def pin(self) -> str:
        """For the independent issuer of the simulated D/C decision."""
        return digest(self.model_dump())


class StudentRead(StrictRecord):
    """External synthetic receipt tying a fresh sample to its actual R inputs."""

    receiver: Receiver
    sample: Pin
    source: Pin
    identity: Pin
    grant: Pin

    def pin(self) -> str:
        """Compare against a separately retained sampling receipt."""
        return digest(self.model_dump())


def verify_transfer(
    grant: CardGrant, read: StudentRead, ctx: PairIdentity, source: FrozenSource,
    *, grant_pin: str, read_pin: str,
) -> None:
    """Cross precision transfers a reviewed card only, never a donor response."""
    grant = CardGrant.model_validate(grant)
    read = StudentRead.model_validate(read)
    ctx = PairIdentity.model_validate(ctx)
    require(grant.pin() == grant_pin == read.grant and read.pin() == read_pin, "external pins")
    require(len({grant.donor_sample, grant.calibration_sample, read.sample}) == 3,
            "reused sample")
    r = read.receiver
    require(grant.receiver == r and r.adapter == ctx.adapter_sha and r.policy == ctx.policy_sha
            and r.processor == ctx.processor_sha, "receiver drift")
    require(r.tools == grant.donor_tools == sha(source.tools), "tool semantics")
    require(grant.donor_precision == "BF16" or grant.donor_policy != r.policy,
            "cross-precision policy alias")
    require(grant.card == sha(card_bytes(source.card)) and grant.fields
            and grant.fields == tuple(sorted(ctx.approved)), "card or scope drift")
    require(read.identity == ctx.fingerprint() and read.source == source.pin()
            and source.reply == ctx.raw, "sample drift")


def frozen_pair_scores(
    student: ScoreStream, teacher: ScoreStream, indices: tuple[int, ...], *,
    root: Path, source: FrozenSource, grant: CardGrant, read: StudentRead,
    grant_pin: str, read_pin: str,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """CPU reference. Use independently pinned synthetic receipts, never caller row hashes alone."""
    ctx = student.identity
    verify_transfer(grant, read, ctx, source, grant_pin=grant_pin, read_pin=read_pin)
    require(ctx == teacher.identity and ctx.observed and bool(indices), "missing aligned decision")
    vocab = FrozenVocabulary(root)
    require(vocab.recover(ctx.reply_ids, source.reply) == ctx.pieces, "byte partition drift")
    vocab.registry(source.registry, student.trace.observation, ctx.assets)
    require(student.trace.tools_sha == sha(source.tools) and teacher.trace.card == source.card,
            "source binding")
    p, _, m = rebuild_views(root, source, read.source)
    p.verify(student.trace)
    m.verify(teacher.trace)
    return _checked_rows(student, teacher, indices)
