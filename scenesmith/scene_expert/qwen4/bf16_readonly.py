"""One-shot, synthetic BF16 read contract. No model loader, evaluator or update authority."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from . import bf16_runtime as rt, binding_v2 as b
from .add_gate import Index, Pin, StrictRecord, Tokens, load_snapshot
from .contract import digest, require, sha
from .decision_spans import KINDS


class Reservation(StrictRecord):
    """Independent pre-draw envelope. No reply, scores, outcomes or derived labels."""

    purpose: Literal["synthetic-R"]
    job: Pin
    input_pin: Pin
    source: Pin  # FrozenSource.pin() with empty reply
    grant: Pin
    controller: Pin
    start: Index
    expiry: Index
    max_tokens: Index
    prior_proposals: tuple[Pin, ...]
    current: Index
    terminal: Literal["", "\n", "<|im_end|>"]
    family_sha: Pin
    parent_house_sha: Pin
    turn: Index
    library_sha: Pin
    state_sha: Pin
    budget_sha: Pin
    instance_sha: Pin
    sampling_sha: Pin
    history: tuple[tuple[Pin, Pin, Pin], ...]

    def pin(self) -> str:
        """Compare with an external pre-draw reservation."""
        return digest(self.model_dump())

    def key(self) -> str:
        """Do not vary the claim with time, response, score, cache or retry ID."""
        return digest([self.purpose, self.job, self.input_pin])


@dataclass(frozen=True)
class Prompt:
    """The backend receives one arm only. Metadata must never enter the model text."""

    receiver: rt.Receiver
    wire: bytes
    images: tuple[bytes, bytes]
    request: str


@dataclass(frozen=True)
class Draw:
    """Independent sampler capture, including the actual unpadded prompt layout."""

    request: str
    sampled: int
    cache: str
    observed: b.Expansion
    ids: Tokens
    raw: bytes
    receiver: rt.Receiver

    def pin(self) -> str:
        """Commit the unmodified response and measured input."""
        return digest([self.request, self.sampled, self.cache, _layout(self.observed),
                       self.ids, sha(self.raw), self.receiver.model_dump()])


@dataclass(frozen=True)
class ScoreRequest:
    """Force only the student's sequence under causal attention. Never generate."""

    prompt: Prompt
    arm: Literal["student", "teacher"]
    mode: Literal["incremental", "forced"]
    ids: Tokens
    indices: tuple[int, ...]


@dataclass(frozen=True)
class Reading:
    """One causal pass, with actual tensor rows measured before any sampling transforms."""

    request: str
    cache: str
    observed: b.Expansion
    ids: Tokens
    positions: tuple[int, ...]
    logits: tuple[np.ndarray, ...]
    origin: Literal["synthetic-raw-fp32-causal"]
    receiver: rt.Receiver
    arm: Literal["student", "teacher"]
    mode: Literal["incremental", "forced"]

    def pin(self) -> str:
        """Recorder-side receipt, including every selected FP32 row in order."""
        return digest([self.request, self.cache, _layout(self.observed), self.ids,
                       self.positions, self.origin, self.receiver.model_dump(), self.arm, self.mode,
                       [sha(z.tobytes()) for z in self.logits]])


class Reader(Protocol):
    """Inject only offline fixtures here. No transport or weight access in this module."""

    def draw(self, prompt: Prompt, sampling: str, limit: int) -> Draw: ...

    def score(self, request: ScoreRequest) -> Reading: ...


class Ledger(Protocol):
    """Trusted clock, atomic claim and independent recorder. Missing evidence must fail."""

    def now(self) -> int: ...

    def claim(self, key: str) -> bool: ...

    def receipt(self, request: str) -> str: ...


@dataclass(frozen=True)
class Result:
    """Private inputs for internal_lora.Sample and evaluate. No rows on rejection."""

    source: b.FrozenSource
    sampled: int
    read: rt.StudentRead
    pairs: tuple[rt.ScoreStream, rt.ScoreStream]
    receipts: tuple[str, ...]


def _layout(x: b.Expansion) -> str:
    return digest([sha(x.wire), x.byte_offset, x.token_offset, x.inserted, x.prompt,
                   x.coordinates, [v.model_dump() for v in x.views], x.layout.model_dump(),
                   x.text_tokens])


def _clock(plan: Reservation, ledger: Ledger, previous: int) -> int:
    now = ledger.now()
    require(type(now) is int and plan.start <= previous <= now < plan.expiry, "expired window")
    return now


def _freeze_rows(logits: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    # Freeze untrusted buffers before comparing to the recorder and exposing any row.
    rows = []
    for z in logits:
        require(type(z) is np.ndarray and z.shape == (rt.V,) and z.dtype == np.float32
                and np.isfinite(z).all(), "raw FP32 vocabulary")
        rows.append(np.frombuffer(z.tobytes(), dtype=np.float32))
    return tuple(rows)


def bind_draw(
    plan: Reservation, grant: rt.CardGrant, empty: b.FrozenSource, draw: Draw,
    vocab: b.FrozenVocabulary,
) -> tuple[b.FrozenSource, rt.PairIdentity, rt.StudentRead]:
    """Reconstruct the student receipt independently from the original sampled bytes."""
    r = grant.receiver
    names = frozenset(json.loads(empty.registry)["available_assets"])
    pieces = vocab.recover(draw.ids, draw.raw)
    src = replace(empty, reply=draw.raw)
    ctx = rt.PairIdentity(
        origin="synthetic", purpose="R-reference", revision=rt.REVISION, index_sha=rt.INDEX_SHA,
        role=rt.DESIGNER, family_sha=plan.family_sha, parent_house_sha=plan.parent_house_sha,
        turn=plan.turn, library_sha=plan.library_sha, state_sha=plan.state_sha,
        budget_sha=plan.budget_sha, instance_sha=plan.instance_sha, policy_sha=r.policy,
        adapter_sha=r.adapter, sampling_sha=plan.sampling_sha, processor_sha=r.processor,
        history=plan.history, raw=draw.raw, pieces=pieces, reply_ids=draw.ids,
        assets=names, registry_sha=sha(empty.registry), observed=True,
        terminal=plan.terminal.encode(), approved=frozenset(grant.fields),
    )
    read = rt.StudentRead(
        receiver=r, sample=digest([plan.job, plan.input_pin, draw.sampled, sha(draw.raw)]),
        source=src.pin(), identity=ctx.fingerprint(), grant=plan.grant,
    )
    return src, ctx, read


def collect(
    root: Path, plan: Reservation, reservation_pin: str, empty: b.FrozenSource,
    grant: rt.CardGrant, reader: Reader, ledger: Ledger,
) -> Result:
    """Reserve once, sample P, independently replay P/M, verify all rows before return."""
    plan = Reservation.model_validate(plan)
    grant = rt.CardGrant.model_validate(grant)
    require(plan.pin() == reservation_pin and grant.pin() == plan.grant, "reservation drift")
    r = grant.receiver
    require(grant.card == sha(b.card_bytes(empty.card))
            and grant.donor_tools == r.tools == sha(empty.tools)
            and grant.fields and set(grant.fields) <= KINDS
            and grant.fields == tuple(sorted(set(grant.fields)))
            and grant.donor_sample != grant.calibration_sample
            and (grant.donor_precision != "Q8" or grant.donor_policy != r.policy), "invalid grant")
    # Distinct callbacks can legitimately reobserve unchanged geometry.
    require(plan.history and all(len({row[k] for row in plan.history}) == len(plan.history)
                                 for k in (0, 1)), "history")
    previous = _clock(plan, ledger, plan.start)
    p, _, m = b.prepare_views(root, empty, plan.source)
    require(0 < plan.max_tokens <= 32768 - len(m.prompt), "reply budget")
    require(not any(b.visible(kind) in p.wire for kind in b.CARD_SHA)
            and empty.control not in p.wire and empty.card not in p.wire, "student card leak")
    vocab = b.FrozenVocabulary(root)
    obs = load_snapshot(empty.registry, sha(empty.registry), vocab.raw, rt.DESIGNER, plan.current)
    names = frozenset(json.loads(empty.registry)["available_assets"])
    vocab.registry(empty.registry, obs, names)

    previous = _clock(plan, ledger, previous)
    require(ledger.claim(plan.key()) is True, "already claimed")
    previous = _clock(plan, ledger, previous)
    draw_id = digest([reservation_pin, "draw", _layout(p)])
    draw = reader.draw(Prompt(r, p.wire, empty.images, draw_id), plan.sampling_sha, plan.max_tokens)
    now = _clock(plan, ledger, previous)
    require(type(draw.sampled) is int and previous <= draw.sampled <= now
            and draw.request == draw_id and draw.observed == p
            and draw.receiver == r, "stale or wrong draw")
    require(0 < len(draw.ids) <= plan.max_tokens, "reply over budget or empty")
    require(sha(draw.raw) not in (*plan.prior_proposals, grant.donor_sample,
                                  grant.calibration_sample), "old proposal")
    receipts = [draw.pin()]
    require(receipts[0] == ledger.receipt(draw_id), "unattested draw")
    src, ctx, read = bind_draw(plan, grant, empty, draw, vocab)
    indices = ctx.mask()
    require(bool(indices), "no eligible segment")
    read_pin = ledger.receipt(read.sample)
    rt.verify_transfer(grant, read, ctx, src, grant_pin=plan.grant, read_pin=read_pin)
    student, _, teacher = b.rebuild_views(root, src, read.source)
    caches = {draw.cache}
    buffers: list[np.ndarray] = []
    streams = []
    for arm, expected, card in (("student", student, b""), ("teacher", teacher, src.card)):
        passes = []
        for mode in ("incremental", "forced"):
            now = _clock(plan, ledger, now)
            key = digest([draw_id, receipts[0], read.pin(), arm, mode, indices, _layout(expected)])
            prompt = Prompt(r, expected.wire, src.images, key)
            capture = reader.score(ScoreRequest(prompt, arm, mode, draw.ids, indices))
            require(capture.request == key and capture.origin == "synthetic-raw-fp32-causal"
                    and capture.mode == mode and capture.arm == arm
                    and capture.receiver == r and capture.cache not in caches,
                    "score origin or cache")
            caches.add(capture.cache)
            require(capture.observed == expected and capture.ids == draw.ids
                    and all(type(token) is int for token in capture.ids),
                    "score input drift")
            require(len(capture.logits) == len(indices)
                    and all(type(j) is int for j in capture.positions)
                    and capture.positions == tuple(len(expected.prompt) + i - 1 for i in indices),
                    "causal rows")
            frozen = replace(capture, logits=_freeze_rows(capture.logits))
            for row in capture.logits:
                require(not any(np.shares_memory(row, prev) for prev in buffers), "shared buffer")
                buffers.append(row)
            pin = frozen.pin()
            require(pin == ledger.receipt(key), "unattested score")
            receipts.append(pin)
            passes.append(frozen)
        step, forced = passes
        x = step.observed
        trace = b.Trace(
            origin="synthetic", stream=arm, role=rt.DESIGNER, policy_sha=r.policy,
            controller_sha=plan.controller, tools_sha=r.tools, history_sha=digest(ctx.history),
            cache_sha=step.cache, observation=obs, wire=x.wire, wire_sha=sha(x.wire),
            byte_offset=x.byte_offset, card=card, token_offset=x.token_offset,
            inserted=x.inserted, prompt=x.prompt, coordinates=x.coordinates, views=x.views,
            reply=draw.ids, clipped=False, layout=x.layout,
        )
        rows = tuple(rt.ScoreRow(i, pos, rt.prefix_pin(trace, ctx, i), a, z)
                     for i, pos, a, z in zip(indices, step.positions, step.logits,
                                             forced.logits, strict=True))
        streams.append(rt.ScoreStream(trace, ctx, rows))
    # Validate the complete batch before the consumer can see even its first row.
    rt.frozen_pair_scores(*streams, indices, root=root, source=src, grant=grant,
                          read=read, grant_pin=plan.grant, read_pin=read_pin)
    _clock(plan, ledger, now)
    return Result(src, draw.sampled, read, (streams[0], streams[1]), tuple(receipts))
