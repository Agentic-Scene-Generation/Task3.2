"""Worker-only frozen CPU probes. This module has no production, pair or update path."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import bf16_readonly as ro
from . import binding_v2 as b
from . import native_attribution as attr
from .contract import digest, require, sha
from .decision_spans import loss_mask, segment_reply
from .designer_reply import ADD, TERMINAL
from .native_history import NativeExecution, NativeInput, NativeReply

if TYPE_CHECKING:
    from .readonly_entry import ReadPlan
    from .tensor_reader import Inputs

DOMAIN = "worker.synthetic.signal.v1"
GENERIC = (
    b'{"condition":"general_room_design","relation":"room_layout",'
    b'"procedure":"review_visible_objects","boundary":"current_room_only","reobserve":true}'
)


@dataclass(frozen=True)
class Action:
    """Only the archived sampler and SDK witnesses. Never supply a cached verdict."""

    capture: NativeInput | None
    sample: attr.Sample | None
    receipt: NativeExecution | None
    transition: bytes | None
    recorder_pin: str | None


@dataclass(frozen=True)
class Branch:
    """One selected offset in the original reply, with its pre-token grammar support."""

    offset: int
    field: str
    chosen: int
    allowed: tuple[int, ...]


def _branches(
    sample: attr.Sample,
    spec: NativeReply,
    vocab: b.FrozenVocabulary,
    names: tuple[str, ...],
    approved: frozenset[str],
    length: int,
) -> tuple[Branch, ...]:
    ids = tuple(row[1] for row in sample.trace)
    pieces = vocab.recover(ids, sample.reply)
    segments = segment_reply(
        sample.reply, pieces, assets=frozenset(names), observed=True, terminal=TERMINAL
    )
    mask = loss_mask(segments, approved)
    stream = spec.choices(vocab, names)
    choice = next(stream)
    selected = []
    for i, (position, token, field, count, _) in enumerate(sample.trace):
        expected, allowed = choice
        require(
            position == length + i - 1
            and expected == field
            and count == len(allowed)
            and token in allowed,
            "sampled grammar or causal drift",
        )
        if i in mask and field in approved and count > 1:
            selected.append(Branch(i, field, token, allowed))
        try:
            choice = stream.send(token)
        except StopIteration as end:
            require(i == len(ids) - 1 and end.value == ADD, "premature closure")
            break
    else:
        raise ValueError("incomplete grammar")
    require(
        0 < len(selected) <= spec.max_selected
        and tuple(branch.offset for branch in selected) == sample.selected,
        "selection drift",
    )
    return tuple(selected)


def _inputs(
    root: Path,
    action: Action,
    plan: ReadPlan,
    source: b.FrozenSource,
) -> tuple[tuple[Branch, ...], dict[str, Inputs]]:
    from .tensor_reader import materialize

    cap, sample = action.capture, action.sample
    req, grant = plan.request, plan.grant
    spec = NativeReply(plan.seed, capture=cap)
    require(
        plan.schema_id == "scenersi.f2.synthetic-read.1"
        and plan.owner == "Worker"
        and req.purpose == "synthetic-R"
        and req.terminal.encode() == TERMINAL
        and req.sampling_sha == spec.pin()
        and req.input_pin == sha(cap.wire)
        and req.grant == grant.pin()
        and req.source == source.pin()
        and plan.card == grant.card == sha(source.card)
        and plan.control == sha(source.control)
        and not source.reply,
        "fixture drift",
    )
    names = spec.context(source, req.history, req.terminal)
    student, unrelated, applicable = b.prepare_views(root, source, req.source)
    require(sample.request == digest([req.pin(), "draw", ro._layout(student)]), "sampler id")
    vocab = b.FrozenVocabulary(root)
    branches = _branches(sample, spec, vocab, names, frozenset(grant.fields), len(student.prompt))
    ids = tuple(row[1] for row in sample.trace)
    # The generic intervention is diagnostic text only. It is never registered as a card.
    slot = student.byte_offset
    before, after = student.wire[:slot], student.wire[slot:]
    variants = {
        "student": b"",
        "repeat": b"",
        "generic": GENERIC,
        "unrelated": source.control,
        "applicable": source.card,
    }
    require(len(set(variants.values())) == 4, "duplicate intervention")
    batches = {}
    for name, text in variants.items():
        prompt = ro.Prompt(grant.receiver, before + text + after, source.images, sample.request)
        batch = materialize(root, vocab, prompt, text, ids)
        v = batch.view
        reference = student if not text else applicable if name == "applicable" else unrelated
        offset = student.token_offset
        inserted = vocab.encode(text.decode())
        require(
            v.prompt == student.prompt[:offset] + inserted + student.prompt[offset:]
            and v.inserted == inserted
            and (not text or len(inserted) == len(applicable.inserted))
            and v.views == reference.views
            and v.coordinates == reference.coordinates
            and v.layout.pixels_sha == student.layout.pixels_sha
            and tuple(batch.ids.tolist()[len(v.prompt) :]) == ids
            and len(batch.ids) <= 32768,
            "arm misalignment",
        )
        if name != "generic":
            require(v.wire == reference.wire, "template drift")
        batches[name] = batch
    require(
        batches["student"].view == batches["repeat"].view
        and batches["generic"].view.layout
        == batches["unrelated"].view.layout
        == batches["applicable"].view.layout,
        "control geometry",
    )
    return branches, batches


def differences(branches: tuple[Branch, ...], left: list, right: list) -> dict:
    """Compare conditional distributions on the same path, weighting each field equally."""
    fields = {}
    by_position = []
    for branch, x, y in zip(branches, left, right, strict=True):
        p, q = np.asarray(x), np.asarray(y)
        require(
            p.shape == q.shape == (len(branch.allowed),)
            and all(
                np.all(a > 0) and np.isfinite(a).all() and abs(a.sum() - 1) < 1e-12 for a in (p, q)
            ),
            "probabilities",
        )
        tv = float(np.abs(p - q).sum() / 2)
        delta = float((q - p)[branch.allowed.index(branch.chosen)])
        by_position.append({"offset": branch.offset, "tv": tv, "chosen_delta": delta})
        fields.setdefault(branch.field, []).append(tv)
    require(bool(fields), "empty decision")
    means = {name: float(np.mean(vals)) for name, vals in fields.items()}
    return {
        "by_position": by_position,
        "field_mean_tv": means,
        "decision_tv": float(np.mean(list(means.values()))),
        "positions_changed": sum(d["tv"] > 0 for d in by_position),
    }


def _measure(
    sample: attr.Sample,
    runtime: str,
    branches: tuple[Branch, ...],
    batches: dict[str, Inputs],
) -> dict:
    """Run a fixed CPU model with independent caches. Discard all full-vocabulary rows."""
    import torch

    from .tensor_reader import TinyAttention, fingerprint

    model = TinyAttention()
    require(
        fingerprint(model) == runtime
        and not model.training
        and all(not p.requires_grad and p.device.type == "cpu" for p in model.parameters()),
        "synthetic model drift",
    )
    caches = []
    arms = {}

    def forward(batch: Inputs, positions: tuple[int, ...], mode: str) -> torch.Tensor:
        cache = model.new_cache()
        caches.append(cache)
        try:
            rows = model(batch, positions, mode, cache)
            require(
                rows.shape == (len(positions), 248320)
                and rows.dtype == torch.float32
                and torch.isfinite(rows).all().item(),
                "invalid head",
            )
            return rows
        finally:
            cache.zero_()

    with torch.inference_mode():
        for name, batch in batches.items():
            length = len(batch.view.prompt)
            positions = tuple(length + branch.offset - 1 for branch in branches)
            raw = forward(batch, positions, "forced")
            require(torch.equal(raw, forward(batch, positions, "incremental")), "causal mismatch")
            hashes, probabilities = [], []
            for branch, pos, row in zip(branches, positions, raw, strict=True):
                # Remove the chosen token and all future tokens for an independent causality test.
                prefix = replace(
                    batch, ids=batch.ids[: pos + 1], positions=batch.positions[: pos + 1]
                )
                require(torch.equal(row, forward(prefix, (pos,), "forced")[0]), "suffix leakage")
                hashes.append(sha(row.numpy().tobytes()))
                if name in ("student", "repeat"):
                    require(hashes[-1] == sample.trace[branch.offset][4], "generation mismatch")
                logits = row[list(branch.allowed)].double()
                probabilities.append(torch.softmax(logits, dim=0).tolist())
            arms[name] = {
                "prefix": length,
                "positions": positions,
                "wire": sha(batch.view.wire),
                "input_ids": sha(batch.ids.numpy().tobytes()),
                "head_sha": hashes,
                "probabilities": probabilities,
            }
            if name == "repeat":
                require(arms["repeat"] == arms["student"], "nonzero repeat floor")
    require(
        fingerprint(model) == runtime
        and all(p.grad is None for p in model.parameters())
        and not any(c.count_nonzero() for c in caches),
        "state changed",
    )
    comparisons = {}
    for a, b_name in (
        ("student", "repeat"),
        ("student", "generic"),
        ("student", "unrelated"),
        ("student", "applicable"),
        ("generic", "unrelated"),
        ("generic", "applicable"),
        ("unrelated", "applicable"),
    ):
        comparisons[a + "-" + b_name] = differences(
            branches, arms[a]["probabilities"], arms[b_name]["probabilities"]
        )
    return {
        "supports": [asdict(br) for br in branches],
        "arms": arms,
        "contrasts": comparisons,
        "forwards": len(caches),
        "model_before": runtime,
        "model_after": fingerprint(model),
    }


def check_action(action: Action, *, domain: str) -> dict:
    """Replay the isolated SDK call without loading a reader or asserting delivery safety."""
    require(domain == DOMAIN, "synthetic diagnostics only")
    witness = attr.audit(
        action.capture, action.sample, action.receipt, action.transition, action.recorder_pin
    )
    report = {
        "domain": DOMAIN,
        "attribution": asdict(witness),
        "paired": 0,
        "trainable": 0,
        "forwards": 0,
        "delivery_safe": None,
        "status": "UNKNOWN",
    }
    if witness.replayed is not True:
        return report
    if (
        witness.unchanged is not True
        or witness.rewrite is not False
        or witness.fallback != "none"
        or not witness.candidates
    ):
        return {**report, "status": "BLOCKED"}
    return {**report, "status": "ATTRIBUTED"}


def probe(
    action: Action,
    root: Path,
    plan: ReadPlan,
    source: b.FrozenSource,
    *,
    domain: str,
) -> dict:
    """Measure the frozen synthetic intervention only after independent action attribution."""
    report = check_action(action, domain=domain)
    if report["status"] != "ATTRIBUTED":
        return report
    if plan is None or source is None:
        return {**report, "status": "UNKNOWN"}
    branches, batches = _inputs(root, action, plan, source)
    results = _measure(action.sample, plan.grant.receiver.runtime, branches, batches)
    return {**report, **results, "status": "DIAGNOSTIC_ONLY"}
