"""Offline torch CPU probe for the synthetic contract. Not a Qwen checkpoint loader."""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import torch
from torch import Tensor, nn

from . import bf16_readonly as ro, bf16_runtime as rt, binding_v2 as b
from .contract import digest, require, sha
from .tensor_recorder import Recorder, Slot
from .designer_reply import FullReply
from .native_history import Execution, NativeReply


@dataclass(frozen=True)
class Inputs:
    """Materialized, unpadded model tensors and the corresponding observed layout."""

    ids: Tensor
    positions: Tensor
    pixels: Tensor
    view: b.Expansion


def materialize(root: Path, vocab: b.FrozenVocabulary, prompt: ro.Prompt,
                card: bytes, reply: tuple[int, ...], draw: bool = False) -> Inputs:
    """Process actual wire bytes and images, independently of the reservation's views."""
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel

    pre = json.loads(b._pinned(root / "preprocessor_config.json", b.PROCESSOR_SHA))
    images = []
    for raw in prompt.images:
        with Image.open(BytesIO(raw)) as image:
            require(image.format == "PNG" and image.size == (1536, 1536), "probe image")
            images.append(image.convert("RGB"))
    batch = Qwen2VLImageProcessor.from_dict(pre)(images=images, return_tensors="pt")
    grid, pixels = batch.image_grid_thw, batch.pixel_values
    merge = pre["merge_size"]
    before = prompt.wire.index(b"<|vision_start|>") - len(card)
    require(before >= 0 and prompt.wire[before:before + len(card)] == card, "slot")
    text = prompt.wire.decode()
    parts = text.split("<|image_pad|>")
    require(len(parts) == 3, "two image pads")
    expanded = parts[0]
    for shape, suffix in zip(grid, parts[1:], strict=True):
        expanded += "<|image_pad|>" * (int(shape.prod()) // merge**2) + suffix
    tokens = vocab.encode(expanded)
    ids = torch.tensor([tokens + reply], dtype=torch.long)
    types = (ids == 248056).int()
    attention = torch.ones_like(ids)
    geometry = SimpleNamespace(config=SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=merge)))
    geometry.get_vision_position_ids = Qwen4MoeModel.get_vision_position_ids.__get__(geometry)
    xyz, _ = Qwen4MoeModel.get_rope_index(
        geometry, ids, types, image_grid_thw=grid, attention_mask=attention)
    xyz = xyz[:, 0].T
    n = len(tokens)
    cut = n if draw else ids.numel()
    spans = []
    for start, end in _image_runs(types[0, :n]):
        spans.append(b.Span(image_sha=sha(prompt.images[len(spans)]), start=start, end=end))
    require(len(spans) == 2, "image runs")
    view = b.Expansion(
        prompt.wire, before, len(vocab.encode(prompt.wire[:before].decode())),
        vocab.encode(card.decode()), tuple(None if i == 248056 else i for i in ids[0, :n].tolist()),
        tuple(map(tuple, xyz[:n].tolist())), tuple(spans),
        b.Layout(grid=tuple(map(tuple, grid.tolist())), pixels_sha=sha(pixels.numpy().tobytes()),
                 attention=tuple(attention[0, :cut].tolist()), modality=tuple(types[0, :cut].tolist()),
                 reply_coordinates=tuple(map(tuple, xyz[n:cut].tolist()))),
        len(vocab.encode(text)),
    )
    return Inputs(ids[0], xyz, pixels, view)


def _image_runs(types: Tensor) -> list[tuple[int, int]]:
    edges = torch.diff(nn.functional.pad(types, (1, 1)))
    return list(zip((edges == 1).nonzero().flatten().tolist(),
                    (edges == -1).nonzero().flatten().tolist(), strict=True))


class _Head(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        # Use the same GEMV for one draw row and for each row of a forced batch.
        return torch.stack([nn.functional.linear(row, self.weight) for row in x])


class TinyAttention(nn.Module):
    """Frozen random causal linear attention. Small FP32 probe with FP64 prefix reductions."""

    def __init__(self, seed: int = 1729) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.embed = nn.Embedding(rt.V, 12)
            self.head = _Head(4, rt.V, bias=False)
        self.requires_grad_(False).eval()

    def new_cache(self) -> Tensor:
        """A fresh sum of keys and key-value outer products for this pass only."""
        return torch.zeros(4, 5, dtype=torch.float64)

    def forward(self, batch: Inputs, positions: tuple[int, ...], mode: str, cache: Tensor) -> Tensor:
        """Read preceding hidden states by streaming or by parallel causal prefix sums."""
        x = self.embed(batch.ids)
        image = batch.ids == 248056
        if mode != "next":
            x[image] += batch.pixels.reshape(int(image.sum()), 12, -1).mean(-1)
        x += (batch.positions.float() / 128).sin().repeat(1, 4)
        q, k, v = x.double().chunk(3, -1)
        q, k = q.relu() + 1, k.relu() + 1
        kv = k.unsqueeze(-1) * nn.functional.pad(v, (0, 1), value=1).unsqueeze(1)
        if mode == "forced":
            state = kv.cumsum(0)[list(positions)]
        elif mode == "next":
            require(len(kv) == 1 and positions == (0,) and not image.any(), "decode token")
            cache.add_(kv[0])
            state = cache.unsqueeze(0)
        else:
            require(mode == "incremental", "mode")
            n = len(batch.view.prompt)
            cache.copy_(kv[:n].sum(0))
            states = []
            for j in range(n - 1, positions[-1] + 1):
                if j >= n:
                    cache.add_(kv[j])
                if j in positions:
                    states.append(cache.clone())
            state = torch.stack(states)
        sums = (q[list(positions)].unsqueeze(-1) * state).sum(1)
        return self.head((sums[:, :-1] / sums[:, -1:]).float())


def fingerprint(model: nn.Module) -> str:
    """Bind the injected module type, parameter bytes and buffers."""
    return digest([type(model).__module__, type(model).__qualname__, [
        (k, list(v.shape), str(v.dtype), sha(v.contiguous().view(torch.uint8).numpy().tobytes()))
        for k, v in model.state_dict().items()
    ]])


class TensorReader:
    """Single-session synthetic reader. Inject an eval-only module with head and new_cache."""

    def __init__(self, root: Path, model: nn.Module, recorder: Recorder,
                 card: bytes, slot: Slot | FullReply, *,
                 execution: Callable[[ro.Draw], Execution] | None = None) -> None:
        self.execution = execution
        self.root, self.model, self.recorder = root, model, recorder
        self.card, self.slot = b.card_bytes(card), slot
        self.vocab = b.FrozenVocabulary(root)
        self.caches: list[Tensor] = []

    def _cache(self, prompt: ro.Prompt) -> tuple[Tensor, str]:
        model = self.model
        require(not any(layer.training for layer in model.modules())
                and all(not p.requires_grad and p.device.type == "cpu" for p in model.parameters())
                and fingerprint(model) == prompt.receiver.runtime, "unfrozen or wrong module")
        cache = model.new_cache()
        require(cache.device.type == "cpu" and cache.numel() and not cache.count_nonzero()
                and all(cache.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
                        for x in self.caches), "shared or dirty cache")
        self.caches.append(cache)
        return cache, digest([self.recorder.pid, cache.untyped_storage().data_ptr()])

    @torch.inference_mode()
    def _forward(self, prompt: ro.Prompt, inputs: Inputs, positions: tuple[int, ...],
                 mode: str, tap: Callable[[str, tuple[bytes, ...]], None]) -> Tensor:
        model = self.model
        cache, cache_id = self._cache(prompt)
        observed = []

        def hook(module: nn.Module, args: tuple, output: Tensor) -> None:
            require(not observed and output.shape == (len(positions), rt.V)
                    and output.device.type == "cpu" and output.dtype == torch.float32
                    and torch.isfinite(output).all().item(), "bad output head")
            blobs = tuple(row.numpy().tobytes() for row in output)
            observed.append(blobs)
            tap(cache_id, blobs)

        handle = model.head.register_forward_hook(hook, prepend=True)
        try:
            result = model(inputs, positions, mode, cache)
            require(observed and tuple(z.numpy().tobytes() for z in result) == observed[0]
                    and fingerprint(model) == prompt.receiver.runtime, "post-head drift")
            return result
        finally:
            handle.remove()
            cache.zero_()

    def draw(self, prompt: ro.Prompt, sampling: str, limit: int) -> ro.Draw:
        """Use only the registered sampling policy, never fall back to a scaffold."""
        if isinstance(self.slot, FullReply):
            require(sampling == self.slot.pin(), "full sampling policy")
            draw = self._complete(prompt, limit)
            if isinstance(self.slot, NativeReply) and self.slot.capture.ledger is not None:
                require(self.execution is not None, "missing executed action")
                self.recorder.executed(self.execution(draw))
            return draw
        prefix = self.vocab.encode(self.slot.prefix.decode())
        require(sampling == self.slot.pin() and len(prefix) < limit, "sampling policy")
        inputs = materialize(self.root, self.vocab, prompt, b"", prefix, draw=True)
        result = []

        def tap(cache: str, blobs: tuple[bytes, ...]) -> None:
            result.append(self.recorder.draw(prompt, inputs.view, cache, prefix, blobs))

        self._forward(prompt, inputs, (inputs.ids.numel() - 1,), "incremental", tap)
        return result[0]

    @torch.inference_mode()
    def _complete(self, prompt: ro.Prompt, limit: int) -> ro.Draw:
        batch = materialize(self.root, self.vocab, prompt, b"", (), draw=True)
        n = len(batch.view.prompt)
        require(0 < limit <= 32768 - n and len(batch.ids) == n, "full context")
        cache, cache_id = self._cache(prompt)
        ids: list[int] = []
        captured = []

        def hook(module: nn.Module, args: tuple, output: Tensor) -> None:
            require(not captured and output.shape == (1, rt.V) and output.dtype == torch.float32
                    and output.device.type == "cpu", "unexpected decoder head")
            blob = output[0].numpy().tobytes()
            response = self.recorder.token(n + len(ids) - 1, digest(ids), (blob,))
            captured.append((sha(blob), response))

        handle = self.model.head.register_forward_hook(hook, prepend=True)
        try:
            self.recorder.begin(prompt, batch.view, cache_id)
            for i in range(limit):
                output = self.model(batch, (0,) if i else (n-1,), "next" if i else "incremental", cache)
                require(len(captured) == 1, "missing raw row")
                pin, (token, draw) = captured.pop()
                require(sha(output[0].numpy().tobytes()) == pin, "post-head drift")
                ids.append(token)
                if draw is not None:
                    require(draw.ids == tuple(ids) and fingerprint(self.model) == prompt.receiver.runtime,
                            "generation drift")
                    return draw
                # After the last image all positions are text, so advance all three axes.
                batch = replace(batch, ids=torch.tensor([token]), positions=batch.positions[-1:] + 1)
            raise ValueError("unfinished response at token limit")
        finally:
            handle.remove()
            cache.zero_()

    def score(self, request: ro.ScoreRequest) -> ro.Reading:
        """Capture the same student sequence in two modes with disjoint caches."""
        p = request.prompt
        if isinstance(self.slot, FullReply):
            require(0 < len(request.indices) <= self.slot.max_selected, "selected row budget")
        card = self.card if request.arm == "teacher" else b""
        inputs = materialize(self.root, self.vocab, p, card, request.ids)
        positions = tuple(len(inputs.view.prompt) + i - 1 for i in request.indices)
        metadata = []

        def tap(cache: str, blobs: tuple[bytes, ...]) -> None:
            meta = ro.Reading(p.request, cache, inputs.view, request.ids, positions, (),
                              "synthetic-raw-fp32-causal", p.receiver, request.arm, request.mode)
            self.recorder.score(meta, blobs)
            metadata.append(meta)

        result = self._forward(p, inputs, positions, request.mode, tap)
        return replace(metadata[0], logits=tuple(z.numpy().copy() for z in result))
