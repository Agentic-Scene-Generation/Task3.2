"""F1 exact card and isolated forced-prefix alignment. No inferred native rows."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Literal

from pydantic import Field, model_validator

from ..memory.experience_v2 import parse_visible, visible
from .add_gate import AddSnapshot, Index, Pin, StrictRecord, Token, Tokens, load_snapshot
from .contract import EFFECTIVE_SHA, TEMPLATE_SHA, digest, require, sha
from .score_adapter import TOKENIZER

CARD_SHA = {
    "joint": "451627dc35dcb95f503b4634f5bbcb0bba474e94f542d71147c4aff6105e78e4",
    "access": "423ea75aaf2131f3fdf73512678a52d79bd59e42697afe8aa0b197a042da6948",
}


def card_bytes(raw: bytes) -> bytes:
    """Accept only B's byte-exact F1 vectors, never a control or envelope."""
    kind = parse_visible(raw)
    require(raw == visible(kind) and sha(raw) == CARD_SHA[kind], "card drift")
    return raw


def encode_card(
    tokenizer: bytes, raw: bytes, *, before: str = "", after: str = ""
) -> Tokens:
    """Rebuild the card at its text boundaries. Reject cross-slot token fusion."""
    require(sha(tokenizer) == TOKENIZER, "tokenizer drift")
    text = card_bytes(raw).decode("utf-8")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_buffer(tokenizer)

    def encode(value: str) -> Tokens:
        return tuple(tok.encode(value, add_special_tokens=False).ids)

    ids = encode(text)
    require(ids and tok.decode(list(ids), skip_special_tokens=False) == text, "card encoding")
    left, right = encode(before), encode(after)
    require(encode(before + after) == left + right
            and encode(before + text + after) == left + ids + right, "card boundary")
    return ids


class Span(StrictRecord):
    """Observed image slots, half open in the expanded prompt."""

    image_sha: Pin
    start: Index
    end: Index


class Layout(StrictRecord):
    """CPU capture across the complete unpadded prompt and forced reply."""

    grid: tuple[tuple[Index, Index, Index], tuple[Index, Index, Index]]
    pixels_sha: Pin
    attention: Tokens
    modality: Tokens
    reply_coordinates: tuple[tuple[Index, Index, Index], ...]


class Trace(StrictRecord):
    """Private reference trace. The caller supplies actual bytes and expanded slots."""

    origin: Literal["synthetic"]
    stream: Literal["student", "repeat", "teacher"]
    role: Literal["furniture.designer"]
    policy_sha: Pin
    controller_sha: Pin
    tools_sha: Pin
    history_sha: Pin
    cache_sha: Pin
    observation: AddSnapshot
    wire: bytes
    wire_sha: Pin
    byte_offset: Index
    card: bytes
    token_offset: Index
    inserted: Tokens
    prompt: tuple[Token | None, ...]
    coordinates: tuple[tuple[Index, ...], ...]
    views: tuple[Span, Span]
    reply: Tokens
    clipped: bool
    layout: Layout | None = Field(default=None, exclude_if=lambda x: x is None)

    @model_validator(mode="after")
    def check(self) -> Trace:
        """Reject inferred expansions, clipped inputs and control-as-teacher traces."""
        require(self.clipped is False and 0 < len(self.prompt) <= 32768 - len(self.reply),
                "context")
        require(self.observation.role == "furniture/designer"
                and self.observation.tokenizer_sha == TOKENIZER
                and self.observation.current_version == self.observation.observed_version,
                "snapshot")
        require(bool(self.wire) and sha(self.wire) == self.wire_sha, "wire hash")
        require(0 <= self.byte_offset <= len(self.wire)
                and self.wire[self.byte_offset:self.byte_offset + len(self.card)] == self.card,
                "card slot")
        if self.stream == "teacher":
            card_bytes(self.card)
            require(bool(self.inserted) and self.wire.count(self.card) == 1, "teacher slot")
        else:
            require(not self.card and not self.inserted, "unexpected insertion")
        require(all(visible(kind) not in self.base_wire() for kind in CARD_SHA), "card leak")
        start = self.token_offset
        end = start + len(self.inserted)
        first, second = self.views
        require(self.prompt[start:end] == self.inserted
                and end <= first.start < first.end <= second.start < second.end <= len(self.prompt)
                and first.image_sha != second.image_sha, "image order or insertion")
        require(len(self.coordinates) == len(self.prompt), "position count")
        for i, (token, position) in enumerate(zip(self.prompt, self.coordinates, strict=True)):
            image = first.start <= i < first.end or second.start <= i < second.end
            require((token is None) == image and len(position) == len(self.coordinates[0]) > 0,
                    "expansion")
        return self

    def base_wire(self) -> bytes:
        """Remove exactly the registered raw insertion, without reserialization."""
        return self.wire[:self.byte_offset] + self.wire[self.byte_offset + len(self.card):]

    def identity(self) -> str:
        """Bind metadata and independent raw-byte pins for in-memory score records."""
        meta = self.model_dump(exclude={"wire", "card"}, exclude_none=True)
        return digest(meta | {"card_sha": sha(self.card)})


def align(student: Trace, other: Trace) -> None:
    """Validate forced scoring with no change outside the pre-image card slot."""
    Trace.model_validate(student)
    Trace.model_validate(other)
    require(student.stream == "student" and other.stream in ("repeat", "teacher")
            and student.cache_sha != other.cache_sha, "stream/cache")
    require(student.base_wire() == other.base_wire() and student.byte_offset == other.byte_offset
            and student.token_offset == other.token_offset and student.reply == other.reply
            and student.history_sha == other.history_sha and student.tools_sha == other.tools_sha
            and student.policy_sha == other.policy_sha
            and student.controller_sha == other.controller_sha
            and student.observation == other.observation, "forced context")
    k, shift = student.token_offset, len(other.inserted)
    # The slot precedes both images in an unpadded, untruncated text prefix.
    # No student row corresponds to an inserted token, so validate those rows directly.
    axes = len(student.coordinates[0])
    for j in range(k, k + shift):
        require(other.coordinates[j] == (j,) * axes, "inserted position drift")
    require(student.prompt == other.prompt[:k] + other.prompt[k + shift:], "prompt drift")
    for source, target in zip(student.views, other.views, strict=True):
        require(source.image_sha == target.image_sha and source.start + shift == target.start
                and source.end + shift == target.end, "view drift")
    for j, position in enumerate(student.coordinates):
        delta = shift if j >= k else 0
        require(tuple(v + delta for v in position) == other.coordinates[j + delta],
                "position drift")


def common_prefix(left: Tokens, right: Tokens) -> int:
    """Natural samples are comparable only up to the first divergence."""
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


# F2 control text is pre-registered, never a visible teacher card.
CONTROL_SHA = {
    "joint": "94758451a00e0bfc10c732ba98c915b9d4ce53e3775d602bcaa04d57104c0fda",
    "access": "85f46a64f411c90751cf7f04a9abf4c66855c0fe337b3b7e7f61bea6710c644e",
}


def check_slots(
    encode: Callable[[str], Tokens], before: str, after: str, control: bytes, card: bytes,
) -> tuple[Tokens, Tokens, Tokens]:
    """Check complete empty, Z and M renders using one encoder before any arm."""
    kind = parse_visible(card_bytes(card))
    require(type(control) is bytes and sha(control) == CONTROL_SHA[kind], "control pin")
    left, right = encode(before), encode(after)
    slots = []
    for name, raw in (("empty", b""), ("Z", control), ("M", card)):
        text = raw.decode("utf-8")
        ids = encode(text)
        full = encode(before + text + after)
        require(bool(ids) == bool(raw) and full == left + ids + right, f"{name} boundary")
        require(isinstance(full, tuple) and len(full) <= 32768
                and all(type(v) is int and 0 <= v < 248320 for v in full), "slot tokens")
        slots.append(ids)
    require(len(slots[1]) == len(slots[2]) and slots[1] != slots[2], "unmatched control")
    return slots[0], slots[1], slots[2]


def frozen_slots(
    tokenizer: bytes, before: str, after: str, control: bytes, card: bytes,
) -> tuple[Tokens, Tokens, Tokens]:
    """Use the pinned tokenizer for the full three-arm text boundary audit."""
    require(sha(tokenizer) == TOKENIZER, "tokenizer drift")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_buffer(tokenizer)

    def encode(value: str) -> Tokens:
        ids = tok.encode(value, add_special_tokens=False).ids
        require(tok.decode(ids, skip_special_tokens=False) == value, "token replay")
        return tuple(ids)

    return check_slots(encode, before, after, control, card)


PROCESSOR_SHA = "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b"
CONFIG_SHA = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"


def _pinned(path: Path, pin: str) -> bytes:
    raw = path.read_bytes()
    require(sha(raw) == pin, f"processor drift: {path.name}")
    return raw


class FrozenVocabulary:
    """Read a pinned local vocabulary. No model, downloads, or remote code."""

    def __init__(self, root: Path) -> None:
        from tokenizers import Tokenizer

        self.raw = _pinned(root / "tokenizer-compat/tokenizer.json", TOKENIZER)
        self._tok = Tokenizer.from_buffer(self.raw)

    def encode(self, text: str) -> Tokens:
        """Reject lossy encodings, including normalizations changing the source."""
        ids = self._tok.encode(text, add_special_tokens=False).ids
        require(self._tok.decode(ids, skip_special_tokens=False) == text, "token replay")
        return tuple(ids)

    def decode(self, ids: Tokens) -> bytes:
        """Decode a sampled sequence including all control and termination tokens."""
        return self._tok.decode(list(ids), skip_special_tokens=False).encode()

    def recover(self, ids: Tokens, original: bytes) -> tuple[bytes, ...]:
        """Recover actual pieces for a canonical reply; fail on ambiguous byte splits."""
        require(type(ids) is tuple and all(type(i) is int and 0 <= i < 248320 for i in ids)
                and type(original) is bytes, "invalid reply")
        decoded = self._tok.decode(list(ids), skip_special_tokens=False)
        require(decoded.encode() == original and self.encode(decoded) == ids, "reply ID drift")
        pieces = tuple(self._tok.decode([i], skip_special_tokens=False).encode() for i in ids)
        require(all(pieces) and b"".join(pieces) == original, "ambiguous token bytes")
        return pieces

    def registry(self, raw: bytes, snapshot: AddSnapshot, names: frozenset[str]) -> None:
        """Rebuild every visible short name in registry order, even unused assets."""
        actual = load_snapshot(raw, snapshot.registry_sha, self.raw, "furniture.designer",
                               snapshot.current_version)
        require(actual == snapshot and actual.observed_version == actual.current_version,
                "asset encoding drift")
        public = json.loads(raw)["available_assets"]
        require(frozenset(public) == names, "public asset names")
        for name, ids in zip(public, snapshot.assets, strict=True):
            self.recover(ids, name.encode())


@dataclass(frozen=True)
class FrozenSource:
    """Independently supplied, pre-image slot. Only the two-image CPU fixture grammar."""

    messages: bytes
    tools: bytes
    images: tuple[bytes, bytes]
    registry: bytes
    control: bytes
    card: bytes
    reply: bytes

    def pin(self) -> str:
        """Compute the manifest fingerprint to compare with an external reservation."""
        return digest([sha(self.messages), sha(self.tools), list(map(sha, self.images)),
                       sha(self.registry), sha(self.control), sha(self.card), sha(self.reply)])


@dataclass(frozen=True)
class Expansion:
    """An independently reconstructed rendered prompt and its unpadded visual layout."""

    wire: bytes
    byte_offset: int
    token_offset: int
    inserted: Tokens
    prompt: tuple[int | None, ...]
    coordinates: tuple[tuple[int, ...], ...]
    views: tuple[Span, Span]
    layout: Layout
    text_tokens: int

    def verify(self, trace: Trace) -> None:
        """Compare every slot rather than trusting a refreshed prefix digest."""
        require(trace.wire == self.wire and trace.byte_offset == self.byte_offset
                and trace.token_offset == self.token_offset and trace.inserted == self.inserted,
                "rendered input drift")
        require(trace.views == self.views and trace.prompt == self.prompt, "visual expansion drift")
        require(trace.coordinates == self.coordinates, "reconstructed position drift")
        require(trace.layout == self.layout, "grid, mask or reply position drift")


def rebuild_views(
    root: Path, source: FrozenSource, source_pin: str
) -> tuple[Expansion, Expansion, Expansion]:
    """Rebuild P/Z/M from the frozen template, original messages and two PNGs on CPU."""
    require(bool(source.reply), "missing reply")
    return _expand(root, source, source_pin)


def prepare_views(
    root: Path, source: FrozenSource, source_pin: str
) -> tuple[Expansion, Expansion, Expansion]:
    """Freeze P/Z/M before drawing a response. Never accept a prefilled completion."""
    require(source.reply == b"", "prefilled response")
    return _expand(root, source, source_pin)


def _expand(
    root: Path, source: FrozenSource, source_pin: str
) -> tuple[Expansion, Expansion, Expansion]:
    require(source.pin() == source_pin and len(source.images) == 2, "source drift")
    from PIL import Image
    import tokenizers
    import torch
    import transformers
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel
    from transformers.utils.chat_template_utils import render_jinja_template

    require(transformers.__version__ == "5.27.1" and tokenizers.__version__ == "0.23.3",
            "processor version")
    vocab = FrozenVocabulary(root)
    raw_template = _pinned(root / "tokenizer-compat/chat_template.jinja", TEMPLATE_SHA)
    template = raw_template.removesuffix(b"\n")
    require(sha(template) == EFFECTIVE_SHA, "effective template")
    reply = vocab.encode(source.reply.decode())
    require(248056 not in reply, "reply modality")
    config = json.loads(_pinned(root / "config.json", CONFIG_SHA))
    pre = json.loads(_pinned(root / "preprocessor_config.json", PROCESSOR_SHA))
    merge = config["vision_config"]["spatial_merge_size"]
    require(merge == pre["merge_size"] and config["image_token_id"] == 248056, "vision config")
    images = []
    for raw in source.images:
        with Image.open(BytesIO(raw)) as im:
            require(im.format == "PNG" and im.size == (1536, 1536), "view input")
            images.append(im.convert("RGB"))
    processor = Qwen2VLImageProcessor.from_dict(pre)
    vision = processor(images=images, return_tensors="pt")
    grid, pixels = vision["image_grid_thw"], vision["pixel_values"]
    require(grid.shape == (2, 3) and pixels.device.type == "cpu" and pixels.dtype == torch.float32
            and bool(torch.isfinite(pixels).all()), "image preprocessing")
    pixels_sha = sha(pixels.numpy().tobytes())
    messages = json.loads(source.messages)
    tools = json.loads(source.tools)
    # This compatibility renderer handles literal text only, never injected control IDs.
    plain = json.dumps([messages, tools], ensure_ascii=False)
    require("<|" not in plain and "<think>" not in plain and "<tool_call>" not in plain,
            "reserved marker in source")
    content = messages[-1]["content"]
    require(messages[-1]["role"] == "user" and isinstance(content, list)
            and len(content) >= 3 and content[-3]["type"] == "text"
            and content[-2:] == [{"type": "image"}, {"type": "image"}], "image slot")
    prefix = content[-3]["text"]

    def render(card: bytes) -> str:
        content[-3]["text"] = prefix + card.decode()
        texts, _ = render_jinja_template(
            conversations=[messages], chat_template=template.decode(), tools=tools,
            add_generation_prompt=True, reasoning_effort="high", preserve_thinking=True,
        )
        return texts[0]

    base = render(b"")
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    require(base.count(marker) == 2 and base.count("<|image_pad|>") == 2, "image count")
    start = base.index(marker)
    before, after = base[:start], base[start:]
    slots = check_slots(vocab.encode, before, after, source.control, source.card)
    # Use the pinned library's parameter-free position routines. Never instantiate weights.
    geometry = SimpleNamespace(
        config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=merge))
    )
    geometry.get_vision_position_ids = Qwen4MoeModel.get_vision_position_ids.__get__(geometry)
    result = []
    for card, inserted in zip((b"", source.control, source.card), slots, strict=True):
        text = render(card)
        require(text == before + card.decode() + after, "template insertion")
        ids = vocab.encode(text)
        prompt, spans = [], []
        for token in ids:
            if token != config["image_token_id"]:
                prompt.append(token)
                continue
            k = len(spans)
            count = int(grid[k].prod()) // (merge ** 2)
            spans.append(Span(image_sha=sha(source.images[k]), start=len(prompt),
                              end=len(prompt) + count))
            prompt.extend([None] * count)
        require(len(spans) == 2 and spans[0].image_sha != spans[1].image_sha
                and len(prompt) + len(reply) <= 32768, "visual expansion")
        full_ids = [248056 if x is None else x for x in prompt] + list(reply)
        inputs = torch.tensor([full_ids], device="cpu")
        mask = torch.ones_like(inputs)
        types = (inputs == 248056).int()
        coords, _ = Qwen4MoeModel.get_rope_index(
            geometry, inputs, types, image_grid_thw=grid, attention_mask=mask,
        )
        positions = tuple(map(tuple, coords[:, 0].T.tolist()))
        layout = Layout(grid=tuple(map(tuple, grid.tolist())), pixels_sha=pixels_sha,
                        attention=tuple(mask[0].tolist()),
                        modality=tuple(types[0].tolist()), reply_coordinates=positions[len(prompt):])
        result.append(Expansion(
            text.encode(), len(before.encode()), len(vocab.encode(before)), inserted,
            tuple(prompt), positions[:len(prompt)], tuple(spans), layout, len(ids),
        ))
    return result[0], result[1], result[2]
