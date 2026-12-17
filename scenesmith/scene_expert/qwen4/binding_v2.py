"""F1 exact card and isolated forced-prefix alignment. No inferred native rows."""

from __future__ import annotations

from typing import Callable, Literal

from pydantic import model_validator

from ..memory.experience_v2 import parse_visible, visible
from .add_gate import AddSnapshot, Index, Pin, StrictRecord, Token, Tokens
from .contract import digest, require, sha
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
        return digest(self.model_dump(exclude={"wire", "card"}) | {"card_sha": sha(self.card)})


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
