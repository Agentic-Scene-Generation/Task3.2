"""Prefix-only F1 ADD support. No changes to the legacy MOVE/REMOVE gate."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Annotated, Iterable, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contract import require, sha
from .score_adapter import FIELDS, TOKENIZER, V, _END, _number

SCHEMA = "scenersi.f1.v2"
MAX_POSITIONS = 128
# Single-character tokens from the pinned numeric grammar in score_adapter.
_DECIMAL = {12: "-", 13: ".", **{i + 15: str(i) for i in range(10)}}
ADD = (248058, 198, 27, 1628, 89587, 736, 23802, 2270, 36061, 22076, 29, 198)
ASSET = (27, 15704, 28, 9560, 816, 29, 198)
CLOSE = (510, 1628, 29, 198, 248059)
_TAGS = {ASSET: "asset_id", **{k: v for k, v in FIELDS.items() if v in ("x", "y", "yaw")}}
CLOSED = (None, ())
Pin = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Index = Annotated[int, Field(ge=0)]
Token = Annotated[int, Field(ge=0, lt=V)]
Tokens = tuple[Token, ...]
Gate = tuple[str | None, tuple[int, ...]]


class StrictRecord(BaseModel):
    """Immutable F1 records, never a deployment or authorization receipt."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False,
                              revalidate_instances="always")
    protocol: Literal["scenersi.f1.v2"] = SCHEMA

    @classmethod
    def from_bytes(cls, raw: bytes) -> Self:
        """Require the complete canonical record, including version and key order."""
        require(type(raw) is bytes, "raw record required")
        record = cls.model_validate_json(raw)
        require(record.model_dump_json().encode() == raw, "noncanonical record")
        return record


def map_role(role: str) -> str | None:
    """Translate only the external furniture Designer identity."""
    return "furniture/designer" if role == "furniture.designer" else None


class AddSnapshot(StrictRecord):
    """Public assets only. Instance identifiers are a separate namespace."""

    role: str
    observed_version: Index
    current_version: Index
    assets: tuple[Tokens, ...]
    registry_sha: Pin
    tokenizer_sha: Pin

    @model_validator(mode="after")
    def check_names(self) -> AddSnapshot:
        """Reject ambiguous or control-bearing token sequences."""
        require(len(set(self.assets)) == len(self.assets), "ambiguous asset")
        for ids in self.assets:
            require(bool(ids) and all(i < 248000 and i not in (198, 271, 27, 29)
                                      for i in ids), "asset boundary")
        return self


class _Registry(StrictRecord):
    version: Index
    status: Literal["success"]
    available_assets: tuple[str, ...]


def load_snapshot(
    raw: bytes, registry_sha: str, tokenizer: bytes, role: str, current_version: int
) -> AddSnapshot:
    """Rebuild from pinned public registry bytes, never from a later tool result."""
    require(type(raw) is bytes and type(tokenizer) is bytes and sha(raw) == registry_sha
            and sha(tokenizer) == TOKENIZER, "registry/tokenizer pin")
    mapped = map_role(role)
    require(mapped is not None, "role")
    registry = _Registry.from_bytes(raw)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_buffer(tokenizer)

    def encode(text: str) -> Tokens:
        return tuple(tok.encode(text, add_special_tokens=False).ids)

    header = "<tool_call>\n<function=add_furniture_to_scene_tool>\n"
    end = "\n</parameter>\n"
    close = "</function>\n</tool_call>"
    require(encode(header) == ADD and encode(end + close) == _END + CLOSE, "ADD boundary")
    for tag, field in _TAGS.items():
        require(encode(f"<parameter={field}>\n") == tag, "parameter encoding")
    require(all(encode(text) == (token,) for token, text in _DECIMAL.items()),
            "numeric encoding")
    assets = []
    for name in registry.available_assets:
        require(name.isprintable() and not any(c.isspace() or c in "<>" for c in name),
                "unsafe asset")
        ids = encode(name)
        require(encode(header + "<parameter=asset_id>\n" + name + end) == ADD + ASSET + ids + _END
                and tok.decode(list(ids), skip_special_tokens=False) == name, "asset fusion")
        assets.append(ids)
    return AddSnapshot(role=mapped, observed_version=registry.version,
                       current_version=current_version, assets=tuple(assets),
                       registry_sha=registry_sha, tokenizer_sha=TOKENIZER)


@dataclass(frozen=True)
class Selection:
    """A generated offset and its pre-token support, never a physical row."""

    j: int
    field: str
    support: Tokens


def _start(prefix: Tokens) -> int | None:
    if (not isinstance(prefix, tuple) or len(prefix) > 32768
            or any(type(t) is not int or not 0 <= t < V for t in prefix)
            or prefix.count(248058) != 1 or 248059 in prefix):
        return None
    start = prefix.index(248058)
    pre = prefix[:start]
    if pre:
        if pre[-1] in (198, 271):
            pre = pre[:-1]
        if (not pre or pre[-1] != 248069 or pre.count(248069) != 1
                or pre.count(248068) > 1 or (248068 in pre and pre[0] != 248068)):
            return None
    if prefix[start:start + len(ADD)] == ADD:
        return start + len(ADD)
    return None


def _parse(prefix: Tokens, snapshot: AddSnapshot, complete: bool) -> tuple[Gate, list[Selection]]:
    """Validate in wire order. A complete reply may veto but never open a past gate."""
    if (not isinstance(snapshot, AddSnapshot) or snapshot.role != "furniture/designer"
            or snapshot.tokenizer_sha != TOKENIZER or not snapshot.assets
            or snapshot.current_version != snapshot.observed_version):
        return CLOSED, []
    try:
        AddSnapshot.model_validate(snapshot)
    except ValueError:
        return CLOSED, []
    cursor = _start(prefix)
    if cursor is None:
        return CLOSED, []
    seen = set()
    selected = []
    while cursor < len(prefix):
        match = next(((tag, key) for tag, key in _TAGS.items()
                      if prefix[cursor:cursor + len(tag)] == tag), None)
        if not match or match[1] in seen:
            return CLOSED, []
        tag, key = match
        seen.add(key)
        cursor += len(tag)
        stop = prefix.index(198, cursor) if 198 in prefix[cursor:] else len(prefix)
        value = prefix[cursor:stop]
        if key == "asset_id":
            if value not in snapshot.assets:
                return CLOSED, []
        else:
            valid, support = _number(value)
            if stop == len(prefix):
                if not complete and "asset_id" in seen and support:
                    return (key, support), []
                return CLOSED, []
            if not valid or not math.isfinite(float("".join(_DECIMAL[t] for t in value))):
                return CLOSED, []
            if complete and "asset_id" in seen:
                for j in range(cursor, stop):
                    field, allowed = gate_add(prefix[:j], snapshot)
                    if field != key or prefix[j] not in allowed:
                        return CLOSED, []
                    selected.append(Selection(j, field, allowed))
                    if len(selected) > MAX_POSITIONS:
                        raise ValueError("position limit")
        if prefix[stop:stop + len(_END)] != _END:
            return CLOSED, []
        cursor = stop + len(_END)
    if complete and {"asset_id", "x", "y"} <= seen:
        return CLOSED, selected
    return CLOSED, []


def gate_add(prefix: tuple[int, ...], snapshot: AddSnapshot) -> Gate:
    """Allow only numeric continuations visible before the next generated token."""
    return _parse(prefix, snapshot, False)[0]


def positions(reply: Tokens, snapshot: AddSnapshot) -> tuple[Selection, ...]:
    """Discard incomplete or batched replies without labelling omitted defaults."""
    if (reply[-len(CLOSE):] != CLOSE or len(reply) > 32768
            or any(type(t) is not int for t in reply[-len(CLOSE):])):
        return ()
    return tuple(_parse(reply[:-len(CLOSE)], snapshot, True)[1])


def coverage(replies: Iterable[Tokens], snapshot: AddSnapshot) -> dict[str, int]:
    """Count matching heads, first-tool exposure and traceable field coverage."""
    counts = dict(adds=0, attributable=0, first_tool=0, batch_omitted=0, x=0, y=0, yaw=0)
    for reply in replies:
        starts = [i for i, t in enumerate(reply) if t == ADD[0]]
        adds = sum(reply[i:i + len(ADD)] == ADD for i in starts)
        counts["adds"] += adds
        if starts and reply[starts[0]:starts[0] + len(ADD)] == ADD:
            counts["first_tool"] += 1
        if len(starts) > 1:
            counts["batch_omitted"] += adds
        fields = {s.field for s in positions(reply, snapshot)}
        counts["attributable"] += int(bool(fields))
        for field in fields:
            counts[field] += 1
    return counts
