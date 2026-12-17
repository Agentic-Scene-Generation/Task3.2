"""F2 byte-exact coverage for the public furniture tool grammar, independent of F1."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from decimal import Decimal
import math
import re

from .contract import require

KINDS = frozenset({"observe", "write", "asset", "x", "y", "yaw"})
_OPEN = b"<tool_call>\n<function"
_CLOSE = b"</function>\n</tool_call>"
_HEADER = re.compile(rb"(=add_furniture_to_scene_tool|=observe_scene|=list_available_assets)>\n")
_PARAM = re.compile(rb"<parameter=(asset_id|x|y|yaw)>\n([^<>\r\n]+)\n</parameter>\n")
_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


@dataclass(frozen=True)
class Segment:
    """Half-open byte range and complete token indices for one semantic choice."""

    call: int
    kind: str
    start: int
    end: int
    indices: tuple[int, ...]
    reason: str | None
    crossing: tuple[int, ...]


def _calls(body: bytes) -> list[list[tuple[str, int, int]]]:
    """Consume complete calls without searching for numeric substrings."""
    cursor = body.find(b"<tool_call>")
    if cursor < 0:
        require(b"<function" not in body and b"</tool_call>" not in body, "broken prefix")
        return []
    pre = body[:cursor]
    require(not any(s in pre for s in (b"<function", b"</tool_call>", b"<parameter=",
                                       b"<tool_response>", b"<|im_end|>")), "invalid preamble")
    if b"<think>" in pre or b"</think>" in pre:
        require(pre.count(b"</think>") == 1 and pre.count(b"<think>") <= 1
                and pre.find(b"<think>") < pre.find(b"</think>"), "thought boundary")
    calls = []
    while cursor < len(body):
        require(body.startswith(_OPEN, cursor), "tool boundary")
        head = _HEADER.match(body, cursor + len(_OPEN))
        if head is None:
            raise ValueError("unsupported tool")
        write = head[1] == b"=add_furniture_to_scene_tool"
        # '=' belongs to the operation selector: the tokenizer can fuse '=add'.
        spans = [("write" if write else "observe", *head.span(1))]
        cursor = head.end()
        seen = set()
        while param := _PARAM.match(body, cursor):
            field = param[1].decode()
            require(write and field not in seen, "unexpected or duplicate parameter")
            seen.add(field)
            if field == "asset_id":
                require(not any(c.isspace() for c in param[2].decode()), "asset syntax")
                field = "asset"
            else:
                require(bool(_NUMBER.fullmatch(param[2])) and math.isfinite(float(param[2])),
                        "numeric syntax")
            spans.append((field, *param.span(2)))
            cursor = param.end()
        require(not write or {"asset_id", "x", "y"} <= seen, "missing ADD field")
        require(body.startswith(_CLOSE, cursor), "tool termination")
        cursor += len(_CLOSE)
        calls.append(spans)
        if body.startswith(b"\n<tool_call>", cursor):
            cursor += 1
    return calls


def segment_reply(
    raw: bytes, pieces: tuple[bytes, ...], *, assets: frozenset[str], observed: bool,
    terminal: bytes = b"",
) -> tuple[Segment, ...]:
    """Parse exact reply bytes. Keep ambiguous segments for accounting only."""
    require(type(raw) is bytes and type(pieces) is tuple
            and all(type(p) is bytes and p for p in pieces)
            and b"".join(pieces) == raw, "token byte replay")
    require(type(observed) is bool and type(assets) is frozenset
            and all(type(asset) is str and asset for asset in assets), "public state")
    require(type(terminal) is bytes and terminal in (b"", b"\n", b"<|im_end|>")
            and raw.endswith(terminal), "terminal contract")
    raw.decode("utf-8")
    calls = _calls(raw.removesuffix(terminal))
    boundaries = [0]
    for piece in pieces:
        boundaries.append(boundaries[-1] + len(piece))
    result = []
    for call, fields in enumerate(calls):
        reason = None
        if len(calls) != 1:
            reason = "AMBIGUOUS_BATCH"
        elif fields[0][0] == "write":
            asset = next(raw[a:b].decode() for k, a, b in fields if k == "asset")
            if not observed:
                reason = "MISSING_OBSERVATION"
            elif asset not in assets:
                reason = "UNBOUND_ASSET"
        bound = False
        for kind, start, end in fields:
            first, last = bisect_left(boundaries, start), bisect_left(boundaries, end)
            crossing = tuple(sorted({idx - 1 for idx, offset in ((first, start), (last, end))
                                     if boundaries[idx] != offset}))
            denied = reason
            if crossing:
                denied = denied or "CROSSING_TOKEN"
            if kind == "asset":
                bound = True
            if kind in ("x", "y", "yaw") and not bound:
                denied = denied or "ASSET_NOT_YET_BOUND"
            if kind == "yaw":
                value = Decimal(raw[start:end].decode())
                if value == value.to_integral_value() and int(value) % 360 == 0:
                    denied = denied or "DEFAULT_EQUIVALENT"
            result.append(Segment(call, kind, start, end, () if denied else tuple(range(first, last)),
                                  denied, crossing))
    return tuple(result)


def loss_mask(segments: tuple[Segment, ...], approved: frozenset[str]) -> tuple[int, ...]:
    """Restrict direct supervision to the independently calibrated categories."""
    require(type(approved) is frozenset and approved <= KINDS, "unapproved category")
    indices = []
    last = 0
    for part in segments:
        require(last <= part.start < part.end and part.kind in KINDS, "overlapping segments")
        last = part.end
        if part.kind in approved and part.reason is None:
            require(bool(part.indices) and not part.crossing, "unresolved token")
            indices.extend(part.indices)
    require(all(type(i) is int and i >= 0 for i in indices)
            and indices == sorted(set(indices)), "mask order")
    return tuple(indices)
