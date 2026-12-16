"""Private CPU evidence for an isolated, visible card insertion before both views."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

from .contract import BUNDLE_SHA, ROOT, TEMPLATE_SHA, file_sha, require, sha, digest
from .encoding import TwoViewEncoder
from .score_adapter import TOKENIZER


def _visible(raw: bytes) -> str:
    from ..astra.responses_wire import parse

    data = parse(raw)
    options = {
        "condition": {"anchor_visible", "opening_unverified", "roles_unbound"},
        "relation": {"access", "near", "facing", "support"},
        "procedure": {
            "observe_first",
            "reserve_access",
            "verify_anchor",
            "check_joint_fit",
        },
        "boundary": {"unknown_direction", "blocked_path", "ambiguous_role"},
    }
    require(
        list(data) == [*options, "reobserve"]
        and data["reobserve"] is True
        and all(data[k] in choices for k, choices in options.items())
        and raw == json.dumps(data, separators=(",", ":")).encode(),
        "nonpublic card",
    )
    return raw.decode()


def _expanded(
    encoder: TwoViewEncoder, text: str, images: list, views: list[str]
) -> dict:
    batch = encoder(
        text=[text], images=images, return_tensors="pt", add_special_tokens=False
    )
    ids = batch["input_ids"][0].tolist()
    require(len(ids) <= 32768, "context overflow")
    grid = batch["image_grid_thw"].tolist()
    merge = encoder.image_processor.merge_size
    spans = []
    positions = []
    cursor = 0
    pad = encoder.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    for frames, h, w in grid:
        start = ids.index(pad, len(positions))
        while len(positions) < start:
            positions.append([cursor] * 3)
            cursor += 1
        height, width = h // merge, w // merge
        end = start + height * width
        require(frames == 1 and ids[start:end] == [pad] * (end - start), "vision span")
        spans.append([start, end])
        positions.extend(
            [cursor, cursor + y, cursor + x]
            for y in range(height)
            for x in range(width)
        )
        cursor += max(height, width)
    while len(positions) < len(ids):
        positions.append([cursor] * 3)
        cursor += 1
    return dict(
        ids=ids,
        positions=positions,
        views=views,
        spans=spans,
        grid=grid,
        rendered_sha256=sha(text.encode()),
        merge=merge,
    )


def bind(
    processor_path: Path,
    messages: list,
    tools: list,
    images: tuple[bytes, bytes],
    payload: bytes,
    **template_kwargs: object,
) -> dict:
    """Encode both full renders independently. Positions are a CPU grid reference only."""
    from PIL import Image
    from .contract import ALIAS, chat_template_kwargs_from_effort, effort

    card = _visible(payload)
    params = chat_template_kwargs_from_effort(effort("furniture", "designer"), ALIAS)[
        "chat_template_kwargs"
    ]
    require(not template_kwargs or template_kwargs == params, "template override")
    path = Path(processor_path)
    require(
        file_sha(path / "tokenizer.json") == TOKENIZER
        and file_sha(path / "chat_template.jinja") == TEMPLATE_SHA,
        "tokenizer or template mismatch",
    )
    encoder = TwoViewEncoder(path, ROOT, BUNDLE_SHA)
    pictures = []
    for raw in images:
        with Image.open(BytesIO(raw)) as im:
            require(
                im.format == "PNG" and im.size == (1536, 1536), "native PNG required"
            )
            pictures.append(im.convert("RGB"))
    views = [sha(x.tobytes()) for x in pictures]
    require(len(views) == len(set(views)) == 2, "invalid views")
    require(
        messages[-1]["role"] == "user"
        and isinstance(messages[-1]["content"], list)
        and sum(x["type"] == "image" for x in messages[-1]["content"]) == 2
        and "<|" not in json.dumps([messages, tools]),
        "reserved input or unbound views",
    )
    rendered = encoder.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
        **params,
    )
    marker = "<|vision_start|>"
    require(rendered.count(marker) == 2 and card not in rendered, "ambiguous slot")
    left, right = rendered.split(marker, 1)
    augmented = left + card + marker + right
    tok = encoder.tokenizer

    def ids(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False, truncation=False)

    offset = len(ids(left))
    added = ids(card)
    base = _expanded(encoder, rendered, pictures, views)
    teacher = _expanded(encoder, augmented, pictures, views)
    k = len(added)
    require(
        k > 0
        and ids(rendered) == ids(left) + ids(marker + right)
        and ids(augmented) == ids(left) + added + ids(marker + right)
        and base["ids"][:offset] == ids(left)
        and teacher["ids"] == base["ids"][:offset] + added + base["ids"][offset:]
        and teacher["spans"] == [[a + k, b + k] for a, b in base["spans"]]
        and teacher["positions"]
        == base["positions"][:offset]
        + [[i] * 3 for i in range(offset, offset + k)]
        + [[v + k for v in row] for row in base["positions"][offset:]],
        "boundary fusion or position drift",
    )
    data = dict(
        schema="worker.visible_insert.v1",
        student=base,
        teacher=teacher,
        rendered=[rendered, augmented],
        processor_bundle_sha256=BUNDLE_SHA,
        position_source="cpu_grid_reference",
        native_verified=False,
        template_sha256=TEMPLATE_SHA,
        tokenizer_sha256=TOKENIZER,
        payload_sha256=sha(payload),
        payload=card,
        offset=offset,
        byte_offset=len(left.encode()),
        messages_sha256=sha(
            json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()
        ),
        tools_sha256=sha(
            json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode()
        ),
        view_order=["top", "side"],
        png_sha256=[sha(x) for x in images],
        params=params,
        card_ids=added,
    )
    return dict(data, encoding_receipt=digest(data))
