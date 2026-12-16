"""Independent visible-card audit using raw BPE, Jinja and a fixed 1536 grid."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

from .schema import Sample, check, digest
from .teacher import Encoding
from ..repair_wire import _read_json
from ...prospective_sources import verified_bytes
from ...qwen4 import contract
from ...qwen4.score_adapter import TOKENIZER


def _json(data: object) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _expand(tokens: list[int], pad: int) -> tuple[list[int], list, list]:
    # 1536 / 16 pixels per patch / 2 spatial merge = 48. Each image consumes
    # 2304 sequence entries, but advances the rotary coordinate by only 48.
    ids, spans, positions = [], [], []
    n = 0
    for token in tokens:
        if token != pad:
            ids.append(token)
            positions.append([n, n, n])
            n += 1
            continue
        spans.append([len(ids), len(ids) + 2304])
        ids.extend([token] * 2304)
        positions.extend([n, n + i // 48, n + i % 48] for i in range(2304))
        n += 48
    check(len(spans) == 2 and len(ids) <= 32768, "image expansion")
    return ids, spans, positions


def reconstruct(
    path: Path, request: dict, images: tuple[bytes, bytes], payload: bytes, proof: dict
) -> None:
    """Rebuild from pre-card inputs. Never tokenize a Worker-supplied payload."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from PIL import Image
    from tokenizers import Tokenizer

    params = contract.chat_template_kwargs_from_effort(
        contract.effort("furniture", "designer"), contract.ALIAS
    )["chat_template_kwargs"]
    messages, tools = request["messages"], request["tools"]
    check(
        proof["schema"] == "worker.visible_insert.v1"
        and proof.get("processor_bundle_sha256") == contract.BUNDLE_SHA
        and proof["payload_sha256"] == digest(payload)
        and proof["payload"] == payload.decode()
        and proof["messages_sha256"] == digest(_json(messages))
        and proof["tools_sha256"] == digest(_json(tools))
        and proof["params"] == request["chat_template_kwargs"] == params
        and proof["template_sha256"] == contract.TEMPLATE_SHA
        and proof["tokenizer_sha256"] == TOKENIZER
        and proof["view_order"] == ["top", "side"]
        and proof["png_sha256"] == [digest(im) for im in images],
        "wrong payload, request or views",
    )
    check(
        proof["encoding_receipt"]
        == contract.digest({k: v for k, v in proof.items() if k != "encoding_receipt"}),
        "worker encoding receipt",
    )
    views = []
    for data in images:
        with Image.open(BytesIO(data)) as image:
            check(image.format == "PNG" and image.size == (1536, 1536), "view geometry")
            views.append(digest(image.convert("RGB").tobytes()))
    check(
        len(set(views)) == 2
        and messages[-1]["role"] == "user"
        and sum(m["type"] == "image" for m in messages[-1]["content"]) == 2
        and b"<|" not in _json([messages, tools]),
        "invalid media input",
    )
    template = verified_bytes(path / "chat_template.jinja", contract.TEMPLATE_SHA)
    tok = Tokenizer.from_buffer(verified_bytes(path / "tokenizer.json", TOKENIZER))
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = lambda value, **kw: json.dumps(
        value, ensure_ascii=False, **kw
    )
    # The HF generation tag annotates assistant masks and emits no characters.
    jinja = (
        template.decode()
        .replace("{%- generation -%}", "{%- if true -%}")
        .replace("{%- endgeneration -%}", "{%- endif -%}")
    )
    rendered = env.from_string(jinja).render(
        messages=messages, tools=tools or None, add_generation_prompt=True, **params
    )
    marker = "<|vision_start|>"
    check(
        rendered.count(marker) == 2 and payload.decode() not in rendered,
        "ambiguous slot",
    )
    left, _, right = rendered.partition(marker)

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    card = encode(payload.decode())
    check(
        proof.get("rendered") == [rendered, left + payload.decode() + marker + right],
        "rendered input mismatch",
    )
    prefix, suffix = encode(left), encode(marker + right)
    check(
        proof["card_ids"] == card
        and card
        and proof["byte_offset"] == len(left.encode())
        and proof["offset"] == len(prefix),
        "card tokens or boundary",
    )
    for name, extra in (("student", []), ("teacher", card)):
        text = rendered if not extra else left + payload.decode() + marker + right
        raw = encode(text)
        check(raw == prefix + extra + suffix, "boundary fusion")
        ids, spans, positions = _expand(raw, tok.token_to_id("<|image_pad|>"))
        expected = dict(
            ids=ids,
            positions=positions,
            spans=spans,
            views=views,
            merge=2,
            grid=[[1, 96, 96]] * 2,
            rendered_sha256=digest(text.encode()),
        )
        check(
            contract.digest(proof[name]) == contract.digest(expected),
            "wrong " + name + " encoding",
        )


def verify_binding(
    root: Path, index: int, sample: Sample, enc: Encoding, payload: bytes
) -> None:
    """Reject CPU-only reference positions in a real update, even if hashes match."""
    native, _ = verify_layout(root, index, sample, enc, payload)
    check(native, "native positions unavailable")


def verify_layout(
    root: Path, index: int, sample: Sample, enc: Encoding, payload: bytes
) -> tuple[bool, str]:
    """Check the shared layout. Report position provenance and exact tool-schema pin."""
    check(enc.worker_binding is not None, "missing independent binding")
    proof = _read_json(verified_bytes(root / f"{index}.binding", enc.worker_binding))
    request = _read_json(verified_bytes(root / f"{index}.request", sample.request))
    images = tuple(
        (root / f"{index}.{side}.png").read_bytes() for side in ("top", "side")
    )
    reconstruct(root / "q4_processor/tokenizer-compat", request, images, payload, proof)
    check(
        enc.offset == proof["offset"] and list(enc.card_ids) == proof["card_ids"],
        "card mismatch",
    )
    for name, prompt in (("student", sample.prompt), ("teacher", enc.prompt)):
        for k in ("ids", "positions", "spans", "views"):
            check(
                proof[name][k] == prompt.model_dump(mode="json")[k], "sample alignment"
            )
    return (
        proof["native_verified"] is True and proof["position_source"] == "native_q8",
        proof["tools_sha256"],
    )
