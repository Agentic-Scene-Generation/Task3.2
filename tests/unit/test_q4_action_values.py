"""Positive and negative controls using the exact Q8 tokenizer and rendered template."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scenesmith.scene_expert.qwen4 import score_adapter as sa


def test_numeric_and_visible_branches() -> None:
    from dataclasses import replace

    ctx = sa.ActionContext(((267, 1687, 62, 15, 16), (267, 1687, 62, 15, 17)), 3, 3)
    verb = (248069, 271) + sa.CHOICE
    head = verb + (3288, 736, 23802, 22076, 29, 198)
    tags = {k: t for t, k in sa.FIELDS.items()}
    obj = head + tags["object_id"]
    p = obj + (267, 1687, 62, 15)
    assert sa.action_gate(p, ctx) == ("object_id", (16, 17))
    close = (198, 510, 15704, 29, 198)
    x = p + (16,) + close + tags["x"]
    assert sa.action_gate(x + (12, 15, 13), ctx) == ("x", tuple(range(15, 25)))
    for invalid in [
        None,
        replace(ctx, role="furniture/critic"),
        replace(ctx, current_version=4),
        replace(ctx, visible=()),
        replace(ctx, observed_version=True),
    ]:
        assert sa.action_gate(x, invalid) == (None, ())
    for invalid in [
        p + (18,) + close + tags["x"],
        p + (16,),
        obj[:-1],
        head,
        x + (12, 12),
        x + (15, 15),
        x + (13,),
        x + (15, 13, 13),
        x + (15, 198),
        x + (15,) + close + tags["x"],
        (-1,) + verb,
        (sa.V,) + verb,
        verb + verb,
        (248068,) + sa.CHOICE,
        (248069, 248068) + sa.CHOICE,
        (248069, 198, 27, 248058) + sa.CHOICE[1:],
        x + (15, 248059) + verb,
    ]:
        assert sa.action_gate(invalid, ctx) == (None, ())
    assert sa.action_gate(x + (15,), ctx) == ("x", (13,))


@pytest.mark.skipif(not os.getenv("WORKER_TOKENIZER"), reason="frozen Q8 processor")
def test_real_tokenizer_and_binding() -> None:
    from tokenizers import Tokenizer
    from scenesmith.scene_expert.qwen4.teacher_binding import bind
    from io import BytesIO
    from PIL import Image

    root = Path(os.environ["WORKER_TOKENIZER"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ctx = sa.ActionContext.from_tokenizer(root, ["stool_01", "stool_02"], 7, 7)

    def tokens(
        x: str = "0.2", y: str = "1.2", yaw: str = "0.0", object_id: str = "stool_01"
    ) -> tuple:
        seq = "</think>\n\n<tool_call>\n<function=move_furniture_tool>\n"
        for k, v in (("object_id", object_id), ("x", x), ("y", y), ("yaw", yaw)):
            seq += f"<parameter={k}>\n{v}\n</parameter>\n"
        return tuple(
            tok.encode(seq + "</function>\n</tool_call>", add_special_tokens=False).ids
        )

    baseline = tokens()
    z = np.random.default_rng(12).standard_normal(sa.V).astype("<f4")
    u = np.zeros((sa.V, 8), dtype="<f4")
    v = sa.project(z)
    report = []
    for key, value, index in [
        ("x", "0.8", 37),
        ("y", "1.7", 50),
        ("yaw", "0.7", 64),
        ("object_id", "stool_02", 24),
        ("x", "1.2", 35),
        ("x", "-0.2", 35),
    ]:
        other = tokens(**{key: value})
        j = next(i for i, (a, b) in enumerate(zip(baseline, other)) if a != b)
        prefix = baseline[:j]
        field, allowed = sa.action_gate(prefix, ctx)
        assert j == index and field == key and {baseline[j], other[j]} <= set(allowed)
        u[:] = 0
        u[[other[j], 248059]] = v / (v @ v)
        out = sa.raw_hook(z, u, "furniture/designer", prefix, ctx)
        assert np.flatnonzero(z != out).tolist() == [other[j]]
        report.append(
            dict(
                field=key,
                index=j,
                target=value,
                delta=float(out[other[j]] - z[other[j]]),
            )
        )
    for i, token in enumerate(baseline):
        field, allowed = sa.action_gate(baseline[:i], ctx)
        if token == 198:
            assert token not in allowed
        if i in (24, 35, 36, 37, 48, 49, 50, 62, 63, 64):
            assert field and token in allowed
    assert sa.action_gate(tokens(object_id="stool_99")[:35], ctx) == (None, ())
    assert sa.action_gate(baseline + baseline[:35], ctx) == (None, ())
    with pytest.raises(ValueError):
        sa.ActionContext.from_tokenizer(root, ["a\n</parameter>"], 7, 7)

    def png(color: str) -> bytes:
        buf = BytesIO()
        Image.new("RGB", (1536, 1536), color).save(buf, format="PNG")
        return buf.getvalue()

    messages = [
        dict(
            role="user",
            content=[
                dict(type="text", text="Compare visible objects.\n"),
                dict(type="image"),
                dict(type="image"),
            ],
        )
    ]
    payload = b'{"condition":"anchor_visible","relation":"access","procedure":"observe_first","boundary":"unknown_direction","reobserve":true}'
    images = (png("green"), png("blue"))
    result = bind(root, messages, [], images, payload)
    assert (
        result["card_ids"] == tok.encode(payload.decode(), add_special_tokens=False).ids
    )
    assert [b - a for a, b in result["student"]["spans"]] == [2304, 2304]
    assert result["native_verified"] is False
    for bad in (
        payload.replace(b"true", b"false"),
        payload[:-1] + b',"hint":"secret"}',
    ):
        with pytest.raises(ValueError):
            bind(root, messages, [], images, bad)
    with pytest.raises(ValueError, match="invalid views"):
        bind(root, messages, [], (images[0],) * 2, payload)
    fused = json.loads(json.dumps(messages))
    fused[0]["content"][0]["text"] = "Compare visible objects. "
    with pytest.raises(ValueError, match="boundary fusion"):
        bind(root, fused, [], images, payload)
    if dest := os.environ.get("WORKER_ENCODING"):
        with Path(dest).open("x") as f:
            json.dump(dict(binding=result, coverage=report), f)
