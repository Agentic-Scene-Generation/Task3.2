"""No model calls. Real fixed vocabulary and prefix-only scoring."""

import os
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from scenesmith.scene_expert.slow_memory.opsd import schema as s, collect as c
from scenesmith.scene_expert.qwen4 import score_adapter as w
from tests.unit.test_opsd import change, setup

pytestmark = pytest.mark.skipif(
    not os.getenv("A_OPSD_FIXTURE"), reason="pinned Q4 tokenizer"
)


def processor():
    return Path(os.environ["Q4_PROCESSOR_ROOT"]) / "q4_processor/tokenizer-compat"


@lru_cache
def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(processor() / "tokenizer.json"))


def encode(text):
    return tuple(tokenizer().encode(text, add_special_tokens=False).ids)


def fragment(object_id="stool_01", x="0.2", y="1.2", yaw="0.0"):
    return (
        "</think>\n\n<tool_call>\n<function=move_furniture_tool>\n"
        + "".join(
            f"<parameter={k}>\n{v}\n</parameter>\n"
            for k, v in [("object_id", object_id), ("x", x), ("y", y), ("yaw", yaw)]
        )
        + "</function>\n</tool_call>"
    )


def test_prefix_coverage(tmp_path):
    _, a, _, _ = setup(tmp_path)
    ids = encode(fragment())
    visible = ["stool_01", "stool_02"]
    context = w.ActionContext.from_tokenizer(processor(), visible, 1, 1)
    obs = s.Observation(
        visible_ids=tuple(visible), observed_version=1, current_version=1
    )
    steps = c.gate_steps(a.prompt.pin, ids, obs, processor())
    valid = change(
        a, steps=steps, generated=ids, mask=c.select(steps, True), observation=obs
    )
    c.check_native_mask(valid, processor())
    z = np.random.default_rng(42).normal(size=s.V).astype("<f4")
    u = np.random.default_rng(41).normal(size=(s.V, w.RANK)).astype("<f4")
    report = []
    for field, value, expected in (
        ("x", "0.8", 37),
        ("y", "1.7", 50),
        ("yaw", "0.7", 64),
        ("object_id", "stool_02", 24),
        ("x", "1.2", 35),
        ("x", "-0.2", 35),
    ):
        other = encode(fragment(**{field: value}))
        j = next(i for i, (x, y) in enumerate(zip(ids, other)) if x != y)
        assert (
            j == expected
            and ids[:j] == other[:j]
            and steps[j].field == field
            and j in valid.mask
        )
        allowed = steps[j].legal
        assert {ids[j], other[j]} <= set(allowed)
        out = w.raw_hook(z, u, "furniture/designer", ids[:j], context)
        assert set(np.flatnonzero(out != z)) == set(allowed)
        delta = (out[ids[j]] - z[ids[j]]) - (out[other[j]] - z[other[j]])
        assert abs(delta) > 1e-6
        report.append(
            dict(
                field=field,
                alternative=value,
                j=j,
                legal=len(allowed),
                margin_delta=float(delta),
            )
        )
    for bad in (
        change(valid, observation=change(obs, current_version=2)),
        change(valid, observation_current=False),
        change(valid, mask=valid.mask[:-1]),
        change(
            valid, steps=(*steps[:37], change(steps[37], legal=(ids[37],)), *steps[38:])
        ),
    ):
        with pytest.raises(ValueError):
            c.check_native_mask(bad, processor())
    for prefix in (
        ids,
        ids + ids[:37],
        encode("<think>0.1"),
        ids[:1],
        ids[:18],
        encode(fragment(object_id="hidden"))[:-10],
    ):
        assert w.action_gate(prefix, context) == (None, ())
        assert np.array_equal(
            w.raw_hook(z, u, "furniture/designer", prefix, context), z
        )
    assert np.array_equal(w.raw_hook(z, u, "furniture/critic", ids[:37], context), z)
    if target := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(target) / "coverage.json").write_text(json.dumps(report))


def test_reencode_worker(tmp_path):
    from io import BytesIO
    from PIL import Image
    from scenesmith.scene_expert.slow_memory.opsd import reencode as re, teacher as t
    from scenesmith.scene_expert.qwen4 import contract
    from scenesmith.scene_expert.prospective_sources import verified_bytes

    raw = verified_bytes(
        Path(os.environ["A_WORKER_PROOF"]),
        "74ad5012dfaa66feb75c2db88caafbe2748516d41e6e6a2426e3c5b183512955",
    )
    proof = json.loads(raw)["binding"]
    plan, a, enc, _ = setup(tmp_path)
    card = change(
        s.read(tmp_path / "card.json", plan.card, t.Card),
        procedure="observe_first",
        boundary="unknown_direction",
    )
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
    request = dict(
        messages=messages,
        tools=[],
        chat_template_kwargs=dict(reasoning_effort="low", preserve_thinking=True),
    )

    def png(color):
        buf = BytesIO()
        Image.new("RGB", (1536, 1536), color).save(buf, format="PNG")
        return buf.getvalue()

    images = (png("green"), png("blue"))

    def check(data):
        re.reconstruct(processor(), request, images, card.visible(), data)

    check(proof)
    for key, value in (
        ("rendered", proof["rendered"][::-1]),
        ("processor_bundle_sha256", "0" * 64),
    ):
        data = {**proof, key: value}
        data["encoding_receipt"] = contract.digest(
            {k: v for k, v in data.items() if k != "encoding_receipt"}
        )
        with pytest.raises(ValueError):
            check(data)
    wrong = json.loads(raw)["binding"]
    wrong["card_ids"][1] += 1
    wrong["teacher"]["ids"][wrong["offset"] + 1] += 1
    with pytest.raises(ValueError, match="receipt"):
        check(wrong)
    wrong["encoding_receipt"] = contract.digest(
        {k: v for k, v in wrong.items() if k != "encoding_receipt"}
    )
    with pytest.raises(ValueError, match="card tokens"):
        check(wrong)
    with pytest.raises(ValueError):
        re.reconstruct(processor(), request, images[::-1], card.visible(), proof)
    with pytest.raises(ValueError):
        re.reconstruct(
            processor(), request, images, change(card, relation="near").visible(), proof
        )
    if out := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(out) / "binding.json").write_text(
            json.dumps(
                dict(
                    worker=s.digest(raw),
                    offset=proof["offset"],
                    card=len(proof["card_ids"]),
                    native=proof["native_verified"],
                    student=len(proof["student"]["ids"]),
                    teacher=len(proof["teacher"]["ids"]),
                )
            )
        )
