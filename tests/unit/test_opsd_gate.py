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
    reference = z.tobytes()
    zero = np.zeros_like(u)
    for prefix in (ids[:37], ids[:24], ids[:1]):
        assert (
            w.raw_hook(z, zero, "furniture/designer", prefix, context).tobytes()
            == reference
        )
        assert (
            w.raw_hook(z, u, "furniture/critic", prefix, context).tobytes() == reference
        )
        w.raw_hook(z, u, "furniture/designer", prefix, context)
        assert (
            w.raw_hook(z, None, "furniture/designer", prefix, context).tobytes()
            == reference
        )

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
    _readout_control(tmp_path, plan, a, enc, card, proof, request, images)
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


def _readout_control(tmp_path, plan, a, enc, card, proof, request, images):
    """CPU positions from the independent encoding, fabricated scores, no model."""
    from scenesmith.scene_expert.slow_memory.opsd import (
        readout as r,
        teacher as t,
        reencode as re,
    )

    root = tmp_path / "readout"
    root.mkdir()
    (root / "q4_processor").symlink_to(processor().parent, target_is_directory=True)

    def emit(name, data):
        (root / name).write_bytes(data)
        return s.digest(data)

    for side, image in zip(("top", "side"), images, strict=True):
        emit(f"0.{side}.png", image)
    policy = change(plan.policy, tools=proof["tools_sha256"])
    cal = change(
        s.read(tmp_path / "calibration.json", plan.calibration, t.Calibration),
        policy=policy.pin,
        card=card.pin,
    )
    plan = change(plan, policy=policy, card=card.pin, calibration=cal.pin)
    emit("calibration.json", cal.wire())
    emit("plan.json", plan.wire())
    emit("card.json", card.wire())

    def layout(role):
        data = proof[role]
        return change(
            a.prompt,
            **{
                k: tuple(
                    tuple(row) if isinstance(row, list) else row for row in data[k]
                )
                for k in ("ids", "positions", "spans", "views")
            },
        )

    x = encode(fragment())
    y = encode(fragment(x="0.8"))
    obs = s.Observation(
        visible_ids=("stool_01", "stool_02"), observed_version=1, current_version=1
    )
    p = layout("student")
    steps = c.gate_steps(p.pin, x, obs, processor())
    sample = change(
        a,
        policy=policy.pin,
        plan=plan.pin,
        prompt=p,
        observation=obs,
        request=emit("0.request", json.dumps(request).encode()),
        generated=x,
        steps=steps,
        mask=c.select(steps, True),
    )
    emit("0.student", sample.wire())
    enc = change(
        enc,
        policy=policy.pin,
        card=card.pin,
        sample=sample.pin,
        offset=proof["offset"],
        card_ids=tuple(proof["card_ids"]),
        payload_sha256=s.digest(card.visible()),
        prompt=layout("teacher"),
        worker_binding=emit("0.binding", json.dumps(proof).encode()),
    )
    enc = change(enc, encoding_receipt=enc.commitment(p))
    emit("0.teacher", enc.wire())
    with pytest.raises(ValueError, match="native positions unavailable"):
        re.verify_binding(root, 0, sample, enc, card.visible())
    j = 37
    assert x[:j] == y[:j] and x[j] != y[j] and {x[j], y[j]} <= set(steps[j].legal)

    def trace(role, ids):
        teacher = role == "teacher"
        prompt = enc.prompt if teacher else p
        row = r.Readback.Score(
            j=j,
            row=len(prompt.ids) + j - 1,
            effective_prefix=list(c.prefixes(prompt, ids))[j],
            generated_prefix=w.digest(list(ids[:j])),
            logp=((x[j], -0.3), (y[j], -1.5)),
        )
        rows = (row,)
        if not teacher:
            # Cover the full student denominator, including singleton legal sets.
            rows = tuple(
                (
                    row
                    if i == j
                    else r.Readback.Score(
                        j=i,
                        row=len(prompt.ids) + i - 1,
                        effective_prefix=steps[i].prefix,
                        generated_prefix=w.digest(list(ids[:i])),
                        logp=((ids[i], -0.2),),
                    )
                )
                for i in sample.mask
            )
        return r.Readback(
            role=role,
            attempt=role,
            sample=sample.pin,
            policy=sample.policy,
            prompt=prompt.pin,
            tools=policy.tools,
            observation=obs.pin,
            encoding=enc.pin if teacher else None,
            generated=ids,
            domain=w.LOCAL,
            scores=rows,
        )

    student = trace("student", x)
    repeat = trace("repeat", x)
    teacher = trace("teacher", y)

    def check(q, control=repeat):
        pins = r.Pins(
            plan=plan.pin,
            sample=sample.pin,
            encoding=enc.pin,
            **{
                t.role: emit(f"0.{t.role}.scores", t.wire())
                for t in (student, control, q)
            },
        )
        return r.inspect_readout(root, 0, pins)

    report = check(teacher)
    summary = report["teacher"]
    assert (
        report["zero_signal"]
        and report["repeat_checked"] == len(sample.mask)
        and report["repeat"]["score_rows"][0]["conditional_kl"] == 0
    )
    assert (
        report["offline"]
        and not report["training_authorized"]
        and report["execution_evidence"] is None
    )
    assert (
        summary["first_difference"] == j
        and summary["field"] == "x"
        and summary["generation"] == "legal_split"
    )
    assert summary["covered"] == 1 and summary["uncovered"] == len(sample.mask) - 1 > 0
    assert (
        not summary["score_rows"][0]["full_normalizer"]
        and summary["changed_common_top"] == 0
    )
    row = teacher.scores[0]
    flipped = change(row, logp=((x[j], -1.5), (y[j], -0.3)))
    same = check(change(teacher, scores=(flipped,), generated=x))["teacher"]
    assert (
        same["generation"] == "same"
        and same["changed_common_top"] == 1
        and same["score_rows"][0]["conditional_kl"] > 0
    )
    assert not check(teacher, change(repeat, scores=()))["zero_signal"]
    drift = change(repeat.scores[0], logp=((x[sample.mask[0]], -0.21),))
    assert not check(teacher, change(repeat, scores=(drift, *repeat.scores[1:])))[
        "zero_signal"
    ]
    for bad in (
        change(teacher, tools="0" * 64),
        change(teacher, observation="0" * 64),
        change(teacher, domain=w.RAW),
        change(teacher, attempt=student.attempt),
        change(teacher, scores=(change(row, row=row.row - 1),)),
        change(
            teacher,
            scores=(change(row, effective_prefix=steps[j].prefix),),
        ),
        change(teacher, scores=(change(row, generated_prefix="0" * 64),)),
        change(teacher, scores=(change(row, logp=(row.logp[1],) * 2),)),
    ):
        with pytest.raises(ValueError):
            check(bad)
    for alt, kind in (
        (y[:j], "unequal_length"),
        ((0,) + y[1:], "outside_gate"),
        (x[:j] + (248059,), "outside_gate"),
    ):
        stopped = check(change(teacher, generated=alt, scores=()))["teacher"]
        assert stopped["generation"] == kind and stopped["covered"] == 0
    if out := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(out) / "readout.json").write_text(
            json.dumps(
                dict(
                    synthetic=True,
                    zero_reference=True,
                    split_without_top_change=report,
                    top_change_without_split=same,
                )
            )
        )
