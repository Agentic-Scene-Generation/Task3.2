"""Sealed two-turn SDK fixture. CPU encoding only, no model or new request."""

import base64
import copy
import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from scenesmith.scene_expert.choice_fork import embedded_images
from scenesmith.scene_expert.qwen4.contract import BUNDLE_SHA, ROOT
from scenesmith.scene_expert.qwen4.encoding import TwoViewEncoder
from scripts.train_sceneexpert_dpo import _load_processor
from scripts.train_sceneexpert_repair_sft import encode_response

WIRE = [
    (
        "edb347916322b722636fd21821dfed264f7df050cacda1a594fc439cf5eea9eb",
        "e8389252bab956605b3f8c2e18e74a2ed3c7ab6fbe3bbee0b97d6a7daf50999f",
    ),
    (
        "701e468fb88b140bdb9bb5fde68437d76d00e3108f2db2e11b8c08de538482ef",
        "dc6f4458223a499929f6444f2ccabb2649c852c8020cfaa758b1886cd58c783d",
    ),
]


def _images(messages):
    return [item for _, _, item in embedded_images(messages)]


def _row(i):
    p = Path(os.environ["PI_INPUT"]) / "private_wire"
    r = json.loads((p / "worker_inventory.json").read_bytes())["index"][i]
    assert r["ordinal"] == i and Path(r["request_id"]).name == r["request_id"]

    def load(kind, expected):
        raw = (p / "q8_private" / (r["request_id"] + "." + kind + ".bin")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r[kind + "_sha256"] == expected
        return json.loads(raw)

    req = load("request", WIRE[i][0])
    reply = load("response", WIRE[i][1])["choices"][0]["message"]
    return dict(
        prompt=req["messages"],
        assistant=reply,
        tools=req["tools"],
        chat_template_kwargs=req["chat_template_kwargs"],
        images=_images(req["messages"]),
    )


def _fingerprint(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def _measure(processor, row, native=None):
    import torch

    z = encode_response(processor, row)
    ids, labels, grid = z["input_ids"][0], z["labels"][0], z["image_grid_thw"]
    mask = (labels != -100).nonzero().flatten()
    start, end = int(mask[0]), int(mask[-1])
    assert start > 0 and len(mask) == end - start + 1
    assert torch.equal(ids[mask], labels[mask])
    assert end == len(ids) - 2 and ids[end] == processor.tokenizer.eos_token_id
    if native is not None:
        assert native["complete"]["expanded"] == ids.tolist()
        assert native["prompt"]["expanded"] == ids[:start].tolist()
    pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert (labels[ids == pad] == -100).all()
    patches = grid.prod(-1).tolist()
    slots = [n // processor.image_processor.merge_size**2 for n in patches]
    assert [
        int(n)
        for v, n in zip(*torch.unique_consecutive(ids, return_counts=True))
        if v == pad
    ] == slots
    assert (
        z["pixel_values"].dtype == torch.float32
        and torch.isfinite(z["pixel_values"]).all()
    )
    positions = (ids == pad).nonzero().flatten().split(slots)
    raw = json.dumps(
        row["assistant"], ensure_ascii=False, separators=(",", ":")
    ).encode()
    return dict(
        grid=grid.tolist(),
        pads=slots,
        ranges=[[int(v[0]), int(v[-1]) + 1] for v in positions],
        pixel_shape=list(z["pixel_values"].shape),
        attention=_fingerprint(z["attention_mask"]),
        prefix_ids=_fingerprint(ids[:start]),
        reply_ids=_fingerprint(ids[mask]),
        raw_assistant_sha=hashlib.sha256(raw).hexdigest(),
        masked_image_and_prompt=True,
        pixels=[_fingerprint(p) for p in z["pixel_values"].split(patches)],
        labels=_fingerprint(labels),
        ids=_fingerprint(ids),
        tokens=len(ids),
        prefix=start,
        supervision=len(mask),
        answer_end=end,
        answer=processor.tokenizer.decode(labels[mask], skip_special_tokens=False),
    )


def test_reject_tokenizer():
    with pytest.raises(ValueError, match="multimodal processor required"):
        encode_response(object(), {})


@pytest.fixture(scope="module")
def encoder():
    if not os.getenv("PI_INPUT") or not os.getenv("Q4_PROCESSOR_ROOT"):
        pytest.skip("requires the sealed Worker and PI fixtures")
    path = Path(os.environ["Q4_PROCESSOR_ROOT"]) / "q4_processor/tokenizer-compat"
    with pytest.raises(ValueError, match="inference bundle"):
        TwoViewEncoder(path, ROOT, "0" * 64)
    with pytest.raises(ValueError, match="text-only"):
        _load_processor(
            {"model": {"multimodal": True, "trust_remote_code": False}}, str(path)
        )
    return TwoViewEncoder(path, ROOT, BUNDLE_SHA)


def test_two_view(encoder):
    from PIL import Image

    row = _row(0)
    native = Path(os.environ["Q4_NATIVE_ROOT"])
    assert (native / "direct.exit").read_text().strip() == "0"
    lock = hashlib.sha256((native / "lock.json").read_bytes()).hexdigest()
    assert lock == "196295774349b6e2b0af3fe70d57ec944b1eef3e622f7e571111c14a2d86e9c6"
    pins = [
        "eb3baae210f3892b7c45cd011ab556a6b75da982d421dd2ad95e7575eb75faa5",
        "90fa6b382b1ec5645554715ac221e022fc03bbc0c954e873a2450281058f2a10",
    ]
    vectors = []
    for i, expected in enumerate(pins):
        raw = (native / "private_vectors" / f"turn{i}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        vectors.append(json.loads(raw))
    first = _measure(encoder, row, vectors[0])
    assert (
        first["ids"]
        == "224a0b192425d97fccdf88e94e1d7f0d1afb7623c524d57edd0d34bec5788caf"
    )
    assert (
        first["labels"]
        == "75563e804f5aa668cb1ec11eaacde1396f33560d5122722944e350a9877ee79f"
    )
    assert first["pixels"] == [
        "e13af8fb779e04ed88184ff149cba75d4fa31bada1468aa0366b27414a2f16d1",
        "b56a3fc94bc544b1539d80cabd818ede3b47bdd40a28148489de4750fecec37e",
    ]
    assert first["answer"] == (
        "<tool_call>\n<function=verify_views>\n<parameter=top>\n0\n</parameter>\n"
        "<parameter=side>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    second = _row(1)
    assert second["prompt"][-1]["role"] == "tool"
    assert second["prompt"][-2]["tool_calls"] == row["assistant"]["tool_calls"]
    after = _measure(encoder, second, vectors[1])
    assert (
        after["answer"] == "Review clearance.<|im_end|>"
        and after["pixels"] == first["pixels"]
    )
    rev = copy.deepcopy(row)
    blocks = rev["prompt"][-1]["content"]
    blocks[1], blocks[2] = blocks[2], blocks[1]
    with pytest.raises(ValueError, match="ordered views"):
        encode_response(encoder, rev)
    rev["images"] = _images(rev["prompt"])
    reverse = _measure(encoder, rev)
    assert reverse == dict(first, pixels=first["pixels"][::-1])
    blocks.pop()
    rev["images"] = _images(rev["prompt"])
    with pytest.raises(ValueError, match="ordered views"):
        encode_response(encoder, rev)
    with pytest.raises(ValueError, match="truncate"):
        encode_response(encoder, row, max_length=first["tokens"] - 1)
    raw = (native / "reference.json").read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    assert pin == "9a7f6dd2b9452d9b38680a48cbc860c7acbc46dee701dcee689a93e5243ddf91"
    assert (native / "reference.exit").read_text().strip() == "0"
    expected = json.loads(raw)
    assert expected["wire"] == [
        dict(ordinal=i, request_sha256=r, response_sha256=s)
        for i, (r, s) in enumerate(WIRE)
    ]
    actual = []
    for i, (call, original) in enumerate([(row, first), (second, after)]):
        table = {"original": original}
        for key in ("swapped", "asymmetric", "asymmetric_swapped"):
            variant = copy.deepcopy(call)
            blocks = variant["prompt"][8]["content"]
            if key.startswith("asymmetric"):
                buf = io.BytesIO()
                Image.new("RGB", (512, 320), (42, 31, 17)).save(buf, format="PNG")
                blocks[2]["image_url"] = {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(buf.getvalue()).decode()
                }
            if key.endswith("swapped"):
                blocks[1], blocks[2] = blocks[2], blocks[1]
            variant["images"] = _images(variant["prompt"])
            table[key] = (
                reverse if not i and key == "swapped" else _measure(encoder, variant)
            )
        for key, value in table.items():
            value["reply_sha"] = hashlib.sha256(
                value.pop("answer").encode()
            ).hexdigest()
            assert value == expected["turns"][i][key], (
                i,
                key,
                [k for k in value if value[k] != expected["turns"][i][key].get(k)],
            )
        actual.append(table)
    if out := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        report = dict(
            binding=encoder.binding,
            wire=WIRE,
            compared=actual,
            reference_sha256=pin,
            lock_sha256=lock,
            native_ids=pins,
            tolerance=0,
            trained=False,
        )
        (Path(out) / "two_view.json").write_text(json.dumps(report, ensure_ascii=False))


def test_audit_cli(encoder, tmp_path, monkeypatch, capsys):
    """Exercise the real entry with one synthetic CPU-only row, never an export job."""
    import sys
    from scenesmith.scene_expert.slow_memory.reply_export import SCHEMA
    from scripts.train_sceneexpert_repair_sft import main

    path = tmp_path / "fixture_only.json"
    # Keep private input bytes in memory throughout the CLI check.
    binding = encoder.binding
    data = dict(
        schema=SCHEMA,
        base_sha256=BUNDLE_SHA,
        processor_sha256=binding["processor_sha256"],
        replies=[dict(family="simulation_only", parent_sha256="a" * 64, call=_row(1))],
    )
    raw = json.dumps(data).encode()
    read_bytes = Path.read_bytes
    monkeypatch.setattr(
        Path, "read_bytes", lambda p: raw if p == path else read_bytes(p)
    )
    argv = [
        "audit",
        "--export",
        str(path),
        "--export-sha256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
        "--processor-sha256",
        data["processor_sha256"],
        "--processor-path",
        binding["processor_path"],
    ]
    for extra in (
        [],
        ["--train"],
        ["--served-gguf", str(ROOT), "--trainable-base", str(ROOT)],
    ):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit) as err:
            main()
        assert err.value.code == 2
    monkeypatch.setattr(sys, "argv", argv + ["--served-gguf", str(ROOT)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["trained"] is False and result["binding"] == binding
    assert result["supervised_tokens"] == [_measure(encoder, _row(1))["supervision"]]
