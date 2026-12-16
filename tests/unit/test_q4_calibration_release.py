"""B13358 release controls. No inference, deployment authority or real calls."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scenesmith.scene_expert.qwen4 import calibration, contract as q
from scenesmith.scene_expert.qwen4.service import first_fault
from scenesmith.scene_expert.qwen4.prefix_readback import read


def test_template_and_faults() -> None:
    tpl = Path(__file__).with_name("qwen4_effective.jinja").read_bytes()
    assert q.sha(tpl) == q.EFFECTIVE_SHA and q.sha(tpl + b"\n") == q.TEMPLATE_SHA
    assert (
        first_fault(b"loader: unknown pre-tokenizer type: 'qwen4'\nout of memory")
        == "unsupported_pre_tokenizer"
    )
    assert (
        first_fault(b'{"message":"Conflicting thinking settings secret"}')
        == "thinking_conflict"
    )
    assert first_fault(b"secret") == "unclassified"


def test_efforts() -> None:
    fields = q.profile()["role_kwargs"]
    assert (
        fields["none"]
        == fields["off"]
        == dict(reasoning_effort="off", preserve_thinking=True, enable_thinking=False)
    )
    for name in ["low", "high", "xhigh"]:
        assert fields[name] == dict(reasoning_effort=name, preserve_thinking=True)
    for role in q.TEAM + q.DIRECT:
        stages = (
            ["task_compiler"]
            if role == "task_compiler"
            else ["scene"] if role == "intent_compiler" else q.STAGES
        )
        for stage in stages:
            kwargs = fields[q.effort(stage, role)]
            body = dict(model=q.ALIAS, messages=[{}], chat_template_kwargs=kwargs)
            q.check_request(body, stage, role)
            if "enable_thinking" in kwargs:
                for v in [0, True, None, "false", "missing"]:
                    bad = dict(kwargs, enable_thinking=v)
                    if v == "missing":
                        bad.pop("enable_thinking")
                    with pytest.raises(ValueError):
                        q.check_request(
                            dict(body, chat_template_kwargs=bad), stage, role
                        )


def test_legacy_and_foreign_evidence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unapproved calibration"):
        calibration.verify(
            tmp_path,
            {"calibration_370_receipt": {"path": "anything", "sha256": "0" * 64}},
        )
    with pytest.raises(ValueError, match="unauthorized live"):
        read(
            tmp_path,
            "4c708432a5b935165271f0a57a388596e3a7ffe4a1090272e7fc14435c1c828e",
            live={},
        )


@pytest.mark.skipif(
    not os.getenv("Q8_CALIBRATION_PLAN"), reason="requires private calibration evidence"
)
def test_pinned_run() -> None:
    from scenesmith.scene_expert.qwen4.long_probe import admit_probe

    path = Path(os.environ["Q8_CALIBRATION_PLAN"])
    plan = json.loads(path.read_bytes())
    root = path.parents[1]
    history, raw = calibration.verify(root, plan)
    assert len(json.loads(history.split("\n", 1)[1])) == 7 and raw
    for key in (
        "runtime_sha256",
        "server_sha256",
        "effective_template_sha256",
        "template_sha256",
        "bundle_sha256",
    ):
        with pytest.raises(ValueError):
            calibration.verify(
                root, dict(plan, profile={**plan["profile"], key: "0" * 64})
            )
    with pytest.raises(ValueError, match="evidence drift"):
        calibration.verify(
            root,
            dict(
                plan,
                structured_history=dict(plan["structured_history"], sha256="0" * 64),
            ),
        )
    with pytest.raises(ValueError, match="fresh PI"):
        admit_probe(root, plan, q.file_sha(path), {}, {})
