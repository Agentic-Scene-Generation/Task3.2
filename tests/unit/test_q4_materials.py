"""Exercise unsigned development inputs without inventing missing PI decisions."""

import json
import os
from pathlib import Path
import pytest
from scenesmith.scene_expert.bank_admission import verify_bank_bytes
from scenesmith.scene_expert.qwen4 import preview, use
from scenesmith.scene_expert.qwen4.contract import file_sha
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import digest


@pytest.mark.skipif(
    not os.getenv("Q4_HISTORY_ROOT"), reason="requires sealed development sources"
)
def test_unsigned(tmp_path):
    root = Path(os.getenv("SCENERSI_Q4_TEST_EVIDENCE", tmp_path)) / "development"
    plan = preview.prepare_development(
        Path(os.environ["Q4_HISTORY_ROOT"]), Path(os.environ["Q4_PROCESSOR_ROOT"]), root
    )
    policy = bound_json(root, plan["behavior_policy"], "behavior")
    assert policy["fast_sha256"] == digest(plan["memory_sha256"])
    verify_bank_bytes(root / "cold", plan["memory_sha256"])
    assert json.loads((root / "unsigned.json").read_bytes()) == plan
    assert not plan["approved"] and not plan["training_authorized"]
    assert (
        plan["allowed_consumers"] == ["engineering_audit"]
        and not (root / "PLAN.json").exists()
    )
    assert "use_review" not in plan and "service_acceptance" not in plan["q4_visit"]
    with pytest.raises(KeyError, match="cohort_manifest"):
        use.fields(plan)
    with (root / "status.json").open("x") as out:
        json.dump(
            dict(
                sha256=file_sha(root / "unsigned.json"),
                first_missing="cohort_manifest",
                admitted=False,
            ),
            out,
        )


@pytest.mark.skipif(not os.getenv("A_WORKER"), reason="requires offline reference")
def test_independent_encoding():
    from scenesmith.scene_expert.qwen4.candidates import compare_encoding
    from scenesmith.scene_expert.qwen4.contract import BUNDLE_SHA, ROOT
    from scenesmith.scene_expert.qwen4.encoding import TwoViewEncoder
    from scenesmith.scene_expert.prospective_sources import verified_bytes
    from tests.unit.test_q4_encoding import _row

    native = json.loads(
        verified_bytes(
            Path(os.environ["A_WORKER"]) / "native.json",
            "907c7682ab074a962ee0b7115d9d6dbbd7c039aa0781494ec7d49764524fbbd6",
        )
    )
    public = json.loads(
        verified_bytes(
            Path(os.environ["A_PI_ROOT"]) / "src/tmp/pi_public_3MusVZ1C/result.json",
            "8b8c780577aeca78b5a749b50e828cb87a871c90281da954043a8b61e9ecee21",
        )
    )
    encoder = TwoViewEncoder(
        Path(os.environ["Q4_PROCESSOR_ROOT"]) / "q4_processor/tokenizer-compat",
        ROOT,
        BUNDLE_SHA,
    )
    row = _row(0)
    row["tools"] = [public["move_schema"]]
    fn = dict(
        name="move_furniture_tool", arguments=json.dumps(public["ordered_move_args"])
    )
    row["assistant"] = dict(
        role="assistant",
        content=None,
        tool_calls=[dict(type="function", id="audit_move", function=fn)],
        reasoning_content="AUDIT",
    )
    ref = native["cases"]["move"]
    assert row["chat_template_kwargs"]["reasoning_effort"] == "off"
    with pytest.raises(ValueError, match="visible prompt"):
        compare_encoding(encoder, row, ref)
    assert native["settings"] == dict(reasoning_effort="low", preserve_thinking=True)
    row["chat_template_kwargs"] = native["settings"]
    measured = compare_encoding(encoder, row, ref)
    for key in ("labels", "prefix", "pixels"):
        with pytest.raises(ValueError, match="drift"):
            compare_encoding(encoder, row, dict(ref, **{key: None}))
    if folder := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        with (Path(folder) / "encoding.json").open("x") as out:
            json.dump(
                dict(
                    control_only=True, training_authorized=False, measurement=measured
                ),
                out,
                indent=2,
            )
