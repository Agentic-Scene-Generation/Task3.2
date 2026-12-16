"""Start with B's production exporter. Only anonymous synthetic structure."""

import json
import os
from pathlib import Path

import pytest

from scenesmith.scene_expert.slow_memory.opsd import decision as d


def test_exporter_to_readonly_receiver():
    b = pytest.importorskip("scenesmith.scene_expert.astra.decision_audit")
    result = b.synthetic_audit()

    def wire(x):
        return json.dumps(x, ensure_ascii=False).encode()

    path = os.getenv("A_B_SYNTHETIC")
    raw = Path(path).read_bytes() if path else wire(result)
    assert json.loads(raw) == result
    prices = d.Prices(
        currency="test",
        units_per_currency=100,
        block=10,
        input_price=2,
        cached_price=1,
        output_price=4,
        extras=0,
        all_charges_covered=True,
    )

    def read(data):
        pins = d.DecisionPins(
            export=d.digest(data), campaign=result["campaign_sha256"], prices=prices
        )
        return d.inspect_decision(data, pins)

    first = read(raw)
    assert first == read(raw) and first["imported"] == first["training_rows"] == 0
    assert first["terminal"] is None and first["status"] == "structure_only"
    for mutate in (
        lambda x: x["arms"]["P"].update(pre_sha256="1" * 64),
        lambda x: x["arms"]["P"].update(baseline_sha256="2" * 64),
        lambda x: x["arms"].pop("P"),
        lambda x: x.update(training=True),
        lambda x: x.update(purpose="training"),
        lambda x: x["arms"]["M"].update(terminal="0" * 64),
        lambda x: x["arms"]["P"].update(cost_units=0),
        lambda x: x["arms"]["P"].update(job_id="real"),
    ):
        bad = json.loads(raw)
        mutate(bad)
        with pytest.raises(ValueError):
            read(wire(bad))
    if report := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(report) / "decision.json").write_text(json.dumps(first))
