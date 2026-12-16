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


@pytest.mark.skipif(
    not os.getenv("A_OPSD_FIXTURE"), reason="requires isolated paired rehearsal"
)
def test_paired_replay():
    """Pin three originals independently. Reject either arm drifting, even if rehashed."""
    from scenesmith.scene_expert.prospective_sources import verified_bytes

    root = Path(os.environ["A_PROBE_ROOT"])
    b = (
        root
        / "tmp/local_only/b_prefix_1216_1247/src/outputs/scenersi/b_prefix_1216_1247/review"
    )
    cfg = json.loads(
        verified_bytes(
            b / "config.json",
            "fb9ec6f6184027cad856101cc94b22ce51651d2d488ac605b584d3d83ca7b51d",
        )
    )
    assert cfg["synthetic"] is True
    prices = d.Prices(
        currency="test",
        units_per_currency=100,
        block=10,
        input_price=2,
        cached_price=3,
        output_price=4,
        extras=1,
        all_charges_covered=True,
    )
    pins = d.DecisionPins(
        export="9a8842fcac91a6dc3602c600f3cec55f1c59b0257f58ab69820e4a2b047ac938",
        campaign=cfg["campaign_sha256"],
        prices=prices,
        worker="b4e73e1001dc417b1c81b60e48d6cc87bfab957cd32f59450ae930355c8e3150",
    )
    raw = verified_bytes(b / "decision_audit.json", pins.export)
    worker = verified_bytes(
        root / "tmp/local_only/w_check_1216_1243/worker_replay.json", pins.worker
    )
    result = d.inspect_decision(raw, pins, worker)
    assert result == d.inspect_decision(raw, pins, worker)
    assert result["status"] == "audited" and result["terminal"] is None
    assert result["cost_units"] == {"M": 4, "P": 4} and result["synthetic"]
    assert result["imported"] == result["training_rows"] == 0
    with pytest.raises(ValueError):
        d.inspect_decision(raw, pins)
    for arm in ("M", "P"):
        for key, value in (("pre_sha256", "1" * 64), ("replay", "unknown")):
            bad = json.loads(worker)
            bad["arms"][arm][key] = value
            data = json.dumps(bad).encode()
            with pytest.raises(ValueError):
                d.inspect_decision(
                    raw, pins.model_copy(update={"worker": d.digest(data)}), data
                )
    if out := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(out) / "paired.json").write_text(
            json.dumps(dict(result, worker=pins.worker))
        )
