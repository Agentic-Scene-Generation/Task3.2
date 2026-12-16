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
    assert result["both_replayed"] and result["same_post"] is True
    assert all(row["status"] == "replay_verified" for row in result["arms"].values())
    assert result["physical_difference"] is None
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


def _fixture(raw, statuses):
    """Test-only envelope in RAM. No Worker attestation is issued here."""
    from scenesmith.scene_expert.qwen4.prefix_readback import FIELDS

    arms = json.loads(raw)["arms"]
    return dict(
        schema_version="scenersi.worker.decision_replay.v1",
        audit_sha256=d.digest(raw),
        synthetic=True,
        training=False,
        arms={
            a: dict({k: arms[a][k] for k in FIELDS}, replay=statuses[a]) for a in "MP"
        },
    )


def _read_fixture(raw, pins, proof):
    data = json.dumps(proof, sort_keys=True).encode()
    return d.inspect_decision(
        raw, pins.model_copy(update={"worker": d.digest(data)}), data
    )


@pytest.mark.parametrize("executed", ["", "M", "P", "MP"])
def test_execution_matrix(executed):
    """Exercise both orders without running tools, recovering scenes or writing receipts."""
    b = pytest.importorskip("scenesmith.scene_expert.astra.decision_audit")
    pair = b.synthetic_audit()
    for a in executed:
        arm = pair["arms"][a]
        arm["calls"][0]["tool"] = "move_furniture_tool"
        arm.update(
            executed=True,
            post_sha256=d.digest(a.encode()),
            receipt_sha256="e" * 64,
            missing_reason="decision_only",
        )
    raw = json.dumps(pair).encode()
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
    pins = d.DecisionPins(
        export=d.digest(raw), campaign=pair["campaign_sha256"], prices=prices
    )
    structure = d.inspect_decision(raw, pins)
    assert structure["same_post"] is None and all(
        a["post_sha256"] is None for a in structure["arms"].values()
    )
    statuses = {a: "verified" if a in executed else "unknown" for a in "MP"}
    result = _read_fixture(raw, pins, _fixture(raw, statuses))
    assert result["same_post"] is (False if executed == "MP" else None)
    assert (
        result["physical_difference"] is None
        and result["training_rows"] == result["imported"] == 0
    )
    for a, row in result["arms"].items():
        assert row["status"] == (
            "replay_verified" if a in executed else "selection_only"
        )
        assert row["physical_effect"] is None
        assert (
            (row["post_sha256"] is not None)
            == (row["receipt_sha256"] is not None)
            == (a in executed)
        )
        for key, val in (
            ("replay", "unknown" if a in executed else "verified"),
            ("executed", int(a in executed)),
            ("response_sha256", "0" * 64),
            ("receipt_sha256", "2" * 64),
        ):
            fake = _fixture(raw, statuses)
            fake["arms"][a][key] = val
            with pytest.raises(ValueError):
                _read_fixture(raw, pins, fake)


@pytest.mark.skipif(
    not os.getenv("A_OPSD_FIXTURE"), reason="private offline PI control"
)
def test_no_dispatch_original():
    """Compare PI's two independently pinned process observations to the final export."""
    from scenesmith.scene_expert.prospective_sources import verified_bytes

    local = Path(os.environ["A_PROBE_ROOT"]) / "tmp/local_only"
    export = "777ce7665a82a4aef95b0c39c4f7d03f8496c478f7b960159f7fa996c3603b4a"
    raw = verified_bytes(
        local
        / "b_prefix_1216_1247/checked/outputs/scenersi/b_prefix_access_1216/review/decision_audit.json",
        export,
    )
    pins = d.DecisionPins(
        export=export,
        campaign="67535602047058300e1635e23cb85a0b4d8008e415de0379c9942a05d522a013",
        prices=d.Prices(
            currency="test",
            units_per_currency=100,
            block=10,
            input_price=2,
            cached_price=3,
            output_price=4,
            extras=1,
            all_charges_covered=True,
        ),
    )
    statuses = {}
    pids = set()
    for a, h in (
        ("P", "7f591ee9e1257b76049773dd0e4a25cf3d98a7541a80e520f870429af64fdec9"),
        ("M", "ea0360e2a0963680445342adbb3acb7dbb657f192cde3ca93aafa56cf1644be5"),
    ):
        obs = json.loads(
            verified_bytes(
                local / "pi_evidence/20261216_1503_c6a9449" / f"pi_{a}.json", h
            )
        )
        assert obs["audit"] == export and obs["arm"] == a and obs["status"] == "unknown"
        pids.add(obs["pid"])
        statuses[a] = obs["status"]
    assert len(pids) == 2
    result = _read_fixture(raw, pins, _fixture(raw, statuses))
    assert (
        result["synthetic"]
        and result["terminal"]
        is result["same_post"]
        is result["physical_difference"]
        is None
    )
    assert result["imported"] == result["training_rows"] == 0
    assert all(
        a["status"] == "selection_only"
        and a["executed"] is False
        and a["post_sha256"] is a["receipt_sha256"] is a["physical_effect"] is None
        for a in result["arms"].values()
    )
    old = json.loads(
        verified_bytes(
            local / "w_check_1216_1243/worker_replay.json",
            "b4e73e1001dc417b1c81b60e48d6cc87bfab957cd32f59450ae930355c8e3150",
        )
    )
    for bad in (old, _fixture(raw, dict(M="verified", P="verified"))):
        with pytest.raises(ValueError):
            _read_fixture(raw, pins, bad)
    for key, value in (
        ("pre_sha256", "1" * 64),
        ("executed", True),
        ("response_sha256", "2" * 64),
        ("replay", "verified"),
        ("wire_sha256", "3" * 64),
    ):
        bad = _fixture(raw, statuses)
        bad["arms"]["P"][key] = value
        with pytest.raises(ValueError):
            _read_fixture(raw, pins, bad)
    if out := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(out) / "selection.json").write_text(
            json.dumps(dict(result, source="PI offline fixture only", rejected=7))
        )
