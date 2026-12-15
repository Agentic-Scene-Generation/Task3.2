"""Only fabricated digests. Does not consume the closed-model team's answers."""

import json
from pathlib import Path

import pytest
from scenesmith.scene_expert.slow_memory.opsd import receive as r, schema as s


def h(value):
    return s.digest(str(value).encode())


def make(root: Path, fault=""):
    pkg = root / "package"
    pkg.mkdir(parents=True)
    t = s.Task(
        namespace="sceneeval500",
        case="461",
        raw_row="386f12dafc0425f2c5ea5af02b4157c41a028879aa6bdf58825f2155aa53ded4",
        family="fixture",
        component=h(2),
        parent="synthetic",
        shell=h(3),
    )
    job = s.Job(run="offline", job="fixture", worker="control")
    a = r.Allocation(
        version="astra.transfer.v1",
        job=job,
        task=t,
        split="development",
        purpose="b461_dev_cycle_v1",
        route="mixed_training" if fault == "train" else "audit_only",
        deployment="expected",
        returned="expected",
        start=1,
        expiry=100 if fault != "expired" else 9,
        retention=fault != "rights",
        collection_grant=h(5),
        registered_events=("eP", "eM"),
    )
    rows = []
    costs = []
    for arm in ("P", "M"):
        m = arm == "M"
        pre = r.Pre(
            state=h(6),
            ordered_pixels=(h(7), h(8)),
            public_history=h(9),
            tool_schema=h(10),
            budget=h(11 if not (m and fault == "budget") else 19),
            policy=h(12),
            bank=h(13),
            stripped_request=h(14),
            role="furniture.designer",
            target_visible=True,
        )
        rows.append(
            r.Event(
                event="e" + arm,
                episode=arm,
                decision="decision",
                step=1,
                arm=arm,
                pre=pre,
                intervention=h(arm),
                provider="astra",
                deployment="expected",
                returned="expected",
                request=h("req" + arm),
                response=h("resp" if fault == "reuse" else "resp" + arm),
                sampled_ids=None,
                intent=h(20),
                approved=True,
                native_tool="move_furniture_tool",
                native_args=h(21),
                execution="executed",
                result=h(22),
                version_after=h(23),
                observed_after=h(24),
                sequence=(2, 3, 4),
                immediate=h(25),
                terminal=h(26),
                obligations=h(27),
                protection="pass",
                reviewers=("one", "two"),
                reviews=(h(28), h(29)),
                verdict="pass",
                attribution="repair",
                child_bank=h(30),
                card_source=h(31) if m else None,
                exposed=m,
                noop=None,
                provenance_chain=(h(32),),
            )
        )
        costs.append(
            r.Cost(
                event="e" + arm,
                calls=1,
                input_tokens=4,
                cached_tokens=0,
                output_tokens=2,
                fee_micros=1,
                elapsed_ms=200,
                termination="done",
            )
        )
    events = r.Events(
        version="astra.events.v1", job=job, task=t, allocation=a.pin, rows=tuple(rows)
    )
    bill = r.Accounting(
        currency="unit",
        rows=tuple(costs),
        total_micros=2,
        outstanding=int(fault == "bill"),
    )
    idx = r.Index(
        version="astra.index.v1",
        events=events.pin,
        accounting=bill.pin,
        allowed_evidence=(),
        omitted=("private", "rights"),
    )
    w = r.Replay(
        allocation=a.pin,
        index=idx.pin,
        verified_events=tuple(e.pin for e in rows),
        allowed_evidence=(),
        native_mapping=fault != "mapping",
        state_replay=True,
        rights_checked=True,
        slot_equivalence=True,
    )
    for name, value in (
        ("events", events),
        ("accounting", bill),
        ("evidence_index", idx),
    ):
        (pkg / (name + ".json")).write_bytes(value.wire())
    (root / "allocation.json").write_bytes(a.wire())
    (root / "worker.json").write_bytes(w.wire())
    return dict(
        allocation=root / "allocation.json",
        pi_sha=a.pin,
        replay=root / "worker.json",
        worker_sha=w.pin,
    )


@pytest.mark.parametrize(
    "fault",
    [
        "expired",
        "rights",
        "train",
        "budget",
        "reuse",
        "bill",
        "mapping",
        "bytes",
        "grant",
    ],
)
def test_reject(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(r.time, "time", lambda: 50)
    auth = make(tmp_path, fault)
    if fault == "bytes":
        (tmp_path / "package/events.json").write_bytes(b"{}")
    if fault == "grant":
        auth = {}
    assert (
        r.receive(tmp_path / "package", tmp_path / "out", **auth)["route"] == "rejected"
    )


def test_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(r.time, "time", lambda: 50)
    auth = make(tmp_path)
    out = tmp_path / "out"
    a = r.receive(tmp_path / "package", out, **auth)
    assert [row["route"] for row in a["rows"]] == ["audit_only"] * 2
    assert a == r.receive(tmp_path / "package", out, **auth) and not a["training_rows"]
    assert list(out.iterdir()) == [out / "receipt.json"]
    assert json.loads((out / "receipt.json").read_bytes()) == a
    with pytest.raises(ValueError):
        r.receive(tmp_path / "package", out)
