"""Offline B campaign tests. All prices, clocks, identities and clients are fictitious."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sqlite3
from pathlib import Path

import pytest

from scenesmith.scene_expert.astra.campaign_budget import (
    STOP,
    Campaign,
    CampaignLedger,
    Window,
)
from scenesmith.scene_expert.astra.responses_wire import (
    INCLUDE,
    MODEL,
    decode,
    digest,
    sha,
)

NOW = STOP - 190000


def terms() -> Campaign:
    """Exact coverage: 2 requests per arm, maximum charge ceil(78/10)+1."""
    return Campaign.model_validate(
        {
            "project": "dry",
            "campaign_id": "fake_week",
            "model": MODEL,
            "returned_model": "dry-model",
            "mode": "full",
            "prices": {
                "currency": "test",
                "units_per_currency": 100,
                "block": 10,
                "input_price": 2,
                "cached_price": 3,
                "output_price": 4,
                "extras": 1,
                "all_charges_covered": True,
            },
            "available": {"requests": 8, "input": 144, "output": 48, "cost": 72},
            "other_reservations": {"requests": 0, "input": 0, "output": 0, "cost": 0},
            "quota_end": STOP + 100,
            "grant_end": STOP + 1000,
            "handoff_seconds": 28800,
            "queue_seconds": 0,
            "segments": {
                a: {
                    "run": "dry_" + a,
                    "roles": {"designer": 1, "critic": 1},
                    "per_input": 18,
                    "per_output": 6,
                    "seconds": 1300,
                    "start_seconds": 30,
                    "flush_seconds": 20,
                    "request_seconds": 120,
                }
                for a in "XYMP"
            },
        }
    )


def writer(
    path: Path, arm: str = "X", clock=lambda: NOW, plan: Campaign | None = None
) -> CampaignLedger:
    job = Window(
        arm=arm,
        run="dry_" + arm,
        job="mock_" + arm,
        worker="w" + arm,
        allocation=digest(arm),
        started=NOW,
        job_end=NOW + 1300,
        approval_end=STOP,
    )
    return CampaignLedger(
        path, plan or terms(), job, clock=clock, monotonic=lambda: 0.0
    )


def reserve(ledger: CampaignLedger, role: str = "designer") -> tuple:
    arm = ledger.window.arm
    b = {
        "input": "dry",
        "model": MODEL,
        "reasoning": {"effort": "medium"},
        "include": INCLUDE,
        "store": False,
        "parallel_tool_calls": False,
        "max_output_tokens": 6,
    }
    wire = json.dumps(b).encode()
    seq = ledger.reserve(
        b,
        {
            "role": role,
            "run": "dry_" + arm,
            "arm": arm,
            "wire_sha": sha(wire),
            "stage": "furniture",
            "decision": "d",
        },
    )
    return seq, wire


def settle(
    ledger: CampaignLedger, seq: int, uid: str = "r", model: str = "dry-model"
) -> None:
    reply = {
        "model": model,
        "id": uid,
        "status": "completed",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 2,
            "input_tokens_details": {"cached_tokens": 2},
            "total_tokens": 12,
        },
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
    }
    _, calls, usage = decode({}, reply)
    ledger.settle(seq, reply, usage, None, calls)
    with ledger.transaction() as db:
        ledger.log(db, "sdk", response=uid, seq=seq)


def test_incomplete_http_receipt_preserves_the_fence(tmp_path: Path) -> None:
    import httpx
    from scenesmith.scene_expert.astra.provider import Runtime

    ledger = writer(tmp_path)
    seq, body = reserve(ledger)
    ledger.sending(seq, body)
    req = httpx.Request("POST", "https://example.invalid", content=body)
    req.extensions["astra_seq"] = seq
    resp = httpx.Response(200, request=req, json={
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"text": "private body"}],
        "usage": {"output_tokens": 6},
    })
    with pytest.raises(ValueError, match="incomplete or filtered"):
        Runtime(ledger, "dry_X", "X").after(resp)
    with ledger.transaction() as db:
        receipt, = [r for r in ledger.records(db) if r["kind"] == "http_receipt"]
    assert receipt["incomplete"] == "max_output_tokens"
    assert receipt["usage"] == {"output_tokens": 6}
    assert "private body" not in json.dumps(receipt)
    assert ledger.balance()["pending_unknown"] == 1
    with pytest.raises(ValueError):
        reserve(ledger)


def test_partition_and_closed_arms(tmp_path: Path) -> None:
    plan = terms()
    assert plan.prices.worst(18, 6) == 9
    assert plan.prices.charge(18, 6, 0) == 7
    for k in plan.available.model_dump():
        d = plan.model_dump()
        d["other_reservations"][k] = 1
        with pytest.raises(ValueError, match="campaign"):
            Campaign.model_validate(d)
    for arm in "XYMP":
        ledger = writer(tmp_path, arm)
        seq, raw = reserve(ledger)
        assert ledger.balance()["pending_cost"] == 9
        assert ledger.sending(seq, raw) == 120
        with pytest.raises(ValueError):
            ledger.sending(seq, raw)
        settle(ledger, seq, uid=arm)
        with pytest.raises(ValueError):
            settle(ledger, seq, uid=arm)
        with pytest.raises(ValueError, match="role budget"):
            reserve(ledger)
        ledger.close_segment(digest(arm))
        assert ledger.balance()["arms"][arm]["cost"] == 4
        with pytest.raises(ValueError):
            reserve(ledger, "critic")
    assert all(a["closed"] for a in ledger.balance()["arms"].values())
    assert not ledger.balance()["pending_cost"]


def _race(path: Path, gate, queue) -> None:
    ledger = writer(path)
    gate.wait(20)
    try:
        seq, b = reserve(ledger)
        ledger.sending(seq, b)
        queue.put(1)
    except ValueError:
        queue.put(0)


def _die(path: Path) -> None:
    ledger = writer(path)
    ledger.sending(*reserve(ledger))
    os._exit(17)


def test_two_processes_last_role_and_crash(tmp_path: Path) -> None:
    writer(tmp_path)
    ctx = mp.get_context("spawn")
    gate = ctx.Barrier(2)
    q = ctx.Queue()
    jobs = [ctx.Process(target=_race, args=(tmp_path, gate, q)) for _ in range(2)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join(40)
        assert j.exitcode == 0
    assert sorted(q.get(timeout=2) for _ in jobs) == [0, 1]
    root = tmp_path / "crash"
    root.mkdir()
    j = ctx.Process(target=_die, args=(root,))
    j.start()
    j.join(40)
    assert j.exitcode == 17
    for p in (tmp_path, root):
        restarted = writer(p)
        assert restarted.balance()["pending_unknown"] == 1
        with pytest.raises(ValueError):
            reserve(restarted, "critic")
        with pytest.raises(ValueError):
            writer(p, "Y")


def test_clock_and_journals(tmp_path: Path) -> None:
    now = [NOW]
    ledger = writer(tmp_path, clock=lambda: now[0])
    for offset in (-1, 860, 861):
        now[0] = NOW + offset
        with pytest.raises(ValueError, match="rollback|deadline"):
            reserve(ledger)
    now[0] = NOW + 1
    seq, b = reserve(ledger)
    with pytest.raises(ValueError):
        ledger.sending(seq, b + b" ")
    ledger.sending(seq, b)
    with pytest.raises(ValueError):
        settle(ledger, seq, model="unauthorized")
    now[0] += 120
    with pytest.raises(ValueError, match="late"):
        settle(ledger, seq)
    assert ledger.balance()["pending_unknown"] == 1
    with sqlite3.connect(ledger.path) as db:
        db.execute("UPDATE events SET body='{}' WHERE kind='sent'")
    with pytest.raises(ValueError, match="divergence"):
        ledger.balance()


def test_lost_return_never_releases_another_segment(tmp_path: Path) -> None:
    ledger = writer(tmp_path)
    with pytest.raises(ConnectionError):
        ledger.sending(*reserve(ledger))
        raise ConnectionError("fake connection lost")
    with pytest.raises(ValueError):
        reserve(ledger)
    with pytest.raises(ValueError):
        writer(tmp_path, "Y")
    assert (
        ledger.balance()["pending_unknown"] == 1
        and ledger.balance()["pending_cost"] == 9
    )
