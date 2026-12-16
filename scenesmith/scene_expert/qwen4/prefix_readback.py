"""Offline synthetic prefix-pair audit. No live credentials or production authorization."""

from __future__ import annotations

import asyncio
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

from .decision_readback import Capture, canonical, paired_receipt
from .restore_check import disconnect, MOVE
from ..astra.responses_wire import digest, parse, require, sha

FIELDS = (
    "arm",
    "point_sha256",
    "baseline_sha256",
    "pre_sha256",
    "wire_sha256",
    "response_sha256",
    "post_sha256",
    "receipt_sha256",
    "executed",
)


def _db(path: Path, *, campaign: bool = False) -> list:
    require(path.is_file(), "missing journal")
    require(
        path.resolve() == path
        and path.is_file()
        and not any(
            Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")
        ),
        "mutable journal",
    )
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        if campaign:
            return [
                parse(r[0]) for r in db.execute("SELECT body FROM entries ORDER BY seq")
            ]
        return [
            dict(kind=k, **parse(b))
            for k, b in db.execute("SELECT kind,body FROM events ORDER BY n")
        ]


def reconcile(
    rows: list, book: dict, *, campaign: str, live: dict | None = None
) -> None:
    """Recompute serial request consumption before examining any execution evidence."""
    prices = None
    if live is not None:
        from ..astra.campaign_budget import Campaign

        spec = Campaign.model_validate(live["campaign"])
        prices = spec.prices
        require(
            spec.mode == "prefix_pair"
            and digest(spec.model_dump()) == campaign
            and prices.currency == "USD"
            and book["currency"] == prices.currency
            and book["units_per_currency"] == prices.units_per_currency
            and book["actual_cost_units"] is None,
            "unverified real campaign",
        )
    else:
        require(
            book["actual_cost_units"] == 0
            and (book["currency"], book["units_per_currency"]) == ("test", 100),
            "fixture only",
        )
    require(
        rows[0]["kind"] == "open"
        and rows[0]["pin"] == campaign == book["campaign"]
        and digest(rows) == book["chain"]
        and book["pending_unknown"] == book["pending_cost"] == 0
        and book["stopped"] is False
        and set(book["arms"]) == set("XYMP"),
        "accounting scope",
    )
    offset = 1
    charges = []
    seen = set()
    for arm in "XYMP":
        require(
            rows[offset]["kind"] == "start" and rows[offset]["arm"] == arm,
            "campaign order",
        )
        if live is not None:
            win = rows[offset]["window"]
            require(
                win == live["windows"][arm]
                and win["arm"] == arm
                and win["run"] == spec.segments[arm].run
                and win["job"]
                and win["worker"]
                and win["allocation"],
                "foreign allocation",
            )
        offset += 1
        totals = dict(requests=0, input=0, cached=0, output=0, cost=0, closed=True)
        while offset < len(rows) and rows[offset]["kind"] == "sent":
            batch = rows[offset : offset + 3]
            require(
                [r["kind"] for r in batch] == ["sent", "dispatch", "settled"]
                and all(
                    r["arm"] == arm and r["seq"] == totals["requests"] + 1
                    for r in batch
                ),
                "unsettled, repeated or foreign charge",
            )
            charge = batch[-1]
            require(
                charge["response"] not in seen
                and charge["cached"] <= charge["input"]
                and charge["cost"] <= batch[0]["reserved"],
                "reused or excess charge",
            )
            seen.add(charge["response"])
            charges.append(
                {
                    k: charge[k]
                    for k in (
                        "arm",
                        "seq",
                        "input",
                        "output",
                        "cached",
                        "cost",
                        "response_sha",
                    )
                }
            )
            for k in ("input", "cached", "output", "cost"):
                require(type(charge[k]) is int and charge[k] >= 0, "usage")
                totals[k] += charge[k]
            # Independent tariff of tests.unit.test_astra_campaign.terms, never a live price.
            units = (
                2 * (charge["input"] - charge["cached"])
                + 3 * charge["cached"]
                + 4 * charge["output"]
            )
            if prices is None:
                require(
                    charge["cost"] == (units + 9) // 10 + 1, "fixture tariff mismatch"
                )
            else:
                billed = (
                    (charge["input"] - charge["cached"]) * prices.input_price
                    + charge["cached"] * prices.cached_price
                    + charge["output"] * prices.output_price
                )
                require(
                    charge["cost"]
                    == (billed + prices.block - 1) // prices.block + prices.extras,
                    "campaign charge drift",
                )
            totals["requests"] += 1
            offset += 3
        require(
            rows[offset]["kind"] == "closed"
            and rows[offset]["arm"] == arm
            and totals == book["arms"][arm]
            and totals["requests"] > 0
            and (arm in "XY" or totals["requests"] == 1),
            "arm balance",
        )
        offset += 1
    require(offset == len(rows) and charges == book["charges"], "charge list mismatch")


def read(root: Path, pin: str, live: dict | None = None) -> tuple:
    """Read pinned review and its private prestate, raw messages and closed ledgers."""
    from ..astra.dev_replay import pictures

    require(root.is_absolute() and root.resolve() == root, "root redirected")

    # Only this frozen synthetic rehearsal separated the review from its journals.
    split = pin == "4c708432a5b935165271f0a57a388596e3a7ffe4a1090272e7fc14435c1c828e"
    if live is not None:
        require(
            not split
            and live["scope"] == "worker.prefix.readonly.v1"
            and live["evidence_sha256"] == pin
            and live["private_audit"] is True
            and live["training"] is False,
            "unauthorized live scope",
        )
        ledger = Path(live["ledger_root"])
        require(
            ledger.is_absolute()
            and ledger.resolve() == ledger
            and ledger.name == live["campaign"]["campaign_id"]
            and root.name == live["windows"]["P"]["run"],
            "foreign ledger or export",
        )
    if split:
        from .contract import PROJECT

        base = PROJECT / "tmp/local_only/b_prefix_1216_1247"
        require(
            root == base / "checked/outputs/scenersi/b_prefix_access_1216",
            "foreign split review",
        )
        fixture = base / "combined_1_cases/test_native_access_order0"

    def data(name: str) -> bytes:
        p = root / name
        if live is not None and name.startswith("private/"):
            if name in ("private/point.json", "private/baseline.json"):
                p = ledger / "Y" / name
            else:
                arm = name[8]
                require(arm in ("M", "P"), "foreign arm")
                p = root.parent / live["windows"][arm]["run"] / name
        if split and name.startswith("private/"):
            if name in ("private/point.json", "private/baseline.json"):
                p = fixture / "access/Y" / name
            else:
                require(
                    name.startswith(("private/M", "private/P")), "unknown fixture path"
                )
                p = fixture / "access_pair" / name[8:]
        require(
            p.resolve() == p and p.is_file() and p.stat().st_size < 96 * 2**20,
            "unsupported input",
        )
        return p.read_bytes()

    raw = data("review/evidence_index.json")
    require(sha(raw) == pin, "external evidence digest")
    idx = parse(raw)
    require(
        idx["synthetic"] is (live is None)
        and idx["training"] is False
        and idx["official_test"] is False
        and idx["purpose"] == "development_only"
        and idx["run_id"] == root.name
        and idx["schema_version"] == "scenersi.b.prefix_pair.v1",
        "synthetic only",
    )

    def reviewed(name: str) -> bytes:
        raw = data("review/" + name)
        require(sha(raw) == idx["sha256"][name], name)
        return raw

    audit = reviewed("decision_audit.json")
    report = parse(audit)
    book = parse(reviewed("accounting.json"))
    require(
        report["schema_version"] == "scenersi.b.decision_audit.v1"
        and report["synthetic"] is (live is None)
        and report["training"] is False
        and report["official_test"] is False
        and report["purpose"] == "development_only"
        and set(report["arms"]) == {"M", "P"}
        and all(report[k] == book[k] for k in ("currency", "units_per_currency")),
        "audit scope",
    )
    journals = fixture / "access" if split else root / "private/journals"
    if live is not None:
        journals = ledger
        require(
            sha(audit) == live["audit_sha256"]
            and sha((ledger / "runtime.json").read_bytes()) == live["runtime_sha256"],
            "wrong live originals",
        )
    campaign = _db(journals / "campaign.db", campaign=True)
    reconcile(campaign, book, campaign=report["campaign_sha256"], live=live)
    baseline = data("private/baseline.json")
    b = data("private/point.json")
    if split:
        require(
            sha(b)
            == "488d53d437a4de2f6f627d23f1d5c253a0720e76f56366d8910b3fe9ad7edf16",
            "fixture point drift",
        )
    point = parse(b)
    room = Path(point["room"])
    if live is not None:
        require(
            sha(b) == live["point_sha256"]
            and sha(baseline) == live["baseline_sha256"]
            and point["image_policy"]
            == dict(engine="EEVEE", resolution=1536, samples=4, views=["top", "side"])
            and all(min(im["size"]) >= 1536 for im in point["images"]),
            "live inputs changed",
        )
    require(
        room.is_absolute()
        and room.resolve() == room
        and (
            room.is_relative_to(ledger / "Y")
            if live is not None
            else (
                room == fixture / "second"
                if split
                else room.is_relative_to(root / "private")
            )
        )
        and canonical(point["request"]) == baseline
        and point["session"] == point["request"]["input"]
        and point["tools"] == point["request"]["tools"]
        and pictures(point["session"]) == point["images"],
        "foreign checkpoint or views",
    )
    pre = digest(point["before"]["state"])
    arms = {}
    slots = {}
    items = {}
    for arm in "PM":
        row = report["arms"][arm]
        if split:
            require(
                parse((journals / f"{arm}.json").read_bytes()) == row,
                "fixture ledger drift",
            )
        item = parse(data(f"private/{arm}.json"))
        rows = _db(journals / arm / "wire.db")
        wire = data(f"private/{arm}/request.json")
        reply = data(f"private/{arm}/reply.json")
        slots[arm] = data(f"private/{arm}/slot.txt").decode()
        require(
            all(
                item[k] == point[k]
                for k in (
                    "before",
                    "session",
                    "images",
                    "tools",
                    "seed",
                    "room",
                    "budget",
                )
            )
            and item["point_sha256"] == sha(b)
            and item["baseline"] == sha(baseline)
            and item["wire"] == sha(wire)
            and item["slot_bytes"] == len(slots[arm].encode())
            and item["action"] == row
            and row["arm"] == arm
            and row["terminal"] is None
            and row["retention"] == "private_audit"
            and (
                (row["job_id"] is row["worker_id"] is None)
                if live is None
                else [row["job_id"], row["worker_id"], row["run_id"]]
                == [live["windows"][arm][k] for k in ("job", "worker", "run")]
            )
            and row["pre_sha256"] == pre
            and row["point_sha256"] == sha(b)
            and row["baseline_sha256"] == sha(baseline)
            and row["wire_sha256"] == sha(wire)
            and row["response_sha256"] == digest(parse(reply)),
            "arm binding",
        )
        require(
            [r["kind"] for r in rows]
            == ["open", "retrieval", "decision_start", "sent", "settled", "sdk"]
            + (["executing", "executed"] if row["executed"] else ["selected"]),
            "unexpected local journal",
        )
        require(
            rows[1]["card"] == row["card_sha256"]
            and rows[1]["parent"] == sha(b)
            and rows[1]["slot"] == digest(slots[arm])
            and rows[2]["decision"] == rows[3]["decision"],
            "unbound card or decision",
        )
        for event in rows[3:5]:
            (entry,) = [
                t for t in campaign if t["kind"] == event["kind"] and t["arm"] == arm
            ]
            require(entry["local"] == digest(event), "local ledger mismatch")
        (proof,) = [
            t["proof"] for t in campaign if t["kind"] == "closed" and t["arm"] == arm
        ]
        require(proof == sha(canonical(row)), "campaign seal")
        arms[arm] = Capture(
            wire,
            reply,
            tuple(rows),
            pre,
            None,
            row["run_id"],
            row["job_id"],
            row["worker_id"],
        )
        items[arm] = item
    pair = paired_receipt(
        baseline,
        pre,
        slots,
        arms,
        tools=point["tools"],
        limit=point["budget"]["per_output"],
        manifest=pin,
        windows=live["windows"] if live is not None else None,
        synthetic=live is None,
    )
    for arm, r in pair["arms"].items():
        row = report["arms"][arm]
        require(
            row["calls"]
            == [
                dict(
                    tool=c["name"],
                    call_id=c["call_id"],
                    arguments_sha256=c["arguments"],
                )
                for c in r["actions"]
            ]
            and all(
                r[k] == row[t]
                for k, t in (
                    ("input", "input_tokens"),
                    ("cached", "cached_tokens"),
                    ("output", "output_tokens"),
                    ("cost", "cost_units"),
                )
            ),
            "choice or cost mismatch",
        )
    require(
        report["arms"]["M"]["card_sha256"] == report["arms"]["P"]["card_sha256"],
        "mixed donor",
    )
    return sha(audit), point, arms, items


def _movable(scene: Any, args: dict) -> bool:
    if not isinstance(args.get("object_id"), str):
        return False
    target = scene.objects.get(args.get("object_id"))
    return (
        target is not None
        and not target.immutable
        and target.object_type.value == "furniture"
        and not set(args) - {"object_id", "x", "y", "yaw"}
        and all(
            type(args.get(k)) in (float, int) and math.isfinite(args[k])
            for k in ("x", "y", "yaw")
            if k != "yaw" or args.get(k) is not None
        )
    )


def _selection(scene: Any, item: dict, last: dict, copy: dict) -> str:
    """Verify selection-only records in the restored copy's asset namespace."""
    row = item["action"]
    calls = row["calls"]
    expected = "no_call" if not calls else "indivisible_group"
    if len(calls) == 1:
        call = calls[0]
        require(
            call["tool"] == item["tool"]
            and call["call_id"] == item["call_id"]
            and digest(item["arguments"]) == call["arguments_sha256"],
            "unbound choice",
        )
        expected = "unverified_tool"
        if call["tool"] == MOVE:
            require(not _movable(scene, item["arguments"]), "omitted executable move")
            expected = "unsafe_arguments"
    else:
        require(
            item["arguments"] is item["tool"] is item["call_id"] is None,
            "substituted call",
        )
    require(
        last["kind"] == "selected"
        and last["seq"] == 1
        and last["reason"] == row["missing_reason"] == expected
        and last["response_sha"] == row["response_sha256"]
        and last["calls"] == [c["call_id"] for c in calls]
        and row["executed"] is False
        and row["post_sha256"] is row["receipt_sha256"] is item["receipt"] is None
        and digest(item["copy_before"])
        == digest({k: copy[k] for k in ("state", "assets")})
        and digest(item["after"]) == digest(copy),
        "unproven abstention",
    )
    return "unknown"


async def replay(scratch: Path, point: dict, record: Capture, item: dict) -> str:
    """Restore independently and execute only a single bound movement in scratch."""
    import random
    import numpy as np
    from agents.models.openai_responses import Converter
    from hydra import compose, initialize_config_dir
    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )
    from ..slow_memory.repair_edits import _digest, _objects
    from ..slow_memory.repair_fork import restore
    from ..slow_memory.repair_index import snapshot

    room = Path(point["room"])
    if live is not None:
        require(
            sha(b) == live["point_sha256"]
            and sha(baseline) == live["baseline_sha256"]
            and point["image_policy"]
            == dict(engine="EEVEE", resolution=1536, samples=4, views=["top", "side"])
            and all(min(im["size"]) >= 1536 for im in point["images"]),
            "live inputs changed",
        )
    frame = point["before"]
    state = frame["state"]
    for obj in [state["room_geometry"] or {}, *state["objects"].values()]:
        for k in ("geometry_path", "sdf_path"):
            if obj.get(k):
                require(
                    (room / obj[k]).resolve(strict=True).is_relative_to(room),
                    "asset path",
                )
    scene = restore(
        dict(room=room, frames=dict(before=frame), hashes=dict(before=_digest(state)))
    )

    def snapshot_now() -> dict:
        return dict(
            snapshot(scene, room), room_id=str(scene.room_id), room_type=scene.room_type
        )

    require(digest(snapshot_now()) == digest(frame), "restore changed source")
    scene.scene_dir = scratch
    version, values, gauss = point["random"]
    random.setstate((version, tuple(values), gauss))
    name, keys, *other = point["numpy_random"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *other))
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[3] / "configurations"),
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    owner = SimpleNamespace(
        scene=scene,
        cfg=cfg,
        asset_manager=None,
        rendering_manager=None,
        blender_server=None,
    )
    tools = StatefulFurnitureAgent._create_designer_tools(owner)
    require(
        canonical(Converter.convert_tools(tools, []).tools)
        == canonical(point["tools"]),
        "registry drift",
    )
    row = item["action"]
    if "copy_before" in item:
        require(
            digest(snapshot(scene, room)) == digest(item["copy_before"]),
            "restored copy drift",
        )
    if row["executed"] is False:
        return _selection(scene, item, record.rows[-1], snapshot_now())
    (call,) = row["calls"]
    args = item["arguments"]
    start, end = record.rows[-2:]
    require(
        row["executed"] is True
        and row["missing_reason"] == "decision_only"
        and call["tool"] == item["tool"] == start["name"] == MOVE
        and call["call_id"] == item["call_id"] == start["call_id"] == end["call_id"]
        and digest(args) == call["arguments_sha256"] == start["arguments_sha"]
        and start["pre"] == digest(_objects(scene))
        and start["seq"] == end["seq"] == 1,
        "invocation drift",
    )
    require(_movable(scene, args), "unsafe native movement")
    (tool,) = [t for t in tools if t.name == MOVE]
    (selected,) = [
        o for o in parse(record.response)["output"] if o["type"] == "function_call"
    ]
    raw = await tool.on_invoke_tool(
        SimpleNamespace(context=None, tool_call_id=item["call_id"]),
        selected["arguments"],
    )
    after = snapshot_now()
    require(
        digest(raw) == end["result"]
        and end["post"] == digest(_objects(scene))
        and digest(parse(raw)) == digest(item["receipt"]) == row["receipt_sha256"]
        and digest(after) == digest(item["after"])
        and digest(after["state"]) == row["post_sha256"],
        "receipt or native poststate",
    )
    return "verified"


def main() -> None:
    """Recheck P then M in new disconnected processes and release a single audit receipt."""
    disconnect()
    root, pin, out, *child = sys.argv[1:]
    args = []
    live = None
    if child and child[0] == "--live-review":
        args, child = child[:3], child[3:]
        _, path, signature = args
        raw = Path(path).read_bytes()
        require(sha(raw) == signature, "external reviewer pin")
        live = parse(raw)
        require(isinstance(live, dict), "missing real review")
    audit, point, arms, items = read(Path(root), pin, live)
    if child:
        (arm,) = child
        with tempfile.TemporaryDirectory() as scratch:
            status = asyncio.run(replay(Path(scratch), point, arms[arm], items[arm]))
        with Path(out).open("x") as f:
            json.dump(dict(audit=audit, status=status), f)
        return
    result = {}
    with tempfile.TemporaryDirectory() as scratch:
        for arm in "PM":
            target = Path(scratch) / arm
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    __spec__.name,
                    root,
                    pin,
                    target,
                    *args,
                    arm,
                ],
                check=True,
                timeout=240,
                close_fds=True,
            )
            reply = parse(target.read_bytes())
            require(reply["audit"] == audit, "export changed")
            result[arm] = dict(
                {k: items[arm]["action"][k] for k in FIELDS}, replay=reply["status"]
            )
    require(read(Path(root), pin, live)[0] == audit, "source drift")
    with Path(out).open("x") as f:
        json.dump(
            dict(
                schema_version="scenersi.worker.decision_replay.v1",
                audit_sha256=audit,
                synthetic=live is None,
                training=False,
                arms=result,
            ),
            f,
            sort_keys=True,
        )


if __name__ == "__main__":
    main()
