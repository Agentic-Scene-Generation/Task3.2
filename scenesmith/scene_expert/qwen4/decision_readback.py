"""Independent audit of a pair of sealed Designer decisions. No SDK dispatch."""

from __future__ import annotations

from dataclasses import dataclass
import json

from ..astra.responses_wire import decode, digest, parse, require, sha, validate_body


@dataclass(frozen=True)
class Capture:
    """Original transport bytes and the corresponding per-decision ledger rows."""

    wire: bytes
    response: bytes
    rows: tuple[dict, ...]
    before: str
    after_capture: str | None
    run: str
    job: str | None
    worker: str | None


def canonical(value: object) -> bytes:
    """Reproduce HTTPX serialization without sorting keys."""
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def paired_receipt(
    baseline: bytes,
    point: str,
    slots: dict[str, str],
    captures: dict[str, Capture],
    *,
    tools: list[dict],
    limit: int,
    manifest: str,
    synthetic: bool = False,
    windows: dict | None = None,
) -> dict:
    """Bind both choices to independently supplied Y bytes, authorized slots and registry.

    Scope is the instant after SDK acknowledgement, before any offline replay.
    A settled choice is not a native execution or a clean campaign.
    """
    import re

    require(synthetic is (windows is None), "missing independent allocation")
    require(
        set(captures) == set(slots) == {"M", "P"}
        and slots["M"] != slots["P"]
        and all(isinstance(s, str) and s.strip() for s in slots.values()),
        "missing arm or slot",
    )
    require(
        all(re.fullmatch("[a-f0-9]{64}", pin) for pin in (point, manifest)),
        "proof digest",
    )
    y = parse(baseline)
    validate_body(y, limit)
    require(
        canonical(y) == baseline
        and y.get("tool_choice") in (None, "auto")
        and canonical(y["tools"]) == canonical(tools)
        and len({t["name"] for t in tools}) == len(tools) == 13,
        "registry or baseline drift",
    )
    require(
        not any(canonical(slot)[1:-1] in baseline for slot in slots.values()),
        "premature slot",
    )
    receipts = {}
    seen = set()
    for arm in ("P", "M"):
        record = captures[arm]
        require(
            record.before == point and record.after_capture in (None, point),
            "state changed at capture",
        )
        body = parse(record.wire)
        validate_body(body, limit)
        require(canonical(body) == record.wire, "wire encoding drift")
        reply = parse(record.response)
        multi = sum(x.get("type") == "function_call" for x in reply["output"]) > 1
        _, calls, (i, o, c) = decode(
            body, reply, **({"capture_group": True} if multi else {})
        )
        expected = dict(role="developer", content=slots[arm])
        require(
            body["input"]
            and body["input"].pop() == expected
            and canonical(body) == baseline,
            "changed non-slot bytes",
        )
        identities = [reply["id"], *(v["call_id"] for v in calls)]
        require(
            not seen.intersection(identities)
            and len(set(identities)) == len(identities),
            "duplicate response or call",
        )
        seen.update(identities)
        events = [
            r
            for r in record.rows
            if r["kind"] in ("sent", "settled", "sdk", "stop", "tool")
        ]
        require(
            [r["kind"] for r in events] == ["sent", "settled", "sdk"],
            "unfinished or repeated wire",
        )
        sent, settled, sdk = events
        require(
            record.run
            and (
                (record.job is record.worker is None)
                if synthetic
                else (
                    record.job
                    and record.worker
                    and (record.run, record.job, record.worker)
                    == tuple(windows[arm][k] for k in ("run", "job", "worker"))
                )
            )
            and sent["arm"] == arm
            and sent["run"] == record.run
            and sent["stage"] == "furniture"
            and sent["role"] == "designer"
            and sent["body_sha"] == digest(parse(record.wire))
            and sent["wire_sha"] == sha(record.wire)
            and sent["slot_sha"] == digest(slots[arm])
            and sent["seq"] == settled["seq"] == sdk["seq"]
            and settled["response"] == sdk["response"] == reply["id"]
            and settled["response_sha"] == digest(reply)
            and settled["model"] == reply["model"]
            and settled["calls"] == [v["call_id"] for v in calls]
            and (i, o, c) == (settled["input"], settled["output"], settled["cached"])
            and type(settled["cost"]) is int
            and settled["cost"] >= 0,
            "ledger mismatch",
        )
        receipts[arm] = dict(
            run=record.run,
            job=record.job,
            worker=record.worker,
            event=sent["event"],
            model=reply["model"],
            wire=sha(record.wire),
            response=digest(reply),
            slot=digest(slots[arm]),
            ledger=digest(record.rows),
            input=i,
            output=o,
            cached=c,
            cost=settled["cost"],
            actions=[
                dict(
                    name=v["name"],
                    call_id=v["call_id"],
                    arguments=digest(parse(v["arguments"])),
                )
                for v in calls
            ],
            capture_checked=record.after_capture is not None,
            executed=False,
            post=None,
            terminal=None,
        )
    require(
        receipts["P"]["event"] == receipts["M"]["event"]
        and receipts["P"]["model"] == receipts["M"]["model"],
        "mixed decisions",
    )
    data = dict(
        schema="worker.decision_capture.v1",
        manifest=manifest,
        baseline=sha(baseline),
        pre=point,
        registry=sha(canonical(tools)),
        arms=receipts,
        training=False,
        imported=0,
    )
    return dict(data, pair_sha256=digest(data))
