"""Offline-only decision forks. The receiver's signed transcript stays in memory."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Callable

from .joint import ordered_digest
from .responses_wire import digest, require, decode, parse, sha


def seal(runtime, receiver: dict) -> dict:
    """Freeze the receiver's acknowledged SDK turns, never a source bank session."""
    with runtime.ledger.transaction() as db:
        rows = runtime.ledger.records(db)
    require(
        runtime.mock
        and runtime.run == receiver["session"]
        and runtime.arm == "H"
        and runtime.receiver_pin == ordered_digest(receiver)
        and not runtime.slot
        and not any(r["kind"] in ("retrieval", "stop") for r in rows),
        "not a clean receiver",
    )
    data = deepcopy(
        dict(receiver=receiver, rows=rows, turns=runtime.turns, filters=runtime.filters)
    )
    reconstruct(data, receiver, ordered_digest(data))
    return data


def reconstruct(data: dict, receiver: dict, pin: str) -> tuple:
    """Rebuild identity maps from original mock bodies, tool receipts and filter events."""
    from .provider import _history

    require(
        ordered_digest(data) == pin and data["receiver"] == receiver,
        "foreign or modified prefix",
    )
    rows = data["rows"]
    require(rows[0]["limits"] == digest(receiver["budget"]), "prefix budget")
    turns = data["turns"]
    require(
        turns
        and all(
            sum(r["kind"] == kind for r in rows) == len(turns)
            for kind in ("sent", "settled", "sdk")
        ),
        "incomplete prefix",
    )
    groups, results, filtered = {}, {}, {}
    for seq, (raw, reply) in enumerate(turns, 1):
        body = parse(raw)
        sent, done, sdk = [
            r
            for r in rows
            if r.get("seq") == seq and r["kind"] in ("sent", "settled", "sdk")
        ]
        require(
            sent["wire_sha"] == sha(raw.encode())
            and sent["body_sha"] == digest(body)
            and sent["run"] == receiver["session"]
            and sent["arm"] == "H"
            and sent["stage"] == "furniture"
            and sent["role"] == "designer"
            and done["response_sha"] == digest(reply)
            and sdk["response"] == done["response"] == reply["id"],
            "unverified receiver reply",
        )
        _, calls, usage = decode(body, reply)
        require(
            tuple(done[k] for k in ("input", "output", "cached")) == usage,
            "prefix usage",
        )
        for item in body["input"]:
            if item.get("type") == "function_call_output":
                cid = item["call_id"]
                if digest(item["output"]) != results.get(cid):
                    require(
                        any(
                            f == [cid, results[cid], digest(item["output"])]
                            for f in data["filters"]
                        ),
                        "unverified filter",
                    )
                    filtered[cid] = digest(item["output"])
        _history(
            body["input"], groups, {**results, **filtered}, ("furniture", "designer")
        )
        output = reply["output"]
        key = output[0]["id"]
        require(key not in groups, "duplicate output")
        groups[key] = (
            ("furniture", "designer"),
            seq,
            [digest(it) for it in output],
            [c["call_id"] for c in calls],
        )
        for call in calls:
            cid = call["call_id"]
            start, end = [
                r
                for r in rows
                if r.get("seq") == seq
                and r.get("call_id") == cid
                and r["kind"] in ("executing", "executed")
            ]
            require(
                cid not in results
                and start["name"] == call["name"]
                and start["arguments_sha"] == digest(parse(call["arguments"])),
                "invalid tool receipt",
            )
            results[cid] = end["result"]
    history = body["input"] + output
    _history(history, groups, {**results, **filtered}, ("furniture", "designer"))
    return groups, results, filtered, history


class Batch:
    """Wait for all three SDK requests before any mock transport can receive one."""

    def __init__(self, fork: dict, count: Callable, *, prefix: dict | None = None):
        self.arms = deepcopy(fork["arms"])
        require(
            set(self.arms) == set("HPM") and fork["read_only"] is True,
            "not a read-only triplet",
        )
        self.count = count
        self.prefix = deepcopy(prefix)
        self.ready = asyncio.Event()
        self.requests = {}
        self.tokens = {}
        self.identity = deepcopy(fork.get("receiver"))
        self.pin = fork.get("prefix_pin")
        if self.identity is not None:
            require(prefix is not None, "missing receiver")
        if prefix is not None:
            reconstruct(prefix, self.identity, self.pin)

    def attach(self, runtime, branch: dict) -> None:
        """Restore receipts independently for each fresh receiver arm."""
        require(branch == self.arms[runtime.arm], "changed arm")
        if self.prefix is not None:
            groups, results, filtered, history = reconstruct(
                self.prefix, self.identity, self.pin
            )
            require(ordered_digest(history) == branch["history"], "changed history")
            runtime.groups = groups
            runtime.results = results
            runtime.filtered = filtered
            runtime.ledger.prior = deepcopy(self.prefix["rows"])

    async def stage(self, runtime, req) -> None:
        """Account for the whole serialized request including the actual bound slot."""
        arm = runtime.arm
        require(
            arm not in self.requests and self.arms[arm] == runtime.repair,
            "reused or changed branch",
        )
        runtime.before(req, check_only=True)
        body = parse(req.content)
        n = self.count(req.content)
        limits = runtime.ledger.limits
        require(
            type(n) is int
            and 0 < n <= limits["per_input"]
            and n + body["max_output_tokens"] <= limits["context"],
            "total token budget",
        )
        self.tokens[arm] = n
        if runtime.slot:
            body["input"].pop()
        if self.prefix is not None:
            frozen = parse(self.prefix["turns"][-1][0])
            require(
                ordered_digest({k: v for k, v in body.items() if k != "input"})
                == ordered_digest({k: v for k, v in frozen.items() if k != "input"}),
                "receiver configuration changed",
            )
        self.requests[arm] = (
            ordered_digest(body),
            digest(limits),
            runtime.repair["parent"],
        )
        if len(self.requests) == 3:
            require(len(set(self.requests.values())) == 1, "unequal prepared requests")
            self.ready.set()
        await asyncio.wait_for(self.ready.wait(), timeout=15)

    async def run(self, dispatch: Callable) -> None:
        """Cancel all waiting arms when any preparation fails."""
        async with asyncio.TaskGroup() as tasks:
            for arm, branch in self.arms.items():
                tasks.create_task(dispatch(arm, deepcopy(branch)))
