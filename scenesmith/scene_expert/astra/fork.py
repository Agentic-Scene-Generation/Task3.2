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
        self.started = {}
        self.proposal = None
        view = fork.get("view", {})
        if view.get("action") == "move":
            chosen = view["choices"][fork["rank"]["selected"]]
            require(
                fork["rank"]["selected"] == view["program"]
                and digest(view["choices"]) == view["frozen"] == fork["rank"]["frozen"],
                "unfrozen move",
            )
            self.proposal = digest(chosen["args"])
        self.followups = {}
        self.tokens = {}
        self.identity = deepcopy(fork.get("receiver"))
        self.pin = fork.get("prefix_pin")
        if self.identity is not None:
            require(prefix is not None, "missing receiver")
        if prefix is not None:
            reconstruct(prefix, self.identity, self.pin)

    def proposal_for(self, arm: str) -> str | None:
        """Ordinary forks admit only the same program proposal for both arms."""
        return self.proposal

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
        require(self.arms[arm] == runtime.repair, "changed branch")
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
        # Only the first calls synchronize across H/P/M. Allow one offline
        # continuation after the checked tool, never a second decision or slot.
        if runtime.repair_seen:
            require(
                arm in self.started
                and arm not in self.followups
                and self.ready.is_set()
                and runtime.mock,
                "reused or changed branch",
            )
            owner, size, settings, initial_seq = self.started[arm]
            history = body["input"]
            require(
                owner is runtime
                and ordered_digest({k: v for k, v in body.items() if k != "input"})
                == settings
                and ordered_digest(history[:size]) == runtime.repair["history"]
                and len(history) > size,
                "drifted follow-up",
            )
            # Runtime.before already checked ordered group and tool result digests.
            # Require exactly its own new response group and all native receipts.
            group = runtime.groups.get(history[size].get("id"))
            require(
                group
                and group[1] == initial_seq + 1
                and self.proposal_for(arm)
                and len(group[3]) == 1
                and len(history) - size == len(group[2]) + len(group[3])
                and all(
                    runtime.calls[cid]
                    == (group[1], "move_furniture_tool", self.proposal_for(arm))
                    and cid in runtime.results
                    for cid in group[3]
                ),
                "unlinked follow-up",
            )
            self.followups[arm] = dict(body=ordered_digest(body), tokens=n)
            return
        require(arm not in self.requests, "reused or changed branch")
        self.tokens[arm] = n
        if runtime.slot:
            body["input"].pop()
        self.started[arm] = (
            runtime,
            len(body["input"]),
            ordered_digest({k: v for k, v in body.items() if k != "input"}),
            max((group[1] for group in runtime.groups.values()), default=0),
        )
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
        try:
            async with asyncio.TaskGroup() as tasks:
                for arm, branch in self.arms.items():
                    tasks.create_task(dispatch(arm, deepcopy(branch)))
        finally:
            self.started.clear()
