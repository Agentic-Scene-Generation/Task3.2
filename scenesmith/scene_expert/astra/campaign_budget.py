"""Four non-borrowable partitions of one Astra budget.

The durable journal is shared by every job in a campaign. Each reservation
and settlement also enters the original per-arm Ledger, in one SQLite
transaction (attached rollback journals on one lock-capable filesystem).
A pending request fences *all* writers, including after process death.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from .responses_wire import MODEL, Ledger, digest, parse, require, validate_body

STOP = 1797739200  # 2026-12-20 12:00 Asia/Shanghai
SAFETY = 300
TARGET_CLOSE = STOP - 18 * 3600  # 12/19 18:00, latest *new* full campaign
Arm = Literal["X", "Y", "M", "P"]
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}$")]
Pin = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Frozen(BaseModel):
    """Strict data received at an authority boundary."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False
    )


class Prices(Frozen):
    """Integers in billing subunits per block, including image and reasoning usage."""

    currency: Name
    units_per_currency: PositiveInt
    block: PositiveInt
    input_price: PositiveInt
    cached_price: NonNegativeInt
    output_price: PositiveInt
    extras: NonNegativeInt
    all_charges_covered: Literal[True]

    def charge(self, i: int, o: int, c: int) -> int:
        """Round up the request charge including its fixed surcharge."""
        require(0 <= c <= i and o >= 0, "bad usage")
        raw = (i - c) * self.input_price + c * self.cached_price + o * self.output_price
        return (raw + self.block - 1) // self.block + self.extras

    def worst(self, i: int, o: int) -> int:
        """The cost before rounding is affine in the cached fraction."""
        return max(self.charge(i, o, 0), self.charge(i, o, i))


class UsageMeter(Frozen):
    """Count provider tokens under an independently approved usage envelope."""

    basis: Literal["owner_authorized_usage"]
    currency: Literal["TOKENS"]
    units_per_currency: Literal[1]
    authorization: Pin
    usd_budget: PositiveInt
    usd_cost: None

    def charge(self, i: int, o: int, c: int) -> int:
        """Include cached inputs once. No dollar conversion is implied."""
        require(0 <= c <= i and o >= 0, "bad usage")
        return i + o

    def worst(self, i: int, o: int) -> int:
        return self.charge(i, o, 0)


class Capacity(Frozen):
    """Independent limits on calls, inputs, outputs and money."""

    requests: NonNegativeInt
    input: NonNegativeInt
    output: NonNegativeInt
    cost: NonNegativeInt


class Segment(Frozen):
    """One full reservation, independent of earlier realized savings."""

    run: Name
    roles: dict[Name, PositiveInt] = Field(min_length=1)
    per_input: PositiveInt
    per_output: PositiveInt
    seconds: PositiveInt = Field(le=14400)
    start_seconds: PositiveInt
    flush_seconds: PositiveInt
    request_seconds: PositiveInt = Field(ge=90)

    def reserve(self, price: Prices | UsageMeter) -> Capacity:
        """Hold each role's worst possible calls for the whole segment."""
        n = sum(self.roles.values())
        return Capacity(
            requests=n,
            input=n * self.per_input,
            output=n * self.per_output,
            cost=n * price.worst(self.per_input, self.per_output),
        )


class Campaign(Frozen):
    """Signed once for the entire project allocation, never per subprocess."""

    project: Name
    campaign_id: Name
    model: Literal["gpt-6.3-astra"]
    returned_model: Name
    prices: Prices | UsageMeter
    available: Capacity
    other_reservations: Capacity
    quota_end: PositiveInt
    grant_end: PositiveInt
    segments: dict[Arm, Segment]
    mode: Literal["full", "decisions", "prefix_pair"]
    handoff_seconds: NonNegativeInt
    queue_seconds: NonNegativeInt

    @property
    def order(self) -> tuple[str, ...]:
        return ("X", "Y", "M", "P") if self.mode != "decisions" else ("M", "P")

    @property
    def end(self) -> int:
        return min(STOP, self.quota_end, self.grant_end)

    @model_validator(mode="after")
    def check(self) -> Campaign:
        """Reserve the entire path before the first request."""
        if isinstance(self.prices, UsageMeter):
            require(
                self.mode == "prefix_pair" and self.prices.usd_budget <= 10000,
                "usage scope",
            )
        else:
            require(self.prices.currency != "TOKENS", "reserved usage denomination")
        require(
            self.model == MODEL and set(self.segments) == set(self.order),
            "incomplete reservation",
        )
        require(
            len({s.run for s in self.segments.values()}) == len(self.segments),
            "duplicate run",
        )
        m, p = self.segments["M"], self.segments["P"]
        require(
            m.model_dump(exclude={"run"}) == p.model_dump(exclude={"run"}),
            "unequal arms",
        )
        if self.mode in ("decisions", "prefix_pair"):
            require(m.roles == {"designer": 1} and 2 * m.seconds <= 1800, "short mode")
        if self.mode == "prefix_pair":
            for a in ("X", "Y"):
                roles = self.segments[a].roles
                require(
                    {"designer", "planner", "critic", "task_compiler", "global_planner"}
                    <= roles.keys(),
                    "missing cold role",
                )
            require(
                self.segments["X"].model_dump(exclude={"run"})
                == self.segments["Y"].model_dump(exclude={"run"}),
                "unequal cold limits",
            )
        if self.mode != "decisions":
            require(self.handoff_seconds >= 8 * 3600, "missing handoff window")
        for s in self.segments.values():
            require(
                s.start_seconds + s.request_seconds + s.flush_seconds + SAFETY
                < s.seconds,
                "no room for finalization",
            )
        held = [s.reserve(self.prices) for s in self.segments.values()]
        for k, cap in self.available.model_dump().items():
            require(
                sum(getattr(h, k) for h in held) + getattr(self.other_reservations, k)
                <= cap,
                "campaign " + k,
            )
        return self


class Window(Frozen):
    """Independent per-job clock and identity."""

    arm: Arm
    run: Name
    job: Name
    worker: Name
    allocation: Pin
    started: PositiveInt
    job_end: PositiveInt
    approval_end: PositiveInt


def _read(db: sqlite3.Connection) -> list[dict]:
    return [
        parse(x[0])
        for x in db.execute("SELECT body FROM campaign.entries ORDER BY seq")
    ]


def _append(db: sqlite3.Connection, **row: object) -> None:
    db.execute(
        "INSERT INTO campaign.entries(body) VALUES(?)",
        (json.dumps(row, allow_nan=False),),
    )


def _held(rows: list[dict]) -> dict | None:
    pending = None
    for r in rows:
        if r["kind"] == "sent":
            require(pending is None, "overlapping requests")
            pending = r
        elif r["kind"] == "settled":
            require(
                pending and r["arm"] == pending["arm"] and r["seq"] == pending["seq"],
                "settlement mismatch",
            )
            pending = None
    return pending


class CampaignLedger(Ledger):
    """Serial journal owner. Network transport must use the sealed body and deadline."""

    def __init__(
        self,
        root: Path,
        plan: Campaign,
        window: Window,
        *,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self.root = root.resolve(strict=True)
        self.plan, self.window = plan, window
        self.pin = digest(plan.model_dump())
        self.seg = s = plan.segments[window.arm]
        self.clock, self.monotonic = clock, monotonic
        self.initial = (clock(), monotonic())
        require(
            s.run == window.run and window.started <= self.initial[0],
            "wrong allocation",
        )
        self.end = min(
            plan.end, window.job_end, window.approval_end, window.started + s.seconds
        )
        self.path = self.root / window.arm / "wire.db"
        self.path.parent.mkdir(exist_ok=True, mode=0o700)
        require(
            self.path.parent.resolve() == self.path.parent
            and not self.path.is_symlink(),
            "unsafe arm path",
        )
        self.shared = self.root / "campaign.db"
        require(not self.shared.is_symlink(), "unsafe campaign path")
        # Never replace a missing journal with fresh allowance.
        if not self.shared.exists():
            require(
                window.arm == plan.order[0] and not any(root.glob("*/wire.db")),
                "missing campaign journal",
            )
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS campaign.entries(seq INTEGER PRIMARY KEY,body TEXT)"
            )
            rows = _read(db)
            if not rows:
                require(
                    not any(
                        p != self.path or p.stat().st_size
                        for p in self.root.glob("*/wire.db")
                    ),
                    "lost campaign journal",
                )
                require(window.arm == plan.order[0], "wrong first arm")
                _append(db, kind="open", pin=self.pin, at=self.initial[0])
                rows = _read(db)
            require(rows[0]["pin"] == self.pin, "budget changed")
            prior = [r["arm"] for r in rows if r["kind"] == "closed"]
            require(tuple(prior) == plan.order[: len(prior)], "invalid order")
            active = [
                r for r in rows if r["kind"] == "start" and r["arm"] == window.arm
            ]
            if active:
                require(
                    len(active) == 1 and active[0]["window"] == window.model_dump(),
                    "changed worker",
                )
            else:
                require(
                    len(prior) < len(plan.order)
                    and window.arm == plan.order[len(prior)]
                    and not _held(rows)
                    and not any(r["kind"] == "stop" for r in rows),
                    "unclosed previous arm",
                )
                now = self.now(rows)
                if plan.mode == "prefix_pair":
                    remaining_wall = {"X": 30600, "Y": 16200, "M": 1800, "P": 900}[
                        window.arm
                    ]
                    require(
                        now
                        + remaining_wall
                        + plan.queue_seconds
                        + SAFETY
                        + (plan.handoff_seconds if window.arm == "X" else 0)
                        < min(plan.end, TARGET_CLOSE),
                        "late prefix start",
                    )
                if plan.mode == "full" and window.arm == "X":
                    require(
                        now
                        + 16 * 3600
                        + plan.handoff_seconds
                        + plan.queue_seconds
                        + SAFETY
                        < min(plan.end, TARGET_CLOSE),
                        "late full start",
                    )
                remaining = sum(
                    plan.segments[a].seconds for a in plan.order[len(prior) + 1 :]
                )
                require(
                    window.started + s.seconds <= window.job_end
                    and now
                    + s.start_seconds
                    + s.request_seconds
                    + s.flush_seconds
                    + SAFETY
                    < self.end
                    and window.started
                    + s.seconds
                    + remaining
                    + plan.queue_seconds
                    + (
                        plan.handoff_seconds
                        if plan.mode != "prefix_pair" or window.arm == "X"
                        else 0
                    )
                    + SAFETY
                    < plan.end
                    and window.started + s.seconds <= window.approval_end,
                    "insufficient campaign time",
                )
                _append(
                    db, kind="start", arm=window.arm, window=window.model_dump(), at=now
                )
        # The shared ledger validates integer weights. In usage mode one input
        # or output counts as one token, including a cached input exactly once.
        weights = (
            dict(input_price=1, output_price=1, cached_price=1, extras=0)
            if isinstance(plan.prices, UsageMeter)
            else {}
        )
        super().__init__(
            self.path,
            {
                **s.reserve(plan.prices).model_dump(),
                **plan.prices.model_dump(),
                **weights,
                **s.model_dump(),
                "returned_model": plan.returned_model,
            },
        )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("ATTACH DATABASE ? AS campaign", (str(self.shared),))
            for name in ("main", "campaign"):
                require(
                    db.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] == "delete",
                    "rollback journal required",
                )
                db.execute(f"PRAGMA {name}.synchronous=FULL")
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def cost(self, i: int, o: int, c: int) -> int:
        return self.plan.prices.charge(i, o, c)

    def now(self, rows: list[dict]) -> float:
        """Use elapsed time as a second bound and reject rollback across restarts."""
        wall = self.clock()
        elapsed = self.monotonic() - self.initial[1]
        require(
            math.isfinite(wall)
            and elapsed >= 0
            and wall >= rows[-1]["at"]
            and wall >= self.initial[0],
            "clock rollback",
        )
        return max(wall, self.initial[0] + elapsed)

    def audit(self, db: sqlite3.Connection) -> list[dict]:
        """Reconcile every durable arm, including already closed segments."""
        rows = _read(db)
        require(
            rows and rows[0]["pin"] == self.pin == digest(self.plan.model_dump()),
            "campaign drift",
        )
        for start in (r for r in rows if r["kind"] == "start"):
            arm = start["arm"]
            if arm == self.window.arm:
                stream = self.records(db)
            else:
                path = self.root / arm / "wire.db"
                require(path.is_file() and path.resolve() == path, "missing arm")
                with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as other:
                    stream = self.records(other)
            expected = [
                r["local"] for r in rows if r.get("arm") == arm and "local" in r
            ]
            require(
                expected
                == [
                    digest(r)
                    for r in stream
                    if r["kind"] in ("sent", "settled", "stop")
                ],
                "journal divergence",
            )
        return rows

    def _allowed(self, rows: list[dict]) -> None:
        require(
            not _held(rows)
            and not any(
                r["kind"] == "stop"
                or (r["kind"] == "closed" and r["arm"] == self.window.arm)
                for r in rows
            ),
            "campaign stopped or pending",
        )
        require(
            self.now(rows) + self.seg.request_seconds + self.seg.flush_seconds + SAFETY
            < self.end,
            "request crosses deadline",
        )

    def reserve(self, body: dict, identity: dict, *, check_only: bool = False) -> int:
        """The caller must supply the digest of the exact outgoing bytes."""
        require(
            (identity["run"], identity["arm"]) == (self.window.run, self.window.arm)
            and len(identity["wire_sha"]) == 64,
            "unbound request",
        )
        validate_body(body, self.seg.per_output)
        if check_only:
            with self.transaction() as db:
                self._allowed(self.audit(db))
        return super().reserve(body, identity, check_only=check_only)

    def log(self, db: sqlite3.Connection, kind: str, **data: object) -> None:
        if kind in ("sent", "settled", "stop"):
            rows = self.audit(db)
            t = self.now(rows) if kind == "sent" else max(rows[-1]["at"], self.clock())
            record = {
                "arm": self.window.arm,
                "at": t,
                "kind": kind,
                "local": digest(dict(kind=kind, **data)),
            }
            if kind == "sent":
                self._allowed(rows)
                require(
                    not any(
                        r.get("wire") == data["wire_sha"]
                        and r["arm"] == self.window.arm
                        and r["decision"] == data["decision"]
                        for r in rows
                    ),
                    "duplicate request",
                )
                record.update(
                    seq=data["seq"],
                    wire=data["wire_sha"],
                    role=data["role"],
                    decision=data["decision"],
                    cap=data["cap"],
                    reserved=data["reserved"],
                    deadline=t + self.seg.request_seconds,
                )
            elif kind == "settled":
                pending = _held(rows)
                require(
                    pending
                    and (pending["arm"], pending["seq"])
                    == (self.window.arm, data["seq"])
                    and not any(r.get("response") == data["response"] for r in rows),
                    "foreign settlement",
                )
                record.update(
                    {
                        k: data[k]
                        for k in (
                            "seq",
                            "response",
                            "model",
                            "input",
                            "output",
                            "cached",
                            "cost",
                            "response_sha",
                        )
                    }
                )
            _append(db, **record)
        super().log(db, kind, **data)

    def sending(self, seq: int, raw: bytes) -> float:
        """Last check at the writer, after persistent reservation and before dispatch."""
        from .responses_wire import sha

        with self.transaction() as db:
            rows = self.audit(db)
            pending = _held(rows)
            require(
                pending
                and pending["arm"] == self.window.arm
                and pending["seq"] == seq
                and pending["wire"] == sha(raw)
                and rows[-1]["kind"] == "sent",
                "unbound or repeated send",
            )
            now = self.now(rows)
            require(
                now < pending["deadline"]
                and pending["deadline"] + SAFETY + self.seg.flush_seconds < self.end,
                "egress closed",
            )
            _append(db, kind="dispatch", arm=self.window.arm, seq=seq, at=now)
            return pending["deadline"] - now

    def settle(
        self, seq: int, reply: dict, usage: tuple, server_id: str | None, calls: list
    ) -> None:
        """Keep uncertain or untrusted replies outstanding. Never retry automatically."""
        with self.transaction() as db:
            rows = self.audit(db)
            pending = _held(rows)
            require(
                pending
                and rows[-1]["kind"] == "dispatch"
                and pending["arm"] == self.window.arm
                and pending["seq"] == seq,
                "missing dispatch",
            )
            require(self.now(rows) < pending["deadline"], "late response")
            require(
                reply["model"] == self.plan.returned_model, "unexpected model revision"
            )
            metered = reply["usage"]
            require(
                usage
                == (
                    metered["input_tokens"],
                    metered["output_tokens"],
                    metered["input_tokens_details"]["cached_tokens"],
                )
                and all(type(i) is int and i >= 0 for i in usage)
                and usage[2] <= usage[0]
                and metered["total_tokens"] == usage[0] + usage[1],
                "meter drift",
            )
        super().settle(seq, reply, usage, server_id, calls)

    def selection_only(self, calls: list[str], reason: str, raw_pin: str) -> None:
        """Account for a complete, acknowledged choice with no execution at all."""
        with self.transaction() as db:
            log = self.audit(db)
            rows = self.records(db)
            done = [r for r in rows if r["kind"] == "settled"]
            require(
                self.plan.mode == "prefix_pair"
                and self.window.arm in ("M", "P")
                and not _held(log)
                and len(done) == 1
                and done[0]["calls"] == calls
                and len(calls) == len(set(calls))
                and done[0]["response_sha"] == raw_pin
                and [r["response"] for r in rows if r["kind"] == "sdk"]
                == [done[0]["response"]]
                and not any(
                    r["kind"] in ("stop", "executing", "executed", "selected")
                    for r in rows
                )
                and reason
                in (
                    "no_call",
                    "unverified_tool",
                    "indivisible_group",
                    "unsafe_arguments",
                )
                and (not calls) == (reason == "no_call")
                and (len(calls) > 1) == (reason == "indivisible_group")
                and not any(
                    r["kind"] in ("stop", "closed") and r["arm"] == self.window.arm
                    for r in log
                ),
                "unreconciled selection",
            )
            self.log(
                db,
                "selected",
                seq=done[0]["seq"],
                calls=calls,
                reason=reason,
                response_sha=raw_pin,
            )

    def close_prefix(self, proof: str, point: str) -> None:
        """Close an acknowledged Y prefix without fabricating its parent tool return."""
        with self.transaction() as db:
            rows = self.audit(db)
            local = self.records(db)
            done = [r for r in local if r["kind"] == "settled"]
            cut = [r for r in local if r["kind"] == "cut"]
            executed = [r["call_id"] for r in local if r["kind"] == "executed"]
            require(
                len(proof) == len(point) == 64
                and self.window.arm == "Y"
                and self.plan.mode == "prefix_pair"
                and done
                and not _held(rows)
                and not any(r["kind"] == "stop" for r in rows)
                and not any(r["kind"] == "closed" and r["arm"] == "Y" for r in rows)
                and not any(r.get("slot_sha") or r.get("delivery_sha") for r in local)
                and [r["response"] for r in done]
                == [r["response"] for r in local if r["kind"] == "sdk"]
                and len(cut) <= 1
                and all(
                    r["point"] == point
                    and r["tool"] in ("request_initial_design", "request_design_change")
                    and any(
                        t["kind"] == "executing"
                        and t["call_id"] == r["call_id"]
                        and t["seq"] == r["seq"]
                        and t["name"] == r["tool"]
                        for t in local
                    )
                    and any(
                        t["kind"] == "sent"
                        and t["seq"] == r["seq"]
                        and t["stage"] == "furniture"
                        and t["role"] == "planner"
                        for t in local
                    )
                    for r in cut
                )
                and sorted(c for r in done for c in r["calls"])
                == sorted(executed + [r["call_id"] for r in cut])
                and [r["point"] for r in local if r["kind"] == "prefix_captured"]
                == [point],
                "unsound Y boundary",
            )
            now = self.now(rows)
            require(now + SAFETY < self.end, "expired prefix")
            _append(
                db,
                kind="closed",
                arm="Y",
                proof=proof,
                at=now,
                cut=len(cut),
                point=point,
            )

    def _clean(self, db: sqlite3.Connection) -> bool:
        rows = self.records(db)
        replies = [r for r in rows if r["kind"] == "settled"]
        return (
            bool(replies)
            and sorted(r["response"] for r in replies)
            == sorted(r["response"] for r in rows if r["kind"] == "sdk")
            and sorted(c for r in replies for c in r["calls"])
            == sorted(
                [r["call_id"] for r in rows if r["kind"] == "executed"]
                + [c for r in rows if r["kind"] == "selected" for c in r["calls"]]
            )
        )

    def close_segment(self, proof: str) -> None:
        """Close only after a reconciled, fully acknowledged segment and its audit."""
        require(len(proof) == 64 and self.report()["clean"], "incomplete segment")
        with self.transaction() as db:
            rows = self.audit(db)
            require(
                not _held(rows)
                and not any(
                    r["kind"] == "stop"
                    or (r.get("arm") == self.window.arm and r["kind"] == "closed")
                    for r in rows
                ),
                "cannot close",
            )
            require(self._clean(db), "unreconciled wire log")
            if self.plan.mode == "prefix_pair" and self.window.arm in ("M", "P"):
                stream = self.records(db)
                require(
                    sum(r["kind"] in ("selected", "executed") for r in stream) == 1,
                    "missing decision terminal",
                )
            now = self.now(rows)
            require(now + SAFETY < self.end, "expired job")
            _append(db, kind="closed", arm=self.window.arm, proof=proof, at=now)

    def proof(self, arm: Arm) -> str:
        """A successor has to consume the exact sealed predecessor artifact."""
        with self.transaction() as db:
            rows = self.audit(db)
            (pin,) = (
                r["proof"] for r in rows if r["kind"] == "closed" and r["arm"] == arm
            )
        return pin

    def balance(self) -> dict:
        """Redacted weekly totals and unused reservations. No second debit on settle."""
        with self.transaction() as db:
            rows = self.audit(db)
        pending = _held(rows)
        by_arm = {}
        for arm in self.plan.segments:
            done = [r for r in rows if r["kind"] == "settled" and r["arm"] == arm]
            by_arm[arm] = dict(
                requests=len(done),
                **{
                    k: sum(r[k] for r in done)
                    for k in ("input", "output", "cached", "cost")
                },
            )
            by_arm[arm]["closed"] = any(
                r["kind"] == "closed" and r["arm"] == arm for r in rows
            )
        return {
            "campaign": self.pin,
            "arms": by_arm,
            "pending_unknown": int(pending is not None),
            "pending_cost": pending["reserved"] if pending else 0,
            "stopped": any(r["kind"] == "stop" for r in rows),
            "chain": digest(rows),
        }
