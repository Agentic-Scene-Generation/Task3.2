"""Signed, synthetic-only CPU ingress for f1_r. It has no model loader or optimizer."""

from __future__ import annotations

import logging
import json
import os
from pathlib import Path
import time
from typing import Literal

from pydantic import Field, TypeAdapter

from ..slow_memory.opsd.schema import Hash, Job, Nat, Record, read
from . import bf16_readonly as ro, bf16_runtime as rt, binding_v2 as b
from .contract import digest, require, sha
from .decision_spans import segment_reply
from .designer_reply import ADD, TERMINAL
from .native_history import Execution, NativeInput, NativeReply, VisitLedger
from .native_replay import Journal, Replay


class ReadPlan(Record):
    """A single precommitted synthetic case, with no proposal or future result."""

    kind: Literal["f1_r"]
    schema_id: Literal["scenersi.f2.synthetic-read.1"]
    owner: Literal["Worker"]
    job: Job
    seed: Nat
    entry: Hash
    source: Hash
    ledger: Hash
    journal: Hash
    control: Hash
    card: Hash
    grant: rt.CardGrant
    request: ro.Reservation


class ReadAllocation(Record):
    job: Job
    kind: Literal["f1_r"]
    device: Literal["synthetic-cpu"]
    deadline: Nat


class ReadApproval(Record):
    purpose: Literal["f1_r"]
    plan: Hash
    allocation: Hash
    signature: str = Field(pattern="^[0-9a-f]{128}$")

    def message(self) -> bytes:
        return f"scenersi.f2.synthetic-read.1/{self.purpose}/{self.plan}/{self.allocation}".encode()


def _file(path: Path, pin: str) -> bytes:
    require(path.resolve() == path and path.is_file(), "read input path")
    raw = path.read_bytes()
    require(sha(raw) == pin, "read input drift")
    return raw


def authorize(tree: Path, job: Job) -> ReadPlan:
    """Verify the independent synthetic R signer, stage and budget before opening inputs."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    require(
        os.environ.get("RELEASE_TREE") == str(tree)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("WORKER_SYNTHETIC_R") == "1",
        "offline R only",
    )
    ctl = tree / "control"
    plan = read(ctl / "PLAN.json", os.environ["PI_PLAN_SHA"], ReadPlan)
    allocation = read(ctl / "ALLOCATION.json", os.environ["PI_ALLOCATION_SHA"], ReadAllocation)
    approval = read(ctl / "APPROVAL.json", os.environ["PI_APPROVAL_SHA"], ReadApproval)
    require(
        approval.plan == plan.pin
        and approval.allocation == allocation.pin
        and job == plan.job == allocation.job
        and plan.request.job == job.pin,
        "R assignment",
    )
    key = (tree.parent / "worker_synthetic_r.pub").read_bytes()
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(
            bytes.fromhex(approval.signature), approval.message()
        )
    except InvalidSignature as exc:
        raise ValueError("R signature") from exc
    now = int(time.time())
    req = plan.request
    require(
        req.start <= now < req.expiry <= allocation.deadline
        and req.expiry - req.start <= 3600
        and 0 < req.max_tokens <= 192,
        "R window",
    )
    require(
        plan.entry == os.environ["PI_ENTRY_SHA"] and plan.source == os.environ["PI_SOURCE_SHA"],
        "R release",
    )
    _file(ctl / "entry.sh", plan.entry)
    source = _file(ctl / "source.sha256", plan.source)
    files = set()
    for line in source.decode().splitlines():
        pin, path = line.split("  ", 1)
        name = tree / path
        require(name.is_relative_to(tree) and path not in files, "R source path")
        _file(name, pin)
        files.add(path)
    require(str(Path(__file__).resolve().relative_to(tree)) in files, "missing R source")
    return plan


def load_input(tree: Path, plan: ReadPlan) -> tuple[NativeInput, b.FrozenSource]:
    """Bind the original message bytes, native journal and declared receiver."""
    d = tree / "private"
    req = plan.request
    ledger = TypeAdapter(VisitLedger).validate_json(
        _file(d / "ledger.json", plan.ledger), strict=True
    )
    journal = Journal.from_bytes(_file(d / "journal.json", plan.journal))
    require(
        ledger.events
        and ledger.events[-1].version == req.current
        and len(ledger.events) + 1 == req.turn
        and req.terminal == TERMINAL.decode(),
        "R prefix",
    )
    cap = NativeInput(
        _file(d / "sdk.json", req.input_pin),
        plan.grant.receiver.tools,
        ledger.events[-1].images,
        ledger,
        journal,
    )
    require(
        req.sampling_sha == NativeReply(plan.seed, capture=cap).pin()
        and req.grant == plan.grant.pin()
        and plan.grant.card == plan.card,
        "R policy",
    )
    source, history = cap.project(
        _file(d / "control.txt", plan.control), _file(d / "card.txt", plan.card)
    )
    require(
        source.pin() == req.source
        and history == req.history
        and req.state_sha == digest(history)
        and req.instance_sha == plan.journal,
        "R history",
    )
    return cap, source


def dispatch(capture: NativeInput, draw: ro.Draw, output: Path) -> Execution:
    """Invoke one original ADD against the verified prefix on a disposable scene."""
    journal = capture.journal
    room = Replay(journal.settings)
    messages = json.loads(capture.wire)["messages"]
    callbacks = iter(journal.writes)
    for i in range(2, len(messages) - 1, 2):
        (call,) = messages[i]["tool_calls"]
        if call["function"]["name"] == ADD:
            previous = next(callbacks)
            room.verify(
                previous,
                call["id"],
                call["function"]["arguments"],
                previous.dispatched,
                messages[i + 1]["content"],
                room.index + 2,
            )
    raw = draw.raw
    parts = segment_reply(
        raw,
        b.FrozenVocabulary(Path(os.environ["WORKER_F2_PROCESSOR"])).recover(draw.ids, raw),
        observed=True,
        terminal=TERMINAL,
        assets=frozenset(a.name for a in journal.settings.assets),
    )
    require(
        [p.kind for p in parts] == ["write", "asset", "x", "y", "yaw"]
        and all(p.reason is None for p in parts),
        "R action",
    )
    args = {}
    for part in parts[1:]:
        value = raw[part.start : part.end]
        if part.kind == "asset":
            args["asset_id"] = value.decode()
        else:
            args[part.kind] = json.loads(value)
    invoked = json.dumps(args)
    result, step = room.invoke(draw.request, invoked)
    with (output / "transition.json").open("xb") as stream:
        stream.write(step.model_dump_json().encode())
    return Execution(draw.pin(), invoked, result)


def run_readonly(tree: Path, job: Job) -> dict:
    """Keep rejected draws and their reason. No CPU fixture can grant an update."""
    from ..slow_memory.opsd.entry_v2 import claim_once
    from .tensor_reader import TensorReader, TinyAttention, fingerprint
    from .tensor_recorder import Recorder

    plan = authorize(tree, job)
    cap, source = load_input(tree, plan)
    req = plan.request
    model = TinyAttention()
    require(plan.grant.receiver.runtime == fingerprint(model), "R receiver")
    root = Path(os.environ["WORKER_F2_PROCESSOR"])
    spec = NativeReply(plan.seed, capture=cap)
    destination = tree / "outputs" / "scenersi" / job.run
    require(destination.resolve() == destination and not destination.exists(), "R output")
    key = digest(
        [req.purpose, req.input_pin, req.family_sha, req.parent_house_sha, req.library_sha]
    )
    claim_once(tree.parent / "worker_cpu_r_claims", key, plan.pin)
    destination.mkdir(mode=0o700, parents=True)
    count = 0
    if not plan.grant.fields:
        reason = "no eligible fields"
    else:
        with Recorder(destination / "read.db", root, req, plan.grant, source, spec) as book:
            reader = TensorReader(
                root,
                model,
                book,
                source.card,
                spec,
                execution=lambda draw: dispatch(cap, draw, destination),
            )
            try:
                result = ro.collect(root, req, req.pin(), source, plan.grant, reader, book)
            except ValueError as exc:
                reason = str(exc)
                if reason not in (
                    "executed pose",
                    "executor rewrite",
                    "executor correction",
                    "missing explicit field",
                    "no eligible segment",
                ) and not reason.startswith("native outcome "):
                    raise
            else:
                count = len(result.pairs[0].rows)
                reason = "synthetic only"
    summary = dict(
        kind=plan.kind,
        run=job.run,
        status="NO_UPDATE",
        reason=reason,
        paired=count,
        trainable=0,
        plan=plan.pin,
    )
    with (destination / "summary.json").open("x") as stream:
        json.dump(summary, stream)
    return summary


def main(run_id: str, plan: str, approval: str, allocation: str) -> int:
    """Accept the reserved command only with an independently authorized CPU release."""
    if (plan, approval, allocation) != (
        "control/PLAN.json",
        "control/APPROVAL.json",
        "control/ALLOCATION.json",
    ):
        return 2
    try:
        job = Job(run=run_id, job=os.environ["ACP_JOB_UID"], worker=os.environ["ACP_WORKER_UID"])
        run_readonly(Path.cwd().resolve(), job)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        logging.getLogger(__name__).error("R unavailable (%s)", type(exc).__name__)
        return 2
    return 0
