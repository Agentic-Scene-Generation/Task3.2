"""Offline Worker boundary. No production trust root, model loader or training path."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Self

from pydantic import Field

from ..slow_memory.opsd import calibration_v2 as calibration
from . import bf16_readonly as ro
from . import bf16_runtime as rt
from . import binding_v2 as b
from . import native_signal as signal
from .add_gate import Index, Pin, StrictRecord
from .contract import EFFECTIVE_SHA, TEMPLATE_SHA, digest, require, sha
from .native_replay import Instance, Transition
from .readonly_entry import ReadPlan

DOMAIN = "worker.synthetic.ingress.1"


class Templates(StrictRecord):
    """Two ordered commitments to one physical file, never alternative pins."""

    file_sha: Literal[TEMPLATE_SHA]
    effective_sha: Literal[EFFECTIVE_SHA]

    @classmethod
    def measure(cls, raw: bytes) -> Self:
        """Check the original before applying exactly one compatibility operation."""
        require(type(raw) is bytes and sha(raw) == TEMPLATE_SHA, "template file")
        return cls(file_sha=sha(raw), effective_sha=sha(raw.removesuffix(b"\n")))


class Target(StrictRecord):
    """Shared subset of pre-action fields, bound to the synthetic processor input."""

    role: Literal["furniture.designer"]
    stage: Literal["furniture"]
    phase: Literal["request_initial_design"]
    policy_sha: Pin
    tools_sha: Pin
    tool_order: tuple[str, ...] = Field(min_length=13, max_length=13)
    template_sha: Literal[EFFECTIVE_SHA]
    history_sha: Pin
    images: tuple[Pin, Pin]
    scene_version: Index
    instances_sha: Pin


class Render(StrictRecord):
    """Commit both the exact wire and the expanded, unpadded input."""

    arm: Literal["N", "P", "Z", "M"]
    wire_sha: Pin
    layout_sha: Pin
    effective_length: Index


class Registration(StrictRecord):
    """C preparation only. The donor supplies a card, never a student reply."""

    domain: Literal["worker.synthetic.ingress.1"]
    donor_precision: Literal["Q8", "BF16"]
    donor_policy: Pin
    templates: Templates
    receiver: rt.Receiver
    target: Target
    renders: tuple[Render, Render, Render, Render]

    def check(self, expected: str) -> None:
        """Compare with the independently retained pre-send registration."""
        self.validate_arms()
        require(sha(self.model_dump_json().encode()) == expected, "registration drift")

    def validate_arms(self) -> None:
        """Require a single BF16 policy with a matched but distinct control."""
        record = Registration.model_validate(self)
        match_receiver(record.target, record.receiver, record.templates)
        require(
            record.donor_precision != "Q8"
            or record.donor_policy != record.receiver.policy,
            "policy alias",
        )
        require(tuple(x.arm for x in record.renders) == calibration.ARMS, "arm order")
        n, p, z, m = record.renders
        require(
            0
            < n.effective_length
            < p.effective_length
            < z.effective_length
            == m.effective_length
            <= 32768
            and len({x.wire_sha for x in record.renders}) == 4
            and len({x.layout_sha for x in record.renders}) == 4,
            "arm evidence",
        )


def match_receiver(target: Target, rx: rt.Receiver, templates: Templates) -> None:
    """Reject wrong roles and fields even for unchecked Pydantic copies."""
    target = Target.model_validate(target)
    rx = rt.Receiver.model_validate(rx)
    templates = Templates.model_validate(templates)
    require(
        target.template_sha == templates.effective_sha == rx.template
        and target.policy_sha == rx.policy
        and target.tools_sha == rx.tools
        and target.images[0] != target.images[1]
        and len(set(target.tool_order)) == 13,
        "receiver drift",
    )


def _target(
    source: b.FrozenSource,
    rx: rt.Receiver,
    templates: Templates,
    version: int,
    instances: str,
) -> Target:
    target = Target(
        role=rt.DESIGNER,
        stage="furniture",
        phase="request_initial_design",
        policy_sha=rx.policy,
        tools_sha=sha(source.tools),
        tool_order=tuple(x["function"]["name"] for x in json.loads(source.tools)),
        template_sha=templates.effective_sha,
        history_sha=sha(source.messages),
        images=tuple(map(sha, source.images)),
        scene_version=version,
        instances_sha=instances,
    )
    match_receiver(target, rx, templates)
    return target


def calibration_inputs(
    root: Path,
    source: b.FrozenSource,
    *,
    expected_source: str,
    target: Target,
    target_pin: str,
    grant: rt.CardGrant,
    grant_pin: str,
) -> Registration:
    """Independently render the C variants and compare them to byte-level injection."""
    grant = rt.CardGrant.model_validate(grant)
    require(
        source.pin() == expected_source
        and not source.reply
        and grant.pin() == grant_pin
        and grant.card == sha(source.card)
        and grant.donor_tools == sha(source.tools),
        "calibration inputs",
    )
    templates = Templates.measure(
        (root / "tokenizer-compat/chat_template.jinja").read_bytes()
    )
    require(
        sha(target.model_dump_json().encode()) == target_pin
        and target
        == _target(
            source,
            grant.receiver,
            templates,
            target.scene_version,
            target.instances_sha,
        ),
        "calibration pre",
    )
    base = b.prepare_views(root, source, expected_source)[0]
    messages = json.loads(source.messages)
    messages[-1]["content"][-3]["text"] += calibration.PROGRAM.decode()
    programmed = replace(source, messages=json.dumps(messages).encode())
    views = (base, *b.prepare_views(root, programmed, programmed.pin()))
    renders = []
    for arm, view in zip(calibration.ARMS, views, strict=True):
        wire = calibration.inject(base.wire, base.byte_offset, arm, source.card)
        require(
            view.wire == wire
            and view.layout.pixels_sha == base.layout.pixels_sha
            and tuple(s.image_sha for s in view.views) == target.images,
            "C render drift",
        )
        renders.append(
            Render(
                arm=arm,
                wire_sha=sha(wire),
                layout_sha=ro._layout(view),
                effective_length=len(view.prompt),
            )
        )
    result = Registration(
        domain=DOMAIN,
        donor_precision=grant.donor_precision,
        donor_policy=grant.donor_policy,
        templates=templates,
        receiver=grant.receiver,
        target=target,
        renders=tuple(renders),
    )
    result.validate_arms()
    return result


class Snapshot(StrictRecord):
    """Stage-specific evidence from an independent synthetic inventory capture."""

    stage: Literal["immediate", "delivery"]
    request: Pin
    version: Index
    instances: tuple[Instance, ...]
    readers: tuple[Pin, Pin]

    def verify(self, stage: str, step: Transition, readers: tuple[str, str]) -> None:
        """Only the no-later-actions fixture is supported. Other deliveries remain unknown."""
        require(
            self.stage == stage
            and self.request == step.call_id
            and self.version == step.version
            and self.instances == step.after
            and self.readers == readers
            and readers[0] != readers[1],
            "snapshot mismatch",
        )


class Boundary(StrictRecord):
    """Sidecar commitments. The original bytes still have to be supplied separately."""

    domain: Literal["worker.synthetic.ingress.1"]
    plan: Pin
    target: Target
    templates: Templates
    receiver: rt.Receiver
    readers: tuple[Pin, Pin]
    request: Pin
    reply_sha: Pin
    dispatch_sha: Pin
    receipt_sha: Pin
    transition_sha: Pin
    recorder_sha: Pin
    origin: Literal["designer"]
    motion: Literal["xy_yaw"]
    immediate_sha: Pin
    delivery_sha: Pin


@dataclass(frozen=True)
class Evidence:
    """Synthetic trust anchors are out of band. No issuer or production key is accepted."""

    boundary: bytes
    immediate: bytes
    delivery: bytes
    boundary_pin: str
    plan_pin: str


def _verify(
    root: Path,
    action: signal.Action,
    plan: ReadPlan,
    source: b.FrozenSource,
    evidence: Evidence,
) -> None:
    record = Boundary.from_bytes(evidence.boundary)
    require(
        sha(evidence.boundary) == evidence.boundary_pin
        and record.plan == evidence.plan_pin == plan.pin
        and record.receiver == plan.grant.receiver,
        "external seal",
    )
    templates = Templates.measure(
        (root / "tokenizer-compat/chat_template.jinja").read_bytes()
    )
    require(
        record.templates == templates
        and source.pin() == plan.request.source
        and record.receiver.tools == plan.grant.donor_tools == sha(source.tools)
        and (
            plan.grant.donor_precision != "Q8"
            or plan.grant.donor_policy != record.receiver.policy
        ),
        "source drift",
    )
    require(
        all(
            (
                action.capture,
                action.sample,
                action.receipt,
                action.transition,
                action.recorder_pin,
            )
        ),
        "missing action",
    )
    step = Transition.from_bytes(action.transition)
    require(
        action.capture.ledger is not None
        and action.capture.ledger.events
        and action.capture.ledger.events[-1].version
        == plan.request.current
        == step.version - 1
        and len(action.capture.ledger.events) + 1 == plan.request.turn
        and plan.request.instance_sha == plan.journal
        and plan.request.state_sha == digest(plan.request.history),
        "history binding",
    )
    target = _target(
        source,
        record.receiver,
        templates,
        step.version - 1,
        digest([obj.model_dump() for obj in step.before]),
    )
    require(
        target == record.target
        and record.request == action.sample.request
        and record.reply_sha == sha(action.sample.reply)
        and record.dispatch_sha == sha(action.receipt.arguments.encode())
        and record.receipt_sha == sha(action.receipt.result.encode())
        and record.transition_sha == sha(action.transition)
        and record.recorder_sha == action.recorder_pin,
        "action material",
    )
    for stage, raw, pin in (
        ("immediate", evidence.immediate, record.immediate_sha),
        ("delivery", evidence.delivery, record.delivery_sha),
    ):
        require(sha(raw) == pin, "snapshot seal")
        Snapshot.from_bytes(raw).verify(stage, step, record.readers)
    require(
        signal.check_action(action, domain=signal.DOMAIN)["status"] == "ATTRIBUTED",
        "unattributed action",
    )


@dataclass(frozen=True)
class Prefix:
    """Only causal, unpadded bytes. No chosen token, outcome, future answer or cache handle."""

    ids: bytes
    positions: bytes
    pixels: bytes
    grid: tuple
    allowed: tuple[int, ...]


Reader = Callable[[Prefix, dict], tuple[float, ...]]


def inspect_fixture(
    root: Path,
    action: signal.Action,
    plan: ReadPlan,
    source: b.FrozenSource,
    evidence: Evidence,
    *,
    domain: str,
    load_fake: Callable[[], Reader],
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Exercise a mock reader after all preflight checks. Never emit scores or authorize updates."""
    require(domain == DOMAIN and math.isfinite(deadline), "synthetic fixtures only")
    plan = ReadPlan.model_validate_json(plan.wire())
    _verify(root, action, plan, source, evidence)
    branches, batches = signal._inputs(root, action, plan, source)
    complete = replace(source, reply=action.sample.reply)
    student, _, teacher = b.rebuild_views(root, complete, complete.pin())
    reply_ids = tuple(row[1] for row in action.sample.trace)
    arms = ("student", "repeat", "applicable")
    positions = {}
    for arm in arms:
        batch = batches[arm]
        view = teacher if arm == "applicable" else student
        n = len(batch.view.prompt)
        require(
            batch.view == view
            and len(batch.ids) == len(batch.positions) == n + len(action.sample.trace)
            and batch.view.layout.attention == (1,) * len(batch.ids)
            and len(action.sample.trace) <= plan.request.max_tokens,
            "effective length",
        )
        require(
            str(batch.ids.dtype) == str(batch.positions.dtype) == "torch.int64"
            and tuple(batch.ids.tolist())
            == tuple(248056 if x is None else x for x in view.prompt) + reply_ids
            and tuple(map(tuple, batch.positions.tolist()))
            == view.coordinates + view.layout.reply_coordinates
            and str(batch.pixels.dtype) == "torch.float32"
            and sha(batch.pixels.numpy().tobytes()) == view.layout.pixels_sha,
            "materialized tensor drift",
        )
        positions[arm] = tuple(n + br.offset - 1 for br in branches)
    require(clock() < deadline, "expired preflight")
    reader = load_fake()
    outputs = {}
    calls = 0
    for arm in arms:
        batch = batches[arm]
        pixels = batch.pixels.numpy().tobytes()
        rows = []
        for branch, pos in zip(branches, positions[arm], strict=True):
            prefix = Prefix(
                batch.ids[: pos + 1].numpy().tobytes(),
                batch.positions[: pos + 1].numpy().tobytes(),
                pixels,
                batch.view.layout.grid,
                branch.allowed,
            )
            require(clock() < deadline, "expired before read")
            cache = {}
            try:
                row = reader(prefix, cache)
                require(clock() < deadline, "expired after read")
                require(
                    type(row) is tuple
                    and len(row) == len(branch.allowed)
                    and all(type(x) is float and math.isfinite(x) for x in row),
                    "reader output",
                )
                rows.append(row)
                calls += 1
            finally:
                cache.clear()
        outputs[arm] = tuple(rows)
        if arm == "repeat":
            require(outputs[arm] == outputs["student"], "repeat drift")
    return {
        "status": "SYNTHETIC_ONLY",
        "calls": calls,
        "positions": positions,
        "effective": {k: len(batches[k].view.prompt) for k in arms},
        "offsets": tuple(br.offset for br in branches),
        "delivery_safe": None,
        "trainable": 0,
        "paired": 0,
    }
