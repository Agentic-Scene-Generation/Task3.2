"""Offline action attribution. No score, label, safety approval or training interface."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .contract import digest, require, sha
from .designer_reply import ADD, TERMINAL
from .native_history import Execution, NativeExecution, NativeInput
from .native_replay import Transition


@dataclass(frozen=True)
class Sample:
    """Inputs from the independent sampler, never inferred from a transition."""

    request: str
    draw_pin: str
    reply: bytes
    trace: tuple
    selected: tuple[int, ...]

    def proposal(self) -> str:
        """Independently transcribe the exact four-field SINGLE_ADD grammar."""
        pattern = b"</think>\n<tool_call>\n<function=" + ADD.encode() + b">\n"
        keys = ("asset_id", "x", "y", "yaw")
        for key in keys:
            pattern += b"<parameter=" + key.encode() + rb">\n([^<>\n]+)\n</parameter>\n"
        pattern += b"</function>\n</tool_call>" + re.escape(TERMINAL)
        match = re.fullmatch(pattern, self.reply)
        require(match is not None, "original reply")
        asset, x, y, yaw = match.groups()
        return json.dumps(
            {
                "asset_id": asset.decode(),
                "x": json.loads(x),
                "y": json.loads(y),
                "yaw": json.loads(yaw),
            },
            allow_nan=False,
        )


def binding(cap: NativeInput, sample: Sample, receipt: Execution, payload: bytes) -> dict:
    """Check all independent joins before committing the recorder's sidecar."""
    require(
        isinstance(receipt, NativeExecution)
        and cap.journal is not None
        and cap.ledger is not None
        and cap.ledger.events,
        "missing callback",
    )
    require(
        sample.trace and sample.reply and receipt.arguments and receipt.result,
        "incomplete evidence",
    )
    step = Transition.from_bytes(payload)
    require(receipt.transition_sha == sha(payload), "transition bytes")
    require(sample.request and sample.request == receipt.call_id == step.call_id, "call id")
    require(sample.draw_pin and sample.draw_pin == receipt.draw_pin, "draw pin")
    require(step.original == sample.proposal() and not step.default_yaw, "original proposal")
    require(step.dispatched == receipt.arguments, "dispatch bytes")
    require(
        step.version == cap.ledger.events[-1].version + 1 == len(cap.journal.writes) + 2,
        "current version",
    )
    require(
        sample.selected == tuple(sorted(set(sample.selected)))
        and all(
            type(i) is int
            and 0 <= i < len(sample.trace)
            and sample.trace[i][2] in ("asset", "x", "y", "yaw")
            and sample.trace[i][3] > 1
            for i in sample.selected
        ),
        "choice mask",
    )
    cfg = cap.journal.settings
    return {
        "schema": "worker.attribution.1",
        "request": sample.request,
        "draw": sample.draw_pin,
        "reply": sha(sample.reply),
        "trace": digest(sample.trace),
        "selected": list(sample.selected),
        "wire": sha(cap.wire),
        "ledger": digest(asdict(cap.ledger)),
        "journal": sha(cap.journal.model_dump_json().encode()),
        "transition": sha(payload),
        "original": sha(step.original.encode()),
        "dispatched": sha(receipt.arguments.encode()),
        "result": sha(receipt.result.encode()),
        "before": digest([obj.model_dump() for obj in step.before]),
        "after": digest([obj.model_dump() for obj in step.after]),
        "version": step.version,
        "implementation": cfg.implementation,
        "xy_std": cfg.xy_std,
        "yaw_std": cfg.yaw_std,
    }


def record(path: Path, cap: NativeInput, sample: Sample, receipt: Execution) -> dict:
    """A missing or inconsistent sidecar cannot grant or change the strict decision."""
    try:
        require(not path.is_symlink(), "linked transition")
        return binding(cap, sample, receipt, path.read_bytes())
    except (OSError, ValueError, TypeError, IndexError) as exc:
        return {"unknown": type(exc).__name__, "request": sample.request}


@dataclass(frozen=True)
class Audit:
    """None means unknown. Candidate offsets are diagnostic, never scored."""

    unchanged: bool | None = None
    replayed: bool | None = None
    fallback: str | None = None
    rewrite: bool | None = None
    delivery_safe: bool | None = None
    lift: tuple[float, ...] = ()
    candidates: tuple[int, ...] = ()
    reason: str = "missing evidence"


def audit(
    cap: NativeInput,
    sample: Sample,
    receipt: Execution,
    payload: bytes | None,
    recorder_pin: str | None,
) -> Audit:
    """Reopen the recorded binding, then replay the exact SDK call in a disposable room."""
    if not payload or not recorder_pin or not sample or not receipt or not cap:
        return Audit()
    try:
        link = binding(cap, sample, receipt, payload)
        require(digest(link) == recorder_pin, "recorder seal")
        room = cap.restore(observe=True)
        room.checks.clear()
        # Replay what reached the SDK, even when a controller changed the proposal.
        result, actual = room.invoke(sample.request, receipt.arguments)
        require(result == receipt.result, "receipt bytes")
        original = sample.proposal()
        expected = actual.model_copy(update={"original": original})
        require(expected.model_dump_json().encode() == payload, "snapshot replay")
        require([k for k, _ in room.checks[:2]] == ["lift", "lift"], "grounding checks")
        same = original == receipt.arguments
        branches = room.checks[2:]
        normal = [("wall", True), ("opening", True)]
        if branches == normal:
            fallback = "none"
        elif branches == [("wall", False), *normal]:
            fallback = "wall"
        elif branches == [
            ("wall", True), ("opening", False), ("opening", True), ("wall", True)
        ] and all(type(ok) is bool for _, ok in branches):
            # The base footprint must pass after the opening fallback.
            # A rewritten dispatch is replayable but not the proposed action.
            fallback = "opening" if same else None
        else:
            return Audit(reason="unknown controller path")
        return Audit(
            unchanged=same,
            replayed=True,
            fallback=fallback,
            rewrite=not same,
            lift=tuple(float(v) for _, v in room.checks[:2]),
            candidates=sample.selected if same and fallback == "none" else (),
            reason="verified",
        )
    except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
        return Audit(reason=str(exc) if type(exc) is ValueError else type(exc).__name__)
