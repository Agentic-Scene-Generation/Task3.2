"""Read frozen joint-placement geometry. No model, verifier or training authority.

The reader accepts complete upright rectangular floor footprints in one metric
room frame. The caller is responsible for authenticating the source snapshots,
the exact footprint representation and the semantic obligations before use.
Unsupported geometry must stay unknown. No inferred boxes from object names.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .experience_v2 import (
    Identifier,
    Pose,
    Record,
    Sha,
    WitnessPlan,
    compare,
    digest,
    protection_status,
    same_pose,
)

Length = Annotated[float, Field(gt=0)]
Size = tuple[Length, Length]
Arm = Literal["N", "P", "Z", "M"]
_METRIC = digest(
    b"upright-rect.v1;metres;degrees;closed-room;interior-overlap;zero-tolerance"
)


class Part(Record):
    """One required instance role, asset and full local footprint dimensions."""

    key: Identifier
    asset: Identifier
    size: Size


class Box(Part):
    """Footprint center in metres and CCW yaw in degrees. z is base above floor."""

    pose: Pose
    z: float
    roll: float
    pitch: float

    @model_validator(mode="after")
    def _planar(self) -> Self:
        if self.z or math.remainder(self.roll, 360) or math.remainder(self.pitch, 360):
            raise ValueError("unsupported support plane or tilt")
        return self

    @property
    def part(self) -> Part:
        """Identity without the observed pose."""
        return Part(key=self.key, asset=self.asset, size=self.size)


def _yaw(deg: float) -> float:
    angle = math.remainder(deg, 360)
    return 180.0 if angle == -180 else angle or 0.0


def _axes(box: Box) -> tuple[tuple[float, float], tuple[float, float]]:
    # Quadrantal rotations must not grow a rectangle by an extra ulp.
    angle = _yaw(box.pose[2])
    quadrant = round(angle / 90)
    rest = angle - 90 * quadrant
    c, s = math.cos(math.radians(rest)), math.sin(math.radians(rest))
    x, y = ((c, s), (-s, c), (-c, -s), (s, -c))[quadrant % 4]
    return (x, y), (-y, x)


def _radius(box: Box, axis: tuple[float, float]) -> float:
    return sum(
        0.5 * width * abs(axis[0] * x + axis[1] * y)
        for width, (x, y) in zip(box.size, _axes(box), strict=True)
    )


def _gap(a: Box, b: Box) -> float:
    """Largest separating-axis gap. A negative value means interior overlap."""
    dx, dy = a.pose[0] - b.pose[0], a.pose[1] - b.pose[1]
    return max(
        abs(dx * axis[0] + dy * axis[1]) - (_radius(a, axis) + _radius(b, axis))
        for axis in (*_axes(a), *_axes(b))
    )


class Margin(Record):
    """Signed margin in metres. Contact is allowed in this frozen test geometry."""

    kind: Literal["bounds", "opening", "passage", "collision"]
    subject: Identifier
    against: Identifier | None
    metres: float


Group = tuple[Box, ...]


def _margins(layout: Layout, group: Group, occupied: Group) -> tuple[Margin, ...]:
    checks = []
    for i, part in enumerate(group):
        x, y, _ = part.pose
        w, h = layout.room
        gap = min(
            min(x, w - x) - _radius(part, (1, 0)),
            min(y, h - y) - _radius(part, (0, 1)),
        )
        checks.append(Margin(kind="bounds", subject=part.key, against=None, metres=gap))
        for kind, boxes in (
            ("opening", layout.openings),
            ("passage", layout.passages),
            ("collision", occupied + group[:i]),
        ):
            checks.extend(
                Margin(
                    kind=kind,
                    subject=part.key,
                    against=other.key,
                    metres=_gap(part, other),
                )
                for other in boxes
            )
    return tuple(checks)


def _key(group: Group) -> str:
    # Ordered role keys are mandatory. Collapse full turns and signed zero.
    return digest(
        b"".join(
            box.part.encode() + repr((x or 0.0, y or 0.0, _yaw(yaw))).encode("ascii")
            for box in group
            for x, y, yaw in (box.pose,)
        )
    )


def _index(boxes: Group) -> dict[str, Box]:
    result = {box.key: box for box in boxes}
    if len(result) != len(boxes):
        raise ValueError("repeated instance")
    return result


class Layout(Record):
    """Pre-action registration. Each candidate places the entire remaining group."""

    reader: Literal["upright-rect.v1"]
    frame_sha: Sha
    pre_sha: Sha
    obligation_sha: Sha
    room: Size
    fixed: Group
    openings: Group
    passages: Group
    target: Part
    required: tuple[Part, ...] = Field(min_length=1)
    candidates: tuple[Group, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _freeze(self) -> Self:
        objects = (
            *self.fixed,
            *self.openings,
            *self.passages,
            self.target,
            *self.required,
        )
        if len({item.key for item in objects}) != len(objects):
            raise ValueError("duplicate role or obstacle")
        if any(r.metres < 0 for r in _margins(self, self.fixed, ())):
            raise ValueError("unsafe pre-state")
        for group in self.candidates:
            if tuple(box.part for box in group) != self.required:
                raise ValueError("incomplete or reordered obligation")
            if any(r.metres < 0 for r in _margins(self, group, self.fixed)):
                raise ValueError("infeasible pre-action candidate")
        return self

    @property
    def pin(self) -> str:
        """Freeze frame, obligations, reader and the complete generated inventory."""
        return digest(self.encode())

    @property
    def witnesses(self) -> WitnessPlan:
        """Use the shared deduplication order and cap before looking at an arm."""
        return WitnessPlan.from_verified(
            [_key(group) for group in self.candidates],
            generator_sha=self.pin,
            tolerance_sha=_METRIC,
            obligation_sha=self.obligation_sha,
        )


class Snapshot(Record):
    """An adapter supplies every placed footprint, never a reported survivor set."""

    layout_sha: Sha
    state_sha: Sha
    subject_id: Identifier
    instances: Group


class Option(Record):
    """One pre-registered combination, with a check for every competing part."""

    key: Sha
    checks: tuple[Margin, ...]

    @property
    def feasible(self) -> bool:
        """All parts must fit simultaneously."""
        return all(row.metres >= 0 for row in self.checks)


class Reading(Record):
    """Hard checks apply to the placement, option checks to future choices."""

    pose: Pose
    checks: tuple[Margin, ...]
    options: tuple[Option, ...]

    @property
    def safe(self) -> bool:
        """Planar checks only. Other protections require independent evidence."""
        return all(row.metres >= 0 for row in self.checks)

    @property
    def slots(self) -> frozenset[str] | None:
        """Never turn an invalid placement into a baseline with zero choices."""
        if not self.safe:
            return None
        return frozenset(row.key for row in self.options if row.feasible)


def _placed(layout: Layout, pose: Pose) -> Box:
    return Box(**layout.target.model_dump(), pose=pose, z=0, roll=0, pitch=0)


def _evaluate(layout: Layout, target: Box, extra: Group = ()) -> Reading:
    groups = {_key(g): g for g in layout.candidates}
    occupied = (*layout.fixed, target, *extra)
    return Reading(
        pose=target.pose,
        checks=_margins(layout, (target, *extra), layout.fixed),
        options=tuple(
            Option(key=key, checks=_margins(layout, groups[key], occupied))
            for key in layout.witnesses.members
        ),
    )


def _target(layout: Layout, frame: Snapshot, additions: Group) -> Box:
    if layout.pin != frame.layout_sha:
        raise ValueError("geometry registration drift")
    items = _index(frame.instances)
    # A real ADD allocates its instance ID *after* the opportunity was frozen.
    # The caller supplies the ID independently bound to the native receipt.
    target = items.pop(frame.subject_id, None)
    if (
        target is None
        or target.asset != layout.target.asset
        or target.size != layout.target.size
    ):
        raise ValueError("wrong target")
    reserved = {b.key for b in (*layout.openings, *layout.passages, *layout.required)}
    if items != _index(layout.fixed + additions) or reserved.intersection(
        (*items, target.key)
    ):
        raise ValueError("unexplained scene delta")
    return target


def read_geometry(layout: Layout, frame: Snapshot, *, additions: Group = ()) -> Reading:
    """Read one complete snapshot after external state and write-log verification.

    Additions must come from separately verified later events. An unsupported
    change raises ValueError (unknown), never a fabricated empty feasible set.
    """
    layout = Layout.model_validate(layout)
    frame = Snapshot.model_validate(frame)
    extra = tuple(Box.model_validate(b) for b in additions)
    return _evaluate(layout, _target(layout, frame, extra), extra)


class Guards(Record):
    """Externally bound protections at one phase, never inferred from planar fit."""

    collision: bool | None
    support: bool | None
    passage: bool | None
    quantity: bool | None
    constraints: bool | None
    target_retained: bool | None


class Execution(Record):
    """Offline evidence for a single write. The attempted pose precedes fallback."""

    arm: Arm
    receipt_sha: Sha
    proposal: Pose
    yaw_explicit: bool
    attempted: Pose
    motion: Literal[
        "xy_yaw", "fallback_bounds", "fallback_opening", "controller", "unknown"
    ]
    immediate: Snapshot
    delivery: Snapshot | None
    now: Guards
    final: Guards | None


class Difference(Record):
    """Observed or hypothetical M relative to one control."""

    control: Literal["P", "Z"]
    relation: Literal["superset", "equal", "subset", "incomparable", "unknown"]
    gained: tuple[Sha, ...]
    lost: tuple[Sha, ...]


class Contrast(Record):
    """NPZM order. A residual of None denotes the four actual measurements."""

    residual: Pose | None
    rows: tuple[Reading, ...]
    comparisons: tuple[Difference, Difference]

    @property
    def strict(self) -> bool:
        """Check both controls for a strict gain under this same perturbation."""
        return all(r.safe for r in self.rows) and all(
            d.relation == "superset" for d in self.comparisons
        )


def _contrast(rows: tuple[Reading, ...], residual: Pose | None) -> Contrast:
    def relative(control: Literal["P", "Z"], row: Reading) -> Difference:
        m, c = rows[-1].slots, row.slots
        if m is None or c is None:
            return Difference(control=control, relation="unknown", gained=(), lost=())
        return Difference(
            control=control,
            relation=compare(m, c),
            gained=tuple(sorted(m - c)),
            lost=tuple(sorted(c - m)),
        )

    return Contrast(
        residual=residual,
        rows=rows,
        comparisons=(relative("P", rows[1]), relative("Z", rows[2])),
    )


class Diagnostic(Record):
    """Shadow result only. No grant, target parameter, score or model update."""

    status: Literal[
        "STOP_HARM",
        "UNKNOWN",
        "FALLBACK",
        "NO_GAIN",
        "JOINT_OR_IMPLICIT",
        "UNSTABLE",
        "STABLE_LOCAL",
    ]
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"
    observed: Contrast
    attempted_checks: tuple[tuple[Margin, ...], ...]
    field_sets_equal: bool
    issues: tuple[str, ...]
    trials: tuple[Contrast, ...]


def _changed(left: Pose, right: Pose) -> frozenset[int]:
    return frozenset(i for i, value in enumerate(_offset(left, right)) if value)


def _offset(left: Pose, right: Pose) -> Pose:
    return (
        right[0] - left[0],
        right[1] - left[1],
        math.remainder(right[2] - left[2], 360),
    )


def _add(pose: Pose, noise: Pose) -> Pose:
    return pose[0] + noise[0], pose[1] + noise[1], pose[2] + noise[2]


def shadow(layout: Layout, inputs: tuple[Execution, ...]) -> Diagnostic:
    """Replay zero and each observed residual on all four proposals.

    Only for a bound, unchanged single-ADD snapshot pair per arm. External
    callers verify native receipt, instance and motion provenance first.
    Inconsistent registrations raise ValueError, not a result usable as a win.
    """
    layout = Layout.model_validate(layout)
    arms = tuple(Execution.model_validate(e) for e in inputs)
    if tuple(e.arm for e in arms) != ("N", "P", "Z", "M"):
        raise ValueError("expected one each in NPZM order")
    targets = tuple(_target(layout, e.immediate, ()) for e in arms)
    actual = _contrast(tuple(_evaluate(layout, t) for t in targets), None)
    attempts = tuple(
        _margins(layout, (_placed(layout, e.attempted),), layout.fixed) for e in arms
    )
    checks = [r.safe for r in actual.rows]
    issues = []
    if len({e.receipt_sha for e in arms}) != 4:
        issues.append("duplicate_receipt")
    if len({t.key for t in targets}) != 1:
        issues.append("unmatched_instance")
    fallback = False
    by_state = {}
    for e, target, attempt in zip(arms, targets, attempts, strict=True):
        checks.extend(e.now.model_dump().values())
        for frame in (e.immediate, e.delivery):
            if frame is not None:
                entries = _index(frame.instances)
                if (
                    frame.state_sha == layout.pre_sha
                    or by_state.setdefault(frame.state_sha, entries) != entries
                ):
                    issues.append(f"{e.arm}.state_conflict")
        if e.delivery is None or e.final is None:
            issues.append(f"{e.arm}.missing_delivery")
        else:
            try:
                delivered = _target(layout, e.delivery, ())
            except ValueError:
                issues.append(f"{e.arm}.unbound_delivery")
            else:
                if delivered.key != target.key:
                    issues.append(f"{e.arm}.instance_changed")
                else:
                    checks.extend(e.final.model_dump().values())
                    if not same_pose(delivered.pose, target.pose):
                        issues.append(f"{e.arm}.moved")
                        checks.extend(
                            r.metres >= 0
                            for r in _margins(layout, (delivered,), layout.fixed)
                        )
        if not e.yaw_explicit and math.remainder(e.proposal[2], 360):
            issues.append(f"{e.arm}.implicit_yaw")
        if e.motion.startswith("fallback_"):
            fallback = True
            violations = {r.kind for r in attempt if r.metres < 0}
            if e.motion.removeprefix("fallback_") not in violations or not same_pose(
                target.pose, e.proposal
            ):
                issues.append(f"{e.arm}.unverified_fallback")
        elif e.motion != "xy_yaw" or not same_pose(e.attempted, target.pose):
            issues.append(f"{e.arm}.unverified_motion")

    proposed = [_changed(e.proposal, arms[-1].proposal) for e in arms[1:3]]
    measured = [_changed(t.pose, targets[-1].pose) for t in targets[1:3]]
    single = (
        len(proposed[0]) == 1
        and proposed[0] == proposed[1]
        and (2 not in proposed[0] or all(e.yaw_explicit for e in arms[1:]))
    )
    if None in checks:
        issues.append("missing_guard")
    safety = protection_status(tuple(checks), incomplete=bool(issues))
    trials = []
    if safety != "PASS":
        status = safety
    elif fallback:
        status = "FALLBACK"
    else:
        offsets = tuple(
            _offset(e.proposal, t.pose) for e, t in zip(arms, targets, strict=True)
        )
        for noise in dict.fromkeys(((0.0, 0.0, 0.0), *offsets)):
            # Reuse the actual diagonal. Avoid reconstructing an observed
            # transform by a subtract/add round trip on a contact boundary.
            rows = tuple(
                (
                    row
                    if offset == noise
                    else _evaluate(layout, _placed(layout, _add(e.proposal, noise)))
                )
                for e, offset, row in zip(arms, offsets, actual.rows, strict=True)
            )
            trials.append(_contrast(rows, noise))
        if not actual.strict:
            status = "NO_GAIN"
        elif not single or not all(proposed[0] <= item for item in measured):
            status = "JOINT_OR_IMPLICIT"
        elif not all(r.strict for r in trials):
            status = "UNSTABLE"
        else:
            status = "STABLE_LOCAL"
    return Diagnostic(
        status=status,
        observed=actual,
        attempted_checks=attempts,
        issues=tuple(issues),
        field_sets_equal=single and proposed == measured,
        trials=tuple(trials),
    )
