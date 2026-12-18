"""Read frozen joint-placement geometry. No model, verifier or training authority.

The reader accepts complete upright rectangular floor footprints in one metric
room frame. The caller is responsible for authenticating the source snapshots,
the exact footprint representation and the semantic obligations before use.
Unsupported geometry must stay unknown. No inferred boxes from object names.
"""

from __future__ import annotations

import math
from fractions import Fraction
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
Control = Literal["N", "P", "Z"]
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


def _margins(
    layout: _Registration, group: Group, occupied: Group
) -> tuple[Margin, ...]:
    checks = []
    for i, part in enumerate(group):
        gap = layout._bounds(part)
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
                    metres=layout._separation(part, other),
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


class _Registration(Record):
    """Pre-action registration. Each candidate places the entire remaining group."""

    reader: str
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

    def _bounds(self, part: Box) -> float:
        x, y, _ = part.pose
        w, h = self.room
        return min(
            min(x, w - x) - _radius(part, (1, 0)),
            min(y, h - y) - _radius(part, (0, 1)),
        )

    def _separation(self, a: Box, b: Box) -> float:
        return _gap(a, b)

    def _metric(self) -> str:
        return _METRIC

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
            tolerance_sha=self._metric(),
            obligation_sha=self.obligation_sha,
        )


class Layout(_Registration):
    """Original upright-rectangle reader for observed poses and interval checks."""

    reader: Literal["upright-rect.v1"]


class GridLayout(_Registration):
    """Explicit decimal grid for synthetic axis-aligned data with legal contact.

    Lengths and centres are declared by their canonical decimal spellings in
    metres. The source must establish these exact values before registration.
    Never derive the grid by rounding a measurement or a model answer.
    """

    reader: Literal["axis-grid.v1"]
    ticks_per_metre: int = Field(gt=0, le=10**9)

    def _metric(self) -> str:
        return digest(f"axis-grid.v1;contact;{self.ticks_per_metre}".encode("ascii"))

    def _ticks(self, value: float) -> int:
        if math.ulp(value) * self.ticks_per_metre >= 1:
            raise ValueError("grid resolution unsupported at this magnitude")
        scaled = Fraction(str(value)) * self.ticks_per_metre
        if scaled.denominator != 1:
            raise ValueError("off-grid length or coordinate")
        return scaled.numerator

    @model_validator(mode="after")
    def _validate_target(self) -> Self:
        for length in self.target.size:
            self._ticks(length)
        return self

    def _edges(self, part: Box) -> tuple[int, int, int, int]:
        x, y, angle = part.pose
        if math.remainder(angle, 90):
            raise ValueError("grid requires axis-aligned footprints")
        w, h = map(self._ticks, part.size)
        if math.remainder(angle, 180):
            w, h = h, w
        # Doubled units preserve exact half-edges for odd full widths.
        cx, cy = 2 * self._ticks(x), 2 * self._ticks(y)
        return cx - w, cy - h, cx + w, cy + h

    def _bounds(self, part: Box) -> float:
        left, bottom, right, top = self._edges(part)
        w, h = map(self._ticks, self.room)
        gap = min(left, bottom, 2 * w - right, 2 * h - top)
        return gap / (2 * self.ticks_per_metre)

    def _separation(self, a: Box, b: Box) -> float:
        ax0, ay0, ax1, ay1 = self._edges(a)
        bx0, by0, bx1, by1 = self._edges(b)
        gap = max(ax0 - bx1, bx0 - ax1, ay0 - by1, by0 - ay1)
        return gap / (2 * self.ticks_per_metre)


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


def _evaluate(layout: _Registration, target: Box, extra: Group = ()) -> Reading:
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


def _target(layout: _Registration, frame: Snapshot, additions: Group) -> Box:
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


def read_geometry(
    layout: Layout | GridLayout, frame: Snapshot, *, additions: Group = ()
) -> Reading:
    """Read one complete snapshot after external state and write-log verification.

    Additions must come from separately verified later events. An unsupported
    change raises ValueError (unknown), never a fabricated empty feasible set.
    """
    reader = GridLayout if isinstance(layout, GridLayout) else Layout
    layout = reader.model_validate(layout)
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

    control: Control
    relation: Literal["superset", "equal", "subset", "incomparable", "unknown"]
    gained: tuple[Sha, ...]
    lost: tuple[Sha, ...]


class RetentionDelta(Difference):
    """A displaced alternative need not imply that the task became infeasible."""

    loss: Literal["unknown", "none", "partial", "exchange", "last"]


def _delta(control: Control, baseline: Reading, matched: Reading) -> RetentionDelta:
    m, c = matched.slots, baseline.slots
    if m is None or c is None:
        return RetentionDelta(
            control=control, relation="unknown", gained=(), lost=(), loss="unknown"
        )
    lost, gained = tuple(sorted(c - m)), tuple(sorted(m - c))
    if not lost:
        loss = "none"
    elif not m:
        loss = "last"
    else:
        loss = "exchange" if gained else "partial"
    return RetentionDelta(
        control=control, relation=compare(m, c), gained=gained, lost=lost, loss=loss
    )


class Contrast(Record):
    """NPZM order. A residual of None denotes the four actual measurements."""

    residual: Pose | None
    rows: tuple[Reading, ...]
    comparisons: tuple[Difference, Difference]

    @property
    def differences(self) -> tuple[RetentionDelta, RetentionDelta, RetentionDelta]:
        """Derive N/P/Z from the rows. Keep archived P/Z bytes and indices intact."""
        n, p, z, m = self.rows
        return _delta("N", n, m), _delta("P", p, m), _delta("Z", z, m)

    @property
    def strict(self) -> bool:
        """Strictly improve both controls without losing a native option."""
        n, p, z = self.differences
        return n.loss == "none" and p.relation == z.relation == "superset"


def _contrast(rows: tuple[Reading, ...], residual: Pose | None) -> Contrast:
    def relative(control: Control, row: Reading) -> Difference:
        delta = _delta(control, row, rows[-1])
        return Difference(**delta.model_dump(exclude={"loss"}))

    return Contrast(
        residual=residual,
        rows=rows,
        comparisons=(relative("P", rows[1]), relative("Z", rows[2])),
    )


def compare_grid(
    layout: GridLayout,
    *,
    native: Snapshot,
    fixed: Snapshot,
    unrelated: Snapshot,
    matched: Snapshot,
) -> Contrast:
    """Recompute all four discrete states against one pre-action inventory.

    This is a point comparison only. It provides no causal, execution or
    continuous-motion evidence. Unbound and off-grid inputs raise ValueError.
    """
    layout = GridLayout.model_validate(layout)
    frames = tuple(
        Snapshot.model_validate(item) for item in (native, fixed, unrelated, matched)
    )
    if len({frame.subject_id for frame in frames}) != 1:
        raise ValueError("unmatched grid instance")
    rows = []
    seen: dict[str, Box] = {}
    for frame in frames:
        target = _target(layout, frame, ())
        if (
            frame.state_sha == layout.pre_sha
            or seen.setdefault(frame.state_sha, target) != target
        ):
            raise ValueError("grid state conflict")
        rows.append(_evaluate(layout, target))
    return _contrast(tuple(rows), None)


class Diagnostic(Record):
    """Shadow result only. No grant, target parameter, score or model update."""

    status: Literal[
        "STOP_HARM",
        "UNKNOWN",
        "FALLBACK",
        "TRADEOFF",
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
        if not all(d.relation == "superset" for d in actual.comparisons):
            status = "NO_GAIN"
        elif not actual.strict:
            status = "TRADEOFF"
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


class ResidualBox(Record):
    """Closed x/y (metres) and yaw (degrees) intervals in the registered frame.

    Spell an arc across the branch cut as [179, 181]. Only rotation about the
    footprint centre with independent world-frame translation is supported.
    """

    layout_sha: Sha
    lower: Pose
    upper: Pose
    pivot: Literal["footprint_center", "other"] | None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if any(lo > hi for lo, hi in zip(self.lower, self.upper, strict=True)):
            raise ValueError("reversed residual interval")
        if not -180 <= self.lower[2] <= 180 or self.upper[2] - self.lower[2] > 360:
            raise ValueError("use one unwrapped yaw arc")
        return self

    def covers(self, proposal: Pose, actual: Pose) -> bool:
        """Compare the encoded values exactly, including inclusive endpoints."""
        for i, (lo, hi) in enumerate(zip(self.lower, self.upper, strict=True)):
            delta = Fraction(actual[i]) - Fraction(proposal[i])
            if i == 2:
                delta = (delta - Fraction(lo)) % 360 + Fraction(lo)
            if not lo <= delta <= hi:
                return False
        return True


class ArmMargin(Record):
    """Signed central gaps. A negative group gap means at least one blocked part."""

    arm: Arm
    hard_m: float
    groups_m: tuple[tuple[Sha, float], ...]
    slack_m: float


class Envelope(Record):
    """Read-only geometry evidence. It cannot authorize teaching or a write."""

    point: Diagnostic
    bounds: ResidualBox | None
    center: Pose | None = None
    rho_m: float | None = None
    roundoff_m: float | None = None
    margins: tuple[ArmMargin, ...] = ()
    issues: tuple[str, ...]
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"

    @property
    def strict(self) -> bool | None:
        """True/False for invariant sets, None when no interval claim is justified."""
        if self.issues or len(self.margins) != 4 or self.bounds is None:
            return None
        return self.point.observed.strict


def _arm_margin(layout: Layout, e: Execution, center: Pose, budget: float) -> ArmMargin:
    # Reduce yaw before adding the centre so that whole turns cannot swallow it.
    x, y, yaw = e.proposal
    target = _placed(layout, _add((x, y, _yaw(yaw)), center))
    hard = min(m.metres for m in _margins(layout, (target,), layout.fixed))
    groups = {_key(g): g for g in layout.candidates}
    # min over all required parts: all gaps must remain positive for a fit.
    # One robustly negative gap suffices to rule out the entire combination.
    gaps = tuple(
        (key, min(_gap(target, part) for part in groups[key]))
        for key in layout.witnesses.members
    )
    slack = min(hard, *(abs(gap) for _, gap in gaps)) - budget
    return ArmMargin(arm=e.arm, hard_m=hard, groups_m=gaps, slack_m=slack)


def check_envelope(
    layout: Layout, inputs: tuple[Execution, ...], bounds: ResidualBox | None
) -> Envelope:
    """Check invariance of the registered planar sets throughout a residual box.

    External readers must bind the interval, pivot, exact fixed geometry,
    observed guards and the single write. No bound is inferred from responses.
    Invalid snapshots still fail shadow validation. A nonpositive lower bound
    means insufficient separation for this proof, never measured harm.
    """
    layout = Layout.model_validate(layout)
    arms = tuple(Execution.model_validate(e) for e in inputs)
    point = shadow(layout, arms)
    if bounds is not None:
        bounds = ResidualBox.model_validate(bounds)
    issues = []
    if point.status in ("UNKNOWN", "STOP_HARM", "FALLBACK"):
        issues.extend((point.status, *point.issues))
    if bounds is None:
        issues.append("missing_bounds")
    elif bounds.layout_sha != layout.pin:
        issues.append("layout_mismatch")
    elif bounds.pivot != "footprint_center":
        issues.append("unsupported_pivot")
    if bounds is None or issues:
        return Envelope(point=point, bounds=bounds, issues=tuple(issues))

    for e, row in zip(arms, point.observed.rows, strict=True):
        if not bounds.covers(e.proposal, row.pose):
            issues.append(f"{e.arm}.outside_bounds")

    # The maximal chord bounds the support change in every unit direction.
    # At the centre the four SAT axes are exactly the face normals of the
    # Minkowski difference. A disk inside every face stays inside under this
    # perturbation, even if the maximising axis changes.
    spans = tuple(zip(bounds.lower, bounds.upper, strict=True))
    center: Pose = tuple(lo / 2 + hi / 2 for lo, hi in spans)
    dx, dy, da = (hi / 2 - lo / 2 for lo, hi in spans)
    diameter = math.hypot(*layout.target.size)
    rho = math.hypot(dx, dy) + diameter * math.sin(min(math.pi, math.radians(da)) / 2)

    # Binary64 error allowance, for the bounded, quadrant-reduced libm path
    # (sin/cos within two ulps). Scale includes off-room forbidden regions.
    # Each projected gap uses <64 elementary ops with unit axes. Allow 64
    # ulps of scale per op including angular conversion and centre rounding.
    scale = max(
        1.0,
        *layout.room,
        *layout.target.size,
        *(
            abs(v)
            for b in (*layout.openings, *layout.passages, *layout.fixed)
            for v in (*b.pose[:2], *b.size)
        ),
        *(abs(v) for e in arms for v in e.proposal[:2]),
        *(abs(v) for pair in spans[:2] for v in pair),
    )
    if scale > 1e100:
        return Envelope(point=point, bounds=bounds, issues=(*issues, "numeric_range"))
    error = 4096 * math.ulp(scale)
    # Frozen contacts are legal at a point. Do not certify a numerically
    # ambiguous static contact as clearance throughout an interval.
    if any(m.metres <= error for m in _margins(layout, layout.fixed, ())) or any(
        m.metres <= error
        for group in layout.candidates
        for m in _margins(layout, group, layout.fixed)
    ):
        issues.append("static_clearance_unresolved")
    budget = rho + error
    margins = tuple(_arm_margin(layout, e, center, budget) for e in arms)
    for item, row in zip(margins, point.observed.rows, strict=True):
        if item.hard_m <= budget:
            issues.append(f"{item.arm}.hard_margin")
        if any(abs(gap) <= budget for _, gap in item.groups_m):
            issues.append(f"{item.arm}.group_margin")
        if item.slack_m > 0 and {k for k, g in item.groups_m if g > 0} != row.slots:
            issues.append(f"{item.arm}.set_mismatch")
    return Envelope(
        point=point,
        bounds=bounds,
        center=center,
        rho_m=rho,
        roundoff_m=error,
        margins=margins,
        issues=tuple(issues),
    )
