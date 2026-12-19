"""Public, pre-action predicates and canonical donor artifacts for the CPU rehearsal only."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

from ...memory import experience_v2 as api
from . import fast_v2 as f
from .schema import Key, check, digest

Point = tuple[int, int]
Pair = tuple[Point, Point]
Rect = tuple[int, int, int, int]  # center and half extents (cm)


class Taxonomy(f.F1):
    """A single dictionary for both rooms, with no source identity or action."""

    duty: str = "F2:v1:initial_floor_furniture_with_outstanding_floor_duty"
    constraint: str = (
        "F2:v1:one_native_add_preserves_complete_remaining_footprint_options"
    )
    boundary: str = "F2:v1:observed_bounded_floor_fixed_obstacles_and_protected_access"


class Floor(f.F1):
    """An empty movable layer, two explicit outstanding floor assets and a complete menu."""

    names: tuple[Key, Key, Key]
    required: tuple[Key, ...]
    held: tuple[Key, ...]
    first_grid: tuple[Point, ...]
    menu: tuple[Pair, ...]
    halves: tuple[Point, Point, Point]
    bounds: tuple[int, int, int, int]  # left, bottom, right, top
    protected_from_y: int
    # An explicit empty inventory is different from missing evidence.
    fixed: tuple[Rect, ...]
    views: tuple[bytes, bytes]
    task: bytes

    def fits(self, first: Point, pair: Pair, polygon: bool) -> bool:
        """Check the full joint placement and protected strip with either independent reader."""
        left, bottom, right, _ = self.bounds
        shapes = (
            *self.fixed,
            *((*p, *size) for p, size in zip((first, *pair), self.halves, strict=True)),
        )
        if polygon:
            from shapely.geometry import box

            room = box(left, bottom, right, self.protected_from_y)
            items = [box(x - w, y - h, x + w, y + h) for x, y, w, h in shapes]
            return all(room.contains_properly(item) for item in items) and all(
                a.disjoint(b) for a, b in combinations(items, 2)
            )
        return all(
            left < x - w
            and x + w < right
            and bottom < y - h
            and y + h < self.protected_from_y
            for x, y, w, h in shapes
        ) and all(
            abs(a[0] - b[0]) > a[2] + b[2] or abs(a[1] - b[1]) > a[3] + b[3]
            for a, b in combinations(shapes, 2)
        )

    def derive(self, registry: f.Registry, tools: bytes) -> api.Applicability:
        """Fail closed on missing predicates. Neither a donor nor a desired class is an input."""
        visible = f._read_json(tools)
        left, bottom, right, top = self.bounds
        check(
            registry.status == "success"
            and registry.version == 0
            and not self.held
            and registry.available_assets == self.names == self.required
            and f.unique(self.names)
            and visible["function"] == f.ADD
            and visible["asset"] == self.names[0]
            and visible["centers_cm"] == [list(p) for p in self.first_grid]
            and self.task.strip()
            and all(v.strip() for v in self.views)
            and f.unique(self.views)
            and left < right
            and bottom < self.protected_from_y < top
            and all(min(s) > 0 for s in self.halves)
            and all(min(r[2:]) > 0 for r in self.fixed)
            and self.first_grid
            and f.unique(self.first_grid)
            and len(self.menu) >= 2
            and f.unique(self.menu),
            "incomplete visible floor duty",
        )
        feasible = set()
        for p in self.first_grid:
            for pair in self.menu:
                ok = self.fits(p, pair, False)
                check(ok == self.fits(p, pair, True), "floor readers disagree")
                if ok:
                    feasible.add(pair)
        check(feasible == set(self.menu), "unreachable joint menu")
        terms = Taxonomy()
        return api.Applicability(
            duty_class_sha=digest(terms.duty.encode()),
            constraint_class_sha=digest(terms.constraint.encode()),
            boundary_sha=digest(terms.boundary.encode()),
            relation="joint_fit",
        )


def artifacts(window: f.Window, review: f.Review, floor: Floor) -> dict[str, bytes]:
    """Recompute every hop from the donor before serializing immutable evidence."""
    check(
        window.source.domain == "synthetic" and window.source.purpose == "D",
        "synthetic D only",
    )
    result = f.extract(window)
    use = f.audit_use(window)
    check(
        len(window.observations) == 1 and window.observations[0].geometry == floor.pin,
        "unbound floor",
    )
    check(result.event is not None and use.status == "ELIGIBLE", "unusable donor")
    bank = f.snapshot(window, review, review.pin)
    check(bank.card.event_sha == digest(result.event.encode()), "event mismatch")
    return {
        "taxonomy.json": Taxonomy().encode(),
        "floor.json": floor.encode(),
        "window.json": window.encode(),
        "extraction.json": result.encode(),
        "event.json": result.event.encode(),
        "use.json": use.encode(),
        "review.json": review.encode(),
        "card.json": bank.card.encode(),
        "bank.json": bank.encode(),
    }


def manifest(files: dict[str, bytes]) -> bytes:
    """Commit to exact filenames and bytes, including the review."""
    import json

    return json.dumps(
        {k: digest(v) for k, v in files.items()}, sort_keys=True, separators=(",", ":")
    ).encode()


def load(folder: Path, pin: str, floor: Floor) -> tuple[f.Window, f.Bank]:
    """Read a detached, signed-by-fixture chain before registration or claiming."""
    from .entry_v2 import _pinned

    check(folder.resolve() == folder and folder.is_dir(), "missing or linked donor")
    index = _pinned(folder / "manifest.json", pin)
    pins = f._read_json(index)
    check(
        isinstance(pins, dict)
        and set(pins)
        == {
            "taxonomy.json",
            "floor.json",
            "window.json",
            "extraction.json",
            "event.json",
            "use.json",
            "review.json",
            "card.json",
            "bank.json",
        }
        and {p.name for p in folder.iterdir()} == set(pins) | {"manifest.json"},
        "incomplete donor",
    )
    files = {name: _pinned(folder / name, sha) for name, sha in pins.items()}
    w = f.Window.decode(files["window.json"])
    review = f.Review.decode(files["review.json"])
    check(
        files == artifacts(w, review, floor) and index == manifest(files),
        "inconsistent donor chain",
    )
    return w, f.Bank.decode(files["bank.json"])
