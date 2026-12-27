"""Deterministic parsing and comparison for exact user-specified room geometry."""

from __future__ import annotations

import json
import math
import re

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scenesmith.scene_expert.schemas import ExplicitFloorGeometryPolicy


THIN_FLOOR_COVERING_CATEGORIES = frozenset(
    {
        "rug",
        "rugs",
        "carpet",
        "carpets",
        "mat",
        "mats",
        "area_rug",
        "runner_rug",
        "doormat",
        "bath_mat",
        "floor_mat",
    }
)
THIN_FLOOR_COVERING_MAX_HEIGHT_M = 0.05


_RECTANGULAR_DIMENSIONS = re.compile(
    r"\bwidth\s*=\s*(?P<width>\d+(?:\.\d+)?)\s*m?\s*"
    r"(?:,|and)?\s*length\s*=\s*(?P<length>\d+(?:\.\d+)?)\s*m?",
    re.IGNORECASE,
)
_RECTANGULAR_MEASURES = re.compile(
    r"\brectangular\b[^.\n]{0,100}?\b(?:measures?|dimensions?)\s*"
    r"(?P<width>\d+(?:\.\d+)?)\s*m?\s*(?:by|x|×)\s*"
    r"(?P<length>\d+(?:\.\d+)?)\s*m?",
    re.IGNORECASE,
)
_DECLARED_AREA = re.compile(
    r"\b(?:expected\s+area|area)\s*(?:is|of|=|:)?\s*"
    r"(?:approximately|about|around)?\s*(?P<area>\d+(?:\.\d+)?)\s*"
    r"(?:m(?:²|2)|square\s+meters?)",
    re.IGNORECASE,
)


def polygon_area_m2(vertices: Sequence[Sequence[float]]) -> float:
    """Return the absolute shoelace area for a non-empty polygon boundary."""
    points = [(float(vertex[0]), float(vertex[1])) for vertex in vertices]
    if len(points) < 3:
        return 0.0
    return abs(
        0.5
        * sum(
            x0 * y1 - x1 * y0
            for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1])
        )
    )


def normalize_polygon_vertices(
    vertices: Sequence[Sequence[float]], *, precision: int = 4
) -> list[tuple[float, float]]:
    """Normalize a simple vertex loop for translation/orientation-safe matching.

    This deliberately does not apply floor-plan validity thresholds: it is used to
    compare a prompt contract with the generated result, not to silently repair a
    user polygon.
    """
    points: list[tuple[float, float]] = []
    for raw in vertices:
        if (
            not isinstance(raw, Sequence)
            or isinstance(raw, (str, bytes))
            or len(raw) != 2
        ):
            raise ValueError("Each polygon vertex must contain two numeric values.")
        x, y = float(raw[0]), float(raw[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Polygon vertices must be finite.")
        point = (round(x, precision), round(y, precision))
        if not points or point != points[-1]:
            points.append(point)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(points) < 3 or polygon_area_m2(points) <= 0.0:
        raise ValueError("Polygon needs at least three non-collinear vertices.")

    min_x = min(point[0] for point in points)
    min_y = min(point[1] for point in points)
    points = [
        (round(x - min_x, precision), round(y - min_y, precision)) for x, y in points
    ]
    signed_area = 0.5 * sum(
        x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1])
    )
    if signed_area < 0.0:
        points.reverse()
    start = min(range(len(points)), key=lambda index: points[index])
    return points[start:] + points[:start]


def _json_array_after(text: str, start: int) -> list[Any] | None:
    """Parse the first JSON array beginning at or after ``start``."""
    array_start = text.find("[[", start)
    if array_start < 0:
        return None
    depth = 0
    for index in range(array_start, len(text)):
        char = text[index]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[array_start : index + 1])
                except json.JSONDecodeError:
                    return None
                return value if isinstance(value, list) else None
    return None


def _vertices_from_prompt(prompt: str) -> list[tuple[float, float]] | None:
    for match in re.finditer(r"\bvertices?\b", prompt, re.IGNORECASE):
        raw = _json_array_after(prompt, match.end())
        if raw is None:
            continue
        try:
            return normalize_polygon_vertices(raw)
        except (TypeError, ValueError):
            continue
    return None


def _area_tolerance(expected: float, policy: Mapping[str, Any]) -> float:
    absolute = float(policy.get("absolute_area_tolerance_m2", 0.10))
    relative = float(policy.get("relative_area_tolerance", 0.01))
    return max(absolute, abs(expected) * relative)


def explicit_geometry_from_prompt(
    prompt: str,
    policy: Mapping[str, Any] | None = None,
) -> ExplicitFloorGeometryPolicy:
    """Return an auditable geometry policy only for conservative exact markers."""
    raw_policy = dict(policy or {})
    if not bool(raw_policy.get("enabled", True)):
        return ExplicitFloorGeometryPolicy()

    text = str(prompt or "")
    lowered = text.lower()
    area_policy = str(raw_policy.get("functional_zone_area", "advisory")).lower()
    if area_policy not in {"hard", "advisory"}:
        area_policy = "advisory"
    common = {
        "detected": True,
        "source": "explicit_prompt",
        "functional_zone_area_policy": area_policy,
        "verify_geometry_match": bool(raw_policy.get("verify_geometry_match", True)),
        "absolute_area_tolerance_m2": float(
            raw_policy.get("absolute_area_tolerance_m2", 0.10)
        ),
        "relative_area_tolerance": float(
            raw_policy.get("relative_area_tolerance", 0.01)
        ),
        "vertex_tolerance_m": float(raw_policy.get("vertex_tolerance_m", 0.01)),
    }

    dimensions = _RECTANGULAR_DIMENSIONS.search(text)
    if dimensions is None:
        dimensions = _RECTANGULAR_MEASURES.search(text)
    if dimensions is not None and "rectangular" in lowered:
        width = float(dimensions.group("width"))
        length = float(dimensions.group("length"))
        if width > 0.0 and length > 0.0:
            return ExplicitFloorGeometryPolicy(
                **common,
                mode="room",
                expected_width_m=width,
                expected_length_m=length,
                expected_area_m2=round(width * length, 4),
                evidence=[dimensions.group(0)],
            )

    vertices = _vertices_from_prompt(text)
    exact_boundary = any(
        marker in lowered
        for marker in (
            "exact boundary",
            "complete floor boundary",
            "vertices define the",
            "vertices must be used as-is",
        )
    )
    if vertices is None or not exact_boundary:
        return ExplicitFloorGeometryPolicy()
    computed_area = polygon_area_m2(vertices)
    if computed_area <= 0.0:
        return ExplicitFloorGeometryPolicy()
    declared = _DECLARED_AREA.search(text)
    evidence = ["ordered vertices define the exact boundary"]
    if declared is not None:
        declared_area = float(declared.group("area"))
        if abs(declared_area - computed_area) > _area_tolerance(
            declared_area, raw_policy
        ):
            return ExplicitFloorGeometryPolicy()
        evidence.append(declared.group(0))
    return ExplicitFloorGeometryPolicy(
        **common,
        mode="polygon",
        expected_area_m2=computed_area,
        expected_vertices=vertices,
        evidence=evidence,
    )


def _normalized_label_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()
    if not cleaned:
        return set()
    return {tok for tok in cleaned.split() if tok and not tok.isdigit()}


def is_thin_floor_covering(
    *,
    category: str = "",
    name: str = "",
    height_m: float | None = None,
    bbox_min: Sequence[float] | None = None,
    bbox_max: Sequence[float] | None = None,
    max_height_m: float = THIN_FLOOR_COVERING_MAX_HEIGHT_M,
) -> bool:
    """Return True for flat floor coverings (rugs/carpets/mats or height <= 0.05m).

    Thin floor coverings naturally sit underneath chairs, coffee tables, and side
    tables and must be exempt from horizontal floor-furniture exclusion checks.
    Only ``category`` and ``name`` (never free-form descriptions) are inspected
    so a chair described as "on a woven rug" is never misclassified as a rug.
    """
    resolved_height = height_m
    if (
        resolved_height is None
        and bbox_min is not None
        and bbox_max is not None
        and len(bbox_min) >= 3
        and len(bbox_max) >= 3
    ):
        try:
            dz = float(bbox_max[2]) - float(bbox_min[2])
            if math.isfinite(dz) and dz >= 0.0:
                resolved_height = dz
        except (TypeError, ValueError):
            resolved_height = None
    if (
        resolved_height is not None
        and math.isfinite(float(resolved_height))
        and 0.0 <= float(resolved_height) <= float(max_height_m) + 1e-9
    ):
        return True

    cat_clean = re.sub(r"[^a-z0-9]+", "_", str(category or "").lower()).strip("_")
    if cat_clean in THIN_FLOOR_COVERING_CATEGORIES:
        return True
    tokens = _normalized_label_tokens(category) | _normalized_label_tokens(name)
    return bool(tokens & THIN_FLOOR_COVERING_CATEGORIES)


def world_xy_aabb_from_local_bbox(
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    position_xy: Sequence[float],
    yaw_deg: float,
) -> tuple[float, float, float, float]:
    """Transform a local XY bounding box into world-frame XY AABB via position and yaw."""
    if len(bbox_min) < 2 or len(bbox_max) < 2 or len(position_xy) < 2:
        raise ValueError("bbox_min, bbox_max, and position_xy must have at least 2 entries")
    x0, y0 = float(bbox_min[0]), float(bbox_min[1])
    x1, y1 = float(bbox_max[0]), float(bbox_max[1])
    px, py = float(position_xy[0]), float(position_xy[1])
    yaw_f = float(yaw_deg)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1, px, py, yaw_f)):
        raise ValueError("bbox, position, and yaw_deg must be finite")
    rad = math.radians(yaw_f)
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    corners = [
        (px + lx * cos_y - ly * sin_y, py + lx * sin_y + ly * cos_y)
        for lx in (x0, x1)
        for ly in (y0, y1)
    ]
    return (
        min(pt[0] for pt in corners),
        min(pt[1] for pt in corners),
        max(pt[0] for pt in corners),
        max(pt[1] for pt in corners),
    )


def world_xy_aabb_from_dimensions(
    x: float,
    y: float,
    dimensions_xy: Sequence[float],
    yaw_deg: float,
) -> tuple[float, float, float, float]:
    """Return world-frame XY AABB for a centered [width, depth] item at (x, y, yaw_deg)."""
    if len(dimensions_xy) < 2:
        raise ValueError("dimensions_xy must have at least 2 entries [width, depth]")
    w, d = float(dimensions_xy[0]), float(dimensions_xy[1])
    if not (math.isfinite(w) and math.isfinite(d) and w > 0.0 and d > 0.0):
        raise ValueError(f"dimensions_xy must be positive finite numbers, got {dimensions_xy}")
    return world_xy_aabb_from_local_bbox(
        (-w / 2.0, -d / 2.0),
        (w / 2.0, d / 2.0),
        (x, y),
        yaw_deg,
    )


def rect2d_overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Return overlapping area in square meters between two XY AABBs."""
    ox = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
    oy = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    if ox <= 0.0 or oy <= 0.0:
        return 0.0
    return ox * oy


def rect2d_overlaps(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    *,
    tol: float = 0.01,
) -> bool:
    """Return True iff two XY AABBs penetrate deeper than ``tol`` on both axes."""
    ox = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
    oy = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    return ox > float(tol) and oy > float(tol)


@dataclass(frozen=True)
class FloorFootprint:
    """World-frame 2D footprint of an existing floor-standing scene object."""

    object_id: str
    name: str
    category: str
    bounds_xy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    yaw_deg: float = 0.0
    height_m: float | None = None
    is_floor_covering: bool = False


@dataclass(frozen=True)
class CandidateSlot:
    """Candidate floor SE(2) placement pose (meters, degrees)."""

    x: float
    y: float
    yaw_deg: float
    slot_label: str = ""


@dataclass(frozen=True)
class ResidualSlotFilterResult:
    """Result of occupancy-aware residual candidate slot filtering."""

    target_total_count: int
    existing_matching_count: int
    residual_deficit: int
    existing_matching_ids: tuple[str, ...]
    selected_slots: tuple[CandidateSlot, ...]
    rejected_slots: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_total_count": self.target_total_count,
            "existing_matching_count": self.existing_matching_count,
            "residual_deficit": self.residual_deficit,
            "existing_matching_ids": list(self.existing_matching_ids),
            "selected_slots": [
                {
                    "x": round(s.x, 4),
                    "y": round(s.y, 4),
                    "yaw_deg": round(s.yaw_deg, 2),
                    "slot_label": s.slot_label,
                }
                for s in self.selected_slots
            ],
            "rejected_slots": list(self.rejected_slots),
        }


def _extract_transform_xy_yaw_and_matrix(
    transform: Any,
) -> tuple[tuple[float, float, float], float, list[list[float]] | None]:
    """Extract (x, y, z), yaw_deg, and optional 3x3 rotation matrix from Drake/mock transform."""
    pos = transform.translation()
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    rot = transform.rotation()
    matrix_fn = getattr(rot, "matrix", None)
    mat = matrix_fn() if callable(matrix_fn) else None
    if mat is not None:
        m = [[float(mat[r][c]) for c in range(3)] for r in range(3)]
        yaw_deg = math.degrees(math.atan2(m[1][0], m[0][0]))
        return (px, py, pz), yaw_deg, m
    yaw_deg = 0.0
    return (px, py, pz), yaw_deg, None


def world_xy_aabb_for_scene_object(
    scene_obj: Any,
    *,
    transform: Any | None = None,
) -> tuple[float, float, float, float] | None:
    """Compute exact world-frame XY AABB for a SceneObject (or compatible test double)."""
    bmin = getattr(scene_obj, "bbox_min", None)
    bmax = getattr(scene_obj, "bbox_max", None)
    tf = transform if transform is not None else getattr(scene_obj, "transform", None)
    if bmin is None or bmax is None or tf is None:
        return None
    try:
        min_vals = [float(bmin[0]), float(bmin[1]), float(bmin[2]) if len(bmin) >= 3 else 0.0]
        max_vals = [float(bmax[0]), float(bmax[1]), float(bmax[2]) if len(bmax) >= 3 else 0.0]
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in (*min_vals, *max_vals)):
        return None
    try:
        (px, py, _pz), yaw_deg, mat = _extract_transform_xy_yaw_and_matrix(tf)
    except Exception:
        return None
    if mat is not None:
        xs: list[float] = []
        ys: list[float] = []
        for lx in (min_vals[0], max_vals[0]):
            for ly in (min_vals[1], max_vals[1]):
                for lz in (min_vals[2], max_vals[2]):
                    xs.append(px + mat[0][0] * lx + mat[0][1] * ly + mat[0][2] * lz)
                    ys.append(py + mat[1][0] * lx + mat[1][1] * ly + mat[1][2] * lz)
        return (min(xs), min(ys), max(xs), max(ys))
    return world_xy_aabb_from_local_bbox(min_vals, max_vals, (px, py), yaw_deg)


def _is_floor_furniture_object(obj: Any) -> bool:
    if getattr(obj, "immutable", False):
        return False
    obj_type = getattr(obj, "object_type", None)
    if obj_type is not None:
        type_text = str(getattr(obj_type, "value", obj_type)).lower()
        if any(
            non_floor in type_text
            for non_floor in ("wall_mounted", "ceiling_mounted", "manipuland", "wall", "floor", "ceiling")
        ):
            return False
    return True


def extract_floor_footprints_from_scene(
    scene: Any,
    *,
    exclude_object_ids: Sequence[str] = (),
) -> list[FloorFootprint]:
    """Extract world-frame XY footprints for all floor furniture in a RoomScene."""
    excluded = {str(oid) for oid in exclude_object_ids}
    objects = getattr(scene, "objects", None)
    if not isinstance(objects, Mapping):
        return []
    footprints: list[FloorFootprint] = []
    for raw_id, obj in objects.items():
        oid = str(getattr(obj, "object_id", raw_id))
        if oid in excluded or str(raw_id) in excluded:
            continue
        if not _is_floor_furniture_object(obj):
            continue
        bounds = world_xy_aabb_for_scene_object(obj)
        if bounds is None:
            continue
        bmin = getattr(obj, "bbox_min", None)
        bmax = getattr(obj, "bbox_max", None)
        height_m: float | None = None
        if bmin is not None and bmax is not None and len(bmin) >= 3 and len(bmax) >= 3:
            try:
                dz = float(bmax[2]) - float(bmin[2])
                if math.isfinite(dz) and dz >= 0.0:
                    height_m = dz
            except (TypeError, ValueError):
                height_m = None
        name = str(getattr(obj, "name", oid) or oid)
        category = str(getattr(obj, "category", "") or name)
        try:
            (px, py, _), yaw_deg, _ = _extract_transform_xy_yaw_and_matrix(obj.transform)
        except Exception:
            px = 0.5 * (bounds[0] + bounds[2])
            py = 0.5 * (bounds[1] + bounds[3])
            yaw_deg = 0.0
        footprints.append(
            FloorFootprint(
                object_id=oid,
                name=name,
                category=category,
                bounds_xy=bounds,
                center_xy=(px, py),
                yaw_deg=yaw_deg,
                height_m=height_m,
                is_floor_covering=is_thin_floor_covering(
                    category=category,
                    name=name,
                    height_m=height_m,
                ),
            )
        )
    footprints.sort(key=lambda fp: fp.object_id)
    return footprints


def check_floor_footprint_collision(
    candidate_rect: tuple[float, float, float, float],
    existing_footprints: Sequence[FloorFootprint],
    *,
    candidate_is_floor_covering: bool = False,
    tol: float = 0.01,
) -> list[str]:
    """Return conflicting non-rug floor object IDs overlapping ``candidate_rect``."""
    if candidate_is_floor_covering:
        return []
    conflicts: list[str] = []
    for fp in existing_footprints:
        if fp.is_floor_covering:
            continue
        if rect2d_overlaps(candidate_rect, fp.bounds_xy, tol=tol):
            conflicts.append(fp.object_id)
    return sorted(conflicts)


def _strip_numeric_suffix(label: str) -> str:
    tokens = re.sub(r"[^a-z0-9]+", " ", str(label or "").lower()).split()
    while tokens and tokens[-1].isdigit():
        tokens.pop()
    return "_".join(tokens)


def _footprint_matches_target(fp: FloorFootprint, *, item_category: str, item_name: str) -> bool:
    target_keys = {
        k
        for k in (_strip_numeric_suffix(item_category), _strip_numeric_suffix(item_name))
        if k
    }
    if not target_keys:
        return False
    fp_keys = {
        k
        for k in (
            _strip_numeric_suffix(fp.category),
            _strip_numeric_suffix(fp.name),
            _strip_numeric_suffix(fp.object_id),
        )
        if k
    }
    return bool(target_keys & fp_keys)


def generate_anchor_ring_candidate_slots(
    anchor_bounds_xy: tuple[float, float, float, float],
    item_dimensions_xy: Sequence[float],
    *,
    target_total_count: int,
    side_clearance_m: float = 0.14,
    end_clearance_m: float = 0.14,
    include_ends: bool = True,
) -> list[CandidateSlot]:
    """Generate deterministic inward-facing candidate slots around a rectangular anchor.

    Follows SceneSmith's canonical local +Y front convention:
    - yaw = 0°   -> faces +Y (north)
    - yaw = 180° -> faces -Y (south)
    - yaw = +90° -> faces -X (west)
    - yaw = -90° -> faces +X (east)
    """
    n_total = max(1, int(target_total_count))
    item_w, item_d = float(item_dimensions_xy[0]), float(item_dimensions_xy[1])
    if not (math.isfinite(item_w) and math.isfinite(item_d) and item_w > 0.0 and item_d > 0.0):
        raise ValueError(f"invalid item_dimensions_xy: {item_dimensions_xy}")

    ax0, ay0, ax1, ay1 = map(float, anchor_bounds_xy)
    cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
    span_x, span_y = max(1e-3, ax1 - ax0), max(1e-3, ay1 - ay0)
    x_major = span_x >= span_y

    use_ends = bool(include_ends and n_total >= 4)
    n_sides = n_total - 2 if use_ends else n_total
    n_pos_side = (n_sides + 1) // 2
    n_neg_side = n_sides - n_pos_side

    def _linspace(lo: float, hi: float, count: int) -> list[float]:
        if count <= 0:
            return []
        if count == 1:
            return [0.5 * (lo + hi)]
        step = (hi - lo) / count
        return [lo + (i + 0.5) * step for i in range(count)]

    slots: list[CandidateSlot] = []
    if x_major:
        y_north = ay1 + item_d / 2.0 + float(side_clearance_m)
        y_south = ay0 - item_d / 2.0 - float(side_clearance_m)
        for i, sx in enumerate(_linspace(ax0, ax1, n_pos_side)):
            slots.append(CandidateSlot(x=sx, y=y_north, yaw_deg=180.0, slot_label=f"north_{i}"))
        for i, sx in enumerate(_linspace(ax0, ax1, n_neg_side)):
            slots.append(CandidateSlot(x=sx, y=y_south, yaw_deg=0.0, slot_label=f"south_{i}"))
        if use_ends:
            x_east = ax1 + item_d / 2.0 + float(end_clearance_m)
            x_west = ax0 - item_d / 2.0 - float(end_clearance_m)
            slots.append(CandidateSlot(x=x_east, y=cy, yaw_deg=90.0, slot_label="east_end"))
            slots.append(CandidateSlot(x=x_west, y=cy, yaw_deg=-90.0, slot_label="west_end"))
        # Backup side-expanded slots in case one end is blocked by a doorway or wall.
        if use_ends and n_pos_side + 1 >= 2:
            for i, sx in enumerate(_linspace(ax0, ax1, n_pos_side + 1)):
                slots.append(CandidateSlot(x=sx, y=y_north, yaw_deg=180.0, slot_label=f"backup_north_{i}"))
            for i, sx in enumerate(_linspace(ax0, ax1, n_neg_side + 1)):
                slots.append(CandidateSlot(x=sx, y=y_south, yaw_deg=0.0, slot_label=f"backup_south_{i}"))
    else:
        x_east = ax1 + item_d / 2.0 + float(side_clearance_m)
        x_west = ax0 - item_d / 2.0 - float(side_clearance_m)
        for i, sy in enumerate(_linspace(ay0, ay1, n_pos_side)):
            slots.append(CandidateSlot(x=x_east, y=sy, yaw_deg=90.0, slot_label=f"east_{i}"))
        for i, sy in enumerate(_linspace(ay0, ay1, n_neg_side)):
            slots.append(CandidateSlot(x=x_west, y=sy, yaw_deg=-90.0, slot_label=f"west_{i}"))
        if use_ends:
            y_north = ay1 + item_d / 2.0 + float(end_clearance_m)
            y_south = ay0 - item_d / 2.0 - float(end_clearance_m)
            slots.append(CandidateSlot(x=cx, y=y_north, yaw_deg=180.0, slot_label="north_end"))
            slots.append(CandidateSlot(x=cx, y=y_south, yaw_deg=0.0, slot_label="south_end"))
        if use_ends and n_pos_side + 1 >= 2:
            for i, sy in enumerate(_linspace(ay0, ay1, n_pos_side + 1)):
                slots.append(CandidateSlot(x=x_east, y=sy, yaw_deg=90.0, slot_label=f"backup_east_{i}"))
            for i, sy in enumerate(_linspace(ay0, ay1, n_neg_side + 1)):
                slots.append(CandidateSlot(x=x_west, y=sy, yaw_deg=-90.0, slot_label=f"backup_west_{i}"))
    return slots


def filter_residual_candidate_slots(
    *,
    candidate_slots: Sequence[CandidateSlot],
    item_dimensions_xy: Sequence[float],
    existing_footprints: Sequence[FloorFootprint],
    target_total_count: int,
    item_height_m: float | None = None,
    item_category: str = "",
    item_name: str = "",
    existing_matching_ids: Sequence[str] | None = None,
    room_bounds_xy: tuple[float, float, float, float] | None = None,
    opening_rects_xy: Sequence[tuple[str, tuple[float, float, float, float]]] = (),
    tol: float = 0.01,
    bounds_tol: float = 0.02,
    min_center_spacing_m: float = 0.0,
) -> ResidualSlotFilterResult:
    """Filter candidate floor slots against existing occupancy and truncate to residual deficit.

    Enforces two hard invariants that eliminated the final3 RC-1 failure modes:
    1. ``len(selected_slots) <= max(0, target_total_count - existing_matching_count)``
       so an already-present item (e.g., 1 existing chair when 8 are required) never
       causes 1 + 8 = 9 excess placements.
    2. Every selected slot is disjoint from all non-rug existing floor footprints,
       room bounds, hard opening clearances, and previously accepted batch slots.
    """
    if existing_matching_ids is not None:
        matched_ids = tuple(sorted({str(oid) for oid in existing_matching_ids}))
    else:
        matched_ids = tuple(
            sorted(
                fp.object_id
                for fp in existing_footprints
                if _footprint_matches_target(fp, item_category=item_category, item_name=item_name)
            )
        )
    existing_count = len(matched_ids)
    deficit = max(0, int(target_total_count) - existing_count)
    cand_is_covering = is_thin_floor_covering(
        category=item_category,
        name=item_name,
        height_m=item_height_m,
    )

    selected: list[CandidateSlot] = []
    selected_rects: list[tuple[float, float, float, float]] = []
    rejected: list[dict[str, Any]] = []

    for idx, slot in enumerate(candidate_slots):
        slot_dict = {
            "index": idx,
            "x": round(float(slot.x), 4),
            "y": round(float(slot.y), 4),
            "yaw_deg": round(float(slot.yaw_deg), 2),
            "slot_label": slot.slot_label,
        }
        if len(selected) >= deficit:
            rejected.append({**slot_dict, "reason": "exceeds_residual_deficit", "conflicting_object_ids": []})
            continue

        rect = world_xy_aabb_from_dimensions(slot.x, slot.y, item_dimensions_xy, slot.yaw_deg)

        if room_bounds_xy is not None:
            rx0, ry0, rx1, ry1 = map(float, room_bounds_xy)
            if (
                rect[0] < rx0 - bounds_tol
                or rect[1] < ry0 - bounds_tol
                or rect[2] > rx1 + bounds_tol
                or rect[3] > ry1 + bounds_tol
            ):
                rejected.append({**slot_dict, "reason": "outside_room_bounds", "conflicting_object_ids": []})
                continue

        opening_hits = [
            str(oid)
            for oid, orect in opening_rects_xy
            if rect2d_overlaps(rect, orect, tol=tol)
        ]
        if opening_hits:
            rejected.append(
                {
                    **slot_dict,
                    "reason": "overlaps_opening_clearance",
                    "conflicting_object_ids": sorted(opening_hits),
                }
            )
            continue

        floor_hits = check_floor_footprint_collision(
            rect,
            existing_footprints,
            candidate_is_floor_covering=cand_is_covering,
            tol=tol,
        )
        if floor_hits:
            rejected.append(
                {
                    **slot_dict,
                    "reason": "overlaps_existing_floor_object",
                    "conflicting_object_ids": floor_hits,
                }
            )
            continue

        batch_conflict = False
        if not cand_is_covering:
            for prev_slot, prev_rect in zip(selected, selected_rects):
                if rect2d_overlaps(rect, prev_rect, tol=tol):
                    batch_conflict = True
                    break
                if min_center_spacing_m > 0.0:
                    dist = math.hypot(float(slot.x) - float(prev_slot.x), float(slot.y) - float(prev_slot.y))
                    if dist + 1e-6 < float(min_center_spacing_m):
                        batch_conflict = True
                        break
        if batch_conflict:
            rejected.append({**slot_dict, "reason": "overlaps_selected_slot", "conflicting_object_ids": []})
            continue

        selected.append(slot)
        selected_rects.append(rect)

    return ResidualSlotFilterResult(
        target_total_count=int(target_total_count),
        existing_matching_count=existing_count,
        residual_deficit=deficit,
        existing_matching_ids=matched_ids,
        selected_slots=tuple(selected),
        rejected_slots=tuple(rejected),
    )


def plan_residual_anchor_ring_slots(
    *,
    anchor_bounds_xy: tuple[float, float, float, float],
    item_dimensions_xy: Sequence[float],
    existing_footprints: Sequence[FloorFootprint],
    target_total_count: int,
    item_height_m: float | None = None,
    item_category: str = "",
    item_name: str = "",
    existing_matching_ids: Sequence[str] | None = None,
    room_bounds_xy: tuple[float, float, float, float] | None = None,
    opening_rects_xy: Sequence[tuple[str, tuple[float, float, float, float]]] = (),
    side_clearance_m: float = 0.14,
    end_clearance_m: float = 0.14,
    tol: float = 0.01,
    bounds_tol: float = 0.02,
    min_center_spacing_m: float = 0.0,
) -> ResidualSlotFilterResult:
    """Select the best collision-free residual anchor-ring pattern for ``target_total_count``.

    Evaluates deterministic ring topologies in priority order and returns the
    first topology that fills the full ``residual_deficit`` (or the highest
    collision-free count achievable when room/door geometry is tightly constrained):
    1. Symmetric two-end ring (e.g., 3N + 3S + 1E + 1W for 8 chairs).
    2. Single-end-open ring (e.g., 4S + 3N + 1E or 3S + 4N + 1E when a doorway
       blocks one end of the table).
    3. Side-only two-row layout (e.g., 4N + 4S when both ends are constrained).
    """
    n_total = max(1, int(target_total_count))
    item_w, item_d = float(item_dimensions_xy[0]), float(item_dimensions_xy[1])
    ax0, ay0, ax1, ay1 = map(float, anchor_bounds_xy)
    cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
    x_major = (ax1 - ax0) >= (ay1 - ay0)

    def _linspace(lo: float, hi: float, count: int) -> list[float]:
        if count <= 0:
            return []
        if count == 1:
            return [0.5 * (lo + hi)]
        step = (hi - lo) / count
        return [lo + (i + 0.5) * step for i in range(count)]

    def _make_pattern(n_pos: int, n_neg: int, *, include_pos_end: bool, include_neg_end: bool) -> list[CandidateSlot]:
        out: list[CandidateSlot] = []
        if x_major:
            y_n = ay1 + item_d / 2.0 + float(side_clearance_m)
            y_s = ay0 - item_d / 2.0 - float(side_clearance_m)
            for i, sx in enumerate(_linspace(ax0, ax1, n_pos)):
                out.append(CandidateSlot(x=sx, y=y_n, yaw_deg=180.0, slot_label=f"north_{i}"))
            for i, sx in enumerate(_linspace(ax0, ax1, n_neg)):
                out.append(CandidateSlot(x=sx, y=y_s, yaw_deg=0.0, slot_label=f"south_{i}"))
            if include_pos_end:
                out.append(CandidateSlot(x=ax1 + item_d / 2.0 + float(end_clearance_m), y=cy, yaw_deg=90.0, slot_label="east_end"))
            if include_neg_end:
                out.append(CandidateSlot(x=ax0 - item_d / 2.0 - float(end_clearance_m), y=cy, yaw_deg=-90.0, slot_label="west_end"))
        else:
            x_e = ax1 + item_d / 2.0 + float(side_clearance_m)
            x_w = ax0 - item_d / 2.0 - float(side_clearance_m)
            for i, sy in enumerate(_linspace(ay0, ay1, n_pos)):
                out.append(CandidateSlot(x=x_e, y=sy, yaw_deg=90.0, slot_label=f"east_{i}"))
            for i, sy in enumerate(_linspace(ay0, ay1, n_neg)):
                out.append(CandidateSlot(x=x_w, y=sy, yaw_deg=-90.0, slot_label=f"west_{i}"))
            if include_pos_end:
                out.append(CandidateSlot(x=cx, y=ay1 + item_d / 2.0 + float(end_clearance_m), yaw_deg=180.0, slot_label="north_end"))
            if include_neg_end:
                out.append(CandidateSlot(x=cx, y=ay0 - item_d / 2.0 - float(end_clearance_m), yaw_deg=0.0, slot_label="south_end"))
        return out

    patterns: list[list[CandidateSlot]] = []
    if n_total >= 4:
        n_sides_2 = n_total - 2
        patterns.append(_make_pattern((n_sides_2 + 1) // 2, n_sides_2 // 2, include_pos_end=True, include_neg_end=True))
        n_sides_1 = n_total - 1
        hi_s, lo_s = (n_sides_1 + 1) // 2, n_sides_1 // 2
        patterns.append(_make_pattern(lo_s, hi_s, include_pos_end=True, include_neg_end=False))
        patterns.append(_make_pattern(hi_s, lo_s, include_pos_end=True, include_neg_end=False))
        patterns.append(_make_pattern(lo_s, hi_s, include_pos_end=False, include_neg_end=True))
        patterns.append(_make_pattern(hi_s, lo_s, include_pos_end=False, include_neg_end=True))
    patterns.append(_make_pattern((n_total + 1) // 2, n_total // 2, include_pos_end=False, include_neg_end=False))

    best: ResidualSlotFilterResult | None = None
    for cand_slots in patterns:
        res = filter_residual_candidate_slots(
            candidate_slots=cand_slots,
            item_dimensions_xy=item_dimensions_xy,
            item_height_m=item_height_m,
            item_category=item_category,
            item_name=item_name,
            existing_footprints=existing_footprints,
            target_total_count=n_total,
            existing_matching_ids=existing_matching_ids,
            room_bounds_xy=room_bounds_xy,
            opening_rects_xy=opening_rects_xy,
            tol=tol,
            bounds_tol=bounds_tol,
            min_center_spacing_m=min_center_spacing_m,
        )
        if best is None or len(res.selected_slots) > len(best.selected_slots):
            best = res
        if len(res.selected_slots) >= res.residual_deficit:
            return res
    assert best is not None
    return best
