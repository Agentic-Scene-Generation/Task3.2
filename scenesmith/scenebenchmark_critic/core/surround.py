"""Native furniture group geometry. Direction coverage does not certify physical use."""

from __future__ import annotations

from collections import Counter
import math

RULE = "sceneexpert.native_surround.v2"


def evaluate_ring(members: list[str], anchors: list[str], objects: list[dict], selector: dict) -> dict:
    """Evaluate one complete, finite binding on the circle, in radians internally."""
    result = {"rule": RULE, "subject_ids": members, "target_ids": anchors,
              "label": "unknown", "reason": "incomplete_or_ambiguous_group_binding"}
    counts = Counter(row.get("id") for row in objects)
    ids = anchors + members
    expected = (selector.get("count") or 0) + (selector.get("secondary_count") or 0)
    if (len(anchors) != 1 or len(members) < max(3, expected)
            or selector.get("quantifier") == "exactly" and expected and len(members) != expected
            or len(set(ids)) != len(ids) or any(counts[k] != 1 for k in ids)):
        return result
    centers = {}
    for row in objects:
        if row.get("id") not in ids:
            continue
        xy = (row.get("bbox_world") or {}).get("center")
        if not isinstance(xy, (list, tuple)) or len(xy) < 2 or not all(
            type(v) in (int, float) and math.isfinite(v) for v in xy[:2]
        ):
            return dict(result, reason="undefined_center")
        centers[row["id"]] = xy[:2]
    x, y = centers[anchors[0]]
    angles = []
    for member in members:
        dx, dy = centers[member][0] - x, centers[member][1] - y
        if not (math.isfinite(dx) and math.isfinite(dy)) or (dx == 0 and dy == 0):
            return dict(result, reason="undefined_bearing")
        angles.append(math.atan2(dy, dx))
    angles.sort()
    gaps = [b - a for a, b in zip(angles, angles[1:])]
    gaps.append(math.tau - (angles[-1] - angles[0]))
    return dict(result, label="pass" if max(gaps) <= math.pi else "fail",
                reason="maximum_circular_gap", angular_gaps_deg=list(map(math.degrees, gaps)))
