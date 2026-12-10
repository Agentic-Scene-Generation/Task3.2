"""Reviewed geometry provenance and content identity for single-room visits."""
from __future__ import annotations

import hashlib
import json
import math
import re


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def geometry_keys(entry: dict) -> set[str]:
    """Return known geometry identities. Unknown sources require explicit quarantine."""
    parent = entry["parent_sha256"]
    kind = entry.get("geometry_source")
    if kind is None:  # Historical, fully specified parent records.
        if not sha(parent):
            raise ValueError("missing verified geometry parent")
        return {parent}
    if kind == "unknown":
        if parent is not None or not entry.get("unknown_reason") or not entry.get("potential_overlaps"):
            raise ValueError("unknown geometry requires a reason and potentially affected entries")
        return set()
    keys = set()
    if kind == "fresh_text":
        if parent is not None or entry.get("ancestors"):
            raise ValueError("fresh text cannot have input geometry")
    elif kind == "reused":
        chain = entry.get("ancestors")
        if not sha(parent) or not isinstance(chain, list) or not all(map(sha, chain)) or not entry.get("source_ref"):
            raise ValueError("reused geometry requires its source, digest and derivation chain")
        keys.update([parent, *chain])
    else:
        raise ValueError("unknown geometry source type")
    generated = entry.get("generated_geometry_sha256")
    if generated is not None:
        if not sha(generated):
            raise ValueError("invalid generated geometry fingerprint")
        keys.add(generated)
    return keys


def geometry_digest(house: dict) -> str:
    """Hash the delivered single room's wall segments, height and physical openings."""
    layout = house["layout"]
    rooms = layout["placed_rooms"]
    if not isinstance(rooms, list) or len(rooms) != 1 or len(rooms[0]["walls"]) < 3:
        raise ValueError("expected a placed single-room shell")
    walls = []
    for wall in rooms[0]["walls"]:
        a, b = (tuple(map(float, wall[k])) for k in ("start_point", "end_point"))
        if len(a) != 2 or len(b) != 2 or a == b:
            raise ValueError("invalid wall endpoints")
        openings = []
        for op in wall["openings"]:
            distance = float(op["position_along_wall"])
            if b < a:
                distance = math.dist(a, b) - distance
            openings.append((op["opening_type"], distance, float(op["width"]),
                             float(op["height"]), float(op["sill_height"])))
        walls.append((min(a, b), max(a, b), sorted(openings)))
    data = [float(layout["wall_height"]), sorted(walls)]
    return hashlib.sha256(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
