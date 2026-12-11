"""Reviewed geometry provenance and content identity for single-room visits."""
from __future__ import annotations

import hashlib
import json
import math
import re


SHELL_VERSION = "shell-world-um/v2"


def historical_keys(entry: dict) -> set[str]:
    """Collect all reviewed input shells independently of the current start mode."""
    keys = set()
    for row in entry.get("historical_inputs", []):
        if not row.get("run_id") or row["status"] not in {"verified", "missing", "mismatch"}:
            raise ValueError("invalid historical input record")
        if row["status"] == "verified":
            if (not row.get("path") or not row.get("copy_path") or not sha(row.get("raw_sha256"))
                    or row.get("shell_version") != SHELL_VERSION or not sha(row.get("shell_sha256"))):
                raise ValueError("incomplete verified historical shell")
            keys.add(row["shell_sha256"])
        elif not isinstance(row.get("potential_overlaps"), list):
            raise ValueError("unresolved input requires a reviewed list of affected candidates")
        if row["status"] == "mismatch":
            # Alternatives are bound to individual files; neither is certified as consumed.
            for item in row["possible_shells"]:
                if item["shell_version"] != SHELL_VERSION or not sha(item["shell_sha256"]):
                    raise ValueError("invalid possible historical shell")
                keys.add(item["shell_sha256"])
    return keys


def possible_shells(root, row: dict) -> list[dict]:
    """Derive each possible shell from a checksum-bound side of a disputed input."""
    from scenesmith.scene_expert.replay_provenance import inside

    alternatives = []
    for side, ref, checksum in (("parent", "path", "raw_sha256"), ("copy", "copy_path", "copy_sha256")):
        raw = inside(root, row[ref]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row[checksum]:
            raise ValueError("disputed historical file no longer matches its bound checksum")
        alternatives.append(dict(side=side, path=row[ref], raw_sha256=row[checksum], shell_version=SHELL_VERSION,
                                 shell_sha256=geometry_digest({"layout": json.loads(raw)})))
    return alternatives


def verify_historical_inputs(root, entry: dict) -> dict:
    """Re-derive signed history from the input and the actual consumed copy."""
    from scenesmith.scene_expert.replay_provenance import inside
    history = []
    for row in entry["historical_inputs"]:
        if row["status"] == "mismatch":
            possible = possible_shells(root, row)
            if "possible_shells" in row and row["possible_shells"] != possible:
                raise ValueError("possible shell differs from its bound original")
            row = dict(row, possible_shells=possible)
        history.append(row)
        if row["status"] == "verified":
            raw = inside(root, row["path"]).read_bytes()
            if (hashlib.sha256(raw).hexdigest() != row["raw_sha256"]
                    or inside(root, row["copy_path"]).read_bytes() != raw
                    or geometry_digest({"layout": json.loads(raw)}) != row["shell_sha256"]):
                raise ValueError("historical input, consumed copy or shell digest changed")
    reviewed = dict(entry, historical_inputs=history)
    historical_keys(reviewed)
    return reviewed


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def geometry_keys(entry: dict) -> set[str]:
    """Return known geometry identities. Unknown sources require explicit quarantine."""
    parent = entry["parent_sha256"]
    kind = entry.get("geometry_source")
    if kind is None:  # Historical, fully specified parent records.
        if not sha(parent):
            raise ValueError("missing verified geometry parent")
        return historical_keys(entry) | {parent}
    if kind == "unknown":
        if parent is not None or not entry.get("unknown_reason") or not entry.get("potential_overlaps"):
            raise ValueError("unknown geometry requires a reason and potentially affected entries")
        return historical_keys(entry)
    keys = historical_keys(entry)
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
    def um(value):
        return round(float(value) * 1_000_000)

    walls = []
    for wall in rooms[0]["walls"]:
        a, b = (tuple(map(float, wall[k])) for k in ("start_point", "end_point"))
        if len(a) != 2 or len(b) != 2 or a == b:
            raise ValueError("invalid wall endpoints")
        openings = []
        for op in wall["openings"]:
            fraction = float(op["position_along_wall"]) / math.dist(a, b)
            center = tuple(um(x + fraction * (y - x)) for x, y in zip(a, b))
            openings.append((op["opening_type"], center, um(op["width"]),
                             um(op["height"]), um(op["sill_height"])))
        ends = sorted((tuple(map(um, a)), tuple(map(um, b))))
        walls.append((ends, sorted(openings)))
    data = [SHELL_VERSION, um(layout["wall_height"]), sorted(walls)]
    return hashlib.sha256(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
