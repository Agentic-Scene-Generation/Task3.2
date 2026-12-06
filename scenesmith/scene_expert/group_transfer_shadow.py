"""CPU-only furniture proposal diagnostics, outside the online selector and bank writer."""

from __future__ import annotations

import math
from pathlib import Path

from scenesmith.scene_expert.group_evidence import read_experience
from scenesmith.scene_expert.replay_provenance import bound_json

SEATS = {"chair", "armchair", "lounge_chair", "stool", "floor_cushion"}
EPS = 1e-9


def _angle_label(anchor, members):
    from scenesmith.scenebenchmark_critic.core.surround import evaluate_ring

    anchor_id = "__shadow_anchor__"
    if anchor_id in members:
        return "unknown"
    points = {**members, anchor_id: anchor}
    objects = [{"id": k, "bbox_world": {"center": v}} for k, v in points.items()]
    return evaluate_ring(
        list(members),
        [anchor_id],
        objects,
        {"count": len(members), "quantifier": "exactly"},
    )["label"]


def _ring(anchor, members):
    """Measure counterclockwise bearings from horizontal box centers."""
    if len(members) < 3 or len(anchor) != 2 or not all(map(math.isfinite, anchor)):
        return None
    ring = {}
    for key, point in members.items():
        if len(point) != 2 or not all(map(math.isfinite, point)):
            return None
        x, y = (p - a for p, a in zip(point, anchor))
        radius = math.hypot(x, y)
        if not math.isfinite(radius) or radius <= 0:
            return None
        ring[key] = (math.atan2(y, x) % math.tau, radius)
    arcs = _arcs(ring)
    return ring if min(length for _, length in arcs) > EPS else None


def _arcs(ring):
    angles = sorted(theta for theta, radius in ring.values())
    return [(a, (b - a) % math.tau) for a, b in zip(angles, angles[1:] + angles[:1])]


def _neighbors(ring, member):
    theta = ring[member][0]
    others = [pos[0] for key, pos in ring.items() if key != member]
    return (
        min((theta - a) % math.tau for a in others) / math.tau,
        min((a - theta) % math.tau for a in others) / math.tau,
    )


def _largest_after_removal(ring, member):
    arcs = sorted(
        _arcs({k: v for k, v in ring.items() if k != member}), key=lambda arc: -arc[1]
    )
    return arcs[0] if arcs[0][1] - arcs[1][1] > EPS else None


def encode_move(anchor, before, after, moved):
    """Encode one observed translation into a unique empty arc, preserving chirality."""
    if moved not in before or before.keys() != after.keys():
        return None
    if any(before[k] != after[k] for k in before if k != moved):
        return None
    src, dst = _ring(anchor, before), _ring(anchor, after)
    if src is None or dst is None or _angle_label(anchor, before) != "fail":
        return None
    if _angle_label(anchor, after) != "pass":
        return None
    arc = _largest_after_removal(src, moved)
    if arc is None:
        return None
    start, width = arc
    fraction = ((dst[moved][0] - start) % math.tau) / width
    if not 0 < fraction < 1:
        return None
    return {
        "neighbor_turns": _neighbors(src, moved),
        "radius_ratio": dst[moved][1] / src[moved][1],
        "arc_fraction": fraction,
    }


def read_operator(root: Path, entry: dict) -> dict:
    """Recover a local operation only from an independently replayed positive TRAIN window."""
    task, spec = entry["task"], entry["spec"]
    row = read_experience(
        root, entry["window"], spec, task, criteria=entry.get("criteria")
    )
    rule = spec["constraint"]
    members = rule["subjects"]
    if (
        task["split"] != "train"
        or row["status"] != "positive"
        or members["category"] not in SEATS
        or members.get("secondary_category")
        or len(row["actions"]) != 1
        or len(row["explained_ids"]) != 1
    ):
        return {"reason": "no_verified_single_seat_move"}
    (action,), (member,) = row["actions"], row["explained_ids"]
    if action["tool"] != "move_furniture_tool" or action["objects"] != [member]:
        return {"reason": "unbound_move"}
    window = bound_json(root, entry["window"], "shadow source window")
    anchors, poses = [], []
    for side in ("before", "after"):
        geometry = row[side]["geometry"]
        if len(geometry["target_ids"]) != 1 or member not in geometry["subject_ids"]:
            return {"reason": "unbound_group"}
        report = bound_json(root, window[side]["report"], "shadow source geometry")
        bound_ids = set(geometry["subject_ids"]) | set(geometry["target_ids"])
        centers = {
            obj["id"]: obj["bbox_world"]["center"][:2]
            for obj in report["case_pack"]["scene_geometry"]["objects"]
            if obj["id"] in bound_ids
        }
        anchors.append(centers[geometry["target_ids"][0]])
        poses.append({k: centers[k] for k in geometry["subject_ids"]})
    move = encode_move(anchors[0], *poses, member) if anchors[0] == anchors[1] else None
    if move is None:
        return {"reason": "ambiguous_or_unrepresented_operation"}
    return {
        "version": "sceneexpert.shadow_seat_move.v1",
        "operation": move,
        "source_family": task["family"],
        "source_row": task["raw_row_sha256"],
        "source_member": member,
        "member_role": members["category"],
        "anchor_role": rule["targets"]["category"],
        "action": action,
        "window": entry["window"],
        "payload": window["payload"],
        "endpoints": {s: window[s] for s in ("before", "after")},
        "criteria": entry.get("criteria"),
        "protected_checks": spec["protected_checks"],
        "source_safeguards": row["after"].get("safeguards", row["after"]["protected"]),
    }


def project_move(operation: dict, anchor, members) -> dict:
    """Instantiate a diagnostic candidate in target coordinates; no execution or label."""
    ring = _ring(anchor, members)
    if ring is None or _angle_label(anchor, members) != "fail":
        return {"reason": "unbound_or_no_angular_failure"}
    turns = operation.get("neighbor_turns")
    ratio, fraction = operation.get("radius_ratio"), operation.get("arc_fraction")
    if not isinstance(turns, (list, tuple)) or len(turns) != 2:
        return {"reason": "invalid_operation"}
    if not all(
        type(v) in (int, float) and math.isfinite(v) for v in (*turns, ratio, fraction)
    ):
        return {"reason": "invalid_operation"}
    if not (all(0 < turn < 1 for turn in turns) and ratio > 0 and 0 < fraction < 1):
        return {"reason": "invalid_operation"}
    # Match the moved seat's ordered neighboring gaps. A tie has no preferred member.
    ranked = sorted((math.dist(_neighbors(ring, k), turns), k) for k in members)
    if ranked[1][0] - ranked[0][0] <= EPS:
        return {"reason": "ambiguous_member"}
    member = ranked[0][1]
    arc = _largest_after_removal(ring, member)
    if arc is None:
        return {"reason": "ambiguous_arc"}
    theta = arc[0] + fraction * arc[1]
    radius = ratio * ring[member][1]
    point = [anchor[0] + radius * math.cos(theta), anchor[1] + radius * math.sin(theta)]
    if not all(map(math.isfinite, point)):
        return {"reason": "invalid_operation"}
    return {"member": member, "xy": point, "reason": "geometric_candidate"}


def screen_target(
    operator: dict,
    task: dict,
    member_role: str,
    anchor,
    members,
    *,
    required_checks,
    evaluate_target,
) -> dict:
    """Apply a supplied target-local predicate to a shadow candidate on a screened prestate.

    The caller owns frozen split/exposure, exact prestate and verifier registration.
    This diagnostic cannot authorize a target, execute a move or certify a positive.
    The same evaluator can score rule candidates on those same coordinates.
    """
    if (
        "operation" not in operator
        or task.get("split") != "development"
        or not task.get("family")
        or task["family"] == operator["source_family"]
        or not task.get("raw_row_sha256")
        or task["raw_row_sha256"] == operator["source_row"]
        or member_role not in SEATS
    ):
        return {"reason": "ineligible_source_or_target"}
    if not required_checks or evaluate_target is None:
        return {"reason": "missing_target_protection"}
    candidate = project_move(operator["operation"], anchor, members)
    if "xy" not in candidate:
        return candidate
    poses = dict(members)
    poses[candidate["member"]] = candidate["xy"]
    verdicts = evaluate_target(anchor, poses)
    protected = (
        isinstance(verdicts, dict)
        and set(verdicts) == set(required_checks)
        and all(v == "pass" for v in verdicts.values())
    )
    angle_pass = _angle_label(anchor, poses) == "pass"
    return {
        "candidate": candidate,
        "target_checks": verdicts,
        "angle_pass": angle_pass,
        "reason": "shadow_pass" if angle_pass and protected else "target_veto",
    }
