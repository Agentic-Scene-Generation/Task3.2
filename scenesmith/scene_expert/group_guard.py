"""Evaluate the frozen 477 rubric against state-bound native measurements."""

from __future__ import annotations

import math
from pathlib import Path

from scenesmith.scene_expert.group_guard_mesh import measure
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import digest

MODE = "477_mesh.v1"
FIELDS = ("use_region", "altar", "walkway")


def unknown():
    return dict.fromkeys(FIELDS, "unknown")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_rubric(root, spec):
    ref = spec["mesh_rubric"]
    rule = bound_json(root, ref, "frozen 477 use and protection rubric")
    seats = rule.get("seat_ids")
    if (
        spec.get("use_mode") != MODE
        or rule.get("schema_version") != MODE
        or rule.get("support") != "local_mesh_contact"
        or rule.get("walk_model") != "west_door_disk_rug_walkable"
        or rule.get("split") != "train"
        or not rule.get("reviewer")
        or not isinstance(seats, list)
        or len(seats) != 4
        or len(set(seats)) != 4
        or len(set([*seats, rule["altar_id"], rule["rug_id"]])) != 6
        or not all(
            isinstance(k, str) and k
            for k in [*seats, rule["altar_id"], rule["rug_id"], rule["door_id"]]
        )
    ):
        raise ValueError("invalid frozen 477 object or semantics binding")
    for name in ("edge_range", "overlap_range"):
        a, b = rule[name]
        if not (_number(a) and _number(b) and a <= b):
            raise ValueError("invalid calibrated use range")
    if not 0 <= rule["overlap_range"][0] <= rule["overlap_range"][1] <= 1:
        raise ValueError("invalid footprint overlap range")
    for name in (
        "altar_center_tol_m",
        "altar_min_overlap",
        "position_tol_m",
        "rotation_tol_deg",
        "gap_tol_m",
        "penetration_tol_m",
        "disk_diameter_m",
        "approach_slack_m",
    ):
        if not _number(rule[name]) or rule[name] < 0:
            raise ValueError("invalid calibrated safeguard parameter: " + name)
    if (
        rule["disk_diameter_m"] <= 0
        or rule["altar_min_overlap"] > 1
        or rule["rotation_tol_deg"] > 180
    ):
        raise ValueError("invalid altar or disk envelope")
    calibration = bound_json(
        root, rule["calibration"], "frozen TRAIN calibration record"
    )
    if (
        calibration.get("reviewer") != rule["reviewer"]
        or calibration.get("outcomes_unseen") is not True
        or not calibration.get("disagreement_rule")
        or not calibration.get("controls")
        or any(
            c.get("split") != "train" or not c.get("anonymous_id")
            for c in calibration["controls"]
        )
    ):
        raise ValueError("rubric lacks independent TRAIN-only calibration")
    from scenesmith.scene_expert.replay_provenance import bound_file

    for control in calibration["controls"]:
        bound_file(root, control["source"], "anonymous TRAIN calibration control")
    return rule


def packet(root, plan, state, routes=None):
    """Produce a reviewable packet; the consumer replays the same mesh measurements."""
    spec = plan["spec"]
    rule = load_rubric(root, spec)
    return dict(
        schema_version="sceneexpert.477_mesh_observation.v1",
        rubric_sha256=spec["mesh_rubric"]["sha256"],
        raw_state_sha256=digest(state),
        measurements=measure(root, plan, state, rule, routes),
    )


def _combine(labels):
    return (
        "fail"
        if "fail" in labels
        else "pass" if labels and all(v == "pass" for v in labels) else "unknown"
    )


def decide(rule, data, pre_pose):
    """Apply inclusive frozen boundaries. A failed candidate path alone cannot disprove access."""
    from scipy.spatial.transform import Rotation
    import numpy as np

    seats = rule["seat_ids"]
    low, high = rule["edge_range"]
    ol, oh = rule["overlap_range"]
    use = all(
        low <= data["use_region"][k]["signed_half_widths"] <= high
        and ol <= data["use_region"][k]["overlap"] <= oh
        for k in seats
    )
    altar = data["altar"]
    pos = altar["pose"]
    distance = math.dist(pos["translation"], pre_pose["translation"])
    old, new = (
        Rotation.from_quat(np.roll(p["rotation_wxyz"], -1)) for p in (pre_pose, pos)
    )
    angle = math.degrees((old.inv() * new).magnitude())
    good = (
        altar["center_offset_m"] <= rule["altar_center_tol_m"]
        and altar["overlap"] >= rule["altar_min_overlap"]
        and distance <= rule["position_tol_m"]
        and angle <= rule["rotation_tol_deg"]
    )
    contacts = altar["contacts"]
    gaps = [p["gap_m"] for p in contacts]
    # A single lowest vertex cannot certify a stable area of local support.
    support = "unknown"
    if (
        len(contacts) >= 3
        and np.linalg.matrix_rank(
            np.array([p["xyz"][:2] for p in contacts]) - contacts[0]["xyz"][:2]
        )
        == 2
    ):
        support = (
            "pass"
            if all(
                g is not None and -rule["penetration_tol_m"] <= g <= rule["gap_tol_m"]
                for g in gaps
            )
            else "fail"
        )
    radius = rule["disk_diameter_m"] / 2
    access = []
    for key in seats:
        row = data["walkway"][key]
        if row["door_width_m"] < 2 * radius or row["portal_clearance_m"] < radius:
            access.append("fail")
        elif (
            row["clearance_m"] is not None
            and row["clearance_m"] >= radius
            and radius <= row["end_distance_m"] <= radius + rule["approach_slack_m"]
        ):
            access.append("pass")
        else:
            access.append("unknown")
    return dict(
        use_region="pass" if use else "fail",
        altar=support if good else "fail",
        walkway=_combine(access),
    )


def safeguards(
    root: Path, plan: dict, raw: dict, native: dict, review: dict, pre_pose: dict
):
    """Validate per-item evidence and recompute it, sharing work when all items cite one packet."""
    spec = plan["spec"]
    rule = load_rubric(root, spec)
    if review.get("rubric") != spec["mesh_rubric"] or review.get(
        "raw_state_sha256"
    ) != digest(raw):
        raise ValueError("review state or rubric differs from actual endpoint")
    geometry = native["geometry"]
    if sorted(geometry["subject_ids"]) != sorted(rule["seat_ids"]) or geometry[
        "target_ids"
    ] != [rule["rug_id"]]:
        return unknown()
    result = unknown()
    checked = {}
    for name in FIELDS:
        obs = review.get("observations", {}).get(name, {})
        ref = obs.get("evidence")
        if not ref:
            continue
        identity = (ref["path"], ref["sha256"])
        if identity not in checked:
            record = bound_json(root, ref, "477 measured evidence")
            values = record.get("measurements")
            if not isinstance(values, dict) or not values:
                continue
            if (
                record.get("schema_version") != "sceneexpert.477_mesh_observation.v1"
                or record.get("rubric_sha256") != spec["mesh_rubric"]["sha256"]
                or record.get("raw_state_sha256") != digest(raw)
            ):
                raise ValueError("measurement state, schema or rubric mismatch")
            paths = {
                k: r.get("route_xy", []) for k, r in values.get("walkway", {}).items()
            }
            actual = measure(root, plan, raw, rule, paths)
            decisions = decide(rule, actual, pre_pose)
            checked[identity] = {
                k: decisions[k] if k in values and actual[k] == values[k] else "unknown"
                for k in FIELDS
            }
        measured = checked[identity][name]
        stated = obs.get("label")
        if measured != "unknown" and stated in ("pass", "fail") and stated != measured:
            raise ValueError("review label contradicts measured " + name)
        result[name] = measured if stated == measured else "unknown"
    return result


def window_status(before, after, moved, complete, actions):
    """Keep damage, native angular outcome and attribution as independent observations."""

    def guards(side):
        return [
            side["physics"],
            *side["protected"].values(),
            *side["safeguards"].values(),
        ]

    prior, current = guards(before), guards(after)
    if "fail" in prior:
        return "inapplicable_protection"
    if "unknown" in prior:
        return "unknown"
    a, b = before["native_angle"], after["native_angle"]
    if "fail" in current or (a, b) == ("pass", "fail"):
        return "damage"
    if "unknown" in current or "unknown" in (a, b):
        return "unknown"
    if complete and not actions:
        return "no_successful_mutation"
    if not moved:
        return "unknown"
    return "positive" if (a, b) == ("fail", "pass") else "no_improvement"


def verify_post_reader(root, plan, review):
    """Bind every mesh outcome signer to the roster in the original source plan."""
    from scenesmith.scene_expert.group_calibration import eligible_reader

    roster = plan.get("reader_roster")
    eligible_reader(root, roster, review.get("reviewer"))
    if review.get("reader_roster", roster) != roster:
        raise ValueError("outcome review names another reader roster")


def outcome_reviews(root, criteria, plan_sha):
    """Read a separately frozen outcome annex only for a member of its original roster."""
    if set(criteria) != {"batch", "outcome_annex"}:
        raise ValueError(
            "mesh reviews require a parent batch and separate outcome annex"
        )
    batch = bound_json(root, criteria["batch"], "original source roster")
    annex = bound_json(root, criteria["outcome_annex"], "signed outcome annex")
    if (
        batch.get("kind") != "source"
        or not any(p["sha256"] == plan_sha for p in batch["plans"])
        or annex.get("schema_version") != "sceneexpert.group_outcomes.v1"
        or annex.get("parent_batch_sha256") != criteria["batch"]["sha256"]
        or not annex.get("reviewer")
        or not isinstance(annex.get("post_reviews"), dict)
    ):
        raise ValueError("outcome annex differs from the original source roster")
    (plan_ref,) = [ref for ref in batch["plans"] if ref["sha256"] == plan_sha]
    verify_post_reader(root, bound_json(root, plan_ref, "original source plan"), annex)
    return annex["post_reviews"]


def main():
    """Measure one recorded endpoint using the plan's rubric, without changing originals."""
    import argparse
    import json
    from scenesmith.scene_expert.slow_memory.paired import read_json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    plan = read_json(args.plan)
    if (
        plan["task"]["namespace"],
        plan["task"]["task_id"],
        plan["task"]["split"],
        plan["start"]["mode"],
    ) != ("sceneeval500", "477", "train", "exact_snapshot"):
        parser.error("a 477 exact TRAIN source is required")
    data = packet(root, plan, read_json(args.state))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(
            data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
