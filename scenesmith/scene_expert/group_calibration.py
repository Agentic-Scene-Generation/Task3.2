"""Verify independent, field-specific TRAIN calibration before a 477 collection."""

from __future__ import annotations

from pathlib import Path

from scenesmith.scene_expert.group_blind_controls import screened_controls
from scenesmith.scene_expert.replay_provenance import bound_file, bound_json
from scenesmith.scene_expert.slow_memory.paired import read_json

THRESHOLDS = {
    "use_region": ("edge_range", "overlap_range"),
    "altar": (
        "altar_center_tol_m",
        "altar_min_overlap",
        "position_tol_m",
        "rotation_tol_deg",
        "gap_tol_m",
        "penetration_tol_m",
    ),
    "walkway": ("disk_diameter_m", "approach_slack_m"),
}


def eligible_reader(root: Path, ref: dict, reviewer: str) -> dict:
    """Verify the custodian-frozen roster bound before candidate disclosure."""
    if not ref:
        raise ValueError("missing frozen independent reader roster")
    roster = bound_json(root, ref, "independent reader roster")
    names = roster.get("independent_readers")
    custodian = roster.get("custodian")
    if (
        roster.get("frozen_before_candidate_disclosure") is not True
        or not isinstance(custodian, str)
        or not custodian.strip()
        or not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n.strip() == n and n for n in names)
        or len(names) != len(set(names))
        or custodian in names
        or reviewer not in names
    ):
        raise ValueError("ineligible independent reader or invalid custodian roster")
    return roster


def control_measurement(root: Path, contact: dict, rule: dict) -> dict:
    """Replay both native meshes under their recorded poses and inclusive tolerances."""
    import numpy as np
    from scenesmith.scene_expert.group_guard_mesh import (
        support_contacts,
        upper_faces,
        world_triangles,
    )
    from scenesmith.scene_expert.group_source import _asset_manifest
    from scenesmith.scene_expert.slow_memory.paired import digest

    state = bound_json(root, contact["state"], "control geometry")
    room = (root / contact["state"]["path"]).parents[3]
    faces, paths = [], set()
    if contact["object_id"] == contact["support_id"]:
        raise ValueError("identical control object and support")
    for role in ("object", "support"):
        obj = state["objects"][contact[role + "_id"]]
        mesh = bound_file(root, contact[role + "_mesh"], "control mesh")
        if mesh != (room / obj["geometry_path"]).resolve():
            raise ValueError("mesh does not belong to the signed control object")
        paths.add(mesh)
        faces.append(world_triangles(mesh, obj))
    assets = _asset_manifest(root, paths)
    if assets != contact["assets"]:
        raise ValueError("control mesh dependencies changed")
    samples = support_contacts(faces[0], upper_faces(faces[1]))
    for point in samples:
        point["on_support"] = point["gap_m"] is not None
    gaps = [p["gap_m"] for p in samples if p["on_support"]]
    xy = np.asarray([p["xyz"][:2] for p in samples])
    if not gaps:
        label = "no_support"
    elif (
        len(gaps) != len(samples)
        or len(xy) < 3
        or np.linalg.matrix_rank(xy - xy[0]) < 2
    ):
        label = "unknown"
    else:
        high = max(gaps) > rule["gap_tol_m"]
        low = min(gaps) < -rule["penetration_tol_m"]
        label = (
            "mixed"
            if high and low
            else "floating" if high else "penetrating" if low else "contact"
        )
    inputs = {
        k: contact[k]
        for k in (
            "state",
            "object_id",
            "support_id",
            "object_mesh",
            "support_mesh",
            "assets",
        )
    }
    inputs.update(
        algorithm="native_lowest_vertices_world_z.v1",
        gap_tol_m=rule["gap_tol_m"],
        penetration_tol_m=rule["penetration_tol_m"],
    )
    return dict(
        inputs_sha256=digest(inputs),
        inputs=inputs,
        samples=samples,
        min_gap_m=min(gaps, default=None),
        max_gap_m=max(gaps, default=None),
        outcome=label,
    )


def require_coverage(root: Path, plan: dict) -> None:
    """Reject uncovered fields; keep the reader packet separate from its private key."""
    from scenesmith.scene_expert.group_guard import load_rubric

    rule = load_rubric(root, plan["spec"])
    calibration = bound_json(root, rule["calibration"], "independent TRAIN ratings")
    if "packet" not in calibration or "custodian_key" not in calibration:
        raise ValueError("477 requires an independent three-view calibration packet")
    index_path = bound_file(root, calibration["packet"], "anonymous view index")
    key_path = bound_file(root, calibration["custodian_key"], "private TRAIN mapping")
    if index_path.name != "views.json" or key_path != index_path.with_name(
        "custodian_only.json"
    ):
        raise ValueError("view index and custodian key belong to different packets")
    index = read_json(index_path)
    key = read_json(key_path)
    selection = bound_file(root, key["selection"], "signed control selection")
    selected = read_json(selection)
    roster_ref = plan.get("reader_roster")
    roster = eligible_reader(root, roster_ref, calibration["reviewer"])
    if (
        roster["custodian"] != selected["custodian"]
        or calibration.get("reader_roster") != roster_ref
        or selected.get("reader_roster") != roster_ref
    ):
        raise ValueError(
            "calibration and selection require the same frozen custodian roster"
        )
    originals = {
        task["task_id"]: (task, item)
        for task, item, _ in screened_controls(root, selection)
    }
    assigned = bound_json(root, plan["cohort"], "assigned cohort")
    for task, _ in originals.values():
        if task["family"] == plan["task"]["family"] or any(
            (t["task_id"] == task["task_id"] and t != task)
            or (t["family"] == task["family"] and t["split"] != "train")
            for t in assigned["tasks"]
        ):
            raise ValueError(
                "control is not independent of the assigned task and splits"
            )
    aliases = index["controls"]
    subjects = {r["anonymous_id"]: r for r in key["controls"]}
    ratings = {r["anonymous_id"]: r for r in calibration["controls"]}
    if (
        index["version"] != 1
        or set(aliases) != set(subjects)
        or set(aliases) != set(ratings)
        or len(subjects) != len(key["controls"])
        or len(ratings) != len(calibration["controls"])
        or sorted(r["task"]["task_id"] for r in subjects.values()) != sorted(originals)
    ):
        raise ValueError("calibration packet inventory differs")
    supplement = (
        bound_json(root, selected["supplement"], "calibration-only scope")
        if "supplement" in selected
        else {}
    )
    covered = set()
    for alias, rating in ratings.items():
        private = subjects[alias]
        task, item = originals[private["task"]["task_id"]]
        if (
            private["task"] != task
            or private["source"] != item
            or rating.get("source") != item["state"]
            or any(
                rating.get(k, task[k]) != task[k]
                for k in ("task_id", "family", "split", "namespace")
            )
            or set(rating["fields"]) != set(THRESHOLDS)
        ):
            raise ValueError("changed control or missing field applicability")
        if set(aliases[alias]) != set(item["views"]):
            raise ValueError("anonymous view inventory differs")
        for role, ref in aliases[alias].items():
            name = f"{alias}_{role}.png"
            if Path(name).name != name or ref != dict(
                file=name, sha256=item["views"][role]["sha256"]
            ):
                raise ValueError("anonymous view identity differs")
            image = index_path.parent / "reader" / name
            bound_file(
                root,
                dict(path=image.relative_to(root).as_posix(), sha256=ref["sha256"]),
                "reader pixels",
            )
        for field, verdict in rating["fields"].items():
            status = verdict["status"]
            views = verdict["views"]
            if (
                status not in {"applicable", "not_applicable", "unclear"}
                or not verdict.get("reason")
                or not views
                or any(
                    role not in aliases[alias] or aliases[alias][role]["sha256"] != sha
                    for role, sha in views.items()
                )
            ):
                raise ValueError("invalid field applicability or cited view")
            if status != "applicable":
                continue
            if (
                task["task_id"] == supplement.get("task", {}).get("task_id")
                and field not in supplement["fields"]
            ):
                raise ValueError("field outside the calibration-only grant")
            basis = bound_json(
                root, verdict["threshold_source"], "field threshold provenance"
            )
            if (
                basis.get("field") != field
                or basis.get("anonymous_id") != alias
                or basis.get("views") != views
                or not basis.get("rationale")
                or basis.get("thresholds") != {k: rule[k] for k in THRESHOLDS[field]}
            ):
                raise ValueError(
                    "threshold source does not support this field and scale"
                )
            if field == "altar":
                contact = bound_json(
                    root, verdict["mesh_contact"], "comparable control contact"
                )
                if contact["state"] != item["state"] or not contact.get(
                    "comparability_rationale"
                ):
                    raise ValueError("contact must describe the selected control state")
                measured = control_measurement(root, contact, rule)
                signed = bound_json(
                    root, contact["measurement"], "signed world-space contact"
                )
                if (
                    signed != measured
                    or contact.get("outcome") != measured["outcome"]
                    or "contact_points" in contact
                    and contact["contact_points"]
                    != [p["xyz"] for p in measured["samples"]]
                ):
                    raise ValueError(
                        "signed contact differs from native control measurement"
                    )
                if measured["outcome"] != "contact":
                    continue
            covered.add(field)
    missing = sorted(THRESHOLDS.keys() - covered)
    if missing:
        raise ValueError("unknown independent TRAIN calibration: " + ", ".join(missing))
