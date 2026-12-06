"""Verify independent, field-specific TRAIN calibration before a 477 collection."""

from __future__ import annotations

import math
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
    if selected["custodian"] == calibration["reviewer"]:
        raise ValueError(
            "calibration requires independent roles for custodian and reader"
        )
    originals = {
        task["task_id"]: (task, item)
        for task, item, _ in screened_controls(root, selection)
    }
    assigned = bound_json(root, plan["cohort"], "assigned cohort")
    for task, _ in originals.values():
        if task["family"] == plan["task"]["family"] or any(
            t["task_id"] == task["task_id"]
            and (t["split"] != "train" or t["family"] != task["family"])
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
    covered = set()
    for alias, rating in ratings.items():
        private = subjects[alias]
        task, item = originals[private["task"]["task_id"]]
        if (
            private["task"] != task
            or private["source"] != item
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
                state = bound_json(root, item["state"], "control geometry")
                obj, support = contact["object_id"], contact["support_id"]
                if (
                    contact["state"] != item["state"]
                    or obj == support
                    or any(i not in state["objects"] for i in (obj, support))
                    or not contact.get("comparability_rationale")
                ):
                    raise ValueError(
                        "missing comparable support in the bound control state"
                    )
                from scenesmith.scene_expert.group_source import _asset_manifest

                room = (root / item["state"]["path"]).parents[3]
                meshes = set()
                for key, ref in (
                    (obj, contact["object_mesh"]),
                    (support, contact["support_mesh"]),
                ):
                    mesh = bound_file(root, ref, "control contact mesh")
                    if (
                        mesh
                        != (room / state["objects"][key]["geometry_path"]).resolve()
                    ):
                        raise ValueError(
                            "mesh does not belong to the signed control object"
                        )
                    meshes.add(mesh)
                    if (
                        mesh.suffix.lower()
                        not in {".obj", ".ply", ".stl", ".glb", ".gltf", ".dae"}
                        or not mesh.stat().st_size
                    ):
                        raise ValueError("missing original control mesh")
                if contact["assets"] != _asset_manifest(root, meshes):
                    raise ValueError("control mesh dependencies changed")
                points = contact["contact_points"]
                if len(points) < 3 or any(
                    len(p) != 3 or not all(math.isfinite(x) for x in p) for p in points
                ):
                    raise ValueError("missing measured local contact samples")
                from numpy.linalg import matrix_rank
                import numpy as np

                xy = np.asarray(points)[:, :2]
                if matrix_rank(xy - xy[0]) < 2:
                    raise ValueError("control contact samples span no area")
            covered.add(field)
    missing = sorted(THRESHOLDS.keys() - covered)
    if missing:
        raise ValueError("unknown independent TRAIN calibration: " + ", ".join(missing))
