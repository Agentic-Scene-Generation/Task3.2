"""Opt-in rigid furniture repair using only the current branch's visible diagnosis."""

from __future__ import annotations

import math
from copy import deepcopy
from time import monotonic

from scenesmith.scene_expert.slow_memory.paired import digest
from scenesmith.scene_expert.slow_memory.paired_restoration import (
    equivalent_restored_state,
)


class Abstain(ValueError):
    """The fixed furniture translation cannot be safely evaluated."""


def _one(rows, reason):
    items = list(rows)
    if len(items) != 1:
        raise Abstain(reason)
    return items[0]


def _labels(report):
    rows = [r for r in report["results"] if r.get("scoring_tier") == "core"]
    labels = {r["check_id"]: r["label"] for r in rows}
    if not rows or len(labels) != len(rows):
        raise Abstain("missing_or_duplicate_core_check")
    return labels


def protection_inventory(report: dict) -> tuple[dict, dict]:
    """Resolve each declared core check and each generated core measurement."""
    from scenesmith.scene_expert.slow_memory.pareto import obligation_audit

    stage = report.get("stage")
    if stage != "furniture":
        raise Abstain("wrong_protection_stage")
    checks = [
        c for c in report["case_pack"]["checks"] if c.get("scoring_tier") == "core"
    ]
    definitions = {c["check_id"]: c for c in checks}
    if not checks or len(checks) != len(definitions):
        raise Abstain("missing_or_duplicate_protection_definition")
    labels = _labels(report)
    rows = {
        r["check_id"]: r for r in report["results"] if r.get("scoring_tier") == "core"
    }

    def binding(row, subject, targets):
        return (
            stage,
            row["metric"],
            row.get(subject),
            tuple(sorted(row.get(targets) or [])),
            row.get("relation_type"),
        )

    def identity(check):
        evidence = check.get("evidence") or {}
        return (
            *binding(check, "subject_id", "target_ids"),
            digest(evidence.get("dependency")),
            (evidence.get("intent_constraint") or {}).get("relation"),
        )

    frozen, witnesses = {}, {}
    for key in sorted(definitions.keys() | rows.keys()):
        check = definitions.get(key)
        source_id = key
        if key not in rows:
            intent = (check.get("evidence") or {}).get("intent_constraint") or {}
            if intent.get("source") != "model_inferred":
                raise Abstain(f"missing_protection_witness:{key}")
            source_id = _one(
                (
                    k
                    for k, c in definitions.items()
                    if k in rows
                    and (c.get("evidence", {}).get("intent_constraint") or {}).get(
                        "source"
                    )
                    == "explicit_prompt"
                    and identity(c) == identity(check)
                ),
                f"missing_or_ambiguous_equivalent_witness:{key}",
            )
        row = rows[source_id]
        observed = binding(row, "primary_object", "related_objects")
        if check and observed != binding(check, "subject_id", "target_ids"):
            raise Abstain(f"protection_binding_changed:{key}")
        frozen[key] = (
            identity(check) if check else observed,
            row.get("evaluation_source"),
            source_id,
        )
        witnesses[key] = dict(
            witness=source_id, label=labels[source_id], original_label=labels.get(key)
        )
    _, reason = obligation_audit(report)
    if reason:
        raise Abstain(reason)
    return frozen, witnesses


def propose(report: dict, state: dict) -> dict:
    """Find one rigid group blocking a known front face in an axis-aligned room."""
    rows = [r for r in report["results"] if r.get("scoring_tier") == "core"]
    access = _one(
        (
            r
            for r in rows
            if r["metric"] == "spatial_accessibility" and r["label"] == "fail"
        ),
        "ambiguous_failing_access",
    )
    groups = [
        r for r in rows if r.get("relation_type") == "surround" and r["label"] == "pass"
    ]
    blockers = set(access.get("blocking_objects", []))

    def members(r):
        return [r["primary_object"], *r["diagnostics"]["subject_ids"]]

    group = _one(
        (r for r in groups if blockers.intersection(members(r))),
        "ambiguous_blocking_group",
    )
    ids = sorted(members(group))
    if len(ids) < 4 or len(ids) != len(set(ids)) or access["primary_object"] in ids:
        raise Abstain("invalid_membership")
    raw = state["objects"]
    if any(
        k not in raw
        or raw[k].get("immutable", True)
        or raw[k]["object_type"] != "furniture"
        or raw[k].get("placement_info")
        for k in ids
    ):
        raise Abstain("fixed_or_attached_member")
    # This first operator supports unloaded floor furniture only. Unbound children
    # cannot be proved stationary, even when a support ID is missing from the report.
    if any(
        obj.get("placement_info") or obj["object_type"] == "manipuland"
        for obj in raw.values()
    ):
        raise Abstain("attached_or_unbound_load")
    geom = report["case_pack"]["scene_geometry"]
    objs = {r["id"]: r for r in geom["objects"]}
    if len(objs) != len(geom["objects"]) or set(raw) - set(objs):
        raise Abstain("incomplete_object_binding")
    room = _one(geom["rooms"], "ambiguous_room")
    poly = room["floor_polygon"]
    if (
        len(poly) != 4
        or len(set(map(tuple, poly))) != 4
        or any(len(set(values)) != 2 for values in zip(*poly))
    ):
        raise Abstain("unsupported_room_axes")
    if any(
        not all(map(math.isfinite, p)) or sum(a != b for a, b in zip(p, q)) != 1
        for p, q in zip(poly, poly[1:] + poly[:1])
    ):
        raise Abstain("invalid_room_polygon")
    name = access["diagnostics"].get("access_side")
    face = _one(
        (
            f
            for f in objs[access["primary_object"]]["interaction_faces"]
            if f["name"] == name == "front"
        ),
        "unknown_front",
    )
    normal = face["normal_xy"]
    if len(normal) != 2 or not all(map(math.isfinite, normal)):
        raise Abstain("invalid_front_normal")
    axis = max(range(2), key=lambda a: abs(normal[a]))
    if (
        not math.isclose(abs(normal[axis]), 1, abs_tol=1e-8)
        or abs(normal[1 - axis]) > 1e-8
    ):
        raise Abstain("unsupported_face_axes")
    sign = 1 if normal[axis] > 0 else -1
    boxes = {k: v.get("bbox_world") for k, v in objs.items()}
    if any(
        not b
        or any(
            len(b[e]) != 3 or not all(map(math.isfinite, b[e])) for e in ("min", "max")
        )
        or any(lo > hi for lo, hi in zip(b["min"], b["max"]))
        for b in boxes.values()
    ):
        raise Abstain("missing_world_bounds")
    stops = []

    def extent(b):
        return sorted([sign * b[e][axis] for e in ("min", "max")])

    for k in ids:
        b = boxes[k]
        far = extent(b)[1]
        stops.append((max(sign * p[axis] for p in poly) - far, k, "room"))
        for other, obstacle in boxes.items():
            if other in ids or objs[other]["object_type"] == "floor":
                continue
            if any(
                min(b["max"][j], obstacle["max"][j])
                <= max(b["min"][j], obstacle["min"][j])
                for j in (1 - axis, 2)
            ):
                continue
            near, end = extent(obstacle)
            if end > extent(b)[0]:
                stops.append((near - far, k, other))
    slack, member, obstacle = min(stops)
    if slack <= 0:
        raise Abstain("no_positive_slack")
    delta = [0.0, 0.0]
    delta[axis] = sign * slack / 2
    return dict(
        operation="rigid_front_clearance.v1",
        members=ids,
        delta_xy=delta,
        limiting=[member, obstacle],
        slack_m=slack,
        target=access["check_id"],
        relation=group["check_id"],
    )


def transact(
    scene,
    cfg,
    before,
    *,
    max_calls,
    deadline,
    move=None,
    score=None,
    order=None,
    protected_checks=(),
    repair_spec=None,
):
    """Work on a private restored scene. Return the only eligible replacement and receipt."""
    from scenesmith.scene_expert.slow_memory.paired_runtime import json_value

    base = json_value(scene.to_state_dict())
    receipt = dict(baseline_sha256=digest(base), selected="baseline", calls=[], slot=1)
    started = monotonic()
    candidate = None
    try:
        if before["case_pack"]["physics_evidence"].get("raw_state_sha256") != digest(
            base
        ):
            raise Abstain("stale_visible_diagnosis")
        op = propose(before, base)
        if order is not None and order != [op["operation"]]:
            raise Abstain("operation_not_allocated")
        receipt["proposal"] = op
        if repair_spec is not None:
            from scenesmith.scene_expert.repair_endpoint import measure, transition

            initial = measure(before, base, repair_spec)
            if (initial["target"], initial["guard"], initial["witness"]) != (
                "fail",
                "pass",
                op["target"],
            ):
                raise Abstain("frozen_repair_target_or_guard_unverified")
        before_inventory, before_witnesses = protection_inventory(before)
        receipt["protection_contract"] = dict(
            keys=before_inventory,
            before=before_witnesses,
            assigned=list(protected_checks),
        )
        for key in protected_checks:
            if before_witnesses.get(key, {}).get("label") != "pass":
                raise Abstain(f"assigned_protection_unverified:{key}")
        if len(op["members"]) > max_calls:
            raise Abstain("tool_budget")
        if move is None:
            import json
            from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

            tools = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg)

            def move(**args):
                return json.loads(tools._move_furniture_impl(**args))

        expected = deepcopy(base)
        for k in op["members"]:
            if monotonic() >= deadline:
                raise Abstain("deadline")
            pos = expected["objects"][k]["transform"]["translation"]
            for axis, dx in enumerate(op["delta_xy"]):
                pos[axis] += dx
            # Preserve all three Euler angles through the actual native tool.
            from pydrake.math import RollPitchYaw

            angles = RollPitchYaw(scene.get_object(k).transform.rotation()).vector()
            args = dict(
                object_id=k,
                x=pos[0],
                y=pos[1],
                z=pos[2],
                roll=math.degrees(angles[0]),
                pitch=math.degrees(angles[1]),
                yaw=None,
            )
            call = {"arguments": args}
            receipt["calls"].append(call)
            response = call["result"] = move(**args)
            if response.get("success") is not True:
                raise Abstain("submove_failed")
        actual = json_value(scene.to_state_dict())
        try:
            equivalent_restored_state(expected, actual)
        except ValueError as exc:
            raise Abstain("unexpected_native_change: " + str(exc)) from exc
        if monotonic() >= deadline:
            raise Abstain("deadline")
        if score is None:
            from scenesmith.scene_expert.slow_memory.paired_scoring import (
                score_raw_candidate,
            )

            score = score_raw_candidate
        after, proof = score(scene, cfg)
        if repair_spec is not None:
            grade = transition(initial, measure(after, actual, repair_spec))
            receipt["repair_grade"] = grade
            if grade["rescued"] is not True:
                raise Abstain("frozen_repair_outcome_unverified")
        after_inventory, after_witnesses = protection_inventory(after)
        receipt["protection_contract"]["after"] = after_witnesses
        if before_inventory != after_inventory:
            raise Abstain("protection_inventory_changed")
        for key in protected_checks:
            if after_witnesses.get(key, {}).get("label") != "pass":
                raise Abstain(f"assigned_protection_unverified:{key}")
        old, new = _labels(before), _labels(after)
        receipt["online_validation"] = dict(before=old, after=new, proof=proof)

        def measurements(report):
            by_id = {r["check_id"]: r for r in report["results"]}
            return dict(
                front_access=by_id[op["target"]]["diagnostics"]["access_ratio"],
                largest_gap_deg=max(
                    by_id[op["relation"]]["diagnostics"]["angular_gaps_deg"]
                ),
                collisions=report["case_pack"]["physics_evidence"]["collisions"],
            )

        receipt["measured"] = {
            "before": measurements(before),
            "after": measurements(after),
        }
        if (
            old.get(op["target"]) != "fail"
            or any(v not in {"fail", "pass"} for v in old.values())
            or set(old) != set(new)
            or any(v != "pass" for v in new.values())
        ):
            raise Abstain("target_or_protection_incomplete")
        physics = after["case_pack"]["physics_evidence"]
        if (
            physics.get("available") is not True
            or physics.get("collisions") != []
            or proof["physics_sha256"] != digest(physics)
            or physics["raw_state_sha256"] != digest(actual)
            or proof["raw_state_sha256"] != digest(actual)
        ):
            raise Abstain("physics_or_state_unknown")
        if monotonic() >= deadline:
            raise Abstain("deadline")
        receipt.update(
            selected="translation",
            candidate_sha256=digest(actual),
            reason="protected_improvement",
        )
        candidate = actual
    except (ValueError, KeyError, TypeError) as exc:
        receipt["reason"] = str(exc)
    finally:
        # Callers and subsequent slots always see their original scene, even on exceptions.
        scene.restore_from_state_dict(deepcopy(base))
        equivalent_restored_state(base, json_value(scene.to_state_dict()))
    receipt["baseline_restored"] = True
    receipt["elapsed_seconds"] = monotonic() - started
    return candidate, receipt
