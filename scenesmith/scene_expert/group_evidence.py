"""Reconstruct a signed furniture-group experience from a bounded native operation."""

from __future__ import annotations

import math

from scenesmith.scene_expert.group_geometry import (
    explained_moves,
    geometry_id,
    poses,
    use_policy,
)
from pathlib import Path

from scenesmith.scene_expert.memory.placement_execution import (
    DesignerAudit,
    furniture_mutations,
)
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import digest
from scenesmith.scenebenchmark_critic.core.surround import RULE, evaluate_ring
from scenesmith.scenebenchmark_critic.intent_contract import (
    bound_ids,
    grouped_bound_ids,
)


def _check(report: dict, identifier: str) -> str:
    rows = [
        r
        for r in report["results"]
        if r.get("check_id") == identifier and r.get("scoring_tier") == "core"
    ]
    if len(rows) != 1:
        return "unknown"
    row = rows[0]
    label = row.get("label")
    if label not in {"pass", "fail"}:
        return "unknown"
    state = row.get("contract_state")
    if state is None or state == {"pass": "passed", "fail": "failed"}[label]:
        return label
    return "unknown"


def endpoint(report: dict, raw: dict, spec: dict) -> dict:
    """Combine exact group binding, applicable use distance and measured physics."""
    case = report["case_pack"]
    physics = case.get("physics_evidence") or {}
    constraints = [
        r
        for r in case["intent_contract"]["constraints"]
        if r.get("constraint_id") == spec["constraint_id"]
    ]
    if not constraints:
        return dict(
            geometry={
                "subject_ids": [],
                "target_ids": [],
                "label": "unknown",
                "reason": "target_unbound",
            },
            native_angle="unknown",
            bearings={},
            target="unknown",
            physics="unknown",
            protected={key: "unknown" for key in spec["protected_checks"]},
            use_distance="unknown",
            raw_state_sha256=digest(raw),
        )
    if len(constraints) != 1 or constraints[0] != spec["constraint"]:
        raise ValueError("native report does not contain the frozen group requirement")
    rule = constraints[0]
    if (
        rule.get("relation"),
        rule.get("source"),
        rule.get("stage"),
        rule.get("strength"),
    ) != ("surround", "explicit_prompt", "furniture", "hard"):
        raise ValueError("expected an explicit hard furniture group")
    objects = case["scene_geometry"]["objects"]
    members = grouped_bound_ids(rule["subjects"], objects)
    anchors = bound_ids(rule["targets"], objects)
    geometry = evaluate_ring(members, anchors, objects, rule["subjects"])
    if any(k not in raw["objects"] for k in members + anchors):
        raise ValueError("geometry refers to instances outside the checkpoint")
    bearings = {}
    if geometry["label"] in {"pass", "fail"}:
        centers = {
            o["id"]: o["bbox_world"]["center"]
            for o in objects
            if o["id"] in members + anchors
        }
        x, y = centers[anchors[0]][:2]
        bearings = {
            k: math.atan2(centers[k][1] - y, centers[k][0] - x) % math.tau
            for k in members
        }
    checks = {key: _check(report, key) for key in spec["protected_checks"]}
    physical = "unknown"
    if (
        physics.get("available") is True
        and physics.get("raw_state_sha256") == digest(raw)
        and isinstance(physics.get("collisions"), list)
    ):
        physical = "fail" if physics["collisions"] else "pass"
    use = "unknown"
    exemption = spec.get("distance_exemption")
    if exemption:
        member = rule["subjects"]["category"]
        if (
            not isinstance(exemption, str)
            or not exemption.strip()
            or not spec.get("use_purpose")
            or spec.get("max_horizontal_aabb_gap_m") is not None
            or any(word in member for word in ("chair", "stool", "seat", "cushion"))
        ):
            raise ValueError("invalid purpose-specific distance exemption")
        use = "pass"
    limit = spec.get("max_horizontal_aabb_gap_m")
    if limit is not None:
        if type(limit) not in (float, int) or not math.isfinite(limit) or limit <= 0:
            raise ValueError("invalid preregistered horizontal distance")
        use = "unknown"
        if geometry["label"] != "unknown":
            boxes = {o["id"]: o.get("bbox_world", {}) for o in objects}
            distances = []
            for member in members:
                m, a = boxes[member], boxes[anchors[0]]
                if any(
                    not isinstance(box.get(key), list)
                    or len(box[key]) < 2
                    or any(
                        type(v) not in (int, float) or not math.isfinite(v)
                        for v in box[key][:2]
                    )
                    for box in (m, a)
                    for key in ("min", "max")
                ):
                    break
                if any(
                    box["min"][i] > box["max"][i] for i in range(2) for box in (m, a)
                ):
                    break
                gaps = [
                    max(0, m["min"][i] - a["max"][i], a["min"][i] - m["max"][i])
                    for i in range(2)
                ]
                distances.append(math.hypot(*gaps))
            if len(distances) == len(members):
                use = "pass" if max(distances) <= limit else "fail"
    native_label = "unknown"
    if (
        report.get("schema_version") == "scenesmith.scenebenchmark_critic.report.v2"
        and report.get("stage") == case.get("stage") == "furniture"
    ):
        expected_id = (
            f"intent_extension__{spec['constraint_id']}__{anchors[0]}"
            if len(anchors) == 1
            else None
        )
        native = [
            r
            for r in report["results"]
            if r.get("scoring_tier") == "core"
            and (
                (r.get("evidence") or {})
                .get("intent_constraint", {})
                .get("constraint_id")
                == spec["constraint_id"]
                or (expected_id is not None and r.get("check_id") == expected_id)
            )
        ]
        if len(native) > 1:
            raise ValueError("duplicate core rows for frozen group")
        if native and geometry["label"] in {"pass", "fail"}:
            n = native[0]
            if (
                n.get("check_id") != expected_id
                or n.get("relation_type") != "surround"
                or n.get("evaluation_source") != "scenesmith_intent_contract"
                or (n.get("evidence") or {}).get("intent_constraint") != rule
                or n.get("primary_object") != anchors[0]
                or sorted(n.get("related_objects") or []) != sorted(members)
            ):
                if n.get("contract_state") in {"passed", "failed"}:
                    raise ValueError(
                        "native identity conflicts with the reconstructed group"
                    )
            elif n.get("contract_state") in {"passed", "failed"}:
                label = {"passed": "pass", "failed": "fail"}[n["contract_state"]]
                if n.get("label") != label or geometry["label"] != label:
                    raise ValueError(
                        "native verdict conflicts with the reconstructed group"
                    )
                native_label = label
    factors = [native_label, use]
    target = (
        "unknown" if "unknown" in factors else "fail" if "fail" in factors else "pass"
    )
    return dict(
        geometry=geometry,
        bearings=bearings,
        native_angle=native_label,
        target=target,
        physics=physical,
        protected=checks,
        use_distance=use,
        raw_state_sha256=digest(raw),
    )


def read_experience(
    project: Path, ref: dict, spec: dict, task: dict, *, criteria: dict | None = None
) -> dict:
    """Read native originals again on admission, preserving the whole action window."""
    record = bound_json(project, ref, "signed source window")
    if (
        record.get("schema_version") != "sceneexpert.group_window.v1"
        or record["task"] != task
        or task["split"] != "train"
        or record["rule"] != RULE
        or record["spec"] != spec
    ):
        raise ValueError("source window differs from frozen TRAIN assignment")
    window_path = (project / ref["path"]).resolve()
    source_root = window_path.parent.parent.parent
    if (
        window_path.parent.parent.name != "windows"
        or source_root != (project / "outputs/slow_memory" / record["run_id"]).resolve()
    ):
        raise ValueError("window stored outside its assigned source run")
    launch_path = source_root / "launch.json"
    import hashlib
    import json

    launch = json.loads(launch_path.read_bytes())
    plan_bytes = (source_root / "plan.json").read_bytes()
    frozen = json.loads(plan_bytes)
    if (
        frozen["kind"] != "source"
        or frozen["task"] != task
        or frozen["spec"] != spec
        or launch["run_id"] != record["run_id"]
        or record["run_id"] != frozen["pair_id"] + "_collect"
        or record["plan_sha256"] != launch["plan_sha256"]
        or hashlib.sha256(plan_bytes).hexdigest() != launch["plan_sha256"]
    ):
        raise ValueError("window and frozen source allocation disagree")

    if spec.get("use_mode") == "477_mesh.v1" and (
        task.get("namespace"),
        task.get("task_id"),
        frozen.get("start", {}).get("mode"),
    ) != ("sceneeval500", "477", "exact_snapshot"):
        raise ValueError("477 mesh policy requires its exact TRAIN source")
    if frozen.get("start", {}).get("mode") == "exact_snapshot":
        from scenesmith.scene_expert.group_source import effective_identity

        start = frozen["start"]
        expected = dict(
            plan_sha256=launch["plan_sha256"],
            start_sha256=digest(start),
            restored_sha256=effective_identity(frozen),
            state=start["state"],
        )
        for filename in ("restored_state.json", "first_state.json"):
            if json.loads((source_root / filename).read_bytes()) != expected:
                raise ValueError("source window belongs to another initial state")

    def original(key, filename):
        if (project / key["path"]).resolve() != window_path.parent / filename:
            raise ValueError("original from another operation window")
        return bound_json(project, key, filename)

    from scenesmith.scene_expert.group_trial import (
        model_load,
        validate_launch,
        check_assignment,
    )

    check_assignment(project, frozen)
    allocation = json.loads((source_root / "allocation.json").read_bytes())
    approval = json.loads((source_root / "approval.json").read_bytes())
    validate_launch(frozen, launch["plan_sha256"], "collect", approval, allocation)
    model_load(project, frozen, launch["plan_sha256"], "collect", allocation)
    if any(launch[k] != allocation[k] for k in ("job_uid", "worker_uid")):
        raise ValueError("source allocation and worker differ")
    requests = [
        original(r, f"request_{i:04}.json") for i, r in enumerate(record["requests"])
    ]
    if not requests or any(
        w.get("model") != frozen["backbone"]["base_model_alias"]
        or not w.get("messages")
        or not w.get("tools")
        for w in requests
    ):
        raise ValueError("missing or mismatched native designer requests")
    evaluation = dict(spec)
    post_reviews = {}
    if spec.get("use_mode") == "477_mesh.v1" and criteria is not None:
        from scenesmith.scene_expert.group_guard import outcome_reviews

        post_reviews = outcome_reviews(project, criteria, launch["plan_sha256"])
    elif criteria is not None:
        criteria = dict(criteria)
        post_reviews = criteria.pop("post_reviews", {})
        if set(criteria) - {
            "max_horizontal_aabb_gap_m",
            "distance_exemption",
            "use_purpose",
            "protected_checks",
        }:
            raise ValueError(
                "recertification can only bind the use measurement and safeguards"
            )
        if not set(spec["protected_checks"]) <= set(
            criteria.get("protected_checks", spec["protected_checks"])
        ):
            raise ValueError("recertification removed a source safeguard")
        evaluation.update(criteria)
    snapshots, endpoints = [], []
    for side in ("before", "after"):
        state = original(record[side]["state"], side + "_state.json")
        report = original(record[side]["report"], side + "_report.json")
        proof = original(record[side]["proof"], side + "_proof.json")
        if not (
            proof["report_sha256"] == digest(report)
            and proof["raw_state_sha256"]
            == proof["evaluation_state_sha256"]
            == digest(state)
            and proof["physics_sha256"]
            == digest(report["case_pack"]["physics_evidence"])
        ):
            raise ValueError("source state, native report or physics proof differs")
        physics = report["case_pack"]["physics_evidence"]
        if (
            physics.get("source_phase") != "sceneexpert_raw_candidate"
            or not proof.get("scene_content_hash")
            or proof["scene_content_hash"] != physics.get("scene_hash")
            or physics.get("raw_state_sha256") != digest(state)
        ):
            raise ValueError("missing fresh geometry measurement")
        case = report["case_pack"]
        prompt = case.get("original_task_instruction") or case.get("task_instruction")
        if prompt != task["prompt"] or case.get("stage") != "furniture":
            raise ValueError("report is from another prompt or stage")
        result = endpoint(report, state, evaluation)
        snapshot = poses(report, state, result["geometry"])
        result["geometry_id"] = geometry_id(snapshot, result["geometry"])
        snapshots.append(snapshot)
        endpoints.append(result)
    before, after = endpoints
    payload = original(record["payload"], "payload.json")
    if payload.get("group_window") != {
        "before": before["raw_state_sha256"],
        "after": after["raw_state_sha256"],
        "run_id": record["run_id"],
        "task": task["raw_row_sha256"],
    }:
        raise ValueError("designer call and native endpoint identities differ")
    audit = DesignerAudit(
        record["payload"]["path"], record["payload"]["sha256"], payload
    )
    mutations, complete = furniture_mutations(audit)
    members = set(after["geometry"]["subject_ids"])
    anchors = after["geometry"]["target_ids"]
    ids = members.union(anchors)
    stable = (
        set(before["geometry"]["subject_ids"]) == members
        and before["geometry"]["target_ids"] == anchors
    )
    actions = [
        dict(
            tool=m.tool_name,
            call_id=m.call_id,
            arguments=m.arguments_sha256,
            result=m.response_sha256,
            objects=sorted(m.objects),
        )
        for m in mutations
    ]
    moved = explained_moves(*snapshots, ids, mutations) if complete and stable else None
    status = "unknown"
    if complete and not actions:
        status = "no_successful_mutation"
    elif moved:
        guards = [
            *before["protected"].values(),
            *after["protected"].values(),
            before["physics"],
            after["physics"],
        ]
        if all(g in {"pass", "fail"} for g in guards) and "unknown" not in (
            before["target"],
            after["target"],
        ):
            if any(v != "pass" for v in before["protected"].values()):
                status = "inapplicable_protection"
            elif "fail" in guards or (before["target"], after["target"]) == (
                "pass",
                "fail",
            ):
                status = "damage"
            elif (before["target"], after["target"]) == ("fail", "pass"):
                status = "positive"
            else:
                status = "no_improvement"
    if (
        task["task_id"] == "477"
        and frozen.get("start", {}).get("mode") == "exact_snapshot"
    ):
        from scenesmith.scene_expert import group_guard as guard
        from scenesmith.scene_expert.group_source import (
            verify_prestate_review,
            effective_identity,
        )

        before["safeguards"], after["safeguards"] = guard.unknown(), guard.unknown()
        if spec.get("use_mode") == guard.MODE:
            pre = verify_prestate_review(project, frozen, archived=True)
            initial = json.loads((source_root / "initial_state.json").read_bytes())
            if digest(initial) != effective_identity(frozen):
                raise ValueError("initial state differs from the signed restored scene")
            rule = guard.load_rubric(project, spec)
            pose = initial["objects"][rule["altar_id"]]["transform"]
            if before["raw_state_sha256"] == digest(initial):
                before["safeguards"] = guard.safeguards(
                    project, frozen, initial, before, pre, pose
                )
            post_ref = post_reviews.get(ref["sha256"])
            if post_ref:
                post = bound_json(project, post_ref, "window protection review")
                guard.verify_post_reader(project, frozen, post)
                if (
                    post.get("window") != ref
                    or post.get("prestate_review") != frozen["prestate_review"]
                    or not post.get("reviewer")
                ):
                    raise ValueError(
                        "post-action review has a different parent or window"
                    )
                actual = original(record["after"]["state"], "after_state.json")
                after["safeguards"] = guard.safeguards(
                    project, frozen, actual, after, post, pose
                )
        for side in (before, after):
            side["use_distance"] = side["safeguards"]["use_region"]
            side["target"] = side["native_angle"]
        status = guard.window_status(before, after, moved, complete, actions)
        from scenesmith.scene_expert.group_capture import has_planner_wire

        if status == "positive" and not has_planner_wire(source_root, frozen, launch):
            status = "unknown"
        if status == "positive" and "executable_start" in frozen:
            from scenesmith.scene_expert.group_accounting import transport_counts

            if not transport_counts(
                source_root, frozen["backbone"]["base_model_alias"]
            )["valid_planner_outputs"]:
                status = "unknown"
    key = digest(
        [
            task,
            before["geometry_id"] or before["raw_state_sha256"],
            [(m.tool_name, m.arguments, m.response) for m in mutations],
            after["geometry_id"] or after["raw_state_sha256"],
            [
                before["target"],
                after["target"],
                before["protected"],
                after["protected"],
                before["physics"],
                after["physics"],
                status,
                use_policy(evaluation),
            ],
            RULE,
        ]
    )
    attribution = {}
    if spec.get("use_mode") == "477_mesh.v1":
        from scenesmith.scene_expert.group_accounting import designer_attribution

        attribution["designer_service_attribution"] = designer_attribution(
            window_path.parent,
            requests,
            actions,
            frozen["backbone"]["base_model_alias"],
        )
    return dict(
        key=key,
        **attribution,
        status=status,
        before=before,
        after=after,
        actions=actions,
        source=ref,
        explained_ids=moved or [],
        policy=use_policy(evaluation),
        source_family=task["family"],
        spec=spec,
    )
