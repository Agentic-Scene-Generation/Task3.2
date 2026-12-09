"""Frozen SceneRSI allocation, execution and read-only inspection."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from time import monotonic
from urllib.parse import urlsplit

from scenesmith.scene_expert.slow_memory.candidate_pool import POST_INITIAL
from scenesmith.scene_expert.group_census import SOURCE, census
from scenesmith.scene_expert.group_evidence import read_experience
from scenesmith.scene_expert.group_geometry import geometry_id, poses, use_policy
from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.model_routing import is_sha256
from scenesmith.scene_expert.policy_pair import _safe_id
from scenesmith.scene_expert.replay_provenance import bound_file, bound_json
from scenesmith.scene_expert.slow_memory.paired import (
    EXPECTED_MODEL,
    digest,
    read_json,
    write_json,
)
from scenesmith.scenebenchmark_critic.core.surround import RULE

SCHEMA = "sceneexpert.group_trial.v1"
BATCH = "sceneexpert.group_batch.v1"
EXECUTOR_PAIR = ["native", "joint_off"]
ARM_SETS = {
    "checkpoint": (["capture"],),
    "scene": (["verified", "resample"],),
    "source": (["collect"],),
    "decision": (
        EXECUTOR_PAIR,
        ["verified", "resample"],
        ["off", "similarity", "verified"],
        ["verified", "unrelated"],
        ["verified", "generic", "erased"],
    ),
}
CODE = {
    "scenesmith/experiments/indoor_scene_generation.py",
    "scripts/run_parallel_critic_on.sh",
    "scripts/run_sceneexpert_policy_pair.sh",
    "scripts/collect_sceneexpert_initial_pairs.py",
    "scenesmith/agent_utils/base_stateful_agent.py",
    "scenesmith/scenebenchmark_critic/core/surround.py",
    "scenesmith/scene_expert/hooks.py",
    "scenesmith/scene_expert/policy_pair.py",
    "scenesmith/scene_expert/slow_memory/paired_runtime.py",
}
CODE.update(
    "scenesmith/scene_expert/group_" + name + ".py"
    for name in (
        "trial",
        "source",
        "guard",
        "guard_mesh",
        "decision",
        "capture",
        "census",
        "evidence",
        "geometry",
        "memory",
        "bank",
        "meter",
        "checkpoint",
        "scene",
        "delivery",
    )
)


CODE.update(
    {
        "scenesmith/scene_expert/slow_memory/candidate_pool.py",
        "scenesmith/scene_expert/slow_memory/paired_wire.py",
        "scenesmith/scene_expert/slow_memory/paired_restoration.py",
        "scenesmith/scene_expert/slow_memory/decision_pair.py",
        "scenesmith/scene_expert/slow_memory/paired_scoring.py",
        "scenesmith/scene_expert/slow_memory/paired.py",
        "scenesmith/scene_expert/memory/coverage.py",
        "scenesmith/scene_expert/memory/placement_execution.py",
        "scenesmith/scene_expert/native_completion.py",
        "scenesmith/scenebenchmark_critic/intent_contract.py",
        "scenesmith/scenebenchmark_critic/reports.py",
        "scenesmith/scenebenchmark_critic/config.py",
        "scenesmith/scenebenchmark_critic/adapter.py",
        "scenesmith/scenebenchmark_critic/evaluator.py",
        "scenesmith/scenebenchmark_critic/metrics/functional_dependency/extensions/intent_contract.py",
        "scenesmith/scene_expert/slow_memory/paired_contract.py",
        "scenesmith/agent_utils/physics_validation.py",
        "scenesmith/agent_utils/room.py",
        "scenesmith/furniture_agents/stateful_furniture_agent.py",
        "scripts/render_critic_final_views.py",
    }
)


EXECUTION_CODE = {
    "scenesmith/scene_expert/group_accounting.py",
    "scenesmith/agent_utils/physics_tools.py",
    "scenesmith/furniture_agents/tools/furniture_tools.py",
}


COLLECTION_CODE = {
    "scenesmith/scene_expert/group_worker.py",
    "scenesmith/scene_expert/group_calibration.py",
    "scenesmith/scene_expert/group_blind_controls.py",
}


def output_dir(root, plan, arm):
    return (
        root
        / ("outputs/critic_probe" if plan["kind"] == "scene" else "outputs/slow_memory")
        / (plan["pair_id"] + "_" + arm)
    )


def check_assignment(root, plan):
    kind = plan["kind"]
    if plan["schema_version"] != SCHEMA or kind not in ARM_SETS:
        raise ValueError(f"unsupported group trial driver: {kind}")
    if not _safe_id(plan["pair_id"]) or plan["arm_order"] not in ARM_SETS[kind]:
        raise ValueError("invalid allocation identity or comparison")
    cohort = bound_json(root, plan["cohort"], "frozen semantic families")
    from scenesmith.scene_expert import prospective_sources
    if plan["task"]["namespace"] == prospective_sources.NAMESPACE:
        return prospective_sources.check_assignment(root, cohort, plan)
    official = {r["task_id"]: r for r in census(root / SOURCE)["candidates"]}
    families, tasks, ids = set(), [], set()
    for task in cohort["tasks"]:
        row = official[task["task_id"]]
        if (
            task["task_id"] == "401"
            and task["split"] != "test"
            or task["task_id"] in {"391", "407", "475", "477", "492"}
            and task["split"] != "train"
            or task["task_id"] == "406"
            and plan["kind"] in {"decision", "scene"}
            and task == plan["task"]
            or task["namespace"] != row["namespace"]
            or task["prompt"] != row["description"]
            or task["raw_row_sha256"] != row["raw_row_sha256"]
            or not _safe_id(task["family"])
            or task["family"] in families
            or task["task_id"] in ids
            or task["split"] not in {"train", "development", "test"}
            or task["exposure"] not in {"reviewed_unseen", "development", "train"}
            or row["exposure"] == "development"
            and task["split"] != "development"
            or task["exposure"] == "development"
            and task["split"] != "development"
            or task["split"] == "test"
            and task["exposure"] != "reviewed_unseen"
            or task["exposure"] == "train"
            and task["split"] != "train"
        ):
            raise ValueError(
                "unverified or repeated semantic family, exposure or official row"
            )
        tasks.append(task)
        ids.add(task["task_id"])
        families.add(task["family"])
    choice_source = plan.get("purpose") == "reviewed_train_choice"
    if choice_source and (
        kind not in {"checkpoint", "decision"}
        or "repair_target" not in plan["spec"]
        or (kind == "decision" and plan["arm_order"] != EXECUTOR_PAIR)
        or plan["task"]["family"]
        not in [v[1] for v in cohort["assignments"].values() if v[0] == "source"]
        or plan["pair_id"] not in cohort.get("train_choice_assignments", [])
    ):
        raise ValueError(
            "TRAIN choice must be explicitly allocated to an existing TRAIN source family"
        )
    if plan["task"] not in tasks or plan["task"]["split"] != (
        "train" if kind == "source" or choice_source else "development"
    ):
        raise ValueError("assignment outside the frozen split")
    if cohort["assignments"].get(plan["pair_id"]) != [
        kind,
        plan["task"]["family"],
        plan["arm_order"],
    ]:
        raise ValueError("allocation differs from frozen roster")
    source_families = [v[1] for v in cohort["assignments"].values() if v[0] == "source"]
    if any(a not in families for a in source_families):
        raise ValueError("unreviewed source family")
    if len(source_families) > 2 or len(set(source_families)) != len(source_families):
        raise ValueError("source allocation exceeds two independent TRAIN families")
    return cohort


def validate_calibration(root, cohort, spec, calibration):
    """Require independent reviewed TRAIN geometry measured under the target policy."""
    slices = calibration["slices"]
    if "repair_target" in spec:
        families = [row["task"]["family"] for row in slices]
        if len(set(families)) != len(families):
            raise ValueError("repair calibration counts each independent TRAIN family once")
    verdicts, identities = [], set()
    from scenesmith.scene_expert.group_evidence import endpoint

    for row in slices:
        if row["task"] not in cohort["tasks"] or row["task"]["split"] != "train":
            raise ValueError("calibration outside TRAIN")
        report = bound_json(root, row["report"], "calibration report")
        state = bound_json(root, row["state"], "calibration state")
        case_pack = report["case_pack"]
        prompt = case_pack.get("original_task_instruction") or case_pack.get(
            "task_instruction"
        )
        if prompt != row["task"]["prompt"] or case_pack.get("stage") != "furniture":
            raise ValueError("calibration state belongs to another TRAIN assignment")
        actual = endpoint(report, state, row["spec"])
        observed_label = actual["target"]
        if "repair_target" in spec:
            from scenesmith.scene_expert.repair_endpoint import measure, target_contract

            if target_contract(spec) != target_contract(row["spec"]):
                raise ValueError(
                    "TRAIN calibration uses a different external repair target"
                )
            observed = measure(report, state, row["spec"])
            if observed["guard"] != "pass":
                raise ValueError(
                    "TRAIN calibration lacks a passing group or protection"
                )
            observed_label = observed["target"]
        if (
            row["spec"]["rule"] != spec["rule"]
            or row["spec"].get("max_horizontal_aabb_gap_m")
            != spec.get("max_horizontal_aabb_gap_m")
            or row["pi_label"] not in {"pass", "fail"}
            or actual["physics"] != "pass"
            or any(v != "pass" for v in actual["protected"].values())
            or row["pi_label"] != observed_label
            or actual["raw_state_sha256"]
            != report["case_pack"]["physics_evidence"]["raw_state_sha256"]
        ):
            raise ValueError("calibration geometry or PI judgement differs")
        identity = geometry_id(
            poses(report, state, actual["geometry"]), actual["geometry"]
        )
        if (
            not identity
            or identity in identities
            or use_policy(row["spec"]) != use_policy(spec)
        ):
            raise ValueError(
                "insufficient independent calibration slices or incompatible use policy"
            )
        identities.add(identity)
        verdicts.append(row["pi_label"])
    if (
        len({v["state"]["sha256"] for v in slices}) != len(slices)
        or min(verdicts.count("pass"), verdicts.count("fail")) < 4
    ):
        raise ValueError("insufficient independent calibration slices")
    for row in slices:
        if row.get("origin") not in {"natural", "controlled_perturbation"} or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("reviewer", "review_basis")
        ):
            raise ValueError(
                "missing TRAIN checkpoint or calibration review provenance"
            )
        checkpoint = bound_json(
            root, row["checkpoint"], "original TRAIN calibration checkpoint"
        )
        if row["origin"] == "natural" and checkpoint != bound_json(
            root, row["state"], "natural state"
        ):
            raise ValueError("natural state differs from the original checkpoint")
        if row["origin"] == "controlled_perturbation":
            recipe = bound_json(
                root, row["derivation"], "controlled perturbation receipt"
            )
            if (
                recipe.get("checkpoint") != row["checkpoint"]
                or recipe.get("state") != row["state"]
                or recipe.get("task") != row["task"]
                or not recipe.get("operation")
            ):
                raise ValueError("unbound calibration perturbation")


def verify_repair_calibration(root, plan, cohort):
    """Check the same target, calibration and independent parents before first acquisition."""
    from scenesmith.scene_expert.repair_endpoint import target_contract

    spec = plan["spec"]
    target_contract(spec)
    if not plan.get("calibration"):
        raise ValueError("missing frozen TRAIN repair calibration")
    calibration = bound_json(
        root, plan["calibration"], "frozen TRAIN repair calibration"
    )
    validate_calibration(root, cohort, spec, calibration)
    slices = calibration["slices"]
    if len({r["checkpoint"]["sha256"] for r in slices}) != len(slices) or any(
        r["task"]["family"] == plan["task"]["family"] for r in slices
    ):
        raise ValueError("repair calibration reuses a parent or assigned family")


def decision_budget(plan: dict) -> dict:
    """Resolve and validate the exact opportunity contract before either allocation."""
    b = plan.get("decision_budget", plan["budget"])
    if not isinstance(b, dict) or (plan["kind"] == "decision" and b != plan["budget"]):
        raise ValueError("missing or conflicting decision budget")
    for key in ("tokens", "model_calls", "tool_calls", "wall_seconds", "resample_slots",
                "hint_chars", "required_free_bytes", "model_context_tokens"):
        if type(b.get(key)) is not int or b[key] <= 0:
            raise ValueError(f"invalid decision budget {key}")
    slots = b["resample_slots"]
    seeds = b.get("seeds")
    if (not isinstance(seeds, list) or len(seeds) != slots
            or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds)
            or len(set(seeds)) != slots or not 4 <= slots <= 12
            or b["model_context_tokens"] > b["tokens"] or b["wall_seconds"] > 14400):
        raise ValueError("invalid preregistered sampling or token reservation")
    if "joint_action_policy" in plan:
        policy = plan["joint_action_policy"]
        if (slots != 4 or type(policy.get("tool_calls")) is not int
                or not 0 < policy["tool_calls"] <= b["tool_calls"]
                or type(policy.get("seconds")) is not int or not 0 < policy["seconds"] <= b["wall_seconds"]):
            raise ValueError("invalid joint decision reservation")
    if plan.get("purpose") == "reviewed_train_choice" and (
        b["tokens"] // slots < 3 * b["model_context_tokens"]
        or b["model_calls"] // slots < 3
        or b["tool_calls"] // slots < 2 + plan.get("joint_action_policy", {}).get("tool_calls", 0)
    ):
        raise ValueError("each TRAIN slot must afford inspection, choice, native moves and final response")
    return b


def _check_official_group(root, plan, spec, constraint):
    from collections import Counter

    row = next(
        r
        for r in census(root / SOURCE)["candidates"]
        if r["task_id"] == plan["task"]["task_id"]
    )
    groups = [
        g
        for g in row["groups"]
        if g["original"].strip() == spec["official_group"].strip()
    ]

    def category(value):
        return value.strip().casefold().replace(" ", "_")

    members = constraint["subjects"]
    counts = Counter({category(members["category"]): members["count"]})
    if members.get("secondary_category"):
        counts[category(members["secondary_category"])] += members["secondary_count"]
    if (
        not constraint.get("evidence_span")
        or constraint["evidence_span"] not in row["description"]
        or len(groups) != 1
        or row["scene_scope"] != "single_room"
        or category(groups[0]["anchor"].partition(":")[0])
        != category(constraint["targets"]["category"])
        or len(set(groups[0]["members"])) != len(groups[0]["members"])
        or counts
        != Counter(category(v.partition(":")[0]) for v in groups[0]["members"])
    ):
        raise ValueError(
            "group roles or counts differ from original official annotation"
        )


def preflight(root, plan, *, live=True):
    cohort = check_assignment(root, plan)
    if plan["kind"] == "source":
        from scenesmith.scene_expert.group_source import source_mode, restore

        if source_mode(plan, archived=not live) == "exact_snapshot" and live:
            from tempfile import TemporaryDirectory
            from pathlib import Path

            with TemporaryDirectory() as workspace:
                if plan["task"]["task_id"] == "477":
                    from scenesmith.scene_expert.group_source import (
                        observe_start,
                        require_eligible,
                    )
                    from scenesmith.scene_expert.group_guard import MODE

                    from scenesmith.scene_expert.group_calibration import (
                        require_coverage,
                    )

                    if "executable_start" not in plan:
                        raise ValueError("477 requires the signed executable state")
                    if plan["spec"].get("use_mode") != MODE:
                        raise ValueError("477 requires the frozen mesh rubric")
                    require_coverage(root, plan)
                    if not COLLECTION_CODE.issubset(
                        r["path"] for r in plan["source_files"]
                    ):
                        raise ValueError(
                            "477 collection entry points require frozen fingerprints"
                        )
                    _, _, result, _ = observe_start(root, plan, None, Path(workspace))
                    require_eligible(result)
                else:
                    restore(root, plan, Path(workspace))
        elif live and plan["task"]["task_id"] == "477":
            raise ValueError("477 collection requires the signed exact source")
    spec = plan["spec"]
    frozen_repair = "joint_action_policy" in plan and (live or "repair_target" in spec)
    if frozen_repair and plan["kind"] == "checkpoint":
        verify_repair_calibration(root, plan, cohort)
    opportunity = plan["budget"]
    if plan["kind"] == "decision" or (frozen_repair and plan["kind"] == "checkpoint"):
        opportunity = decision_budget(plan)
    constraint = spec["constraint"]
    if (
        spec["rule"] != RULE
        or constraint["constraint_id"] != spec["constraint_id"]
        or [constraint.get(k) for k in ("relation", "stage", "source", "strength")]
        != ["surround", "furniture", "explicit_prompt", "hard"]
        or not isinstance(spec["protected_checks"], list)
        or not all(isinstance(k, str) and k for k in spec["protected_checks"])
        or len(spec["protected_checks"]) != len(set(spec["protected_checks"]))
    ):
        raise ValueError("invalid signed furniture requirement")
    from scenesmith.scene_expert.prospective_sources import NAMESPACE
    if plan["task"]["namespace"] != NAMESPACE:
        _check_official_group(root, plan, spec, constraint)
    if not spec["protected_checks"]:
        raise ValueError("a furniture group requires preregistered protection checks")
    if plan.get("choice_fork") is not None and (
        plan["choice_fork"] != "offered_request.v1" or plan.get("purpose") != "reviewed_train_choice"
        or plan["kind"] != "decision" or "joint_action_policy" not in plan
    ):
        raise ValueError("choice forks require a signed TRAIN choice allocation")
    if plan.get("checkpoint_protocol") is not None and (
        plan["checkpoint_protocol"] != POST_INITIAL
        or plan["kind"] not in {"checkpoint", "decision"} or not frozen_repair
    ):
        raise ValueError("unsupported post-initial decision protocol")
    if plan["kind"] == "checkpoint" and plan.get("capture_checkpoint") is not True:
        raise ValueError("checkpoint assignment must capture a native decision")
    refs = plan["source_files"]
    required = CODE | EXECUTION_CODE if "executable_start" in plan else CODE
    if plan.get("task", {}).get("namespace") == "scenersi_prospective_source_v1":
        required = required | {"scenesmith/scene_expert/prospective_sources.py",
                               "scenesmith/scenebenchmark_critic/metrics/spatial_accessibility/zones.py",
                               "scenesmith/scenebenchmark_critic/metrics/functional_dependency/builder.py"}
    executor_only = plan["arm_order"] == EXECUTOR_PAIR
    idx = None
    if executor_only and "joint_action_policy" not in plan:
        raise ValueError("executor comparison requires a frozen joint action policy")
    if "joint_action_policy" in plan:
        from scenesmith.scene_expert.joint_decision import SOURCES

        if (
            plan["kind"] not in {"checkpoint", "decision"}
            or any(
                a
                not in {
                    "capture",
                    "verified",
                    "resample",
                    "erased",
                    "generic",
                    *EXECUTOR_PAIR,
                }
                for a in plan["arm_order"]
            )
            or opportunity["resample_slots"] != 4
            or plan["joint_action_policy"]["tool_calls"] > opportunity["tool_calls"]
            or plan["joint_action_policy"]["seconds"] > opportunity["wall_seconds"]
        ):
            raise ValueError(
                "joint comparison requires matched four-slot opportunities and bounded native cost"
            )
        recall = plan["joint_action_policy"]["recall"]
        if executor_only and (recall.get("bank") or recall.get("source_families")):
            raise ValueError("executor comparison requires a source-free recall policy")
        if recall.get("bank") or any(
            a in {"verified", "erased"} for a in plan["arm_order"]
        ):
            idx = bound_json(root, recall["bank"], "joint operation bank")
            if idx["cohort"] != plan["cohort"] or idx["source_bank"] != plan["bank"]:
                raise ValueError(
                    "joint sources differ from the assigned cohort or source bank"
                )
        required = required | SOURCES
    if not required.issubset({r["path"] for r in refs}):
        raise ValueError("missing code fingerprints")
    for ref in refs:
        bound_file(root, ref, "allocated source")
    model = plan["backbone"]
    host = urlsplit(plan["endpoint"])
    if (
        model.get("base_model_alias") != EXPECTED_MODEL
        or not is_sha256(model["base_model_sha256"])
        or model.get("adapter_sha256") is not None
        or host.scheme != "http"
        or host.hostname not in {"localhost", "127.0.0.1", "::1"}
        or host.path.rstrip("/") != "/v1"
        or host.username
        or host.password
        or host.query
        or host.fragment
    ):
        raise ValueError("unsupported model or local service")
    b = plan["budget"]
    for key in (
        "tokens",
        "model_calls",
        "tool_calls",
        "wall_seconds",
        "resample_slots",
        "hint_chars",
        "required_free_bytes",
    ):
        if type(b[key]) is not int or b[key] <= 0:
            raise ValueError("invalid budget: " + key)
    if b["wall_seconds"] > 14400 or not 4 <= b["resample_slots"] <= 12:
        raise ValueError("invalid wall or candidate ceiling")
    if live and shutil.disk_usage(root).free < b["required_free_bytes"]:
        raise ValueError("insufficient persistent storage")
    bank = bound_json(root, plan["bank"], "frozen TRAIN bank")
    if (
        bank.get("schema_version")
        not in {"sceneexpert.group_bank.v1", "sceneexpert.joint_choice_bank.v1"}
        or bank["cohort"]["sha256"] != plan["cohort"]["sha256"]
    ):
        raise ValueError("bank version and original roster must match")
    entries = bank["entries"]
    if plan["kind"] == "source" and entries:
        raise ValueError("invalid source or recall inventory")
    positive, seen = set(), set()
    for entry in entries:
        if entry["task"] not in cohort["tasks"] or entry["task"]["split"] != "train":
            raise ValueError("bank outside audited TRAIN roster")
        if bank["schema_version"] == "sceneexpert.joint_choice_bank.v1":
            from scenesmith.scene_expert.joint_memory import verified_operation

            if not idx:
                raise ValueError(
                    "choice bank requires a frozen independently reviewed index"
                )
            reviewed = {e["window"]["sha256"]: e for e in idx["entries"]}
            key = entry["window"]["sha256"]
            if (
                key in seen
                or key not in reviewed
                or reviewed[key]["task"] != entry["task"]
                or reviewed[key]["spec"] != entry["spec"]
            ):
                raise ValueError("duplicate or unreviewed TRAIN choice")
            seen.add(key)
            op = verified_operation(root, reviewed[key], plan["cohort"])
            source = bound_json(root, entry["window"], "choice source")
            if (
                op
                and op.get("repair_target") == spec.get("repair_target")
                and source["opportunity"]["backbone"] == model
            ):
                positive.add(entry["task"]["family"])
            continue
        outcome = read_experience(
            root,
            entry["window"],
            entry["spec"],
            entry["task"],
            criteria=entry.get("criteria"),
        )
        if outcome["key"] in seen:
            raise ValueError("duplicate source evidence")
        seen.add(outcome["key"])
        source_plan = read_json(
            (root / entry["window"]["path"]).parent.parent.parent / "plan.json"
        )
        if (
            source_plan["cohort"]["sha256"] != plan["cohort"]["sha256"]
            or source_plan["backbone"] != model
        ):
            raise ValueError("source bank belongs to a different roster or backbone")
        if outcome["status"] == "positive" and outcome["policy"] == use_policy(spec):
            positive.add(outcome["source_family"])
    if plan["kind"] == "decision":
        from scenesmith.scene_expert.group_decision import context

        if executor_only and entries:
            raise ValueError("executor comparison requires an empty frozen TRAIN bank")
        if not executor_only and len(positive) < 2:
            raise ValueError("fewer than two independent positive TRAIN families")
        if (
            constraint["targets"].get("category") == "table"
            and constraint["subjects"].get("category") == "chair"
            and not spec.get("max_horizontal_aabb_gap_m")
        ):
            raise ValueError("table seating requires calibrated use distance")
        if frozen_repair:
            verify_repair_calibration(root, plan, cohort)
        else:
            calibration = bound_json(
                root, plan["calibration"], "TRAIN geometry calibration"
            )
            validate_calibration(root, cohort, spec, calibration)

        context(root, plan)
    if plan["kind"] == "scene":
        from scenesmith.scene_expert.group_scene import validate_deployment

        scorer = bound_json(
            root, plan["official_scorer"], "official scorer configuration"
        )
        if (
            scorer.get("revision") != "116881e7945dcf7dbc58f7c64590a4c0b99c5cf5"
            or scorer.get("metric") != "OORel"
        ):
            raise ValueError(
                "scene plan requires the registered official evaluation version"
            )
        batch_ref = plan["decision_batch"]
        frozen = bound_json(root, batch_ref, "decision batch for scene expansion")
        if (
            frozen.get("kind") != "decision"
            or frozen.get("schema_version") != BATCH
            or plan["decision_plan"] not in frozen["plans"]
            or plan["scope"] != "frozen_decision_downstream_transfer"
        ):
            raise ValueError(
                "scene must follow a registered primary decision and batch"
            )
        reviewed = batch(root, root / batch_ref["path"])
        if not (
            reviewed["ready"]
            and reviewed.get("primary", {}).get("resource_gate")
            and reviewed.get("matched_hint_controls")
        ):
            raise ValueError(
                "development primary comparison has not cleared the resource gate"
            )
        validate_deployment(root, plan, "verified")
    return entries


def command(root, plan, arm):
    if plan["kind"] == "source":
        from scenesmith.scene_expert.group_source import source_mode

        if source_mode(plan) == "exact_snapshot":
            return [
                os.sys.executable,
                "-m",
                "scenesmith.scene_expert.group_source",
                "--plan",
                str(output_dir(root, plan, arm) / "plan.json"),
            ]
    if plan["kind"] == "decision":
        return ["native_decision_replay", arm, plan["snapshot"]["sha256"]]
    source = ["--scene-eval", "500"]
    if plan["task"].get("namespace") == "scenersi_prospective_source_v1":
        source = ["--prompt-csv", str(output_dir(root, plan, arm) / "worker_input.csv")]
    return [
        "bash",
        "scripts/run_parallel_critic_on.sh",
        *source,
        "--scenes",
        str(plan["task"]["task_id"]),
        "--parallelism",
        "1",
        "--output-root",
        str(
            output_dir(root, plan, arm)
            if plan["kind"] == "scene"
            else output_dir(root, plan, arm) / "native"
        ),
    ]


def validate_launch(plan, sha, arm, approval, allocation):
    if (
        arm not in plan["arm_order"]
        or approval.get("approved") is not True
        or approval.get("scope") != "one_group_trial_arm_per_acp_job"
        or arm not in approval["authorized_arms"]
        or approval.get("plan_sha256") != sha
    ):
        raise ValueError("missing PI authorization for group assignment")
    if (
        allocation.get("plan_sha256") != sha
        or allocation.get("arm") != arm
        or not all(_safe_id(allocation.get(k)) for k in ("job_uid", "worker_uid"))
        or any(
            type(allocation.get(k)) is not int or allocation[k] != v
            for k, v in (("gpu_count", 1), ("replicas", 1), ("restarts", 0))
        )
        or type(allocation["hard_limit_sec"]) is not int
        or not 0 < allocation["hard_limit_sec"] <= plan["budget"]["wall_seconds"]
    ):
        raise ValueError("allocation differs from grant or budget")


def model_load(root, plan, sha, arm, allocation):
    loaded = bound_json(root, allocation["model_load"], "allocation service load")
    expected = dict(
        schema_version="sceneexpert.native_model_load.v1",
        loaded=True,
        **plan["backbone"],
        arm=arm,
        plan_sha256=sha,
        endpoint=plan["endpoint"],
        job_uid=allocation["job_uid"],
        worker_uid=allocation["worker_uid"],
    )
    if plan["kind"] in {"scene", "decision"}:
        expected["max_model_len"] = plan["budget"]["model_context_tokens"]
    if (
        any(loaded.get(key) != val for key, val in expected.items())
        or loaded.get("adapter_sha256") is not None
    ):
        raise ValueError("allocation service identity conflict")
    return loaded


def run(root, path, args, plan, sha, entries):
    if ("repair_target" in plan["spec"] and plan["kind"] in {"checkpoint", "decision"}
            and plan.get("checkpoint_protocol") != POST_INITIAL):
        raise ValueError("new repair allocations require a signed post-initial observation point")
    if plan["kind"] == "source":
        from scenesmith.scene_expert.group_source import source_mode

        source_mode(plan)
    if args.approval is None or args.allocation_receipt is None:
        raise ValueError("missing approval or allocation")
    arm = args.arm
    approval, allocation = map(read_json, (args.approval, args.allocation_receipt))
    validate_launch(plan, sha, arm, approval, allocation)
    out = output_dir(root, plan, arm)
    mesh = plan["kind"] == "source" and plan["spec"].get("use_mode") == "477_mesh.v1"
    if mesh:
        from scenesmith.scene_expert.group_accounting import (
            register,
            ledger,
            publish_once,
        )

        register(out, plan, sha, arm, approval, allocation)
        if (ledger(out) / "startup_failure.json").exists():
            raise ValueError("allocated attempt already failed at startup")
    stage = "model_load"
    try:
        model_load(root, plan, sha, arm, allocation)
        if mesh:
            stage = "preallocation"
            receipt = read_json(ledger(out) / "preallocation.json")
            if (
                not is_sha256(approval.get("precheck_sha256"))
                or receipt["dry_sha256"] != approval["precheck_sha256"]
                or receipt["provenance"]["plan_sha256"] != sha
                or receipt["provenance"]["arm"] != arm
                or any(receipt[k] != allocation[k] for k in ("job_uid", "worker_uid"))
            ):
                raise ValueError("unverified preallocation receipt")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if mesh:
            publish_once(
                ledger(out) / "startup_failure.json",
                dict(stage=stage, reason=str(exc)),
            )
        raise
    for predecessor in plan["arm_order"][: plan["arm_order"].index(arm)]:
        previous = output_dir(root, plan, predecessor)
        if not (previous / "terminal.json").is_file():
            raise ValueError("prior arm has no terminal receipt")
        old = read_json(previous / "allocation.json")
        if any(old[k] == allocation[k] for k in ("job_uid", "worker_uid")):
            raise ValueError("reused Worker or job UID")
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_bytes(path.read_bytes())
    for name, src in (
        ("approval", args.approval),
        ("allocation", args.allocation_receipt),
    ):
        (out / (name + ".json")).write_bytes(src.read_bytes())
    launch = dict(
        plan_sha256=sha,
        run_id=out.name,
        arm=arm,
        job_uid=allocation["job_uid"],
        worker_uid=allocation["worker_uid"],
    )
    if plan.get("checkpoint_protocol"):
        from scenesmith.scene_expert.group_checkpoint import POST_INITIAL
        if plan["checkpoint_protocol"] != POST_INITIAL:
            raise ValueError("unsupported repair checkpoint protocol")
        launch["decision_budget_sha256"] = digest(decision_budget(plan))
    write_json(out / "launch.json", launch)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SCENEEXPERT_", "SCENEEVAL_", "SCENE_"))
    }
    env.update(
        PROJECT_ROOT=str(root),
        SCENEEXPERT_GROUP_OUTPUT=str(out),
        OPENAI_BASE_URL=plan["endpoint"],
        MODEL_NAME=EXPECTED_MODEL,
        SCENEEXPERT_COMPONENT_FAST_MEMORY_RETRIEVAL_ENABLED="false",
        SCENEEXPERT_COMPONENT_MEMORY_WRITER_ENABLED="false",
        SCENEEXPERT_CODE_PROVENANCE_GIT_ENABLED="false",
        RUN_ID=out.name,
        SCENEEXPERT_MEMORY_READ_ONLY="true",
        SCENE_RETRY_ATTEMPTS="0",
        MAX_CASES="0",
        PIPELINE_STOP_STAGE="furniture",
        BRANCH_FROM_SHARED_BASE="false",
        GENERATE_SHARED_BASE="false",
        REPLAY_FROM_PATH="",
        DRY_RUN="false",
        CASE_FILTER="",
        SCENEEVAL_AFTER_RUN="false",
        CRITIC_PROBE_RENDER_FINAL_VIEWS="false",
        CRITIC_PROBE_SCRIPT_SNAPSHOT="false",
        SHARED_BASE_BATCH_RETRIES="0",
        SCENEEXPERT_EXPERIMENT="ablation_3_qwen3_harness",
    )
    env.update(
        SCENEEVAL_ANNOTATIONS=str(root / SOURCE),
        SCENE_BATCH_SIZE="1",
        PYTHON_BIN=os.sys.executable,
        PROMPT_CSV="",
        DIFFICULTY_SELECTION="hard",
    )
    if plan["kind"] == "scene":
        env.update(
            SCENEEXPERT_GROUP_DEPLOY="1",
            PIPELINE_STOP_STAGE="manipuland",
            CRITIC_PROBE_RENDER_FINAL_VIEWS="true",
            CRITIC_PROBE_FINAL_VIEW_ENGINE="eevee",
            CRITIC_PROBE_FINAL_VIEW_RESOLUTION="1536",
            CRITIC_PROBE_FINAL_VIEW_SAMPLES="4",
        )
    if plan.get("checkpoint_protocol") and plan["kind"] == "checkpoint":
        env["SCENEEXPERT_POST_INITIAL_CAPTURE"] = "1"
    if plan["kind"] == "checkpoint" and "joint_action_policy" in plan:
        from scenesmith.scene_expert.joint_decision import trial_environment
        env["SCENEEXPERT_JOINT_DECISION"] = trial_environment(root, out, plan, arm)
    started = monotonic()
    rc = 2
    try:
        if plan["kind"] == "decision":
            from scenesmith.scene_expert.group_decision import decision_run

            decision_run(
                root,
                plan,
                out,
                arm,
                entries,
                env=env,
                hard_limit=allocation["hard_limit_sec"],
            )
            rc = 0
        else:
            if plan["task"].get("namespace") == "scenersi_prospective_source_v1":
                from scenesmith.scene_expert.prospective_sources import write_worker_input
                write_worker_input(root, plan["task"], out / "worker_input.csv")
            with (out / "native_worker.log").open("xb") as log:
                rc = subprocess.run(
                    command(root, plan, arm),
                    cwd=root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=allocation["hard_limit_sec"],
                ).returncode
    except subprocess.TimeoutExpired:
        rc = 124
    finally:
        from scenesmith.scene_expert.group_scene import scene_artifacts, checkpoint_refs

        artifacts = scene_artifacts(root, plan, out) if plan["kind"] == "scene" else {}
        captured = checkpoint_refs(root, out) if plan["kind"] == "checkpoint" else {}
        write_json(
            out / "terminal.json",
            dict(
                **launch,
                artifacts=artifacts,
                checkpoint=captured,
                exit_code=rc,
                elapsed_sec=monotonic() - started,
                choice_sha256=(
                    reference(root, out / "choice.json")["sha256"]
                    if (out / "choice.json").is_file()
                    else None
                ),
                windows=[
                    reference(root, p)
                    for p in sorted((out / "windows").glob("*/window.json"))
                ],
            ),
        )
    return rc


def source_mismatches(root, plan):
    """Compare all frozen source files and retain each differing fingerprint."""
    mismatches = []
    from hashlib import sha256
    from scenesmith.scene_expert.replay_provenance import inside

    required = CODE | EXECUTION_CODE if "executable_start" in plan else CODE
    if plan.get("task", {}).get("namespace") == "scenersi_prospective_source_v1":
        required = required | {"scenesmith/scene_expert/prospective_sources.py",
                               "scenesmith/scenebenchmark_critic/metrics/spatial_accessibility/zones.py",
                               "scenesmith/scenebenchmark_critic/metrics/functional_dependency/builder.py"}
    refs = plan["source_files"]
    paths = {r["path"] for r in refs}
    if len(paths) != len(refs) or not required.issubset(paths):
        raise ValueError("invalid frozen source inventory")
    for ref in refs:
        if not is_sha256(ref["sha256"]):
            raise ValueError("invalid source digest")
        path = inside(root, ref["path"])
        actual = sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != ref["sha256"]:
            mismatches.append(
                dict(path=ref["path"], expected=ref["sha256"], actual=actual)
            )
    return mismatches


def inspect(root, plan, sha, blind=None, *, verify_sources=False):
    """Recover the immutable scheduler denominator independently of live source bytes."""
    check_assignment(root, plan)
    mesh = plan["kind"] == "source" and plan["spec"].get("use_mode") == "477_mesh.v1"
    mismatches = []
    if verify_sources and not mesh:
        preflight(root, plan, live=False)
    arms = {}
    for arm in plan["arm_order"]:
        out = output_dir(root, plan, arm)
        counts = {}
        if plan["kind"] == "source" and plan["spec"].get("use_mode") == "477_mesh.v1":
            from scenesmith.scene_expert.group_capture import has_planner_wire

            from scenesmith.scene_expert.group_accounting import (
                ledger,
                action_counts,
                transport_counts,
                scheduler_identity,
            )

            binding = ledger(out) / "binding.json"
            allocated = (out / "allocation.json").is_file() or binding.is_file()
            if allocated:
                record = (
                    read_json(binding)
                    if binding.is_file()
                    else dict(
                        approval=read_json(out / "approval.json"),
                        allocation=scheduler_identity(
                            read_json(out / "allocation.json")
                        ),
                    )
                )
                validate_launch(
                    plan, sha, arm, record["approval"], record["allocation"]
                )
                for key in ("approval", "allocation"):
                    actual = out / (key + ".json")
                    if not actual.exists():
                        continue
                    value = read_json(actual)
                    if key == "allocation":
                        value = scheduler_identity(value)
                    if value != record[key]:
                        raise ValueError("worker and scheduler receipts disagree")
            allocation_evidence = {}
            if allocated:
                allocation_evidence = dict(
                    allocation_identity={
                        k: record["allocation"][k] for k in ("job_uid", "worker_uid")
                    },
                    allocation_receipt=reference(
                        root, binding if binding.is_file() else out / "allocation.json"
                    ),
                )
            failed = (ledger(out) / "startup_failure.json").is_file()
            if failed and not allocated:
                raise ValueError("startup failure without a registered allocation")
            if verify_sources:
                mismatches = source_mismatches(root, plan)
                if not mismatches and (out / "launch.json").is_file():
                    preflight(root, plan, live=False)
            if mismatches:
                arms[arm] = dict(
                    state="unknown",
                    reason="source_mismatch",
                    windows=[],
                    **allocation_evidence,
                    counts=dict(
                        allocated=int(allocated),
                        startup_failed=int(failed),
                        determinate=0,
                        safe_repaired=0,
                    ),
                )
                continue
            wire = (
                allocated
                and (out / "launch.json").exists()
                and has_planner_wire(out, plan, read_json(out / "launch.json"))
            )
            counts = dict(
                allocated=int(allocated),
                first_request=int(wire),
                startup_failed=int((ledger(out) / "startup_failure.json").is_file()),
                **transport_counts(out, plan["backbone"]["base_model_alias"]),
                action_observed=0,
                action_unknown=0,
                successful_tool_calls=0,
                interrupted_windows=0,
                determinate=0,
                safe_repaired=0,
            )
        if not (out / "terminal.json").is_file():
            partial = []
            if counts and counts["allocated"] and (out / "launch.json").exists():
                partial = [
                    read_experience(
                        root, reference(root, path), plan["spec"], plan["task"]
                    )
                    for path in sorted((out / "windows").glob("*/window.json"))
                ]
                counts.update(action_counts(out, partial))
            arms[arm] = dict(
                state="startup_failed" if counts.get("startup_failed") else "unknown",
                reason=(
                    "startup_failure"
                    if counts.get("startup_failed")
                    else (
                        "startup_outcome_unseen"
                        if mesh and allocated and not (out / "launch.json").exists()
                        else "missing_terminal"
                    )
                ),
                counts=counts,
                windows=partial,
            )
            if mesh:
                arms[arm].update(allocation_evidence)
            continue
        terminal = read_json(out / "terminal.json")
        launch = read_json(out / "launch.json")
        approval, allocation = (
            read_json(out / (key + ".json")) for key in ("approval", "allocation")
        )
        validate_launch(plan, sha, arm, approval, allocation)
        model_load(root, plan, sha, arm, allocation)
        expected = dict(
            arm=arm,
            run_id=out.name,
            plan_sha256=sha,
            job_uid=allocation["job_uid"],
            worker_uid=allocation["worker_uid"],
        )
        if plan.get("checkpoint_protocol"):
            expected["decision_budget_sha256"] = digest(decision_budget(plan))
        if (
            reference(root, out / "plan.json")["sha256"] != sha
            or launch != expected
            or any(terminal[k] != v for k, v in launch.items())
        ):
            raise ValueError("terminal identity differs from assigned Worker")
        row = arms[arm] = dict(
            state="completed" if terminal["exit_code"] == 0 else "native_failure",
            terminal=terminal,
        )
        if mesh:
            row.update(allocation_evidence)
        if plan["kind"] == "source":
            actual = [
                reference(root, p)
                for p in sorted((out / "windows").glob("*/window.json"))
            ]
            if actual != terminal["windows"]:
                raise ValueError("source operation window inventory changed")
            row["windows"] = [
                read_experience(root, ref, plan["spec"], plan["task"]) for ref in actual
            ]
            if counts:
                counts.update(action_counts(out, row["windows"]))
                counts["determinate"] = int(
                    any(w["status"] != "unknown" for w in row["windows"])
                )
                row["counts"] = counts
            row["interrupted_windows"] = sum(
                not (p / "window.json").is_file()
                for p in (out / "windows").glob("*")
                if p.is_dir()
            )
        elif plan["kind"] == "checkpoint":
            from scenesmith.scene_expert.group_scene import checkpoint_refs

            refs = checkpoint_refs(root, out)
            if refs != terminal["checkpoint"]:
                raise ValueError("captured decision originals changed")
            row["captured"] = len(refs) == 5
            if not row["captured"]:
                row["missing_checkpoint_reason"] = "native_failure" if terminal["exit_code"] else "no_complete_checkpoint"
        elif plan["kind"] == "scene":
            from scenesmith.scene_expert.group_scene import scene_artifacts

            if scene_artifacts(root, plan, out) != terminal["artifacts"]:
                raise ValueError("scene originals differ from native termination")
        elif terminal["exit_code"] == 0:
            from scenesmith.scene_expert.group_decision import inspect_decision

            if (
                reference(root, out / "choice.json")["sha256"]
                != terminal["choice_sha256"]
            ):
                raise ValueError("terminal choice changed")
            row["decision"] = inspect_decision(root, out, plan)
    if plan["kind"] == "scene":
        from scenesmith.scene_expert.group_scene import reviewed_scene

        return reviewed_scene(root, plan, sha, arms, blind)
    ready = all(
        r["state"] == "completed"
        and (
            bool(r["windows"]) and not r["interrupted_windows"]
            if plan["kind"] == "source"
            else (
                r["captured"]
                if plan["kind"] == "checkpoint"
                else r["decision"]["accounted"]
                and (
                    "repair_target" not in plan["spec"]
                    or bool(
                        (r["decision"].get("repair_grade") or {}).get(
                            "result_state_verified"
                        )
                    )
                )
                and all(
                    r["decision"]["labels"][i] is not None
                    for i in r["decision"]["execution_set"]
                )
                and r["decision"]["research_bounds"]["selected"] in ([0, 0], [1, 1])
            )
        )
        for r in arms.values()
    )
    return dict(
        schema_version=SCHEMA,
        plan_sha256=sha,
        kind=plan["kind"],
        arm_order=plan["arm_order"],
        **(dict(observed_call_roles=["planner", "designer"]) if mesh else {}),
        **(
            dict(
                source_verification=dict(
                    state="mismatch" if mismatches else "matched", mismatches=mismatches
                )
            )
            if mesh and verify_sources
            else {}
        ),
        arms=arms,
        ready=ready,
    )


def batch(root, path):
    manifest = read_json(path)
    cohort = bound_json(root, manifest["cohort"], "batch roster")
    training = set(cohort.get("train_choice_assignments", []))
    training_batch = manifest.get("purpose") == "reviewed_train_choice"
    plans = {}
    uids, workers = set(), set()
    for ref in manifest["plans"]:
        p = bound_json(root, ref, "batch plan")
        if (
            p["pair_id"] in plans
            or p["cohort"]["sha256"] != manifest["cohort"]["sha256"]
        ):
            raise ValueError("duplicate allocation or incompatible cohort")
        if p["kind"] != manifest["kind"]:
            raise ValueError("batch kind differs from allocation")
        if (p["pair_id"] in training) != training_batch or (
            (p.get("purpose") == "reviewed_train_choice") != training_batch
        ):
            raise ValueError("TRAIN sources cannot enter a development comparison")
        review_ref = manifest.get("blinded_reviews", {}).get(p["pair_id"])
        review = (
            bound_file(root, review_ref, "batch blind review") if review_ref else None
        )
        row = inspect(root, p, ref["sha256"], review, verify_sources=True)
        for arm in row["arms"].values():
            identity = arm.get("terminal") or arm.get("allocation_identity")
            if identity:
                uid, worker = (identity[k] for k in ("job_uid", "worker_uid"))
                if uid in uids or worker in workers:
                    raise ValueError("reused batch job or worker")
                uids.add(uid)
                workers.add(worker)
        plans[p["pair_id"]] = row
    if not plans or set(plans) != {
        k
        for k, v in cohort["assignments"].items()
        if v[0] == manifest["kind"] and (k in training) == training_batch
    }:
        raise ValueError("batch omits or substitutes a frozen assignment")
    result = dict(plans=plans, ready=all(row["ready"] for row in plans.values()))
    if manifest.get("schema_version") != BATCH:
        raise ValueError("unsupported group batch schema")
    if training_batch:
        return dict(result, purpose="reviewed_train_choice")
    if manifest["kind"] == "decision":
        from scenesmith.scene_expert.paired_inference import summarize_binary

        executor_only = any(row["arm_order"] == EXECUTOR_PAIR for row in plans.values())
        if executor_only and any(
            row["arm_order"] != EXECUTOR_PAIR for row in plans.values()
        ):
            raise ValueError(
                "executor and retrieval contrasts require separate batches"
            )
        baseline, treatment = (
            EXECUTOR_PAIR if executor_only else ("resample", "verified")
        )
        primary_order = EXECUTOR_PAIR if executor_only else ["verified", "resample"]
        contracts, pairs, times = [], [], {treatment: 0.0, baseline: 0.0}
        primary_families = set()
        controls, primary_inputs = {}, {}
        all_known = True
        graded = {arm: [] for arm in (baseline, treatment)}
        uses_target = []
        for ref in manifest["plans"]:
            plan = bound_json(root, ref, "development comparison")
            family = plan["task"]["family"]
            matched_inputs = {
                k: plan.get(k)
                for k in (
                    "task",
                    "spec",
                    "snapshot",
                    "checkpoint_plan",
                    "request",
                    "observation",
                    "boundary",
                    "bank",
                    "calibration",
                    "backbone",
                    "budget",
                    "source_files",
                    "joint_action_policy",
                )
            }
            if plan["arm_order"] == ["verified", "generic", "erased"]:
                if family in controls:
                    raise ValueError("repeated hint control family")
                decisions = plans[plan["pair_id"]]["arms"]
                if all(
                    (v.get("decision") or {}).get("hint_delivered")
                    for v in decisions.values()
                ):
                    controls[family] = matched_inputs
            if plan["arm_order"] != primary_order:
                continue
            if plan["task"]["family"] in primary_families:
                raise ValueError("repeated primary family")
            primary_families.add(family)
            primary_inputs[family] = matched_inputs
            contracts.append(
                [
                    plan["backbone"],
                    plan["budget"],
                    plan["bank"]["sha256"],
                    plan["calibration"]["sha256"],
                    plan["source_files"],
                    plan.get("joint_action_policy"),
                ]
            )
            outcomes = []
            uses_target.append("repair_target" in plan["spec"])
            for arm in (baseline, treatment):
                row = plans[plan["pair_id"]]["arms"][arm]
                decision = row.get("decision") or {}
                graded[arm].append(decision.get("repair_grade"))
                selected = decision.get("research_bounds", {}).get("selected")
                outcomes.append(
                    True
                    if selected == [1, 1]
                    else False if selected == [0, 0] else None
                )
                costs = decision.get("costs", [])
                known = (
                    decision.get("accounted")
                    and costs
                    and all(c.get("service_sec") is not None for c in costs)
                )
                all_known = bool(all_known and known)
                times[arm] += sum(c.get("service_sec") or 0 for c in costs)
            pairs.append(tuple(outcomes))
        if any(c != contracts[0] for c in contracts[1:]):
            raise ValueError(
                "primary families used incompatible bank, backbone, source, calibration or budget"
            )
        if pairs:
            result["matched_hint_controls"] = (
                None if executor_only else controls == primary_inputs
            )
            summary = summarize_binary(pairs)
            ratio = (
                times[treatment] / times[baseline]
                if all_known and times[baseline]
                else None
            )
            result["primary"] = dict(
                summary, service_seconds=times, service_ratio=ratio
            )
            result["primary"]["resource_gate"] = (
                len(pairs) == 4
                and summary["rescues"] >= 2
                and summary["regressions"] == 0
                and not summary["unknown_pairs"]
                and ratio is not None
                and ratio <= 1.10
                and all(
                    plans[p]["arms"][treatment]["decision"]["selected_protection"]
                    == "pass"
                    and (
                        executor_only
                        or plans[p]["arms"][treatment]["decision"]["hint_delivered"]
                    )
                    for p in plans
                    if plans[p]["arm_order"] == primary_order
                )
            )
            if any(uses_target):
                if not all(uses_target):
                    raise ValueError(
                        "mixed group and repair endpoints across primary families"
                    )
                from scenesmith.scene_expert.repair_endpoint import summarize

                arms = {arm: summarize(rows) for arm, rows in graded.items()}
                result["historical_group"] = result["primary"]
                aligned = list(zip(graded[baseline], graded[treatment], strict=True))

                def outcome(row):
                    return (
                        row["rescued"] if row and row["result_state_verified"] else None
                    )

                summary = summarize_binary(
                    [(outcome(a), outcome(b)) for a, b in aligned]
                )
                applicable = [
                    (outcome(a), outcome(b))
                    for a, b in aligned
                    if a and b and a["triggered"] is True and b["triggered"] is True
                ]
                for a, b in aligned:
                    if a and b and a["before"] != b["before"]:
                        raise ValueError(
                            "arms graded against different original repair states"
                        )
                conditional = (
                    summarize_binary(applicable)
                    if applicable
                    and all(
                        a
                        and b
                        and a["triggered"] is not None
                        and b["triggered"] is not None
                        for a, b in aligned
                    )
                    else None
                )
                result["primary"] = dict(
                    summary,
                    endpoint="external_access_rescue",
                    arms=arms,
                    conditional=conditional,
                    service_seconds=times,
                    service_ratio=ratio,
                    primary_delivery={
                        pid: record["arms"][treatment]["decision"].get("hint_delivered")
                        for pid, record in plans.items() if record["arm_order"] == primary_order
                    },
                    resource_gate=(executor_only or all(
                        record["arms"][treatment]["decision"].get("hint_delivered") is True
                        for record in plans.values() if record["arm_order"] == primary_order
                    )) and len(aligned) == 4
                    and summary["rescues"] >= 2
                    and summary["regressions"] == 0
                    and not summary["unknown_pairs"]
                    and all(not v["damage"] and not v["unknown"] for v in arms.values())
                    and ratio is not None
                    and ratio <= 1.10,
                )
    if manifest["kind"] == "scene":
        from scenesmith.scene_expert.paired_inference import summarize_binary

        pairs, families = [], set()
        for ref in manifest["plans"]:
            p = bound_json(root, ref, "scene allocation")
            if p["task"]["family"] in families:
                raise ValueError("repeated scene family")
            families.add(p["task"]["family"])
            row = plans[p["pair_id"]]
            scores = row["primary"]["case_outcomes"][p["task"]["task_id"]]
            pairs.append(
                tuple(
                    (
                        scores[a]["passed"]
                        if row["primary"]["blind_identity_verified"]
                        or scores[a]["native_complete"] is False
                        else None
                    )
                    for a in ("resample", "verified")
                )
            )
        result["primary"] = summarize_binary(pairs)
    return result


def dispatch(root, args, plan, sha):
    mesh = (
        plan.get("kind") == "source"
        and plan.get("spec", {}).get("use_mode") == "477_mesh.v1"
    )
    if (
        mesh
        and (args.run or args.inspect)
        and args.approval is not None
        and args.allocation_receipt is not None
    ):
        from scenesmith.scene_expert.group_accounting import (
            register,
            ledger,
            publish_once,
        )

        check_assignment(root, plan)
        arm = args.arm or "collect"
        register(
            output_dir(root, plan, arm),
            plan,
            sha,
            arm,
            read_json(args.approval),
            read_json(args.allocation_receipt),
        )
    if args.inspect:
        report = inspect(root, plan, sha, args.blinded_review, verify_sources=True)
    else:
        report = dict(
            schema_version=SCHEMA,
            plan_sha256=sha,
            kind=plan.get("kind"),
            arm_order=plan.get("arm_order"),
        )
        try:
            bank = preflight(root, plan)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            if (
                mesh
                and args.run
                and args.approval is not None
                and args.allocation_receipt is not None
            ):
                destination = output_dir(root, plan, args.arm)
                if (
                    not (destination / "launch.json").exists()
                    and not (ledger(destination) / "startup_failure.json").exists()
                ):
                    publish_once(
                        ledger(destination) / "startup_failure.json",
                        dict(stage="preflight", reason=str(exc)),
                    )
            print(json.dumps(dict(report, ready=False, reason=str(exc))))
            return 2
        if args.run:
            return run(root, args.plan, args, plan, sha, bank)
        report.update(
            ready=True, runs=[command(root, plan, a) for a in plan["arm_order"]]
        )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["ready"] else 3
