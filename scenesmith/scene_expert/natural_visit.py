"""Single frozen base-policy visit drawn family-first from official TRAIN metadata."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

from scenesmith.scene_expert.experiment_identity import FIRST_VISIT_TRANSPORT, NATURAL_VISIT, Q8_INFERENCE
from scenesmith.scene_expert.geometry_lineage import geometry_keys, verify_historical_inputs
from scenesmith.scene_expert.group_census import EXPOSED, SOURCE, official_rows, row_sha256
from scenesmith.scene_expert.policy_pair import (
    AssignedCase,
    _command,
    _safe_id,
    _write_terminal,
)
from scenesmith.scene_expert.replay_provenance import bound_json, inside
from scenesmith.scene_expert.routing_dispatch import frozen_dispatch_capture
from scenesmith.scene_expert.slow_memory.repair_policy import model_for

SCHEMA = "sceneexpert.natural_train_visit.v1"
METADATA_SHA = "a42e4d87b68a044c285681296a7f54aea105ce1d8c4f195a96e127ae9b363227"


def campaign_membership(root: Path, official: dict) -> tuple[dict, dict]:
    """Resolve all published assignment registries without opening outcome artifacts."""
    folds = defaultdict(set)
    from scenesmith.scene_expert.slow_memory.repair_census import METADATA

    index = bound_json(
        root,
        dict(path=METADATA.as_posix(), sha256=METADATA_SHA),
        "frozen campaign inventory",
    )
    campaigns = {
        p: h
        for p, h in index["metadata_files"].items()
        if Path(p).name == "campaign.json"
    }
    for path, sha in campaigns.items():
        ref = dict(path=path, sha256=sha)
        if Path(ref["path"]).name != "campaign.json":
            raise ValueError("sampling frame requires registered campaign metadata")
        for r in bound_json(root, ref, "frozen source assignment")["tasks"]:
            if r.get("dataset_namespace", "sceneeval500") != "sceneeval500":
                continue
            key = str(r["sceneeval_id"])
            if r["prompt"] != official[key]["Description"] or r["split"] not in {
                "train",
                "test",
                "validation",
            }:
                raise ValueError("campaign differs from the original task or fold")
            folds[key].add(r["split"])
    return folds, campaigns


def _reviewed_frame(root: Path, plan: dict) -> tuple:
    """Reopen the original campaigns, family decisions, consumed layouts and donors."""
    rows = official_rows(root / SOURCE)
    official = {r["ID"]: r for r in rows}
    cohort = bound_json(root, plan["cohort_manifest"], "pre-outcome assignment frame")
    folds, campaigns = campaign_membership(root, official)
    if {ref["path"]: ref["sha256"] for ref in cohort["campaigns"]} != campaigns:
        raise ValueError("campaign inventory differs from frozen frame")
    lineage = cohort["lineage"]
    reserved = EXPOSED | {"407", "411", "477"}
    formal = plan["purpose"] == "natural_first_visit"
    if "prior_assignment" in plan:
        prior = plan["prior_assignment"]
        previous = bound_json(root, prior["plan"], "previous allocation")
        approval = bound_json(root, prior["approval"], "previous PI authorization")
        if (not formal or "prior_assignment" in previous
                or previous["purpose"] != plan["purpose"]
                or approval.get("approved") is not True
                or approval.get("scope") != "one_natural_train_first_visit"
                or approval.get("plan_sha256") != prior["plan"]["sha256"]
                or any(approval[k] != previous[k] for k in ("assignment_id", "attempt_id"))
                or any(previous[k] == plan[k] for k in ("assignment_id", "attempt_id", "pair_id"))
                or any(previous[k] != plan[k] for k in (
                    "draw_seed", "family_review", "source_authorization", "source_roster",
                    "budget", "behavior_policy", "hard_limit_sec", "memory_sha256", "fast_condition"))
                or "semantics" not in plan.get("repair_observation", {})):
            raise ValueError("unverified exclusion or changed sampling protocol")
        old, _ = selected_target(root, previous)
        if approval["case_id"] != old["case_id"]:
            raise ValueError("previous authorization case mismatch")
        # Reserved before outcome inspection, even if no application receipt exists.
        reserved.add(old["case_id"])
    donors = []
    quarantine = set()
    if formal:
        reserved.add("419")
        signed = bound_json(root, plan["family_review"], "PI family and geometry rulings")
        authorization = bound_json(root, plan["source_authorization"], "frozen fast donors")
        seed = bound_json(root, plan["draw_seed"], "registered draw seed")
        if (not signed.get("reviewer") or signed.get("approved") is not True
                or signed["lineage"] != lineage or signed["campaigns"] != cohort["campaigns"]
                or signed["source_authorization"] != plan["source_authorization"]
                or seed["family_review"] != plan["family_review"] or seed["seed"] != cohort["seed"]):
            raise ValueError("natural draw lacks a bound family, donor and seed review")
        donors = signed["fast_donors"]
        donor_ids = [(x["namespace"], str(x["case_id"]), x["run_id"]) for x in donors]
        required_ids = {(x["namespace"], str(x["case_id"]), x["run_id"]) for x in authorization["sources"]}
        if len(donors) != len(required_ids) or set(donor_ids) != required_ids:
            raise ValueError("incomplete fast donor geometry review")
        expected_family = {(x["namespace"], str(x["case_id"]), x["run_id"]): x["family"] for x in authorization["sources"]}
        if any(d["family"] != expected_family[i] for d, i in zip(donors, donor_ids)):
            raise ValueError("reviewed donor family disagrees with fast authorization")
        for key in folds:
            original = official[key]
            expected_prompt = hashlib.sha256(original["Description"].encode()).hexdigest()
            if (lineage[key]["raw_row_sha256"] != row_sha256(original)
                    or lineage[key]["prompt_sha256"] != expected_prompt):
                raise ValueError("reviewed family bound to a different official row")
        quarantine.update(k for k, v in lineage.items() if v["potential_overlaps"])
        # Reconstruct derived geometry from frozen bytes without modifying the signed roster.
        lineage = {k: verify_historical_inputs(root, entry) for k, entry in lineage.items()}
        donors = [verify_historical_inputs(root, entry) for entry in donors]
        for entry in [*lineage.values(), *donors]:
            if not entry.get("family_rationale") or not entry.get("geometry_source"):
                raise ValueError("missing reviewed family or geometry evidence")
            for history in entry["historical_inputs"]:
                if history["status"] != "verified":
                    quarantine.update(map(str, history["potential_overlaps"]))
            quarantine.update(map(str, entry["potential_overlaps"]))
    if not folds or (set(folds) | reserved) - set(lineage):
        raise ValueError("incomplete all-fold family and parent inventory")
    families, parents, protected_aliases = set(), set(), set()
    for donor in donors:
        families.add(donor["family"])
        parents.update(geometry_keys(donor))
        protected_aliases.update(donor["aliases"])
        protected_aliases.add(donor["prompt_sha256"])
    for key, entry in lineage.items():
        keys = geometry_keys(entry)
        if not entry["family"]:
            raise ValueError("missing lineage")
        if key in reserved or folds.get(key) != {"train"} or entry.get("reserved", False):
            families.add(entry["family"])
            parents.update(keys)
            protected_aliases.update(entry.get("aliases", []))
            protected_aliases.add(entry.get("prompt_sha256"))
    frame = defaultdict(list)
    for key in sorted(folds, key=int):
        row, line = official[key], lineage[key]
        if (
            int(key) > 100
            and key not in reserved and key not in quarantine and "*" not in quarantine
            and not line.get("reserved", False)
            and line.get("geometry_source") != "unknown"
            and (not formal or line["geometry_source"] == "fresh_text")
            and folds[key] == {"train"}
            and row["SceneScope"] == "single_room"
            and row["Difficulty"].lower() == "hard"
            and (row["OORel"].strip() or row["OARel"].strip())
            and (not formal or not ({line["prompt_sha256"], *line["aliases"]} & protected_aliases))
            and line["family"] not in families
            and not geometry_keys(line).intersection(parents)
        ):
            frame[line["family"]].append(key)
    if (
        not frame
        or dict(frame) != cohort["eligible_by_family"]
        or type(cohort["seed"]) is not int
    ):
        raise ValueError(
            "frozen family-first frame differs from reconstructed candidates"
        )
    return rows, cohort, lineage, parents


def historical_protection(root: Path, baseline: dict) -> list[str]:
    """Reproduce a frozen natural frame without selecting a new training visit."""
    if baseline["schema_version"] != SCHEMA or baseline["purpose"] != "natural_first_visit":
        raise ValueError("expected a frozen natural baseline")
    *_, parents = _reviewed_frame(root, baseline)
    if sorted(parents) != baseline["target"]["protected_geometry_sha256"]:
        raise ValueError("inconsistent historical protection")
    return sorted(parents)


def selected_target(root: Path, plan: dict) -> tuple[dict, AssignedCase]:
    """Reconstruct the draw from frozen registries and the all-fold lineage roster."""
    from .qwen4.use import development
    if development(plan):
        from .qwen4.launch import development_case
        _, _, case = development_case(root, plan)
        return plan["target"], case
    if (
        plan["schema_version"] != SCHEMA
        or plan["arm_order"] != ["base"]
        or plan["dataset_namespace"] != "sceneeval500"
        or not _safe_id(plan["pair_id"])
    ):
        raise ValueError("expected one natural SceneEval TRAIN base visit")
    rows, cohort, lineage, parents = _reviewed_frame(root, plan)
    official = {r["ID"]: r for r in rows}
    frame = cohort["eligible_by_family"]
    formal = plan["purpose"] == "natural_first_visit"
    rng = random.Random(cohort["seed"])
    family = rng.choice(sorted(frame))
    key = rng.choice(frame[family])
    row = official[key]
    target = dict(
        case_id=key,
        namespace="sceneeval500",
        family=family,
        parent_sha256=lineage[key]["parent_sha256"],
        raw_row_sha256=row_sha256(row),
        prompt_sha256=hashlib.sha256(row["Description"].encode()).hexdigest(),
    )
    if "geometry_source" in lineage[key]:
        for field in ("geometry_source", "source_ref", "ancestors", "generated_geometry_sha256", "historical_inputs"):
            if field in lineage[key]:
                target[field] = lineage[key][field]
    if formal:
        target["protected_geometry_sha256"] = sorted(parents)
    if target != plan["target"] or plan["inclusion_probability"] != [
        1,
        len(frame) * len(frame[family]),
    ]:
        raise ValueError("plan differs from the preregistered draw")
    return target, AssignedCase(rows.index(row), row["Description"])


def _sha(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def baseline_stage_budget() -> dict:
    """Use the frozen 4c budget that the natural experiment inherits."""
    import yaml
    config = Path(__file__).resolve().parents[2] / "configurations/experiment/ablation_4c_qwen3_hybrid_memory.yaml"
    return yaml.safe_load(config.read_bytes())["scene_expert"]["stage_budget"]


def launch_receipt(plan, plan_sha, target, case, output, policy, allocation, admission):
    """Construct the same immutable policy handoff in production and SDK controls."""
    if (
        policy["condition"] != "base"
        or policy.get("adapter_model")
        or policy.get("adapter_sha256")
        or policy.get("adapter_scale", 0) != 0
    ):
        raise ValueError("natural first visit requires the unadapted base")
    model_for(policy, "furniture", "designer", "request_design_change")
    if row_sha256(policy) != plan["policy_content_sha256"]:
        raise ValueError("policy content changed")
    condition = plan.get("fast_condition")
    from .qwen4.use import development, fields
    if plan.get("purpose") == "natural_first_visit" or development(plan):
        active = admission["records"]
        has_experience = bool(active.get("success") or active.get("failure"))
        if not ((condition == "cold_empty" and not any(active.values()))
                or (condition == "certified_history" and has_experience)):
            raise ValueError("declared fast condition disagrees with certified memory records")
    optional = {}
    if "repair_observation" in plan:
        from scenesmith.scene_expert.slow_memory.repair_boundaries import check_spec

        check_spec(plan["repair_observation"])
        optional["repair_observation"] = plan["repair_observation"]
    version = SCHEMA
    if "q4_visit" in plan:
        from uuid import uuid4
        from .qwen4.contract import SCHEMA as version, identity
        from .qwen4.visit import validate_binding

        validate_binding(plan, policy)
        optional.update(fields(plan))
        optional.update(q4_visit=plan["q4_visit"], identity=identity(uuid4().hex, plan_sha))
    return dict(
        **optional,
        fast_condition=condition,
        schema_version=version,
        source="development" if development(plan) else ("engineering_control" if "q4_visit" in plan and plan.get("purpose") == "engineering_control" else "natural"),
        plan_sha256=plan_sha,
        assignment_id=plan["assignment_id"],
        attempt_id=plan["attempt_id"],
        job_uid=allocation["job_uid"],
        worker_uid=allocation["worker_uid"],
        native_scene=case.artifacts(output)["status"]
        .parent.relative_to(output)
        .as_posix(),
        native_trace=case.artifacts(output)["trace"].relative_to(output).as_posix(),
        arm="base",
        repair_policy=policy,
        protocol=Q8_INFERENCE if "use" in optional else NATURAL_VISIT,
        stage_budget=baseline_stage_budget(),
        transport=FIRST_VISIT_TRANSPORT,
        target=target,
        dispatch_capture=frozen_dispatch_capture({target["case_id"]: case}),
    )


def assignment_for(plan: dict, sha: str, target: dict) -> dict:
    """Derive the sealed allocation from the same purpose used at dispatch."""
    from .qwen4.use import development, fields
    dev = development(plan)
    use = fields(plan)
    return dict(
        target,
        namespace="sceneeval500",
        task_id=target["case_id"],
        fast_condition=plan.get("fast_condition"),
        split="development" if dev else "train",
        **use,
        attempt_id=plan["attempt_id"],
        assignment_id=plan["assignment_id"],
        launch_plan_sha256=sha,
        provenance="development" if dev else ("natural" if plan["purpose"] == "natural_first_visit" else "engineering_control"),
        policy_sha256=plan["behavior_policy"]["sha256"],
        assessor_sha256=plan["assessor_sha256"],
        checks=plan["checks"],
    )


def visit_command(root: Path, plan: dict, sha: str, bank: Path, policy: dict,
                  admission: bytes, use: bool) -> tuple:
    """Compose the five-stage argv and environment without activating the service."""
    if not admission:
        raise ValueError("missing bank admission for visit command")
    port = plan["service"]["port"]
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("invalid backend port")
    runtime = dict(
        base_endpoint=f"http://127.0.0.1:{port}/v1",
        base_model_alias=policy["base_model"],
    )
    frozen = dict(
        pair_id=plan["pair_id"],
        runtime=runtime,
        case_ids=[plan["target"]["case_id"]],
        memory=bank / "manifest.json",
        registry=root / SOURCE,
        scene_rsi_release=True,
        arm_order=["base"],
        start_mode="text",
        dimension=Q8_INFERENCE if use else NATURAL_VISIT,
        base=None,
        bank_admission=admission,
    )
    cmd, env, output = _command(root, frozen, "base", sha)
    # scene_rsi_community appends ablation_4c to the configured memory root.
    env["SCENEEXPERT_MEMORY_DIR"] = str(bank.parent)
    env["SCENEEXPERT_MODEL_ID"] = policy["base_model"]
    env["SCENEEXPERT_CHAT_COMPLETIONS_STREAM"] = "false"
    env["SCENEEXPERT_NATURAL_VISIT_ROOT"] = str(output)
    return cmd, env, output


def required_sources(plan: dict) -> set[str]:
    """Return the production source requirements for a signed visit."""
    from .policy_pair import _REQUIRED_SOURCES
    required = set(_REQUIRED_SOURCES) | {
        "scenesmith/experiments/indoor_scene_generation.py",
        "scenesmith/scene_expert/natural_visit.py",
        "scenesmith/scene_expert/base_worker_observer.py",
        "scenesmith/scene_expert/slow_memory/visit_receipts.py",
        "scenesmith/scene_expert/slow_memory/repair_policy.py",
        "configurations/experiment/scene_rsi_community.yaml",
    }
    from .qwen4.use import development

    dev = development(plan)
    if dev or plan.get("purpose") == "natural_first_visit":
        required.update({
            "scenesmith/agent_utils/turn_trimming_session.py", "scenesmith/utils/openai.py",
            "scenesmith/scene_expert/geometry_lineage.py", "scenesmith/scene_expert/slow_memory/success_trajectory.py",
            "scenesmith/agent_utils/vlm_service.py", "scenesmith/agent_utils/scene_analyzer.py",
            "scenesmith/scene_expert/routing_dispatch.py", "scenesmith/scenebenchmark_critic/intent_compiler.py",
            "scenesmith/scene_expert/slow_memory/repair_wire.py",
            "scenesmith/scene_expert/slow_memory/protected_delivery.py",
            "scenesmith/scene_expert/slow_memory/readonly_edit_audit.py",
            "scenesmith/scene_expert/slow_memory/repair_edits.py", "scenesmith/scene_expert/group_accounting.py",
            *(f"scenesmith/{stage}_agents/base_{stage}_agent.py" for stage in ("furniture", "wall", "ceiling", "manipuland")),
            "scripts/train_sceneexpert_repair_sft.py", "configurations/experiment/ablation_4c_qwen3_hybrid_memory.yaml",
        })
    if "repair_observation" in plan:
        if "semantics" in plan["repair_observation"]:
            required.update({
                "scenesmith/scene_expert/hooks.py",
                "scenesmith/scene_expert/slow_memory/repair_index.py",
                "scenesmith/scene_expert/slow_memory/repair_event.py",
                "scenesmith/scene_expert/slow_memory/repair_credit.py",
                "scenesmith/scene_expert/slow_memory/repair_fork.py",
            })
        required.update({
            "scenesmith/scene_expert/slow_memory/repair_boundaries.py",
            "scenesmith/scene_expert/slow_memory/repair_edits.py",
            "scenesmith/agent_utils/stage_working_memory.py",
            "scenesmith/scene_expert/routing_dispatch.py",
            "scenesmith/agent_utils/base_stateful_agent.py",
            "scenesmith/agent_utils/room.py",
            "scenesmith/agent_utils/house.py",
        })
    if "q4_visit" in plan:
        required.update(
            f"scenesmith/scene_expert/qwen4/{name}"
            for name in ("visit.py", "designer_feedback.py", "designer_session.py", "designer_intent.py", "contract.py", "launch.py", "service.py", "audit.py", "processor.py", "processor_files.json", "runtime.json")
        )
        required.update({"scenesmith/scene_expert/qwen4/observation.py",
                         "scenesmith/furniture_agents/tools/vision_tools.py",
                         "scenesmith/scene_expert/native_completion.py",
                         "scenesmith/agent_utils/intra_turn_image_filter.py"})
    if dev or {"use_purpose", "use_review", "allowed_consumers"}.intersection(plan):
        required.add("scenesmith/scene_expert/qwen4/use.py")
    if dev:
        required.update({"scenesmith/scene_expert/qwen4/preview.py",
                         "scenesmith/scene_expert/qwen4/q8.json",
                         "scenesmith/scene_expert/qwen4/protection.py"})
    return required


def _read_visit(root: Path, args, plan: dict, sha: str, step) -> tuple:
    """Rebuild the entire input contract without creating output or invoking services."""
    from .bank_admission import certified_plan_bytes
    from .base_worker_observer import model_path
    from .joint_release import file_hash
    from .slow_memory.paired import digest
    from .policy_pair import _verified_file
    from .qwen4.use import development, fields

    step("plan_bytes")
    raw = args.plan.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha or json.loads(raw) != plan:
        raise ValueError("changed visit plan")
    step("purpose")
    dev, use = development(plan), fields(plan)
    step("source_inventory")
    if not required_sources(plan).issubset(ref["path"] for ref in plan["source_files"]):
        raise ValueError("incomplete source-content inventory")
    for ref in plan["source_files"]:
        _verified_file(root, ref)
    step("target_and_history")
    target, case = selected_target(root, plan)
    step("semantics_and_policy")
    if "semantics" in plan.get("repair_observation", {}):
        from scenesmith.scene_expert.slow_memory.repair_index import preflight_semantics

        preflight_semantics(plan["repair_observation"], case.prompt)
        if "q4_visit" not in plan and file_hash(model_path(root, plan["processor_path"]) / "chat_template.jinja") != plan["repair_observation"]["template_sha256"]:
            raise ValueError("template differs from preregistration")
    if not dev and plan["purpose"] not in {"natural_first_visit", "engineering_control"}:
        raise ValueError("unknown visit purpose")
    if args.run and not dev and plan["purpose"] != "natural_first_visit":
        raise ValueError("engineering controls are offline only")
    if any(not _safe_id(plan[k]) for k in ("assignment_id", "attempt_id")):
        raise ValueError("invalid visit identity")
    policy = bound_json(root, plan["behavior_policy"], "frozen base behavior policy")
    from .qwen4.contract import ALIAS
    if (policy["base_model"] == ALIAS) != ("q4_visit" in plan):
        raise ValueError("unbound Q4 behavior policy")
    step("certified_bank")
    bank = inside(root, plan["memory_dir"])
    if dev and plan["fast_condition"] == "cold_empty":
        from .bank_admission import BANK_FILES

        if any((bank / name).stat().st_size for name in BANK_FILES if name != "manifest.json"):
            raise ValueError("development cold bank contains records or events")
    assigned = {target["case_id"]: case}
    admission = certified_plan_bytes(root, plan, assigned)
    if policy["fast_sha256"] != digest(plan["memory_sha256"]):
        raise ValueError("base policy and frozen fast bank differ")
    step("command_and_limits")
    cmd, env, output = visit_command(root, plan, sha, bank, policy, admission, bool(use))
    if (
        type(plan["minimum_free_bytes"]) is not int
        or plan["minimum_free_bytes"] <= 0
        or type(plan["hard_limit_sec"]) is not int
        or not 0 < plan["hard_limit_sec"] <= 14400
    ):
        raise ValueError("invalid output reservation or resource bound")
    if (
        set(plan["checks"]) != {"returned", "final"}
        or not all(plan["checks"].values())
        or not _sha(plan["assessor_sha256"])
    ):
        raise ValueError("visit lacks frozen delivery contract")
    assignment = assignment_for(plan, sha, target)
    if "q4_visit" in plan and not args.inspect:
        from .qwen4.visit import prepare

        prepare(root, plan, policy, output, env, step=step)
    return target, case, policy, bank, admission, cmd, env, output, assignment


def _read_grant(args, plan: dict, sha: str, step) -> dict:
    from .qwen4.use import scope

    step("approval")
    if args.arm != "base" or not args.approval:
        raise ValueError("one approved base arm required")
    approval = json.loads(args.approval.read_bytes())
    step("allocation")
    if not args.allocation_receipt:
        raise ValueError("missing actual allocation receipt")
    allocation = json.loads(args.allocation_receipt.read_bytes())
    step("scope_and_resources")
    if (
        approval.get("approved") is not True
        or approval.get("authorized_arms") != ["base"]
        or approval.get("scope") != scope(plan)
        or approval.get("plan_sha256") != sha
        or allocation.get("plan_sha256") != sha
        or allocation.get("arm") != "base"
        or not all(_safe_id(allocation.get(k)) for k in ("worker_uid", "job_uid"))
        or any(
            type(allocation.get(k)) is not int or allocation[k] != v
            for k, v in dict(
                replicas=1,
                restarts=0,
                gpu_count=1,
                hard_limit_sec=plan["hard_limit_sec"],
            ).items()
        )
    ):
        raise ValueError("approval or actual allocation differs from first visit")
    return allocation


def inspect_development(root: Path, plan_path: Path, plan_sha: str,
                        approval: Path | None, allocation: Path | None) -> dict:
    """Rehearse development admission up to the first subprocess. Never issue a grant."""
    from types import SimpleNamespace
    from .qwen4.use import development
    from .qwen4.visit import read_execution

    stages = ["plan_bytes"]
    args = SimpleNamespace(plan=plan_path, approval=approval, allocation_receipt=allocation,
                           run=True, inspect=False, arm="base")
    try:
        plan = json.loads(plan_path.read_bytes())
        if isinstance(plan, dict) and plan.get("schema") == "scenersi.development.preview.v1":
            raise ValueError("unsigned preview only, missing reviewed Q4 development plan")
        if not isinstance(plan, dict) or not development(plan) or "q4_visit" not in plan:
            raise ValueError("expected a Q4 development plan")
        stages.clear()
        target, case, policy, _, admission, _, env, output, assignment = _read_visit(
            root, args, plan, plan_sha, stages.append
        )
        resources = _read_grant(args, plan, plan_sha, stages.append)
        stages.append("launch_contract")
        launch = launch_receipt(plan, plan_sha, target, case, output, policy, resources,
                                json.loads(admission))
        read_execution(args, plan, launch, assignment, output, env, step=stages.append)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration, AttributeError) as exc:
        return dict(completed=stages[:-1], stopped_at=stages[-1], admitted=False,
                    reason=str(exc) or type(exc).__name__)
    return dict(completed=stages, stopped_at="check_deployment", admitted=False,
                reason="runtime libraries, launch and real execution not tested")


def dispatch(root, args, plan, sha):
    from .bank_admission import verify_bank_bytes
    from .base_worker_observer import exclusive, model_path, observed_service, reconcile
    from .joint_release import file_hash
    from .qwen4.use import development

    dev = development(plan)
    target, case, policy, bank, admission, cmd, env, output, assignment = _read_visit(
        root, args, plan, sha, lambda _: None
    )
    assigned = {target["case_id"]: case}
    if args.inspect:
        from scenesmith.scene_expert.slow_memory.success_trajectory import export

        attempt = dict(attempt_id=plan["attempt_id"])
        sources = {
            "launch": output / "policy_run_receipt.json",
            "worker_inventory": output / "worker_inventory.json",
            "terminal": output / "policy_exit.json",
        }
        if args.blinded_review:
            sources["measurement"] = args.blinded_review
        for name, path in sources.items():
            if path.is_file():
                attempt[name] = dict(
                    path=path.resolve().relative_to(root).as_posix(),
                    sha256=file_hash(path),
                )
        result = export(
            root,
            dict(assignments=[assignment], behavior_policy=plan["behavior_policy"]),
            dict(attempts={assignment["assignment_id"]: attempt}),
        )
        print(json.dumps(result, ensure_ascii=False))
        return 3 if result["ledger"][0]["integrity_errors"] else 0
    if not args.run:
        if not args.dry_run:
            raise ValueError("use dry-run or run for a natural visit")
        preview = launch_receipt(
            plan,
            sha,
            target,
            case,
            output,
            policy,
            dict(job_uid="dry-run", worker_uid="dry-run"),
            json.loads(admission),
        )
        print(
            json.dumps(
                dict(
                    scope="dry_run",
                    launch_preview=dict(preview, source="development" if dev else "engineering_dry_run"),
                    assignment=assignment,
                    plan_sha256=sha,
                    target=target,
                    command=cmd,
                    controls=env,
                )
            )
        )
        return 0
    allocation = _read_grant(args, plan, sha, lambda _: None)
    if "q4_visit" in plan:
        from .qwen4.visit import execute

        launch = launch_receipt(plan, sha, target, case, output, policy, allocation, json.loads(admission))
        return execute(root, args, plan, launch, assignment, case, cmd, env, output, admission, bank)
    from scripts.train_sceneexpert_repair_sft import processor_digest

    processor_root = model_path(root, plan["processor_path"])
    if "repair_observation" in plan:
        if file_hash(processor_root / "chat_template.jinja") != plan["repair_observation"]["template_sha256"]:
            raise ValueError("observation template differs from the assigned processor")
    if processor_digest(processor_root) != policy["processor_sha256"]:
        raise ValueError("installed processor differs from the frozen policy")
    if any(
        os.getenv(k)
        for k in (
            "SCENEEXPERT_GROUP_DEPLOY",
            "SCENEEXPERT_CHOICE_FORK",
            "SCENEEXPERT_GROUP_OUTPUT",
        )
    ):
        raise ValueError("natural visit inherited an experimental intervention")
    launch = launch_receipt(
        plan, sha, target, case, output, policy, allocation, json.loads(admission)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < plan["minimum_free_bytes"]:
        raise ValueError("insufficient free space on actual output volume")
    output.mkdir(exist_ok=False)
    launch.update(
        approval_sha256=file_hash(args.approval),
        allocation_receipt_sha256=file_hash(args.allocation_receipt),
    )
    exclusive(output / "policy_run_receipt.json", launch)
    (output / "bank_admission.json").write_bytes(admission)
    exclusive(output / "allocation.json", allocation)
    exclusive(output / "assigned_first_visit.json", assignment)
    (output / "visit_plan.json").write_bytes(args.plan.read_bytes())
    code, error = None, None
    try:
        with observed_service(root, output, plan, launch) as endpoint:
            env["OPENAI_BASE_URL"] = endpoint
            code = subprocess.run(
                cmd, cwd=root, env={**os.environ, **env}, check=False
            ).returncode
        verify_bank_bytes(bank, plan["memory_sha256"])
        reconcile(
            output, launch, plan["behavior_policy"]["sha256"], policy["fast_sha256"]
        )
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        _write_terminal(output, launch, code, assigned=assigned, startup_error=error)
    return code
