"""Independent native replay slots and partially identified decision outcomes."""

from __future__ import annotations

from itertools import product
import hashlib
from pathlib import Path
import subprocess
import sys
from time import monotonic

from scenesmith.scene_expert.group_evidence import endpoint
from scenesmith.scene_expert.group_memory import select_hints
from scenesmith.scene_expert.group_meter import service_cost
from scenesmith.scene_expert.slow_memory.candidate_pool import REPAIR_EVENT
from scenesmith.scene_expert.replay_provenance import bound_file, bound_json
from scenesmith.scene_expert.slow_memory.paired import (
    copy_scene_tree,
    digest,
    read_json,
    tree_hashes,
    write_json,
)


def outcome_bounds(labels: list, selected: int | None, *, confirmed_no_choice: bool = False) -> dict:
    """Sharp binary bounds, preserving S <= O even when the selection is unknown."""
    if (
        not labels
        or len(labels) > 12
        or any(x is not None and type(x) is not bool for x in labels)
    ):
        raise ValueError("invalid candidate outcome inventory")
    if selected is not None and (
        type(selected) is not int or not 0 <= selected < len(labels)
    ):
        raise ValueError("selection is outside the scheduled slots")
    if confirmed_no_choice and selected is not None:
        raise ValueError("a confirmed abstention cannot also select a slot")
    points = set()
    for complete in product(*[(0, 1) if x is None else (int(x),) for x in labels]):
        oracle = max(complete)
        possible = [complete[selected]] if selected is not None else [0] if confirmed_no_choice else {0, *complete}
        for s in possible:
            points.add((oracle, s, 1 - oracle, oracle - s))
    return {
        key: [min(v), max(v)]
        for key, v in zip(
            ("oracle", "selected", "no_candidate", "selection_loss"), zip(*points)
        )
    }


def context(root: Path, plan: dict) -> tuple:
    """Verify saved native snapshot, decision-time request and initial geometry."""
    from scenesmith.scene_expert.slow_memory.paired_provenance import (
        verify_pair_code_provenance,
    )

    source = bound_file(root, plan["snapshot"], "native decision snapshot").parent
    from scenesmith.scene_expert.group_trial import (
        check_assignment,
        inspect,
        output_dir,
    )

    ref = plan["checkpoint_plan"]
    parent = bound_json(root, ref, "frozen development acquisition")
    if (
        parent["kind"] != "checkpoint"
        or parent["arm_order"] != ["capture"]
        or any(
            parent[k] != plan[k]
            for k in ("task", "spec", "cohort", "backbone", "endpoint", "source_files")
        )
        or parent.get("joint_action_policy") != plan.get("joint_action_policy")
        or (
            "repair_target" in plan["spec"]
            and (
                parent.get("calibration") != plan.get("calibration")
                or parent.get("decision_budget", parent.get("budget")) != plan["budget"]
            )
        )
    ):
        raise ValueError("native checkpoint belongs to another allocation")
    check_assignment(root, parent)
    reviewed = inspect(root, parent, ref["sha256"])
    if (
        not reviewed["ready"]
        or source != output_dir(root, parent, "capture") / "decision_checkpoint"
    ):
        raise ValueError("source is outside the completed development acquisition")
    originals = reviewed["arms"]["capture"]["terminal"]["checkpoint"]
    if any(
        plan[k] != originals[k]
        for k in ("snapshot", "request", "observation", "boundary")
    ):
        raise ValueError("decision checkpoint refs differ from sealed acquisition")
    snap = bound_json(root, plan["snapshot"], "native decision snapshot")
    wire = bound_json(root, plan["request"], "native first request")
    observation = bound_json(root, plan["observation"], "native prestate measurement")
    boundary = bound_json(root, plan["boundary"], "native decision boundary")
    if (
        snap.get("decision_boundary") != plan.get("checkpoint_protocol", "first_mutation")
        or parent.get("checkpoint_protocol") != plan.get("checkpoint_protocol")
        or (plan.get("checkpoint_protocol") and (
            boundary.get("protocol") != plan["checkpoint_protocol"]
            or boundary.get("decision_budget_sha256") != digest(plan["budget"])
            or boundary.get("event") != REPAIR_EVENT
            or boundary.get("prefix_model_turns") != 0
        ))
        or not isinstance(snap["input"], list)
        or digest(snap["state"])
        != observation["case_pack"]["physics_evidence"]["raw_state_sha256"]
        or boundary["wire_request_sha256"] != digest(wire)
        or boundary["sdk_input_sha256"] != digest(snap["input"])
        or snap.get("model") != wire.get("model")
        or wire["model"] != plan["backbone"]["base_model_alias"]
        or not wire.get("messages")
        or not wire.get("tools")
        or snap.get("shadow_sampling")
        or (
            observation["case_pack"].get("original_task_instruction")
            or observation["case_pack"].get("task_instruction")
        )
        != plan["task"]["prompt"]
    ):
        raise ValueError(
            "snapshot, prompt, tools or prestate proof differs from assignment"
        )
    proof = bound_json(root, originals["proof"], "native checkpoint proof")
    if (
        proof["report_sha256"] != digest(observation)
        or proof["raw_state_sha256"] != proof["evaluation_state_sha256"]
        or proof["raw_state_sha256"] != digest(snap["state"])
    ):
        raise ValueError("checkpoint measurement is not bound to native state")
    if plan.get("checkpoint_protocol"):
        from .slow_memory.paired_restoration import physics_witness
        repair_tools = [tool["function"]["name"] for tool in wire["tools"]]
        initial_tools = [name for name in repair_tools if name not in {"inspect_joint_repair", "choose_joint_repair"}]
        if (boundary.get("initial_phase") != "initial_design" or boundary.get("initial_tools") != initial_tools
                or boundary.get("repair_tools") != repair_tools or not boundary.get("source_history_sha256")
                or snap.get("source_physics") != physics_witness(snap["state"], observation, proof)):
            raise ValueError("unverified initial tool phase or source physics witness")
    if tree_hashes(source / "input_scene") != snap["files"]:
        raise ValueError("restorable scene files changed")
    verify_pair_code_provenance(snap["code_provenance"], repo_root=root)
    return source, snap, wire, observation


def _decision_hint(root, plan, bank, arm, objects, tools):
    if "joint_action_policy" in plan:
        if not {"inspect_joint_repair", "choose_joint_repair"}.issubset(tools):
            raise ValueError("joint decision tools absent from the frozen model request")
        return dict(text="", delivery="furniture_designer_tool_response")
    return select_hints(root, plan, bank, arm, objects, tools)


def reservation_for(plan, remaining, seed):
    """Reserve equal independent sampling opportunities for signed TRAIN choice sources."""
    budget = plan["budget"]
    balance = dict(remaining)
    if plan.get("purpose") == "reviewed_train_choice":
        for key in balance:
            balance[key] = min(balance[key], budget[key] // budget["resample_slots"])
    return dict(balance, seed=seed, model_context_tokens=budget["model_context_tokens"])


def decision_run(
    root: Path,
    plan: dict,
    output: Path,
    arm: str,
    bank: list,
    *,
    env: dict,
    hard_limit: int,
) -> None:
    """Run each supported shadow in a fresh process with an independently restored scene."""
    from scenesmith.scene_expert.slow_memory.candidate_pool import pool_policy

    source, snap, wire, observation = context(root, plan)
    tools = {
        t["function"]["name"] for t in wire["tools"] if t.get("type") == "function"
    }
    hint = _decision_hint(
        root,
        plan,
        bank,
        arm,
        observation["case_pack"]["scene_geometry"]["objects"],
        tools,
    )
    write_json(output / "selection.json", hint)
    # Both the SDK input and the independently checked HTTP body carry the same addition.
    if hint["text"]:
        message = {"role": "user", "content": hint["text"]}
        snap = dict(snap, input=[*snap["input"], message])
        wire = dict(wire, messages=[*wire["messages"], message])
    snap = dict(snap, candidate_pool=pool_policy(4))
    budget = plan["budget"]
    count = budget["resample_slots"] if arm == "resample" else 4
    wall_limit = min(budget["wall_seconds"], hard_limit)
    started = monotonic()
    remaining = dict(
        tokens=budget["tokens"],
        model_calls=budget["model_calls"],
        tool_calls=budget["tool_calls"],
    )
    chosen = None
    decision_index = None
    first_finished = None
    for i in range(count):
        slot = output / f"slot_{i:02}"
        slot.mkdir()
        elapsed = monotonic() - started
        if (
            remaining["tokens"] < budget["model_context_tokens"]
            or min(remaining.values()) <= 0
            or elapsed >= wall_limit
        ):
            write_json(
                slot / "slot.json",
                dict(
                    index=i,
                    reason="budget_exhausted",
                    remaining=dict(remaining),
                    elapsed_sec=elapsed,
                    wall_limit=wall_limit,
                ),
            )
            continue
        write_json(slot / "snapshot.json", snap)
        seed = budget["seeds"][i]
        write_json(
            slot / "reservation.json",
            reservation_for(plan, remaining, seed),
        )
        write_json(slot / "A/first_request.json", dict(wire, seed=seed))
        copy_scene_tree(source / "input_scene", slot / "input_scene")
        env = dict(
            env,
            SCENEEXPERT_GROUP_METER=str(slot),
            SCENEEXPERT_GROUP_OUTPUT="",
            SCENEEXPERT_ROUTING_CAPTURE_ROOT="",
        )
        if "joint_action_policy" in plan:
            from scenesmith.scene_expert.joint_decision import trial_environment
            env["SCENEEXPERT_JOINT_DECISION"] = trial_environment(root, slot, plan, arm)
        if plan.get("choice_fork") == "offered_request.v1":
            env["SCENEEXPERT_CHOICE_FORK"] = plan["choice_fork"]
        command = [
            sys.executable,
            str(root / "scripts/collect_sceneexpert_initial_pairs.py"),
            "--worker-group",
            str(slot),
            "--worker-candidate",
            "B",
        ]
        t = monotonic()
        try:
            with (slot / "worker.log").open("xb") as stream:
                rc = subprocess.run(
                    command,
                    cwd=root,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=max(1, wall_limit - (t - started)),
                ).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        facts = dict(index=i, exit_code=rc, elapsed_sec=monotonic() - t)
        # Commit the online choice before opening any independent endpoint report.
        payload_path = slot / "B/candidate_payload.json"
        if rc == 0 and payload_path.is_file():
            payload = read_json(payload_path)
            trace = payload["agent_trace"]
            calls = trace["raw_responses"]
            usage = [r.get("usage", {}).get("total_tokens") for r in calls]
            facts["model_calls"] = len(calls)
            facts["tool_calls"] = len(trace["tool_calls"])
            facts["tokens"] = (
                sum(usage)
                if usage and all(type(x) is int and x >= 0 for x in usage)
                else None
            )
            service = service_cost(slot)
            facts["http_bodies_sha256"] = hashlib.sha256(
                (slot / "http_bodies.json").read_bytes()
            ).hexdigest()
            facts["service_sec"] = service["service_sec"] if service else None
            if not service or any(facts[k] != service[k] for k in remaining):
                raise ValueError("slot service and SDK accounting disagree")
            adopted = False
            if "joint_action_policy" in plan:
                from scenesmith.scene_expert.joint_decision import choice_evidence

                unit = choice_evidence(slot, trace)
                adopted = unit["adopted"]
                facts.update(
                    inner_moves=unit["inner_moves"],
                    joint_hint_delivered=unit["delivered"],
                    action_selected=unit["action_selected"],
                    decision_id=unit.get("decision_id"),
                )
                facts["tool_calls"] += unit["inner_moves"]
            if facts["tokens"] is not None:
                for key in remaining:
                    remaining[key] -= facts[key]
            else:
                remaining["tokens"] = 0
            from scenesmith.scene_expert.memory.placement_execution import (
                DesignerAudit,
                furniture_mutations,
            )

            facts["payload_sha256"] = hashlib.sha256(
                payload_path.read_bytes()
            ).hexdigest()
            actions, complete = furniture_mutations(
                DesignerAudit(str(payload_path), facts["payload_sha256"], payload)
            )
            if first_finished is None and complete and facts["tokens"] is not None and min(remaining.values()) >= 0:
                first_finished = i
            if (
                decision_index is None
                and (
                    facts.get("action_selected")
                    or ("repair_target" in plan["spec"] and actions)
                )
                and complete
                and facts["tokens"] is not None
                and min(remaining.values()) >= 0
            ):
                decision_index = i
            if (
                chosen is None
                and (actions or adopted)
                and complete
                and facts["tokens"] is not None
                and min(remaining.values()) >= 0
            ):
                chosen = i
        else:
            remaining["tokens"] = 0  # Unknown cost cannot finance further sampling.
        write_json(slot / "slot.json", facts)
    write_json(
        output / "choice.json",
        dict(
            index=chosen,
            decision_index=decision_index,
            delivery_index=decision_index if decision_index is not None else (
                chosen if chosen is not None else first_finished
            ),
            slots=count,
            selector="first_completed_with_successful_mutation_within_budget.v1",
            remaining=remaining,
            elapsed_sec=monotonic() - started,
        ),
    )


def verified_budget_stop(
    folder, receipt, index, remaining, budget, wall_limit, total_elapsed
):
    """Prove the budget prevented a dispatch using reconstructed balance and slot files."""
    elapsed = receipt.get("elapsed_sec")
    if (
        receipt.get("reason") != "budget_exhausted"
        or "exit_code" in receipt
        or receipt.get("index") != index
        or receipt.get("remaining") != remaining
        or receipt.get("wall_limit") != wall_limit
        or type(elapsed) not in (int, float)
        or not 0 <= elapsed <= total_elapsed
    ):
        return False
    exhausted = (
        remaining["tokens"] < budget["model_context_tokens"]
        or min(remaining.values()) <= 0
        or elapsed >= wall_limit
    )
    return exhausted and {v.name for v in folder.iterdir()} == {"slot.json"}


def safety_returned_grade(dest, result, raw_grade, initial, spec, returned, safety):
    """Grade the delivered layout; preserve the raw endpoint for action attribution."""
    from scenesmith.scene_expert.repair_endpoint import measure, transition
    from scenesmith.scene_expert.slow_memory.paired_scoring import validate_scoring_proof

    grade = dict(raw_grade)
    returned_sha = digest(returned) if returned is not None else None
    missing = returned is None or safety is None
    if not missing and returned_sha != result["returned_state_hash"]:
        raise ValueError("returned scene differs from its result receipt")
    if missing or returned_sha != result["raw_state_hash"]:
        evidence = dest / "returned_evaluation"
        available = not missing and (evidence / "scene").is_dir() and all(
            (evidence / name).is_file() for name in ("evaluation_proof.json", "report.json", "physics.json")
        )
        if raw_grade.get("reason") != "choice_state_mismatch" and available:
            files = result.get("returned_files")
            if tree_hashes(evidence / "scene") != files:
                raise ValueError("safety-returned asset inventory differs")
            validate_scoring_proof(evidence, dict(
                result, raw_files=files, raw_state_hash=returned_sha, evaluation_state_hash=returned_sha,
            ))
            grade = transition(initial, measure(read_json(evidence / "report.json"), returned, spec))
            grade["action_selected"] = raw_grade["action_selected"]
        else:
            grade.update(result_state_verified=False, rescued=None, harm=None, retained_quality=None,
                         reason="missing_safety_return" if missing else "unverified_returned_state")
    grade.update(endpoint="safety_returned.v1", raw_grade=raw_grade, raw_rescue=raw_grade["rescued"],
                 returned_rescue=grade["rescued"], returned_sha256=returned_sha)
    return grade


def inspect_decision(root: Path, output: Path, plan: dict) -> dict:
    """Read native slot originals, including unexecuted and failed attempts."""
    from scenesmith.scene_expert.slow_memory.paired_scoring import (
        validate_scoring_proof,
    )

    choice = read_json(output / "choice.json")
    labels, costs, protections, executed = [], [], [], []
    research_labels = []
    arm = read_json(output / "launch.json")["arm"]
    wall_limit = min(
        plan["budget"]["wall_seconds"],
        read_json(output / "allocation.json")["hard_limit_sec"],
    )
    n = plan["budget"]["resample_slots"] if arm == "resample" else 4
    if choice["slots"] != n:
        raise ValueError("candidate schedule differs from the allocated arm")
    _, original, expected_wire, observation = context(root, plan)
    bank = bound_json(root, plan["bank"], "frozen bank")["entries"]
    tools = {
        item["function"]["name"]
        for item in expected_wire["tools"]
        if item["type"] == "function"
    }
    selection = _decision_hint(
        root,
        plan,
        bank,
        arm,
        observation["case_pack"]["scene_geometry"]["objects"],
        tools,
    )
    if selection != read_json(output / "selection.json"):
        raise ValueError("online hint selection differs from frozen replay")
    if selection["text"]:
        message = {"role": "user", "content": selection["text"]}
        expected_wire = dict(
            expected_wire, messages=[*expected_wire["messages"], message]
        )
        original = dict(original, input=[*original["input"], message])
    from scenesmith.scene_expert.slow_memory.candidate_pool import pool_policy
    from scenesmith.scene_expert.memory.placement_execution import (
        DesignerAudit,
        furniture_mutations,
    )

    original = dict(original, candidate_pool=pool_policy(4))
    remaining = {k: plan["budget"][k] for k in ("tokens", "model_calls", "tool_calls")}
    actual_choice = None
    decision_index = None
    first_finished = None
    silent_grade = None
    repair_grade = None
    repair_choices = {}
    repair = "repair_target" in plan["spec"]
    if repair:
        from scenesmith.scene_expert.repair_endpoint import (
            eligible,
            measure,
            transition,
        )

        initial = measure(observation, original["state"], plan["spec"])
    accounted = True
    prefix = None
    hint_evidence = []
    for i in range(n):
        folder = output / f"slot_{i:02}"
        receipt = read_json(folder / "slot.json")
        costs.append(receipt)
        not_started = False
        label, protection = None, "unknown"
        if receipt.get("exit_code") == 0:
            dest = folder / "B"
            wire = read_json(dest / "first_request.json")
            seed = plan["budget"]["seeds"][i]
            reservation = reservation_for(plan, remaining, seed)
            if read_json(folder / "reservation.json") != reservation:
                raise ValueError(
                    "slot reservation differs from remaining native budget"
                )
            sig = digest({k: v for k, v in wire.items() if k != "seed"})
            if (
                wire != dict(expected_wire, seed=seed)
                or read_json(folder / "snapshot.json") != original
                or wire != read_json(folder / "A/first_request.json")
                or prefix not in (None, sig)
            ):
                raise ValueError("actual candidate requests differ")
            prefix = sig
            result = read_json(dest / "result.json")
            raw = read_json(dest / "raw_state.json")
            if digest(raw) != result["raw_state_hash"] or result[
                "snapshot_hash"
            ] != digest(read_json(folder / "snapshot.json")):
                raise ValueError("candidate result refers to another state or snapshot")
            payload_path = dest / "candidate_payload.json"
            payload_sha = hashlib.sha256(payload_path.read_bytes()).hexdigest()
            returned_path = dest / "returned_state.json"
            safety_path = dest / "safety.json"
            returned = read_json(returned_path) if returned_path.is_file() else None
            safety = read_json(safety_path) if safety_path.is_file() else None
            if (
                result.get("status") != "completed"
                or result.get("candidate_payload_sha256") != payload_sha
                or receipt.get("payload_sha256") != payload_sha
                or tree_hashes(dest / "raw_scene") != result["raw_files"]
                or (returned_path.is_file() and result["returned_state_hash"] != digest(returned))
                or (safety_path.is_file() and result["safety_hash"] != digest(safety))
                or (not repair and (returned is None or safety is None))
            ):
                raise ValueError("slot originals differ from the native result")
            payload = read_json(payload_path)
            trace = payload["agent_trace"]
            usage = [
                r.get("usage", {}).get("total_tokens") for r in trace["raw_responses"]
            ]
            usage_ok = bool(usage) and all(type(x) is int and x >= 0 for x in usage)
            measured = dict(
                model_calls=len(usage),
                tool_calls=len(trace["tool_calls"]),
                tokens=sum(usage) if usage_ok else None,
            )
            records = read_json(folder / "http_bodies.json")
            if (
                not records
                or records[0]["request"] != wire
                or len(records) != len(usage)
                or receipt.get("http_bodies_sha256")
                != hashlib.sha256(
                    (folder / "http_bodies.json").read_bytes()
                ).hexdigest()
            ):
                raise ValueError("slot native response inventory differs")
            service = service_cost(folder)
            if service is None or service != dict(
                measured, service_sec=receipt.get("service_sec")
            ):
                raise ValueError("missing native per-request costs")
            adopted = False
            if "joint_action_policy" in plan:
                from scenesmith.scene_expert.joint_decision import choice_evidence

                unit = choice_evidence(folder, trace)
                inner, adopted, delivered = (
                    unit["inner_moves"],
                    unit["adopted"],
                    unit["delivered"],
                )
                if ("action_selected" in receipt or repair) and (
                    receipt.get("action_selected") != unit["action_selected"]
                    or receipt.get("decision_id") != unit.get("decision_id")
                ):
                    raise ValueError("recorded action differs from the SDK selection")
                if inner != receipt.get("inner_moves") or delivered != receipt.get("joint_hint_delivered"):
                    raise ValueError("joint slot accounting differs from original tool receipts")
                hint_evidence.append(dict(slot=i, retrieved=unit.get("retrieved"),
                                          delivered=delivered, action=unit["action_selected"]))
                measured["tool_calls"] += inner
            if any(receipt.get(k) != v for k, v in measured.items()):
                raise ValueError("slot usage differs from native result")
            if plan.get("purpose") == "reviewed_train_choice" and any(
                measured[k] is None or measured[k] > reservation[k] for k in remaining
            ):
                accounted = False
            accounted &= usage_ok
            if usage_ok:
                for key, val in measured.items():
                    remaining[key] -= val
            actions, complete = furniture_mutations(
                DesignerAudit(str(payload_path), payload_sha, payload)
            )
            if (
                actual_choice is None
                and accounted
                and min(remaining.values()) >= 0
                and (actions or adopted)
                and complete
            ):
                actual_choice = i
            validate_scoring_proof(dest, result)
            report = read_json(dest / "report.json")
            if first_finished is None and accounted and complete and min(remaining.values()) >= 0:
                first_finished = i
                if repair:
                    raw_grade = dict(transition(initial, measure(report, raw, plan["spec"])), action_selected=None)
                    silent_grade = safety_returned_grade(dest, result, raw_grade, initial, plan["spec"], returned, safety)
            if (
                "joint_action_policy" in plan
                and (unit["action_selected"] or (repair and actions))
                and accounted
                and complete
                and min(remaining.values()) >= 0
            ):
                if decision_index is None:
                    decision_index = i
                if repair:
                    grade = transition(initial, measure(report, raw, plan["spec"]))
                    grade["action_selected"] = unit["action_selected"]
                    if unit["action_selected"]:
                        from scenesmith.scene_expert.joint_decision import (
                            verify_choice_states,
                        )

                        valid = verify_choice_states(
                            folder,
                            unit,
                            original["state"],
                            initial,
                            raw,
                            plan["spec"],
                            actions,
                            trace,
                        )
                        if not valid:
                            grade.update(
                                result_state_verified=False,
                                rescued=None,
                                harm=None,
                                retained_quality=None,
                                reason="choice_state_mismatch",
                            )
                    else:
                        grade["action_selected"] = "ordinary_native_tools"
                    grade = safety_returned_grade(
                        dest, result, grade, initial, plan["spec"], returned, safety
                    )
                    if unit.get("restoration"):
                        grade["initial_restoration"] = unit["restoration"]
                    repair_choices[str(i)] = grade
                    if i == decision_index:
                        repair_grade = grade
            end = endpoint(report, raw, plan["spec"])
            guards = [end["physics"], *end["protected"].values()]
            protection = (
                "fail"
                if "fail" in guards
                else "pass" if all(x == "pass" for x in guards) else "unknown"
            )
            terms = [end["target"], end["physics"], *end["protected"].values()]
            label = (
                False
                if "fail" in terms
                else True if all(x == "pass" for x in terms) else None
            )
        elif receipt.get("reason") == "budget_exhausted":
            not_started = verified_budget_stop(
                folder,
                receipt,
                i,
                remaining,
                plan["budget"],
                wall_limit,
                choice["elapsed_sec"],
            )
            if not_started:
                costs[-1] = dict(receipt, dispatch="not_started", service_sec=0)
            else:
                accounted = False
        else:
            accounted = False
            remaining["tokens"] = 0
        if not not_started:
            executed.append(i)
        # Physical results outside an established budget cannot buy a research success.
        # A failed/unreadable worker can still leave an unknown outcome.
        over_budget = receipt.get("exit_code") == 0 and min(remaining.values()) < 0
        research_labels.append(False if not_started or over_budget or receipt.get("exit_code")==124 else label)
        labels.append(label)
        protections.append(protection)
    if actual_choice != choice["index"]:
        raise ValueError("recorded online choice differs from frozen selector")
    if (repair or "decision_index" in choice) and choice.get(
        "decision_index"
    ) != decision_index:
        raise ValueError("recorded first explicit choice differs from frozen selector")
    accounted &= (
        min(remaining.values()) >= 0
        and choice["elapsed_sec"] <= plan["budget"]["wall_seconds"]
    )
    if repair and repair_grade is None:
        if accounted and actual_choice is None and silent_grade is not None:
            repair_grade = silent_grade
        else:
            repair_grade = dict(
                before=initial,
                triggered=eligible(initial),
                reason="no_verified_dispatch" if not executed else "delivery_unaccounted",
                result_state_verified=False,
                rescued=None,
                harm=None,
                retained_quality=None,
                action_selected=None,
            )
    delivery_index = decision_index if decision_index is not None else (
        actual_choice if actual_choice is not None else first_finished
    )
    if "delivery_index" in choice and choice["delivery_index"] != delivery_index:
        raise ValueError("recorded delivery slot differs from the frozen selector")
    delivery = dict(slot=delivery_index, endpoint="safety_returned.v1",
                    returned_sha256=(repair_grade or {}).get("returned_sha256"),
                    verified=bool(accounted and repair_grade and repair_grade["result_state_verified"]))
    if repair_grade and not accounted:
        repair_grade.update(
            result_state_verified=False, rescued=None, harm=None, retained_quality=None
        )
    if repair_grade is not None:
        repair_grade.update(endpoint="safety_returned.v1", returned_rescue=repair_grade["rescued"])
    return dict(
        delivery=delivery,
        repair_grade=repair_grade,
        repair_choices=repair_choices if accounted else {},
        labels=labels,
        selected_protection=(
            protections[actual_choice] if actual_choice is not None else "unknown"
        ),
        accounted=accounted,
        costs=costs,
        choice=choice,
        hint_evidence=hint_evidence,
        hint_delivered=bool(accounted and delivery_index is not None and
                            (selection["text"] or any(h["slot"] == delivery_index and h["delivered"]
                                                      for h in hint_evidence))),
        prefix_sha256=prefix,
        research_bounds=outcome_bounds(
            research_labels, actual_choice, confirmed_no_choice=actual_choice is None
        ),
        research_slot_labels=research_labels,
        planned_slots=n,
        execution_set=executed,
        bounds=(
            outcome_bounds(
                [labels[i] for i in executed],
                executed.index(actual_choice) if actual_choice is not None else None,
            )
            if executed
            else dict(
                oracle=[0, 0],
                selected=[0, 0],
                no_candidate=[1, 1],
                selection_loss=[0, 0],
            )
        ),
    )
