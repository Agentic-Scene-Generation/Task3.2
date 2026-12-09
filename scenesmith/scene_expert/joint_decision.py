"""Optional model-facing furniture decision, bound to a single assigned room and budget."""

import hashlib
import json
import os
from pathlib import Path
from time import monotonic

from scenesmith.scene_expert.group_accounting import publish_once
from scenesmith.scene_expert.joint_memory import retrieve
from scenesmith.scene_expert.joint_repair import Abstain, propose, transact
from scenesmith.scene_expert.slow_memory.paired import digest
from scenesmith.scene_expert.slow_memory.paired_runtime import json_value
from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

SOURCES = {
    "scenesmith/scene_expert/" + n
    for n in (
        "joint_decision.py",
        "joint_repair.py",
        "joint_memory.py",
        "repair_endpoint.py",
        "joint_experience.py",
        "choice_fork.py",
        "slow_memory/paired_restoration.py",
        "slow_memory/decision_pair.py",
        "research_endpoint.py",
        "reviewed_obligations.json",
        "slow_memory/pareto.py",
        "slow_memory/paired_scoring.py",
    )
} | {"scenesmith/furniture_agents/tools/furniture_tools.py", "scripts/train_sceneexpert_dpo.py"}


def trial_environment(root, output, plan, arm):
    task = plan["task"]
    policy = plan["joint_action_policy"]
    mode = {
        "capture": "off",
        "native": "off",
        "joint_off": "off",
        "resample": "off",
        "verified": "verified",
        "generic": "generic",
        "erased": "erased",
    }[arm]
    recall = dict(policy["recall"], arm=mode)
    return decision_environment(
        root,
        output,
        digest(plan),
        dict(
            policy,
            recall=recall,
            group_action_enabled=arm != "native",
            protected_checks=plan["spec"]["protected_checks"],
            **(
                {"repair_spec": plan["spec"]} if "repair_target" in plan["spec"] else {}
            ),
        ),
        {
            hashlib.sha256(task["prompt"].encode()).hexdigest(): dict(
                namespace=task["namespace"],
                id=task["task_id"],
                row_sha256=task["raw_row_sha256"],
                split=task["split"],
            )
        },
    )


def choice_evidence(folder: Path, trace: dict) -> dict:
    """Bind actual inner moves and recall exposure to an SDK choice and its reply."""
    from scenesmith.scene_expert.slow_memory.paired import read_json

    receipts = list((folder / "joint_decisions").glob("*/offer.json"))
    called = {c["function"]["name"] for c in trace["tool_calls"]}
    if not receipts:
        if called.intersection({"inspect_joint_repair", "choose_joint_repair"}):
            raise ValueError("joint tool invocation has no original offer receipt")
        return dict(inner_moves=0, adopted=False, delivered=False, action_selected=None)
    if len(receipts) != 1:
        raise ValueError("multiple joint decisions in one slot")
    offer = read_json(receipts[0])
    directory = receipts[0].parent
    calls = trace["tool_calls"]
    replies = trace["tool_results"]

    wire = read_json(folder / "http_bodies.json")

    def verify_call(row, tool, args, result):
        matched = [c["function"] for c in calls if c.get("id") == row["call_id"]]
        outputs = [
            r["output"] for r in replies if r.get("tool_call_id") == row["call_id"]
        ]
        sdk_args = matched[0].get("arguments") if len(matched) == 1 else None
        if isinstance(sdk_args, str):
            sdk_args = json.loads(sdk_args)
        if (
            len(matched) != 1
            or matched[0]["name"] != tool
            or not isinstance(sdk_args, dict)
            or sdk_args != args
            or len(outputs) != 1
            or json.loads(outputs[0]) != result
        ):
            raise ValueError("joint decision differs from the native SDK call or reply")
        turns = [
            (turn, candidate["function"])
            for turn in wire
            for candidate in (
                turn["response"]["choices"][0]["message"].get("tool_calls") or []
            )
            if candidate.get("id") == row["call_id"]
        ]
        if (
            len(turns) != 1
            or turns[0][1]["name"] != tool
            or json.loads(turns[0][1]["arguments"]) != args
        ):
            raise ValueError("joint decision lacks its original model response")
        return turns[0][0]["request"]

    verify_call(offer, "inspect_joint_repair", {}, offer["offer"])

    def received(request):
        return any(
            m.get("role") == "tool"
            and m.get("tool_call_id") == offer["call_id"]
            and json.loads(m["content"]) == offer["offer"]
            for m in request["messages"]
        )

    if not (directory / "choice.json").exists():
        if "choose_joint_repair" in called:
            raise ValueError("joint choice invocation has no original choice receipt")
        return dict(
            inner_moves=0,
            adopted=False,
            action_selected=None,
            retrieved=offer["memory"].get("selected"),
            delivered=bool(
                offer["memory"]["text"] and any(received(t["request"]) for t in wire)
            ),
        )
    choice = read_json(directory / "choice.json")
    outcome = read_json(directory / "outcome.json")
    action = choice["action"]
    identity = offer["offer"]["decision_id"]
    if (
        outcome["decision_id"] != identity
        or choice["decision_id"] != identity
        or choice["arguments"] != dict(decision_id=identity, action=action)
        or choice["call_id"] == offer["call_id"]
        or action not in offer["offer"]["options"]
        or outcome["selected_action"] != action
    ):
        raise ValueError("joint choice is outside its immutable offer")
    count = len(outcome["calls"])
    if action in {"keep", "native_repair"} and count:
        raise ValueError("native option contains executor child calls")
    if outcome["reason"] == "protected_improvement":
        proposal = outcome["proposal"]
        if (
            proposal["operation"] != action
            or not count
            or [c["arguments"]["object_id"] for c in outcome["calls"]]
            != proposal["members"]
            or any(c["result"].get("success") is not True for c in outcome["calls"])
            or outcome["candidate_sha256"]
            != outcome["online_validation"]["proof"]["raw_state_sha256"]
        ):
            raise ValueError("compound choice differs from its native execution")
    request = verify_call(
        choice,
        "choose_joint_repair",
        dict(decision_id=identity, action=action),
        dict(decision_id=identity, outcome=outcome["reason"], tool_calls=count),
    )
    if not received(request):
        raise ValueError("choosing request did not receive the original offer")
    return dict(
        inner_moves=count,
        adopted=outcome["reason"] == "protected_improvement",
        retrieved=offer["memory"].get("selected"),
        delivered=bool(offer["memory"]["text"]),
        action_selected=action,
        reason=outcome["reason"],
        decision_id=identity,
        call_id=choice["call_id"],
        menu=offer["offer"],
        task=offer["task"],
        request=request,
        budget=offer["budget"],
        before=offer["prestate_sha256"],
        report_before=offer["visible_report_sha256"],
        after=outcome["resulting_state_sha256"],
        calls=outcome["calls"],
    )


def slot_action(folder: Path, trace: dict) -> tuple[int, bool, bool]:
    """Summarize the verified SDK unit using the historical accounting interface."""
    row = choice_evidence(folder, trace)
    return row["inner_moves"], row["adopted"], row["delivered"]


def verify_choice_states(folder, unit, expected, initial, final, spec, actions, trace):
    """Bind the returned option and subsequent native actions to independently scored states."""
    from scenesmith.scene_expert.repair_endpoint import measure
    from scenesmith.scene_expert.slow_memory.paired import read_json
    from scenesmith.scene_expert.slow_memory.paired_restoration import (
        compare_executable_state, equivalent_restored_state,
    )

    (directory,) = (folder / "joint_decisions").glob("*/offer.json")
    directory = directory.parent
    before = read_json(directory / "observed_state.json")
    report = read_json(directory / "observed_report.json")
    selected = read_json(directory / "selected_state.json")
    if (digest(before), digest(report), digest(selected)) != (
        unit["before"],
        unit["report_before"],
        unit["after"],
    ):
        raise ValueError("choice state originals differ from their receipts")
    observed = measure(report, before, spec)
    if any(
        observed[k] != initial[k] for k in ("target", "guard", "subject", "witness")
    ):
        return False
    try:
        if (folder / "snapshot.json").is_file():
            unit["restoration"] = compare_executable_state(
                expected, before, read_json(folder / "snapshot.json"), folder / "input_scene", folder / "B/scene"
            )
        else:
            equivalent_restored_state(expected, before)
        option = unit["action_selected"]
        if option == "native_repair" and actions:
            ids = [c["id"] for c in trace["tool_calls"]]
            return all(
                ids.index(a.call_id) > ids.index(unit["call_id"]) for a in actions
            )
        if actions:
            return False
        if option == "keep":
            equivalent_restored_state(before, selected)
        equivalent_restored_state(selected, final)
    except ValueError:
        return False
    return True


def decision_environment(root, output, plan_sha, policy, tasks):
    """Build the identical opportunity set for both weight arms."""
    if (
        type(policy.get("tool_calls")) is not int
        or policy["tool_calls"] < 1
        or type(policy.get("seconds")) is not int
        or policy["seconds"] < 1
        or policy["recall"]["arm"] not in {"off", "verified", "erased", "generic"}
    ):
        raise ValueError("invalid joint decision budget or recall arm")
    return json.dumps(
        dict(
            root=str(root),
            output=str(output),
            plan_sha=plan_sha,
            policy=policy,
            tasks=tasks,
        ),
        allow_nan=False,
    )


def designer_tools(owner, *, repair_capture=False):
    """Add an inspect/choose protocol to the regular furniture SDK tool registry."""
    configuration = os.environ.get("SCENEEXPERT_JOINT_DECISION")
    if not configuration or (os.getenv("SCENEEXPERT_POST_INITIAL_CAPTURE") and not repair_capture):
        return {}
    from agents import function_tool
    from agents.tool_context import ToolContext

    settings = json.loads(configuration)
    root = Path(settings["root"])
    policy = settings["policy"]
    pending = None

    @function_tool
    def inspect_joint_repair(ctx: ToolContext) -> str:
        """Inspect the current room once before choosing a protected furniture repair."""
        nonlocal pending
        if pending is not None:
            return json.dumps(pending["offer"])
        start = monotonic()
        scene = owner.scene
        prompt = (
            getattr(scene, "scene_expert_original_description", None)
            or scene.text_description
        )
        task = settings["tasks"].get(hashlib.sha256(prompt.encode()).hexdigest())
        if task is None:
            raise ValueError("furniture decision outside assigned original prompt")
        state = json_value(scene.to_state_dict())
        before, proof = score_raw_candidate(scene, owner.cfg)
        legal = ["keep", "native_repair"]
        measured = None
        if "repair_spec" in policy:
            from scenesmith.scene_expert.repair_endpoint import measure

            measured = dict(
                measure(before, state, policy["repair_spec"]),
                contract=policy["repair_spec"]["repair_target"],
            )
        reason = "native_control"
        if policy.get("group_action_enabled", True):
            try:
                proposal = propose(before, state)
                if measured:
                    if (measured["target"], measured["guard"], measured["witness"]) != (
                        "fail",
                        "pass",
                        proposal["target"],
                    ):
                        raise Abstain("frozen_target_or_guard_inapplicable")
                legal.append(proposal["operation"])
                reason = "applicable"
            except Abstain as exc:
                reason = str(exc)
        memory = (
            retrieve(root, policy["recall"], task, legal, measured=measured)
            if measured
            else retrieve(root, policy["recall"], task, legal)
        )
        decision = digest(
            [settings["plan_sha"], task, digest(state), digest(before), policy]
        )
        if os.getenv("SCENEEXPERT_CHOICE_FORK"):
            from scenesmith.scene_expert.choice_fork import offered_identity
            decision = offered_identity(Path(settings["output"]), state, decision)
        offer = dict(
            decision_id=decision,
            options=memory["order"],
            hint=memory["text"],
            applicability=reason,
        )
        folder = Path(settings["output"]) / "joint_decisions" / str(task["id"])
        folder.mkdir(parents=True, exist_ok=False)
        if measured is not None:
            publish_once(folder / "observed_state.json", state)
            publish_once(folder / "observed_report.json", before)
        publish_once(
            folder / "offer.json",
            dict(
                offer=offer,
                task=task,
                memory=memory,
                prestate_sha256=digest(state),
                visible_report_sha256=digest(before),
                proof=proof,
                call_id=ctx.tool_call_id,
                budget=policy,
            ),
        )
        pending = dict(
            offer=offer, state=state, before=before, folder=folder, start=start
        )
        return json.dumps(offer)

    @function_tool
    def choose_joint_repair(ctx: ToolContext, decision_id: str, action: str) -> str:
        """Choose keep, continue using ordinary furniture tools, or execute the offered group action."""
        if (
            not pending
            or decision_id != pending["offer"]["decision_id"]
            or action not in pending["offer"]["options"]
        ):
            raise ValueError("choice differs from the visible furniture options")
        folder = pending["folder"]
        # Exclusive claim precedes mutation, including on concurrent/retried SDK calls.
        with (folder / "choice.json").open("x", encoding="utf-8") as f:
            json.dump(
                dict(
                    decision_id=decision_id,
                    action=action,
                    call_id=ctx.tool_call_id,
                    arguments=json.loads(ctx.tool_arguments),
                ),
                f,
            )
        base = pending["state"]
        scene = owner.scene
        deadline = pending["start"] + policy["seconds"]
        if digest(json_value(scene.to_state_dict())) != digest(base):
            receipt = dict(reason="stale_decision", calls=[])
        elif monotonic() >= deadline:
            receipt = dict(reason="deadline", calls=[])
        elif action in {"keep", "native_repair"}:
            receipt = dict(reason=action, calls=[])
        else:
            capacity = policy["tool_calls"]
            meter = os.environ.get("SCENEEXPERT_GROUP_METER")
            if meter:
                from scenesmith.scene_expert.group_meter import service_cost
                from scenesmith.scene_expert.slow_memory.paired import read_json

                slot = Path(meter)
                capacity = min(
                    capacity,
                    read_json(slot / "reservation.json")["tool_calls"]
                    - service_cost(slot)["tool_calls"],
                )
            candidate, receipt = transact(
                scene,
                owner.cfg,
                pending["before"],
                max_calls=capacity,
                deadline=deadline,
                protected_checks=policy.get("protected_checks", ()),
                repair_spec=policy.get("repair_spec"),
            )
            if candidate is not None:
                from scenesmith.scene_expert.slow_memory.paired_restoration import (
                    equivalent_restored_state,
                )

                try:
                    scene.restore_from_state_dict(candidate)
                    equivalent_restored_state(
                        candidate, json_value(scene.to_state_dict())
                    )
                except Exception:
                    scene.restore_from_state_dict(base)
                    raise
        receipt.update(
            decision_id=decision_id,
            selected_action=action,
            decision_elapsed_seconds=monotonic() - pending["start"],
            resulting_state_sha256=digest(json_value(scene.to_state_dict())),
        )
        receipt["action_origin"] = (
            "harness_executor"
            if action not in {"keep", "native_repair"}
            else "designer_option"
        )
        publish_once(folder / "outcome.json", receipt)
        if "repair_spec" in policy:
            publish_once(
                folder / "selected_state.json", json_value(scene.to_state_dict())
            )
        return json.dumps(
            dict(
                decision_id=decision_id,
                outcome=receipt["reason"],
                tool_calls=len(receipt["calls"]),
            )
        )

    return {t.name: t for t in (inspect_joint_repair, choose_joint_repair)}
