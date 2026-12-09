"""Reconstruct one furniture-designer choice from an allocated native decision slot."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenesmith.scene_expert.group_accounting import publish_once
from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import EXPECTED_MODEL, digest, read_json

SCHEMA = "sceneexpert.joint_choice.v1"


def reconstruct(root: Path, plan_ref: dict, arm: str, index: int) -> dict:
    """Only production plans, original model launches and fully accounted slots qualify."""
    from scenesmith.scene_expert.group_trial import inspect, output_dir
    from scenesmith.scene_expert.joint_decision import choice_evidence

    plan = bound_json(root, plan_ref, "signed source plan")
    if (
        type(index) is not int
        or index < 0
        or plan["kind"] != "decision"
        or arm not in plan["arm_order"]
        or "repair_target" not in plan["spec"]
        or plan["backbone"]["base_model_alias"] != EXPECTED_MODEL
    ):
        raise ValueError("unassigned native choice")
    task = plan["task"]
    if (
        task["split"] not in {"train", "validation", "val"}
        or task not in bound_json(root, plan["cohort"], "frozen source cohort")["tasks"]
    ):
        raise ValueError("choice outside assigned development partitions")
    run = inspect(root, plan, plan_ref["sha256"], verify_sources=True)["arms"][arm]
    decision = run.get("decision") or {}
    grade = decision.get("repair_choices", {}).get(str(index)) or {}
    if (
        run["state"] != "completed"
        or not decision.get("accounted")
        or not grade.get("result_state_verified")
        or grade["triggered"] is None
    ):
        raise ValueError("source choice lacks a measured native outcome")
    out = output_dir(root, plan, arm)
    slot = out / f"slot_{index:02}"
    payload = read_json(slot / "B/candidate_payload.json")
    unit = choice_evidence(slot, payload["agent_trace"])
    if plan.get("choice_fork") == "offered_request.v1":
        from scenesmith.scene_expert.choice_fork import verify_branch
        unit["fork_sha256"] = verify_branch(slot, unit)
    action = unit["action_selected"]
    wire = read_json(slot / "http_bodies.json")
    turns = [
        t
        for t in wire
        if any(
            c["id"] == unit["call_id"]
            for c in t["response"]["choices"][0]["message"].get("tool_calls") or []
        )
    ]
    (turn,) = turns
    message = turn["response"]["choices"][0]["message"]
    if (
        len(message["tool_calls"]) != 1
        or turn["request"].get("model") != EXPECTED_MODEL
        or turn["response"].get("model") != EXPECTED_MODEL
        or unit["reason"] not in {"protected_improvement", "keep", "native_repair"}
        or unit["reason"]
        != (action if action in {"keep", "native_repair"} else "protected_improvement")
        or unit["task"]
        != dict(
            namespace=task["namespace"],
            id=task["task_id"],
            row_sha256=task["raw_row_sha256"],
            split=task["split"],
        )
    ):
        raise ValueError("choice not attributable to one executed Qwen option")
    if action == "native_repair":
        from scenesmith.scene_expert.memory.placement_execution import (
            DesignerAudit,
            furniture_mutations,
        )

        path = slot / "B/candidate_payload.json"
        moves, complete = furniture_mutations(
            DesignerAudit(str(path), reference(root, path)["sha256"], payload)
        )
        ids = [c["id"] for c in payload["agent_trace"]["tool_calls"]]
        if (
            not complete
            or not moves
            or any(ids.index(m.call_id) <= ids.index(unit["call_id"]) for m in moves)
            or grade["before"]["state_sha256"] == grade["after"]["state_sha256"]
        ):
            raise ValueError("ordinary repair lacks a verified native mutation")
    allocation = read_json(out / "allocation.json")
    reservation = read_json(slot / "reservation.json")
    sampling_seed = reservation.pop("seed")
    preceding = wire[: wire.index(turn)]
    remaining = dict(reservation)
    for prior in preceding:
        response = prior["response"]
        remaining["model_calls"] -= 1
        remaining["tokens"] -= response["usage"]["total_tokens"]
        remaining["tool_calls"] -= len(
            response["choices"][0]["message"].get("tool_calls") or []
        )
    returned_files = ["B/returned_state.json", "B/safety.json"]
    if (slot / "B/returned_evaluation/evaluation_proof.json").exists():
        returned_files.extend("B/returned_evaluation/" + n for n in (
            "evaluation_proof.json", "physics.json", "report.json"
        ))
    originals = {
        name: reference(root, slot / name)
        for name in (
            "B/result.json",
            "B/evaluation_proof.json",
            "B/candidate_payload.json",
            "http_bodies.json",
            "B/report.json",
            "B/raw_state.json",
            *returned_files,
            "reservation.json",
        )
    }
    return dict(
        schema_version=SCHEMA,
        plan=plan_ref,
        arm=arm,
        index=index,
        task=task,
        spec=plan["spec"],
        cohort=plan["cohort"],
        allocation=reference(root, out / "allocation.json"),
        model_load=allocation["model_load"],
        originals=originals,
        unit=unit,
        grade=grade,
        completion=message,
        sampling_seed=sampling_seed,
        opportunity=dict(
            slot=reservation,
            remaining_at_choice=remaining,
            policy=unit["budget"],
            allocation=plan["budget"],
            backbone=plan["backbone"],
        ),
    )


def reviewed(root: Path, entry: dict) -> dict:
    """Verify the immutable source and an independent roster-authorized judgement."""
    from scenesmith.scene_expert.group_guard import verify_post_reader

    saved = bound_json(root, entry["window"], "choice original")
    if saved != reconstruct(root, saved["plan"], saved["arm"], saved["index"]):
        raise ValueError("source choice changed after publication")
    plan = bound_json(root, saved["plan"], "source plan")
    review = bound_json(root, entry["independent_review"], "independent choice review")
    verify_post_reader(root, plan, review)
    if (
        review.get("window") != entry["window"]
        or review.get("model_origin") != "allocated_qwen"
        or review.get("grade_sha256") != digest(saved["grade"])
        or entry["task"] != saved["task"]
        or entry["spec"] != saved["spec"]
    ):
        raise ValueError("signed choice judgement conflicts with original")
    return saved


def same_prefix(left: dict, right: dict, tokenizer=None) -> bool:
    """Allow transport-ID renaming only after checking linkage and actual training tokens."""
    from copy import deepcopy
    from scenesmith.scene_expert.choice_fork import without_seed

    a, b = without_seed(left), without_seed(right)
    if a == b:
        return True

    def linked(body):
        record = deepcopy(body)
        ids = {}
        seen = set()
        for message in record["messages"]:
            for call in message.get("tool_calls") or []:
                identity = call["id"]
                if not isinstance(identity, str) or identity in ids:
                    raise ValueError("ambiguous tool call identity")
                ids[identity] = len(ids)
                call["id"] = ids[identity]
            if message.get("role") == "tool":
                identity = message["tool_call_id"]
                if identity not in ids or identity in seen:
                    raise ValueError("unmatched tool result")
                seen.add(identity)
                message["tool_call_id"] = ids[identity]
        return record

    if tokenizer is None:
        return False
    try:
        if linked(a) != linked(b):
            return False
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    from scripts.train_sceneexpert_dpo import _normalize_tool_arguments

    def tokens(body):
        return tokenizer.apply_chat_template(
            _normalize_tool_arguments(body["messages"]), tools=body["tools"],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
    return tokens(a) == tokens(b)


def preference(a: dict, b: dict, *, tokenizer=None) -> dict | None:
    """Adjudicate two reconstructed choices; only the choice turn is a completion."""
    x, y = a["unit"], b["unit"]
    common_fork = x.get("fork_sha256") and x["fork_sha256"] == y.get("fork_sha256")
    if (
        bool(x.get("fork_sha256") or y.get("fork_sha256")) and not common_fork
        or (common_fork and any(q["grade"].get("endpoint") != "safety_returned.v1"
                                or not q["grade"].get("returned_sha256") for q in (a, b)))
        or x["action_selected"] is None
        or y["action_selected"] is None
        or a["task"] != b["task"]
        or a["cohort"] != b["cohort"]
        or a["spec"] != b["spec"]
        or a["opportunity"] != b["opportunity"]
        or x["action_selected"] == y["action_selected"]
        or not same_prefix(x["request"], y["request"], tokenizer)
        or any(x[k] != y[k] for k in ("menu", "budget"))
        or (not common_fork and any(x[k] != y[k] for k in ("before", "report_before")))
        or any(
            not q["grade"]["result_state_verified"]
            or q["grade"]["before"]["guard"] != "pass"
            or q["grade"]["before"]["target"] not in {"pass", "fail"}
            for q in (a, b)
        )
    ):
        return None
    if a["task"].get("namespace") == "scenersi_prospective_source_v1":
        if (not common_fork or a["sampling_seed"] == b["sampling_seed"]
                or any(q["grade"].get("harm") is not False
                       or q["grade"].get("after", {}).get("guard") != "pass"
                       or q["grade"]["returned_sha256"] != q["grade"]["after"].get("state_sha256")
                       for q in (a, b))):
            return None
    labels = [q["grade"]["retained_quality"] for q in (a, b)]
    if any(type(v) is not bool for v in labels) or labels[0] == labels[1]:
        return None
    chosen, rejected = (a, b) if labels[0] else (b, a)
    return dict(
        endpoint="safety_returned.v1",
        prompt=chosen["unit"]["request"]["messages"],
        tools=chosen["unit"]["request"]["tools"],
        chosen=[chosen["completion"]],
        rejected=[rejected["completion"]],
        family=a["task"]["family"],
        split=a["task"]["split"],
        chosen_source=digest(chosen),
        rejected_source=digest(rejected),
    )


def main() -> None:
    """Seal a choice or export a reviewed pair for the existing dataset admission process."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    source = sub.add_parser("seal")
    source.add_argument("plan", type=Path)
    source.add_argument("arm")
    source.add_argument("slot", type=int)
    pair = sub.add_parser("pair")
    pair.add_argument(
        "entries",
        type=Path,
        help="JSON list of two independently reviewed source entries",
    )
    pair.add_argument("--tokenizer", type=Path, help="Local allocated Qwen tokenizer for transport-ID equivalence")
    for p in (pair, source):
        p.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if args.mode == "seal":
        value = reconstruct(
            root, reference(root, args.plan.resolve()), args.arm, args.slot
        )
    else:
        entries = read_json(args.entries)
        a, b = (reviewed(root, e) for e in entries)
        tokenizer = None
        if args.tokenizer:
            import yaml
            from scripts.train_sceneexpert_dpo import _load_processor
            cfg = yaml.safe_load((root / "configurations/slow_memory/qwen_dpo_qlora.yaml").read_text())
            target = Path(cfg["model"]["name_or_path"]).resolve()
            if args.tokenizer.resolve() != target:
                raise ValueError("transport equivalence requires the configured training processor")
            processor = _load_processor(cfg, str(target))
            tokenizer = getattr(processor, "tokenizer", processor)
        row = preference(a, b, tokenizer=tokenizer)
        value = dict(
            schema_version="sceneexpert.reviewed_choice_preferences.v1",
            sources=entries,
            pairs=[row] if row is not None else [],
        )
    publish_once(args.output, value)


if __name__ == "__main__":
    main()
