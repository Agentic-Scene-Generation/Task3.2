"""Close the development opportunity gate over a frozen four-family batch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.bank_admission import (
    canonical_budget,
    certified_plan_bytes,
)
from scenesmith.scene_expert.decision_replay import replay_decision
from scenesmith.scene_expert.memory.state import state_hash
from scenesmith.scene_expert.replay_provenance import bound_file, bound_json


def replay_development_batch(
    root: Path, manifest: Path, review: Path | None = None
) -> dict:
    """Measure potential actions, retaining the roster and independent-review gaps."""
    from scenesmith.scene_expert.policy_pair import _assigned_cases, _safe_id

    data = manifest.read_bytes()
    batch = json.loads(data)
    digest = hashlib.sha256(data).hexdigest()
    if batch.get("schema_version") != "sceneexpert.development_decision_batch.v1":
        raise ValueError("unsupported development replay batch")
    plan = bound_json(root, batch["cohort_plan"], "development cohort plan")
    cohort = bound_json(root, plan["cohort_manifest"], "development cohort")
    if (
        plan.get("dataset_namespace") != "sceneeval500"
        or cohort.get("phase") != "development"
    ):
        raise ValueError("batch replay requires a frozen official development cohort")
    _, assigned = _assigned_cases(plan, root)
    receipt = certified_plan_bytes(root, plan, assigned)
    admission = json.loads(receipt)
    approved = admission["records"]
    contract = admission["selection_contract"]
    assignments = {case["id"]: case for case in plan["cases"]}
    cohort_by_id = {case["id"]: case for case in cohort["cases"]}
    targets = batch["targets"]
    if (
        len(assigned) != 4
        or len(targets) != 4
        or {row["case_id"] for row in targets} != assigned.keys()
    ):
        raise ValueError("batch must list each of the four independent families once")

    review_rows = {}
    if review is not None:
        adjudication = json.loads(review.read_bytes())
        if (
            adjudication.get("schema_version")
            != "sceneexpert.development_action_review.v1"
            or adjudication.get("batch_sha256") != digest
            or adjudication.get("independent") is not True
            or not isinstance(adjudication.get("reviewer"), str)
            or not adjudication["reviewer"].strip()
        ):
            raise ValueError("independent action review is not bound to this batch")
        review_rows = {row["case_id"]: row for row in adjudication["cases"]}
        if (
            len(adjudication["cases"]) != len(review_rows)
            or review_rows.keys() - assigned.keys()
        ):
            raise ValueError("independent action review repeats or adds a case")

    seen = {key: set() for key in ("row", "prompt", "run", "decision", "inputs")}
    bank = None
    rows = {}
    for row in targets:
        case_id = row["case_id"]
        case = assignments[case_id]
        native = bound_json(root, row["decision_original"], "decision-time original")
        prompt = assigned[case_id].prompt
        prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
        checkpoint = row["checkpoint"]
        bound_file(root, checkpoint, "decision-time checkpoint")
        replay_file = bound_file(root, row["replay"], "frozen decision")
        frozen = json.loads(replay_file.read_bytes())
        for field in ("source_roster", "source_authorization"):
            if frozen[field]["sha256"] != plan[field]["sha256"]:
                raise ValueError(f"{case_id}: {field} differs from the frozen cohort plan")
            bound_file(root, frozen[field], field)
        if frozen.get("memory_sha256") != plan["memory_sha256"]:
            raise ValueError(f"{case_id}: memory_sha256 differs from the frozen cohort plan")
        if (
            frozen.get("cohort_manifest") != plan["cohort_manifest"]
            or canonical_budget(frozen["budget"]) != contract["budget"]
        ):
            raise ValueError(
                f"{case_id}: replay cohort or budget differs from the frozen selection contract"
            )
        target = {
            "namespace": "sceneeval500",
            "split": "development",
            "case_id": case_id,
            "family": case["family"],
            "raw_row_sha256": case["raw_row_sha256"],
            "prompt_sha256": prompt_sha,
            "exposures": cohort_by_id[case_id]["exposures"],
            "run_uid": native["run_uid"],
            "decision_id": native["decision_id"],
            "stage": native["stage"],
            "checkpoint_sha256": checkpoint["sha256"],
            "decision_original_sha256": row["decision_original"]["sha256"],
        }
        refs = {
            key: frozen[key]["sha256"]
            for key in ("task_spec", "observation", "relation_context", "recall")
        }
        if (
            native.get("schema_version") != "sceneexpert.decision_time_inputs.v1"
            or native.get("prompt") != prompt
            or native.get("inputs") != refs
            or any(
                native.get(key) != target[key]
                for key in (
                    "namespace",
                    "split",
                    "case_id",
                    "family",
                    "raw_row_sha256",
                    "checkpoint_sha256",
                )
            )
            or not _safe_id(native["run_uid"])
            or not _safe_id(native["decision_id"])
            or native["stage"] != "furniture"
        ):
            raise ValueError(
                f"{case_id}: frozen decision original conflicts with assigned target"
            )
        identifiers = {
            "row": case["raw_row_sha256"],
            "prompt": state_hash(" ".join(prompt.casefold().split())),
            "run": native["run_uid"],
            "decision": native["decision_id"],
            "inputs": (
                checkpoint["sha256"],
                refs["task_spec"],
                refs["relation_context"],
                refs["observation"],
            ),
        }
        for kind, identity in identifiers.items():
            if identity in seen[kind]:
                raise ValueError(
                    f"{case_id}: duplicated {kind} across development families"
                )
            seen[kind].add(identity)
        fixed_controls = (
            frozen["memory_sha256"],
            contract["budget"],
            frozen["source_authorization"]["sha256"],
            frozen["random_seed"],
            frozen["random_draws"],
            frozen["match_tolerance_chars"],
        )
        if bank is not None and bank != fixed_controls:
            raise ValueError(
                "development families must share one frozen bank and policy budget"
            )
        bank = fixed_controls
        result = replay_decision(
            root, replay_file, target=target, certified_records=approved
        )
        if result["manifest_sha256"] != row["replay"]["sha256"]:
            raise ValueError(f"{case_id}: replay manifest changed during verification")
        assessed = review_rows.get(case_id)
        if assessed and assessed.get("replay_sha256") != state_hash(result):
            raise ValueError(f"{case_id}: action verdict belongs to another replay")
        rows[case_id] = {
            "target": target,
            "replay": result,
            "comparisons": _opportunities(root, case_id, result, assessed),
        }

    comparisons = {}
    for contrast in ("C>B", "C>B_prime"):
        outcomes = [row["comparisons"][contrast] for row in rows.values()]
        unknown = sum(outcome["qualifies"] is None for outcome in outcomes)
        wins = sum(outcome["qualifies"] is True for outcome in outcomes)
        invalid = sum(outcome["incorrect"] for outcome in outcomes)
        comparisons[contrast] = {
            "assigned": 4,
            "confirmed_increases": wins,
            "undecidable": unknown,
            "incorrect_added_bindings": invalid,
            "opportunity_gate_met": review is not None
            and unknown == 0
            and invalid == 0
            and wins >= 2,
        }
    return {
        "batch_sha256": digest,
        "selection_contract": contract,
        "bank_admission_sha256": hashlib.sha256(receipt).hexdigest(),
        "cases": rows,
        "comparisons": comparisons,
    }


def _opportunities(
    root: Path, case_id: str, replay: dict, assessed: dict | None
) -> dict:
    result = {}
    arms = replay["arms"]
    exact = arms["coverage_exact"]
    for name, baseline in (("C>B", "priority"), ("C>B_prime", "coverage_greedy")):
        added = sorted(set(exact["covered"]) - set(arms[baseline]["covered"]))
        candidates = {
            state_hash([row["key"], row["content_hash"], cert]): cert
            for row in exact["records"]
            for cert in row["certificates"]
            if cert["obligation_id"] in added
        }
        votes = (assessed or {}).get("comparisons", {}).get(name, [])
        seen = set()
        wrong = 0
        resolved = set()
        for vote in votes:
            identity = vote["certificate_sha256"]
            if identity not in candidates or identity in seen:
                raise ValueError(
                    f"{case_id}: review does not match an added certificate"
                )
            seen.add(identity)
            if vote.get("correct") is None:
                continue
            if type(vote["correct"]) is not bool:
                raise ValueError(f"{case_id}: invalid action verdict")
            bound_file(root, vote["evidence"], "action verdict evidence")
            resolved.add(identity)
            wrong += vote["correct"] is False
        complete = (
            not replay["coverage"]["pool_exceeds_bound"]
            and resolved == candidates.keys()
        )
        result[name] = {
            "added": added,
            "certificates": candidates,
            "incorrect": wrong,
            "qualifies": (
                bool(
                    added
                    and not wrong
                    and exact["objective"] > arms[baseline]["objective"]
                )
                if complete
                else None
            ),
        }
    return result
