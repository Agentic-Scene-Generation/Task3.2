"""Conservative same-obligation check on an already ordered native preference."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

PARETO_POLICY = "native_pareto_v1"
OBLIGATION_AUDIT_SCHEMA = "sceneexpert.native_obligation_audit.v1"


def obligation_audit(report: dict[str, Any]) -> tuple[dict[str, int], str]:
    """Replay the native execution aggregation over saved, bound witnesses."""
    case = report.get("case_pack") or {}
    contract = case.get("intent_contract") or {}
    if report.get("stage") != "furniture":
        return {}, "pareto_wrong_native_stage"
    constraints = [
        row
        for row in contract.get("constraints") or []
        if row.get("stage") in {"floor_plan", "furniture"}
        and row.get("source") == "explicit_prompt"
        and row.get("strength", "hard") == "hard"
    ]
    identifiers = {row.get("constraint_id"): row for row in constraints}
    if (
        not identifiers
        or len(identifiers) != len(constraints)
        or not all(isinstance(key, str) and key for key in identifiers)
    ):
        return {}, "pareto_comparable_obligations_unavailable"

    execution = {}
    for row in contract.get("execution") or []:
        key = row.get("constraint_id")
        if key in identifiers:
            if key in execution or row.get("state") not in {"passed", "failed"}:
                return {}, "pareto_native_execution_unresolved"
            execution[key] = row
    if execution.keys() != identifiers.keys():
        return {}, "pareto_native_execution_unresolved"

    original = []
    core_by_id = {key: [] for key in identifiers}
    seen_checks = set()
    for row in report.get("results") or []:
        intent = (row.get("evidence") or {}).get("intent_constraint") or {}
        key = intent.get("constraint_id")
        check_id = row.get("check_id")
        if not isinstance(check_id, str) or not check_id or check_id in seen_checks:
            return {}, "pareto_native_witness_identity_missing"
        seen_checks.add(check_id)
        if check_id.startswith("intent_execution__"):
            continue  # Generated summary rows are not independent witnesses.
        original.append(row)
        if key not in identifiers:
            continue
        if intent != identifiers[key]:
            return {}, "pareto_native_witness_identity_conflicts"
        if row.get("scoring_tier") != "core":
            continue
        if row.get("label") not in {"pass", "fail"}:
            return {}, "pareto_native_witness_unknown"
        core_by_id[key].append(row)

    for key, rows in core_by_id.items():
        if not rows:
            return {}, "pareto_native_witness_missing"
        constraint = identifiers[key]
        if constraint.get("relation") == "required_count":
            # The count extension emits a single check on an inventory cohort.
            if len(rows) != 1 or (rows[0]["label"] == "pass") != (
                execution[key]["state"] == "passed"
            ):
                return {}, "pareto_native_execution_conflicts"
            detail = rows[0].get("diagnostics") or {}
            declared = (constraint.get("subjects") or {}).get("count")
            observed = detail.get("observed_count")
            observed_ids = detail.get("observed_ids")
            if (
                type(declared) is not int
                or declared < 1
                or detail.get("required_count") != declared
                or type(observed) is not int
                or observed < 0
                or not isinstance(observed_ids, list)
                or not all(isinstance(item, str) and item for item in observed_ids)
                or len(set(observed_ids)) != observed
                or len(observed_ids) != observed
            ):
                return {}, "pareto_native_witness_missing"
            exact = (constraint.get("subjects") or {}).get("quantifier") == "exactly"
            pass_count = observed == declared if exact else observed >= declared
            if pass_count != (rows[0]["label"] == "pass"):
                return {}, "pareto_native_execution_conflicts"
        elif any(
            not row.get("primary_object")
            or constraint.get("targets")
            and not row.get("related_objects")
            for row in rows
        ):
            return {}, "pareto_native_witness_missing"

    try:
        from scenesmith.scenebenchmark_critic.intent_contract import (
            apply_contract_execution_states,
        )
    except ModuleNotFoundError:
        return {}, "pareto_native_reducer_unavailable"

    replay = deepcopy(case)
    replay["stage"] = case.get("stage") or "furniture"
    apply_contract_execution_states(replay, deepcopy(original))
    recomputed = {
        row["constraint_id"]: row for row in replay["intent_contract"]["execution"]
    }
    fields = ("state", "subject_ids", "target_ids", "dependency_constraint_ids")
    if any(
        name not in row or row[name] != recomputed.get(key, {}).get(name)
        for key, row in execution.items()
        for name in fields
    ):
        return {}, "pareto_native_execution_conflicts"
    return {
        hashlib.sha256(
            json.dumps(identifiers[key], sort_keys=True, ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest(): int(execution[key]["state"] == "passed")
        for key in sorted(identifiers)
    }, ""


def obligation_outcomes(report: dict[str, Any]) -> dict[str, int]:
    """Return typed outcomes only after the original evidence agrees."""
    return obligation_audit(report)[0]


def native_pareto_reason(chosen: Any, rejected: Any) -> str:
    """Return the first reason to abstain, preserving the original direction."""
    cause = all(
        row.outcome.execution_complete is True
        and row.outcome.tool_call_valid is True
        and row.outcome.causal_link_verified is True
        and row.evidence.authoritative is True
        for row in (chosen, rejected)
    )
    if not cause:
        return "pareto_execution_or_link_unverified"
    for row in (chosen, rejected):
        if (
            row.evidence.details.get("native_obligation_audit_schema")
            != OBLIGATION_AUDIT_SCHEMA
        ):
            return "pareto_native_obligation_reaudit_required"
        reason = row.evidence.details.get("native_obligation_abstention")
        if isinstance(reason, str) and reason:
            return reason
    a, b = (
        row.evidence.details.get("native_obligation_outcomes")
        for row in (chosen, rejected)
    )
    if (
        not isinstance(a, dict)
        or not isinstance(b, dict)
        or not a
        or a.keys() != b.keys()
        or any(
            type(v) is not int or v not in (0, 1) for v in [*a.values(), *b.values()]
        )
    ):
        return "pareto_comparable_obligations_unavailable"
    from scenesmith.scene_expert.slow_memory.relative import relative_order

    if not relative_order(chosen, rejected, 1e-9):
        return "pareto_native_quality_or_physics_regression"
    if any(a[key] < b[key] for key in a):
        return "pareto_obligation_regression"
    if all(a[key] == b[key] for key in a):
        return "pareto_no_strict_obligation_gain"
    return ""
