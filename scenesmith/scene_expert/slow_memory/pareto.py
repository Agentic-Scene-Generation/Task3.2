"""Conservative same-obligation check on an already ordered native preference."""

from __future__ import annotations

import hashlib
import json
from typing import Any

PARETO_POLICY = "native_pareto_v1"


def obligation_outcomes(report: dict[str, Any]) -> dict[str, int]:
    """Read comparable explicit constraints only when every core result is known."""
    case = report.get("case_pack") or {}
    contract = case.get("intent_contract") or {}
    if report.get("stage") != "furniture":
        return {}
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
        return {}
    outcomes: dict[str, int] = {}
    core_evidence: set[str] = set()
    for row in report.get("results") or []:
        key = ((row.get("evidence") or {}).get("intent_constraint") or {}).get(
            "constraint_id"
        )
        if key not in identifiers or row.get("scoring_tier") != "core":
            continue
        if row.get("label") not in {"pass", "fail"} or str(
            row.get("check_id") or ""
        ).startswith("intent_execution__"):
            return {}
        core_evidence.add(key)
    if core_evidence != set(identifiers):
        return {}
    for row in contract.get("execution") or []:
        key = row.get("constraint_id")
        if key not in identifiers:
            continue
        if key in outcomes or row.get("state") not in {"passed", "failed"}:
            return {}
        outcomes[key] = int(row["state"] == "passed")
    if outcomes.keys() != identifiers.keys():
        return {}
    return {
        hashlib.sha256(
            json.dumps(identifiers[key], sort_keys=True, ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest(): outcomes[key]
        for key in sorted(identifiers)
    }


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
