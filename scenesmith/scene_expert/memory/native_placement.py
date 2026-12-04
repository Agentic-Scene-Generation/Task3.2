"""Join explicit furniture obligations to their native instance verdicts."""

from collections import Counter

from scenesmith.scene_expert.memory.evidence import (
    constraint_observation,
    native_check_identity,
    selected_pair,
)
from scenesmith.scene_expert.memory.placement import _pair_check_index


def _relation_key(constraint: dict, subject: str, anchor: str) -> tuple:
    relation = constraint["relation"]
    if relation in {"near", "next_to"}:
        return ("near", *sorted((subject, anchor)))
    return relation, subject, anchor


def native_projection(report: dict) -> tuple:
    """Reconstruct from the entire original report, including contrary core results."""
    case = report.get("case_pack") or {}
    constraints = (case.get("intent_contract") or {}).get("constraints") or []
    counts = Counter(row.get("constraint_id") for row in constraints)
    eligible = {
        row["constraint_id"]: row
        for row in constraints
        if row.get("constraint_id")
        and counts[row["constraint_id"]] == 1
        and row.get("source") == "explicit_prompt"
        and row.get("stage") == "furniture"
        and row.get("strength", "hard") == "hard"
        and row.get("relation") in {"near", "next_to", "on_top_of"}
    }
    checks = []
    verdicts = Counter()
    vetoed = set()
    for result in report.get("results") or []:
        declared = (result.get("evidence") or {}).get("intent_constraint") or {}
        constraint = eligible.get(declared.get("constraint_id"))
        if (
            constraint is None
            or str(result.get("check_id") or "").startswith("intent_execution__")
            or result.get("scoring_tier") != "core"
        ):
            continue
        verdicts[result.get("label", "unknown")] += 1
        if result.get("primary_object") and result.get("related_objects"):
            check = constraint_observation(result, constraint, "furniture")
            checks.append(check)
            pair = selected_pair(check)
            consistent = all(constraint.get(k) == v for k, v in declared.items())
            if (
                not consistent
                or pair is None
                or check["label"] != "pass"
                or check["evaluation_state"] in {"failed", "degraded", "pending"}
            ):
                primary = result["primary_object"]
                anchors = [pair[1]] if pair else result["related_objects"]
                for anchor in anchors:
                    vetoed.add(_relation_key(constraint, primary, anchor))
    projection = _pair_check_index(
        {
            "stage": "furniture",
            "relation_context": {"hard_constraints": list(eligible.values())},
            "verify_report": {"hard_check_report": {"constraint_evidence": checks}},
        }
    )
    for (subject, anchor), rows in projection.items():
        for row in rows:
            if _relation_key(row["constraint"], subject, anchor) in vetoed:
                row["status"] = "conflicting_native_evidence"
    return eligible, verdicts, checks, projection


def passing_native_checks(report: dict) -> set[tuple[str, str, str]]:
    """Return exact constraint/result fingerprints with unambiguous native support."""
    _, _, _, projection = native_projection(report)
    return {
        native_check_identity(subject, anchor, row["check"])
        for (subject, anchor), rows in projection.items()
        for row in rows
        if row["status"] == "verified_pass"
    }
