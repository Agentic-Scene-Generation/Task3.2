"""Paired SceneEval promotion gate for a trained Slow Memory adapter."""

from __future__ import annotations

import json
import math
import statistics
import time

from pathlib import Path
from typing import Any

from scenesmith.scene_expert.experiment_identity import (
    matching_decision_start,
    stable_source_bundle_hash,
)
from scenesmith.scene_expert.model_routing import assess_routing
from scenesmith.scene_expert.policy_pair import InspectedPair, inspect_policy_pair


_COMPLETE = {"completed", "completed_with_quality_issues"}


def _load_run_metrics(path_or_root: Path) -> dict[str, Any]:
    path = Path(path_or_root)
    if path.is_dir():
        candidate = path / "metrics" / "run_metrics.json"
        path = candidate if candidate.is_file() else path / "run_metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"run metrics must be a JSON object: {path}")
    return payload


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _delta(after: float | None, before: float | None) -> float | None:
    return after - before if after is not None and before is not None else None


def _metric_number(value: Any, label: str, failures: list[str]) -> float | None:
    """Keep missing evidence unknown and reject malformed numeric evidence."""
    if value is None:
        return None
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError:
            number = float("inf")
        if math.isfinite(number):
            return number
    failures.append(f"{label} must be a finite JSON number or null")
    return None


def _case_rows(
    metrics: dict[str, Any], label: str, failures: list[str]
) -> dict[str, dict[str, Any]]:
    """Exclude ambiguous identities instead of selecting a duplicate by order."""
    rows: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    raw_rows = metrics.get("scenes")
    if raw_rows is None:
        return rows
    if not isinstance(raw_rows, list):
        failures.append(f"{label}: scenes must be a list")
        return rows
    for row in raw_rows:
        case_id = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id.strip():
            failures.append(f"{label}: each scene must have a nonempty string case_id")
            continue
        if case_id in seen:
            failures.append(f"{label}: duplicate case_id {case_id}")
            rows.pop(case_id, None)
            continue
        seen.add(case_id)
        rows[case_id] = row
    return rows


def _mean_delta(values: list[float], label: str, failures: list[str]) -> float | None:
    if not values:
        return None
    try:
        value = statistics.fmean(values)
    except (OverflowError, ValueError):
        value = float("nan")
    if not math.isfinite(value):
        failures.append(f"{label} is non-finite or overflowed")
        return None
    return value


def _metric_delta(
    after: float | None,
    before: float | None,
    label: str,
    failures: list[str],
) -> float | None:
    value = _delta(after, before)
    if value is not None and not math.isfinite(value):
        failures.append(f"{label} is non-finite or overflowed")
        return None
    return value


def _identity_values(metrics: dict[str, Any], key: str) -> list[str]:
    return sorted(
        str(value)
        for value in (metrics.get("experiment_identity") or {}).get(key, [])
        if str(value)
    )


def _pass_flag(value: Any, label: str, failures: list[str]) -> bool:
    """Retain unknown as non-passing and reject malformed JSON evidence."""
    if value is None:
        return False
    if not isinstance(value, bool):
        failures.append(f"{label} must be a JSON boolean or null")
        return False
    return value


def _matching_string(before: dict[str, Any], after: dict[str, Any], key: str) -> bool:
    value = before.get(key)
    return isinstance(value, str) and bool(value.strip()) and value == after.get(key)


def _frozen_identity(metrics: dict[str, Any]) -> tuple[str, str, int] | None:
    identity = metrics.get("memory_identity")
    if (
        not isinstance(identity, dict)
        or identity.get("frozen_all_unchanged") is not True
    ):
        return None
    values = [
        identity.get(name)
        for name in ("memory_bank_ids", "snapshot_fingerprints", "snapshot_revisions")
    ]
    if not all(isinstance(value, list) and len(value) == 1 for value in values):
        return None
    bank, fingerprint, revision = (value[0] for value in values)
    if (
        not isinstance(bank, str)
        or not bank.strip()
        or not isinstance(fingerprint, str)
        or not fingerprint.strip()
        or type(revision) is not int
        or revision < 0
    ):
        return None
    return bank, fingerprint, revision


def evaluate_scene_level_promotion(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    thresholds: dict[str, Any] | None = None,
    _inspected: InspectedPair | None = None,
) -> dict[str, Any]:
    """Require verified C/D evidence before automated eligibility."""

    thresholds = thresholds or {}
    failures: list[str] = []
    warnings: list[str] = []
    primary = _inspected.report.get("reviewed_primary", {}) if _inspected else {}
    if (
        _inspected is None
        or _inspected.contrast != "C-D"
        or primary.get("inference_ready") is not True
    ):
        failures.append(
            "verified C/D plan, terminal receipts, native routes and blind review are required"
        )
    if _inspected is not None:
        failures.extend(
            f"{arm}: {error}"
            for arm, error in _inspected.report["route_errors"].items()
        )
    for arm, run in (("base", baseline), ("adapter", candidate)):
        if run.get("routing_review_error"):
            failures.append(f"{arm}: {run['routing_review_error']}")
    if baseline.get("routing_plan_sha256") != candidate.get("routing_plan_sha256"):
        failures.append("the model routing reviews bind different plans")
    baseline_rows = _case_rows(baseline, "base", failures)
    candidate_rows = _case_rows(candidate, "adapter", failures)
    if set(baseline_rows) != set(candidate_rows):
        failures.append("case sets differ between base and adapter runs")
    baseline_models = _identity_values(baseline, "models")
    candidate_models = _identity_values(candidate, "models")
    if not baseline_models or not candidate_models:
        failures.append("model identity is missing")
    baseline_provenance = baseline.get("code_provenance") or {}
    candidate_provenance = candidate.get("code_provenance") or {}
    baseline_bundle = str(baseline_provenance.get("source_bundle_hash") or "")
    candidate_bundle = str(candidate_provenance.get("source_bundle_hash") or "")
    if not baseline_bundle and isinstance(
        baseline_provenance.get("source_hashes"), dict
    ):
        baseline_bundle = stable_source_bundle_hash(
            baseline_provenance["source_hashes"]
        )
    if not candidate_bundle and isinstance(
        candidate_provenance.get("source_hashes"), dict
    ):
        candidate_bundle = stable_source_bundle_hash(
            candidate_provenance["source_hashes"]
        )
    if not baseline_bundle or baseline_bundle != candidate_bundle:
        failures.append("controlled code provenance mismatch: source_bundle_hash")
    memory = _frozen_identity(baseline)
    if memory is None or memory != _frozen_identity(candidate):
        failures.append(
            "frozen memory bank id, content fingerprint, or revision mismatch"
        )
    if any(
        run.get("assignment_inventory_complete") is not True
        for run in (baseline, candidate)
    ):
        failures.append("complete assigned-case inventories are required on both sides")
    control_signatures = _identity_values(baseline, "control_signatures")
    if len(control_signatures) != 1 or control_signatures != _identity_values(
        candidate, "control_signatures"
    ):
        failures.append("controlled configuration signature is missing or differs")
    if baseline.get("quality_comparison_ready") is not True:
        failures.append("base run is not quality-comparison ready")
    if candidate.get("quality_comparison_ready") is not True:
        failures.append("adapter run is not quality-comparison ready")

    pairs: list[dict[str, Any]] = []
    routing_identities: set[tuple[str, str]] = set()
    adapter_requests = 0
    for case_id in sorted(set(baseline_rows) & set(candidate_rows)):
        before = baseline_rows[case_id]
        after = candidate_rows[case_id]
        prompt_match = _matching_string(before, after, "prompt")
        if not prompt_match:
            failures.append(f"prompt mismatch: {case_id}")
        for key in (
            "shared_base_fingerprint",
            "compiled_input_fingerprint",
            "task_spec_fingerprint",
            "intent_contract_fingerprint",
            "control_signature",
            "source_bundle_hash",
        ):
            if not _matching_string(before, after, key):
                failures.append(f"{case_id}: missing or different {key}")
        if (
            control_signatures != [before.get("control_signature")]
            or before.get("source_bundle_hash") != baseline_bundle
        ):
            failures.append(
                f"{case_id}: per-case and run-level control identities differ"
            )
        if not matching_decision_start(before, after):
            failures.append(f"{case_id}: decision checkpoint missing or different")
        route = assess_routing(before, after) if _inspected is not None else None
        if route is None:
            failures.append(
                f"{case_id}: actual furniture-initial-only adapter route is unverified"
            )
        else:
            routing_identities.add((route[0], route[1]))
            adapter_requests += route[2]
        software = [
            (row.get("runtime_identity") or {}).get("software")
            for row in (before, after)
        ]
        if (
            not isinstance(software[0], dict)
            or not software[0]
            or software[0] != software[1]
        ):
            failures.append(f"{case_id}: runtime software missing or different")
        if memory is not None and any(
            row.get("memory_snapshot_fingerprint") != memory[1]
            or type(row.get("memory_snapshot_revision")) is not int
            or row.get("memory_snapshot_revision") != memory[2]
            or row.get("memory_read_only") is not True
            or row.get("memory_snapshot_unchanged") is not True
            for row in (before, after)
        ):
            failures.append(
                f"{case_id}: per-case frozen memory identity missing or different"
            )
        before_score = _metric_number(
            before.get("critic_score"), f"base {case_id}: critic_score", failures
        )
        after_score = _metric_number(
            after.get("critic_score"), f"adapter {case_id}: critic_score", failures
        )
        score_delta = _metric_delta(
            after_score, before_score, f"{case_id}: critic delta", failures
        )
        outcomes = primary.get("case_outcomes", {}).get(case_id, {})
        before_native = outcomes.get("base", {})
        after_native = outcomes.get("adapter", {})
        if _inspected is None:
            before_complete = str(before.get("status") or "") in _COMPLETE
            after_complete = str(after.get("status") or "") in _COMPLETE
        else:
            before_complete = before_native.get("native_complete") is True
            after_complete = after_native.get("native_complete") is True
        before_hard = _pass_flag(
            before.get("hard_constraint_pass", before.get("critic_zero_fail", False)),
            f"base {case_id}: hard_constraint_pass/critic_zero_fail",
            failures,
        )
        after_hard = _pass_flag(
            after.get("hard_constraint_pass", after.get("critic_zero_fail", False)),
            f"adapter {case_id}: hard_constraint_pass/critic_zero_fail",
            failures,
        )
        before_scene_pass = _pass_flag(
            before.get("sceneexpert_pass_scene"),
            f"base {case_id}: sceneexpert_pass_scene",
            failures,
        )
        after_scene_pass = _pass_flag(
            after.get("sceneexpert_pass_scene"),
            f"adapter {case_id}: sceneexpert_pass_scene",
            failures,
        )
        for role, row in (("base", before), ("adapter", after)):
            if not isinstance(row.get("hard_constraint_pass"), bool) or not isinstance(
                row.get("sceneexpert_pass_scene"), bool
            ):
                failures.append(
                    f"{role} {case_id}: incomplete typed whole-scene evidence"
                )
        native_before = before_complete and before_hard and before_scene_pass
        native_after = after_complete and after_hard and after_scene_pass
        before_scene_pass = before_native.get("passed")
        after_scene_pass = after_native.get("passed")
        before_relation = _metric_number(
            before.get("relation_satisfaction"),
            f"base {case_id}: relation_satisfaction",
            failures,
        )
        after_relation = _metric_number(
            after.get("relation_satisfaction"),
            f"adapter {case_id}: relation_satisfaction",
            failures,
        )
        relation_delta = _metric_delta(
            after_relation, before_relation, f"{case_id}: relation delta", failures
        )
        win = bool(
            (not before_complete and after_complete)
            or (
                before_complete
                and after_complete
                and score_delta is not None
                and score_delta > 0
            )
            or (not before_hard and after_hard)
            or (before_scene_pass is False and after_scene_pass is True)
        )
        loss = bool(
            (before_complete and not after_complete)
            or (
                before_complete
                and after_complete
                and score_delta is not None
                and score_delta < 0
            )
            or (before_hard and not after_hard)
            or (before_scene_pass is True and after_scene_pass is False)
        )
        pairs.append(
            {
                "case_id": case_id,
                "prompt_match": prompt_match,
                "baseline_complete": before_complete,
                "candidate_complete": after_complete,
                "baseline_hard_pass": before_hard,
                "candidate_hard_pass": after_hard,
                "baseline_scene_pass": before_scene_pass,
                "candidate_scene_pass": after_scene_pass,
                "baseline_native_scene_flag": native_before,
                "candidate_native_scene_flag": native_after,
                "baseline_critic_score": before_score,
                "candidate_critic_score": after_score,
                "critic_score_delta": score_delta,
                "baseline_relation_satisfaction": before_relation,
                "candidate_relation_satisfaction": after_relation,
                "relation_satisfaction_delta": relation_delta,
                "win": win and not loss,
                "loss": loss,
            }
        )

    minimum_pairs = int(thresholds.get("minimum_paired_cases", 20))
    if len(routing_identities) != 1 or adapter_requests == 0:
        failures.append("one fixed route with observed adapter delivery is required")
    if len(pairs) < minimum_pairs:
        failures.append(f"paired cases {len(pairs)} < required {minimum_pairs}")
    score_deltas = [
        float(row["critic_score_delta"])
        for row in pairs
        if row["baseline_complete"]
        and row["candidate_complete"]
        and row["critic_score_delta"] is not None
    ]
    relation_deltas = [
        float(row["relation_satisfaction_delta"])
        for row in pairs
        if row["baseline_complete"]
        and row["candidate_complete"]
        and row["relation_satisfaction_delta"] is not None
    ]
    for name, values in (
        ("critic", score_deltas),
        ("spatial relation", relation_deltas),
    ):
        if len(values) < minimum_pairs:
            failures.append(
                f"valid bilateral {name} pairs {len(values)} < required {minimum_pairs}"
            )
    summary = {
        "paired_cases": len(pairs),
        "verified_adapter_initial_requests": adapter_requests,
        "valid_critic_pairs": len(score_deltas),
        "valid_relation_pairs": len(relation_deltas),
        "baseline_completion_rate": _rate([row["baseline_complete"] for row in pairs]),
        "candidate_completion_rate": _rate(
            [row["candidate_complete"] for row in pairs]
        ),
        "baseline_hard_pass_rate": _rate([row["baseline_hard_pass"] for row in pairs]),
        "candidate_hard_pass_rate": _rate(
            [row["candidate_hard_pass"] for row in pairs]
        ),
        "baseline_scene_pass_rate": (
            _rate([row["baseline_scene_pass"] for row in pairs])
            if all(row["baseline_scene_pass"] is not None for row in pairs)
            else None
        ),
        "candidate_scene_pass_rate": (
            _rate([row["candidate_scene_pass"] for row in pairs])
            if all(row["candidate_scene_pass"] is not None for row in pairs)
            else None
        ),
        "mean_critic_score_delta": _mean_delta(
            score_deltas, "mean_critic_score_delta", failures
        ),
        "mean_relation_satisfaction_delta": _mean_delta(
            relation_deltas, "mean_relation_satisfaction_delta", failures
        ),
        "win_rate": _rate([row["win"] for row in pairs]),
        "loss_rate": _rate([row["loss"] for row in pairs]),
    }
    summary["completion_rate_delta"] = _delta(
        summary["candidate_completion_rate"], summary["baseline_completion_rate"]
    )
    summary["hard_pass_rate_delta"] = _delta(
        summary["candidate_hard_pass_rate"], summary["baseline_hard_pass_rate"]
    )
    summary["scene_pass_rate_delta"] = _delta(
        summary["candidate_scene_pass_rate"], summary["baseline_scene_pass_rate"]
    )
    if (summary["scene_pass_rate_delta"] or 0) <= 0:
        failures.append("no positive all-assigned verified whole-scene pass difference")
    gates = (
        (
            "completion_rate_delta",
            float(thresholds.get("minimum_completion_rate_delta", 0.0)),
        ),
        (
            "hard_pass_rate_delta",
            float(thresholds.get("minimum_hard_pass_rate_delta", 0.0)),
        ),
        (
            "scene_pass_rate_delta",
            float(thresholds.get("minimum_scene_pass_rate_delta", 0.0)),
        ),
        (
            "mean_critic_score_delta",
            float(thresholds.get("minimum_mean_critic_score_delta", 0.0)),
        ),
        (
            "mean_relation_satisfaction_delta",
            float(thresholds.get("minimum_relation_satisfaction_delta", 0.0)),
        ),
    )
    for name, minimum in gates:
        value = summary.get(name)
        if (
            value is None
            or not math.isfinite(float(value))
            or not math.isfinite(minimum)
            or float(value) < minimum
        ):
            failures.append(f"{name}={value} is below {minimum}")
    win_minus_loss = float(summary["win_rate"] or 0.0) - float(
        summary["loss_rate"] or 0.0
    )
    summary["win_minus_loss_rate"] = win_minus_loss
    minimum_net_win = float(thresholds.get("minimum_win_minus_loss_rate", 0.0))
    if not math.isfinite(minimum_net_win) or win_minus_loss < minimum_net_win:
        failures.append(
            f"win_minus_loss_rate={win_minus_loss:.6f} is below {minimum_net_win}"
        )
    if not score_deltas:
        warnings.append("no paired critic scores were available")
    if not relation_deltas:
        failures.append("no paired spatial-relation metric was available")
    promotable = not failures
    return {
        "schema_version": "sceneexpert.dpo_scene_promotion.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "promotable": promotable,
        "adapter_intervention_scope": (
            _inspected.report.get("adapter_intervention_scope")
            if _inspected is not None
            else None
        ),
        "requires_separate_scientific_approval": True,
        "status": "scene_gate_passed" if promotable else "scene_gate_failed",
        "baseline_run_id": str(baseline.get("run_id") or ""),
        "candidate_run_id": str(candidate.get("run_id") or ""),
        "baseline_models": baseline_models,
        "candidate_models": candidate_models,
        "thresholds": thresholds,
        "summary": summary,
        "failures": sorted(set(failures)),
        "warnings": sorted(set(warnings)),
        "pairs": pairs,
        "reviewed_primary": primary or None,
    }


def evaluate_scene_level_paths(
    *,
    baseline: Path | None = None,
    candidate: Path | None = None,
    thresholds: dict[str, Any] | None = None,
    plan: Path | None = None,
    blinded_review: Path | None = None,
    config_sha256: str | None = None,
) -> dict[str, Any]:
    if plan is not None:
        try:
            root = Path(__file__).resolve().parents[3]
            inspected = inspect_policy_pair(root, plan, blinded_review)
            if inspected.contrast != "C-D":
                raise ValueError("promotion requires a C-D plan")
            if config_sha256 != inspected.report["promotion_config_sha256"]:
                raise ValueError(
                    "promotion configuration differs from the frozen C-D plan"
                )
            return evaluate_scene_level_promotion(
                inspected.runs["base"],
                inspected.runs["adapter"],
                thresholds=thresholds,
                _inspected=inspected,
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            result = evaluate_scene_level_promotion({}, {}, thresholds=thresholds)
            result["failures"].insert(0, str(exc))
            return result
    if baseline is None or candidate is None:
        raise ValueError("two metric paths are required for legacy diagnostics")
    return evaluate_scene_level_promotion(
        _load_run_metrics(baseline),
        _load_run_metrics(candidate),
        thresholds=thresholds,
    )
