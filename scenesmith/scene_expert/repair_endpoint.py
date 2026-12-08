"""Prospectively bound external-access outcome for a rigid furniture group."""

from __future__ import annotations

import math

from scenesmith.scene_expert.group_evidence import _check, endpoint
from scenesmith.scene_expert.joint_repair import Abstain, protection_inventory
from scenesmith.scene_expert.slow_memory.paired import digest


def target_contract(spec: dict) -> dict:
    """Validate the signed selector. A category must resolve uniquely without outcome selection."""
    target = spec.get("repair_target", {})
    expected = dict(
        stage="furniture",
        metric="spatial_accessibility",
        evaluation_source="rule_spatial_accessibility",
        access_side="front",
    )
    if (
        set(target) != set(expected) | {"subject_category"}
        or any(target.get(k) != v for k, v in expected.items())
        or not isinstance(target["subject_category"], str)
        or not target["subject_category"].strip()
    ):
        raise ValueError("missing or unsupported frozen repair target")
    return target


def measure(report: dict, state: dict, spec: dict) -> dict:
    """Measure T and G on one native state, retaining absence, ambiguity and loss of evidence."""
    target = target_contract(spec)
    result = dict(
        target="unknown",
        guard="unknown",
        protections={},
        guard_bindings={},
        subject=None,
        witness=None,
        reason="unverified",
        state_sha256=digest(state),
    )
    pack = report["case_pack"]
    physics = pack.get("physics_evidence") or {}
    if (
        report.get("stage") != target["stage"]
        or physics.get("available") is not True
        or physics.get("raw_state_sha256") != result["state_sha256"]
    ):
        return dict(result, reason="unbound_physical_measurement")
    geometry = pack["scene_geometry"]["objects"]
    indexed = {row["id"]: row for row in geometry}
    objects = state["objects"]
    if (
        not objects
        or len(indexed) != len(geometry)
        or objects.keys() - indexed.keys()
        or any(not indexed[k].get("category") for k in objects)
    ):
        return dict(result, reason="incomplete_geometry")
    subjects = [
        k for k in objects if indexed[k]["category"] == target["subject_category"]
    ]
    try:
        identities, witnesses = protection_inventory(report)
        historical = endpoint(report, state, spec)
        checks = {
            k: witnesses.get(k, {}).get("label", "unknown")
            for k in spec["protected_checks"]
        }
        result["protections"] = dict(
            angle=historical["native_angle"],
            distance=historical["use_distance"],
            physics=historical["physics"],
            assigned=checks,
        )
        result["guard_bindings"] = {k: digest(identities.get(k)) for k in checks}
        guards = [historical["target"], historical["physics"], *checks.values()]
        result["guard"] = (
            "unknown"
            if any(x not in {"pass", "fail"} for x in guards)
            else "fail" if "fail" in guards else "pass"
        )
        result["historical_group"] = historical["target"]
        if not subjects:
            return dict(result, target="absent", reason="declared_subject_absent")
        if len(subjects) != 1:
            return dict(result, reason="ambiguous_declared_subject")
        (subject,) = subjects
        result["subject"] = subject
        rows = [
            r
            for r in report["results"]
            if r.get("scoring_tier") == "core"
            and r.get("metric") == target["metric"]
            and r.get("primary_object") == subject
            and r.get("evaluation_source") == target["evaluation_source"]
            and r.get("diagnostics", {}).get("access_side") == target["access_side"]
        ]
        if len(rows) != 1:
            return dict(result, reason="missing_or_ambiguous_front_measurement")
        (row,) = rows
        key = row["check_id"]
        if any(
            witnesses.get(k, {}).get("witness") == key for k in spec["protected_checks"]
        ):
            raise ValueError("repair target also assigned as a protection")
        ratio = row["diagnostics"].get("access_ratio")
        if (
            type(ratio) not in (int, float)
            or not math.isfinite(ratio)
            or not 0 <= ratio <= 1
        ):
            return dict(result, reason="invalid_access_ratio")
        return dict(
            result,
            target=_check(report, key),
            witness=key,
            access_ratio=ratio,
            reason="measured",
        )
    except Abstain as exc:
        return dict(result, reason=str(exc))


def transition(before: dict, after: dict) -> dict:
    """Grade a paired state without turning missing evidence into an observed failure."""
    a, b = before["target"], after["target"]
    same = (before["subject"], before["witness"]) == (
        after["subject"],
        after["witness"],
    )
    known = (
        same
        and before["guard_bindings"] == after["guard_bindings"]
        and a in {"pass", "fail", "absent"}
        and b in {"pass", "fail", "absent"}
        and (a == "absent") == (b == "absent")
        and all(x["guard"] in {"pass", "fail"} for x in (before, after))
    )
    triggered = eligible(before)
    harmed = (a == "pass" and b == "fail") or (
        before["guard"] == "pass" and after["guard"] == "fail"
    )
    if known:
        pre, post = before["protections"], after["protections"]
        harmed |= any(
            pre[k] == "pass" and post[k] == "fail"
            for k in ("angle", "distance", "physics")
        )
        harmed |= any(
            v == "pass" and post["assigned"].get(k) == "fail"
            for k, v in pre["assigned"].items()
        )
    return dict(
        before=before,
        after=after,
        triggered=triggered,
        result_state_verified=known,
        rescued=(
            (triggered and b == "pass" and before["guard"] == after["guard"] == "pass")
            if known
            else None
        ),
        harm=harmed if known else None,
        retained_quality=(b == "pass" and after["guard"] == "pass") if known else None,
    )


def eligible(state: dict) -> bool | None:
    """Condition on a failing target and passing safeguards measured before the choice."""
    if state["target"] in {"pass", "absent"} or state["guard"] == "fail":
        return False
    return True if state["target"] == "fail" and state["guard"] == "pass" else None


def summarize(rows: list) -> dict:
    """All assigned families remain in both the accounting and the uncertainty bounds."""
    known = [r for r in rows if r and r["result_state_verified"]]
    triggered = [r for r in rows if r and r["triggered"] is True]
    unresolved = sum(r is None or r["triggered"] is None for r in rows)
    rescued = sum(r["rescued"] is True for r in known)
    return dict(
        assigned=len(rows),
        determinable=len(known),
        triggered=len(triggered),
        rescued=rescued,
        damage=sum(r["harm"] is True for r in known),
        unknown=len(rows) - len(known),
        trigger_unknown=unresolved,
        allocated_rescue_rate=(
            rescued / len(rows) if rows and len(rows) == len(known) else None
        ),
        conditional_rescue_rate=(
            rescued / len(triggered)
            if triggered
            and not unresolved
            and all(r["result_state_verified"] for r in triggered)
            else None
        ),
    )
