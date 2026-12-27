"""Balanced EDIT/KEEP weighting and clean-room zero-false-edit gating.

Addresses SceneRSI RC-2: positive-only SFT (``positive_only=True``) excluded
``clean_keep_controls`` from gradient updates, shifting the prior toward EDIT
and causing destructive edits on high-scoring clean rooms (e.g., 391).

Any future in-stage policy fine-tuning must enforce ``positive_only=False`` with
at least ``1/3`` effective gradient weight allocated to KEEP controls
(``KEEP : EDIT >= 1 : 2``) and verify 100% zero-false-edit on complex clean
rooms before admission.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any


MIN_KEEP_WEIGHT_RATIO = Fraction(1, 3)


def _trajectory_decision(traj: Mapping[str, Any]) -> str:
    target = traj.get("target_plan")
    if isinstance(target, Mapping) and target.get("decision"):
        return str(target["decision"]).strip().upper()
    if traj.get("decision"):
        return str(traj["decision"]).strip().upper()
    if traj.get("is_clean_keep") is True:
        return "KEEP"
    return "EDIT"


def _trajectory_id(traj: Mapping[str, Any], index: int) -> str:
    raw = traj.get("trajectory_id") or traj.get("id") or f"traj_{index:04d}"
    return str(raw)


def _trajectory_family(traj: Mapping[str, Any]) -> str:
    return str(traj.get("family") or traj.get("task_family") or "default").strip()


def compute_balanced_edit_keep_weights(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    min_keep_weight_ratio: float | Fraction = MIN_KEEP_WEIGHT_RATIO,
    require_keep_controls: bool = True,
    family_equal_within_edit: bool = True,
    family_equal_within_keep: bool = False,
) -> dict[str, float]:
    """Compute normalized per-trajectory loss weights with mandatory KEEP share.

    Guarantees:
    - Exact sum of weights equals ``1.0`` (computed via ``Fraction``).
    - Total KEEP gradient weight >= ``min_keep_weight_ratio`` (default ``1/3``,
      i.e., ``KEEP : EDIT >= 1 : 2``) whenever KEEP controls are present.
    - Fails closed with ``ValueError`` if ``require_keep_controls=True`` and no
      KEEP controls are provided (preventing positive-only drift).
    - Within EDIT trajectories, preserves family-equal weighting so unbalanced
      families do not dominate updates.
    """
    if not trajectories:
        raise ValueError("trajectories must be non-empty")

    keep_ratio_min = (
        min_keep_weight_ratio
        if isinstance(min_keep_weight_ratio, Fraction)
        else Fraction(str(min_keep_weight_ratio))
    )
    if not (Fraction(0, 1) < keep_ratio_min < Fraction(1, 1)):
        raise ValueError(
            f"min_keep_weight_ratio must lie strictly in (0, 1), got {min_keep_weight_ratio}"
        )

    edit_rows: list[tuple[str, str]] = []
    keep_rows: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for idx, traj in enumerate(trajectories):
        tid = _trajectory_id(traj, idx)
        if tid in seen_ids:
            raise ValueError(f"duplicate trajectory_id: {tid}")
        seen_ids.add(tid)
        fam = _trajectory_family(traj)
        decision = _trajectory_decision(traj)
        if decision == "KEEP":
            keep_rows.append((tid, fam))
        elif decision == "EDIT":
            edit_rows.append((tid, fam))
        else:
            raise ValueError(f"unsupported trajectory decision {decision!r} for {tid}")

    if not edit_rows:
        raise ValueError("balanced weighting requires at least one EDIT trajectory")
    if not keep_rows:
        if require_keep_controls:
            raise ValueError(
                "positive-only training is forbidden: at least one KEEP control "
                "trajectory is required (KEEP : EDIT >= 1 : 2)"
            )
        keep_share = Fraction(0, 1)
    else:
        natural_keep_share = Fraction(len(keep_rows), len(edit_rows) + len(keep_rows))
        keep_share = max(keep_ratio_min, natural_keep_share)

    edit_share = Fraction(1, 1) - keep_share

    def _distribute(
        rows: list[tuple[str, str]],
        total_share: Fraction,
        *,
        by_family: bool,
    ) -> dict[str, Fraction]:
        if not rows or total_share == 0:
            return {}
        if not by_family:
            per = total_share / len(rows)
            return {tid: per for tid, _ in rows}
        by_fam: dict[str, list[str]] = {}
        for tid, fam in rows:
            by_fam.setdefault(fam, []).append(tid)
        fam_share = total_share / len(by_fam)
        out: dict[str, Fraction] = {}
        for tids in by_fam.values():
            per = fam_share / len(tids)
            for tid in tids:
                out[tid] = per
        return out

    exact_weights: dict[str, Fraction] = {}
    exact_weights.update(
        _distribute(edit_rows, edit_share, by_family=family_equal_within_edit)
    )
    exact_weights.update(
        _distribute(keep_rows, keep_share, by_family=family_equal_within_keep)
    )
    assert sum(exact_weights.values(), Fraction(0, 1)) == Fraction(1, 1)
    return {tid: float(val) for tid, val in exact_weights.items()}


def evaluate_clean_room_keep_gate(
    predictions: Sequence[Mapping[str, Any]],
    *,
    min_keep_rate: float = 1.0,
) -> dict[str, Any]:
    """Verify zero-false-edit rate on clean protection rooms (e.g., 391-class scenes).

    Returns a deterministic admission dictionary with ``passed=True`` iff the
    clean-room KEEP rate meets ``min_keep_rate`` (default ``1.0`` = 100%).
    """
    if not predictions:
        return {
            "passed": False,
            "reason": "empty_clean_room_validation_set",
            "total": 0,
            "keep_count": 0,
            "false_edit_cases": [],
            "keep_rate": 0.0,
        }
    false_edits: list[str] = []
    keep_count = 0
    for idx, row in enumerate(predictions):
        cid = str(row.get("case_id") or row.get("case") or f"clean_{idx}")
        decision = str(row.get("decision") or "").strip().upper()
        ops = row.get("operations")
        is_clean_keep = decision == "KEEP" and (ops is None or len(ops) == 0)
        if is_clean_keep:
            keep_count += 1
        else:
            false_edits.append(cid)
    rate = keep_count / len(predictions)
    return {
        "passed": rate >= float(min_keep_rate) - 1e-12,
        "total": len(predictions),
        "keep_count": keep_count,
        "false_edit_cases": sorted(false_edits),
        "keep_rate": round(rate, 6),
        "min_keep_rate": float(min_keep_rate),
    }
