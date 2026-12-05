"""Aggregate independently launched scene policy pairs by frozen family."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.paired_inference import summarize_binary


def inspect_policy_batch(root: Path, batch_path: Path) -> dict:
    """Preserve missing outcomes and verify the uniqueness of jobs and workers."""
    from scenesmith.scene_expert.policy_pair import (
        _load,
        _pair_arms,
        _path,
        _verified_file,
        inspect_policy_pair,
    )

    data = batch_path.read_bytes()
    batch = json.loads(data)
    cohort = _load(_verified_file(root, batch["cohort_manifest"]))
    expected = {"development": 4, "confirmation": 20}.get(cohort.get("phase"))
    roster = {row["family"]: row for row in cohort["cases"]}
    if (
        batch.get("schema_version") != "sceneexpert.policy_pair_batch.v1"
        or expected is None
        or len(cohort["cases"]) != expected
        or len(roster) != expected
        or len({row["id"] for row in roster.values()}) != expected
        or len(batch["pairs"]) != expected
        or {row["family"] for row in batch["pairs"]} != roster.keys()
    ):
        raise ValueError("batch must cover the complete frozen family roster")

    common_sources = None
    plans = set()
    plan_ids = set()
    jobs = set()
    workers = set()
    outcomes = []
    rows = {}
    for assignment in batch["pairs"]:
        family = assignment["family"]
        member = roster[family]
        path = _verified_file(root, assignment["plan"])
        plan = _load(path)
        _, left, right = _pair_arms(plan)
        expected_row = {key: member[key] for key in ("id", "family", "raw_row_sha256")}
        if (
            assignment["plan"]["sha256"] in plans
            or plan["pair_id"] in plan_ids
            or plan["cohort_manifest"] != batch["cohort_manifest"]
            or plan["contrast"] != batch["contrast"]
            or len(plan["cases"]) != 1
            or {key: plan["cases"][0][key] for key in expected_row} != expected_row
        ):
            raise ValueError(
                f"{family}: pair plan conflicts with the frozen assignment"
            )
        # Path aliases may differ; the evidence bytes and rule must agree.
        fields = (
            plan.get("memory_sha256"),
            (plan.get("source_roster") or {}).get("sha256"),
            (plan.get("source_authorization") or {}).get("sha256"),
        )
        if all(value is not None for value in fields):
            if common_sources is not None and fields != common_sources:
                raise ValueError(
                    f"{family}: conflicting source contracts across assigned families"
                )
            common_sources = fields
        if "selection_contract" in cohort:
            from scenesmith.scene_expert.bank_admission import checked_contract

            checked_contract(plan, cohort)
        plans.add(assignment["plan"]["sha256"])
        plan_ids.add(plan["pair_id"])
        row = rows[family] = {
            "case_id": member["id"],
            "plan": assignment["plan"],
            "outcomes": {left: None, right: None},
            "native_receipts": {},
        }
        review_ref = assignment.get("blinded_review")
        review = None
        if review_ref is not None and _path(root, review_ref["path"]).exists():
            review = _verified_file(root, review_ref)
        if review is None:
            row["evidence_gap"] = "blinded_review_missing"
        else:
            row["blinded_review"] = review_ref
        result = inspect_policy_pair(root, path, review).report
        primary = result["reviewed_primary"]
        for arm, receipt in result["native_launch_receipts"].items():
            job, worker = receipt["job_uid"], receipt["worker_uid"]
            if (
                job in jobs
                or worker in workers
                or assignment["allocations"].get(arm)
                != {"job_uid": job, "worker_uid": worker}
            ):
                raise ValueError(
                    f"{family}/{arm}: native job or worker is reused or mismatched"
                )
            jobs.add(job)
            workers.add(worker)
        row["native_launch_receipts"] = result["native_launch_receipts"]
        row["native_receipts"] = result["native_arm_receipts"]
        pair = primary["case_outcomes"][member["id"]]
        row["outcomes"] = {arm: pair[arm]["passed"] for arm in (left, right)}
        row["native_evidence"] = pair
        row["bank_admission"] = result.get("bank_admission")
        row["conflicts"] = primary["conflicts"]
        row["inference_ready"] = primary["inference_ready"]
        outcomes.append((row["outcomes"][left], row["outcomes"][right]))

    summary = summarize_binary(outcomes)
    ready = all(row["inference_ready"] for row in rows.values())
    if not ready:
        summary["exact_mcnemar_two_sided_p"] = None
        summary["conservative_95pct_risk_difference_interval"] = None
    return {
        "selection_contract": cohort.get("selection_contract"),
        "batch_sha256": hashlib.sha256(data).hexdigest(),
        "contrast": batch["contrast"],
        "phase": cohort["phase"],
        "inference_ready": ready,
        "families": rows,
        **summary,
    }
