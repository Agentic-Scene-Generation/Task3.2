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
    if batch.get("schema_version") == "sceneexpert.policy_factorial.v1":
        strata = {}
        for arm, ref in batch["batches"].items():
            if arm not in {"off", "on"}:
                raise ValueError("unexpected retrieval stratum")
            path = _verified_file(root, ref)
            if _load(path).get("schema_version") != "sceneexpert.policy_pair_batch.v1":
                raise ValueError("factorial inputs must be original pair batches")
            report = inspect_policy_batch(root, path)
            if report["contrast"] != "C-D" or report["scene_rsi_retrieval"] != arm:
                raise ValueError("factorial input stratum mismatch")
            strata[arm] = report
        return factorial_contrasts(strata)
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
    policies = []
    for assignment in batch["pairs"]:
        family = assignment["family"]
        member = roster[family]
        path = _verified_file(root, assignment["plan"])
        plan = _load(path)
        _, left, right = _pair_arms(plan)
        runtime = (
            _load(_verified_file(root, plan["runtime_receipt"]))
            if plan.get("runtime_receipt")
            else {}
        )
        policy = dict(plan.get("joint_action_policy") or {})
        recall = policy.pop("recall", {})
        retrieval = (
            plan.get("scene_rsi_retrieval", "on")
            if "scene_rsi_release" in plan
            else None
        )
        if (
            retrieval not in {None, "off", "on"}
            or retrieval == "off"
            and recall.get("arm", "off") != "off"
        ):
            raise ValueError("retrieval conflicts with joint action policy")
        matched = dict(
            release=(plan.get("scene_rsi_release") or {}).get("sha256"),
            model=runtime.get("base_model_sha256"),
            adapter=(runtime.get("adapter_route") or {}).get("adapter_sha256"),
            seed=runtime.get("fixed_seed"),
            budget=plan.get("budget"),
            actions=policy,
            sources=sorted(
                (r["path"], r["sha256"]) for r in plan.get("source_files", [])
            ),
            memory=plan.get("memory_sha256"),
            roster=(plan.get("source_roster") or {}).get("sha256"),
            authorization=(plan.get("source_authorization") or {}).get("sha256"),
            backbone=cohort.get("backbone_contract"),
            selection=cohort.get("selection_contract"),
            start=plan.get("start_mode"),
        )
        identity = (retrieval, matched, recall)
        if (
            policies
            and policies[0] != identity
            and (retrieval is not None or policies[0][0] is not None)
        ):
            raise ValueError(
                "mixed retrieval, weights, source or opportunity budgets in one batch"
            )
        policies.append(identity)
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
            "raw_row_sha256": member["raw_row_sha256"],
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
        "scene_rsi_retrieval": policies[0][0],
        "matched_contract": policies[0][1],
        "phase": cohort["phase"],
        "inference_ready": ready,
        "families": rows,
        **summary,
    }


def factorial_contrasts(strata: dict) -> dict:
    """Compute within-family effects on binary success using four adjudicated cells."""
    families = sorted(
        {family for report in strata.values() for family in report["families"]}
    )
    contracts = [(r["phase"], r["matched_contract"]) for r in strata.values()]
    if any(c != contracts[0] for c in contracts[1:]):
        raise ValueError(
            "factorial strata differ in source, model, seed, actions or budget"
        )
    rows = {}
    seen = set()
    for family in families:
        cells, ids = {}, set()
        for layer, report in strata.items():
            row = report["families"].get(family)
            if row is None:
                continue
            ids.add((row["case_id"], row["raw_row_sha256"]))
            for receipt in row["native_launch_receipts"].values():
                tokens = {
                    ("job", receipt["job_uid"]),
                    ("worker", receipt["worker_uid"]),
                }
                if tokens & seen:
                    raise ValueError("same allocation used in two factorial cells")
                seen.update(tokens)
            if row["inference_ready"]:
                cells.update(
                    {(arm, layer): value for arm, value in row["outcomes"].items()}
                )
        if len(ids) != 1:
            raise ValueError("factorial family identities differ")
        values = [
            cells.get((arm, layer))
            for layer in ("off", "on")
            for arm in ("base", "adapter")
        ]
        diff = lambda a, b: (
            int(a) - int(b) if type(a) is bool and type(b) is bool else None
        )
        a, b, c, d = values
        rows[family] = dict(
            base_off=a,
            adapter_off=b,
            base_on=c,
            adapter_on=d,
            weight_off=diff(b, a),
            weight_on=diff(d, c),
            retrieval_base=diff(c, a),
            retrieval_adapter=diff(d, b),
            interaction=(
                (int(d) - int(c) - int(b) + int(a))
                if all(type(v) is bool for v in values)
                else None
            ),
        )
    means = {}
    for key in (
        "weight_off",
        "weight_on",
        "retrieval_base",
        "retrieval_adapter",
        "interaction",
    ):
        values = [r[key] for r in rows.values()]
        means[key] = (
            sum(values) / len(values) if values and None not in values else None
        )
    return dict(
        inference_ready=means["interaction"] is not None,
        families=rows,
        paired_means=means,
    )
