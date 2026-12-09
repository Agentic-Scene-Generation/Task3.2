"""Export complete target responses from a frozen allocation and independent review."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from scenesmith.scene_expert.prospective_sources import verified_bytes
from scenesmith.scene_expert.slow_memory.protected_delivery import protected_delivery
from scenesmith.scene_expert.slow_memory.repair_policy import model_for, target
from scenesmith.scene_expert.slow_memory.repair_wire import read_call


def original(root: Path, reference: dict) -> dict:
    path = (root / reference["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("evidence outside the review root")
    return json.loads(verified_bytes(path, reference["sha256"]))


def partition(assignments: list[dict]) -> None:
    """Keep aliases, parents and families in the same fold across the full roster."""
    folds, ids = {}, set()
    for item in assignments:
        aid, fold = item["assignment_id"], item["split"]
        if not aid or aid in ids or fold not in {"train", "validation", "test"}:
            raise ValueError("duplicate assignment or invalid fold")
        ids.add(aid)
        task = (item["namespace"], item["task_id"])
        if not all(task) or folds.setdefault(("task", task), fold) != fold:
            raise ValueError("cross-fold or missing namespaced task")
        for key in ("family", "parent_sha256", "raw_row_sha256", "prompt_sha256"):
            value = item[key]
            if not value or folds.setdefault((key, value), fold) != fold:
                raise ValueError(f"missing binding or cross-fold leakage: {key}")


def reviewed_calls(
    root: Path, allocation: dict, decision: dict, policy: dict
) -> list[dict]:
    """Join the independent Worker inventory to every application HTTP request.

    Failed HTTP attempts carry no sampled response. Incomplete or ambiguous successful
    requests invalidate the entire trajectory. Server order defines call order.
    """
    launch = original(root, decision["launch"])
    server = original(root, decision["worker_inventory"])
    case = allocation["case_id"]
    cases = launch["dispatch_capture"]["cases_by_scene"]
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", case)
        or launch["plan_sha256"] != allocation["launch_plan_sha256"]
        or server.get("source") != "natural_worker"
        or server.get("fast_snapshot_before") != policy["fast_sha256"]
        or server.get("fast_snapshot_after") != policy["fast_sha256"]
        or server.get("retrieved_splits") not in ([], ["train"])
        or server.get("processor_sha256") != policy["processor_sha256"]
        or list(cases.values()).count(case) != 1
        or launch["repair_policy"] != policy
        or not launch.get("job_uid")
        or not launch.get("worker_uid")
        or server.get("complete") is not True
        or server.get("case_id") != case
        or any(
            server.get(k) != launch[k] for k in ("job_uid", "worker_uid", "plan_sha256")
        )
        or server.get("policy_sha256") != allocation["policy_sha256"]
        or server.get("attempt_id") != allocation["attempt_id"]
    ):
        raise ValueError("incomplete or mismatched Worker inventory")
    run = (root / decision["launch"]["path"]).parent
    directory = run / "application_dispatch" / case
    inventory = server["requests"]
    ids = [x["request_id"] for x in inventory]
    disk = {
        p.name.removesuffix(".dispatch.json") for p in directory.glob("*.dispatch.json")
    }
    if (
        not ids
        or any(not re.fullmatch("[a-f0-9]{32}", i) for i in ids)
        or len(set(ids)) != len(ids)
        or disk != set(ids)
    ):
        raise ValueError("application and Worker inventories differ")
    rows = []
    for r in inventory:
        rid = r["request_id"]
        dispatch = original(
            directory, {"path": f"{rid}.dispatch.json", "sha256": r["dispatch_sha256"]}
        )
        response = original(
            directory,
            {"path": f"{rid}.response.json", "sha256": r["http_receipt_sha256"]},
        )
        if (
            r["request_sha256"] != dispatch["request_sha256"]
            or dispatch["case_id"] != case
            or dispatch["request_id"] != rid
            or response["case_id"] != case
            or response["request_id"] != rid
            or any(
                dispatch[k] != launch[k]
                for k in ("plan_sha256", "job_uid", "worker_uid")
            )
            or r["http_status"] != response["http_status"]
        ):
            raise ValueError("request or serving receipt substituted")
        if r["http_status"] != 200:
            continue
        identity = tuple(dispatch[k] for k in ("stage", "role", "event"))
        served = model_for(policy, *identity)
        adapted = target(*identity) and policy["condition"] == "adapter"
        if (
            r["served_model"] != served
            or r["base_sha256"] != policy["base_sha256"]
            or r["adapter_sha256"] != (policy["adapter_sha256"] if adapted else None)
            or r["adapter_scale"] != int(adapted)
        ):
            raise ValueError("effective Worker weights do not match the role")
        if target(*identity):
            rows.append(read_call(run, dispatch, response))
    return rows


def export(root: Path, plan: dict, review: dict) -> dict:
    """Produce one nested example per eligible visit, including its complete response sequence."""
    partition(plan["assignments"])
    cases = {a["assignment_id"]: a for a in plan["assignments"]}
    if set(review["attempts"]) - cases.keys():
        raise ValueError("unallocated review rows")
    examples, outcomes, used = [], [], set()
    for aid, item in cases.items():
        if item["split"] != "train":
            continue  # No validation/test outcome access.
        decision = review["attempts"].get(aid)
        state, reason, calls = "unknown", "missing review", []
        if decision:
            if decision["attempt_id"] != item["attempt_id"]:
                raise ValueError("a retry cannot replace the allocated visit")
            measured = (
                original(root, decision["measurement"])
                if decision.get("measurement")
                else None
            )
            state, reasons = protected_delivery(root, item, measured)
            reason = ", ".join(reasons)
            if state == "success":
                if (
                    item["provenance"] != "natural"
                    or item["policy_sha256"] != plan["behavior_policy"]["sha256"]
                ):
                    reason = "different behavior policy or non-natural source"
                elif (
                    decision.get("launch") is None
                    or decision.get("worker_inventory") is None
                ):
                    reason = "no authenticated complete service inventory"
                else:
                    policy = original(root, plan["behavior_policy"])
                    calls = reviewed_calls(root, item, decision, policy)
                    reason = "eligible" if calls else "no target response"
        if calls:
            ids = {(r["request_sha256"], r["response_sha256"]) for r in calls}
            if len(ids) != len(calls) or ids & used:
                raise ValueError("an original response occurs more than once")
            used.update(ids)
            examples.append(
                dict(
                    assignment_id=aid,
                    attempt_id=item["attempt_id"],
                    family=item["family"],
                    raw_row_sha256=item["raw_row_sha256"],
                    calls=calls,
                )
            )
        outcomes.append(
            dict(assignment_id=aid, delivery=state, reason=reason, calls=len(calls))
        )
    behavior = original(root, plan["behavior_policy"])
    return dict(
        schema="sceneexpert.success_trajectories.v1",
        base_sha256=behavior["base_sha256"],
        behavior_condition=behavior["condition"],
        trajectories=examples,
        ledger=outcomes,
        processor_sha256=behavior["processor_sha256"],
        behavior_policy_sha256=plan["behavior_policy"]["sha256"],
        counts=dict(Counter(row["delivery"] for row in outcomes)),
    )


def main() -> None:
    """Read PI-pinned roster and review digests out of band; publish an exclusive export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for key in ("plan", "review"):
        parser.add_argument("--" + key, required=True)
        parser.add_argument("--" + key + "-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = original(args.root, {"path": args.plan, "sha256": args.plan_sha256})
    review = original(args.root, {"path": args.review, "sha256": args.review_sha256})
    if review["allocation_sha256"] != args.plan_sha256:
        raise ValueError("review refers to another allocation")
    result = export(args.root, plan, review)
    data = json.dumps(result, ensure_ascii=False).encode()
    with args.output.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    main()
