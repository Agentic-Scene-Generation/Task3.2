"""Export complete target responses from a frozen allocation and independent review."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from scenesmith.scene_expert.geometry_lineage import SHELL_VERSION, geometry_digest, geometry_keys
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
        for key in ("family", "raw_row_sha256", "prompt_sha256"):
            value = item[key]
            if not value or folds.setdefault((key, value), fold) != fold:
                raise ValueError(f"missing binding or cross-fold leakage: {key}")

        if item.get("geometry_source") or item.get("parent_sha256"):
            keys = geometry_keys(item) if "geometry_source" in item else {item["parent_sha256"]}
        else:
            raise ValueError("missing geometry provenance")
        for value in keys:
            if folds.setdefault(("geometry", value), fold) != fold:
                raise ValueError("cross-fold geometry leakage")


def reviewed_calls(
    root: Path,
    allocation: dict,
    decision: dict,
    policy: dict,
    *,
    allow_partial: bool = False,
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
        or server.get("source") != ("engineering_worker" if launch.get("source") == "engineering_control" else "natural_worker")
        or server.get("fast_snapshot_before") != policy["fast_sha256"]
        or server.get("fast_snapshot_after") != policy["fast_sha256"]
        or server.get("processor_sha256") != policy["processor_sha256"]
        or list(cases.values()).count(case) != 1
        or launch["repair_policy"] != policy
        or not launch.get("job_uid")
        or not launch.get("worker_uid")
        or (not allow_partial and server.get("complete") is not True)
        or server.get("assignment_id") != allocation["assignment_id"]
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
        any(not re.fullmatch("[a-f0-9]{32}", i) for i in ids)
        or len(set(ids)) != len(ids)
        or not set(ids) <= disk
        or (server.get("complete") is True and disk != set(ids))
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
            if r.get("response_sha256") != response["response_body"]["sha256"]:
                raise ValueError("application and serving response bytes differ")
            rows.append(read_call(run, dispatch, response))
    return rows


def role_reach(run: Path, launch: dict, case: str) -> tuple[str, bool]:
    """Positive entry is observable even on interruption. Absence needs a closed chain."""
    directory = run / "application_dispatch" / case
    starts, ends = {}, {}
    positive = False
    for suffix, events in (
        ("decision_start", starts),
        ("decision_end", ends),
        ("dispatch", None),
    ):
        for path in directory.glob(f"*.{suffix}.json"):
            row = json.loads(path.read_bytes())
            if row["case_id"] != case or any(
                row[k] != launch[k]
                for k in ("job_uid", "worker_uid", "plan_sha256", "arm")
            ):
                raise ValueError("foreign application role event")
            role = tuple(row[k] for k in ("stage", "role", "event"))
            positive |= target(*role)
            if events is not None:
                if path.name != f"{row['decision_id']}.{suffix}.json":
                    raise ValueError("decision identity changed")
                events[row["decision_id"]] = role
    terminal = run / "policy_exit.json"
    closed = False
    if starts and starts == ends and terminal.is_file():
        end = json.loads(terminal.read_bytes())
        if any(
            end.get(k) != launch[k] for k in ("job_uid", "worker_uid", "plan_sha256")
        ):
            raise ValueError("foreign native terminal")
        files = end["application_artifact_sha256"][case]
        owned = {
            p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.glob("*.json")
        }
        closed = (
            end.get("startup_error") is None
            and end.get("process_exit_code") == 0
            and all(files.get(k) == v for k, v in owned.items())
            and (
                {k for k in files if k.startswith(f"application_dispatch/{case}/")}
                == set(owned)
            )
        )
    return ("yes" if positive else "no" if closed else "unknown"), closed


def native_tool_results(calls: list[dict], run: Path, case: str) -> dict:
    results = {}
    terminal = run / "policy_exit.json"
    if terminal.is_file():
        seals = json.loads(terminal.read_bytes())["application_artifact_sha256"][case]
        known = {r["decision_id"] for r in calls}
        for name, sha in seals.items():
            if "/llm_payloads/" not in name or not any(
                d in Path(name).name for d in known
            ):
                continue
            payload = original(run, dict(path=name, sha256=sha))
            decision = payload.get("decision_id")
            if decision not in known or not target(
                payload.get("stage"), payload.get("agent_role"), payload.get("event")
            ):
                continue
            for item in (payload.get("agent_trace") or {}).get("tool_results", []):
                key = (decision, item.get("tool_call_id"))
                if key in results and results[key] != item.get("output"):
                    raise ValueError("conflicting SDK tool returns")
                results[key] = item.get("output")
    for r in calls:
        for message in r["prompt"]:
            if message.get("role") == "tool" and message.get("tool_call_id"):
                key = (r["decision_id"], message["tool_call_id"])
                content = message.get("content")
                if key in results and results[key] != content:
                    raise ValueError("conflicting native tool returns")
                results[key] = content
    return results


def movement_counts(calls: list[dict], run: Path, launch: dict, case: str, *, results=None) -> dict:
    if results is None:
        results = native_tool_results(calls, run, case)
    counts = dict(accepted=0, rejected=0, unknown=0)
    for r in calls:
        for a in r["actions"]:
            if not a["model_selected_coordinates"]:
                continue
            value = results.get((r["decision_id"], a["id"]))
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    value = None
            status = value.get("success") if isinstance(value, dict) else None
            label = (
                "accepted"
                if status is True
                else "rejected" if status is False else "unknown"
            )
            counts[label] += 1
    return counts


def export(root: Path, plan: dict, review: dict) -> dict:
    """Count assigned first visits before deriving success-conditioned training examples."""
    from scenesmith.scene_expert.slow_memory.repair_census import (
        cross_table,
        reach_interval,
    )
    from scenesmith.scene_expert.slow_memory.visit_receipts import expected_states

    partition(plan["assignments"])
    conditions = {a.get("fast_condition") for a in plan["assignments"] if a["split"] == "train"}
    if len(conditions) > 1:
        raise ValueError("export each fast condition with its own assignment denominator")
    cases = {a["assignment_id"]: a for a in plan["assignments"]}
    if set(review["attempts"]) - cases.keys():
        raise ValueError("unallocated review rows")
    behavior = original(root, plan["behavior_policy"])
    examples, outcomes = [], []
    generated = {}
    geometry_owners = {}
    for owner, allocation in cases.items():
        for key in geometry_keys(allocation):
            geometry_owners.setdefault(key, set()).add(owner)
    for aid, item in cases.items():
        if item["split"] != "train":
            continue
        decision = review["attempts"].get(aid) or {}
        state = reach = "unknown"
        reason, calls, errors = "missing visit evidence", [], []
        moves = dict(accepted=0, rejected=0, unknown=0)
        edit_outcome = "unknown"
        eligible = False
        stage_counts = None
        inventory_complete = False
        try:
            if decision and decision["attempt_id"] != item["attempt_id"]:
                raise ValueError("wrong first visit attempt")
            if decision.get("launch"):
                ref = decision["launch"]
                run = (root / ref["path"]).resolve().parent
                if run / "policy_run_receipt.json" != (root / ref["path"]).resolve():
                    raise ValueError("expected canonical launch receipt")
                launch = original(root, ref)
                if (
                    (launch.get("source") != "natural" and not (
                        launch.get("source") == "engineering_control" and item["provenance"] == "engineering_control"
                    ))
                    or launch.get("fast_condition") != item.get("fast_condition")
                    or launch["assignment_id"] != aid
                    or launch["attempt_id"] != item["attempt_id"]
                    or launch["plan_sha256"] != item["launch_plan_sha256"]
                    or launch["dispatch_capture"]["cases_by_scene"].get(
                        Path(launch["native_scene"]).name
                    )
                    != item["case_id"]
                    or launch["repair_policy"] != behavior
                ):
                    raise ValueError("execution belongs to another allocation")
                reach, closed = role_reach(run, launch, item["case_id"])
                if decision.get("worker_inventory"):
                    try:
                        inventory = original(root, decision["worker_inventory"])
                        calls = reviewed_calls(
                            root, item, decision, behavior, allow_partial=True
                        )
                        if inventory.get("fast_condition") != item.get("fast_condition"):
                            raise ValueError("Worker fast condition differs from allocation")
                        stage_counts = inventory.get("stage_retrieval_counts")
                        inventory_complete = inventory.get("complete") is True
                        case = item["case_id"]
                        results = native_tool_results(calls, run, case)
                        moves = movement_counts(calls, run, launch, case, results=results)
                        if inventory_complete and closed:
                            from scenesmith.scene_expert.slow_memory.repair_edits import trajectory_edits
                            seals = json.loads((run / "policy_exit.json").read_bytes())["application_artifact_sha256"][case]
                            edit_outcome = trajectory_edits(calls, results, run, case, seals)
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        errors.append(str(exc))
                if reach == "no" and (errors or not inventory_complete):
                    reach = "unknown"
                measured = (
                    original(root, decision["measurement"])
                    if decision.get("measurement")
                    else None
                )
                state, reasons = protected_delivery(
                    root, item, measured, expected=expected_states(root, run, launch)
                )
                reason = ", ".join(reasons)
                if item.get("geometry_source") == "fresh_text":
                    final = expected_states(root, run, launch).get("final")
                    if final:
                        fingerprint = geometry_digest(original(root, final))
                        seal = json.loads((run / "worker_states/final.json").read_bytes())
                        if seal.get("geometry_version") != SHELL_VERSION or seal.get("generated_geometry_sha256") != fingerprint:
                            raise ValueError("generated geometry disagrees with native seal")
                        generated[aid] = fingerprint
                        geometry_owners.setdefault(fingerprint, set()).add(aid)
                memory_verified = bool(
                    decision.get("worker_inventory")
                    and original(root, decision["worker_inventory"]).get(
                        "retrieved_splits"
                    )
                    in ([], ["train"])
                )
                eligible = bool(
                    memory_verified
                    and item.get("geometry_source") != "unknown"
                    and (item.get("geometry_source") != "fresh_text" or aid in generated)
                    and inventory_complete
                    and state == "success"
                    and reach == "yes"
                    and closed
                    and calls
                    and not errors
                    and item["provenance"] == "natural"
                    and item["policy_sha256"] == plan["behavior_policy"]["sha256"]
                )
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(str(exc))
        if eligible:
            examples.append(
                dict(
                    assignment_id=aid,
                    attempt_id=item["attempt_id"],
                    family=item["family"],
                    raw_row_sha256=item["raw_row_sha256"],
                    calls=calls,
                    edit_outcome=edit_outcome,
                )
            )
        outcomes.append(
            dict(
                assignment_id=aid,
                attempt_id=item["attempt_id"],
                family=item["family"],
                reach=reach,
                delivery=state,
                reason=reason,
                fast_condition=item.get("fast_condition"),
                stage_retrieval_counts=stage_counts,
                integrity_errors=errors,
                complete_responses=len(calls) if inventory_complete else None,
                verified_responses=len(calls),
                coordinate_moves=sum(moves.values()),
                tool_returns=moves,
                edit_outcome=edit_outcome,
                sft_eligible=eligible,
                calls=len(calls) if eligible else 0,
                retries=decision.get("retries", []),
            )
        )
    pairs = Counter(
        (c["request_sha256"], c["response_sha256"])
        for ex in examples
        for c in ex["calls"]
    )
    repeated = {
        ex["assignment_id"]
        for ex in examples
        if any(
            pairs[(c["request_sha256"], c["response_sha256"])] > 1 for c in ex["calls"]
        )
    }
    overlaps = {aid for aid, key in generated.items()
                if len(geometry_owners[key]) > 1 or key in cases[aid].get("protected_geometry_sha256", [])}
    examples = [ex for ex in examples if ex["assignment_id"] not in repeated | overlaps]
    for row in outcomes:
        aid = row["assignment_id"]
        if aid in generated:
            row["generated_geometry_sha256"] = generated[aid]
        if aid in overlaps:
            row["integrity_errors"].append("generated geometry overlaps another allocation or protected source")
            row.update(sft_eligible=False, calls=0)
        if row["assignment_id"] in repeated:
            row["integrity_errors"].append("duplicated original response")
            row.update(sft_eligible=False, calls=0)
    return dict(
        schema="sceneexpert.success_trajectories.v1",
        base_sha256=behavior["base_sha256"],
        behavior_condition=behavior["condition"],
        trajectories=examples,
        ledger=outcomes,
        cross_table=cross_table(outcomes),
        recoverable_fraction=reach_interval(outcomes),
        eligible_families=len({x["family"] for x in examples}),
        verified_edit_families=len({x["family"] for x in examples if x["edit_outcome"] == "verified_edit"}),
        eligible_edit_counts={label: sum(x["edit_outcome"] == label for x in examples)
                              for label in ("verified_edit", "no_edit", "unknown")},
        eligible_parents=len(
            {cases[x["assignment_id"]]["parent_sha256"] for x in examples
             if cases[x["assignment_id"]]["parent_sha256"] is not None}
        ),
        eligible_originals=len({x["raw_row_sha256"] for x in examples}),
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
