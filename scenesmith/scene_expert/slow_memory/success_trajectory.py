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
from scenesmith.scene_expert.slow_memory.repair_wire import native_tool_results, read_call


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
        if not aid or aid in ids or fold not in {"train", "validation", "test", "development"}:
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
    if "q4_visit" in launch or launch.get("schema_version") == "scenersi.qwen4.inference.v1":
        from ..qwen4.visit import reviewed_q4
        run = (root / decision["launch"]["path"]).resolve().parent
        for key, name in (("launch", "policy_run_receipt.json"), ("worker_inventory", "worker_inventory.json")):
            if (root / decision[key]["path"]).absolute() != run / name:
                raise ValueError("foreign Q4 evidence path")
        if server != json.loads(verified_bytes(run / "worker_inventory.json", decision["worker_inventory"]["sha256"])):
            raise ValueError("foreign Q4 inventory")
        return reviewed_q4(run, launch, server, allocation, policy)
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
            rows.append(read_call(run, dispatch, response, audit_attempts=True))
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


def visit_evidence(root, run, launch, item, decision, inventory, calls, closed):
    """Join validated transport with sealed retrieval and execution evidence in memory."""
    if "q4_visit" not in launch:
        if inventory.get("fast_condition") != item.get("fast_condition"):
            raise ValueError("Worker fast condition differs from allocation")
        return dict(
            complete=inventory.get("complete") is True,
            stage_counts=inventory.get("stage_retrieval_counts"),
            splits=inventory.get("retrieved_splits"),
            trainable=inventory.get("training_eligible", True) is True,
        )

    from ..bank_admission import ADMISSION_SCHEMA, BANK_FILES, retrieval_counts
    from ..qwen4.contract import STAGES, require, file_sha
    from ..group_census import row_sha256 as _policy_hash
    from .paired import digest
    from .repair_event import read_event
    from .visit_receipts import identity

    case = item["case_id"]
    ref = decision["terminal"]
    require(
        (root / ref["path"]).absolute() == run / "policy_exit.json",
        "foreign Q4 terminal",
    )
    terminal = original(root, ref)
    require(ref["sha256"] == file_sha(run / "policy_exit.json"), "terminal mismatch")
    seals = terminal["application_artifact_sha256"][case]
    require(
        seals["worker_inventory.json"] == decision["worker_inventory"]["sha256"]
        and seals["policy_run_receipt.json"] == decision["launch"]["sha256"]
        and inventory["launch_sha256"] == seals["policy_run_receipt.json"]
        and inventory["case_id"] == case
        and inventory["training_eligible"] is False
        and inventory["pairing"] == "isolated_inference_only"
        and closed,
        "unsealed Q4 execution",
    )
    plan = json.loads(verified_bytes(run / "visit_plan.json", launch["plan_sha256"]))
    from ..qwen4.use import fields

    use = fields(plan)
    receiver = use.get("use", {}).get("purpose") == "receiver"
    if use:
        require(all(all(r[k] == v for k,v in use.items()) for r in (inventory, launch, item))
                and item["split"] == use["use"]["split"]
                and json.loads(verified_bytes(run / "assigned_first_visit.json",
                                             seals["assigned_first_visit.json"])) == item,
                "foreign use or changed assignment")
    policy = launch["repair_policy"]
    require(
        plan["fast_condition"]
        == launch["fast_condition"]
        == item["fast_condition"]
        == ("certified_history" if receiver else "cold_empty")
        and plan["policy_content_sha256"] == _policy_hash(policy)
        and item["provenance"] == launch["source"]
        and item["prompt_sha256"] == launch["target"]["prompt_sha256"],
        "Q4 allocation or cold policy mismatch",
    )
    admission = json.loads(
        verified_bytes(run / "bank_admission.json", seals["bank_admission.json"])
    )
    records = admission["records"]
    require(
        admission["schema_version"] == ADMISSION_SCHEMA
        and admission["memory_sha256"] == plan["memory_sha256"]
        and set(plan["memory_sha256"]) == set(BANK_FILES)
        and digest(plan["memory_sha256"]) == policy["fast_sha256"]
        and admission["pair_id"] == plan["pair_id"]
        and len(admission["targets"]) == 1
        and all(
            admission["targets"][0][k] == item[k]
            for k in ("case_id", "prompt_sha256", "raw_row_sha256")
        )
        and isinstance(records, dict)
        and (bool(records.get("success") or records.get("failure")) if receiver else all(v == {} for v in records.values())),
        "invalid cold bank admission",
    )
    for phase in ("before", "after"):
        name = f"q4_bank_{phase}.json"
        bank = json.loads(verified_bytes(run / name, seals[name]))
        require(
            identity(bank) == identity(launch)
            and bank["phase"] == phase
            and bank["admission_sha256"] == seals["bank_admission.json"]
            and bank["fast_sha256"] == policy["fast_sha256"],
            "changed bank evidence",
        )
    trace_path = run / launch["native_trace"]
    require(
        trace_path.resolve() == trace_path and trace_path.is_relative_to(run),
        "foreign trace",
    )
    trace = json.loads(
        verified_bytes(trace_path, terminal["case_artifact_sha256"][case]["trace"])
    )
    require(
        trace["scene_id"] == Path(launch["native_scene"]).name
        and hashlib.sha256(trace["prompt"].encode()).hexdigest()
        == item["prompt_sha256"]
        and (inventory["offline"] or trace["status"] == "completed"),
        "foreign or incomplete native trace",
    )
    counts, splits = retrieval_counts(trace["stages"], records)
    for stage in trace["stages"]:
        if receiver:
            continue
        pack = stage["memory_pack"]
        require(
            not any(
                pack.get(k)
                for k in (
                    "success_hints",
                    "failure_hints",
                    "skill_texts",
                    "placement_reference",
                    "placement_memory_ids",
                    "success_case_ids",
                    "failure_case_ids",
                    "skill_names",
                    "retrieved_source_task_ids",
                    "retrieved_source_run_ids",
                )
            )
            and not any(
                r["decision"] == "selected" for r in pack.get("selection_decisions", [])
            ),
            "unexpected selection in cold trace",
        )
    require(
        [row["stage"] for row in counts] == list(STAGES)
        and (receiver or (not splits and all(row["selected"] == 0 for row in counts))),
        "incomplete or nonempty cold trace",
    )
    for did in dict.fromkeys(call["decision_id"] for call in calls):
        event = read_event(run, ref["sha256"], did)
        require(
            event["calls"] == [c for c in calls if c["decision_id"] == did],
            "execution evidence differs from reviewed calls",
        )
    require(file_sha(run / "policy_exit.json") == ref["sha256"], "changed terminal")
    if launch["source"] == "development":
        from ..qwen4.protection import check_delivery
        from ..qwen4.service import validate_receipt
        from .visit_receipts import checkpoint_evidence, SUFFIX

        require(use and use["use"]["source"] == "development"
                and inventory["offline"] is False and inventory["missing"] == []
                and inventory["service_sha256"] == seals["q4_service/service.json"],
                "missing development service evidence")
        service = json.loads(verified_bytes(run / "q4_service/service.json",
                                            inventory["service_sha256"]))
        validate_receipt(service, launch["identity"], plan["service"]["port"])
        require(service["identity"] == launch["identity"] == inventory["identity"],
                "foreign development service")
        states, blends = checkpoint_evidence(root, run, launch)
        require(set(states) == set(blends) == set(SUFFIX), "missing development checkpoints")
        fingerprint = check_delivery(root, plan, original(root, states["final"]))
        seal = json.loads(verified_bytes(run / "worker_states/final.json",
                                        seals["worker_states/final.json"]))
        require(seal["geometry_version"] == SHELL_VERSION
                and seal["generated_geometry_sha256"] == fingerprint,
                "unverified development geometry")
    return dict(
        complete=inventory["offline"] is False and launch["source"] in {"natural", "development"},
        stage_counts=counts,
        splits=splits,
        trainable=False,
    )


def _training_permitted(*records: dict) -> bool:
    """A known restriction on any side takes precedence over a successful delivery."""
    return all(
        r.get("purpose") not in {"fast_only", "teacher_disabled", "inference_only"}
        and r.get("training_authorized", True) is True
        and r.get("training_eligible", True) is True
        and not r.get("fast_only")
        and r.get("teacher_authorized", True) is True
        for r in records
    )


def export(root: Path, plan: dict, review: dict) -> dict:
    """Count assigned first visits before deriving success-conditioned training examples."""
    from scenesmith.scene_expert.slow_memory.repair_census import (
        cross_table,
        reach_interval,
    )
    from scenesmith.scene_expert.slow_memory.visit_receipts import checkpoint_evidence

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
        if item["split"] not in {"train","development"}:
            continue
        decision = review["attempts"].get(aid) or {}
        state = reach = "unknown"
        reason, calls, errors = "missing visit evidence", [], []
        moves = None
        evidence = None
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
                    (item["split"] == "development") != (launch.get("source") == "development")
                    or (launch.get("source") == "development" and "q4_visit" not in launch)
                    or (launch.get("source") not in {"natural","development"} and not (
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
                        case = item["case_id"]
                        # Keep observed coordinate attempts unknown if their receipts are ambiguous.
                        moves = movement_counts(calls, run, launch, case, results={})
                        results = native_tool_results(calls, run, case)
                        moves = movement_counts(calls, run, launch, case, results=results)
                        evidence = visit_evidence(root, run, launch, item, decision, inventory, calls, closed)
                        evidence["trainable"] = evidence["trainable"] and _training_permitted(plan, review, item, behavior, decision, launch, inventory)
                        stage_counts = evidence["stage_counts"]
                        if closed and (evidence["complete"] or "q4_visit" in launch):
                            from scenesmith.scene_expert.slow_memory.repair_edits import trajectory_edits
                            seals = json.loads((run / "policy_exit.json").read_bytes())["application_artifact_sha256"][case]
                            edit_outcome = trajectory_edits(calls, results, run, case, seals)
                        inventory_complete = evidence["complete"]
                    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError) as exc:
                        errors.append(str(exc))
                if item["split"] == "development" and not inventory_complete:
                    raise ValueError("incomplete development execution")
                if reach == "no" and (errors or not inventory_complete):
                    reach = "unknown"
                measured = (
                    original(root, decision["measurement"])
                    if decision.get("measurement")
                    else None
                )
                states, blends = checkpoint_evidence(root, run, launch)
                state, reasons = protected_delivery(
                    root, item, measured, expected=states, sealed_blends=blends
                )
                reason = ", ".join(reasons)
                if item.get("geometry_source") == "fresh_text":
                    final = states.get("final")
                    if final:
                        fingerprint = geometry_digest(original(root, final))
                        seal = json.loads((run / "worker_states/final.json").read_bytes())
                        if seal.get("geometry_version") != SHELL_VERSION or seal.get("generated_geometry_sha256") != fingerprint:
                            raise ValueError("generated geometry disagrees with native seal")
                        generated[aid] = fingerprint
                        geometry_owners.setdefault(fingerprint, set()).add(aid)
                eligible = bool(
                    item["split"] == "train" and evidence and evidence["splits"] in ([], ["train"])
                    and evidence["trainable"]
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
        except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError) as exc:
            errors.append(str(exc))
        if item["split"] == "development" and not inventory_complete:
            state = reach = edit_outcome = "unknown"
            reason = "missing or unverified development execution"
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
                split=item["split"],
                provenance=item["provenance"],
                reach=reach,
                delivery=state,
                reason=reason,
                fast_condition=item.get("fast_condition"),
                stage_retrieval_counts=stage_counts,
                integrity_errors=errors,
                complete_responses=len(calls) if inventory_complete else None,
                verified_responses=len(calls) if moves is not None else None,
                coordinate_moves=sum(moves.values()) if moves is not None else None,
                inventory_complete=inventory_complete,
                retrieved_splits=evidence["splits"] if evidence else None,
                policy_training_allowed=bool(evidence and evidence["trainable"]),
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
            if row["split"] == "development":
                row.update(delivery="unknown", reason="protected geometry overlap")
        if row["split"] == "development":
            row["execution"] = "complete" if row["inventory_complete"] else "unknown"
        if row["assignment_id"] in repeated:
            row["integrity_errors"].append("duplicated original response")
            row.update(sft_eligible=False, calls=0)
    return dict(
        schema="sceneexpert.success_trajectories.v1",
        base_sha256=behavior["base_sha256"],
        behavior_condition=behavior["condition"],
        trajectories=examples,
        ledger=outcomes,
        cross_table=cross_table([row for row in outcomes if row["split"] == "train"]),
        recoverable_fraction=reach_interval([row for row in outcomes if row["split"] == "train"]),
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
        counts=dict(Counter(row["delivery"] for row in outcomes if row["split"] == "train")),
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
