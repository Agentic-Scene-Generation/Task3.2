"""Reconcile SDK decisions with the owned Q8 worker, without exporting raw wire bodies."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from ..routing_dispatch import CAPTURE_SCHEMA
from .contract import (
    ALIAS,
    SCHEMA,
    STAGES,
    TEAM,
    check_request,
    digest,
    effort,
    identity,
    require,
    sha,
)
from .service import record


def resolved_roles(cfg: dict, se: dict, flags: dict) -> None:
    """Check all effective models including roles that might not fire on a given scene."""
    from scenesmith.scene_expert.natural_visit import baseline_stage_budget

    require(
        cfg["llm"]["model_id"] == ALIAS
        and cfg["openai"]["reasoning_provider"] == "qwen",
        "backbone or provider mismatch",
    )
    require(se["stage_budget"] == baseline_stage_budget(), "changed stage budget")
    require(
        all(
            flags[k]
            for k in (
                "task_compiler",
                "global_planner",
                "fast_memory_retrieval",
                "structured_llm",
                "slow_memory_capture",
            )
        )
        and not any(flags[k] for k in ("memory_writer", "repair"))
        and not se.get("behavior", {}).get("enabled")
        and cfg["experiment"]["scenebenchmark_critic"]["intent_compiler"]["enabled"],
        "component routing changed",
    )
    for stage in STAGES:
        agent = cfg[stage.removesuffix("_mounted") + "_agent"]
        llm = agent["openai"]
        memory = agent["session_memory"]
        require(
            llm["model"] == ALIAS
            and memory["summarization_model"] == ALIAS
            and llm.get("reasoning_provider", "qwen") == "qwen",
            f"{stage} role escaped Q8",
        )
        for role, value in {
            **llm["reasoning_effort"],
            "session_summary": memory["summarization_thinking"],
        }.items():
            expected = (
                effort(stage, role) if role in (*TEAM, "session_summary") else "off"
            )
            require(
                ("off" if value == "none" else value) == expected,
                f"{stage}/{role} effort drift",
            )


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _calls(reply: dict) -> list[str]:
    (choice,) = reply["choices"]
    message = choice["message"]
    calls = message.get("tool_calls") or []
    require(
        message["role"] == "assistant"
        and choice["finish_reason"] == ("tool_calls" if calls else "stop")
        and isinstance(calls, list)
        and all(
            call["type"] == "function"
            and isinstance(call["id"], str)
            and call["id"].strip()
            and call["function"]["name"]
            and isinstance(json.loads(call["function"]["arguments"]), dict)
            for call in calls
        ),
        "malformed assistant response",
    )
    return [call["id"] for call in calls]


def _collect(output: Path, case_id: str, session: dict) -> dict:
    """Require a one-to-one join, preserving failed attempts and conditional role gaps."""
    require(
        session == identity(session["session"], session["plan_sha256"]), "wrong session"
    )
    launch = _read(output / "policy_run_receipt.json")
    require(
        launch["schema_version"] == SCHEMA
        and launch["identity"] == session
        and launch["plan_sha256"] == session["plan_sha256"]
        and launch["dispatch_capture"]["schema_version"] == CAPTURE_SCHEMA
        and list(launch["dispatch_capture"]["cases_by_scene"].values()) == [case_id]
        and re.fullmatch(r"[A-Za-z0-9_-]+", case_id)
        and launch["arm"] == "base"
        and launch["worker_uid"]
        and launch["job_uid"],
        "unbound launch",
    )
    app = output / "application_dispatch" / case_id
    journal = output / "q8_private"

    def ids(root: Path, suffix: str) -> set[str]:
        return {p.name.removesuffix("." + suffix) for p in root.glob("*." + suffix)}

    requests = ids(app, "dispatch.json")
    decisions = ids(app, "decision_start.json")
    require(
        requests
        and decisions
        and all(re.fullmatch("[a-f0-9]{32}", rid) for rid in requests | decisions)
        and set(app.parent.iterdir()) == {app}
        and all(
            p.is_file() and p.resolve() == p
            for root in (app, journal)
            for p in root.iterdir()
        )
        and len(list(journal.iterdir())) == 3 * len(requests)
        and len(list(app.iterdir())) == 2 * (len(requests) + len(decisions))
        and not ids(journal, "failure.json")
        and decisions == ids(app, "decision_end.json")
        and requests
        == ids(app, "response.json")
        == ids(journal, "receipt.json")
        == ids(journal, "request.bin")
        == ids(journal, "response.bin"),
        "missing/failed attempts",
    )
    counts = Counter()
    observed = set()
    index = []
    services = set()
    for rid in requests:
        row = _read(app / f"{rid}.dispatch.json")
        received = _read(app / f"{rid}.response.json")
        entry = _read(journal / f"{rid}.receipt.json")
        raw = (journal / f"{rid}.request.bin").read_bytes()
        data = (journal / f"{rid}.response.bin").read_bytes()
        reply = json.loads(data)
        did = row["decision_id"]
        require(
            did in decisions
            and row["request_id"] == rid
            and row["case_id"] == received["case_id"] == case_id
            and all(entry[k] == v for k, v in row.items())
            and row["schema_version"] == CAPTURE_SCHEMA
            and (row["role"] == "calibration") == (case_id == "calibration"),
            "missing decision",
        )
        start, end = [
            _read(app / f"{did}.decision_{which}.json") for which in ("start", "end")
        ]
        for key in (
            "schema_version",
            "decision_id",
            "stage",
            "role",
            "event",
            "case_id",
            "plan_sha256",
            "job_uid",
            "worker_uid",
            "arm",
        ):
            require(
                start[key] == end[key] == row[key] == entry[key],
                "decision identity drift",
            )
        require(
            all(
                row[k] == launch[k]
                for k in ("plan_sha256", "job_uid", "worker_uid", "arm")
            )
            and start["state"] == "started"
            and end["state"] == "completed",
            "incomplete SDK decision",
        )
        stage, role = row["stage"], row["role"]
        check_request(json.loads(raw), stage, role)
        require(
            entry["identity"] == session
            and entry["request_id"] == received["request_id"] == rid
            and entry["observation_sha256"] == row["request_sha256"] == sha(raw)
            and type(entry["ordinal"]) is int
            and entry["response_sha256"] == received["response_sha256"] == sha(data)
            and received["http_status"] == 200
            and reply["model"] == entry["served_model"] == ALIAS
            and reply["id"]
            and reply["id"] == entry["response_id"]
            and entry["usage"] == reply.get("usage")
            and entry["timings"] == reply.get("timings"),
            "wire evidence changed",
        )
        services.add(entry["service_sha256"])
        observed.add(did)
        counts[f"{stage}/{role}"] += 1
        if role == "designer" and row["event"] == "request_design_change":
            counts["repair"] += 1
        index.append(
            {
                "ordinal": entry["ordinal"],
                "request_id": rid,
                "response_id": reply["id"],
                "http_status": 200,
                "served_model": reply["model"],
                "call_ids": _calls(reply),
                "dispatch_sha256": sha((app / f"{rid}.dispatch.json").read_bytes()),
                "http_receipt_sha256": sha((app / f"{rid}.response.json").read_bytes()),
                "start_sha256": sha((app / f"{did}.decision_start.json").read_bytes()),
                "end_sha256": sha((app / f"{did}.decision_end.json").read_bytes()),
                "wire_receipt_sha256": sha(
                    (journal / f"{rid}.receipt.json").read_bytes()
                ),
                "decision_id": did,
                "stage": stage,
                "role": role,
                "event": row["event"],
                "request_sha256": sha(raw),
                "response_sha256": sha(data),
                "receipt_sha256": digest(entry),
                "seconds": entry["seconds"],
                "usage": entry["usage"],
                "timings": entry["timings"],
            }
        )
    require(observed == decisions, "SDK decision without wire evidence")
    require(len(services) == 1, "mixed services")
    service = services.pop()
    require(service is None or re.fullmatch("[a-f0-9]{64}", service), "service seal")
    require(service or launch.get("source") != "natural", "simulation in natural visit")
    index.sort(key=lambda r: r["ordinal"])
    calls = set()
    for i, item in enumerate(index):
        require(item["ordinal"] == i, "missing or duplicate gateway ordinal")
        for cid in item["call_ids"]:
            key = item["decision_id"], cid
            require(key not in calls, "duplicate tool call in decision")
            calls.add(key)
    order_sha = None
    if "q4_visit" in launch:
        from ..slow_memory.visit_receipts import identity as visit_identity

        raw_order = (output / "q4_order.json").read_bytes()
        order = json.loads(raw_order)
        order_sha = sha(raw_order)
        fields = (
            "ordinal",
            "request_sha256",
            "response_sha256",
            "response_id",
            "http_status",
        )
        require(
            order["identity"] == session
            and visit_identity(order) == visit_identity(launch)
            and order["requests"] == [{k: item[k] for k in fields} for item in index],
            "service order or attempt mismatch",
        )
    expected = {"calibration/calibration"}
    if case_id != "calibration":
        expected = {f"{stage}/{role}" for stage in STAGES for role in TEAM}
        expected.update(("task_compiler/task_compiler", "scene/intent_compiler"))
        expected.update(f"{stage}/global_planner" for stage in STAGES)
    missing = sorted(expected - set(counts))
    report = {
        "schema_version": "scenersi.q4.ordered.v1",
        "identity": session,
        "case_id": case_id,
        "launch_sha256": sha((output / "policy_run_receipt.json").read_bytes()),
        "order_sha256": order_sha,
        "service_sha256": service,
        "offline": service is None,
        "requests": len(requests),
        "decisions": len(decisions),
        "retries_or_followups": len(requests) - len(decisions),
        "counts": dict(counts),
        "missing": missing,
        "disabled": ["memory_writer", "outer_repair", "behavior_planner"],
        "conditional": {
            r: sum(n for k, n in counts.items() if k.split("/")[-1] == r)
            for r in ("session_summary", "scene_analyzer", "repair")
        },
        "memory_retrieval": (
            "frozen_bge_m3" if case_id != "calibration" else "not_applicable"
        ),
        "pairing": "isolated_inference_only",
        "training_eligible": False,
        "index": index,
    }
    if "fixture_use" in launch:
        from .use import fixture_fields
        require(launch["source"] == "engineering_control" and service is None
                and sha((output / "visit_plan.json").read_bytes()) == launch["plan_sha256"],
                "rehearsal cannot be a production receipt")
        fixture = fixture_fields(_read(output / "visit_plan.json"))
        require(launch["fixture_use"] == fixture, "unbound rehearsal")
        report.update(fixture)
    if "use_sha256" in launch:
        from .use import permission
        plan = _read(output / "visit_plan.json")
        use = permission(plan)
        require(sha((output / "visit_plan.json").read_bytes()) == launch["plan_sha256"]
                and launch["use"] == use["use"] and launch["use_sha256"] == use["use_sha256"]
                and launch["source"] == use["use"]["source"] and service is not None,
                "missing or changed pre-execution use")
        report.update(use)
    return report


def reconcile(
    output: Path, case_id: str, session: dict, *, offline: bool = False
) -> dict:
    """Seal a single Worker inventory. Partial roles are for offline fixtures only."""
    report = _collect(output.resolve(), case_id, session)
    record(output / "worker_inventory.json", report)
    if offline:
        require(report["offline"], "live evidence in offline fixture")
    else:
        require(not report["missing"], f"unobserved Q8 roles {report['missing']}")
    return report


def read_ordered(
    output: Path,
    case_id: str,
    session: dict,
    *,
    inventory_sha256: str,
    ledger: list[dict],
    offline: bool = False,
    service_receipt: Path | None = None,
) -> list[dict]:
    """Rebuild from original bytes. The caller supplies external seals and execution order."""
    output = output.resolve()
    inventory = output / "worker_inventory.json"
    require(inventory.resolve() == inventory, "redirected inventory")
    raw = inventory.read_bytes()
    require(sha(raw) == inventory_sha256, "Worker inventory seal mismatch")
    report = _collect(output, case_id, session)
    require(
        digest(report) == digest(json.loads(raw)) and report["offline"] is offline,
        "changed Worker evidence or wrong service mode",
    )
    if not offline:
        require(
            service_receipt is not None and not report["missing"], "incomplete live run"
        )
        service = service_receipt.read_bytes()
        require(
            sha(service) == report["service_sha256"]
            and json.loads(service)["identity"] == session,
            "wrong owned service",
        )
    keys = (
        "decision_id",
        "request_id",
        "stage",
        "role",
        "event",
        "request_sha256",
        "response_sha256",
        "call_ids",
    )
    require(
        len(ledger) == len(report["index"])
        and all(
            all(key in row and row[key] == item[key] for key in keys)
            for row, item in zip(ledger, report["index"], strict=True)
        ),
        "ordered execution ledger mismatch",
    )
    return report["index"]
