"""Reconcile SDK decisions with the owned Q8 worker, without exporting raw wire bodies."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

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


def reconcile(output: Path, case_id: str, session: dict) -> dict:
    """Require a one-to-one join, preserving failed attempts and conditional role gaps."""
    require(
        session == identity(session["session"], session["plan_sha256"]), "wrong session"
    )
    launch = _read(output / "policy_run_receipt.json")
    require(
        launch["schema_version"] == SCHEMA and launch["identity"] == session,
        "unbound launch",
    )
    app = output / "application_dispatch" / case_id
    journal = output / "q8_private"
    ids = lambda root, suffix: {p.name.split(".")[0] for p in root.glob("*." + suffix)}
    requests = ids(app, "dispatch.json")
    decisions = ids(app, "decision_start.json")
    require(
        requests
        and decisions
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
    for rid in sorted(requests):
        row = _read(app / f"{rid}.dispatch.json")
        received = _read(app / f"{rid}.response.json")
        entry = _read(journal / f"{rid}.receipt.json")
        raw = (journal / f"{rid}.request.bin").read_bytes()
        data = (journal / f"{rid}.response.bin").read_bytes()
        reply = json.loads(data)
        did = row["decision_id"]
        require(
            did in decisions and row["request_id"] == rid and row["case_id"] == case_id,
            "missing decision",
        )
        start, end = [
            _read(app / f"{did}.decision_{which}.json") for which in ("start", "end")
        ]
        for key in (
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
            and entry["request_sha256"] == row["request_sha256"] == sha(raw)
            and entry["response_sha256"] == received["response_sha256"] == sha(data)
            and received["http_status"] == 200
            and reply["model"] == entry["served_model"] == ALIAS
            and reply["id"] == entry["response_id"],
            "wire evidence changed",
        )
        observed.add(did)
        counts[f"{stage}/{role}"] += 1
        if role == "designer" and row["event"] == "request_design_change":
            counts["repair"] += 1
        index.append(
            {
                "request_id": rid,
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
    expected = {"calibration/calibration"}
    if case_id != "calibration":
        expected = {f"{stage}/{role}" for stage in STAGES for role in TEAM}
        expected.update(("task_compiler/task_compiler", "scene/intent_compiler"))
        expected.update(f"{stage}/global_planner" for stage in STAGES)
    missing = sorted(expected - set(counts))
    report = {
        "identity": session,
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
    record(output / "worker_inventory.json", report)
    require(not missing, f"unobserved Q8 roles {missing}")
    return report
