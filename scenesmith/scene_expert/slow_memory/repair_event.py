"""Recover one sealed furniture invocation for offline review. Never write to a bank."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from scenesmith.scene_expert.group_accounting import MUTATIONS
from scenesmith.scene_expert.prospective_sources import verified_bytes

from .repair_boundaries import SCHEMA, asset_hashes, check_spec
from .repair_edits import _digest, action_outcome
from .repair_wire import native_tool_results
from .success_trajectory import reviewed_calls
from .visit_receipts import CHECKPOINT_SCHEMA, SUFFIX, identity, state_path


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def sdk_groups(trace: dict) -> list[list[tuple]]:
    """Preserve even text-only turns. A duplicate ID invalidates the decision."""

    def action(cid: str, fn: dict) -> tuple:
        args = fn["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        _require(
            isinstance(cid, str) and bool(cid) and isinstance(args, dict),
            "invalid SDK call",
        )
        return cid, fn["name"], _digest(args)

    groups = [
        [action(x["call_id"], x) for x in r["output"] if x["type"] == "function_call"]
        for r in trace["raw_responses"]
    ]
    flat = [action(x["id"], x["function"]) for x in trace["tool_calls"]]
    ids = [a[0] for a in flat]
    _require(
        groups
        and [a for group in groups for a in group] == flat
        and len(ids) == len(set(ids))
        and Counter(ids) == Counter(x["tool_call_id"] for x in trace["tool_results"]),
        "conflicting SDK groups or returns",
    )
    return groups


def history_counts(root: Path, manifest: Path, sha256: str) -> dict:
    """Check grouping only, without inventing HTTP turns or adopted states."""
    counts = Counter()
    for ref in json.loads(verified_bytes(manifest, sha256))["rows"]:
        path = (root / ref["path"]).resolve()
        _require(
            path.is_relative_to(root.resolve()), "historical reference outside root"
        )
        row = json.loads(verified_bytes(path, ref["sha"]))
        _require(
            (row["stage"], row["agent_role"], row["event"])
            == ("furniture", "designer", "request_design_change"),
            "foreign historical role",
        )
        counts["invocations"] += 1
        counts["missing_decision_id"] += int(not row.get("decision_id"))
        try:
            groups = sdk_groups(row["agent_trace"])
        except (KeyError, ValueError, TypeError):
            counts["ambiguous"] += 1
            continue
        counts["aligned"] += 1
        for group in groups:
            moves = sum(name == "move_furniture_tool" for _, name, _ in group)
            counts["moves"] += moves
            counts["move_turns"] += int(moves > 0)
            counts["multi_tool_move_turns"] += int(moves > 0 and len(group) > 1)
    return dict(counts)


def delivery_audit(
    bank: dict,
    selections: list | None,
    delivery: dict | None,
    prompt: list,
    accepted: list | None = None,
) -> dict:
    """Count only the new instruction. History and a previous delivery do not qualify."""
    admitted = {
        (k, i, v["content_hash"])
        for k, rows in bank["records"].items()
        for i, v in rows.items()
    }

    def key(row: dict) -> tuple:
        return row["memory_type"], row["memory_id"], row["content_hash"]

    candidates = None if selections is None else {key(s) for s in selections}
    rows = (delivery or {}).get("decisions", [])
    text = (delivery or {}).get("text", "")
    content = (
        prompt[-1].get("content")
        if prompt and prompt[-1].get("role") == "user"
        else None
    )
    parts = (
        [content]
        if isinstance(content, str)
        else [p.get("text", "") for p in content or [] if p.get("type") == "text"]
    )
    copies = sum(p.count(text) for p in parts) if text else 0
    keys = [key(r) for r in rows]
    observed = [key(r) for r in rows if r["decision"] == "delivered"]
    approved = {key(r): r["text"] for r in accepted or []}
    fragments = [approved.get(k) for k in observed]
    joined = (
        candidates is not None
        and set(keys) == set(approved)
        and len(approved) == len(accepted or [])
        and set(keys) <= candidates <= admitted
        and len(set(keys)) == len(keys)
        and all(fragment and text.count(fragment) == 1 for fragment in fragments)
        and len(set(fragments)) == len(fragments)
    )
    return dict(
        admitted=sorted(admitted),
        stage_candidates=sorted(candidates) if candidates is not None else None,
        decisions=rows,
        stage_accepted=sorted(approved),
        block_copies=copies,
        source_join=joined,
        delivered=observed if observed and copies == 1 and joined else [],
        effect=None,
    )


def read_event(run: Path, terminal_sha256: str, decision_id: str) -> dict:
    """Require a caller-pinned terminal and independent server-to-SDK correspondence."""
    run = run.resolve()
    terminal = json.loads(verified_bytes(run / "policy_exit.json", terminal_sha256))
    data = (run / "policy_run_receipt.json").read_bytes()
    launch = json.loads(data)
    _require(
        all(terminal.get(k) == v for k, v in launch.items())
        and "startup_error" not in terminal
        and type(terminal["process_exit_code"]) is int,
        "visit identity or incomplete termination",
    )
    plan = json.loads(verified_bytes(run / "visit_plan.json", launch["plan_sha256"]))
    spec = launch["repair_observation"]
    check_spec(spec)
    case = launch["target"]["case_id"]
    _require(
        plan["repair_observation"] == spec
        and all(plan[k] == launch[k] for k in ("assignment_id", "attempt_id"))
        and re.fullmatch("[a-zA-Z0-9_-]+", case)
        and re.fullmatch("[0-9a-f]{32}", decision_id),
        "unassigned observation",
    )
    seals = terminal["application_artifact_sha256"][case]

    def sealed(name: str) -> dict:
        path = (run / name).resolve()
        _require(path.is_relative_to(run), "foreign receipt")
        return json.loads(verified_bytes(path, seals[name]))

    dispatch = f"application_dispatch/{case}/{decision_id}"
    start = sealed(dispatch + ".decision_start.json")
    end = sealed(dispatch + ".decision_end.json")
    scope = dict(
        case_id=case,
        decision_id=decision_id,
        stage="furniture",
        role="designer",
        event="request_design_change",
    )
    _require(
        start["state"] == "started"
        and end == dict(start, state="completed")
        and all(start[k] == v for k, v in scope.items())
        and all(
            start[k] == launch[k]
            for k in ("plan_sha256", "arm", "job_uid", "worker_uid")
        ),
        "unfinished or foreign decision",
    )
    phases = ("before", "runner", "adopted")
    frames = {
        p: sealed(f"repair_boundaries/{case}/{decision_id}.{p}.json") for p in phases
    }
    first = frames["before"]
    room = (run / launch["native_scene"] / first["room"]).resolve()
    _require(
        room.is_relative_to(run) and not first["requests"] and first["rollbacks"] == 0,
        "invalid start",
    )
    for phase, frame in frames.items():
        expected = dict(
            schema=SCHEMA,
            phase=phase,
            **identity(launch),
            **scope,
            **{k: first[k] for k in ("room", "room_id", "room_type")},
        )
        _require(
            all(frame[k] == v for k, v in expected.items())
            and type(frame["rollbacks"]) is int
            and frame["rollbacks"] >= 0
            and frame["assets"] == asset_hashes(room, frame["state"]),
            "boundary or asset mismatch",
        )
    checkpoint = sealed("worker_states/returned.json")
    path = state_path(run, launch, "returned", run / checkpoint["path"])
    _require(
        checkpoint["schema"] == CHECKPOINT_SCHEMA
        and checkpoint["stage"] == "returned"
        and identity(checkpoint) == identity(launch)
        and path == room / SUFFIX["returned"],
        "foreign returned scene",
    )
    returned = json.loads(verified_bytes(path, checkpoint["sha256"]))
    _require(
        checkpoint["assets"] == asset_hashes(room, returned), "returned asset drift"
    )
    frames["returned"] = dict(state=returned, assets=checkpoint["assets"])

    allocation = dict(
        case_id=case,
        launch_plan_sha256=launch["plan_sha256"],
        assignment_id=plan["assignment_id"],
        attempt_id=plan["attempt_id"],
        policy_sha256=plan["behavior_policy"]["sha256"],
    )
    inventory = "worker_inventory.json"
    refs = dict(
        launch=dict(
            path="policy_run_receipt.json", sha256=hashlib.sha256(data).hexdigest()
        ),
        worker_inventory=dict(path=inventory, sha256=seals[inventory]),
    )
    calls = [
        c
        for c in reviewed_calls(run, allocation, refs, launch["repair_policy"])
        if c["decision_id"] == decision_id
    ]
    ids = [c["request_id"] for c in calls]
    _require(
        ids
        and ids == frames["runner"]["requests"] == frames["adopted"]["requests"]
        and frames["runner"]["rollbacks"] == 0,
        "request order, retry or missing response",
    )
    (payload,) = [
        sealed(n)
        for n in seals
        if "/llm_payloads/" in n and n.endswith(f"_{decision_id}.json")
    ]
    _require(
        payload["decision_id"] == decision_id
        and payload["agent_role"] == scope["role"]
        and payload["event"] == scope["event"]
        and payload["stage"] == scope["stage"]
        and not payload.get("error")
        and (payload.get("context_snapshot") or {}).get("memory_delivery")
        == first["delivery"],
        "conflicting SDK decision",
    )
    groups = sdk_groups(payload["agent_trace"])
    _require(
        groups
        == [
            [(a["id"], a["name"], _digest(a["arguments"])) for a in c["actions"]]
            for c in calls
        ],
        "SDK and HTTP groups disagree",
    )
    results = native_tool_results(calls, run, case)
    edits = []
    for call in calls:
        for a in call["actions"]:
            result = results[(decision_id, a["id"])]
            if a["name"] in MUTATIONS:
                row = sealed(f"{dispatch}.{_digest(a['id'])}.edit.json")
                _require(row["decision_id"] == decision_id, "foreign edit")
                edits.append(
                    dict(action=a, status=action_outcome(a, result, row), witness=row)
                )
    selections = None
    trace_sha = terminal["case_artifact_sha256"][case].get("trace")
    if trace_sha:
        trace_path = (run / launch["native_trace"]).resolve()
        _require(trace_path.is_relative_to(run), "foreign trace")
        trace = json.loads(verified_bytes(trace_path, trace_sha))
        stages = [s for s in trace["stages"] if s["stage"] == "furniture"]
        if len(stages) == 1:
            selections = (stages[0].get("memory_pack") or {}).get("selections")
    fast = delivery_audit(
        sealed("bank_admission.json"),
        selections,
        first["delivery"],
        calls[0]["prompt"],
        first.get("accepted"),
    )
    return dict(
        event_id=_digest([terminal_sha256, decision_id]),
        decision_id=decision_id,
        spec=spec,
        target=launch["target"],
        source=launch["source"],
        policy=launch["repair_policy"],
        room=room,
        frames=frames,
        hashes={k: _digest(f["state"]) for k, f in frames.items()},
        calls=calls,
        edits=edits,
        fast=fast,
        results=results,
        training_authorized=False,
        bank_write=False,
    )
