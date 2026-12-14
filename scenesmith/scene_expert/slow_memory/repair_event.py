"""Recover one sealed furniture invocation for offline review. Never write to a bank."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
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


def historical_records(
    root: Path, manifest: Path, sha256: str
) -> Iterator[tuple[Path, str, dict]]:
    """Read each pinned SDK invocation once. Never infer a missing decision ID."""
    seen = set()
    for ref in json.loads(verified_bytes(manifest, sha256))["rows"]:
        _require(ref["sha"] not in seen, "repeated historical payload")
        seen.add(ref["sha"])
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
        yield path, ref["sha"], row


def history_counts(root: Path, manifest: Path, sha256: str) -> dict:
    """Check grouping only, without inventing HTTP turns or adopted states."""
    counts = Counter()
    for _, _, row in historical_records(root, manifest, sha256):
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


def text_parts(messages: list) -> list[str]:
    """Include all delivered text parts, including multipart histories."""
    parts = []
    for msg in messages:
        body = msg.get("content")
        if isinstance(body, str):
            parts.append(body)
        elif isinstance(body, list):
            parts.extend(
                p["text"]
                for p in body
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
    return parts


def delivery_audit(
    bank: dict,
    selections: list | None,
    delivery: dict | None,
    prompt: list,
    accepted: list | None = None,
    *,
    prior: list | None = None,
    history_complete: bool = True,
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
    current = bool(prompt and prompt[-1].get("role") == "user")
    parts = text_parts(prompt[-1:]) if current else []
    history = text_parts(prompt[:-1] if current else prompt)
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
    delivered, repeated, unknown, exposures = [], [], [], []
    for k in observed:
        fragment = approved.get(k)
        if not joined:
            unknown.append(k)
            continue
        new = sum(p.count(fragment) for p in parts)
        old = sum(p.count(fragment) for p in history)
        complete = history_complete
        for receipt in prior or []:
            hits = [
                i
                for i in receipt
                if key(i) == k and i["text_sha256"] == _digest(fragment)
            ]
            if len(hits) != 1:
                complete = False
            else:
                old += hits[0]["copies"]
        exposures.append(dict(key=k, prior_seen=old > 0, current_copies=new))
        if new and (old or new > 1):
            repeated.append(k)
        elif not complete:
            unknown.append(k)
        elif new == 1 and copies == 1:
            delivered.append(k)
    return dict(
        admitted=sorted(admitted),
        stage_candidates=sorted(candidates) if candidates is not None else None,
        decisions=rows,
        stage_accepted=sorted(approved),
        block_copies=copies,
        source_join=joined,
        block_delivered=copies > 0,
        exposures=exposures,
        repeated=repeated,
        unknown=unknown,
        first_unique=delivered,
        delivered=delivered,
        effect=None,
    )


def recover_turns(
    first: dict, runner: dict, cuts: list, calls: list, edits: list
) -> list:
    """Link each full reply to the next pre-request frame or the Runner endpoint."""
    from .repair_index import apply

    frame = {k: first[k] for k in ("state", "assets")}
    _require(len(cuts) == len(calls) + 1, "incomplete reply chain")
    turns = []
    for n, cut in enumerate(cuts):
        after = apply(frame, cut["patch"])
        _require(cut["ordinal"] == n and cut["overlap"] is False, "overlapping request")
        actions = calls[n - 1]["actions"] if n else []
        ids = [a["id"] for a in actions]
        _require(
            len(ids) == len(set(ids)) and ids == cut["completed"],
            "outstanding or foreign tool, duplicate or reordered execution",
        )
        writes = [e for e in edits if e["action"]["id"] in ids]
        _require(
            [e["action"] for e in writes]
            == [a for a in actions if a["name"] in MUTATIONS],
            "unwitnessed write",
        )
        if not writes:
            _require(after == frame, "unobserved state change")
        if n:
            turns.append(
                dict(
                    call=calls[n - 1],
                    before=frame,
                    runner=after,
                    edits=writes,
                    completed=cut["completed"],
                    overlap=cut["overlap"],
                )
            )
        frame = after
    _require(frame == {k: runner[k] for k in frame}, "runner drift")
    return turns


def first_exposures(rows: list[dict], accepted: list, admitted: list) -> list[dict]:
    """Count a first delivery once, keeping historical copies and gaps explicit."""
    result = []
    for item in accepted:
        key = tuple(item[k] for k in ("memory_type", "memory_id", "content_hash"))
        first = None
        history = []
        complete = bool(
            rows
            and rows[0]["event"] == "request_initial_design"
            and key in admitted
            and item["text"]
        )
        for row in rows:
            hits = [
                r
                for r in row["items"]
                if (r["memory_type"], r["memory_id"], r["content_hash"]) == key
                and r["text_sha256"] == _digest(item["text"])
            ]
            if len(hits) != 1 or not row["served"]:
                complete = False
                continue
            copies = hits[0]["copies"]
            new = hits[0].get("current_copies")
            if type(copies) is not int or copies < 0:
                complete = False
            elif copies:
                if first:
                    history.append(row["request_id"])
                elif complete and copies == 1 and type(new) is int and new == 1:
                    first = dict(event=row["event"], request_id=row["request_id"])
                else:
                    complete = False
        result.append(
            dict(
                key=key,
                first=first,
                later=history,
                complete=complete,
                status="seen" if first else "absent" if complete else "unknown",
            )
        )
    return result


def decision_order(calls: list[dict], starts: set[str], ends: set[str]) -> list[str]:
    """Require contiguous Worker request groups and a closed decision census."""
    from itertools import groupby

    ids = [c["request_id"] for c in calls]
    groups = [k for k, _ in groupby(c["decision_id"] for c in calls)]
    _require(
        ids
        and len(set(ids)) == len(ids)
        and len(set(groups)) == len(groups)
        and set(groups) == starts == ends,
        "incomplete or interleaved repairs",
    )
    return groups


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
    inventory_calls = reviewed_calls(run, allocation, refs, launch["repair_policy"])
    calls = [c for c in inventory_calls if c["decision_id"] == decision_id]
    order = [decision_id]
    if "semantics" in spec:
        from .repair_policy import target

        def census(boundary: str) -> set[str]:
            found = set()
            for name in seals:
                if name.startswith(f"application_dispatch/{case}/") and name.endswith(
                    f".decision_{boundary}.json"
                ):
                    item = sealed(name)
                    if target(item["stage"], item["role"], item["event"]):
                        did = item["decision_id"]
                        _require(
                            name
                            == f"application_dispatch/{case}/{did}.decision_{boundary}.json",
                            "foreign decision marker",
                        )
                        found.add(did)
            return found

        order = decision_order(inventory_calls, census("start"), census("end"))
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
                prefix = f"q4_edits/{case}/{decision_id}" if "q4_visit" in launch else dispatch
                row = sealed(f"{prefix}.{_digest(a['id'])}.edit.json")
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
    prior = []
    stage_rows = []
    complete = False
    turns = []
    pairs = {}
    binding = {}
    if "semantics" in spec:
        from .repair_index import bind, candidates, first_pair

        prefix = f"repair_boundaries/{case}/"
        semantic = sealed(prefix + "semantics.json")
        contract = semantic["contract"]
        if "contract_sha256" in semantic or any(
            "grounding" in row for row in spec["semantics"].values()
        ):
            _require(semantic["contract_sha256"] == _digest(contract), "contract drift")
        binding = bind(spec, contract)
        _require(
            identity(semantic) == identity(launch)
            and binding == semantic["bindings"]
            and spec["prompt_sha256"] == launch["target"]["prompt_sha256"]
            and semantic["observed_ns"] < first["observed_ns"],
            "foreign semantic contract",
        )
        cuts = [
            sealed(prefix + decision_id + "." + rid + ".cut.json")
            for rid in ids + ["end"]
        ]
        _require(
            all(
                identity(c) == identity(launch)
                and all(c[k] == v for k, v in scope.items())
                for c in cuts
            ),
            "foreign cut",
        )
        turns = recover_turns(first, frames["runner"], cuts, calls, edits)
        # The Runner snapshots its state before emitting the matching end cut.
        times = [
            f["observed_ns"]
            for f in [first, *cuts[:-1], frames["runner"], cuts[-1], frames["adopted"]]
        ]
        _require(
            all(a < b for a, b in zip(times, times[1:])), "nonmonotone boundary order"
        )
        for turn in turns:
            for k in ("before", "runner"):
                frame = turn[k]
                _require(
                    frame["assets"] == asset_hashes(room, frame["state"]),
                    "reply asset drift",
                )
                _require(
                    frame["state"]["metadata"].get("scenebenchmark_intent_contract")
                    == contract,
                    "compiled contract changed",
                )
        history = []
        seen_initial = False
        complete = True
        reached = False
        worker = sealed(inventory)
        requests = worker["index"] if "q4_visit" in launch else worker["requests"]
        for r in requests:
            rid = r["request_id"]
            row = sealed(f"application_dispatch/{case}/{rid}.dispatch.json")
            if (row["stage"], row["role"]) != ("furniture", "designer"):
                continue
            name = prefix + rid + ".exposure.json"
            reached |= rid == ids[0]
            stage_rows.append(
                dict(
                    request_id=rid,
                    event=row["event"],
                    items=[],
                    served=r["http_status"] == 200,
                )
            )
            if name not in seals:
                complete = False
                continue
            receipt = sealed(name)
            _require(
                identity(receipt) == identity(launch)
                and all(
                    receipt[k] == row[k]
                    for k in ("request_id", "request_sha256", "decision_id")
                ),
                "foreign exposure",
            )
            stage_rows[-1]["items"] = receipt["items"]
            if reached:
                continue
            if row["event"] == "request_initial_design":
                seen_initial = True
            prior.append(receipt["items"])
        for name in seals:
            if name.startswith(prefix) and not name.endswith("semantics.json"):
                item = sealed(name)
                _require(
                    identity(item) == identity(launch), "foreign visibility history"
                )
                history.append((item["observed_ns"], item["visible"]))
        visible = [v for _, v in sorted(history, key=lambda x: x[0])]
        visible.append(candidates(spec, returned))
        for alias, cid in binding.items():
            if cid:
                pairs[cid] = None
            if cid and seen_initial and complete:
                try:
                    pairs[cid] = first_pair(visible, alias)
                except ValueError:
                    pairs[cid] = None
        spec = dict(
            spec,
            constraints={
                cid: spec["constraints"][k] for k, cid in binding.items() if cid
            },
        )
        complete = complete and seen_initial
    fast = delivery_audit(
        sealed("bank_admission.json"),
        selections,
        first["delivery"],
        calls[0]["prompt"],
        first.get("accepted"),
        prior=prior,
        history_complete=complete,
    )
    fast["stage_first_exposures"] = first_exposures(
        stage_rows, first.get("accepted") or [], fast["admitted"]
    )
    return dict(
        event_id=_digest([terminal_sha256, decision_id]),
        decision_id=decision_id,
        decision_order=order,
        spec=spec,
        target=launch["target"],
        source=launch["source"],
        policy=launch["repair_policy"],
        room=room,
        frames=frames,
        hashes={k: _digest(f["state"]) for k, f in frames.items()},
        calls=calls,
        edits=edits,
        turns=turns,
        pairs=pairs,
        bindings=binding,
        fast=fast,
        results=results,
        training_authorized=False,
        bank_write=False,
    )
