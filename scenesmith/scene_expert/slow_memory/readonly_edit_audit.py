"""Audit no-edit coverage among eligible successful repair trajectories, after blind scoring."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from scenesmith.scene_expert.slow_memory.repair_edits import trajectory_edits
from scenesmith.scene_expert.slow_memory.success_trajectory import export, native_tool_results, original


def _room_observation(reply) -> dict | None:
    """Recognize the native successful SceneStateResult, keyed by unique object ID."""
    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except ValueError:
            return None
    if not isinstance(reply, dict) or reply.get("success") is not True:
        return None
    rows = reply.get("objects")
    count = reply.get("furniture_count")
    if not isinstance(rows, list) or type(count) is not int or len(rows) != count:
        return None
    objects = {}
    for row in rows:
        key = row.get("object_id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key or key in objects:
            return None
        for field in ("position_x", "position_y", "rotation_degrees"):
            value = row.get(field)
            if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
                return None
        objects[key] = row
    return objects


def _paired_returns(calls: list[dict], run: Path, case: str) -> dict:
    """Join a reply to the current SDK decision or to the wire turn that issued it."""
    # A later request can carry tool messages from earlier decisions with reused IDs.
    # Read sealed SDK results first, then use only observed continuations of this turn.
    results = native_tool_results([dict(decision_id=c["decision_id"], prompt=[]) for c in calls], run, case)
    for call in calls:
        decision = call["decision_id"]
        needed = {a["id"] for a in call["actions"] if (decision, a["id"]) not in results}
        if not needed:
            continue
        prefix = call["prompt"]
        for followup in calls:
            messages = followup["prompt"]
            n = len(prefix)
            if followup["decision_id"] != decision or len(messages) < n + 2 or messages[:n] != prefix:
                continue
            assistant = messages[n]
            if (assistant.get("role") != "assistant"
                    or assistant.get("tool_calls") != call["assistant"].get("tool_calls")
                    or (assistant.get("content") or "") != (call["assistant"].get("content") or "")):
                continue
            for message in messages[n + 1:]:
                if message.get("role") != "tool":
                    break
                cid = message.get("tool_call_id")
                if cid in needed:
                    key, value = (decision, cid), message.get("content")
                    if key in results and results[key] != value:
                        raise ValueError("conflicting tool replies for one issued turn")
                    results[key] = value
    return results


def audit_outcome(calls: list[dict], results: dict, run: Path, case: str, seals: dict, primary: str) -> str:
    """Refine an unknown only when all removed calls provably only read the room."""
    if primary != "unknown":
        return primary
    residual = []
    seen = set()
    observations = {}
    for call in calls:
        decision = call["decision_id"]
        actions = []
        for action in call["actions"]:
            key = (decision, action["id"])
            if key in seen:
                return "unknown"
            seen.add(key)
            if action["name"] != "get_current_scene_state":
                actions.append(action)
                continue
            snapshot = _room_observation(results.get(key))
            if action["arguments"] != {} or snapshot is None:
                return "unknown"
            if decision in observations and observations[decision] != snapshot:
                # Two different observations in one decision cannot certify an unchanged room.
                return "unknown"
            observations[decision] = snapshot
        residual.append(dict(call, actions=actions))
    if not observations:
        return "unknown"
    return trajectory_edits(residual, results, run, case, seals)


def audit(root: Path, plan: dict, review: dict) -> dict:
    """Keep the frozen export intact. Report the secondary count on its eligible denominator."""
    baseline = export(root, plan, review)
    assignments = {item["assignment_id"]: item for item in plan["assignments"]}
    rows = []
    for trajectory in baseline["trajectories"]:
        aid = trajectory["assignment_id"]
        primary = trajectory["edit_outcome"]
        outcome = primary
        if primary == "unknown":
            attempt = review["attempts"][aid]
            run = (root / attempt["launch"]["path"]).resolve().parent
            case = assignments[aid]["case_id"]
            calls = trajectory["calls"]
            seals = json.loads((run / "policy_exit.json").read_bytes())["application_artifact_sha256"][case]
            outcome = audit_outcome(calls, _paired_returns(calls, run, case), run, case, seals, primary)
        rows.append(dict(assignment_id=aid, family=trajectory["family"], primary=primary, audited=outcome))
    counts = Counter(row["audited"] for row in rows)
    return dict(scope="secondary_edit_coverage_in_eligible_successful_TRAIN_trajectories",
                assigned_train=len(baseline["ledger"]), eligible_trajectories=len(rows),
                eligible_families=baseline["eligible_families"],
                verified_edit_families=baseline["verified_edit_families"],
                primary_counts=baseline["eligible_edit_counts"],
                audited_counts={k: counts[k] for k in ("verified_edit", "no_edit", "unknown")}, rows=rows)


def main() -> None:
    """Read the same pinned cohort and independent review as the success-trajectory exporter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for key in ("plan", "review"):
        parser.add_argument("--" + key, required=True)
        parser.add_argument("--" + key + "-sha256", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = original(root, dict(path=args.plan, sha256=args.plan_sha256))
    review = original(root, dict(path=args.review, sha256=args.review_sha256))
    if review["allocation_sha256"] != args.plan_sha256:
        raise ValueError("review refers to another allocation")
    print(json.dumps(audit(root, plan, review), ensure_ascii=False))


if __name__ == "__main__":
    main()
