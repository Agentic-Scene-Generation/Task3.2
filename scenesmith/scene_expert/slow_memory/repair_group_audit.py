"""Read-only census of historical SDK replies, with no native credit or labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .repair_edits import _digest, _json_object
from .repair_event import historical_records, sdk_groups


def audit_history(root: Path, manifest: Path, sha256: str) -> dict:
    """Join returns by ID. SDK output order alone cannot prove execution order."""
    rows = []
    scenes = set()
    total = missing = moved = 0
    for path, pin, record in historical_records(root, manifest, sha256):
        scenes.add(path.parents[3])
        total += 1
        missing += int(not record.get("decision_id"))
        trace = record["agent_trace"]
        groups = sdk_groups(trace)
        outputs = {
            r["tool_call_id"]: _json_object(r["output"]) for r in trace["tool_results"]
        }
        inputs = {
            c["id"]: _json_object(c["function"]["arguments"])
            for c in trace["tool_calls"]
        }
        found = False
        for turn, calls in enumerate(groups):
            ids = [cid for cid, name, _ in calls if name == "move_furniture_tool"]
            if not ids:
                continue
            found = True
            kind = (
                "mixed"
                if len(ids) < len(calls)
                else "single" if len(ids) == 1 else "pure"
            )
            objects = [inputs[cid].get("object_id") for cid in ids]
            status = [outputs[cid].get("success") for cid in ids]
            reasons = ["no_native_step_chain"]
            if not record.get("decision_id"):
                reasons.append("missing_decision_id")
            if kind == "mixed":
                reasons.append("mixed_tools")
            if not all(objects):
                reasons.append("missing_object")
            if any(s is False for s in status):
                reasons.append("tool_failure")
            if any(type(s) is not bool for s in status):
                reasons.append("unknown_return")
            rows.append(
                dict(
                    record=pin,
                    turn=turn,
                    group=len(calls),
                    kind=kind,
                    n=len(ids),
                    distinct=len(set(filter(None, objects))),
                    missing=objects.count(None),
                    status=status,
                    errors=[
                        dict(ordinal=i, error_type=outputs[cid].get("error_type"))
                        for i, cid in enumerate(ids)
                        if status[i] is not True
                    ],
                    ordered_calls_sha256=_digest(calls),
                    result_sha256=[_digest(outputs[cid]) for cid in ids],
                    native_replay="ineligible",
                    reasons=reasons,
                )
            )
        moved += int(found)
    summary = {}
    for kind in ("single", "pure", "mixed", "all"):
        sub = [r for r in rows if kind == "all" or r["kind"] == kind]
        summary[kind] = dict(
            replies=len(sub),
            moves=sum(r["n"] for r in sub),
            multiple_objects=sum(r["distinct"] > 1 for r in sub),
            successes=sum(s is True for r in sub for s in r["status"]),
            failures=sum(s is False for r in sub for s in r["status"]),
            all_success=sum(all(s is True for s in r["status"]) for r in sub),
        )
    return dict(
        manifest_sha256=sha256,
        invocations=total,
        scene_paths=len(scenes),
        scene_names=len({p.name for p in scenes}),
        missing_decision_id=missing,
        with_move=moved,
        summary=summary,
        rows=rows,
        training_authorized=False,
        bank_write=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    print(
        json.dumps(
            audit_history(args.root, args.manifest, args.sha256), allow_nan=False
        )
    )
