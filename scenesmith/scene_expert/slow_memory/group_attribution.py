"""Conservative single-action attribution for v10 native Pareto pairs."""

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.memory.placement_execution import (
    DesignerAudit,
    furniture_mutations,
)


def executed_first_action(payload: dict) -> tuple[str, dict]:
    """Require exactly one actual mutation and one provider response before scoring."""
    trace = payload["agent_trace"]
    responses = trace["raw_responses"]
    if len(responses) != 1:
        raise ValueError("first action is confounded by subsequent model responses")
    raw = [x for x in responses[0]["output"] if x.get("type") == "function_call"]
    actions, complete = furniture_mutations(DesignerAudit("", "", payload))
    if (
        len(raw) != 1
        or len(trace["tool_calls"]) != 1
        or not complete
        or len(actions) != 1
        or raw[0].get("call_id") != actions[0].call_id
        or raw[0].get("name") != actions[0].tool_name
    ):
        raise ValueError("missing single executed first furniture action")
    args = raw[0]["arguments"]
    args = json.loads(args) if isinstance(args, str) else args
    if args != actions[0].arguments:
        raise ValueError("provider action differs from the executed arguments")
    return actions[0].tool_name, args


def validate_attribution(pair, spec: dict) -> None:
    """Extend existing Pareto, frozen family, media and token checks on the same rows."""
    from scenesmith.scene_expert.group_evidence import endpoint
    from scenesmith.scene_expert.slow_memory.paired import read_json, digest
    from scenesmith.scene_expert.slow_memory.paired_scoring import (
        validate_scoring_proof,
    )
    from scenesmith.scenebenchmark_critic.core.surround import RULE

    if spec.get("rule") != RULE or not spec.get("protected_checks"):
        raise ValueError(
            "group attribution requires a frozen rule and protection criteria"
        )
    originals = pair.provenance["native_originals"]
    wires, actions, groups = [], [], []
    for side in ("chosen", "rejected"):
        ref = originals[side]
        slot = Path(ref["trajectory_path"]).resolve().parent.parent
        groups.append(slot.parent)
        data = (slot / "candidate_payload.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != json.loads(
            (slot / "result.json").read_bytes()
        ).get("candidate_payload_sha256"):
            raise ValueError("missing candidate payload fingerprint for attribution")
        result = read_json(slot / "result.json")
        raw = read_json(slot / "raw_state.json")
        if result.get("status") != "completed" or result.get(
            "raw_state_hash"
        ) != digest(raw):
            raise ValueError("group local endpoint differs from its native receipt")
        validate_scoring_proof(slot, result)
        outcome = endpoint(read_json(slot / "report.json"), raw, spec)
        if outcome["target"] != {"chosen": "pass", "rejected": "fail"}[side] or (
            outcome["physics"] != "pass"
            or any(x != "pass" for x in outcome["protected"].values())
        ):
            raise ValueError(
                "local outcomes do not isolate the group relation with intact protections"
            )
        wires.append(json.loads((slot / "first_request.json").read_bytes()))
        actions.append(executed_first_action(json.loads(data)))
    if groups[0] != groups[1] or wires[0] != wires[1]:
        raise ValueError(
            "attribution requires the same native prestate and entire ordered request"
        )
    if actions[0] == actions[1]:
        raise ValueError("first actions are identical after argument normalization")
