"""Recovery of an attributable Q4 reply reference. This module never emits training text."""

from pathlib import Path
import json
import re
from .contract import ALIAS, digest, require, file_sha
from .use import permission
from ..replay_provenance import bound_json
from ..slow_memory.repair_group import checked_steps
from ..slow_memory.repair_policy import target


def collection_evidence(
    root: Path,
    run: Path,
    pin: str,
    plan: dict,
    launch: dict,
    inventory: dict,
    packet: dict,
) -> dict:
    """Require the exact pre-authorized collection, independently sealed outside the run."""
    from ..slow_memory.success_trajectory import (
        reviewed_calls,
        visit_evidence,
        role_reach,
    )

    from .use import reviewable

    use = permission(plan)
    require(
        reviewable(
            packet,
            launch,
            launch["repair_policy"],
            inventory,
            json.loads((run / "approval.json").read_bytes()),
        ),
        "restricted use in collection evidence",
    )
    require(
        use["use"]["purpose"] == "candidate_collection"
        and inventory["offline"] is False
        and launch["source"] == "natural"
        and packet["use_sha256"] == use["use_sha256"]
        and packet["allowed_consumers"] == ["qwen_reply_review"]
        and packet["blind"] is True
        and packet["terminal_sha256"] == pin,
        "not an independently reviewed collection",
    )
    for ref in packet["readings"]:
        reading = bound_json(root, ref, "blind Q4 review")
        require(
            reviewable(reading)
            and reading["blind"] is True
            and reading["use_sha256"] == use["use_sha256"]
            and reading["terminal_sha256"] == pin,
            "foreign reading",
        )
    item = json.loads((run / "assigned_first_visit.json").read_bytes())
    require(
        reviewable(item)
        and item["split"] == "train"
        and item["provenance"] == "natural"
        and item["use"] == use["use"]
        and item["use_sha256"] == use["use_sha256"],
        "wrong collection split",
    )
    decision = dict(
        launch=dict(path="policy_run_receipt.json", sha256=inventory["launch_sha256"]),
        worker_inventory=dict(
            path="worker_inventory.json", sha256=packet["worker_inventory_sha256"]
        ),
        terminal=dict(path="policy_exit.json", sha256=pin),
    )
    calls = reviewed_calls(run, item, decision, launch["repair_policy"])
    evidence = visit_evidence(
        run,
        run,
        launch,
        item,
        decision,
        inventory,
        calls,
        role_reach(run, launch, item["case_id"])[1],
    )
    require(
        evidence["complete"] and evidence["splits"] == [] and not evidence["trainable"],
        "incomplete collection",
    )
    return use


def reply_reference(
    use: dict,
    inventory: dict,
    sample: dict,
    readers: tuple,
    findings: tuple,
    cid: str,
    replay_sha256: str,
    geometry: str,
    excluded: list,
    terminal_sha256: str,
) -> dict:
    """Reduce a verified, independently replayed decision to one indivisible reference."""
    from ..slow_memory.reviewed_reply import eligibility

    fixture = inventory["offline"] is True
    binding = use["use"]
    require(
        binding["purpose"] == "candidate_collection"
        and binding["split"] == "train"
        and binding["allowed_consumers"] == ["qwen_reply_review"]
        and binding["fast_condition"] == "cold_empty"
        and binding["training_authorized"] is False
        and binding["execution_training"] is False
        and inventory["training_eligible"] is False
        and inventory["pairing"] == "isolated_inference_only"
        and inventory["use_sha256"] == use["use_sha256"]
        and inventory["use"] == binding
        and (
            (
                fixture
                and sample["source"] == "engineering_control"
                and binding["source"] == "fixture"
            )
            or (not fixture and sample["source"] == binding["source"] == "natural")
        ),
        "inadmissible evidence purpose",
    )
    require(
        len(readers) == 2
        and len({r.strip().casefold() for r in readers if r.strip()}) == 2
        and eligibility(findings[0], cid, *findings[1:])[:2] == ("success", True)
        and not sample.get("later_rollback")
        and not sample["frames"]["adopted"]["rollbacks"]
        and geometry not in excluded
        and all(
            re.fullmatch("[0-9a-f]{64}", v)
            for v in (geometry, replay_sha256, terminal_sha256, use["use_sha256"])
        ),
        "unretained, damaged, duplicated or unreviewed repair",
    )
    (call,) = sample["calls"]
    (actor,) = [r for r in inventory["index"] if r["request_id"] == call["request_id"]]
    require(
        actor["served_model"] == ALIAS
        and target(actor["stage"], actor["role"], actor["event"])
        and all(
            actor[k] == call[k]
            for k in ("decision_id", "response_sha256", "request_sha256")
        )
        and actor["call_ids"] == [a["id"] for a in call["actions"]]
        and call["assistant"]["role"] == "assistant"
        and call["prompt"]
        and call["tools"],
        "unattributable or partial model response",
    )
    checked_steps(sample, call["actions"], sample["edits"])
    return dict(
        schema=(
            "scenersi.q4.fixture_reference.v1"
            if fixture
            else "scenersi.q4.candidate_reference.v1"
        ),
        terminal_sha256=terminal_sha256,
        use_sha256=use["use_sha256"],
        decision_id=call["decision_id"],
        request_id=call["request_id"],
        request_sha256=call["request_sha256"],
        response_sha256=call["response_sha256"],
        prefix_sha256=digest(
            [
                call["prompt"],
                call["tools"],
                call["images"],
                call["chat_template_kwargs"],
            ]
        ),
        actions_sha256=digest(call["actions"]),
        action_count=len(call["actions"]),
        geometry_sha256=geometry,
        replay_sha256=replay_sha256,
        training_authorized=False,
        bank_write=False,
    )


def export_reference(
    root: Path,
    run: Path,
    terminal_sha256: str,
    decision_id: str,
    request_id: str,
    review_ref: dict,
) -> dict:
    """Re-open a pinned Q4 visit and emit no assistant payload, label or use grant."""
    from ..slow_memory.reviewed_reply import recover_reviewed_reply

    row = recover_reviewed_reply(
        root, run, terminal_sha256, decision_id, request_id, review_ref
    )
    require(
        row.q4_reference is not None
        and row.slow_candidate
        and file_sha(root / row.run / "policy_exit.json") == terminal_sha256,
        "not a sealed Q4 candidate",
    )
    return dict(
        row.q4_reference,
        review_sha256=row.review_sha256,
        credit_sha256=row.credit_sha256,
        idempotency_key=row.idempotency_key,
    )
