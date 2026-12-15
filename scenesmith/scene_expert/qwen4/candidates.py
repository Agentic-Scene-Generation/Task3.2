"""Recovery of an attributable Q4 reply reference. This module never emits training text."""

from pathlib import Path
import json
import re
from .contract import ALIAS, digest, require, file_sha
from .use import permission
from .designer_feedback import _hash as ordered_hash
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
        and (
            fixture
            or (
                binding.get("namespace") == "sceneeval500"
                and binding.get("case_id")
                and str(binding["case_id"]) not in {"461", "467"}
            )
        )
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
        ordered_prefix_sha256=ordered_hash(
            [call[k] for k in ("prompt", "tools", "images", "chat_template_kwargs")]
        ),
        assistant_sha256=ordered_hash(call["assistant"]),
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
        and row.q4_reference["schema"] == "scenersi.q4.candidate_reference.v1"
        and row.origin.source == "natural"
        and row.origin.split == "train"
        and row.origin.namespace == "sceneeval500"
        and row.origin.case_id not in {"461", "467"}
        and row.action.replay_sha256 == row.q4_reference["replay_sha256"]
        and row.slow_candidate
        and file_sha(root / row.run / "policy_exit.json") == terminal_sha256,
        "not a sealed Q4 candidate",
    )
    return dict(
        row.q4_reference,
        case_id=row.origin.case_id,
        family=row.origin.family,
        review_sha256=row.review_sha256,
        credit_sha256=row.credit_sha256,
        idempotency_key=row.idempotency_key,
    )


def compare_encoding(encoder, call: dict, native: dict) -> dict:
    """Match the complete independently measured two-view reply, without retaining tensors."""
    import torch
    from scripts.train_sceneexpert_repair_sft import encode_response
    from .contract import sha

    def fingerprint(tensor) -> str:
        return sha(tensor.contiguous().cpu().numpy().tobytes())

    batch = encode_response(encoder, call)
    ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    grid = batch["image_grid_thw"]
    pixels = batch["pixel_values"]
    mask = (labels != -100).nonzero().flatten()
    require(len(mask) > 0, "no assistant supervision")
    start, end = int(mask[0]), int(mask[-1])
    pad = encoder.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    patches = grid.prod(-1).tolist()
    slots = [n // encoder.image_processor.merge_size**2 for n in patches]
    require(
        start > 0
        and end - start + 1 == len(mask)
        and end == len(ids) - 2
        and int(ids[end]) == encoder.tokenizer.eos_token_id
        and torch.equal(labels[mask], ids[mask])
        and bool((labels[ids == pad] == -100).all())
        and len(patches) == 2
        and pixels.dtype == torch.float32
        and bool(torch.isfinite(pixels).all())
        and sum(patches) == len(pixels)
        and [
            int(n)
            for v, n in zip(*torch.unique_consecutive(ids, return_counts=True))
            if v == pad
        ]
        == slots,
        "invalid loss mask or image span",
    )
    measured = dict(
        prefix=fingerprint(ids[:start]),
        complete=fingerprint(ids),
        labels=fingerprint(labels),
        grid=grid.tolist(),
        n=start,
        total=len(ids),
        supervised=len(mask),
        end=end,
        pixels=[fingerprint(t) for t in pixels.split(patches)],
        images=[im["sha256"] for im in call["images"]],
    )
    require(
        native["exact"] is True
        and ordered_hash(measured) == ordered_hash({k: native[k] for k in measured}),
        "independent prefix, media or label drift",
    )
    return measured


def audit_first_reply(
    root: Path, run: Path, reference_ref: dict, native_ref: dict, processor_path: Path
) -> dict:
    """CPU-only second pass over an independently pinned export_reference and native encoding."""
    from ..slow_memory.repair_wire import read_call
    from ..replay_provenance import inside
    from .contract import ROOT, BUNDLE_SHA
    from .encoding import TwoViewEncoder

    ref = bound_json(root, reference_ref, "reviewed Q4 reference")
    require(
        ref["schema"] == "scenersi.q4.candidate_reference.v1"
        and ref["case_id"] not in {"461", "467"}
        and ref["training_authorized"] is False
        and ref["bank_write"] is False
        and file_sha(run / "policy_exit.json") == ref["terminal_sha256"],
        "foreign or unreviewed reference",
    )
    proof = bound_json(root, native_ref, "independent processor audit")
    require(
        proof["reference_sha256"] == reference_ref["sha256"]
        and all(
            proof[k] == ref[k]
            for k in ("request_sha256", "response_sha256", "replay_sha256")
        ),
        "foreign processor audit",
    )
    rid = ref["request_id"]
    require(
        all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in (rid, ref["case_id"])),
        "bad receipt identity",
    )

    def receipt(kind: str) -> dict:
        path = inside(run, f"application_dispatch/{ref['case_id']}/{rid}.{kind}.json")
        return json.loads(path.read_bytes())

    call = read_call(run, receipt("dispatch"), receipt("response"), audit_attempts=True)
    _check_reviewed_call(call, ref)
    encoder = TwoViewEncoder(processor_path, ROOT, BUNDLE_SHA)
    require(
        all(
            proof["mapping"][k] == encoder.binding[k]
            for k in (
                "processor_sha256",
                "processor_template_sha256",
                "processor_revision",
                "gguf_bundle_sha256",
            )
        ),
        "independent mapping drift",
    )
    return dict(
        review=reference_ref["sha256"],
        native=native_ref["sha256"],
        measurement=compare_encoding(encoder, call, proof["measurement"]),
        training_authorized=False,
        bank_write=False,
    )


def _check_reviewed_call(call: dict, ref: dict) -> None:
    require(
        all(
            call[k] == ref[k]
            for k in ("decision_id", "request_id", "request_sha256", "response_sha256")
        )
        and ordered_hash(
            [call[k] for k in ("prompt", "tools", "images", "chat_template_kwargs")]
        )
        == ref["ordered_prefix_sha256"]
        and ordered_hash(call["assistant"]) == ref["assistant_sha256"]
        and len(call["actions"]) == ref["action_count"] > 0
        and digest(call["actions"]) == ref["actions_sha256"]
        and all(
            a["name"] == "move_furniture_tool"
            and a["model_selected_coordinates"] is True
            for a in call["actions"]
        ),
        "reviewed input, action or reply drift",
    )
