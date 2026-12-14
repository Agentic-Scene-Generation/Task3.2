"""Offline, digest-pinned reply recovery. A review candidate conveys no grant."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from scenesmith.scene_expert.geometry_lineage import geometry_digest, SHELL_VERSION
from scenesmith.scene_expert.group_census import SOURCE_SHA
from scenesmith.scene_expert.replay_provenance import (
    bound_file,
    bound_json,
    inside,
    _roster_tasks,
)
from scenesmith.scene_expert.prospective_sources import verified_bytes
from . import repair_credit as credit
from .repair_boundaries import asset_hashes
from .repair_edits import _digest
from .repair_event import _require, read_event
from .protected_delivery import protected_delivery
from .success_trajectory import role_reach
from .visit_receipts import checkpoint_evidence
from .repair_fork import replay_move

Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Name = Annotated[str, Field(min_length=1)]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Origin(Frozen):
    source: Literal["natural", "program", "perturbed", "engineering_control"]
    namespace: Name
    case_id: Name
    family: Name
    split: Literal["train"]
    raw_row_sha256: Hash
    prompt_sha256: Hash
    parent_sha256: Hash
    assignment_id: Name
    attempt_id: Name
    policy_sha256: Hash
    base_sha256: Hash
    processor_sha256: Hash
    bank_sha256: Hash
    terminal_sha256: Hash


class Action(Frozen):
    decision_id: Name
    request_id: Name
    request_sha256: Hash
    response_sha256: Hash
    prefix_sha256: Hash
    tools_sha256: Hash
    images_sha256: Hash
    returns_sha256: Hash
    replay_sha256: Hash
    before_sha256: Hash
    after_sha256: Hash


class ReviewedReply(Frozen):
    origin: Origin
    action: Action
    run: Name
    event_id: Hash
    constraint_id: Name
    pair: tuple[Name, Name]
    relation: Name
    anchor_kind: Name
    anchor_type: Name
    approach: Literal["closer", "farther", "unchanged", "unknown"]
    protections: tuple[Name, ...]
    credit_sha256: Hash
    review_sha256: Hash
    review_version: Name
    signed_by: tuple[Name, Name]
    idempotency_key: Hash
    fast: Literal["success", "failure", "diagnostic"]
    q4_reference: dict | None = None
    slow_candidate: bool
    reason: Name
    training_authorized: Literal[False] = False
    bank_write: Literal[False] = False


def _checked_final(
    root: Path, run: Path, launch: dict, packet: dict, sample: dict
) -> tuple:
    states, blends = checkpoint_evidence(root, run, launch)
    seal_ref = packet["final_seal"]
    _require(
        bound_file(root, seal_ref, "final checkpoint")
        == run / "worker_states/final.json",
        "unrelated final receipt",
    )
    seal = bound_json(root, seal_ref, "final checkpoint")
    house = bound_json(root, states["final"], "final house")
    geom = geometry_digest(house)
    _require(
        seal["geometry_version"] == SHELL_VERSION
        and geom == seal["generated_geometry_sha256"]
        and geom not in launch["target"]["protected_geometry_sha256"],
        "geometry conflict",
    )
    ((room_id, state),) = house["rooms"].items()
    _require(room_id == sample["frames"]["before"]["room_id"], "wrong final room")
    sample["frames"]["final"] = dict(
        state=state, assets=asset_hashes(sample["room"], state)
    )
    sample["hashes"]["final"] = _digest(state)
    sample["subsequent"] = [*sample["subsequent"], "final"]
    return states, blends, geom


def _readings(root, run, pin, event, sample, packet, plan, states, blends, cid):
    from .repair_credit import _measure

    reviewers = []
    findings = []
    cache = {}
    for entry in packet["readings"]:
        signed = bound_json(root, entry, "independent signed reading")
        reviewer = signed["reviewer"].strip()
        _require(
            reviewer
            and reviewer.casefold() not in [n.casefold() for n in reviewers]
            and signed["event_id"] == sample["event_id"]
            and signed["version"] == packet["version"],
            "missing or duplicate reviewer",
        )
        reviewers.append(reviewer)
        ref = signed["reply_review"]
        path = bound_file(root, ref, "reply review")
        summary = credit.inspect(run, pin, event["decision_id"], path, ref["sha256"])
        _require(summary["status"] == "reviewed", "incomplete reply review")
        rid = sample["calls"][0]["request_id"]
        rows = bound_json(root, ref, "reply review")["replies"][rid]
        final = bound_json(root, signed["final_targets"], "final relation measurements")
        _require(
            set(final) == set(rows) == set(sample["spec"]["constraints"]),
            "incomplete final inventory",
        )
        measures = {}
        for key, row in rows.items():
            measurements = dict(row["measurements"], final=final[key])
            measures[key] = _measure(
                sample, dict(row, measurements=measurements), key, cache
            )
        contract = {
            k: plan[k]
            for k in ("assignment_id", "attempt_id", "assessor_sha256", "checks")
        }
        contract["raw_row_sha256"] = plan["target"]["raw_row_sha256"]
        state, issues = protected_delivery(
            root,
            contract,
            bound_json(root, signed["delivery"], "delivery"),
            expected=states,
            sealed_blends=blends,
        )
        _require(state != "unknown", "unknown delivery")
        candidate = any(
            cid in r["constraint_reports"] and r["event_id"] == sample["event_id"]
            for r in summary.get("review_candidates", [])
        )
        findings.append((measures, state, issues, candidate))
    _require(
        len(reviewers) == 2 and findings[0] == findings[1],
        "independent readings disagree",
    )
    return tuple(reviewers), findings[0]


def eligibility(
    measures: dict, cid: str, delivered: str, issues: list, candidate: bool
) -> tuple:
    """Keep an observed failure distinct from a controller rescue or a successful edit."""
    m = measures[cid]
    status = m["status"]
    if (
        candidate
        and delivered == "success"
        and not issues
        and status == "retained_tool_change"
        and all(
            not v["protection_failures"]
            and all(x >= v["values"]["before"] for x in v["values"].values())
            for v in measures.values()
        )
    ):
        return "success", True, status
    if (
        status == "no_tool_gain"
        and all(x == 0 for x in m["values"].values())
        and (
            not m["protection_failures"]
            and delivered == "failure"
            and len(issues) == 1
            and issues[0].startswith("returned/")
        )
    ):
        return "failure", False, status
    return "diagnostic", False, status


def _approach(sample: dict, cid: str) -> tuple[str, str]:
    """Describe the direction actually observed, never a source coordinate."""
    if sample["spec"]["constraints"][cid] != "opening":
        return "furniture", "unknown"
    subject, anchor = sample["pairs"][cid]
    distances = []
    for k in ("before", "runner"):
        state = sample["frames"][k]["state"]
        (opening,) = [
            o for o in state["room_geometry"]["openings"] if o["opening_id"] == anchor
        ]
        xy = state["objects"][subject]["transform"]["translation"][:2]
        distances.append(math.dist(xy, opening["center_world"][:2]))
    a, b = distances
    _require(math.isfinite(a + b), "nonfinite relative motion")
    return opening["opening_type"], (
        "unchanged" if math.isclose(a, b) else "closer" if b < a else "farther"
    )


def recover_reviewed_reply(
    root: Path,
    run: Path,
    terminal_sha: str,
    decision_id: str,
    request_id: str,
    review_ref: dict,
) -> ReviewedReply:
    """Reopen the original visit and two independently pinned readings. Never publish."""
    from scenesmith.scene_expert.natural_visit import selected_target

    root = root.resolve()
    run = inside(root, str(run))
    event = read_event(run, terminal_sha, decision_id)
    end = json.loads(verified_bytes(run / "policy_exit.json", terminal_sha))
    launch = json.loads((run / "policy_run_receipt.json").read_bytes())
    case = event["target"]["case_id"]
    _require(
        event["source"] == "natural"
        and end["process_exit_code"] == 0
        and role_reach(run, launch, case) == ("yes", True)
        and launch["arm"] == "base"
        and event["policy"]["condition"] == "base",
        "not a closed natural base visit",
    )
    plan = json.loads(verified_bytes(run / "visit_plan.json", launch["plan_sha256"]))
    target, assigned = selected_target(root, plan)
    _require(
        plan["purpose"] == "natural_first_visit"
        and target == event["target"]
        and target["geometry_source"] == "fresh_text",
        "foreign parent",
    )
    packet = bound_json(root, review_ref, "PI review packet")
    _require(
        packet["schema"] == "sceneexpert.reply_review.v1"
        and packet["terminal_sha256"] == terminal_sha
        and packet["decision_id"] == decision_id
        and packet["request_id"] == request_id,
        "review targets a different event",
    )
    roster = _roster_tasks(
        root, bound_json(root, packet["roster"], "independent TRAIN roster")
    )
    _require(
        roster[(target["namespace"], case)]
        == (
            target["raw_row_sha256"],
            "train",
            target["family"],
            SOURCE_SHA,
            assigned.prompt,
        ),
        "unapproved TRAIN lineage",
    )
    seals = end["application_artifact_sha256"][case]
    inventory = json.loads(
        verified_bytes(run / "worker_inventory.json", seals["worker_inventory.json"])
    )
    use = None
    if "q4_visit" in launch:
        from ..qwen4.candidates import collection_evidence

        use = collection_evidence(root, run, terminal_sha, plan, launch, inventory, packet)
    else:
        _require(inventory["retrieved_splits"] in ([], ["train"]), "unapproved retrieval")
    event = credit.timeline(run, terminal_sha, event)
    (i,) = [i for i, c in enumerate(event["calls"]) if c["request_id"] == request_id]
    sample = credit.reply_event(event, i)
    (call,) = sample["calls"]
    cid = packet["constraint_id"]
    states, blends, geom = _checked_final(root, run, launch, packet, sample)
    reviewers, findings = _readings(
        root, run, terminal_sha, event, sample, packet, plan, states, blends, cid
    )
    measures, delivery, issues, candidate = findings
    fast, slow, reason = eligibility(measures, cid, delivery, issues, candidate)
    anchor_type, approach = _approach(sample, cid)
    group = len(call["actions"]) > 1
    if group:
        _require(
            fast == "success"
            and slow
            and credit.supported_group(sample, sample["pairs"][cid]),
            "unreviewable group",
        )
    else:
        (edit,) = sample["edits"]
        _require(
            edit["action"]["arguments"]["object_id"] == sample["pairs"][cid][0]
            and credit._matches_edit(sample["frames"], edit),
            "unrelated or ambiguous mutation",
        )
    if fast == "failure":
        _require(
            issues == ["returned/" + packet["target_check"]]
            and set(measures) == {cid}
            and set(plan["checks"]["returned"]) - set(sample["spec"]["protections"])
            == {packet["target_check"]},
            "failure not isolated to target",
        )
    from hydra import initialize_config_dir, compose

    with initialize_config_dir(
        version_base=None, config_dir=str(root / "configurations")
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    if group:
        from .repair_group import replay_reply_group

        replay = _digest(
            asyncio.run(
                replay_reply_group(
                    sample, call["actions"], sample["edits"], furniture_cfg=cfg
                )
            )
        )
    else:
        replay = asyncio.run(replay_move(sample, cfg))
    reference = None
    if use:
        from ..qwen4.candidates import reply_reference

        registry = bound_json(root, packet["geometry_review"], "geometry deduplication")
        _require(registry["approved"] is True and registry["reviewer"].strip()
                 and registry["terminal_sha256"] == terminal_sha
                 and registry["geometry_sha256"] == geom
                 and registry["use_sha256"] == use["use_sha256"]
                 and isinstance(registry["other_geometry_sha256"], list),
                 "unbound geometry review")
        reference = reply_reference(
            use, inventory, sample, reviewers, findings, cid, replay, geom,
            [*target["protected_geometry_sha256"], *registry["other_geometry_sha256"]],
            terminal_sha,
        )
    origin = Origin(
        source="natural",
        namespace=target["namespace"],
        case_id=case,
        family=target["family"],
        split="train",
        raw_row_sha256=target["raw_row_sha256"],
        prompt_sha256=target["prompt_sha256"],
        parent_sha256=geom,
        assignment_id=launch["assignment_id"],
        attempt_id=launch["attempt_id"],
        policy_sha256=plan["behavior_policy"]["sha256"],
        base_sha256=event["policy"]["base_sha256"],
        processor_sha256=event["policy"]["processor_sha256"],
        bank_sha256=event["policy"]["fast_sha256"],
        terminal_sha256=terminal_sha,
    )
    returns = [event["results"][decision_id, a["id"]] for a in call["actions"]]
    action = Action(
        decision_id=decision_id,
        request_id=request_id,
        request_sha256=call["request_sha256"],
        response_sha256=call["response_sha256"],
        prefix_sha256=_digest([call["prompt"], call["chat_template_kwargs"]]),
        tools_sha256=_digest(call["tools"]),
        images_sha256=_digest(call["images"]),
        returns_sha256=_digest(returns),
        replay_sha256=replay,
        before_sha256=_digest(
            [sample["hashes"]["before"], sample["frames"]["before"]["assets"]]
        ),
        after_sha256=_digest(
            [sample["hashes"]["runner"], sample["frames"]["runner"]["assets"]]
        ),
    )
    return ReviewedReply(
        origin=origin,
        q4_reference=reference,
        action=action,
        run=run.relative_to(root).as_posix(),
        event_id=sample["event_id"],
        constraint_id=cid,
        pair=sample["pairs"][cid],
        relation=measures[cid]["relation"],
        anchor_kind=measures[cid]["anchor_kind"],
        anchor_type=anchor_type,
        approach=approach,
        protections=tuple(sample["spec"]["protections"]),
        credit_sha256=_digest(findings),
        review_sha256=review_ref["sha256"],
        review_version=packet["version"],
        signed_by=reviewers,
        idempotency_key=_digest(
            [
                terminal_sha,
                decision_id,
                request_id,
                None if group else cid,
                packet["version"],
            ]
        ),
        # The fast writer describes a single move and cannot represent joint effects.
        fast="diagnostic" if group else fast,
        slow_candidate=slow,
        reason=reason,
    )


def approved_reply(root: Path, reference: dict, purpose: str) -> ReviewedReply:
    """Bind a separate PI use decision to the recomputed version and target."""
    grant = bound_json(root, reference, "PI reply use")
    _require(
        purpose in ("fast", "slow")
        and grant["purpose"] == purpose
        and grant["schema"] == "sceneexpert.reply_use.v1"
        and grant["approved"] is True
        and grant["reviewer"].strip(),
        "missing independent use decision",
    )
    row = recover_reviewed_reply(
        root,
        inside(root, grant["run"]),
        grant["terminal_sha256"],
        grant["decision_id"],
        grant["request_id"],
        grant["review"],
    )
    _require(
        (row.q4_reference is None or (
            purpose == "slow" and grant.get("q4_reference") == row.q4_reference
            and grant["reviewer"].strip().casefold() not in {n.casefold() for n in row.signed_by}
        ))
        and row.idempotency_key == grant["idempotency_key"]
        and row.origin.source == "natural"
        and row.credit_sha256 == grant["credit_sha256"]
        and row.action.replay_sha256 == grant["replay_sha256"]
        and (
            row.slow_candidate
            if purpose == "slow"
            else row.fast in ("success", "failure")
        ),
        "reply not eligible for this purpose",
    )
    return row
