"""Isolated TRAIN practice inputs. Never change the bank of a natural visit."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Callable

from scenesmith.scene_expert.geometry_lineage import geometry_keys
from scenesmith.scene_expert.memory.schemas import FailureCase, SuccessCase
from scenesmith.scene_expert.replay_provenance import (
    TrainSources,
    bound_json,
    _roster_tasks,
)
from .repair_edits import _digest
from .repair_event import _require, text_parts
from .reviewed_reply import ReviewedReply, approved_reply


def isolate(row: ReviewedReply, target: dict) -> None:
    """Screen the receiver, including its shell and reviewed family aliases."""
    origin = row.origin
    keys = geometry_keys(target)
    _require(
        origin.source == "natural"
        and target["purpose"] == "receiver_replay"
        and target["split"] == "train"
        and target["namespace"] == origin.namespace
        and str(target["case_id"]) != origin.case_id
        and target["family"] != origin.family
        and origin.raw_row_sha256 != target["raw_row_sha256"]
        and origin.prompt_sha256 != target["prompt_sha256"]
        and origin.prompt_sha256 not in target["aliases"]
        and origin.family not in target["related_families"]
        and keys
        and target["geometry_source"] != "unknown"
        and origin.parent_sha256 not in keys
        and target.get("generated_geometry_sha256") in keys
        and not (keys | {origin.parent_sha256}).intersection(
            target["protected_geometry_sha256"]
        ),
        "receiver overlaps source or reserved lineage",
    )


def rebind(
    row: ReviewedReply, predicate: dict, visible: list, tools: set, protections: set
) -> tuple:
    """Require an unambiguous ordered pair in the receiving scene before recall."""
    from .repair_index import first_pair

    _require(
        row.fast in ("success", "failure")
        and row.origin.source == "natural"
        and predicate["stage"] == "furniture"
        and predicate["strength"] == "hard"
        and predicate["source"] == "explicit_prompt"
        and predicate["relation"] == row.relation
        and row.anchor_kind == "opening"
        and predicate["targets"]["category"] == row.anchor_type == "door"
        and predicate["subjects"]["category"] not in ("door", "window")
        and predicate["subjects"]["count"] == predicate["targets"]["count"] == 1
        and not predicate["groups"]
        and "move_furniture_tool" in tools
        and {"door_clearance", "inside_room", "navigable_access", "no_new_collision"}
        <= protections.intersection(row.protections),
        "incompatible receiver action or safeguards",
    )
    return first_pair(visible, "primary")


def _record(row: ReviewedReply) -> SuccessCase | FailureCase:
    """Only expose an observed relative movement and its limits, never a pose or ID."""
    origin = row.origin
    _require(
        origin.source == "natural"
        and row.fast in ("success", "failure")
        and row.anchor_kind == "opening"
        and row.anchor_type == "door"
        and row.relation in ("near", "next_to")
        and row.approach != "unknown",
        "no transferable action",
    )
    task = "task_" + origin.prompt_sha256[:16]
    run = origin.attempt_id
    common = dict(
        source="deterministic",
        source_task_id=task,
        source_run_id=run,
        prompt_fingerprint=origin.prompt_sha256,
        room_type="indoor",
        stage="furniture",
        provenance=dict(
            task_id=task, run_id=run, stage="furniture", critic_source="reviewed_reply"
        ),
        evidence_refs=[
            row.idempotency_key,
            row.review_sha256,
            row.credit_sha256,
            row.action.replay_sha256,
        ],
    )
    observation = {
        "closer": "reduced",
        "farther": "increased",
        "unchanged": "preserved",
    }[row.approach]
    fact = f"The move {observation} the distance from the movable object's origin to the door center."
    check = "Measure the current footprint and swing clearance first. If either is unknown, query or abstain. Recheck access, boundaries and collisions after moving."
    if row.fast == "failure":
        return FailureCase(
            **common,
            failure_id=row.idempotency_key,
            object="movable furniture",
            failure_type=row.relation,
            bad_pattern=f"{fact} The required relation still failed.",
            negative_constraint=f"{fact} Distance alone did not satisfy the relation. {check}",
            repair_verified=False,
        )
    return SuccessCase(
        **common,
        case_id=row.idempotency_key,
        source_scene_passed=False,
        promotion_scope="relation",
        task_signature=["door", row.relation],
        positive_guidance=[
            f"To place movable furniture {row.relation.replace('_',' ')} a door, consider a verified relative move. {fact} {check}"
        ],
    )


def resolve_source(root: Path, source: dict, target: dict) -> SuccessCase | FailureCase:
    """Independent provenance path for a read-only source with no writer receipt."""
    row = approved_reply(root, source["reply_use"], "fast")
    origin = row.origin
    _require(
        all(
            source[k] == getattr(origin, k)
            for k in ("namespace", "case_id", "family", "raw_row_sha256")
        )
        and source["run_id"] == origin.attempt_id
        and source["task_id"] == "task_" + origin.prompt_sha256[:16]
        and source["receiver_sha256"] == _digest(target),
        "foreign reviewed source",
    )
    isolate(row, target)
    return _record(row)


def _publish(base: Path, key: str, build: Callable, verify: Callable) -> Path:
    """Build in a private staging directory and publish one immutable version."""
    from filelock import FileLock

    staging = base / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    destination = base / key
    with FileLock(str(staging / (key + ".lock")), timeout=60):
        if destination.exists():
            verify(destination)
        else:
            with tempfile.TemporaryDirectory(dir=staging) as tmp:
                bank = Path(tmp) / key
                build(bank)
                verify(bank)
                bank.rename(destination)
    return destination


def publish_reviewed_bank(root: Path, plan_ref: dict) -> Path:
    """Issue only an explicitly approved offline TRAIN snapshot, never a live bank."""
    from scenesmith.scene_expert.bank_admission import (
        certify_records,
        BANK_FILES,
        verify_bank_bytes,
    )
    from scenesmith.scene_expert.memory.store import FastMemoryStore
    from scenesmith.scene_expert.replay_provenance import inside

    root = root.resolve()
    plan = bound_json(root, plan_ref, "signed TRAIN practice")
    _require(
        plan["schema"] == "sceneexpert.receiver_replay.v1"
        and plan["publish"] is True
        and plan["reviewer"].strip(),
        "unapproved practice snapshot",
    )
    target = plan["target"]
    roster = bound_json(root, plan["roster"], "TRAIN roster")
    raw, split, family, _, prompt = _roster_tasks(root, roster)[
        target["namespace"], target["case_id"]
    ]
    _require(
        (raw, split, family, hashlib.sha256(prompt.encode()).hexdigest())
        == (
            target["raw_row_sha256"],
            "train",
            target["family"],
            target["prompt_sha256"],
        ),
        "receiver differs from frozen TRAIN roster",
    )
    auth = bound_json(root, plan["authorization"], "source uses")
    sources = TrainSources(root, auth, family, target, roster=roster)
    _require(
        sources.modern
        and len(sources.reviewed) == len(sources.sources) == len(sources.records) == 1,
        "first receiver requires exactly one reviewed source",
    )
    (record,) = sources.reviewed.values()

    def build(path):
        store = FastMemoryStore(str(path))
        add = (
            store.add_success_case
            if isinstance(record, SuccessCase)
            else store.add_failure_case
        )
        _require(add(record), "bank was not materialized")
        sums = {
            name: hashlib.sha256((path / name).read_bytes()).hexdigest()
            for name in BANK_FILES
        }
        (path / "pins.json").write_text(
            json.dumps(sums, sort_keys=True), encoding="utf8"
        )

    def verify(path):
        verify_bank_bytes(path, json.loads((path / "pins.json").read_bytes()))
        certified = certify_records(path, sources)
        _require(
            {(kind, key) for kind, items in certified.items() for key in items}
            == set(sources.records),
            "incomplete authorized record set",
        )

    return _publish(
        inside(root, "tmp/receiver_replay"), plan_ref["sha256"], build, verify
    )


def neutral_branches(
    frozen: dict, expected_sha: str, hint: str, generic: str, tokens: Callable
) -> dict:
    """Construct paired local requests before first exposure. No delivery claim."""
    from scenesmith.scene_expert.memory.injection import MEMORY_START, MEMORY_END

    _require(
        _digest(frozen) == expected_sha
        and all(
            frozen.get(k)
            for k in (
                "state",
                "assets",
                "objects",
                "rng",
                "budget",
                "geometry",
                "versions",
                "tools",
            )
        )
        and frozen["prior_exposure"] == "none"
        and frozen["history_complete"] is True,
        "unmatched or previously exposed state",
    )
    body = frozen["request"]
    history = "\n".join(text_parts(body["messages"]))
    _require(
        body["tools"] == frozen["tools"]
        and body["messages"][-1]["role"] == "user"
        and hint.strip()
        and generic.strip()
        and hint != generic
        and all(
            text not in history for text in (MEMORY_START, MEMORY_END, hint, generic)
        ),
        "memory already visible or tool drift",
    )
    result = {}
    for arm, block in (
        ("empty", ""),
        ("generic", generic),
        ("experience", hint),
        ("public_program", ""),
    ):
        request = deepcopy(body)
        if block:
            message = request["messages"][-1]
            part = "\n\n" + block
            if isinstance(message["content"], str):
                message["content"] += part
            else:
                message["content"].append(dict(type="text", text=part))
        result[arm] = request
    _require(
        tokens(result["experience"])
        == tokens(result["generic"])
        > tokens(result["empty"]),
        "unmatched rendered token cost",
    )
    return result
