"""Verify all selectable records for an assigned policy run before model startup."""

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.memory.contracts import selection_from_record
from scenesmith.scene_expert.memory.selection_policy import active_record_index
from scenesmith.scene_expert.memory.store import FastMemoryStore
from scenesmith.scene_expert.replay_provenance import (
    TrainSources,
    bound_json,
    overlaps_target,
)

BANK_FILES = (
    "manifest.json",
    "success_cases.jsonl",
    "failure_cases.jsonl",
    "skills.jsonl",
    "events.jsonl",
)


def verify_bank_bytes(bank: Path, expected: dict) -> None:
    """Validate the same five immutable inputs at launch and at worker handoff."""
    if not isinstance(expected, dict) or set(expected) != set(BANK_FILES):
        raise ValueError("incomplete frozen bank fingerprint")
    for name in BANK_FILES:
        path = bank / name
        if not path.resolve().is_relative_to(bank.resolve()):
            raise ValueError("frozen bank file outside assigned directory")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
                raise ValueError(f"frozen bank file changed: {name}")


def record_admission(content_hash: str, approval: dict) -> dict:
    """Canonical JSON identity shared by the worker receipt and offline replay."""
    return {
        "content_hash": content_hash,
        "layouts": [list(key) for key in sorted(approval["layouts"])],
        "executions": [list(key) for key in sorted(approval["executions"])],
    }


def certify_bank(root: Path, plan: dict, bank: Path, assigned: dict) -> dict:
    """Resolve every active record and its approved executions against independent originals."""
    roster = bound_json(root, plan["source_roster"], "source roster")
    authorization = bound_json(
        root, plan["source_authorization"], "source authorization"
    )
    targets = [
        {
            "case_id": case["id"],
            "namespace": plan["dataset_namespace"],
            "family": case["family"],
            "raw_row_sha256": case["raw_row_sha256"],
            "prompt_sha256": hashlib.sha256(
                assigned[case["id"]].prompt.encode()
            ).hexdigest(),
        }
        for case in plan["cases"]
    ]
    first = targets[0]
    sources = TrainSources(root, authorization, first["family"], first, roster=roster)
    if not sources.modern:
        raise ValueError("policy run requires source-backed TRAIN authorization")
    if any(
        overlaps_target(row, t["family"], t)
        for row in authorization["sources"]
        for t in targets[1:]
    ):
        raise ValueError("frozen source bank overlaps another assigned target")
    store = FastMemoryStore(str(bank), read_only=True)
    records = {}
    for (kind, identifier), record in active_record_index(store).items():
        if record is None:
            raise ValueError(f"ambiguous record in frozen bank: {kind}/{identifier}")
        selected = selection_from_record(
            record,
            rank=1,
            memory_dir=bank,
            bank_id=store.bank_id,
            bank_revision=store.revision,
        )
        approved = sources.check_record((kind, identifier), record, selected)
        records.setdefault(kind, {})[identifier] = record_admission(selected.content_hash, approved)
    return {
        "schema_version": "sceneexpert.online_bank_admission.v2",
        "pair_id": plan["pair_id"],
        "targets": targets,
        "source_roster": plan["source_roster"],
        "source_authorization": plan["source_authorization"],
        "memory_sha256": plan["memory_sha256"],
        "records": records,
    }


def certified_plan_bytes(root: Path, plan: dict, assigned: dict) -> bytes:
    """Reconstruct the online contract from its pinned files and all assigned targets."""
    from scenesmith.scene_expert.replay_provenance import inside

    bank = inside(root, plan["memory_dir"])
    if bank.name != "ablation_4c":
        raise ValueError("memory_dir must designate the exact ablation_4c bank")
    verify_bank_bytes(bank, plan["memory_sha256"])
    return admission_bytes(certify_bank(root, plan, bank, assigned))


def admission_bytes(receipt: dict) -> bytes:
    """Produce identical receipt bytes in dry-run and real execution."""
    return json.dumps(
        receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def load_admitted_records(
    path: Path, digest: str, bank: Path, pair_id: str, prompt: str
) -> dict:
    """Verify the handoff for this room without opening historical scene originals."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("online bank admission receipt changed")
    receipt = json.loads(data)
    if (
        receipt["schema_version"] != "sceneexpert.online_bank_admission.v2"
        or receipt["pair_id"] != pair_id
        or hashlib.sha256(prompt.encode()).hexdigest()
        not in {target["prompt_sha256"] for target in receipt["targets"]}
    ):
        raise ValueError(
            "online bank admission differs from the assigned pair or prompt"
        )
    verify_bank_bytes(bank, receipt["memory_sha256"])
    return receipt["records"]
