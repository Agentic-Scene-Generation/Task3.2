"""Verify all selectable records for an assigned policy run before model startup."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.memory.contracts import selection_from_record
from scenesmith.scene_expert.memory.selection_policy import (
    MemoryInjectionPolicy,
    active_record_index,
)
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


ADMISSION_SCHEMA = "sceneexpert.online_bank_admission.v3"
BUDGET_ENV = {
    "max_total_records": "SCENEEXPERT_MEMORY_MAX_TOTAL_RECORDS",
    "max_success_cases": "SCENEEXPERT_MEMORY_INJECT_MAX_SUCCESS",
    "max_failure_cases": "SCENEEXPERT_MEMORY_INJECT_MAX_FAILURE",
    "max_skills": "SCENEEXPERT_MEMORY_INJECT_MAX_SKILLS",
    "max_total_chars": "SCENEEXPERT_MEMORY_MAX_INJECTION_CHARS",
    "require_verified_failures": "SCENEEXPERT_MEMORY_REQUIRE_VERIFIED_FAILURES",
    "require_failure_grounding": "SCENEEXPERT_MEMORY_REQUIRE_FAILURE_GROUNDING",
    "object_overlap_threshold": "SCENEEXPERT_MEMORY_OBJECT_OVERLAP_THRESHOLD",
}


def canonical_budget(values: dict) -> dict:
    """Expand selector defaults and reject ambiguous or out-of-domain JSON controls."""
    if not isinstance(values, dict) or values.keys() - BUDGET_ENV.keys():
        raise ValueError("invalid selection budget fields")
    budget = asdict(MemoryInjectionPolicy(**values, mode="coverage_exact"))
    del budget["mode"]
    for key, value in budget.items():
        if key.startswith("max_"):
            valid = type(value) is int and value >= 0
        elif key.startswith("require_"):
            valid = type(value) is bool
        else:
            valid = type(value) in (int, float) and 0 <= value <= 1
            if valid:
                budget[key] = float(value)
        if not valid:
            raise ValueError(f"invalid selection budget: {key}")
    return budget


def backbone_contract(runtime: dict) -> dict:
    """Freeze treatment identities independently of endpoints and case assignments."""
    return {
        "base_model_alias": runtime["base_model_alias"],
        "base_model_sha256": runtime["base_model_sha256"],
        "adapter_sha256": (runtime.get("adapter_route") or {}).get("adapter_sha256"),
    }


def selection_contract(plan: dict) -> dict:
    """Fields shared by every member, independent of local paths and arm identity."""
    return {
        "admission_rule": ADMISSION_SCHEMA,
        "source_roster_sha256": plan["source_roster"]["sha256"],
        "source_authorization_sha256": plan["source_authorization"]["sha256"],
        "memory_sha256": plan["memory_sha256"],
        "budget": canonical_budget(plan["budget"]),
    }


def checked_contract(plan: dict, cohort: dict) -> dict:
    expected = selection_contract(plan)
    if admission_bytes(cohort.get("selection_contract")) != admission_bytes(expected):
        raise ValueError("selection contract differs from the frozen cohort")
    return expected


def _held_out_targets(
    root: Path, plan: dict, cohort: dict, *, original=None
) -> list[dict]:
    from scenesmith.scene_expert.policy_pair import (
        _rows,
        _verified_file,
        _validate_member,
    )

    if original is None:
        original = _rows(_verified_file(root, plan["original_csv"]))
    members = cohort["cases"]
    if len(members) != {"development": 4, "confirmation": 20}[cohort["phase"]]:
        raise ValueError("source isolation requires the entire frozen cohort")
    targets = []
    for member in members:
        identifier = member["id"]
        raw = original[identifier]
        digest = hashlib.sha256(admission_bytes(raw)).hexdigest()
        _validate_member(identifier, raw, digest, member, cohort["phase"])
        targets.append(
            {
                "case_id": identifier,
                "namespace": plan["dataset_namespace"],
                "family": member["family"],
                "raw_row_sha256": member["raw_row_sha256"],
                "prompt_sha256": hashlib.sha256(
                    raw["Description"].encode()
                ).hexdigest(),
            }
        )
    return targets


def retrieval_counts(stages: list, admitted: dict) -> tuple[list, list]:
    """Verify selections against the TRAIN-only admission map, without doing I/O."""
    counts = []
    selected = False
    if not isinstance(stages, list) or not stages or not isinstance(admitted, dict):
        raise ValueError("missing retrieval evidence")
    for stage in stages:
        choices = stage["memory_pack"]["selections"]
        if not isinstance(choices, list):
            raise ValueError("missing stage selection list")
        counts.append(dict(stage=stage["stage"], selected=len(choices)))
        for choice in choices:
            kind, key = choice["memory_type"], choice["memory_id"]
            info = admitted.get(kind, {}).get(key)
            if (not info or not key or not kind or not choice["content_hash"]
                    or info["content_hash"] != choice["content_hash"]
                    or any(r.get("split", "train") != "train" for r in (choice, info))):
                raise ValueError("Worker retrieved an unadmitted memory")
            selected = True
    return counts, ["train"] if selected else []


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
    cohort = bound_json(root, plan["cohort_manifest"], "cohort manifest")
    contract = checked_contract(plan, cohort)
    if plan.get("schema_version") in {"sceneexpert.natural_train_visit.v1", "scenersi.q4.paired_development.v1"}:
        from scenesmith.scene_expert.natural_visit import selected_target
        targets = [selected_target(root, plan)[0]]
    else:
        targets = _held_out_targets(root, plan, cohort)
    roster = bound_json(root, plan["source_roster"], "source roster")
    authorization = bound_json(
        root, plan["source_authorization"], "source authorization"
    )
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
    records = certify_records(bank, sources)
    return {
        "schema_version": ADMISSION_SCHEMA,
        "cohort_sha256": plan["cohort_manifest"]["sha256"],
        "selection_contract": contract,
        "held_out_targets": targets,
        "pair_id": plan["pair_id"],
        "targets": [target for target in targets if target["case_id"] in assigned],
        "source_roster": plan["source_roster"],
        "source_authorization": plan["source_authorization"],
        "memory_sha256": plan["memory_sha256"],
        "records": records,
    }


def certify_records(bank: Path, sources: TrainSources) -> dict:
    """Read back every selectable record for a previously checked target scope."""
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
    return records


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
    path: Path,
    digest: str,
    bank: Path,
    pair_id: str,
    prompt: str,
    *,
    worker_policy: MemoryInjectionPolicy | None = None,
    arm: str = "",
) -> dict:
    """Verify the handoff for this room without opening historical scene originals."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("online bank admission receipt changed")
    receipt = json.loads(data)
    if (
        receipt["schema_version"] != ADMISSION_SCHEMA
        or receipt["pair_id"] != pair_id
        or hashlib.sha256(prompt.encode()).hexdigest()
        not in {target["prompt_sha256"] for target in receipt["targets"]}
    ):
        raise ValueError(
            "online bank admission differs from the assigned pair or prompt"
        )
    verify_bank_bytes(bank, receipt["memory_sha256"])
    if worker_policy is not None:
        actual = asdict(worker_policy)
        mode = actual.pop("mode")
        if admission_bytes(canonical_budget(actual)) != admission_bytes(
            receipt["selection_contract"]["budget"]
        ):
            raise ValueError("effective Worker selector differs from frozen budget")
        observation = worker_observation(digest, prompt, arm, mode, actual)
        target = worker_observation_path(path.parent, prompt)
        try:
            with target.open("xb") as stream:
                stream.write(observation)
        except FileExistsError:
            if target.read_bytes() != observation:
                raise ValueError("conflicting Worker selector observations")
    return receipt["records"]


def worker_observation_path(output: Path, prompt: str) -> Path:
    return output / (
        "selector_" + hashlib.sha256(prompt.encode()).hexdigest() + ".json"
    )


def worker_observation(
    digest: str, prompt: str, arm: str, mode: str, budget: dict
) -> bytes:
    return admission_bytes(
        {
            "admission_sha256": digest,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "arm": arm,
            "mode": mode,
            "budget": canonical_budget(budget),
        }
    )
