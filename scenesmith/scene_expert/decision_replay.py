"""Offline selection from a frozen recall, using the runtime admission path."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

from scenesmith.scene_expert.memory.contracts import selection_from_record
from scenesmith.scene_expert.memory.coverage import (
    CoverCandidate,
    decision_obligations,
    feasible_cover,
    record_coverage,
)
from scenesmith.scene_expert.memory.selection_policy import (
    BudgetedMemoryRetriever,
    MemoryInjectionPolicy,
)
from scenesmith.scene_expert.memory.state import state_hash
from scenesmith.scene_expert.memory.store import FastMemoryStore
from scenesmith.scene_expert.model_routing import is_sha256
from scenesmith.scene_expert.native_completion import artifact_sha256
from scenesmith.scene_expert.schemas import (
    MemoryPack,
    SceneTaskSpec,
    StageRelationContext,
)


def replay_decision(root: Path, manifest: Path) -> dict:
    """Reconstruct the decision matrix and evaluate five policies without requests."""
    data = manifest.read_bytes()
    control = json.loads(data)
    if control.get("schema_version") != "sceneexpert.frozen_decision_replay.v1":
        raise ValueError("unsupported decision replay manifest")

    def inside(path: str) -> Path:
        resolved = (root / path).resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError("decision replay inputs must stay within the project")
        return resolved

    def load_input(key: str):
        ref = control[key]
        content = inside(ref["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != ref["sha256"]:
            raise ValueError(f"frozen decision input changed: {key}")
        return json.loads(content)

    bank = inside(control["memory_dir"])
    names = {
        "manifest.json",
        "events.jsonl",
        "success_cases.jsonl",
        "failure_cases.jsonl",
        "skills.jsonl",
    }
    expected = control["memory_sha256"]
    if expected.keys() != names or any(
        not (bank / name).resolve().is_relative_to(bank)
        or artifact_sha256(bank / name) != expected[name]
        for name in names
    ):
        raise ValueError("decision replay requires the intact frozen memory bank")
    store = FastMemoryStore(str(bank), read_only=True)
    task = SceneTaskSpec.model_validate(load_input("task_spec"))
    context = StageRelationContext.model_validate(load_input("relation_context"))
    state = load_input("observation")
    pack = MemoryPack.model_validate(load_input("recall"))
    stage = context.stage
    budget = control["budget"]
    draws, seed, tolerance = (
        control[key] for key in ("random_draws", "random_seed", "match_tolerance_chars")
    )
    if (
        any(type(value) is not int for value in (draws, seed, tolerance))
        or "mode" in budget
        or not 1 <= draws <= 1000
        or tolerance < 0
    ):
        raise ValueError(
            "decision replay requires a fixed budget and typed random controls"
        )
    exact = BudgetedMemoryRetriever(
        None, store=store, policy=MemoryInjectionPolicy(**budget, mode="coverage_exact")
    )
    records = exact._record_index()
    authorization = load_input("source_authorization")
    family = control["review_family"]
    if (
        authorization.get("schema_version") != "sceneexpert.replay_train_sources.v1"
        or not isinstance(authorization.get("reviewer"), str)
        or not authorization["reviewer"].strip()
        or not isinstance(family, str)
        or not family.strip()
    ):
        raise ValueError(
            "source authorization must identify approved training provenance"
        )
    approved = set()
    for row in authorization["sources"]:
        if (
            row.get("split") != "train"
            or row.get("family") == family
            or not all(
                isinstance(row.get(key), str) and row[key].strip()
                for key in ("family", "namespace", "task_id", "run_id")
            )
            or not is_sha256(row.get("raw_row_sha256"))
        ):
            raise ValueError(
                "frozen memory crosses the training or review family boundary"
            )
        identity = row["task_id"], row["run_id"]
        if identity in approved:
            raise ValueError(
                "source authorization contains duplicate task and run identities"
            )
        approved.add(identity)
    recall_keys = {
        (kind, identifier)
        for kind, ids in (
            ("success", pack.success_case_ids),
            ("failure", pack.failure_case_ids),
            ("skill", pack.skill_names),
        )
        for identifier in ids
    }
    for key in sorted(recall_keys):
        record = records.get(key)
        if record is None:
            raise ValueError(f"frozen recall references an unavailable record: {key}")
        selected = selection_from_record(
            record,
            rank=1,
            memory_dir=bank,
            bank_id=store.bank_id,
            bank_revision=store.revision,
        )
        if (
            not selected.source_task_ids
            or not selected.source_run_ids
            or any(
                not any(
                    (task_id, run_id) in approved for run_id in selected.source_run_ids
                )
                for task_id in selected.source_task_ids
            )
            or any(
                not any(
                    (task_id, run_id) in approved
                    for task_id in selected.source_task_ids
                )
                for run_id in selected.source_run_ids
            )
        ):
            raise ValueError(f"recall record has unapproved provenance: {key}")

    obligations, omissions = decision_obligations(task, context, state)

    def summarize(rows) -> dict:
        items = []
        covered = set()
        for row in rows:
            key = (row.memory_type, row.memory_id)
            matches = record_coverage(records[key], obligations)
            covered.update(matches)
            items.append(
                {
                    "key": list(key),
                    "content_hash": row.content_hash,
                    "sources": {
                        "task_ids": row.source_task_ids,
                        "run_ids": row.source_run_ids,
                    },
                    "prepared_hint": row.injected_text,
                    "prepared_placement": row.placement_text,
                    "prepared_sha256": state_hash(
                        [row.injected_text, row.placement_text]
                    ),
                    "covers": sorted(matches),
                    "source_relations": row.spatial_relations,
                    "source_placement_experience": row.placement_experience,
                }
            )
        return {"objective": len(covered), "covered": sorted(covered), "records": items}

    outputs = {}
    for mode in ("priority", "coverage_greedy", "coverage_exact"):
        selector = (
            exact
            if mode == "coverage_exact"
            else BudgetedMemoryRetriever(
                None, store=store, policy=MemoryInjectionPolicy(**budget, mode=mode)
            )
        )
        outputs[mode] = selector.select_recalled(pack, task, stage, context, state)
    audit = outputs["coverage_exact"].selection_policy["coverage"]
    arms = {
        mode: {
            **summarize(result.selections),
            "decisions": [entry.model_dump() for entry in result.selection_decisions],
        }
        for mode, result in outputs.items()
    }
    if not audit["pool_exceeds_bound"]:
        pool = [
            CoverCandidate(
                key=tuple(row["key"]),
                cost=row["cost"],
                rank=row["rank"],
                covers=frozenset(row["covers"]),
                payload_key=row["payload_sha256"],
                excludes=frozenset(tuple(key) for key in row["excludes"]),
            )
            for row in audit["pool"]
        ]
        policy = exact.policy
        limits = {
            "success": policy.max_success_cases,
            "failure": policy.max_failure_cases,
            "skill": policy.max_skills,
        }

        def feasible(pick):
            return feasible_cover(
                pick,
                limits=limits,
                max_records=policy.max_total_records,
                max_chars=policy.max_total_chars,
            )

        def selections(pick):
            return [
                selection_from_record(
                    records[item.key],
                    rank=item.rank,
                    memory_dir=bank,
                    bank_id=store.bank_id,
                    bank_revision=store.revision,
                )
                for item in pick
            ]

        fixed = ()
        for item in pool:
            if feasible((*fixed, item)):
                fixed = (*fixed, item)
        arms["fixed_order"] = summarize(selections(fixed))
        keys = {tuple(key) for key in audit["selected"]}
        target = [item for item in pool if item.key in keys]
        counts = Counter(item.key[0] for item in target)
        cost = sum(item.cost for item in target)
        matched = [
            pick
            for pick in combinations(pool, len(target))
            if feasible(pick)
            and Counter(item.key[0] for item in pick) == counts
            and abs(sum(item.cost for item in pick) - cost) <= tolerance
        ]
        rng = random.Random(seed)
        arms["matched_random"] = {
            "matched_subsets": len(matched),
            "seed": seed,
            "draws": (
                [summarize(selections(rng.choice(matched))) for _ in range(draws)]
                if matched
                else []
            ),
        }
    else:
        arms["fixed_order"] = arms["matched_random"] = {
            "reason": "recall_pool_exceeds_bound"
        }
    return {
        "schema_version": "sceneexpert.decision_replay_report.v1",
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "memory_snapshot": store.snapshot_identity(),
        "review_family": family,
        "source_authorization_sha256": control["source_authorization"]["sha256"],
        "obligation_count": len(obligations) + len(omissions),
        "coverage": audit,
        "obligation_omissions": omissions,
        "arms": arms,
        "actual_delivery_and_outcome": "unobserved",
    }
