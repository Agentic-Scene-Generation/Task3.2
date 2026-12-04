"""Offline selection from a frozen recall, using the runtime admission path."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

from scenesmith.scene_expert.memory.contracts import selection_from_record
from scenesmith.scene_expert.memory.coverage import (
    CoverCandidate,
    choose_cover,
    coverage_certificates,
    decision_obligations,
    feasible_cover,
    legacy_record_coverage,
)
from scenesmith.scene_expert.memory.selection_policy import (
    BudgetedMemoryRetriever,
    MemoryInjectionPolicy,
)
from scenesmith.scene_expert.memory.state import state_hash
from scenesmith.scene_expert.memory.store import FastMemoryStore
from scenesmith.scene_expert.native_completion import artifact_sha256
from scenesmith.scene_expert.replay_provenance import TrainSources, bound_json, inside
from scenesmith.scene_expert.schemas import (
    MemoryPack,
    SceneTaskSpec,
    StageRelationContext,
)


def replay_decision(root: Path, manifest: Path, *, target: dict | None = None) -> dict:
    """Reconstruct the decision matrix and evaluate five policies without requests."""
    data = manifest.read_bytes()
    control = json.loads(data)
    version = control.get("schema_version")
    if version not in {
        "sceneexpert.frozen_decision_replay.v1",
        "sceneexpert.frozen_decision_replay.v2",
    }:
        raise ValueError("unsupported decision replay manifest")
    if target is not None and (
        version != "sceneexpert.frozen_decision_replay.v2"
        or control.get("target") != target
    ):
        raise ValueError("decision replay target does not match the frozen assignment")

    def load_input(key: str):
        return bound_json(root, control[key], key)

    bank = inside(root, control["memory_dir"])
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
    if target is not None and (family != target["family"] or stage != target["stage"]):
        raise ValueError("decision replay family or stage differs from frozen target")
    roster = load_input("source_roster") if "source_roster" in control else None
    provenance = TrainSources(root, authorization, family, target, roster=roster)
    if target is not None and not provenance.modern:
        raise ValueError(
            "development batch requires joint, source-backed TRAIN authorization"
        )
    recall_keys = {
        (kind, identifier)
        for kind, ids in (
            ("success", pack.success_case_ids),
            ("failure", pack.failure_case_ids),
            ("skill", pack.skill_names),
        )
        for identifier in ids
    }
    sources = {}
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
        sources[key] = provenance.check_record(key, record, selected)

    obligations, omissions = decision_obligations(task, context, state)
    certificates = {}
    legacy_coverage = {}
    previous_coverage = {}
    layout_coverage = {}
    for key in sorted(recall_keys):
        source = sources[key]
        certificates[key] = []
        legacy_coverage[key] = legacy_record_coverage(records[key], obligations)
        previous_coverage[key] = frozenset(
            cert.obligation_id for cert in coverage_certificates(records[key], obligations, previous=True)
        )
        layout_coverage[key] = frozenset(
            cert.obligation_id
            for cert in coverage_certificates(
                records[key], obligations, layout_only=True
            )
        )
        for cert in coverage_certificates(records[key], obligations):
            witness = source["executions"].get(
                (
                    cert.episode_id,
                    cert.native_check_sha256,
                    cert.source_execution_sha256,
                )
            )
            if witness is None:
                raise ValueError(
                    f"coverage certificate lacks an approved TRAIN execution witness: {key}"
                )
            certificates[key].append({**asdict(cert), "source": witness})

    def summarize(rows) -> dict:
        items = []
        covered = set()
        legacy = set()
        previous = set()
        for row in rows:
            key = (row.memory_type, row.memory_id)
            matches = {cert["obligation_id"] for cert in certificates[key]}
            covered.update(matches)
            legacy.update(legacy_coverage[key])
            previous.update(previous_coverage[key])
            items.append(
                {
                    "key": list(key),
                    "content_hash": row.content_hash,
                    "sources": sources[key]["sources"],
                    "prepared_hint": row.injected_text,
                    "prepared_placement": row.placement_text,
                    "prepared_sha256": state_hash(
                        [row.injected_text, row.placement_text]
                    ),
                    "covers": sorted(matches),
                    "certificates": certificates[key],
                    "legacy_covers": sorted(legacy_coverage[key]),
                    "previous_covers": sorted(previous_coverage[key]),
                    "layout_covers": sorted(layout_coverage[key]),
                    "removed_from_previous": sorted(previous_coverage[key] - matches),
                    "layout_only_obligations": sorted(layout_coverage[key] - matches),
                    "source_relations": row.spatial_relations,
                    "source_placement_experience": row.placement_experience,
                }
            )
        return {
            "objective": len(covered),
            "covered": sorted(covered),
            "records": items,
            "legacy_objective_for_same_selection": len(legacy),
            "legacy_covered": sorted(legacy),
            "previous_objective_for_same_selection": len(previous),
            "previous_covered": sorted(previous),
        }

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

        for edition, coverage in (
            ("legacy", legacy_coverage),
            ("previous", previous_coverage),
            ("layout", layout_coverage),
        ):
            historical_pool = [replace(item, covers=coverage[item.key]) for item in pool]
            for mode in ("coverage_greedy", "coverage_exact"):
                picks, objective = choose_cover(
                    historical_pool,
                    audit["weights"],
                    mode=mode,
                    limits=limits,
                    max_records=policy.max_total_records,
                    max_chars=policy.max_total_chars,
                )
                arms[mode][f"{edition}_selection"] = {
                    "selected": [list(item.key) for item in picks],
                    "objective": objective,
                }

        fixed = ()
        for item in pool:
            if feasible((*fixed, item)):
                fixed = (*fixed, item)
        arms["fixed_order"] = summarize(selections(fixed))
        keys = {tuple(key) for key in audit["selected"]}
        exact_selection = [item for item in pool if item.key in keys]
        counts = Counter(item.key[0] for item in exact_selection)
        cost = sum(item.cost for item in exact_selection)
        matched = [
            pick
            for pick in combinations(pool, len(exact_selection))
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
        "schema_version": "sceneexpert.decision_replay_report.v2",
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "memory_snapshot": store.snapshot_identity(),
        "review_family": family,
        "target": target,
        "scope": (
            "frozen_development_target"
            if target is not None
            else "standalone_diagnostic"
        ),
        "source_roster_sha256": (control.get("source_roster") or {}).get("sha256"),
        "source_authorization_sha256": control["source_authorization"]["sha256"],
        "obligation_count": len(obligations) + len(omissions),
        "coverage": audit,
        "obligation_omissions": omissions,
        "arms": arms,
        "actual_delivery_and_outcome": "unobserved",
    }
