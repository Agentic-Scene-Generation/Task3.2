"""Unsigned preview of unsigned development additions. Never a launch or split."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..group_census import EXPOSED, SOURCE, SOURCE_SHA, official_rows, row_sha256
from ..natural_visit import campaign_membership
from ..prospective_sources import verified_bytes
from .contract import require, sha
from .visit import RESERVED


def _hard(row: dict) -> bool:
    return (
        int(row["ID"]) > 100
        and row["SceneScope"] == "single_room"
        and row["Difficulty"].lower() == "hard"
        and bool(row["OORel"].strip() or row["OARel"].strip())
    )


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def union(config: dict, rows: dict, folds: dict, cohort: dict) -> dict:
    """Check one proposed engineering attempt per family against all historical folds."""
    require(
        config["schema"] == "scenersi.development.preview.v1"
        and config["approved"] is False
        and config["namespace"] == "sceneeval500"
        and config["csv_sha256"] == SOURCE_SHA
        and config["entries"]
        and re.fullmatch("[0-9a-f]{64}", config["proposal_sha256"]),
        "invalid preview",
    )
    lineage = cohort["lineage"]
    hard = {k for k, row in rows.items() if _hard(row)}
    train = {k for k in hard if folds.get(k) == {"train"}}
    require(train <= lineage.keys(), "missing historical train lineage")
    old = {i for ids in cohort["eligible_by_family"].values() for i in ids}
    available = {i for i in train if lineage[i].get("geometry_source") == "fresh_text"}
    blocked = set(lineage) | set(folds) | RESERVED | EXPOSED
    families = {_normalized(r["family"]) for r in lineage.values()}
    aliases = {
        s for r in lineage.values() for s in [r["prompt_sha256"], *r.get("aliases", [])]
    }
    attempts = set()
    new = {}
    for entry in config["entries"]:
        k = entry["case_id"]
        family = _normalized(entry["family"])
        attempt = entry["attempt_id"]
        neighbors = entry["excluded"]
        require(
            set(neighbors) == {"sceneeval500", "extended"}
            and all(
                isinstance(ids, list)
                and ids
                and all(type(i) is int and i > 0 for i in ids)
                for ids in neighbors.values()
            ),
            "missing exclusions",
        )
        excluded = {str(i) for i in neighbors["sceneeval500"]}
        require(
            excluded <= rows.keys()
            and not excluded.intersection(new)
            and k not in excluded,
            "neighbor conflict",
        )
        require(
            k in hard
            and k not in blocked
            and family
            and family not in families
            and entry["prompt_sha256"] not in aliases
            and attempt not in attempts
            and re.fullmatch("[A-Za-z0-9_-]+", attempt),
            "source collision",
        )
        row = rows[k]
        require(
            sha(row["Description"].encode()) == entry["prompt_sha256"]
            and row_sha256(row) == entry["raw_row_sha256"]
            and not any(
                _normalized(r["Description"]) == _normalized(row["Description"])
                for i, r in rows.items()
                if i != k
            ),
            "changed or duplicated prompt",
        )
        require(
            entry["purpose"] == "paired_engineering_only"
            and entry["split"] is None
            and entry["users"] == ["A", "B"]
            and entry["source_priority"] == "B"
            and entry["training"] is False
            and entry["official_test"] is False
            and entry["parent_sha256"] is None
            and entry["geometry_source"] == "fresh_text"
            and entry["inclusion_probability"] == [1, 1],
            "unauthorized development purpose",
        )
        new[k] = entry
        families.add(family)
        attempts.add(attempt)
        blocked.update(excluded | {k})
    return dict(
        scope="unsigned_preview",
        authorized=False,
        train_assignments_added=0,
        official=len(rows),
        hard=len(hard),
        historical_ids=len(folds),
        hard_train=len(train),
        unassigned=len(hard - folds.keys()),
        fresh_train=sorted(available),
        old_frame=sorted(old),
        remaining_q4=sorted((available & old) - RESERVED),
        development=new,
        union_ids=len(set(folds) | new.keys()),
    )


def preview(root: Path, config: dict) -> dict:
    """Consult only the pinned annotation, lineage and campaign metadata."""
    rows = {r["ID"]: r for r in official_rows(root / SOURCE)}
    folds, history = campaign_membership(root, rows)
    ref = config["history"]
    path = (root / ref["path"]).resolve()
    require(path.is_relative_to(root.resolve()), "outside history")
    cohort = json.loads(verified_bytes(path, ref["sha256"]))
    require(
        {r["path"]: r["sha256"] for r in cohort["campaigns"]} == history,
        "foreign history",
    )
    return dict(
        union(config, rows, folds, cohort),
        campaigns=len(history),
        history_sha256=ref["sha256"],
    )


def unsigned_development(root: Path) -> dict:
    """Make a non-executable development draft. Never borrow a prior grant or bank."""
    from ..natural_visit import baseline_stage_budget
    from .contract import ALIAS, BUNDLE_SHA, TEMPLATE_SHA, effort
    from .use import DEVELOPMENT, PROPOSAL, READERS

    raw = verified_bytes(Path(__file__).with_name("development_preview.json"), PROPOSAL)
    result = preview(root, json.loads(raw))
    (task,) = result["development"].values()
    purpose = task["purpose"]
    return dict(
        schema_version=DEVELOPMENT,
        approved=False,
        proposal_sha256=PROPOSAL,
        history_sha256=result["history_sha256"],
        campaigns=result["campaigns"],
        dataset_namespace="sceneeval500",
        target=dict(task, namespace="sceneeval500"),
        owner="A",
        isolated=True,
        execution_order=["A", "B"],
        arm_order=["base"],
        purpose=purpose,
        use_purpose=purpose,
        allowed_consumers=READERS[purpose],
        training_authorized=False,
        fast_condition="cold_empty",
        stage_budget=baseline_stage_budget(),
        q4_visit=dict(
            training=False,
            model=ALIAS,
            bundle_sha256=BUNDLE_SHA,
            template_sha256=TEMPLATE_SHA,
            designer_effort=effort("furniture", "designer"),
            preserve_thinking=True,
        ),
        render=dict(engine="EEVEE", resolution=1536, samples=4, views=["top", "side"]),
    )


def prepare_development(history: Path, processor_tree: Path, destination: Path) -> dict:
    """Build unsigned 461 materials in a new directory, never a launch or approval."""
    from ..bank_admission import BANK_FILES, verify_bank_bytes
    from ..memory.store import FastMemoryStore
    from ..replay_provenance import bound_json
    from ..slow_memory.repair_index import preregister, preflight_semantics
    from ..slow_memory.repair_policy import SCHEMA, model_for
    from ..slow_memory.paired import digest
    from . import contract as q, processor, protection, visit

    plan = unsigned_development(history)
    target = plan["target"]
    require(
        target["case_id"] == "461"
        and target["purpose"] == "paired_engineering_only"
        and target["training"] is False
        and target["parent_sha256"] is None,
        "not the registered engineering control",
    )
    (row,) = [
        r for r in official_rows(history / SOURCE) if r["ID"] == target["case_id"]
    ]
    require(row_sha256(row) == target["raw_row_sha256"], "wrong original annotation")
    prompt = row["Description"]
    baseline = bound_json(history, protection.BASELINE, "observation schema")
    spec = baseline["repair_observation"]
    spec["template_sha256"] = q.TEMPLATE_SHA
    spec["protections"] = [
        "door_clearance",
        "navigable_access",
        "inside_room",
        "no_new_collision",
        "tool_chest_against_back_wall_close_to_door",
        "stool_in_front_of_workbench",
        "low_shelf_beside_stool",
        "no_regression_of_established_relations",
    ]
    pred = spec["semantics"]["primary"]["predicate"]
    pred["subjects"]["category"] = "workbench"
    pred["targets"]["category"] = "window"
    observation = preregister(
        spec, prompt, {"primary": ["workbench positioned near a small window"]}
    )
    preflight_semantics(observation, prompt)
    require(
        observation["prompt_sha256"] == target["prompt_sha256"],
        "wrong development prompt",
    )
    compat = "q4_processor/tokenizer-compat"
    mapping = processor.verify(processor_tree, compat)
    mapping.update(template_sha256=q.TEMPLATE_SHA)
    destination.mkdir(exist_ok=False)
    bank = destination / "cold"
    bank.mkdir()
    FastMemoryStore(str(bank))
    hashes = {name: q.file_sha(bank / name) for name in BANK_FILES}
    verify_bank_bytes(bank, hashes)
    require(
        all(not (bank / n).stat().st_size for n in hashes if n != "manifest.json"),
        "nonempty cold bank",
    )
    (projector,) = [
        p["sha256"] for p in q.bundle()["parts"] if p["role"] == "projection"
    ]
    policy = dict(
        schema=SCHEMA,
        condition="base",
        base_model=q.ALIAS,
        base_sha256=q.BUNDLE_SHA,
        processor_sha256=mapping["processor_sha256"],
        fast_sha256=digest(hashes),
        mmproj_sha256=projector,
    )
    require(
        model_for(policy, "furniture", "designer", "request_design_change") == q.ALIAS,
        "policy drift",
    )
    path = destination / "behavior.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(policy, f, sort_keys=True)
    ref = dict(path=path.name, sha256=q.file_sha(path))
    require(
        bound_json(destination, ref, "unsigned behavior") == policy, "unreadable policy"
    )
    plan.update(
        behavior_policy=ref,
        policy_content_sha256=row_sha256(policy),
        memory_dir=bank.name,
        memory_sha256=hashes,
        budget=baseline["budget"],
        processor_path=compat,
        inclusion_probability=target["inclusion_probability"],
        repair_observation=observation,
        checks=dict(
            returned=["workbench_near_small_window", *observation["protections"]],
            final=[
                "all_original_counts_attributes_relations",
                "workbench_near_small_window",
                "pegboard_above_workbench",
                "hammer_and_screwdriver_side_by_side_on_workbench",
                "nails_and_paint_on_low_shelf",
                "fluorescent_light_on_ceiling",
                "no_severe_scene_damage",
                "furniture_preserved",
                *observation["protections"],
            ],
        ),
    )
    plan["q4_visit"].update(
        schema=visit.VERSION,
        profile=q.profile(),
        views=["top", "side"],
        render=dict(engine="EEVEE", pixels=1536, samples=4),
        stage_budget=visit._budget(),
        attempts=1,
        mapping=mapping,
    )
    with (destination / "unsigned.json").open("x", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    data = verified_bytes(args.config, args.sha256)
    print(
        json.dumps(
            dict(preview(args.root, json.loads(data)), config_sha256=args.sha256),
            ensure_ascii=False,
        )
    )
