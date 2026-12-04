"""Exercise native training admission against an independently pinned roster."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pytest

from scenesmith.scene_expert.slow_memory.campaign import task_id
from scenesmith.scene_expert.slow_memory.dpo import (
    export_dpo_dataset,
    validate_dataset_dir,
)
from scenesmith.scene_expert.slow_memory.dpo_roster import read_research_roster
from scenesmith.scene_expert.slow_memory.paired import write_json
from scenesmith.scene_expert.slow_memory.training import (
    apply_training_profile,
    validate_training_request,
)
from tests.unit.test_initial_pairs import _group, _seal_native_fixture


def _ref(path: Path) -> dict[str, str]:
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _rows(path: Path, rows: list[dict]) -> dict[str, str]:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return _ref(path)


def _frozen_roster(root: Path, *, namespace: str, file: str) -> Path:
    raw_rows, registry_rows, tasks, assignments = [], [], [], {}
    families = defaultdict(list)
    for number in range(101, 115):
        prompt = f"Place two beds in room {number}."
        split = (
            "train" if number <= 109 else ("validation" if number <= 113 else "test")
        )
        family = f"family-{min(number, 108) if split == 'train' else number}"
        raw = {
            "ID": str(number),
            "Description": prompt,
            "Difficulty": "hard",
            "is_house": "FALSE",
        }
        digest = hashlib.sha256(
            json.dumps(
                raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        raw_rows.append(raw)
        registry_rows.append(
            {
                **raw,
                "SceneScope": "single_room",
                "DatasetNamespace": namespace,
                "SourceRowSHA256": digest,
            }
        )
        key = task_id(prompt)
        families[family].append(number)
        assignments[key] = split
        tasks.append(
            {
                "dataset_namespace": namespace,
                "dataset_task_id": number,
                "sceneeval_id": number,
                "task_id": key,
                "prompt": prompt,
                "raw_row_sha256": digest,
                "original_annotation_fields": raw,
                "difficulty": "hard",
                "split": split,
                "task_family": family,
            }
        )
    original = _rows(root / f"{namespace}-original.csv", raw_rows)
    registry = _rows(root / f"{namespace}-registry.csv", registry_rows)
    policy = root / f"{namespace}-policy.json"
    write_json(
        policy,
        {
            "dataset": {"namespace": namespace, "sha256": original["sha256"]},
            "initial_execution_scope": {"IDs": list(range(101, 115))},
        },
    )
    path = root / file
    write_json(
        path,
        {
            "split_frozen": True,
            "tasks": tasks,
            "split_assignments": assignments,
            "task_family_groups": dict(families),
            "task_source": {
                "schema": "sceneexpert.namespaced_prompt_csv_source.v1",
                "namespace": namespace,
                "policy": _ref(policy),
                "original_csv": original,
                "registry_csv": registry,
            },
        },
    )
    return path


def test_training_admission_uses_verified_native_roster_and_independent_families(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    campaign = _frozen_roster(tmp_path, namespace="fixture-pool", file="campaign.json")
    roster = read_research_roster(campaign)
    sources = []
    for task in roster.tasks.values():
        group = _group(
            tmp_path / task.task_id, prompt=task.prompt, task_id=task.task_id
        )
        _seal_native_fixture(group)
        sources.append(group)
    output = tmp_path / "dataset"
    options = {
        "trajectory_sources": sources,
        "preference_policy": "native_pareto_v1",
        "completion_view": "first_turn",
        "include_task_types": {"designer_initial"},
        "frozen_roster": roster,
    }
    manifest = export_dpo_dataset(**options, output_dir=output)
    assert manifest["validation"]["split_counts"] == {
        "train": 9,
        "validation": 4,
        "test": 0,
    }
    assert manifest["research_roster_capacity"]["train"] == {"tasks": 9, "families": 8}
    assert manifest["validation"]["split_independent_groups"]["train"] == 8
    config = apply_training_profile(
        {
            "model": {
                "name_or_path": "Qwen/fixture",
                "max_length": 4096,
                "tool_calling": True,
            },
            "data": {"research_roster": roster.reference()},
            "lora": {"target_modules": ["q_proj"]},
            "training": {"output_dir": str(tmp_path / "unused-training")},
        },
        "furniture_initial_pilot",
    )
    preflight = validate_training_request(config, dataset_dir=output)
    assert preflight["valid"], preflight["errors"]

    train = output / "train.jsonl"
    valid = output / "validation.jsonl"
    (output / "test.jsonl").write_bytes(valid.read_bytes())
    assert not validate_training_request(config, dataset_dir=output)["valid"]
    (output / "test.jsonl").write_bytes(b"")
    saved = train.read_bytes()
    rows = train.read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[0])
    row["provenance"]["roster_binding"]["family"] = "unfrozen-family"
    train.write_text("\n".join([json.dumps(row), *rows[1:]]) + "\n", encoding="utf-8")
    assert "roster_binding_conflicts_with_original" in str(
        validate_dataset_dir(output)["errors"]
    )
    train.write_bytes(saved)

    other_roster = read_research_roster(
        _frozen_roster(tmp_path, namespace="other-pool", file="other-campaign.json")
    )
    other = export_dpo_dataset(
        **(options | {"frozen_roster": other_roster}), output_dir=tmp_path / "other"
    )
    assert other["validation"]["split_counts"]["train"] == 0
    with pytest.raises(ValueError, match="SHA256"):
        read_research_roster(campaign, expected_sha256="0" * 64)
