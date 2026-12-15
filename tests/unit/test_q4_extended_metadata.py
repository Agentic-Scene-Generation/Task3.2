"""Fail-closed, test-only extended metadata. Nothing here allocates a split."""

import csv
import io
import json
import os
from collections import defaultdict
from pathlib import Path
from copy import deepcopy

import pytest

from scenesmith.scene_expert.group_census import SOURCE, SOURCE_SHA, row_sha256
from scenesmith.scene_expert.prospective_sources import verified_bytes
from scenesmith.scene_expert.qwen4 import cards, preview, use

NS = cards.NAMESPACE
FAMILIES = {"108": ["108", "117", "126"], "105": ["105"], "146": ["146", "162", "163"]}
CAMPAIGN_SHA = "4ed67bf90659b377b868eb16c5f6b7efae7e8062f38742159216592f47aa2345"


def inventory(root: Path, history: Path) -> dict:
    """Rebuild the candidate families from both campaign trees and all source fields."""

    def rows(path, digest):
        return list(
            csv.DictReader(
                io.StringIO(verified_bytes(path, digest).decode("utf-8-sig"))
            )
        )

    cfg = json.loads(
        verified_bytes(
            Path(use.__file__).with_name("development_preview.json"), use.PROPOSAL
        )
    )
    (target,) = cfg["entries"]
    assert not cfg["approved"] and target["attempt_id"] == "a_preview_461_v2"
    assert target["excluded"] == dict(
        sceneeval500=[179, 325, 334, 473, 474, 478], extended=[132, 133, 134, 147]
    )
    ref = cfg["history"]
    registry = json.loads(verified_bytes(history / ref["path"], ref["sha256"]))
    raw = rows(
        root
        / "tmp/sceneexpert_loop/task_scope_extended100_20261030/text_prompt_annotations.csv",
        cards.CSV_SHA,
    )
    original = {row["ID"]: row for row in raw}
    assert len(raw) == len(original) == 210
    official = {
        preview._normalized(r["Description"]) for r in rows(root / SOURCE, SOURCE_SHA)
    }
    assignments = defaultdict(dict)
    refs = registry["campaigns"]
    paths = {ref["path"] for ref in refs}
    assert len(paths) == len(refs) == 55 and CAMPAIGN_SHA in {
        ref["sha256"] for ref in refs
    }
    assert paths == {
        p.relative_to(root).as_posix()
        for p in root.glob("outputs/slow_memory/*/campaign.json")
    }
    for ref in refs:
        name, digest = ref["path"], ref["sha256"]
        data = verified_bytes(history / name, digest)
        assert data == verified_bytes(root / name, digest)
        for row in json.loads(data)["tasks"]:
            if row.get("dataset_namespace") != NS:
                continue
            key = str(row["dataset_task_id"])
            assert name not in assignments[key]
            assignments[key][name] = row
    report = {}
    for key, family in FAMILIES.items():
        label = next(iter(assignments[key].values()))["task_family"]
        assert (
            sorted(
                k
                for k, records in assignments.items()
                if any(v["task_family"] == label for v in records.values())
            )
            == family
        )
        for member in family:
            for row in assignments[member].values():
                assert row["task_family"] == label and row["split"] == "train"
                assert row["raw_row_sha256"] == row_sha256(original[member])
                assert row["prompt"] == original[member]["Description"]
                assert row["original_annotation_fields"] == original[member]
        assert len(assignments[key]) == 26 and int(key) > 100
        assert all(v["difficulty"].lower() == "hard" for v in assignments[key].values())
        assert preview._normalized(original[key]["Description"]) not in official
        report[key] = dict(
            identity=[NS, key, row_sha256(original[key])],
            family=label,
            members=family,
            prompt_sha256=preview.sha(original[key]["Description"].encode()),
            history_sha256=cfg["history"]["sha256"],
            prior_campaigns=len(assignments[key]),
            prior_splits=["train"],
            new_split=None,
            parent_sha256=None,
            geometry_source="fresh_text",
            prior_geometry_forbidden=True,
            purpose="candidate_collection",
            reader="qwen_reply_review",
            source_signed=False,
            training_authorized=False,
            eligible=False,
            geometry_verified=False,
        )
    return report


def transfer(payload: dict, roster: dict, stage: str) -> bytes:
    """Keep the complete, pinned source key even at the export boundary."""
    if payload != roster["108"] or stage not in (
        "proposal",
        "observation",
        "replay",
        "export",
    ):
        raise ValueError("unbound extended metadata")
    return json.dumps(dict(stage=stage, metadata=payload), sort_keys=True).encode()


@pytest.mark.skipif(not os.getenv("A_PROBE_ROOT"), reason="two frozen campaign trees")
def test_extended_metadata(tmp_path):
    roster = inventory(
        Path(os.environ["A_PROBE_ROOT"]), Path(os.environ["Q4_HISTORY_ROOT"])
    )
    item = deepcopy(roster["108"])
    steps = []
    for stage in ("proposal", "observation", "replay", "export"):
        record = json.loads(transfer(item, roster, stage))
        steps.append(record["stage"])
        item = record["metadata"]
        assert item == roster["108"] and not item["eligible"]
        for change in (
            dict(identity=["sceneeval500", *item["identity"][1:]]),
            dict(identity=[NS, "108", "0" * 64]),
            dict(prior_splits=["train", "validation"]),
            dict(new_split="train"),
            dict(parent_sha256="3045"),
            dict(geometry_source="previous_shell"),
            dict(members=["108"]),
            dict(purpose="paired_engineering_only"),
            dict(training_authorized=True),
            *(
                dict(
                    identity=["sceneeval500", k, item["identity"][2]], new_split="train"
                )
                for k in ("461", "467")
            ),
        ):
            with pytest.raises(ValueError):
                transfer(dict(item, **change), roster, stage)
    path = Path(os.getenv("SCENERSI_Q4_TEST_EVIDENCE", tmp_path))
    (path / "extended.json").write_text(
        json.dumps(dict(metadata_only=True, registry=roster, steps=steps))
    )
