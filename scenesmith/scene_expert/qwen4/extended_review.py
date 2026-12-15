"""Read frozen auxiliary-source history without allocating a development visit."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from ..group_census import row_sha256
from ..prospective_sources import verified_bytes
from ..replay_provenance import bound_json
from .cards import CSV_SHA, NAMESPACE
from .contract import require
from .protection import BASELINE

PRIORITY = ("108", "105", "146")
REGISTER = "4ed67bf90659b377b868eb16c5f6b7efae7e8062f38742159216592f47aa2345"


def _match(task: dict, row: dict, family: str) -> None:
    require(
        task["dataset_namespace"] == NAMESPACE
        and str(task["dataset_task_id"]) == row["ID"]
        and task["original_SceneEvalID"] == row["SceneEvalID"] == ""
        and task["original_annotation_fields"] == row
        and task["prompt"] == row["Description"]
        and task["raw_row_sha256"] == row_sha256(row)
        and task["task_family"] == family
        and task["split"] == "train",
        "auxiliary annotation, provenance or historical split changed",
    )


def review(history: Path, annotations: Path) -> dict:
    """Bind each original row and all observed family members to the frozen campaigns."""
    data = verified_bytes(annotations, CSV_SHA)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    by_id = {row["ID"]: row for row in rows}
    require(len(by_id) == len(rows), "duplicate auxiliary ID")
    plan = bound_json(history, BASELINE, "frozen campaign root")
    refs = bound_json(history, plan["family_review"], "reviewed history")["campaigns"]
    require(
        len({r["path"] for r in refs}) == len(refs) == 55, "incomplete campaign history"
    )
    registers = []
    canonical = None
    for ref in refs:
        tasks = bound_json(history, ref, "prior campaign")["tasks"]
        subset = [t for t in tasks if t.get("dataset_namespace") == NAMESPACE]
        index = {str(t["dataset_task_id"]): t for t in subset}
        require(len(index) == len(subset), "duplicate task in campaign")
        if ref["sha256"] == REGISTER:
            canonical = index
        if index:
            registers.append((ref["path"], index))
    require(canonical is not None, "missing auxiliary register")
    result = []
    for key in PRIORITY:
        row = by_id[key]
        anchor = canonical[key]
        family = anchor["task_family"]
        require(
            family
            and row["Difficulty"] == anchor["difficulty"] == "hard"
            and row["is_house"] == "FALSE",
            "expected Hard single room",
        )
        _match(anchor, row, family)
        members = sorted(k for k, t in canonical.items() if t["task_family"] == family)
        observations = []
        for path, register in registers:
            for member, task in register.items():
                if member in members or task["task_family"] == family:
                    require(member in members, "unexpected auxiliary family member")
                    _match(task, by_id[member], family)
            if key in register:
                observations.append(path)
        result.append(
            dict(
                dataset_task_id=key,
                raw_row_sha256=row_sha256(row),
                original_annotation_fields=row,
                family=family,
                family_ids=members,
                observed_split="train",
                registrations=len(observations),
                campaign_paths=observations,
                backup_only=key == "146",
                status="HOLD",
            )
        )
    return dict(
        scope="metadata_only",
        namespace=NAMESPACE,
        csv_sha256=CSV_SHA,
        family_review=plan["family_review"],
        campaigns=len(refs),
        register_sha256=REGISTER,
        candidates=result,
        assignments=[],
        training_authorized=False,
    )
