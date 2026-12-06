"""Inventory explicit SceneEval furniture group candidates before assigning any split."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

SOURCE = Path("scripts/assets/annotations.csv")
SOURCE_SHA = "1cee1fb5ee2e62b60a56de46fa2366f45d101d54668862c0a114f5200b838303"
EXPOSED = {"370", "406", "424", "442"}


def official_rows(source: Path) -> list[dict]:
    """Read original rows only after verifying the full official annotation."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("official annotation SHA-256 differs")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def row_sha256(row: dict) -> str:
    identity = json.dumps(
        row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(identity.encode()).hexdigest()


def census(source: Path) -> dict:
    """Keep original role tokens and counts; annotation hit alone assigns no family."""
    counts = Counter()
    candidates = []
    rows = official_rows(source)
    for row in rows:
        if int(row["ID"]) <= 100:
            continue
        counts[row["Difficulty"]] += 1
        if row["Difficulty"] != "hard":
            continue
        groups = []
        for expression in row["OORel"].split(";"):
            fields = [field.strip() for field in expression.split(",")]
            if len(fields) >= 6 and fields[2] == "surround":
                groups.append(
                    dict(original=expression, anchor=fields[4], members=fields[5:])
                )
        if groups:
            candidates.append(
                dict(
                    namespace="sceneeval500",
                    task_id=row["ID"],
                    raw_row_sha256=row_sha256(row),
                    description=row["Description"],
                    scene_scope=row["SceneScope"],
                    groups=groups,
                    exposure=(
                        "development"
                        if row["ID"] in EXPOSED
                        else "requires_history_review"
                    ),
                )
            )
    six = [
        r["task_id"]
        for r in candidates
        if any(
            g["anchor"] == "table"
            and len(g["members"]) == len(set(g["members"])) == 6
            and all(m.partition(":")[0] == "chair" for m in g["members"])
            for g in r["groups"]
        )
    ]
    return dict(
        source_sha256=SOURCE_SHA,
        rows=len(rows),
        id_gt_100=dict(counts),
        hard_surround_rows=len(candidates),
        hard_six_chairs_table_ids=six,
        candidates=candidates,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    print(json.dumps(census(parser.parse_args().source), ensure_ascii=False, indent=2))
