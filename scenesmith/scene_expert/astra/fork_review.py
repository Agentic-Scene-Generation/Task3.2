"""Reconcile the B-only December 15 PI metadata without opening room states.

No enrollment, source selection, or authorization. This is an immutable
eligibility audit of the referenced receipts, never a live job inventory.
"""

from __future__ import annotations

import argparse
import re
import time
from itertools import combinations
from pathlib import Path

from .attribution import ISOLATED, daily
from .front_audit import CSV_SHA, _pinned, _quantity_conflicts, _rows, public_front
from .responses_wire import digest, require, sha
from .run import CSV, ROOT, package, verify, write

_PINS = {
    "lineage": (
        "pi_lineage_W7erb2UZ",
        "20fe4b8458c115f392985962553540c581fb3ce5b6d2d0a7a035b929ec19fe60",
    ),
    "raw": (
        "pi_raw_anRwxNq0",
        "b4def26b1bb0e33e6f1ad03f3ed613836e0663d6a8ab0075f5cb9d4b8c72348c",
    ),
    "review": (
        "pi_review_AqSILmrq",
        "ad8e15516a4fad943047d853ec30b09330bc033065cb56b13b853311797e032f",
    ),
}


def isolation(labels: dict[str, tuple[str, str]]) -> tuple[list[list[str]], list[dict]]:
    """Connected components of family and reviewed public-relation edges."""
    groups = {k: {k} for k in labels}
    edges = []
    for a, b in combinations(sorted(labels), 2):
        for i, reason in enumerate(("historical_family", "public_neighbour")):
            if labels[a][i] and labels[a][i] == labels[b][i]:
                edges.append({"pair": [a, b], "reason": reason})
                component = groups[a] | groups[b]
                for key in component:
                    groups[key] = component
    return [sorted(groups[k]) for k in sorted(groups) if k == min(groups[k])], edges


def review_metadata(directory: Path, *, afs: bool) -> dict:
    """Check the external evidence and expose precisely which side is missing."""
    meta = {
        name: _pinned(
            directory / (f"src/tmp/{folder}/result.json" if afs else f"{name}.json"),
            pin,
        )
        for name, (folder, pin) in _PINS.items()
    }
    lineage, raw, plan = meta["lineage"], meta["raw"], meta["review"]
    require(
        lineage["root_digest"] == CSV_SHA
        and plan["input_metadata"] == _PINS["lineage"][1]
        and lineage["metadata_only"]
        and not lineage["approved"]
        and not plan["authority"]
        and not plan["approved"]
        and plan["assignment"] is None
        and not plan["live"],
        "scope changed, require a new audit",
    )
    corpus = _rows(CSV)
    labels = {}
    priority = {}
    for case, row in lineage["priorities"].items():
        original, pin = corpus[int(case)]
        text = public_front(original["Description"])
        require("cues" in text and not row["authorized"], "priority status changed")
        labels[case] = (row["family"], text["kind"])
        priority[case] = {
            "identity": ["sceneeval500", case, pin],
            "relation": text["kind"],
            "family": row["family"],
            "classification": row["classification"],
            "geometry": row["geometry"],
            "text_only": True,
        }
    groups, edges = isolation(labels)
    require(len(groups) == 1 and set(groups[0]) == ISOLATED, "isolation drift")
    # Independent reading of the public unit, with the original scorer intact.
    head = {}
    for i, (row, _) in corpus.items():
        if "a pair of headphones" in row["Description"].lower():
            head[str(i)] = [
                v.strip()
                for k in ("ObjCount", "OORel")
                for v in row[k].split(";")
                if "headphones" in v
            ]
    require(head == lineage["headphones"], "unit reference changed")
    conflict = _quantity_conflicts(corpus[422][0])
    require(
        len(conflict) == 1
        and conflict[0]["category"] == "headphones"
        and conflict[0]["count"] == 1
        and conflict[0]["relation"] == "eq,2,within,0,bookshelf,headphones",
        "label conflict drift",
    )
    consumer, scope = raw["consumer"], raw["B_scope"]
    require(
        consumer["offline_only"]
        and consumer["expert_rows"] == 0
        and consumer["delivery"] is None
        and not scope["assignment"]
        and not scope["scene_reads"]
        and not raw["draft"]["approved"],
        "unexpected source or receiver, reopen PI audit",
    )
    # Negative proof on the fixed receipt set. Never count individual replies,
    # old TRAIN labels or a future slot as paired history or a visible state.
    exclusions = {
        "A": (
            ["offline_no_delivery_pair"]
            if consumer["offline_only"] and consumer["delivery"] is None
            else []
        ),
        "B": (
            ["text_only_no_visible_state"]
            if scope["scope"] == "text_only" and not scope["scene_reads"]
            else []
        ),
        "priority": (
            ["unapproved_component"]
            if not any(r["authorized"] for r in lineage["priorities"].values())
            else []
        ),
        "extended": (
            ["metadata_only"]
            if lineage["metadata_only"] and not lineage["approved"]
            else []
        ),
        "461": (
            ["unassigned_development"]
            if plan["assignment"] is None and not plan["authority"]
            else []
        ),
    }
    require(all(exclusions.values()), "unresolved eligibility, new PI review required")
    return {
        "evidence": {k: v[1] for k, v in _PINS.items()},
        "priority": priority,
        "components": groups,
        "edges": edges,
        "protected": sorted(
            k for k, v in priority.items() if v["classification"] == "protected"
        ),
        "headphones": head,
        "422_internal": {
            "pairs_in_bookshelf": 1,
            "raw_conflict": conflict,
            "official_unchanged": True,
            "dependent_joint_pass": None,
        },
        "source_queue_metadata_only": list(lineage["source_queue"]),
        "excluded": exclusions,
        "offline_arms": consumer["arms"],
        "expert_rows": consumer["expert_rows"],
        "cold_review_only": plan["scope"],
        "formal_missing": plan["missing"],
        "independent_pairs": 0,
        "approved_paired_donors": 0,
        "approved_receiver_pre_states": 0,
        "stop": ["no_authorized_external_pair", "no_independent_receiver_pre_state"],
        "scope": "frozen_metadata_only",
        "assignment": False,
        "live": False,
        "train": False,
    }


def main() -> None:
    """Create exclusive, checksummed B receipts using the existing allow-list."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--afs", action="store_true")
    args = parser.parse_args()
    require(re.fullmatch("[a-zA-Z0-9_-]{1,72}", args.tag), "invalid tag")
    target = ROOT / args.tag
    require(not target.with_suffix(".zip").exists(), "existing package")
    target.mkdir(parents=True, mode=0o700)
    start = time.monotonic()
    status = "incomplete"
    try:
        files = {
            p.name: sha(p.read_bytes())
            for p in sorted(Path(__file__).parent.glob("*.py"))
        }
        write(target / "revision.json", files)
        report = review_metadata(args.directory, afs=args.afs)
        write(target / "sources.json", report)
        write(
            target / "checks.json",
            {"report": digest(report), "scope": "metadata_only", "scene_reads": 0},
        )
        write(target / "accounting.json", daily({}, {}))
        status = "no_authorized_pair"
    finally:
        write(
            target / "outcome.json",
            {"status": status, "seconds": time.monotonic() - start},
        )
        verify(package(target))


if __name__ == "__main__":
    main()
