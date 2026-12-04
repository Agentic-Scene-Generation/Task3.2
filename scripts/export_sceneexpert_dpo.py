#!/usr/bin/env python3
"""Export critic-grounded SceneExpert trajectories as a validated DPO package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scenesmith.scene_expert.slow_memory.dpo import (
    DEFAULT_TRAINING_TASK_TYPES,
    export_dpo_dataset,
)
from scenesmith.scene_expert.slow_memory.dpo_roster import read_research_roster
from scenesmith.scene_expert.slow_memory.pareto import PARETO_POLICY


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build exact-context chosen/rejected pairs from SceneSmith audit "
            "evidence. Ambiguous rows are retained only as diagnostics."
        )
    )
    parser.add_argument(
        "--trajectory-source",
        type=Path,
        action="append",
        required=True,
        help=(
            "A trajectories.jsonl file or run/output directory. Repeat this "
            "option to combine independent runs."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-quality-margin", type=float, default=0.05)
    parser.add_argument(
        "--preference-policy",
        choices=("strict", "verified_relative_v1", "native_pareto_v1"),
        default="strict",
    )
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--roster-sha256", help="Expected SHA256 of the frozen research roster")
    parser.add_argument(
        "--completion-view", choices=("full", "first_turn"), default="full"
    )
    parser.add_argument(
        "--include-task-type",
        action="append",
        choices=(
            "designer_initial",
            "designer_repair",
            "critic_advice",
            "deterministic_repair",
            "legacy",
        ),
        help=(
            "Repeat to override the default designer-initial/designer-repair task "
            "mix. Critic, deterministic-repair, and legacy rows are audit-only "
            "unless explicitly selected; critic rows still require causal proof."
        ),
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Write diagnostics and exit successfully when no train pair exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    split_document = (
        json.loads(args.split_manifest.read_bytes()) if args.split_manifest else {}
    )
    roster = None
    if args.preference_policy == PARETO_POLICY and "task_source" in split_document:
        roster = read_research_roster(
            args.split_manifest, expected_sha256=args.roster_sha256
        )
    elif args.roster_sha256:
        raise ValueError("--roster-sha256 requires a namespaced native Pareto split manifest")
    manifest = export_dpo_dataset(
        trajectory_sources=args.trajectory_source,
        output_dir=args.output_dir,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        min_quality_margin=args.min_quality_margin,
        preference_policy=args.preference_policy,
        completion_view=args.completion_view,
        split_assignments=split_document.get("split_assignments"),
        frozen_roster=roster,
        include_task_types=(
            set(args.include_task_type)
            if args.include_task_type
            else DEFAULT_TRAINING_TASK_TYPES
        ),
    )
    print(json.dumps(manifest["stats"], indent=2, ensure_ascii=False))
    validation = manifest["validation"]
    if validation["valid"]:
        print(f"Validated DPO package: {args.output_dir / 'manifest.json'}")
        return 0
    if args.allow_empty and validation["errors"] == ["training split is empty"]:
        print(
            "No exact-context pair is available yet; diagnostics were written "
            f"to {args.output_dir / 'rejected_pair_diagnostics.jsonl'}."
        )
        return 0
    print("DPO package is not trainable:", file=sys.stderr)
    for error in validation["errors"]:
        print(f"- {error}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
