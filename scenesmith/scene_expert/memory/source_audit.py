"""Read a bounded set of original TRAIN archives for H1 source review."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from scenesmith.scene_expert.memory.coverage import _plain_selector
from scenesmith.scene_expert.memory.evidence import (
    constraint_observation,
    evidence_hash,
)
from scenesmith.scene_expert.memory.placement import _pair_check_index
from scenesmith.scene_expert.replay_provenance import bound_file, inside

_RELATIONS = {"near", "next_to", "on_top_of"}
_STAGES = ("floor_plan", "furniture", "wall_mounted", "ceiling_mounted", "manipuland")


def capture_inventory(activity: dict) -> list[dict]:
    """Read native stage entries and attempts, including disabled and empty captures."""
    stages = activity.get("stages") or {}
    history = activity.get("stage_attempt_history") or []
    entries = [
        *((row["stage"], row["entry"], index) for index, row in enumerate(history)),
        *((stage, row, None) for stage, row in stages.items()),
    ]
    result = []
    for stage, entry, attempt in entries:
        capture = entry.get("placement_episodes")
        if capture is None:
            status, count = "capture_missing", None
        elif (
            not isinstance(capture, dict)
            or not isinstance(capture.get("episodes"), list)
            or any(not isinstance(episode, dict) for episode in capture["episodes"])
        ):
            status, count = "capture_invalid", None
        else:
            count = len(capture["episodes"])
            if capture.get("disabled") is True:
                status = "disabled_conflict" if count else "disabled"
            elif count:
                status = "episodes_present"
            elif capture.get("warnings"):
                status = "empty_with_warnings"
            else:
                status = "empty"
        result.append(
            {
                "stage": stage,
                "prior_attempt": attempt,
                "status": status,
                "episodes": count,
            }
        )
    result.extend(
        {
            "stage": stage,
            "prior_attempt": None,
            "status": "stage_missing",
            "episodes": None,
        }
        for stage in _STAGES
        if stage not in stages
    )
    return result


def report_relations(report: dict) -> dict:
    """Join results to canonical explicit furniture rows before projecting instances."""
    case = report.get("case_pack") or {}
    constraints = (case.get("intent_contract") or {}).get("constraints") or []
    counts = Counter(row.get("constraint_id") for row in constraints)
    eligible = {
        row["constraint_id"]: row
        for row in constraints
        if row.get("constraint_id")
        and counts[row["constraint_id"]] == 1
        and row.get("source") == "explicit_prompt"
        and row.get("stage") == "furniture"
        and row.get("strength", "hard") == "hard"
        and row.get("relation") in _RELATIONS
    }
    checks = []
    verdicts = Counter()
    for result in report.get("results") or []:
        declared = (result.get("evidence") or {}).get("intent_constraint") or {}
        constraint = eligible.get(declared.get("constraint_id"))
        if (
            constraint is None
            or str(result.get("check_id") or "").startswith("intent_execution__")
            or result.get("scoring_tier") != "core"
        ):
            continue
        verdicts[result.get("label", "unknown")] += 1
        if result.get("primary_object") and result.get("related_objects"):
            checks.append(constraint_observation(result, constraint, "furniture"))
    projection = _pair_check_index(
        {
            "stage": "furniture",
            "relation_context": {"hard_constraints": list(eligible.values())},
            "verify_report": {"hard_check_report": {"constraint_evidence": checks}},
        }
    )
    return {
        "report_stage": case.get("stage") or report.get("stage"),
        "eligible_constraint_ids": sorted(eligible),
        "core_verdicts": dict(verdicts),
        "core_pass_checks_with_endpoints": sum(
            check["label"] == "pass" for check in checks
        ),
        "selected_passing_pairs": [
            {
                "subject_id": subject,
                "anchor_id": anchor,
                "check_id": row["check"]["check_id"],
                "native_check_sha256": row["check"]["result_hash"],
                "predicate": relation["relation"],
                "subject_category": (relation.get("subjects") or {}).get("category"),
                "anchor_category": (relation.get("targets") or {}).get("category"),
                "single_instance_selectors": bool(
                    _plain_selector(relation.get("subjects"))
                    and _plain_selector(relation.get("targets"))
                ),
            }
            for (subject, anchor), rows in sorted(projection.items())
            for row in rows
            if row["status"] == "verified_pass"
            for relation in (row["constraint"],)
        ],
    }


def _read(path: Path) -> tuple[dict | list, str]:
    data = path.read_bytes()
    value = json.loads(data)
    if not isinstance(value, (dict, list)):
        raise ValueError(f"Expected a JSON object or array in {path.name}")
    return value, hashlib.sha256(data).hexdigest()


def _csv(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))


def audit_archives(
    project: Path, campaign: Path, paired: list[int], complete_runs: list[int]
) -> dict:
    """Inventory only explicitly designated archives against the frozen TRAIN registry."""
    project = project.resolve()
    campaign = inside(project, str(campaign))
    roster, roster_sha = _read(campaign)
    source = roster["task_source"]
    original = source["original_csv"]
    raw_rows = _csv(bound_file(project, original, "original annotation"))
    raw = {row["ID"]: row for row in raw_rows}
    tasks = {str(row["dataset_task_id"]): row for row in roster["tasks"]}
    if (
        len(raw) != len(raw_rows)
        or len(tasks) != len(roster["tasks"])
        or source.get("namespace")
        != roster.get("dataset_namespace", source.get("namespace"))
    ):
        raise ValueError("Ambiguous annotation namespace or duplicate registered task")

    def ref(path: Path) -> str:
        return path.relative_to(project).as_posix()

    def assignment(
        identifier: str, prompt: str, selected: dict | None, location: Path
    ) -> dict:
        task, row = tasks.get(identifier, {}), raw.get(identifier, {})
        expected = hashlib.sha256(
            json.dumps(
                row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        status = "eligible"
        if (
            not row
            or not task
            or row.get("Description") != prompt
            or task.get("prompt") != prompt
            or task.get("raw_row_sha256") != expected
            or task.get("original_annotation_fields") != row
            or selected is not None
            and (
                selected.get("raw_row_sha256") != expected
                or selected.get("dataset_namespace") != source.get("namespace")
                or selected.get("split") != task.get("split")
                or selected.get("task_family") != task.get("task_family")
            )
        ):
            status = "annotation_conflict"
        elif task.get("split") != "train":
            status = "outside_train"
        elif (
            not identifier.isascii()
            or not identifier.isdecimal()
            or int(identifier) <= 100
            or row.get("is_house", "").casefold() != "false"
            or row.get("Difficulty", "").casefold() not in {"medium", "hard"}
        ):
            status = "outside_complex_single_room"
        return {
            "case_id": identifier,
            "family": task.get("task_family"),
            "split": task.get("split"),
            "assignment": ref(location),
            "state": status,
            "reports": [],
        }

    def reports(paths: list[Path], item: dict) -> None:
        if not paths:
            item["reports"].append({"state": "report_missing"})
        for path in paths:
            row = {"path": ref(path)}
            try:
                if not path.resolve().is_relative_to(project):
                    raise ValueError("report escapes project")
                report, sha = _read(path)
                case = report["case_pack"]
                prompt = case.get("original_task_instruction") or case.get(
                    "task_instruction"
                )
                if prompt != raw[item["case_id"]]["Description"]:
                    row |= {"sha256": sha, "state": "report_prompt_conflict"}
                else:
                    row |= report_relations(report) | {"sha256": sha, "state": "read"}
            except (OSError, TypeError, KeyError, ValueError, AttributeError) as error:
                row |= {
                    "state": "report_unreadable",
                    "error_type": type(error).__name__,
                }
            item["reports"].append(row)

    audits = []
    scope = []
    output = project / "outputs/slow_memory"
    for archive_id in paired:
        archive = output / f"qwen38_extended210_{archive_id}"
        files = sorted(archive.glob("attempts/*/selected_tasks.json"))
        scope.append(
            {
                "archive": archive_id,
                "kind": "paired",
                "assigned_files": [ref(p) for p in files],
            }
        )
        for path in files:
            selected_rows, selected_sha = _read(path)
            for selected in selected_rows:
                item = assignment(
                    str(selected["dataset_task_id"]), selected["prompt"], selected, path
                )
                item |= {
                    "archive": archive_id,
                    "kind": "paired",
                    "assignment_sha256": selected_sha,
                }
                if item["state"] == "eligible":
                    registry = path.parent / "runs/assigned_cases.csv"
                    if registry.is_file() and not any(
                        row.get("case_id") == item["case_id"]
                        and row.get("prompt") == selected["prompt"]
                        for row in _csv(registry)
                    ):
                        item["state"] = "assignment_registry_conflict"
                    elif len(selected_rows) != 1:
                        item["state"] = "ambiguous_paired_case"
                    else:
                        reports(
                            sorted(
                                path.parent.glob(
                                    "runs/paired_initial/group_*/*/report.json"
                                )
                            ),
                            item,
                        )
                audits.append(item)
    for archive_id in complete_runs:
        base = output / f"qwen38_extended210_{archive_id}/attempts/full_native"
        path = base / "assigned_cases.csv"
        scope.append(
            {
                "archive": archive_id,
                "kind": "full_native",
                "assigned_files": [ref(path)] if path.is_file() else [],
            }
        )
        if not path.is_file():
            continue
        assignment_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in _csv(path):
            item = assignment(row["case_id"], row["prompt"], None, path)
            item |= {
                "archive": archive_id,
                "kind": "full_native",
                "assignment_sha256": assignment_sha,
            }
            if item["state"] == "eligible":
                batch, scene = (
                    int(row[key].removeprefix(prefix))
                    for key, prefix in (
                        ("batch_id", "batch_"),
                        ("scene_index", "scene_"),
                    )
                )
                folder = base / f"critic_on/batch_{batch:03d}/hydra/scene_{scene:03d}"
                activity = folder / "scene_expert/memory_activity.json"
                try:
                    payload, sha = _read(activity)
                    item["capture"] = {
                        "state": "read",
                        "path": ref(activity),
                        "sha256": sha,
                        "entries": capture_inventory(payload),
                    }
                except FileNotFoundError:
                    item["capture"] = {
                        "state": "activity_missing",
                        "path": ref(activity),
                    }
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    item["capture"] = {
                        "state": "activity_unreadable",
                        "path": ref(activity),
                    }
                reports(sorted(folder.rglob("scenebenchmark_critic.json")), item)
            audits.append(item)
    return {
        "schema_version": "sceneexpert.train_placement_inventory.v1",
        "campaign": ref(campaign),
        "campaign_sha256": roster_sha,
        "annotation_csv": original,
        "scope": scope,
        "assignments": audits,
        "inventory_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--paired", nargs="*", type=int, default=[])
    parser.add_argument("--full-native", nargs="*", type=int, default=[])
    args = parser.parse_args()
    report = audit_archives(
        args.project_root,
        args.campaign,
        list(dict.fromkeys(args.paired)),
        list(dict.fromkeys(args.full_native)),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
