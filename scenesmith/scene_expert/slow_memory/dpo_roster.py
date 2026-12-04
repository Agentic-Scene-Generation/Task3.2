"""Frozen source and semantic family admission for native preference research."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from scenesmith.scene_expert.slow_memory.campaign_task_source import (
    resolve_campaign_task_source,
)
from scenesmith.scene_expert.slow_memory.pareto_evidence import NativeCandidate


@dataclass(frozen=True)
class RosterTask:
    namespace: str
    dataset_task_id: int
    raw_row_sha256: str
    task_id: str
    family: str
    split: str
    prompt: str
    eligible: bool

    def binding(self) -> dict:
        """Return the source identity carried by a preference pair."""
        return {
            key: value
            for key, value in asdict(self).items()
            if key not in {"prompt", "eligible"}
        }


@dataclass
class ResearchRoster:
    path: Path
    sha256: str
    original_csv_sha256: str
    tasks: dict[str, RosterTask]
    project_root: Path
    _campaigns: dict[Path, ResearchRoster] = field(default_factory=dict, repr=False)

    def reference(self) -> dict[str, str]:
        """Return the auditable roster reference for the exported manifest."""
        return {"path": str(self.path), "sha256": self.sha256}

    def capacity(self) -> dict[str, dict[str, int]]:
        """Count the maximum eligible tasks and semantic families in each split."""
        counts = {}
        for split in ("train", "validation"):
            tasks = [
                task
                for task in self.tasks.values()
                if task.eligible and task.split == split
            ]
            counts[split] = {
                "tasks": len(tasks),
                "families": len({task.family for task in tasks}),
            }
        return counts

    def match(self, candidate: NativeCandidate) -> RosterTask:
        """Join the sealed scene to its archived campaign and the external roster."""
        task = self.tasks.get(candidate.record.task_id)
        if (
            task is None
            or not task.eligible
            or task.split not in {"train", "validation"}
            or candidate.original_prompt != task.prompt
        ):
            raise ValueError("native original is outside the eligible TRAIN/VAL roster")
        group = candidate.group.resolve()
        if not group.is_relative_to(self.project_root):
            raise ValueError("native original is outside the roster project")
        for parent in group.parents:
            if not parent.is_relative_to(self.project_root):
                break
            archived_path = parent / "campaign.json"
            if not archived_path.is_file():
                continue
            if not archived_path.resolve().is_relative_to(self.project_root):
                raise ValueError("native campaign reference escapes the roster project")
            archived = self
            if archived_path.resolve() != self.path:
                if archived_path not in self._campaigns:
                    self._campaigns[archived_path] = read_research_roster(
                        archived_path, project_root=self.project_root
                    )
                archived = self._campaigns[archived_path]
            if (
                archived.original_csv_sha256 == self.original_csv_sha256
                and archived.tasks.get(task.task_id) == task
            ):
                return task
            break
        raise ValueError("native campaign does not prove the frozen task identity")


def read_research_roster(
    path: Path, *, expected_sha256: str | None = None, project_root: Path | None = None
) -> ResearchRoster:
    """Verify the original namespaced task bytes and the family partition."""
    root = (project_root or Path.cwd()).resolve()
    path = (root / path).resolve()
    content = path.read_bytes()
    sha256 = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and expected_sha256 != sha256:
        raise ValueError("frozen research roster SHA256 does not match its reference")
    try:
        manifest = json.loads(content)
        source = resolve_campaign_task_source(manifest, root)
        if source.identity["kind"] != "namespaced_promptcsv":
            raise ValueError("native research requires a namespaced roster")
        tasks = {}
        families: dict[str, set[int]] = defaultdict(set)
        family_splits = {}
        for row in manifest["tasks"]:
            family, split = row["task_family"], row["split"]
            if (
                not isinstance(family, str)
                or not family.strip()
                or family.strip() != family
                or family_splits.setdefault(family, split) != split
                or row["task_id"] in tasks
            ):
                raise ValueError(
                    "roster has duplicate tasks or a family crossing splits"
                )
            number = row["dataset_task_id"]
            raw = row["original_annotation_fields"]
            raw_hash = hashlib.sha256(
                json.dumps(
                    raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()
            if (
                raw_hash != row["raw_row_sha256"]
                or raw["Difficulty"] != row["difficulty"]
            ):
                raise ValueError(
                    "roster annotations do not match the frozen source row"
                )
            families[family].add(number)
            tasks[row["task_id"]] = RosterTask(
                namespace=row["dataset_namespace"],
                dataset_task_id=number,
                raw_row_sha256=raw_hash,
                task_id=row["task_id"],
                family=family,
                split=split,
                prompt=row["prompt"],
                eligible=(
                    number > 100
                    and raw["Difficulty"] in {"medium", "hard"}
                    and raw["is_house"] == "FALSE"
                ),
            )
        if set(manifest["split_assignments"]) != tasks.keys() or {
            name: sorted(ids) for name, ids in families.items()
        } != {
            name: sorted(ids) for name, ids in manifest["task_family_groups"].items()
        }:
            raise ValueError("roster task and family inventories disagree")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("malformed frozen research roster") from error
    return ResearchRoster(
        path, sha256, source.identity["original_csv_sha256"], tasks, root
    )
