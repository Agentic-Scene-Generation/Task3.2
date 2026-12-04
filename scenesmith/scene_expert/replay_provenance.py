"""Frozen joint source identities for offline memory selection review."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from scenesmith.scene_expert.memory.placement_outcomes import (
    episode_catalog,
    local_passes,
)
from scenesmith.scene_expert.memory.state import state_hash
from scenesmith.scene_expert.model_routing import is_sha256

SOURCE_SCHEMA = "sceneexpert.replay_train_sources.v2"
LEGACY_SOURCE_SCHEMA = "sceneexpert.replay_train_sources.v1"


def inside(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("decision replay inputs must stay within the project")
    return path


def bound_file(root: Path, ref: dict, name: str) -> Path:
    path = inside(root, ref["path"])
    _bound_bytes(path, ref["sha256"], name)
    return path


def bound_json(root: Path, ref: dict, name: str) -> dict:
    return json.loads(_bound_bytes(inside(root, ref["path"]), ref["sha256"], name))


def _bound_bytes(path: Path, digest: str, name: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"frozen decision input changed: {name}")
    return data


def _source_witnesses(root: Path, row: dict) -> set[tuple[str, str]]:
    """Match the TRAIN annotation to the original writer payload at its run."""
    ref = row["annotation_csv"]
    data = _bound_bytes(inside(root, ref["path"]), ref["sha256"], "TRAIN annotation")
    originals = [
        item
        for item in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        if (item.get("ID") or item.get("id")) == row["case_id"]
    ]
    if (
        len(originals) != 1
        or hashlib.sha256(
            json.dumps(
                originals[0], sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        != row["raw_row_sha256"]
    ):
        raise ValueError("TRAIN original annotation identity changed")
    original = originals[0]
    if (
        (original.get("Difficulty") or "").strip().casefold() not in {"medium", "hard"}
        or (original.get("is_house") or "").strip().casefold() in {"true", "yes", "1"}
        or not (
            original.get("SceneScope") == "single_room"
            or not original.get("SceneScope")
            and (original.get("is_house") or "").strip().casefold()
            in {"false", "no", "0"}
        )
    ):
        raise ValueError("TRAIN original must be a complex single-room annotation")
    prompt = (
        original.get("Description")
        or original.get("text_prompt")
        or original.get("prompt")
    )
    if "writer_original" in row:
        evidence = bound_json(root, row["writer_original"], "TRAIN writer original")
    else:
        trace = bound_json(root, row["native_trace"], "TRAIN native trace")
        activity = bound_json(root, row["memory_activity"], "TRAIN memory activity")
        if (
            trace.get("scene_id") != activity.get("scene_id")
            or trace.get("experiment_signature") != activity.get("experiment_signature")
            or activity.get("task_id") != row["task_id"]
        ):
            raise ValueError(
                "TRAIN trace and memory activity belong to different originals"
            )
        stages = [entry["entry"] for entry in activity.get("stage_attempt_history", [])]
        stages.extend(activity["stages"].values())
        evidence = {
            "schema_version": "sceneexpert.memory_writer_evidence.v1",
            "prompt": trace["prompt"],
            "trace_id": trace["trace_id"],
            "config_hash": trace["config_hash"],
            "run_id": activity["run_id"],
            "placement_experience_catalog": {
                "episodes": [
                    episode
                    for stage in stages
                    for episode in (stage.get("placement_episodes") or {}).get(
                        "episodes", []
                    )
                ]
            },
        }
    if (
        evidence.get("schema_version") != "sceneexpert.memory_writer_evidence.v1"
        or not prompt
        or evidence.get("prompt") != prompt
    ):
        raise ValueError("TRAIN annotation and writer original disagree")
    run = "|".join(
        [evidence["run_id"], evidence["trace_id"], prompt, evidence["config_hash"]]
    )
    if (
        row["task_id"] != f"task_{hashlib.sha256(prompt.encode()).hexdigest()[:16]}"
        or row["run_id"] != f"run_{hashlib.sha256(run.encode()).hexdigest()[:20]}"
        or row["trace_id"] != evidence["trace_id"]
    ):
        raise ValueError("TRAIN joint identity differs from the writer original")
    return {
        (episode.episode_id, state_hash(check))
        for episode in episode_catalog(evidence)
        for check in local_passes(episode)
    }


class TrainSources:
    """Resolve joint approvals and actual episode/check witnesses, including merges."""

    def __init__(
        self, root: Path, authorization: dict, family: str, target: dict | None
    ):
        self.modern = authorization.get("schema_version") == SOURCE_SCHEMA
        if (
            authorization.get("schema_version")
            not in {SOURCE_SCHEMA, LEGACY_SOURCE_SCHEMA}
            or not isinstance(authorization.get("reviewer"), str)
            or not authorization["reviewer"].strip()
            or not isinstance(family, str)
            or not family.strip()
        ):
            raise ValueError(
                "source authorization must identify approved training provenance"
            )
        self.sources = {}
        self.witnesses = {}
        self.records = {}
        registered_rows = {}
        for row in authorization["sources"]:
            if (
                row.get("split") != "train"
                or row.get("family") == family
                or not all(
                    isinstance(row.get(key), str) and row[key].strip()
                    for key in ("family", "namespace", "task_id", "run_id")
                )
                or not is_sha256(row.get("raw_row_sha256"))
                or target is not None
                and (
                    row["raw_row_sha256"] == target["raw_row_sha256"]
                    or row["task_id"] == f"task_{target['prompt_sha256'][:16]}"
                )
            ):
                raise ValueError(
                    "frozen memory crosses the training or review family boundary"
                )
            pair = row["task_id"], row["run_id"]
            if pair in self.sources:
                raise ValueError(
                    "ambiguous namespace or duplicate TRAIN task/run identity"
                )
            self.sources[pair] = {
                key: row[key]
                for key in (
                    "namespace",
                    "raw_row_sha256",
                    "task_id",
                    "run_id",
                    "family",
                )
            }
            if self.modern:
                case = row["namespace"], row["case_id"]
                binding = row["raw_row_sha256"], row["family"], row["task_id"]
                if registered_rows.setdefault(case, binding) != binding:
                    raise ValueError(
                        "TRAIN case has conflicting raw rows or families within its namespace"
                    )
                self.witnesses[pair] = _source_witnesses(root, row)
        if self.modern:
            for row in authorization["records"]:
                key = tuple(row["key"])
                if len(key) != 2 or key in self.records:
                    raise ValueError("duplicate or invalid record source binding")
                self.records[key] = row

    def check_record(self, key: tuple, record, selected) -> dict:
        primary = record.provenance.task_id, record.provenance.run_id
        direct = record.source_task_id, record.source_run_id
        declared = {pair for pair in (primary, direct) if any(pair)}
        tasks, runs = set(selected.source_task_ids), set(selected.source_run_ids)
        if not self.modern:
            if len(tasks) != 1 or len(runs) != 1:
                raise ValueError(f"recall record has unapproved provenance: {key}")
            pair = next(iter(tasks)), next(iter(runs))
            if pair not in self.sources or declared - {pair}:
                raise ValueError(f"recall record has unapproved provenance: {key}")
            return {"sources": [self.sources[pair]], "witnesses": {}}
        binding = self.records.get(key) or {}
        refs = binding.get("sources") or []
        pairs = {(ref["task_id"], ref["run_id"]) for ref in refs}
        if (
            binding.get("content_hash") != selected.content_hash
            or not declared
            or declared - pairs
            or len(refs) != len(pairs)
            or {pair[0] for pair in pairs} != tasks
            or {pair[1] for pair in pairs} != runs
            or any(
                self.sources.get((ref["task_id"], ref["run_id"])) != ref for ref in refs
            )
        ):
            raise ValueError(f"recall record has unapproved provenance: {key}")
        witnesses = {}
        linked = set(declared)
        for row in binding.get("witnesses", []):
            identity = row["episode_id"], row["native_check_sha256"]
            source = row["source"]
            pair = source["task_id"], source["run_id"]
            if (
                identity in witnesses
                or pair not in pairs
                or source != self.sources[pair]
                or identity not in self.witnesses[pair]
            ):
                raise ValueError(
                    f"recall record witness lacks a joint TRAIN original: {key}"
                )
            witnesses[identity] = source
            linked.add(pair)
        if linked != pairs:
            raise ValueError(
                f"recall record has unresolved aggregated provenance: {key}"
            )
        return {"sources": refs, "witnesses": witnesses}
