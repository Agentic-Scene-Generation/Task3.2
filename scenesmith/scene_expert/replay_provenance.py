"""Frozen joint source identities for offline memory selection review."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from scenesmith.scene_expert.memory.evidence import evidence_hash, native_check_identity
from scenesmith.scene_expert.memory.native_placement import signed_native_checks
from scenesmith.scene_expert.memory.placement_checkpoint import verify_checkpoint
from scenesmith.scene_expert.memory.placement import collect_placement_episodes
from scenesmith.scene_expert.memory.placement_execution import execution_identity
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
    if not is_sha256(digest):
        raise ValueError(f"invalid frozen decision digest: {name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"frozen decision input changed: {name}")
    return data


def _activity_entries(activity: dict) -> list[tuple[str, dict]]:
    return [
        *(
            (row["stage"], row["entry"])
            for row in activity.get("stage_attempt_history", [])
        ),
        *activity["stages"].items(),
    ]


def _native_witnesses(
    root: Path,
    row: dict,
    evidence: dict,
    activity: dict | None,
) -> tuple[set[tuple[str, str]], set[tuple[str, str, str]]]:
    """Verify layout from the native report and execution from the checkpoint audit."""
    if activity is None or not row.get("native_relation_reports"):
        return set(), set()
    scene = inside(root, row["memory_activity"]["path"]).parent.parent
    activity_path = scene / "scene_expert" / "memory_activity.json"
    if inside(
        root, row["memory_activity"]["path"]
    ) != activity_path or scene.name != activity.get("scene_id"):
        raise ValueError("TRAIN execution activity is not at its source scene")
    reports = {}
    for ref in row["native_relation_reports"]:
        path = inside(root, ref["path"])
        if not path.is_relative_to(scene):
            raise ValueError("TRAIN native relation report escapes its source scene")
        report = bound_json(root, ref, "TRAIN native relation report")
        case = report.get("case_pack") or {}
        prompt = case.get("original_task_instruction") or case.get("task_instruction")
        stage = case.get("stage") or report.get("stage")
        if prompt != evidence["prompt"] or stage not in {
            "furniture",
            "furniture_post_stage",
        }:
            raise ValueError(
                "TRAIN native relation report has a different prompt or stage"
            )
        reports[path.relative_to(scene).as_posix()] = (
            ref["sha256"],
            signed_native_checks(report),
        )
    originals = {
        item.episode_id: item
        for item in episode_catalog(evidence)
    }
    layouts = set()
    verified = set()
    entries = _activity_entries(activity)
    latest_by_room = {
        entry.get("scene_state_path"): entry
        for stage, entry in entries
        if stage == "furniture"
    }
    for stage, entry in entries:
        episodes = (entry.get("placement_episodes") or {}).get("episodes", [])
        if not any(item["episode_id"] in originals for item in episodes):
            continue
        report_ref = entry.get("placement_native_report") or {}
        report_sha, results = reports.get(report_ref.get("path"), (None, {}))
        if (
            report_sha is None
            or report_ref.get("sha256") != report_sha
            or report_ref.get("state_fingerprint")
            != (entry.get("post_scene_state") or {}).get("fingerprint")
        ):
            continue
        expected_report = f"scene_expert/placement_evidence/furniture-{report_ref['state_fingerprint']}-{report_sha}.json"
        if stage != "furniture" or report_ref["path"] != expected_report:
            continue
        matched = [
            item
            for item in episode_catalog(
                {"placement_experience_catalog": {"episodes": episodes}}
            )
            if item == originals.get(item.episode_id)
            and item.stage == stage
            and item.state_fingerprint == report_ref["state_fingerprint"]
        ]
        for item in matched:
            for check in item.native_checks:
                if check.get("status") != "verified_" + str(check.get("check", {}).get("label")):
                    continue
                identity = native_check_identity(
                    item.subject["object_id"], item.anchor["object_id"], check["check"]
                )
                if identity in results and check["check"].get("constraint_hash") == evidence_hash(check["constraint"]):
                    layouts.add((item.episode_id, state_hash(check)))
        if not any(item.source_execution is not None for item in matched):
            continue
        verify_checkpoint(
            scene,
            entry,
            report_ref,
            activity["run_id"],
            latest=latest_by_room[entry["scene_state_path"]] is entry,
        )
        fresh = collect_placement_episodes(scene, stage, entry, native_passes=results)
        for episode in episode_catalog({"placement_experience_catalog": fresh}):
            if episode != originals.get(episode.episode_id):
                continue
            execution = execution_identity(episode)
            for check in local_passes(episode):
                key = episode.episode_id, state_hash(check)
                if execution and key in layouts:
                    verified.add((*key, execution))
    return layouts, verified


def _source_witnesses(
    root: Path, row: dict
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str, str]]]:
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
    activity = None
    if "memory_activity" in row and "native_trace" in row:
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
    if "writer_original" in row:
        evidence = bound_json(root, row["writer_original"], "TRAIN writer original")
        if activity is not None and (
            trace.get("trace_id") != evidence.get("trace_id")
            or trace.get("prompt") != evidence.get("prompt")
            or trace.get("config_hash") != evidence.get("config_hash")
            or activity.get("run_id") != evidence.get("run_id")
        ):
            raise ValueError("TRAIN writer, trace and execution activity disagree")
    elif activity is not None:
        evidence = {
            "schema_version": "sceneexpert.memory_writer_evidence.v1",
            "prompt": trace["prompt"],
            "trace_id": trace["trace_id"],
            "config_hash": trace["config_hash"],
            "run_id": activity["run_id"],
            "placement_experience_catalog": {
                "episodes": [
                    episode
                    for _, stage in _activity_entries(activity)
                    for episode in (stage.get("placement_episodes") or {}).get(
                        "episodes", []
                    )
                ]
            },
        }
    else:
        raise ValueError(
            "TRAIN source requires its writer original or matched activity and trace"
        )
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
    return (
        {
            (episode.episode_id, state_hash(check))
            for episode in episode_catalog(evidence)
            for check in (
                local_passes(episode)
                + [r for r in episode.native_checks if r.get("status") == "verified_fail"]
                + [r for r in episode.native_checks if r.get("status") == "unverified" and r.get("check") == {}]
            )
        },
        *_native_witnesses(root, row, evidence, activity),
    )


def _roster_tasks(root: Path, roster: dict) -> dict:
    source = roster["task_source"]
    namespace = source["namespace"]
    csv_ref = source["original_csv"]
    bound_file(root, csv_ref, "frozen TRAIN roster annotation")
    if not namespace or roster.get("dataset_namespace", namespace) != namespace:
        raise ValueError("conflicting TRAIN roster namespace")
    indexed = {}
    family_splits = {}
    for task in roster["tasks"]:
        key = (namespace, str(task["dataset_task_id"]))
        family, split = task["task_family"], task["split"]
        if (
            key in indexed
            or not family
            or family_splits.setdefault(family, split) != split
        ):
            raise ValueError("duplicate roster case or family spanning frozen splits")
        indexed[key] = (
            task["raw_row_sha256"],
            split,
            family,
            csv_ref["sha256"],
            task["prompt"],
        )
    return indexed


def overlaps_target(row: dict, family: str, target: dict | None) -> bool:
    """Check source-family, prompt, annotation, and namespaced case isolation."""
    return (
        row.get("family") == family
        or target is not None
        and (
            row["raw_row_sha256"] == target["raw_row_sha256"]
            or row["task_id"] == f"task_{target['prompt_sha256'][:16]}"
            or (row["namespace"], str(row["case_id"]))
            == (target.get("namespace"), str(target.get("case_id")))
        )
    )


class TrainSources:
    """Resolve joint approvals and actual episode/check witnesses, including merges."""

    def __init__(
        self,
        root: Path,
        authorization: dict,
        family: str,
        target: dict | None,
        *,
        roster: dict | None = None,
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
        self.layouts = {}
        self.executions = {}
        self.records = {}
        self.reviewed = {}
        strict = target is not None or any(
            "source_execution_sha256" in witness
            for record in authorization.get("records", [])
            for witness in record.get("witnesses", [])
        )
        if strict and roster is None:
            raise ValueError(
                "strict execution requires an independent frozen source roster"
            )
        tasks = _roster_tasks(root, roster) if roster is not None else None
        registered_rows = {}
        for row in authorization["sources"]:
            if (
                row.get("split") != "train"
                or overlaps_target(row, family, target)
                or not all(
                    isinstance(row.get(key), str) and row[key].strip()
                    for key in ("family", "namespace", "task_id", "run_id")
                )
                or not is_sha256(row.get("raw_row_sha256"))
            ):
                raise ValueError(
                    "frozen memory crosses the training or review family boundary"
                )
            if tasks is not None:
                case = row["namespace"], str(row["case_id"])
                expected = tasks.get(case)
                key = (
                    row["raw_row_sha256"],
                    "train",
                    row["family"],
                    row["annotation_csv"]["sha256"],
                )
                if (
                    not expected
                    or expected[:4] != key
                    or row["task_id"]
                    != ("task_" + hashlib.sha256(expected[4].encode()).hexdigest()[:16])
                ):
                    raise ValueError(
                        "source disagrees with the independent frozen TRAIN roster"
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
                if row.get("source_type") == "reviewed_reply":
                    from .slow_memory.receiver_replay import resolve_source

                    if not tasks or not target or target.get("purpose") != "receiver_replay":
                        raise ValueError("reviewed replies require a separate TRAIN receiver")
                    self.reviewed[pair] = resolve_source(root, row, target)
                    self.witnesses[pair], self.layouts[pair], self.executions[pair] = set(), set(), set()
                else:
                    self.witnesses[pair], self.layouts[pair], self.executions[pair] = (
                        _source_witnesses(root, row)
                    )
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
            return {
                "sources": [self.sources[pair]],
                "witnesses": {},
                "layouts": {},
                "executions": {},
            }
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
        layouts = {}
        executions = {}
        reviewed = pairs & self.reviewed.keys()
        if reviewed:
            if len(pairs) != 1 or binding.get("witnesses"):
                raise ValueError("mixed reviewed and writer evidence")
            expected = self.reviewed[next(iter(reviewed))]
            if record != expected.model_copy(update={"bank_version": record.bank_version}):
                raise ValueError("reviewed reply record content differs from its original")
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
            if identity in self.layouts[pair]:
                layouts[identity] = source
            if "source_execution_sha256" in row:
                executed = (*identity, row["source_execution_sha256"])
                if executed not in self.executions[pair]:
                    raise ValueError(
                        f"TRAIN witness lacks a recomputed execution original: {key}"
                    )
                executions[executed] = source
            linked.add(pair)
        # Older authorizations bind the whole failure record but list no individual
        # checks. Recover a negative observation only from its unique native source.
        experience = record.placement_experience
        if key[0] == "failure" and experience and len(pairs) == 1:
            pair = next(iter(pairs))
            for episode in experience.episodes:
                if episode.episode_id != episode.content_hash():
                    continue
                for check in episode.native_checks:
                    identity = episode.episode_id, state_hash(check)
                    if check.get("status") == "verified_fail" and identity in self.layouts[pair]:
                        layouts[identity] = self.sources[pair]
        if linked != pairs:
            raise ValueError(
                f"recall record has unresolved aggregated provenance: {key}"
            )
        return {
            "sources": refs,
            "witnesses": witnesses,
            "layouts": layouts,
            "executions": executions,
        }
