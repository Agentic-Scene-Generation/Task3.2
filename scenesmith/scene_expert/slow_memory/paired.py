"""Portable bookkeeping for the opt-in furniture initial-decision pilot.

No simulator imports: archive validation and export work on the review machine.
Native execution lives in paired_runtime.py; a group never selects a winner for
the online policy. A is always the canonical continuation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from scenesmith.scene_expert.slow_memory.dpo import (
    export_dpo_dataset,
    load_trajectories,
)

EXPECTED_MODEL = "unsloth/Qwen3.8-27B-GGUF"


def digest(value: Any) -> str:
    """Hash complete JSON, without dropping state or history fields."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Replace one completed JSON artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def tree_hashes(root: Path) -> dict[str, str]:
    """Fingerprint every copied input file; reject links and excessive snapshots."""
    result: dict[str, str] = {}
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"snapshot contains a symlink: {path}")
        if not path.is_file():
            continue
        total += path.stat().st_size
        if total > 2 * 1024**3 or len(result) >= 20000:
            raise ValueError(
                "initial snapshot exceeds the 2 GiB / 20000 file pilot limit"
            )
        with path.open("rb") as stream:
            result[path.relative_to(root).as_posix()] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return result


def copy_scene_tree(source: Path, destination: Path) -> dict[str, str]:
    """Copy files, never share writable inodes or live SQLite connections."""
    if destination.exists():
        raise FileExistsError(destination)
    # SQLite sessions are checked empty at the supported decision boundary.
    # Old floor-plan sessions, logs and caches are not part of that decision.
    ignore = shutil.ignore_patterns("*.db", "*.db-*", "*.log", "__pycache__", "*.lock")
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("snapshot destination must be outside the live scene")
    tree_hashes(source)  # Enforce the bound before copying bytes.
    shutil.copytree(source, destination, ignore=ignore, copy_function=shutil.copy2)
    return tree_hashes(destination)


def rebase(value: Any, source: str, destination: str) -> Any:
    """Rebase serialized scene/runtime paths in a private restoration."""
    if isinstance(value, str):
        return value.replace(source, destination)
    if isinstance(value, list):
        return [rebase(v, source, destination) for v in value]
    if isinstance(value, dict):
        return {k: rebase(v, source, destination) for k, v in value.items()}
    return value


def reserve_group(root: Path, identity: str, limit: int) -> Path | None:
    """Claim a bounded slot without overwriting a previous group."""
    if not 1 <= limit <= 512:
        raise ValueError("initial collection supports 1 to 512 decision groups")
    root.mkdir(parents=True, exist_ok=True)
    # Keep the duplicate scan and publication together across collectors.
    # Closing the handle releases the lock on both supported systems.
    with (root / ".reservation.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for group in root.glob("group_*/identity.json"):
            if read_json(group).get("identity") == identity:
                return None
        for index in range(limit):
            group = root / f"group_{index:03d}"
            if os.path.lexists(group):
                continue
            # A crash before the rename can leave only a hidden staging directory.
            # Previously published slots are retained, including legacy partial slots.
            with tempfile.TemporaryDirectory(
                prefix=".reservation-", dir=root
            ) as staging:
                pending = Path(staging)
                write_json(pending / "identity.json", {"identity": identity})
                pending.rename(group)
            return group
    return None


def deterministic_verdict(report: dict[str, Any]) -> tuple[str, float, int]:
    """Keep unknown or absent Main evidence out of the preference dataset."""
    summary = (report.get("summary") or {}).get("scene_summary") or {}
    total = int(summary.get("total_checks") or 0)
    unknown = int(summary.get("unknown") or 0)
    score = summary.get("score")
    if (
        total <= 0
        or unknown
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ValueError("candidate lacks complete deterministic Main evidence")
    failures = int(summary.get("fail") or 0)
    if not 0 <= failures <= total:
        raise ValueError("invalid deterministic failure count")
    return ("accepted" if failures == 0 else "rejected", float(score), failures)


def validate_tool_execution(
    trace: dict[str, Any],
    fatal_asset_error: Any = None,
    *,
    failure_path: Path | None = None,
) -> None:
    """Quarantine transport/unhandled-tool failures, never label them as poor design."""

    def record_failure(
        text: str,
        *,
        reason: str,
        index: int | None = None,
        call_id: str = "",
        match_span: tuple[int, int] = (0, 0),
    ) -> None:
        if failure_path is None:
            return
        start = max(0, match_span[0] - 512)
        end = min(len(text), start + 4096)
        write_json(
            failure_path,
            {
                "schema_version": "sceneexpert.candidate_tool_failure.v1",
                "reason": reason,
                "tool_result_index": index,
                "tool_call_id": call_id,
                "matched_text": text[slice(*match_span)],
                "match_span": list(match_span),
                "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "output_char_count": len(text),
                "output_excerpt": text[start:end],
                "excerpt_char_range": [start, end],
                "excerpt_truncated": start > 0 or end < len(text),
                "preference_eligible": False,
            },
        )

    if fatal_asset_error:
        record_failure(str(fatal_asset_error), reason="fatal_asset_infrastructure")
        raise ValueError(f"candidate asset infrastructure failed: {fatal_asset_error}")
    failures = re.compile(
        r"an error occurred while running the tool|connection(?:error| refused| reset)|"
        r"connecttimeout|readtimeout|timed out|out of memory|cuda error|"
        r"no available ports|server (?:unavailable|disconnected)|http[^\n]{0,30}\b50[234]\b",
        re.IGNORECASE,
    )
    for index, result in enumerate(trace.get("tool_results") or []):
        output = result.get("output", "")
        text = output if isinstance(output, str) else json.dumps(output)
        match = failures.search(text)
        if match:
            record_failure(
                text,
                reason="tool_infrastructure_or_unhandled_failure",
                index=index,
                call_id=str(result.get("tool_call_id") or ""),
                match_span=match.span(),
            )
            raise ValueError(
                "candidate tool trace contains an infrastructure or unhandled-tool failure"
            )


def validate_candidate_artifacts(
    group: Path, snapshot: dict[str, Any], name: str, candidate: dict[str, Any],
    *, require_fresh_physics: bool, names: tuple[str, ...], sampling_hashes: dict[str, str],
) -> list[str]:
    """Apply the same raw, physics, safety, trajectory and media checks in both protocols."""
    reasons: list[str] = []
    if len(names) == 4 and candidate.get("candidate") != name:
        reasons.append(f"{name}_candidate_identity_mismatch")
    if require_fresh_physics:
        from scenesmith.scene_expert.slow_memory.paired_scoring import (
            validate_scoring_proof,
        )

        validate_scoring_proof(group / name, candidate)
    if candidate.get("status") != "completed":
        reasons.append(f"{name}_execution_failed")
    if digest(
        read_json(group / name / "returned_state.json")
    ) != candidate.get("returned_state_hash") or digest(
        read_json(group / name / "safety.json")
    ) != candidate.get(
        "safety_hash"
    ):
        reasons.append(f"{name}_safety_proof_changed")
    if candidate.get("snapshot_hash") != digest(snapshot):
        reasons.append(f"{name}_snapshot_mismatch")
    if (
        candidate.get("evaluation_state_hash")
        != candidate.get("raw_state_hash")
        and not require_fresh_physics
    ):
        # Historical direct captures must match exactly; rescored
        # captures need the full verified-restoration chain even here.
        from scenesmith.scene_expert.slow_memory.paired_scoring import (
            validate_scoring_proof,
        )

        validate_scoring_proof(group / name, candidate)
    if digest(read_json(group / name / "raw_state.json")) != candidate.get(
        "raw_state_hash"
    ):
        reasons.append(f"{name}_raw_state_changed")
    if tree_hashes(group / name / "raw_scene") != candidate.get(
        "raw_files"
    ):
        reasons.append(f"{name}_raw_assets_changed")
    verdict, score, _ = deterministic_verdict(
        read_json(group / name / "report.json")
    )
    if verdict != candidate.get("verdict") or score != candidate.get(
        "score"
    ):
        reasons.append(f"{name}_evidence_mismatch")
    if candidate.get("model") != EXPECTED_MODEL:
        reasons.append(f"{name}_model_mismatch")
    if not (group / name / "slow_memory/trajectories.jsonl").is_file():
        reasons.append(f"{name}_trajectory_missing")
    if hashlib.sha256(
        (group / name / "slow_memory/trajectories.jsonl").read_bytes()
    ).hexdigest() != candidate.get("trajectory_sha256"):
        reasons.append(f"{name}_trajectory_bytes_changed")
    candidate_records, candidate_errors = load_trajectories(
        [group / name / "slow_memory/trajectories.jsonl"]
    )
    if candidate_errors or len(candidate_records) != 1:
        reasons.append(f"{name}_invalid_candidate_capture")
    for record in candidate_records:
        if name != "A" and snapshot.get("shadow_sampling") and (
            record.evidence.details.get("shadow_sampling_sha256") != sampling_hashes[name]
        ):
            reasons.append(f"{name}_trajectory_scope_sampling_proof_mismatch")
        if record.evidence.details.get("relative_profile"):
            from scenesmith.scene_expert.slow_memory.relative import (
                report_profile,
            )

            if record.evidence.details[
                "relative_profile"
            ] != report_profile(read_json(group / name / "report.json")):
                reasons.append(f"{name}_relative_profile_mismatch")
        if "native_obligation_audit_schema" in record.evidence.details:
            from scenesmith.scene_expert.slow_memory.pareto import (
                OBLIGATION_AUDIT_SCHEMA,
                obligation_audit,
            )

            expected = obligation_audit(read_json(group / name / "report.json"))
            if record.evidence.details[
                "native_obligation_audit_schema"
            ] != OBLIGATION_AUDIT_SCHEMA or expected != (
                record.evidence.details.get("native_obligation_outcomes"),
                record.evidence.details.get("native_obligation_abstention"),
            ):
                reasons.append(f"{name}_native_obligation_outcomes_mismatch")
        if (
            record.task_type != "designer_initial"
            or record.stage != "furniture"
            or record.model_id != EXPECTED_MODEL
            or not record.prompt_complete
            or not record.response_complete
        ):
            reasons.append(f"{name}_invalid_candidate_scope")
        if record.spatial_context.get("initial_snapshot_sha256") != digest(
            snapshot
        ):
            reasons.append(f"{name}_incomplete_pairing_context")
        if (
            record.evidence.details.get("raw_state_sha256")
            != candidate.get("raw_state_hash")
            or record.evidence.verdict != verdict
            or record.evidence.quality_score != score
            or record.evidence.source
            != "main_raw_candidate_deterministic_checks"
        ):
            reasons.append(f"{name}_trajectory_evidence_mismatch")
        for reference in [
            *record.image_refs,
            *record.provenance.get("tool_media_refs", []),
        ]:
            media_path = Path(reference["path"])
            if not media_path.is_absolute():
                media_path = group / name / "slow_memory" / media_path
            with media_path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != reference.get("sha256"):
                reasons.append(f"{name}_media_hash_mismatch")
    return reasons


def validate_pair_inputs(
    root: Path,
    *,
    require_fresh_physics: bool = True,
    group_names: frozenset[str] | None = None,
) -> tuple[list[Path], list[dict[str, Any]], list[str]]:
    """Validate immutable execution artifacts; legacy mode is for rescoring only."""
    sources: list[Path] = []
    groups: list[dict[str, Any]] = []
    errors: list[str] = []
    for group in sorted(root.glob("group_*")):
        if group_names is not None and group.name not in group_names:
            continue
        reasons: list[str] = []
        try:
            snapshot = read_json(group / "snapshot.json")
            from scenesmith.scene_expert.slow_memory.candidate_pool import is_pair_local
            if is_pair_local(snapshot):
                from scenesmith.scene_expert.slow_memory.pair_local import validate_local_group
                files, details, local_errors = validate_local_group(
                    group, snapshot, require_fresh_physics=require_fresh_physics,
                )
                sources.extend(files)
                groups.append(details)
                errors.extend(f"{group.name}: {reason}" for reason in local_errors)
                continue
            status = read_json(group / "status.json")
            if status.get("status") != "completed":
                reasons.append("group_execution_incomplete")
                if status.get("error"):
                    reasons.append(
                        f"group_failure[{status.get('phase', 'unknown')}]: {status['error']}"
                    )
            snapshot = read_json(group / "snapshot.json")
            from scenesmith.scene_expert.slow_memory.candidate_pool import (
                candidate_names, validate_pool_execution,
            )
            names = candidate_names(snapshot)
            if len(names) == 4:
                validate_pool_execution(snapshot, read_json(group / "candidate_pool_execution.json"))
                for name in names[1:]:
                    invariant = read_json(group / f"continuation_proof_{name}.json")
                    if any(invariant[f"{key}_before"] != invariant[f"{key}_after"]
                           for key in ("canonical", "assets", "memory")):
                        reasons.append(f"{name}_changed_canonical_state_or_memory")
            proof = read_json(group / "continuation_proof.json")
            if (
                proof["canonical_before"] != proof["canonical_after"]
                or proof["assets_before"] != proof["assets_after"]
                or proof["memory_before"] != proof["memory_after"]
            ):
                reasons.append("shadow_changed_canonical_state_or_memory")
            if tree_hashes(group / "input_scene") != snapshot["files"]:
                reasons.append("snapshot_files_changed")
            candidates = {name: read_json(group / name / "result.json") for name in names}
            request_a = read_json(group / "A/first_request.json")
            for name in names[1:]:
                if request_a != read_json(group / name / "first_request.json"):
                    reasons.append("effective_request_mismatch")
            if request_a.get("model") != EXPECTED_MODEL:
                reasons.append("unexpected_model")
            sampling_hashes = {}
            if snapshot.get("shadow_sampling"):
                from scenesmith.scene_expert.slow_memory.scope_sampling import validate_sampling_proof
                for name in names[1:]:
                    sampling_hashes[name] = validate_sampling_proof(
                        group / name, snapshot["shadow_sampling"], request_a,
                    )
                    if sampling_hashes[name] != candidates[name].get("shadow_sampling_sha256"):
                        reasons.append(f"{name}_scope_sampling_proof_mismatch")
            for name, candidate in candidates.items():
                reasons.extend(validate_candidate_artifacts(
                    group, snapshot, name, candidate, require_fresh_physics=require_fresh_physics,
                    names=names, sampling_hashes=sampling_hashes,
                ))
            if not reasons:
                sources.extend(
                    group / name / "slow_memory/trajectories.jsonl" for name in names
                )
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            reasons.append(f"incomplete_group: {exc}")
        groups.append({"group": group.name, "valid": not reasons, "errors": reasons})
        errors.extend(f"{group.name}: {reason}" for reason in reasons)
    return sources, groups, errors


def audit_pairs(
    root: Path,
    *,
    min_pairs: int = 1,
    expected_groups: int = 1,
    output_dir: Path | None = None,
    preference_policy: str = "strict",
    min_quality_margin: float = 0.05,
) -> dict[str, Any]:
    """Export only independent groups with fresh raw-state evidence."""
    destination = root
    if output_dir is not None:
        source = root.resolve()
        destination = output_dir.resolve()
        if not source.is_dir():
            raise FileNotFoundError(source)
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError("separate audit output must not overlap source artifacts")
        destination.mkdir(parents=True, exist_ok=False)
        from scenesmith.scene_expert.slow_memory.paired_provenance import (
            collect_pair_code_provenance,
        )

        write_json(
            destination / "audit_code_provenance.json", collect_pair_code_provenance()
        )
    sources, groups, errors = validate_pair_inputs(root)
    if len(groups) != expected_groups:
        errors.append(f"group_count_mismatch: {len(groups)} != {expected_groups}")
    manifest = export_dpo_dataset(
        trajectory_sources=sources,
        output_dir=destination / "dpo",
        preference_policy=preference_policy,
        min_quality_margin=min_quality_margin,
    )
    records, diagnostics = load_trajectories(sources)
    if diagnostics:
        errors.append("trajectory_load_failed")
    if any(group.get("native_failure_preserved", False) for group in groups):
        errors.append("candidate_pool_execution_failed")
    execution_integrity_passed = not errors
    count = manifest["stats"]["eligible_pair_count"]
    preference_gate_passed = count >= min_pairs and (
        min_pairs == 0 or manifest["validation"]["valid"]
    )
    if count < min_pairs or (min_pairs > 0 and not manifest["validation"]["valid"]):
        errors.append("minimum_pair_gate_failed")
    if not execution_integrity_passed:
        status = "execution_failed"
    elif count == 0:
        status = "completed_no_pairs"
    elif not preference_gate_passed:
        status = "completed_dataset_gate_failed"
    else:
        status = "completed_with_pairs"
    result = {
        "schema_version": "sceneexpert.initial_pairs_audit.v1",
        "status": status,
        "groups": groups,
        "errors": errors,
        "gate_passed": not errors,
        "execution_integrity_passed": execution_integrity_passed,
        "preference_gate_passed": preference_gate_passed,
        "valid_group_count": sum(group["valid"] for group in groups),
        "candidate_count": len(records),
        "unique_completion_count": len({record.response_hash for record in records}),
        "independent_task_group_count": len({record.task_id for record in records}),
        "candidate_verdict_counts": dict(
            Counter(record.evidence.verdict for record in records)
        ),
        "eligible_pair_count": count,
        "min_pairs": min_pairs,
        "expected_groups": expected_groups,
        "scoring": "raw_candidate_main_deterministic_checks",
        "canonical_candidate": "A",
        "source_pair_root": str(root.resolve()),
        "training_preflight_status": "not_run",
        "dpo_stats": manifest["stats"],
        "dpo_validation": manifest["validation"],
    }
    write_json(destination / "pair_audit.json", result)
    return result
