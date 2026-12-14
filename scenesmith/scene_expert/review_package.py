"""Bounded, read-only review bundles with original project-relative paths."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

from scenesmith.scene_expert.native_completion import (
    FINAL_VIEW_NAMES,
    FINAL_VIEW_SCHEMA,
    inspect_final_views,
    png_stream_evidence,
    safe_run_component,
)

MIB = 1024**2
PREVIOUS_PACKAGE_SCHEMA = "sceneexpert.review_package.v2"
PACKAGE_SCHEMA = "sceneexpert.review_package.v3"
_FINAL_VIEW_FILES = ("render_manifest.json", *FINAL_VIEW_NAMES.values())
TEXT_SUFFIXES = {
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".log",
    ".out",
    ".err",
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".env",
    ".sh",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".cache"}
SUMMARY_FILES = {
    "campaign.json",
    "campaign_audit.json",
    "run_metrics.json",
    "stats.json",
    "manifest.json",
    "training_manifest.json",
    "train_results.json",
    "eval_results.json",
    "effective_config.json",
    "preflight.json",
    "capacity_probe.json",
    "template_preflight.json",
    "template_boundary_audit.json",
    "training_supervisor.json",
    "training_progress.json",
    "training_identity.json",
    "completion_check.json",
    "checkpoint_complete.json",
    "policy_diagnostics.json",
    "diagnostic_preflight.json",
    "diagnostic_config.json",
    "diagnostic_progress.json",
    "pair_audit.json",
    "rescore_status.json",
    "summary.csv",
    "scope_sampling.json",
    "collection_protocol.json",
    "collection_iteration_audit.json",
    "runtime_preflight.json",
    "collection_failure_audit.json",
    "shared_base_subset.json",
    "final_readonly_evidence_audit.json",
    "failure_analysis.json",
    "next_training_preflight.json",
    "final_package_verification.json",
    "policy_exit.json",
    "policy_run_receipt.json",
    "bank_admission.json",
    "scene_status.json",
}


def _policy(path: Path, relative: Path) -> tuple[int | None, str]:
    parts = relative.parts
    if any(p.startswith("slot_") and p[5:].isdigit() for p in parts) and any(p in {"raw_scene","input_scene","scene"} for p in parts):
        return None, "replay_assets_retained_on_server"
    if "paired_initial" in parts:
        pair_parts = parts[parts.index("paired_initial") + 1 :]
        if any(part in {"input_scene", "raw_scene", "scene"} for part in pair_parts):
            return None, "replay_assets_retained_on_server"
    if "repair_wire" in parts or "q8_private" in parts:
        return None, "original_wire_bytes_retained_on_worker"
    if path.name == "candidate_payload.json":
        return None, "redundant_raw_payload_use_trajectory_and_first_request"
    if any(part in SKIP_DIRS for part in parts):
        return None, "cache_or_environment"
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        # Global summaries must survive the size cap even when early attempts
        # contain many large prompt/trace copies that sort before later attempts.
        control_preflight = "acp_logs" in parts and path.name.endswith(
            ("_preflight.json", "_dry_run.json")
        )
        worker_selector = path.name.startswith("selector_") and path.suffix == ".json"
        if (
            path.name in SUMMARY_FILES
            or worker_selector
            or "exit_status" in path.name
            or control_preflight
        ):
            return 0, "run_summary"
        if path.name in {"failure.json", "status.json", "tool_execution_failure.json"}:
            return 1, "failure_or_status"
        if "llm_payloads" in parts:
            return 80, "raw_debug_payload"
        if suffix in {".log", ".out", ".err", ".txt"}:
            return (5 if "acp_logs" in parts else 30), "log"
        return 10, "structured_evidence"
    if suffix in IMAGE_SUFFIXES:
        if "q8_calibration_views" in parts and path.name in {"00_top.png", "01_side.png"}:
            return 2, "native_q8_calibration_view"
        # Include original model-input/tool media and exported DPO images.
        # Intermediate renders/textures remain on the server by default.
        if ("slow_memory" in parts and "media" in parts) or (
            "images" in parts
            and any(p in {"dpo", "dpo_probe", "datasets"} for p in parts)
        ):
            return 40, "evidence_image"
        return None, "intermediate_render_or_texture"
    return None, "large_asset_database_or_nonreview_file"


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stat_identity(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _log_excerpt(path: Path) -> bytes:
    with path.open("rb") as stream:
        size = path.stat().st_size
        head = stream.read(64 * 1024)
        tail_start = max(len(head), size - 256 * 1024)
        stream.seek(tail_start)
        tail = stream.read(256 * 1024)
    note = (
        f"[REVIEW PACKAGE: log excerpt; original retained on server; "
        f"byte ranges [0,{len(head)}) and [{tail_start},{tail_start + len(tail)}); "
        f"original bytes={size}]\n\n"
    )
    return (
        note
        + head.decode("utf-8", errors="replace")
        + "\n\n[REVIEW PACKAGE: omitted middle, if any]\n\n"
        + tail.decode("utf-8", errors="replace")
    ).encode("utf-8")


def _add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    item = tarfile.TarInfo(name)
    item.size, item.mode = len(data), 0o644
    archive.addfile(item, io.BytesIO(data))


def _finalization_evidence(
    collection: str, logs: str, included_paths: set[str]
) -> dict[str, Any]:
    """Describe archived end markers without inferring process state or success."""
    pairs = f"{collection}/runs/paired_initial"
    audit = f"{pairs}/pair_audit.json"
    rescore = f"{pairs}/rescore_status.json"
    if f"{collection}/campaign.json" in included_paths:
        mode = "sceneeval_campaign"
        required = {
            f"{collection}/campaign.json",
            f"{collection}/campaign_audit.json",
            f"{collection}/campaign_exit_status.env",
        }
    elif f"{collection}/diagnostic_preflight.json" in included_paths:
        mode = "dpo_policy_diagnostic"
        required = {
            f"{collection}/policy_diagnostics.json",
            f"{collection}/exit_status.env",
        }
    elif any(f"{collection}/{name}" in included_paths for name in (
        "training_manifest.json", "effective_config.json", "training_supervisor.json",
    )):
        mode = "dpo_training"
        required = {
            f"{collection}/training_manifest.json",
            f"{collection}/exit_status.env",
        }
    elif rescore in included_paths:
        mode = "candidate_rescore"
        required = {audit, rescore, f"{logs}/exit_status.env"}
    elif f"{pairs}/audit_code_provenance.json" in included_paths:
        mode = "retained_evidence_audit"
        required = {audit, f"{logs}/exit_status.env"}
    elif any(path.startswith(pairs + "/") for path in included_paths):
        mode = "initial_pair_collection"
        required = {
            audit,
            f"{pairs}/exit_status.env",
            f"{collection}/runs/collection/collection_exit_status.env",
            f"{logs}/exit_status.env",
        }
    else:
        mode, required = "unclassified", set()
    missing = sorted(required - included_paths)
    return {
        "mode": mode,
        "state": (
            "unclassified"
            if not required
            else (
                "finalization_markers_missing"
                if missing
                else "finalization_markers_present"
            )
        ),
        "present_markers": sorted(required & included_paths),
        "missing_from_package": missing,
        "process_state": "unknown",
        "success_verified": False,
    }


def _pack_final_views(
    archive: tarfile.TarFile,
    prefix: str,
    project: Path,
    result_root: Path,
    scenes: set[Path],
    *,
    required: bool,
    assigned: bool,
    max_file_bytes: int,
    max_total_bytes: int,
) -> tuple[dict, list[dict], list[dict]]:
    """Copy a house-bound render manifest and both images as one review unit."""
    rows, included, omitted = [], [], []
    remaining = max_total_bytes
    for scene in sorted(scenes):
        row: dict[str, Any] = {"scene": scene.relative_to(project).as_posix()}
        house = scene / "combined_house/house.blend"
        view_dir = scene / "critic_final_views"
        status_path = scene / "scene_status.json"
        try:
            with status_path.open(encoding="utf-8") as stream:
                state = json.load(stream).get("status")
        except (OSError, ValueError, AttributeError):
            state = None
        if state == "failed":
            row.update(
                state="failure_record_present",
                status_ref=status_path.relative_to(project).as_posix(),
            )
            rows.append(row)
            continue
        if not (view_dir.exists() or house.exists()):
            if state != "completed" or not (
                required or (result_root / "policy_exit.json").is_file()
            ):
                rows.append({**row, "state": "unassessed"})
                continue
        paths = [view_dir / name for name in _FINAL_VIEW_FILES]
        try:
            sizes = [path.stat().st_size for path in paths]
            if any(path.is_symlink() for path in [house, view_dir, *paths]):
                raise ValueError("final-view evidence contains a symbolic link")
            if max(sizes) > max_file_bytes or sum(sizes) > remaining:
                raise ValueError("final-view group exceeds the package byte limit")
            checked = inspect_final_views(
                house,
                output=scene,
                project_root=project,
                side="production_default_corner" if required or assigned else None,
            )
            expected = {
                "render_manifest.json": checked["manifest_sha256"],
                **{
                    Path(item["path"]).name: item["sha256"]
                    for item in checked["final_views"]
                },
            }
            payload = []
            for path, size in zip(paths, sizes, strict=True):
                # Bound the read even if a file changes after the native check.
                with path.open("rb") as stream:
                    data = stream.read(size + 1)
                if (
                    len(data) != size
                    or hashlib.sha256(data).hexdigest() != expected[path.name]
                ):
                    raise ValueError(
                        f"final view changed during packaging: {path.name}"
                    )
                payload.append((path, data))
            group = []
            for path, data in payload:
                key = path.relative_to(project).as_posix()
                _add_bytes(archive, f"{prefix}/{key}", data)
                group.append(
                    {
                        "path": key,
                        "source_path": key,
                        "kind": (
                            "final_view_manifest"
                            if path.suffix == ".json"
                            else "final_view"
                        ),
                        "size_bytes": len(data),
                        "sha256": expected[path.name],
                    }
                )
            remaining -= sum(sizes)
            included.extend(group)
            row.update(
                state="complete",
                house=house.relative_to(project).as_posix(),
                house_sha256=checked["house_sha256"],
                members=[entry["path"] for entry in group],
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            row.update(state="incomplete", reason=str(error))
            omitted.extend(
                {
                    "path": path.relative_to(project).as_posix(),
                    "reason": "final_view_group_incomplete",
                }
                for path in paths
            )
        rows.append(row)
    completed = sum(row["state"] == "complete" for row in rows)
    incomplete = any(row["state"] == "incomplete" for row in rows)
    if required and (not completed or any(row["state"] != "complete" for row in rows)):
        incomplete = True
    return (
        {
            "state": (
                "incomplete"
                if incomplete
                else "complete" if completed else "unassessed"
            ),
            "required": required,
            "scenes": rows,
        },
        included,
        omitted,
    )


def _assigned_visual(
    plan_path: Path, root: Path, run_id: str, result_root: Path
) -> dict:
    from scenesmith.scene_expert.policy_pair import _assigned_cases, _pair_arms

    data = plan_path.read_bytes()
    plan = json.loads(data)
    if plan.get("schema_version") == "scenersi.qwen4.inference.v1":
        from scenesmith.scene_expert.qwen4.launch import development_case
        _, case_id, case = development_case(root, plan)
        if run_id != plan["pair_id"] + "_base" or result_root != root / "outputs/critic_probe" / run_id:
            raise ValueError("different Q8 assignment")
        scene = case.artifacts(result_root)["status"].parent.relative_to(root)
        return dict(plan_sha256=hashlib.sha256(data).hexdigest(), arm="base",
                    case_id=case_id, scene=scene.as_posix(), run_id=run_id)
    if plan.get("schema_version") == "sceneexpert.group_trial.v1" and plan.get("kind") in {"source","decision","checkpoint"}:
        if (run_id not in {plan["pair_id"] + "_" + a for a in plan["arm_order"]}
                or result_root != root / "outputs/slow_memory" / run_id):
            raise ValueError("group delivery differs from the assigned arm")
        return None
    if plan.get("schema_version") in {"sceneexpert.natural_train_visit.v1", "scenersi.q4.paired_development.v1"}:
        from scenesmith.scene_expert.natural_visit import selected_target
        target, case = selected_target(root, plan)
        if run_id != plan["pair_id"] + "_base" or result_root != root / "outputs/critic_probe" / run_id:
            raise ValueError("different natural TRAIN assignment")
        scene = case.artifacts(result_root)["status"].parent.relative_to(root)
        return dict(plan_sha256=hashlib.sha256(data).hexdigest(), arm="base",
                    case_id=target["case_id"], scene=scene.as_posix(), run_id=run_id)
    group_scene = plan.get("schema_version") == "sceneexpert.group_trial.v1" and plan.get("kind") == "scene"
    if not group_scene:
        _pair_arms(plan)
    arms = [arm for arm in plan["arm_order"] if f"{plan['pair_id']}_{arm}" == run_id]
    if len(arms) != 1 or result_root != root / "outputs/critic_probe" / run_id:
        raise ValueError("visual delivery differs from the assigned arm or output root")
    if group_scene:
        from scenesmith.scene_expert.group_scene import assigned_scene
        cases = {plan["task"]["task_id"]: assigned_scene(plan)}
    else:
        _, cases = _assigned_cases(plan, root)
    if len(cases) != 1:
        raise ValueError(
            "single-arm visual delivery requires exactly one assigned case"
        )
    case_id, case = next(iter(cases.items()))
    scene = case.artifacts(result_root)["status"].parent.relative_to(root)
    return dict(
        plan_sha256=hashlib.sha256(data).hexdigest(),
        arm=arms[0],
        case_id=case_id,
        scene=scene.as_posix(),
        run_id=run_id,
    )


def package_results(
    *,
    project_root: Path,
    run_id: str,
    output: Path,
    collection_root: Path | None = None,
    log_root: Path | None = None,
    max_file_bytes: int = 32 * MIB,
    max_total_bytes: int = 512 * MIB,
    require_final_views: bool = False,
    plan: Path | None = None,
    audit_root: Path | None = None,
) -> dict[str, Any]:
    """Copy selected result bytes without changing files or experiment verdicts."""
    if not safe_run_component(run_id):
        raise ValueError(
            "run_id must be a filename with letters, digits, dots, underscores or hyphens"
        )
    if max_file_bytes <= 0 or max_total_bytes <= 0:
        raise ValueError("package size limits must be positive")
    project_root, output = project_root.resolve(), output.resolve()
    checksum_path = output.with_name(output.name + ".sha256")
    if output.exists() or checksum_path.exists():
        raise FileExistsError(
            "package/checksum already exists; choose a new output name"
        )
    roots = [
        (collection_root or project_root / "outputs/slow_memory" / run_id).absolute(),
        (log_root or project_root / "tmp/acp_logs" / run_id).absolute(),
    ]
    allocation_ledger = roots[0].with_name(roots[0].name + ".allocation")
    if plan and allocation_ledger.is_dir():
        roots.append(allocation_ledger)
    if (roots[0] / "campaign.json").is_file():
        roots.extend(
            sorted((project_root / "tmp/acp_logs").glob(f"{run_id}_attempt_*"))
        )
    for root in roots:
        if root.is_symlink() or not root.resolve().is_relative_to(project_root):
            raise ValueError("source roots must be real directories within the project")
        if output.is_relative_to(root.resolve()):
            raise ValueError("write the package outside the source directories")
    manifest: dict[str, Any] = {
        "schema_version": PACKAGE_SCHEMA,
        "run_id": run_id,
        "purpose": "local_diagnosis_only",
        "full_replay_available": False,
        "full_pair_reaudit_available": False,
        "experiment_verdict_recomputed": False,
        "layout": "original_project_relative_paths",
        "source_project_root": str(project_root),
        "source_roots": [root.relative_to(project_root).as_posix() for root in roots],
        "limits": {
            "max_file_bytes": max_file_bytes,
            "max_total_bytes": max_total_bytes,
        },
        "included": [],
        "omitted": [],
        "warnings": [],
    }
    candidates: list[tuple[int, str, Path, str]] = []
    assignment = (
        _assigned_visual(plan, project_root, run_id, roots[0]) if plan else None
    )
    manifest["visual_assignment"] = assignment
    visual_scenes = {project_root / assignment["scene"]} if assignment else set()
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            manifest["warnings"].append(
                f"source_missing: {root.relative_to(project_root).as_posix()}"
            )
            continue
        for parent, dirs, files in os.walk(root, followlinks=False):
            directory = Path(parent)
            if (
                not assignment
                and root == roots[0]
                and directory.name.startswith("scene_")
                and (
                    {"combined_house", "critic_final_views"} & set(dirs)
                    or "scene_status.json" in files
                )
            ):
                visual_scenes.add(directory)
            for name in sorted(dirs[:]):
                child = directory / name
                relative = child.relative_to(project_root)
                _, reason = _policy(child, relative)
                if child.is_symlink() or reason in {
                    "replay_assets_retained_on_server",
                    "cache_or_environment",
                }:
                    dirs.remove(name)
                    manifest["omitted"].append(
                        {
                            "path": relative.as_posix(),
                            "kind": "subtree",
                            "reason": (
                                "symlink_not_followed" if child.is_symlink() else reason
                            ),
                        }
                    )
            if (
                "policy_run_receipt.json" in files
                and "bank_admission.json" not in files
            ):
                manifest["omitted"].append(
                    {
                        "path": (directory / "bank_admission.json")
                        .relative_to(project_root)
                        .as_posix(),
                        "reason": "bank_admission_absent_at_source",
                    }
                )
            for name in sorted(files):
                path = directory / name
                relative = path.relative_to(project_root)
                key = relative.as_posix()
                if key in seen:
                    continue
                seen.add(key)
                if (
                    directory.name == "critic_final_views"
                    and path.name in _FINAL_VIEW_FILES
                ):
                    continue
                if path.is_symlink() or not path.is_file():
                    manifest["omitted"].append(
                        {"path": key, "reason": "symlink_or_special_file"}
                    )
                    continue
                priority, reason = _policy(path, relative)
                if priority is None:
                    manifest["omitted"].append(
                        {
                            "path": key,
                            "size_bytes": path.stat().st_size,
                            "reason": reason,
                        }
                    )
                    continue
                candidates.append((priority, key, path, reason))
    if plan is not None and json.loads(plan.read_bytes()).get("schema_version") == "sceneexpert.group_trial.v1" and audit_root is None:
        raise ValueError("a group review package requires the assigned audit directory")
    if audit_root is not None:
        from scenesmith.scene_expert.group_delivery import audit_files
        if plan is None:
            raise ValueError("group audit delivery requires a frozen plan")
        delivery, files = audit_files(project_root,audit_root,plan,run_id)
        manifest["group_assignment"] = delivery
        for path in files.values():
            candidates.append((-1,path.relative_to(project_root).as_posix(),path,"assigned_group_audit"))
    if not candidates and not visual_scenes and not require_final_views:
        raise ValueError("no review files found; check RUN_ID and source paths")
    prefix = f"{run_id}_review"
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    created = False
    included_originals: dict[str, dict[str, Any]] = {}
    try:
        # Exclusive creation protects previously downloaded packages.
        destination = output.open("xb")
        created = True
        with (
            destination,
            tarfile.open(fileobj=destination, mode="w:gz", compresslevel=6) as archive,
        ):
            core_sizes = [
                path.stat().st_size
                for priority, _, path, _ in candidates
                if priority <= 1
            ]
            core_bytes = sum(size for size in core_sizes if size <= max_file_bytes)
            visual, view_records, view_omissions = _pack_final_views(
                archive,
                prefix,
                project_root,
                roots[0],
                visual_scenes,
                required=require_final_views,
                assigned=assignment is not None,
                max_file_bytes=max_file_bytes,
                max_total_bytes=max(0, max_total_bytes - core_bytes),
            )
            manifest["visual_delivery"] = visual
            manifest["omitted"].extend(view_omissions)
            manifest["included"].extend(view_records)
            included_originals.update({row["path"]: row for row in view_records})
            total += sum(row["size_bytes"] for row in view_records)
            if (
                assignment
                and visual["state"] == "unassessed"
                and not all(
                    row["state"] == "failure_record_present" for row in visual["scenes"]
                )
            ):
                visual["state"] = "incomplete"
            if (
                not assignment
                and roots[0].is_relative_to(project_root / "outputs/critic_probe")
            ):
                visual["state"] = "incomplete"
            if visual["state"] == "incomplete":
                manifest["warnings"].append("visual_delivery_incomplete")
            for priority, key, path, kind in sorted(candidates):
                before = _stat_identity(path)
                # Archive copies of latest-run sometimes are real directories.
                # Omit only a byte-identical copy with a selected hydra counterpart.
                parts = Path(key).parts
                if "latest-run" in parts:
                    alias = list(parts)
                    alias[alias.index("latest-run")] = "hydra"
                    canonical_key = Path(*alias).as_posix()
                    counterpart = included_originals.get(canonical_key)
                    if counterpart and counterpart["size_bytes"] == before[0]:
                        digest = _sha(path)
                        if _stat_identity(path) != before:
                            raise ValueError(f"source changed while packaging: {key}")
                        if digest == counterpart["sha256"]:
                            manifest["omitted"].append(
                                {
                                    "path": key,
                                    "size_bytes": before[0],
                                    "reason": "identical_latest_run_copy",
                                    "canonical_path": canonical_key,
                                }
                            )
                            continue
                if before[0] > max_file_bytes:
                    if kind != "log":
                        manifest["omitted"].append(
                            {
                                "path": key,
                                "size_bytes": before[0],
                                "reason": "per_file_limit",
                            }
                        )
                        if priority in {0, 1, 10, 40}:
                            manifest["warnings"].append(f"{kind}_omitted: {key}")
                        continue
                    data = _log_excerpt(path)
                    archive_key = "_package/log_excerpts/" + key + ".excerpt.txt"
                    kind = "log_excerpt"
                else:
                    if total + before[0] > max_total_bytes:
                        manifest["omitted"].append(
                            {
                                "path": key,
                                "size_bytes": before[0],
                                "reason": "total_size_limit",
                            }
                        )
                        manifest["warnings"].append("total_size_limit_reached")
                        continue
                    data = path.read_bytes()
                    archive_key = key
                if _stat_identity(path) != before:
                    raise ValueError(
                        f"source changed while packaging; retry after the run stops: {key}"
                    )
                if total + len(data) > max_total_bytes:
                    manifest["omitted"].append(
                        {
                            "path": key,
                            "size_bytes": before[0],
                            "reason": "total_size_limit",
                        }
                    )
                    manifest["warnings"].append("total_size_limit_reached")
                    continue
                _add_bytes(archive, f"{prefix}/{archive_key}", data)
                total += len(data)
                record = {
                    "path": archive_key,
                    "source_path": key,
                    "kind": kind,
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                manifest["included"].append(record)
                if kind == "log_excerpt":
                    manifest["omitted"].append(
                        {
                            "path": key,
                            "size_bytes": before[0],
                            "reason": "oversized_log_excerpt_included",
                            "excerpt_path": archive_key,
                        }
                    )
                else:
                    included_originals[key] = record
            retained = {
                row["path"]
                for row in manifest["included"]
                if row["kind"] != "log_excerpt"
            }
            for row in visual["scenes"]:
                if (
                    row["state"] == "failure_record_present"
                    and row["status_ref"] not in retained
                ):
                    row.update(
                        state="incomplete",
                        reason="failure status omitted by package limit",
                    )
                    visual["state"] = "incomplete"
            if not manifest["included"] and visual["state"] != "incomplete":
                raise ValueError("size limits excluded all review files")
            manifest["selected_bytes"] = total
            manifest["finalization"] = _finalization_evidence(
                roots[0].relative_to(project_root).as_posix(),
                roots[1].relative_to(project_root).as_posix(),
                set(included_originals),
            )
            if manifest["finalization"]["missing_from_package"]:
                manifest["warnings"].append("finalization_not_established_by_package")
            manifest["warnings"] = sorted(set(manifest["warnings"]))
            readme = (
                b"SceneExpert lightweight review package\n\n"
                b"Original files keep project-relative paths and unchanged bytes.\n"
                b"Oversized log excerpts are derivatives under _package/log_excerpts/.\n"
                b"manifest.json lists included hashes and omitted files/subtrees.\n"
                b"This is not a full scene replay or training-ready archive. Retain the\n"
                b"complete source run on the server; full asset-based pair audits must\n"
                b"run there. Copied experiment audit reports are not recomputed here.\n"
                b"The finalization field inventories archived end markers only.\n"
                b"The visual_delivery field records whether the fixed views were delivered together.\n"
                b"Missing markers can mean an active, interrupted or partial run;\n"
                b"present markers do not certify successful execution or training readiness.\n"
            )
            _add_bytes(archive, f"{prefix}/_package/README.txt", readme)
            manifest["included"].append(
                {
                    "path": "_package/README.txt",
                    "kind": "package_note",
                    "size_bytes": len(readme),
                    "sha256": hashlib.sha256(readme).hexdigest(),
                }
            )
            _add_bytes(
                archive,
                f"{prefix}/_package/manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2).encode(),
            )
        checked = verify_package(output, plan=plan, project_root=project_root)
        with checksum_path.open("x", encoding="utf-8") as handle:
            handle.write(f"{_sha(output)}  {output.name}\n")
    except BaseException:
        # This invocation owns the exclusively created output, never source data.
        if created:
            output.unlink(missing_ok=True)
        raise
    return {
        "archive": str(output),
        "checksum": str(checksum_path),
        "archive_bytes": output.stat().st_size,
        "selected_bytes": total,
        "included_count": len(manifest["included"]),
        "omitted_count": len(manifest["omitted"]),
        "warnings": manifest["warnings"],
        "finalization": manifest["finalization"],
        "visual_delivery": checked["visual_delivery"],
    }


def _verify_visual_delivery(
    archive, prefix: str, manifest: dict, expected: dict
) -> dict:
    if manifest["schema_version"] not in {PACKAGE_SCHEMA, PREVIOUS_PACKAGE_SCHEMA}:
        return {"state": "unassessed", "required": False, "scenes": []}
    visual = manifest["visual_delivery"]
    if type(visual["required"]) is not bool or not isinstance(visual["scenes"], list):
        raise ValueError("invalid visual delivery inventory")
    members = set()
    scenes = set()
    complete = 0
    incomplete = False
    for row in visual["scenes"]:
        scene, state = row["scene"], row["state"]
        if (
            not PurePosixPath(scene).name.startswith("scene_")
            or scene in scenes
            or state
            not in {"complete", "incomplete", "unassessed", "failure_record_present"}
        ):
            raise ValueError("invalid or duplicate scene in visual delivery")
        scenes.add(scene)
        incomplete |= state == "incomplete" or (
            visual["required"]
            and (
                state == "unassessed"
                or manifest["schema_version"] == PACKAGE_SCHEMA
                and state != "complete"
            )
        )
        if (
            state == "failure_record_present"
            and manifest["schema_version"] == PACKAGE_SCHEMA
        ):
            ref = f"{scene}/scene_status.json"
            key = f"{prefix}/{ref}"
            if row.get("status_ref") != ref or key not in expected:
                raise ValueError("assigned failure has no archived status")
            with archive.extractfile(key) as stream:
                if json.load(stream).get("status") != "failed":
                    raise ValueError(
                        "assigned failure status differs from archived record"
                    )
        if state != "complete":
            continue
        paths = [f"{scene}/critic_final_views/{name}" for name in _FINAL_VIEW_FILES]
        house = f"{scene}/combined_house/house.blend"
        if row["members"] != paths or row["house"] != house:
            raise ValueError("unexpected house or member names in visual delivery")
        archive_paths = [f"{prefix}/{path}" for path in paths]
        records = [expected[path] for path in archive_paths]
        if [item["kind"] for item in records] != [
            "final_view_manifest",
            "final_view",
            "final_view",
        ]:
            raise ValueError("invalid final-view archive member types")
        with archive.extractfile(archive_paths[0]) as stream:
            render = json.load(stream)
        source = manifest["source_project_root"].replace("\\", "/").rstrip("/") + "/"
        original_path = lambda value: value.replace("\\", "/").removeprefix(source)
        if (
            render.get("schema_version") != FINAL_VIEW_SCHEMA
            or render.get("resolution") != 1536
            or render.get("samples") != 4
            or render.get("engine") != "eevee"
            or render.get("renderer")
            != "BlenderRenderer.render_agent_observation_views"
            or render.get("layout") != "top_plus_sides"
            or render.get("side")
            not in {"production_default_corner", "north", "east", "south", "west"}
            or (visual["required"] or manifest.get("visual_assignment"))
            and render["side"] != "production_default_corner"
            or original_path(render["input"]) != house
            or render.get("input_sha256") != row["house_sha256"]
            or len(render["renders"]) != 2
            or set(map(original_path, render["renders"])) != set(paths[1:])
            or render.get("render_sha256")
            != {
                PurePosixPath(record["path"]).name: record["sha256"]
                for record in records[1:]
            }
        ):
            raise ValueError(
                "archived render manifest disagrees with the delivered views"
            )
        for name in archive_paths[1:]:
            with archive.extractfile(name) as stream:
                png_stream_evidence(stream, name, 1536)
        members.update(archive_paths)
        complete += 1
    if members != {
        name
        for name, row in expected.items()
        if row["kind"] in {"final_view", "final_view_manifest"}
    }:
        raise ValueError("unbound final-view member in archive")
    if manifest.get("visual_assignment"):
        incomplete |= any(row["state"] == "unassessed" for row in visual["scenes"])
    elif (
        manifest["schema_version"] == PACKAGE_SCHEMA
        and PurePosixPath(manifest["source_roots"][0]).is_relative_to(
            "outputs/critic_probe"
        )
    ):
        incomplete = True
    incomplete |= visual["required"] and not complete
    if visual["state"] != (
        "incomplete" if incomplete else "complete" if complete else "unassessed"
    ):
        raise ValueError("visual delivery state disagrees with the scene inventory")
    return visual


def verify_package(
    path: Path, *, plan: Path | None = None, project_root: Path | None = None
) -> dict[str, Any]:
    """Check member hashes without extracting files or trusting experiment verdicts."""
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        manifests = [name for name in names if name.endswith("/_package/manifest.json")]
        if len(manifests) != 1 or len(set(names)) != len(names):
            raise ValueError("invalid review package manifest/member list")
        prefix = manifests[0].removesuffix("/_package/manifest.json")
        for member in members:
            relative = PurePosixPath(member.name)
            if (
                not member.isfile()
                or relative.is_absolute()
                or ".." in relative.parts
                or "\\" in member.name
                or ":" in member.name
                or not member.name.startswith(prefix + "/")
            ):
                raise ValueError("unsafe review package member")
        with archive.extractfile(manifests[0]) as stream:
            manifest = json.load(stream)
        if manifest.get("schema_version") not in {
            "sceneexpert.review_package.v1",
            PREVIOUS_PACKAGE_SCHEMA,
            PACKAGE_SCHEMA,
        }:
            raise ValueError("unsupported review package schema")
        expected = {prefix + "/" + row["path"]: row for row in manifest["included"]}
        if len(expected) != len(manifest["included"]):
            raise ValueError("duplicate package inventory entry")
        if set(names) != {*expected, manifests[0]}:
            raise ValueError("package member inventory differs from manifest")
        for name, row in expected.items():
            if archive.getmember(name).size != row["size_bytes"]:
                raise ValueError(f"package size mismatch: {name}")
            with archive.extractfile(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"package checksum mismatch: {name}")
        assignment = manifest.get("visual_assignment")
        if plan is not None:
            root = (project_root or Path.cwd()).resolve()
            independent = _assigned_visual(
                plan, root, manifest["run_id"], root / manifest["source_roots"][0]
            )
            if assignment != independent:
                raise ValueError("archived visual assignment differs from frozen plan")
        group = manifest.get("group_assignment")
        if group or (plan is not None and json.loads(plan.read_bytes()).get("schema_version") == "sceneexpert.group_trial.v1"):
            from scenesmith.scene_expert.group_delivery import binding
            if not group or plan is None:
                raise ValueError("frozen group plan and assigned audit files are required")
            directory = group["directory"]
            def audit_bytes(name):
                member = prefix + "/" + directory + "/" + name
                if member not in expected or expected[member].get("source_size_bytes",expected[member]["size_bytes"]) != expected[member]["size_bytes"]:
                    raise ValueError("required group assignment omitted or truncated")
                with archive.extractfile(member) as reader:
                    return reader.read()
            original = plan.read_bytes()
            if audit_bytes("plan.json") != original or group != dict(binding(root,manifest["run_id"],original,audit_bytes("batch.json")),directory=directory):
                raise ValueError("archived group assignment conflict")
        if assignment and [
            row["scene"] for row in manifest["visual_delivery"]["scenes"]
        ] != [assignment["scene"]]:
            raise ValueError("archived scene differs from the assigned scene")
        visual = _verify_visual_delivery(archive, prefix, manifest, expected)
        if assignment and plan is None:
            visual = dict(visual, state="incomplete", reason="frozen_plan_required")
        elif not assignment and PurePosixPath(
            manifest["source_roots"][0]
        ).is_relative_to("outputs/critic_probe"):
            visual = dict(visual, state="incomplete", reason="unbound_arm_delivery")
    return {
        "integrity_verified": True,
        "file_count": len(expected),
        "purpose": manifest["purpose"],
        "visual_delivery": visual,
    }
