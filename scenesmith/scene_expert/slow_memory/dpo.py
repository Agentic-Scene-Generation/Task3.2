"""Hard-grounded DPO curation, validation, and leakage-safe splits."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from scenesmith.scene_expert.slow_memory.decision_scope import (
    first_turn_messages as _first_turn,
)
from scenesmith.scene_expert.slow_memory.dpo_roster import (
    ResearchRoster,
    read_research_roster,
)
from scenesmith.scene_expert.slow_memory.independence import (
    DecisionIdentities,
    Identity,
    connected_indices,
)
from scenesmith.scene_expert.slow_memory.pareto import PARETO_POLICY
from scenesmith.scene_expert.slow_memory.pareto_evidence import (
    NativeOriginals,
    verified_native_order,
)
from scenesmith.scene_expert.slow_memory.schemas import (
    DPOPreferencePair,
    PreferenceTaskType,
    TrajectoryRecord,
)

DEFAULT_TRAINING_TASK_TYPES: frozenset[PreferenceTaskType] = frozenset(
    {"designer_initial", "designer_repair"}
)
_VOLATILE_CONTEXT_KEYS = frozenset(
    {
        "created_at",
        "updated_at",
        "run_id",
        "scene_id",
        "trace_id",
        "request_id",
        "elapsed_sec",
        "latency_sec",
        "queue_wait_sec",
        "ttft_sec",
        "decode_sec",
    }
)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _hash(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _canonical_context(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _canonical_context(item)
            for key, item in value.items()
            if str(key) not in _VOLATILE_CONTEXT_KEYS
        }
    if isinstance(value, list):
        return [_canonical_context(item) for item in value]
    return value


def _append_diagnostic(
    diagnostics: list[dict[str, Any]],
    *,
    reason: str,
    detail: str,
    trajectories: Iterable[TrajectoryRecord] = (),
) -> None:
    records = list(trajectories)
    diagnostics.append(
        {
            "reason": reason,
            "detail": detail,
            "trajectory_ids": [record.trajectory_id for record in records],
            "context_hashes": sorted({record.context_hash for record in records}),
            "task_ids": sorted({record.task_id for record in records}),
            "task_types": sorted({record.task_type for record in records}),
        }
    )


def load_trajectories(
    paths: Iterable[Path],
    *,
    locations: dict[str, Path] | None = None,
) -> tuple[list[TrajectoryRecord], list[dict[str, Any]]]:
    """Load and deduplicate both legacy and v2 trajectory rows."""

    trajectories: dict[str, TrajectoryRecord] = {}
    payload_hashes: dict[str, str] = {}
    diagnostics: list[dict[str, Any]] = []
    for source in paths:
        source = Path(source)
        if source.is_dir():
            candidates = sorted(source.rglob("trajectories*.jsonl"))
            if not candidates:
                diagnostics.append(
                    {
                        "reason": "no_trajectory_files",
                        "detail": str(source),
                        "trajectory_ids": [],
                        "context_hashes": [],
                        "task_ids": [],
                        "task_types": [],
                    }
                )
        else:
            candidates = [source]
        for path in candidates:
            if not path.exists():
                diagnostics.append(
                    {
                        "reason": "missing_trajectory_source",
                        "detail": str(path),
                        "trajectory_ids": [],
                        "context_hashes": [],
                        "task_ids": [],
                        "task_types": [],
                    }
                )
                continue
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                try:
                    record = TrajectoryRecord.model_validate_json(line)
                except (ValidationError, ValueError) as exc:
                    diagnostics.append(
                        {
                            "reason": "invalid_trajectory",
                            "detail": f"{path}:{line_number}: {exc}",
                            "trajectory_ids": [],
                            "context_hashes": [],
                            "task_ids": [],
                            "task_types": [],
                        }
                    )
                    continue
                # Compare the immutable serialized observation before rebasing
                # media paths. ACP archives often contain byte-identical hydra
                # and latest-run copies; their local absolute paths differ.
                payload_hash = _hash(_canonical(record.model_dump(mode="json")), 64)
                previous_hash = payload_hashes.get(record.trajectory_id)
                if previous_hash is not None:
                    if previous_hash != payload_hash:
                        trajectories.pop(record.trajectory_id, None)
                        if locations is not None:
                            locations.pop(record.trajectory_id, None)
                        _append_diagnostic(
                            diagnostics,
                            reason="trajectory_id_collision",
                            detail="same trajectory_id has different serialized payloads; quarantined",
                            trajectories=[record],
                        )
                    continue
                payload_hashes[record.trajectory_id] = payload_hash
                resolved_refs: list[dict[str, Any]] = []
                for reference in record.image_refs:
                    normalized = dict(reference)
                    path_value = str(normalized.get("path") or "").strip()
                    image_path = Path(path_value)
                    if path_value and not image_path.is_absolute():
                        normalized["path"] = str((path.parent / image_path).resolve())
                    resolved_refs.append(normalized)
                record = record.model_copy(
                    update={"image_refs": resolved_refs}, deep=True
                )
                trajectories[record.trajectory_id] = record
                if locations is not None:
                    locations[record.trajectory_id] = path
    return list(trajectories.values()), diagnostics


def _prompt_messages(record: TrajectoryRecord) -> list[dict[str, Any]]:
    return record.messages or [{"role": "user", "content": record.prompt}]


def _completion_messages(record: TrajectoryRecord) -> list[dict[str, Any]]:
    return record.completion_messages or [
        {"role": "assistant", "content": record.response}
    ]


def _image_identity(record: TrajectoryRecord, cache: dict[Path, str]) -> list[str]:
    """Verify each side's source bytes before copying the chosen package view."""
    identities = []
    for reference in record.image_refs:
        value = reference.get("path")
        path = Path(value).resolve() if isinstance(value, str) and value else None
        if path is None or not path.is_file():
            identities.append("")
            continue
        if path not in cache:
            cache[path] = _file_sha256(path)
        actual = cache[path]
        expected = reference.get("sha256")
        identities.append(actual if not expected or expected == actual else "")
    return identities


def _image_paths(record: TrajectoryRecord) -> list[str]:
    return [
        str(reference.get("path") or "")
        for reference in record.image_refs
        if reference.get("path")
    ]


def _candidate_rank(record: TrajectoryRecord) -> tuple[Any, ...]:
    return (
        record.outcome.preference_key(),
        (
            float(record.evidence.quality_score)
            if record.evidence.quality_score is not None
            else -1.0
        ),
        record.trajectory_id,
    )


def _context_mismatch(
    chosen: TrajectoryRecord, rejected: TrajectoryRecord, cache: dict[Path, str]
) -> tuple[str, str] | None:
    left_media = _image_identity(chosen, cache)
    right_media = _image_identity(rejected, cache)
    if any(not value for value in [*left_media, *right_media]):
        return (
            "unverifiable_media_context",
            "visual input bytes missing or different from their recorded hash",
        )
    checks = (
        (
            "context_hash_prompt_mismatch",
            _prompt_messages(chosen),
            _prompt_messages(rejected),
            "matching context hashes contain different model-visible messages",
        ),
        (
            "context_hash_tool_mismatch",
            chosen.tools,
            rejected.tools,
            "matching context hashes contain different tool schemas",
        ),
        (
            "context_hash_media_mismatch",
            left_media,
            right_media,
            "matching context hashes contain different visual inputs",
        ),
        (
            "context_hash_spatial_mismatch",
            _canonical_context(chosen.spatial_context),
            _canonical_context(rejected.spatial_context),
            "matching context hashes contain different spatial state",
        ),
    )
    for reason, left, right, detail in checks:
        if _canonical(left) != _canonical(right):
            return reason, detail
    return None


def _preference_margin(
    chosen: TrajectoryRecord,
    rejected: TrajectoryRecord,
    *,
    min_quality_margin: float,
) -> tuple[float | None, dict[str, Any]]:
    chosen_score = chosen.evidence.quality_score
    rejected_score = rejected.evidence.quality_score
    if chosen_score is None or rejected_score is None:
        return None, {"reason": "missing_quality_score"}
    raw_margin = float(chosen_score - rejected_score)
    chosen_key = chosen.outcome.preference_key()
    rejected_key = rejected.outcome.preference_key()
    if chosen_key < rejected_key:
        return None, {
            "reason": "outcome_order_conflict",
            "raw_quality_margin": raw_margin,
            "chosen_outcome_key": chosen_key,
            "rejected_outcome_key": rejected_key,
        }
    hard_first_dominance = chosen_key > rejected_key
    if raw_margin < min_quality_margin and not hard_first_dominance:
        return None, {
            "reason": "insufficient_quality_margin",
            "raw_quality_margin": raw_margin,
        }
    effective_margin = (
        raw_margin if raw_margin >= min_quality_margin else float(min_quality_margin)
    )
    return effective_margin, {
        "raw_quality_margin": raw_margin,
        "hard_first_dominance": hard_first_dominance,
        "chosen_outcome_key": chosen_key,
        "rejected_outcome_key": rejected_key,
    }


def _pick_native_pair(
    accepted: list[TrajectoryRecord],
    rejected: list[TrajectoryRecord],
    originals: NativeOriginals,
    locations: dict[str, Path],
    media_hashes: dict[Path, str],
    diagnostics: list[dict[str, Any]],
    minimum_margin: float,
    roster: ResearchRoster | None,
):
    from scenesmith.scene_expert.slow_memory.decision_scope import first_turn_has_design

    for chosen in sorted(accepted, key=_candidate_rank, reverse=True):
        for negative in sorted(rejected, key=_candidate_rank):
            responses = [_completion_messages(row) for row in (chosen, negative)]
            mismatch = _context_mismatch(chosen, negative, media_hashes)
            if (
                chosen.task_type != "designer_initial"
                or chosen.stage != "furniture"
                or chosen.scenario_family_id != negative.scenario_family_id
                or not all(first_turn_has_design(side) for side in responses)
            ):
                reason, detail = (
                    "pareto_not_verified_furniture_initial_mutation_pair",
                    "native scope",
                )
            elif mismatch is not None:
                reason, detail = mismatch
            elif _canonical(_first_turn(responses[0])) == _canonical(
                _first_turn(responses[1])
            ):
                reason, detail = (
                    "identical_responses",
                    "same first action under the exact context",
                )
            else:
                left, left_reason = originals.candidate(
                    locations.get(chosen.trajectory_id), chosen.trajectory_id, chosen
                )
                right, right_reason = originals.candidate(
                    locations.get(negative.trajectory_id),
                    negative.trajectory_id,
                    negative,
                )
                reason = left_reason or right_reason
                detail = _canonical({"chosen": left_reason, "rejected": right_reason})
                if left is not None and right is not None:
                    reason = verified_native_order(left, right)
                    detail = "native order retained; pair excluded"
                    margin, evidence = _preference_margin(
                        left.record, right.record, min_quality_margin=minimum_margin
                    )
                    if not reason and margin is not None:
                        try:
                            binding = roster.match(left) if roster is not None else None
                            if roster is not None and binding != roster.match(right):
                                raise ValueError("native candidates bind different roster tasks")
                        except (OSError, ValueError) as error:
                            reason, detail = "pareto_frozen_roster_mismatch", str(error)
                        else:
                            return left, right, binding
                    if not reason:
                        reason, detail = (
                            str(evidence.get("reason") or "invalid_preference_margin"),
                            _canonical(evidence),
                        )
            _append_diagnostic(
                diagnostics,
                reason=reason,
                detail=detail,
                trajectories=[chosen, negative],
            )
    return None


def build_preference_pairs(
    trajectories: Iterable[TrajectoryRecord],
    *,
    min_quality_margin: float = 0.05,
    preference_policy: str = "strict",
    include_task_types: set[str] | frozenset[str] | None = None,
    source_locations: dict[str, Path] | None = None,
    frozen_roster: ResearchRoster | None = None,
) -> tuple[list[DPOPreferencePair], list[dict[str, Any]]]:
    """Build one observed best-vs-worst pair per exact decision context.

    Transport validity, deterministic hard constraints, and spatial relation
    satisfaction rank ahead of critic aesthetics. Critic advice is eligible only
    when independent downstream execution established its causal outcome.
    """

    from scenesmith.scene_expert.slow_memory.relative import (
        RELATIVE_POLICY,
        select_relative,
    )

    if preference_policy not in {"strict", RELATIVE_POLICY, PARETO_POLICY}:
        raise ValueError("unsupported preference policy")
    if not math.isfinite(min_quality_margin) or min_quality_margin <= 0:
        raise ValueError("min_quality_margin must be finite and positive")
    groups: dict[tuple[str, str, str, str, str, str], list[TrajectoryRecord]] = (
        defaultdict(list)
    )
    diagnostics: list[dict[str, Any]] = []
    for record in trajectories:
        if (
            include_task_types is not None
            and record.task_type not in include_task_types
        ):
            _append_diagnostic(
                diagnostics,
                reason="excluded_task_type",
                detail=f"task type {record.task_type!r} is not enabled for this export",
                trajectories=[record],
            )
            continue
        if not record.prompt_complete or not record.response_complete:
            _append_diagnostic(
                diagnostics,
                reason="truncated_payload",
                detail="truncated model messages cannot be used for DPO",
                trajectories=[record],
            )
            continue
        if record.agent_role == "critic" and not record.outcome.causal_link_verified:
            _append_diagnostic(
                diagnostics,
                reason="critic_causal_link_unverified",
                detail=(
                    "critic advice needs independent downstream designer/execution "
                    "evidence; self-scoring is not a preference label"
                ),
                trajectories=[record],
            )
            continue
        if not record.evidence.authoritative:
            _append_diagnostic(
                diagnostics,
                reason="non_authoritative_evidence",
                detail="record remains audit data, not preference training data",
                trajectories=[record],
            )
            continue
        if record.evidence.verdict not in {"accepted", "rejected"}:
            _append_diagnostic(
                diagnostics,
                reason="unlabeled_trajectory",
                detail="no candidate-level accepted/rejected verdict",
                trajectories=[record],
            )
            continue
        source = (source_locations or {}).get(record.trajectory_id)
        if source is not None and source.parent.name == "slow_memory":
            slot = source.parent.parent
            if slot.name in {"A","B","C","D"} and slot.parent.name.startswith("group_"):
                from scenesmith.scene_expert.research_endpoint import preference_blocker
                try:
                    reason = preference_blocker(json.loads((slot/"report.json").read_bytes()))
                except (OSError, ValueError, TypeError, KeyError):
                    reason = "native_source_report_unavailable"
                if reason:
                    _append_diagnostic(diagnostics, reason=reason, detail="Native task obligation audit", trajectories=[record])
                    continue
        key = (
            record.context_hash,
            record.task_id,
            record.stage,
            record.agent_role,
            record.event,
            record.task_type,
        )
        groups[key].append(record)

    pairs: list[DPOPreferencePair] = []
    media_hashes: dict[Path, str] = {}
    originals = NativeOriginals()
    source_locations = source_locations or {}
    for key, records in groups.items():
        accepted = [
            record for record in records if record.evidence.verdict == "accepted"
        ]
        rejected = [
            record for record in records if record.evidence.verdict == "rejected"
        ]
        native_originals = {}
        binding = None
        if preference_policy == PARETO_POLICY and accepted and rejected:
            picked = _pick_native_pair(
                accepted,
                rejected,
                originals,
                source_locations,
                media_hashes,
                diagnostics,
                min_quality_margin,
                frozen_roster,
            )
            if picked is None:
                continue
            left, right, binding = picked
            chosen, negative = left.record, right.record
            preference_basis = "accepted_vs_rejected_outcome"
            relative = None
            negative_evidence = None
            native_originals = {
                "native_originals": {"chosen": left.receipt, "rejected": right.receipt}
            }
            if binding is not None:
                native_originals["roster_binding"] = binding.binding()
                native_originals["source_scenario_family_id"] = chosen.scenario_family_id
        elif preference_policy == PARETO_POLICY:
            _append_diagnostic(
                diagnostics,
                reason="no_eligible_preference_contrast",
                detail="native policy requires both an observed accepted and rejected candidate",
                trajectories=records,
            )
            continue
        else:
            relative = (
                select_relative(records, min_quality_margin)
                if preference_policy == RELATIVE_POLICY and not (accepted and rejected)
                else None
            )
            if not accepted and relative is None:
                _append_diagnostic(
                    diagnostics,
                    reason=(
                        "no_accepted_candidate"
                        if len(records) > 1
                        else "missing_exact_context_counterpart"
                    ),
                    detail="exact context has no authoritative accepted response",
                    trajectories=records,
                )
                continue
            chosen = relative[0] if relative else max(accepted, key=_candidate_rank)
            preference_basis = "accepted_vs_rejected_outcome"
            negative_evidence = None
            if relative:
                negative = relative[1]
                preference_basis = RELATIVE_POLICY
            elif rejected:
                negative = min(rejected, key=_candidate_rank)
            else:
                critic_ranked = [
                    record
                    for record in accepted
                    if record.evidence.kind in {"critic", "critic_and_deterministic"}
                    and record.evidence.quality_score is not None
                ]
                if len(critic_ranked) < 2:
                    _append_diagnostic(
                        diagnostics,
                        reason=(
                            "no_eligible_preference_contrast"
                            if len(records) > 1
                            else "missing_exact_context_counterpart"
                        ),
                        detail=(
                            "exact context has neither a rejected outcome nor two "
                            "independently critic-scored observed responses"
                        ),
                        trajectories=records,
                    )
                    continue
                chosen = max(critic_ranked, key=_candidate_rank)
                negative = min(critic_ranked, key=_candidate_rank)
                preference_basis = "relative_main_critic_ranking"
                negative_evidence = negative.evidence.model_copy(
                    update={
                        "verdict": "rejected",
                        "source": negative.evidence.source + ":relative_preference",
                        "details": {
                            **negative.evidence.details,
                            "observed_runtime_verdict": "accepted",
                            "preference_derivation": (
                                "lower hard-first outcome under the exact same context"
                            ),
                        },
                    },
                    deep=True,
                )
        mismatch = _context_mismatch(chosen, negative, media_hashes)
        if mismatch is not None:
            _append_diagnostic(
                diagnostics,
                reason=mismatch[0],
                detail=mismatch[1],
                trajectories=[chosen, negative],
            )
            continue
        if chosen.evidence.kind == "none" or negative.evidence.kind == "none":
            _append_diagnostic(
                diagnostics,
                reason="unsupported_evidence_kind",
                detail="both sides require critic or deterministic evidence",
                trajectories=[chosen, negative],
            )
            continue
        chosen_completion = _completion_messages(chosen)
        rejected_completion = _completion_messages(negative)
        if _canonical(chosen_completion) == _canonical(rejected_completion):
            _append_diagnostic(
                diagnostics,
                reason="identical_responses",
                detail="chosen and rejected evidence point to identical output",
                trajectories=[chosen, negative],
            )
            continue
        margin, margin_evidence = _preference_margin(
            chosen,
            negative,
            min_quality_margin=min_quality_margin,
        )
        if relative:
            margin = chosen.evidence.quality_score - negative.evidence.quality_score
            margin_evidence = {
                "basis": RELATIVE_POLICY,
                "observed_quality_delta": margin,
                "physical_regression": False,
            }
        if margin is None:
            reason = str(margin_evidence.get("reason") or "invalid_preference_margin")
            _append_diagnostic(
                diagnostics,
                reason=reason,
                detail=_canonical(margin_evidence),
                trajectories=[chosen, negative],
            )
            continue
        pair_id = "dpo_" + _hash(
            "|".join([*key, chosen.trajectory_id, negative.trajectory_id]), 32
        )
        pairs.append(
            DPOPreferencePair(
                pair_id=pair_id,
                prompt=_prompt_messages(chosen),
                chosen=chosen_completion,
                rejected=rejected_completion,
                tools=chosen.tools,
                images=_image_paths(chosen),
                context_hash=chosen.context_hash,
                leakage_group=(
                    binding.family if binding is not None else
                    chosen.scenario_family_id or chosen.task_id
                ),
                task_id=chosen.task_id,
                stage=chosen.stage,
                agent_role=chosen.agent_role,
                task_type=chosen.task_type,
                chosen_trajectory_id=chosen.trajectory_id,
                rejected_trajectory_id=negative.trajectory_id,
                chosen_evidence=chosen.evidence,
                rejected_evidence=negative_evidence or negative.evidence,
                chosen_outcome=chosen.outcome,
                rejected_outcome=negative.outcome,
                quality_margin=margin,
                spatial_context=chosen.spatial_context,
                provenance={
                    **native_originals,
                    "chosen_run_id": chosen.run_id,
                    "rejected_run_id": negative.run_id,
                    "chosen_source_refs": chosen.source_refs,
                    "rejected_source_refs": negative.source_refs,
                    "chosen_original_trajectory_id": (
                        chosen.provenance.get("rescoring") or {}
                    ).get("original_trajectory_id"),
                    "rejected_original_trajectory_id": (
                        negative.provenance.get("rescoring") or {}
                    ).get("original_trajectory_id"),
                    "chosen_model_id": chosen.model_id,
                    "rejected_model_id": negative.model_id,
                    "chosen_config_hash": chosen.config_hash,
                    "rejected_config_hash": negative.config_hash,
                    "exact_prompt_match": True,
                    "exact_tool_schema_match": True,
                    "exact_media_context_match": True,
                    "matched_source_media_sha256": _image_identity(
                        chosen, media_hashes
                    ),
                    "exact_spatial_context_match": True,
                    "preference_basis": preference_basis,
                    "preference_policy": preference_policy,
                    "relative_minimum_margin": min_quality_margin,
                    "preference_order": "execution_then_hard_then_relation_then_visual",
                    "preference_margin_evidence": margin_evidence,
                    "rejected_response_is_observed": True,
                },
            )
        )
    return sorted(pairs, key=lambda pair: pair.pair_id), diagnostics


def _split_groups(
    pairs: list[DPOPreferencePair],
    *,
    identities: list[set[Identity]],
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[DPOPreferencePair]]:
    if validation_ratio < 0 or test_ratio < 0 or validation_ratio + test_ratio >= 1:
        raise ValueError("validation_ratio + test_ratio must be in [0, 1)")
    by_group = {
        _canonical(sorted(set().union(*(identities[index] for index in group)))): [
            pairs[index] for index in group
        ]
        for group in connected_indices(identities)
    }
    groups = sorted(by_group, key=lambda group: (_hash(f"{seed}:{group}", 64), group))
    count = len(groups)
    validation_count = round(count * validation_ratio)
    test_count = round(count * test_ratio)
    if count >= 3 and validation_ratio > 0:
        validation_count = max(1, validation_count)
    if count >= 3 and test_ratio > 0:
        test_count = max(1, test_count)
    while validation_count + test_count >= count and test_count > 0:
        test_count -= 1
    while validation_count + test_count >= count and validation_count > 0:
        validation_count -= 1
    train_count = count - validation_count - test_count
    assignments = {
        group: (
            "train"
            if index < train_count
            else "validation"
            if index < train_count + validation_count
            else "test"
        )
        for index, group in enumerate(groups)
    }
    splits = {"train": [], "validation": [], "test": []}
    for group, group_pairs in by_group.items():
        splits[assignments[group]].extend(group_pairs)
    return splits


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _vision_messages(
    messages: list[dict[str, Any]],
    *,
    image_count: int = 0,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    placeholders = 0
    for raw in messages:
        message = dict(raw)
        content = message.get("content", "")
        if isinstance(content, list):
            items = [dict(item) for item in content if isinstance(item, dict)]
        elif content in (None, "") and message.get("tool_calls"):
            items = []
        else:
            items = [{"type": "text", "text": str(content)}]
        placeholders += sum(item.get("type") == "image" for item in items)
        message["content"] = items
        normalized.append(message)
    missing = max(0, image_count - placeholders)
    if missing:
        target = next(
            (
                message
                for message in reversed(normalized)
                if message.get("role") == "user"
            ),
            None,
        )
        if target is None:
            raise ValueError("multimodal preference prompt has no user message")
        target["content"] = [
            *[{"type": "image"} for _ in range(missing)],
            *target.get("content", []),
        ]
    if placeholders > image_count:
        raise ValueError("prompt has more image placeholders than packaged images")
    return normalized


def _materialize_pair_media(
    pair: DPOPreferencePair,
    *,
    output_dir: Path,
) -> tuple[DPOPreferencePair | None, str]:
    if not pair.images:
        return pair, ""
    relative_images: list[str] = []
    for source_value in pair.images:
        source = Path(source_value)
        if not source.is_file():
            return None, f"missing visual input: {source}"
        digest = _file_sha256(source)
        suffix = source.suffix.lower() or ".bin"
        destination = output_dir / "images" / f"{digest}{suffix}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
        relative_images.append(destination.relative_to(output_dir).as_posix())
    expected = pair.provenance.get("matched_source_media_sha256")
    if (
        expected is not None
        and [Path(image).stem for image in relative_images] != expected
    ):
        return None, "source media changed after matching the two decisions"
    try:
        prompt = _vision_messages(pair.prompt, image_count=len(relative_images))
        chosen = _vision_messages(pair.chosen)
        rejected = _vision_messages(pair.rejected)
    except ValueError as exc:
        return None, str(exc)
    return (
        pair.model_copy(
            update={
                "images": relative_images,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            },
            deep=True,
        ),
        "",
    )


def _validate_native_export(
    pair: DPOPreferencePair,
    originals: NativeOriginals,
    dataset_dir: Path,
    split: str,
    roster: ResearchRoster | None,
) -> str:
    from scenesmith.scene_expert.slow_memory.decision_scope import first_turn_has_design

    if (
        pair.task_type != "designer_initial"
        or pair.stage != "furniture"
        or pair.provenance.get("completion_view") != "first_turn"
    ):
        return "scope"
    proof = pair.provenance.get("native_originals")
    if not isinstance(proof, dict) or set(proof) != {"chosen", "rejected"}:
        return "pareto_native_pair_originals_missing"
    verified = []
    reasons = {}
    for side in ("chosen", "rejected"):
        ref = proof[side]
        location = ref.get("trajectory_path") if isinstance(ref, dict) else None
        candidate, reason = originals.candidate(
            Path(location) if isinstance(location, str) and location else None,
            getattr(pair, f"{side}_trajectory_id"),
        )
        if candidate is None:
            reasons[side] = reason
        elif candidate.receipt != ref:
            reasons[side] = "pareto_native_export_receipt_changed"
        else:
            verified.append(candidate)
    if reasons:
        return _canonical(reasons)
    left, right = verified
    leakage_group = left.record.scenario_family_id or left.record.task_id
    if roster is not None:
        binding = roster.match(left)
        if (
            binding != roster.match(right)
            or binding.split != split
            or binding.binding() != pair.provenance.get("roster_binding")
            or left.record.scenario_family_id
            != pair.provenance.get("source_scenario_family_id")
        ):
            return "pareto_exported_roster_binding_conflicts_with_original"
        leakage_group = binding.family
    reason = verified_native_order(left, right)
    if reason:
        return reason
    if _context_mismatch(left.record, right.record, {}) is not None:
        return "pareto_native_pair_context_mismatch"
    native_images = _image_identity(left.record, {})
    image_paths = [(dataset_dir / image).resolve() for image in pair.images]
    if any(
        not path.is_relative_to(dataset_dir.resolve()) for path in image_paths
    ) or native_images != [_file_sha256(path) for path in image_paths]:
        return "pareto_exported_images_conflict_with_original"
    prompt = _prompt_messages(left.record)
    if pair.images:
        prompt = _vision_messages(prompt, image_count=len(pair.images))
    if (
        pair.prompt != prompt
        or pair.tools != left.record.tools
        or pair.task_id != left.record.task_id
        or pair.context_hash != left.record.context_hash
        or pair.spatial_context != left.record.spatial_context
        or pair.leakage_group != leakage_group
    ):
        return "pareto_exported_context_conflicts_with_original"
    for side, original in zip(("chosen", "rejected"), verified, strict=True):
        record = original.record
        response = _first_turn(_completion_messages(record))
        if pair.images:
            response = _vision_messages(response)
        if (
            getattr(pair, side) != response
            or not first_turn_has_design(response)
            or getattr(pair, f"{side}_evidence") != record.evidence
            or getattr(pair, f"{side}_outcome") != record.outcome
        ):
            return f"pareto_exported_{side}_conflicts_with_original"
    return ""


def validate_dataset_dir(
    dataset_dir: Path,
    *,
    expected_policy: str | None = None,
    frozen_split: dict[str, str] | None = None,
    frozen_roster: ResearchRoster | None = None,
) -> dict[str, Any]:
    """Validate schemas, preference proofs, media, and split isolation."""

    dataset_dir = Path(dataset_dir)
    identities = DecisionIdentities(dataset_dir)
    originals = NativeOriginals()
    split_names = ("train", "validation", "test")
    decision_rows: list[tuple[str, str, set[Identity]]] = []
    errors: list[str] = []
    manifest_path = dataset_dir / "manifest.json"
    if expected_policy is None and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_bytes())
            expected_policy = manifest.get("preference_policy")
            if frozen_split is None:
                frozen_split = manifest.get("split_assignments")
            reference = manifest.get("research_roster")
            if frozen_roster is None and reference is not None:
                frozen_roster = read_research_roster(
                    Path(reference["path"]), expected_sha256=reference["sha256"]
                )
        except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
            errors.append(f"invalid dataset manifest: {exc}")
    if frozen_roster is not None and expected_policy != PARETO_POLICY:
        errors.append("research roster requires native Pareto policy")
    split_groups: dict[str, set[str]] = {}
    split_counts: dict[str, int] = {}
    certified_tasks: dict[str, set[str]] = {split: set() for split in split_names}
    certified_families: dict[str, set[str]] = {split: set() for split in split_names}
    pair_ids: set[str] = set()
    role_counts: Counter[str] = Counter()
    task_type_counts: Counter[str] = Counter()
    multimodal_count = 0
    tool_pair_count = 0
    for split in split_names:
        path = dataset_dir / f"{split}.jsonl"
        groups: set[str] = set()
        count = 0
        if not path.exists():
            errors.append(f"missing split file: {path.name}")
            split_groups[split] = groups
            split_counts[split] = 0
            continue
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                pair = DPOPreferencePair.model_validate_json(line)
            except (ValidationError, ValueError) as exc:
                errors.append(f"{path.name}:{line_number}: {exc}")
                continue
            if pair.pair_id in pair_ids:
                errors.append(f"duplicate pair_id: {pair.pair_id}")
            pair_ids.add(pair.pair_id)
            proofs = (
                "exact_prompt_match",
                "exact_tool_schema_match",
                "exact_media_context_match",
                "exact_spatial_context_match",
            )
            for proof in proofs:
                if (
                    pair.schema_version.endswith(".v2")
                    and pair.provenance.get(proof) is not True
                ):
                    errors.append(f"pair does not prove {proof}: {pair.pair_id}")
            if pair.provenance.get("rejected_response_is_observed") is not True:
                errors.append(
                    f"pair does not prove rejected response provenance: {pair.pair_id}"
                )
            actual_policy = pair.provenance.get("preference_policy")
            if (
                expected_policy == PARETO_POLICY
                or actual_policy == PARETO_POLICY
                or "native_originals" in pair.provenance
            ):
                try:
                    if actual_policy != PARETO_POLICY:
                        reason = (
                            "native Pareto use requires the original row policy tag"
                        )
                    elif (
                        frozen_roster is None
                        and (
                            not isinstance(frozen_split, dict)
                            or frozen_split.get(pair.leakage_group) != split
                        )
                    ):
                        reason = "native Pareto use requires the frozen family split"
                    else:
                        reason = _validate_native_export(
                            pair, originals, dataset_dir, split, frozen_roster
                        )
                except (OSError, TypeError, ValueError) as error:
                    reason = str(error)
                if reason:
                    errors.append(
                        f"invalid native Pareto pair {pair.pair_id}: {reason}"
                    )
                elif frozen_roster is not None:
                    certified_tasks[split].add(pair.task_id)
                    certified_families[split].add(pair.leakage_group)
            if pair.agent_role == "critic" and not (
                pair.chosen_outcome.causal_link_verified
                and pair.rejected_outcome.causal_link_verified
            ):
                errors.append(f"critic pair lacks causal evidence: {pair.pair_id}")
            location = f"{path.name}:{line_number}"
            try:
                decision_rows.append((split, location, identities.keys(pair)))
            except (ValueError, TypeError, OSError) as exc:
                errors.append(f"{location}: decision identity unavailable: {exc}")
            groups.add(pair.leakage_group)
            role_counts[pair.agent_role] += 1
            task_type_counts[pair.task_type] += 1
            multimodal_count += int(bool(pair.images))
            tool_pair_count += int(bool(pair.tools))
            count += 1
        split_groups[split] = groups
        split_counts[split] = count
    independent_groups = dict.fromkeys(split_names, 0)
    for component in connected_indices([row[2] for row in decision_rows]):
        member_splits = {decision_rows[index][0] for index in component}
        if len(member_splits) == 1:
            independent_groups[next(iter(member_splits))] += 1
            continue
        locations = [decision_rows[index][1] for index in component]
        splits_by_key: dict[Identity, set[str]] = defaultdict(set)
        for index in component:
            split, _, keys = decision_rows[index]
            for key in keys:
                splits_by_key[key].add(split)
        kinds = sorted(
            {key[0] for key, splits in splits_by_key.items() if len(splits) > 1}
        )
        errors.append(
            f"decision leakage between {', '.join(sorted(member_splits))} "
            f"via {', '.join(kinds)}: {', '.join(locations)}"
        )
    if split_counts.get("train", 0) == 0:
        errors.append("training split is empty")
    return {
        "schema_version": "sceneexpert.dpo_validation.v2",
        "validated_at": _utc_now(),
        "valid": not errors,
        "errors": errors,
        "split_counts": split_counts,
        "split_independent_groups": independent_groups,
        "split_certified_tasks": {
            split: len(tasks) for split, tasks in certified_tasks.items()
        },
        "split_certified_families": {
            split: len(families) for split, families in certified_families.items()
        },
        "split_leakage_groups": {
            split: sorted(groups) for split, groups in split_groups.items()
        },
        "pair_count": len(pair_ids),
        "pairs_by_role": dict(sorted(role_counts.items())),
        "pairs_by_task_type": dict(sorted(task_type_counts.items())),
        "multimodal_pair_count": multimodal_count,
        "tool_pair_count": tool_pair_count,
    }


def export_dpo_dataset(
    *,
    trajectory_sources: Iterable[Path],
    output_dir: Path,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    min_quality_margin: float = 0.05,
    preference_policy: str = "strict",
    split_assignments: dict[str, str] | None = None,
    frozen_roster: ResearchRoster | None = None,
    completion_view: str = "full",
    require_direct_action: bool = False,
    include_task_types: set[str] | frozenset[str] | None = DEFAULT_TRAINING_TASK_TYPES,
) -> dict[str, Any]:
    """Materialize a portable, auditable tool/VLM DPO dataset package."""

    trajectory_sources = [Path(path) for path in trajectory_sources]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    roster_capacity = None
    if frozen_roster is not None:
        if preference_policy != PARETO_POLICY:
            raise ValueError("research roster requires native Pareto policy")
        if split_assignments is not None and split_assignments != {
            task.task_id: task.split for task in frozen_roster.tasks.values()
        }:
            raise ValueError("split assignments disagree with the research roster")
        split_assignments = {
            task.family: task.split for task in frozen_roster.tasks.values()
        }
        roster_capacity = frozen_roster.capacity()
    locations: dict[str, Path] = {}
    trajectories, load_diagnostics = load_trajectories(
        trajectory_sources, locations=locations
    )
    pairs, pair_diagnostics = build_preference_pairs(
        trajectories,
        min_quality_margin=min_quality_margin,
        preference_policy=preference_policy,
        include_task_types=include_task_types,
        source_locations=locations,
        frozen_roster=frozen_roster,
    )
    diagnostics = load_diagnostics + pair_diagnostics
    if preference_policy == PARETO_POLICY and pairs and split_assignments is None:
        raise ValueError(
            "native Pareto training data requires a frozen family partition"
        )
    raw_preference_pair_count = len(pairs)
    if completion_view not in {"full", "first_turn"}:
        raise ValueError("completion_view must be full or first_turn")
    if preference_policy == PARETO_POLICY and completion_view != "first_turn":
        raise ValueError("native Pareto export requires the first_turn completion view")
    portable_pairs: list[DPOPreferencePair] = []
    for pair in pairs:
        if require_direct_action:
            from scenesmith.scene_expert.slow_memory.decision_scope import (
                first_turn_has_design,
            )

            if not all(
                first_turn_has_design(side) for side in (pair.chosen, pair.rejected)
            ):
                diagnostics.append(
                    {"reason": "first_turn_not_direct_design", "pair_id": pair.pair_id}
                )
                continue
        if completion_view == "first_turn":
            chosen, rejected = _first_turn(pair.chosen), _first_turn(pair.rejected)
            if not chosen or not rejected or _canonical(chosen) == _canonical(rejected):
                diagnostics.append(
                    {
                        "reason": "no_distinct_first_assistant_turn",
                        "pair_id": pair.pair_id,
                    }
                )
                continue
            pair = pair.model_copy(
                update={
                    "chosen": chosen,
                    "rejected": rejected,
                    "provenance": {
                        **pair.provenance,
                        "completion_view": "first_turn",
                        "credit_assignment": "executed_rollout_outcome_for_initial_action",
                    },
                },
                deep=True,
            )
        portable, error = _materialize_pair_media(pair, output_dir=output_dir)
        if portable is None:
            diagnostics.append(
                {
                    "reason": "media_materialization_failed",
                    "detail": error,
                    "trajectory_ids": [
                        pair.chosen_trajectory_id,
                        pair.rejected_trajectory_id,
                    ],
                    "context_hashes": [pair.context_hash],
                    "task_ids": [pair.task_id],
                    "task_types": [pair.task_type],
                }
            )
            continue
        portable_pairs.append(portable)
    resolver = DecisionIdentities(output_dir)
    pairs = [
        pair.model_copy(
            update={
                "provenance": {
                    **pair.provenance,
                    "decision_prefix_sha256": resolver.prefix(pair),
                }
            }
        )
        for pair in portable_pairs
    ]
    identities = [resolver.keys(pair) for pair in pairs]
    if split_assignments is None:
        splits = _split_groups(
            pairs,
            identities=identities,
            validation_ratio=validation_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
    else:
        splits = {"train": [], "validation": [], "test": []}
        assignments = []
        for pair in pairs:
            assignment = split_assignments.get(pair.leakage_group)
            if assignment not in splits:
                raise ValueError(
                    f"pair is outside the frozen task partition: {pair.task_id}"
                )
            splits[assignment].append(pair)
            assignments.append(assignment)
        for component in connected_indices(identities):
            if len({assignments[index] for index in component}) > 1:
                task_ids = sorted({pairs[index].task_id for index in component})
                raise ValueError(
                    f"frozen task partition crosses decision identities: {task_ids}"
                )
    for split, split_pairs in splits.items():
        _write_jsonl(
            output_dir / f"{split}.jsonl",
            (pair.model_dump(mode="json") for pair in split_pairs),
        )
    _write_jsonl(
        output_dir / "all.jsonl",
        (pair.model_dump(mode="json") for pair in pairs),
    )
    _write_jsonl(output_dir / "rejected_pair_diagnostics.jsonl", diagnostics)

    reason_counts = Counter(item.get("reason", "unknown") for item in diagnostics)
    stage_counts = Counter(pair.stage for pair in pairs)
    role_counts = Counter(pair.agent_role for pair in pairs)
    task_type_counts = Counter(pair.task_type for pair in pairs)
    evidence_counts = Counter(pair.chosen_evidence.kind for pair in pairs)
    preference_basis_counts = Counter(
        str(pair.provenance.get("preference_basis") or "unknown") for pair in pairs
    )
    stats = {
        "schema_version": "sceneexpert.dpo_stats.v2",
        "generated_at": _utc_now(),
        "trajectory_count": len(trajectories),
        "raw_preference_pair_count": raw_preference_pair_count,
        "completion_view": completion_view,
        "require_direct_action": require_direct_action,
        "eligible_pair_count": len(pairs),
        "diagnostic_count": len(diagnostics),
        "diagnostic_reasons": dict(sorted(reason_counts.items())),
        "pairs_by_stage": dict(sorted(stage_counts.items())),
        "pairs_by_role": dict(sorted(role_counts.items())),
        "pairs_by_task_type": dict(sorted(task_type_counts.items())),
        "pairs_by_evidence": dict(sorted(evidence_counts.items())),
        "pairs_by_preference_basis": dict(sorted(preference_basis_counts.items())),
        "tool_pair_count": sum(bool(pair.tools) for pair in pairs),
        "multimodal_pair_count": sum(bool(pair.images) for pair in pairs),
        "split_counts": {split: len(rows) for split, rows in splits.items()},
        "research_roster_capacity": roster_capacity,
        "unique_leakage_groups": len(connected_indices(identities)),
        "quality_margin": {
            "minimum_required": min_quality_margin,
            "minimum_observed": min(
                (pair.quality_margin for pair in pairs), default=None
            ),
            "maximum_observed": max(
                (pair.quality_margin for pair in pairs), default=None
            ),
        },
        "serialized_chars": {
            "max_prompt": max(
                (len(_canonical(pair.prompt)) for pair in pairs), default=0
            ),
            "max_chosen": max(
                (len(_canonical(pair.chosen)) for pair in pairs), default=0
            ),
            "max_rejected": max(
                (len(_canonical(pair.rejected)) for pair in pairs), default=0
            ),
        },
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    validation = validate_dataset_dir(
        output_dir,
        expected_policy=preference_policy,
        frozen_split=split_assignments,
        frozen_roster=frozen_roster,
    )
    (output_dir / "validation.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": "sceneexpert.dpo_dataset_manifest.v2",
        "generated_at": _utc_now(),
        "source_paths": [str(path) for path in trajectory_sources],
        "seed": seed,
        "validation_ratio": validation_ratio,
        "test_ratio": test_ratio,
        "min_quality_margin": min_quality_margin,
        "preference_policy": preference_policy,
        "split_assignments": split_assignments,
        "research_roster": (
            frozen_roster.reference() if frozen_roster is not None else None
        ),
        "research_roster_capacity": roster_capacity,
        "completion_view": completion_view,
        "included_task_types": sorted(include_task_types or []),
        "pairing_policy": {
            "same_context_required": True,
            "same_tool_schema_required": True,
            "same_visual_input_required": True,
            "same_spatial_context_required": True,
            "authoritative_evidence_required": True,
            "critic_causal_evidence_required": True,
            "synthetic_rejected_responses_allowed": False,
            "relative_critic_ranking_allowed": True,
            "truncated_payloads_allowed": False,
            "one_best_worst_pair_per_context": True,
            "preference_order": (
                "execution_then_hard_then_relation_then_deterministic_then_visual"
            ),
        },
        "files": {
            "train": "train.jsonl",
            "validation": "validation.jsonl",
            "test": "test.jsonl",
            "all": "all.jsonl",
            "images": "images/",
            "diagnostics": "rejected_pair_diagnostics.jsonl",
            "statistics": "stats.json",
            "validation_report": "validation.json",
        },
        "stats": stats,
        "validation": validation,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    return manifest
