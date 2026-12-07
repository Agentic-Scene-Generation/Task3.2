"""Read native Pareto labels from their case-local execution originals."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scenesmith.scene_expert.slow_memory.pareto import (
    OBLIGATION_AUDIT_SCHEMA,
    native_pareto_reason,
    obligation_audit,
)
from scenesmith.scene_expert.slow_memory.relative import report_profile
from scenesmith.scene_expert.slow_memory.schemas import TrajectoryRecord


@dataclass(frozen=True)
class NativeCandidate:
    """Recomputed evidence for exactly one slot of a verified decision group."""

    record: TrajectoryRecord
    group: Path
    original_prompt: str | None
    receipt: dict[str, Any]


@dataclass
class NativeOriginals:
    """Reuse the native pair validator across candidates of one export or check."""

    _groups: dict[Path, tuple[set[Path], list[str]]] = field(default_factory=dict)

    def candidate(
        self,
        source: Path | None,
        trajectory_id: str,
        expected: TrajectoryRecord | None = None,
    ) -> tuple[NativeCandidate | None, str]:
        from scenesmith.scene_expert.slow_memory.dpo import load_trajectories
        from scenesmith.scene_expert.slow_memory.paired import (
            digest,
            validate_pair_inputs,
        )
        from scenesmith.scene_expert.slow_memory.trajectory import verify_native_capture

        if source is None:
            return None, "pareto_native_pair_originals_missing"
        source = source.resolve()
        slot = source.parent.parent
        group = slot.parent
        if (
            source.name != "trajectories.jsonl"
            or source.parent.name != "slow_memory"
            or slot.name not in {"A", "B", "C", "D"}
            or not group.name.startswith("group_")
        ):
            if expected is not None and expected.evidence.report_ref:
                report_path = (source.parent / expected.evidence.report_ref).resolve()
                if report_path.parent == source.parent and report_path.is_file():
                    try:
                        _, reason = obligation_audit(
                            json.loads(report_path.read_bytes())
                        )
                    except (OSError, ValueError, TypeError, KeyError, AttributeError):
                        reason = "pareto_native_report_invalid"
                    if reason:
                        return None, reason
            if (
                expected is not None
                and expected.evidence.details.get("native_obligation_audit_schema")
                != OBLIGATION_AUDIT_SCHEMA
            ):
                return None, "pareto_native_obligation_reaudit_required"
            return None, "pareto_native_pair_originals_missing"

        files = {
            "trajectory": source,
            "report": slot / "report.json",
            "snapshot": group / "snapshot.json",
            "status": group / "status.json",
            "candidate_result": slot / "result.json",
            "scoring_proof": slot / "evaluation_proof.json",
            "physics": slot / "physics.json",
            "raw_state": slot / "raw_state.json",
            "first_request": slot / "first_request.json",
            "candidate_payload": slot / "candidate_payload.json",
        }
        try:
            if any(not path.resolve().is_relative_to(group) for path in files.values()):
                return None, "pareto_native_originals_escape_group"
            if not files["candidate_payload"].is_file():
                return None, "pareto_native_candidate_payload_missing"
            content = {name: path.read_bytes() for name, path in files.items()}
            rows, errors = load_trajectories([source])
            if (
                errors
                or len(rows) != 1
                or rows[0].trajectory_id != trajectory_id
                or expected is not None
                and rows[0] != expected
            ):
                return None, "pareto_native_trajectory_identity_mismatch"
            record = rows[0]
            report_ref = Path(record.evidence.report_ref)
            if (slot / report_ref).resolve() != files["report"].resolve():
                return None, "pareto_native_report_identity_mismatch"
            report = json.loads(content["report"])
            from scenesmith.scene_expert.research_endpoint import preference_blocker

            blocked = preference_blocker(report)
            if blocked:
                return None, blocked
            obligations, reason = obligation_audit(report)
            if reason:
                return None, reason
            result = json.loads(content["candidate_result"])
            proof = json.loads(content["scoring_proof"])
            payload_sha = hashlib.sha256(content["candidate_payload"]).hexdigest()
            if (
                "candidate_payload_sha256" in result
                and result["candidate_payload_sha256"] != payload_sha
            ):
                return None, "pareto_native_candidate_payload_digest_changed"
            reason = verify_native_capture(
                json.loads(content["first_request"]),
                json.loads(content["candidate_payload"]),
                record,
            )
            if reason:
                return None, reason
            if (
                result.get("trajectory_sha256")
                != hashlib.sha256(content["trajectory"]).hexdigest()
                or proof.get("report_sha256") != digest(report)
                or proof.get("physics_sha256") != digest(json.loads(content["physics"]))
                or proof.get("raw_state_sha256")
                != digest(json.loads(content["raw_state"]))
            ):
                return None, "pareto_native_scoring_or_trajectory_binding_changed"

            if group not in self._groups:
                accepted, _, failures = validate_pair_inputs(
                    group.parent, group_names=frozenset({group.name})
                )
                self._groups[group] = {path.resolve() for path in accepted}, failures
            accepted, failures = self._groups[group]
            if source not in accepted:
                detail = failures[0] if failures else "candidate not retained"
                return None, f"pareto_native_pair_validation_failed: {detail}"
            if any(path.read_bytes() != content[name] for name, path in files.items()):
                return None, "pareto_native_originals_changed_during_read"
            evidence = record.evidence.model_copy(
                update={
                    "details": {
                        **record.evidence.details,
                        "native_obligation_audit_schema": OBLIGATION_AUDIT_SCHEMA,
                        "native_obligation_outcomes": obligations,
                        "native_obligation_abstention": "",
                        "relative_profile": report_profile(report),
                    }
                }
            )
            receipt = {
                "trajectory_path": str(source),
                "slot": slot.name,
                "sha256": {
                    name: hashlib.sha256(data).hexdigest()
                    for name, data in content.items()
                },
            }
            snapshot = json.loads(content["snapshot"])
            attributes = snapshot.get("scene_attributes") or {}
            original_prompt = attributes.get("scene_expert_original_description") or (
                snapshot.get("state") or {}
            ).get("text_description")
            return NativeCandidate(
                record.model_copy(update={"evidence": evidence}),
                group,
                original_prompt,
                receipt,
            ), ""
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
            return None, f"pareto_native_originals_unavailable: {error}"


def verified_native_order(chosen: NativeCandidate, rejected: NativeCandidate) -> str:
    """Preserve the observed direction only for two slots of the same decision."""
    if (
        chosen.group != rejected.group
        or chosen.receipt["slot"] == rejected.receipt["slot"]
        or chosen.receipt["sha256"]["snapshot"]
        != rejected.receipt["sha256"]["snapshot"]
        or chosen.receipt["sha256"]["first_request"]
        != rejected.receipt["sha256"]["first_request"]
    ):
        return "pareto_native_pair_identity_mismatch"
    return native_pareto_reason(chosen.record, rejected.record)
