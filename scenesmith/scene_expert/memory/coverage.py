"""Decision-time obligations and deterministic selection over a small recall pool."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

from scenesmith.scene_expert.memory.adaptation import required_roles
from scenesmith.scene_expert.memory.evidence import evidence_hash, selected_pair
from scenesmith.scene_expert.memory.placement import check_object_ids, valid_episode
from scenesmith.scene_expert.memory.placement_execution import execution_identity
from scenesmith.scene_expert.memory.placement_methods import methods_valid
from scenesmith.scene_expert.memory.placement_outcomes import (
    local_passes,
    success_scope,
)
from scenesmith.scene_expert.memory.placement_scope import (
    aliases,
    mentions,
    pair_scope_matches,
)
from scenesmith.scene_expert.memory.schemas import FailureCase, Skill, SuccessCase
from scenesmith.scene_expert.memory.skill_policy import _object_role
from scenesmith.scene_expert.memory.state import state_hash
from scenesmith.scene_expert.schemas import SceneTaskSpec, StageRelationContext

CoverageMode = Literal["coverage_greedy", "coverage_exact"]
PREVIOUS_COVERAGE_SCHEMA = "sceneexpert.decision_coverage.v2"
LAYOUT_COVERAGE_SCHEMA = "sceneexpert.decision_coverage.v3"
COVERAGE_SCHEMA = "sceneexpert.decision_coverage.v4"
MAX_CANDIDATES = 8
MAX_RECORDS = 3
_PREDICATES = frozenset({"on_top_of", "near", "next_to"})
_PLACEMENT = re.compile(
    r"^(?:place|move|put|set|slide|shift|translate|reposition)\s+", re.I
)
_RELATION_WORDS = {
    "near": re.compile(r"\b(?:near|next to|beside|close to|adjacent to)\b", re.I),
    "next_to": re.compile(r"\b(?:next to|beside|adjacent to)\b", re.I),
    "on_top_of": re.compile(r"\b(?:onto|on(?: top of)?)\b", re.I),
}
_AFFIRMATIVE_PLACEMENT = {
    relation: re.compile(
        _PLACEMENT.pattern + r"(?P<subject>[a-z0-9_ -]+?)\s+" + words.pattern
        + r"\s+(?P<anchor>[a-z0-9_ -]+)",
        re.I,
    )
    for relation, words in _RELATION_WORDS.items()
}
_POSITION_METRICS = {
    "pair_observation",
    "aabb_separation_m",
    "bbox_center_distance_m",
    "anchor_local_offset_m",
}


@dataclass(frozen=True)
class Obligation:
    constraint_id: str
    relation: str
    subject: str
    target: str
    subject_binding: str
    target_binding: str
    target_support_verified: bool = False
    subject_movable: bool = True
    target_movable: bool = True


@dataclass(frozen=True)
class CoverageCertificate:
    obligation_id: str
    predicate: str
    step_index: int
    step_sha256: str
    episode_id: str
    native_check_sha256: str
    source_subject_id: str
    source_anchor_id: str
    current_subject_id: str
    current_anchor_id: str
    metric: str
    action: str
    source_execution_sha256: str | None

    @property
    def execution_key(self) -> tuple[str, str, str | None]:
        return self.episode_id, self.native_check_sha256, self.source_execution_sha256


@dataclass(frozen=True)
class CoverCandidate:
    key: tuple[str, str]
    cost: int
    rank: int
    covers: frozenset[str]
    payload_key: str
    excludes: frozenset[tuple[str, str]] = frozenset()


def _category(row: dict[str, Any]) -> str:
    return _object_role(row.get("category") or row.get("name"))


def _plain_selector(row: object) -> str:
    if not isinstance(row, dict) or any(
        row.get(key)
        for key in (
            "role",
            "secondary_category",
            "secondary_count",
            "secondary_role",
            "cohort",
            "support_target",
            "capabilities",
        )
    ):
        return ""
    if row.get("count") is not None and (
        type(row["count"]) is not int or row["count"] != 1
    ):
        return ""
    return _object_role(row.get("category"))


def decision_obligations(
    task: SceneTaskSpec, context: StageRelationContext | None, state: dict[str, Any]
) -> tuple[list[Obligation], dict[str, str]]:
    """Project only exact, locally bindable explicit requirements into coverage."""
    if context is None:
        return [], {}
    constraints = context.hard_constraints
    ids = Counter(
        row.get("constraint_id")
        for row in constraints
        if isinstance(row.get("constraint_id"), str)
    )
    allowed = {_object_role(role) for role in required_roles(task, context.stage)}
    explicit = [
        row
        for row in constraints
        if row.get("source") == "explicit_prompt"
        and row.get("strength", "hard") == "hard"
    ]
    counts = {
        role
        for row in explicit
        if row.get("relation") == "required_count"
        and (role := _plain_selector(row.get("subjects"))) in allowed
        and (selector := row["subjects"]).get("quantifier") == "exactly"
        and selector.get("count") == 1
    }
    objects = state.get("objects") or []
    movable_ids = {
        obj["object_id"]
        for obj in objects
        if isinstance(obj.get("object_id"), str) and obj.get("immutable") is False
    }

    def bind(role: str, *, observed: bool, support: bool = False) -> str:
        if not role:
            return ""
        matches = [obj for obj in objects if _category(obj) == role]
        if len(matches) == 1:
            obj = matches[0]
            if support and not obj.get("support_surfaces"):
                return ""
            identifier = obj.get("object_id")
            return identifier if isinstance(identifier, str) else ""
        if not matches and not observed and role in counts:
            return f"create:{role}"
        return ""

    obligations = []
    omitted = {}
    bound_semantics: set[tuple[str, str, str]] = set()
    for row in sorted(explicit, key=lambda row: str(row.get("constraint_id") or "")):
        relation = row.get("relation")
        key = row.get("constraint_id")
        if not isinstance(key, str) or not key:
            continue
        if relation not in _PREDICATES:
            omitted[key] = "predicate_out_of_scope"
            continue
        if (
            ids[key] != 1
            or state.get("observation_error")
            or state.get("omitted_objects")
        ):
            omitted[key] = "ambiguous_constraint_or_incomplete_observation"
            continue
        subject = _plain_selector(row.get("subjects"))
        target = _plain_selector(row.get("targets"))
        support = relation == "on_top_of"
        subject_id = bind(subject, observed=False)
        target_id = bind(target, observed=support, support=support)
        if not subject_id or not target_id or subject_id == target_id:
            omitted[key] = "unbound_current_subject_or_anchor"
            continue
        if not support and target_id < subject_id:
            subject, target = target, subject
            subject_id, target_id = target_id, subject_id
        semantics = (relation, subject_id, target_id)
        if semantics in bound_semantics:
            omitted[key] = "duplicate_bound_obligation"
            continue
        bound_semantics.add(semantics)
        obligations.append(
            Obligation(
                key,
                relation,
                subject,
                target,
                subject_id,
                target_id,
                support,
                subject_id.startswith("create:") or subject_id in movable_ids,
                target_id.startswith("create:") or target_id in movable_ids,
            )
        )
    return sorted(obligations, key=lambda item: item.constraint_id), omitted


def legacy_record_coverage(
    record: SuccessCase | FailureCase | Skill, obligations: list[Obligation]
) -> frozenset[str]:
    """Reproduce the historical score for comparison on the same recall pool."""
    if isinstance(record, FailureCase):
        # A witnessed failure does not itself establish an applicable remedy.
        return frozenset()
    verified = {
        (
            row.relation_type,
            _object_role(row.subject_role),
            _object_role(row.target_role),
        )
        for row in record.spatial_relations
        if row.has_verified_geometry
    }
    experience = record.placement_experience
    if experience is not None:
        # Crediting a procedure requires that its own step references the
        # exact observation, rather than a passing episode elsewhere in the run.
        bound_episodes = {
            binding.episode_id
            for step in experience.method_steps
            if step.binding == "explicit" and step.relation_binding_version == 1
            for binding in step.relation_bindings
        }
        verified = {
            (
                check["constraint"]["relation"],
                _category(episode.subject),
                _category(episode.anchor),
            )
            for episode in experience.episodes
            if episode.episode_id in bound_episodes and valid_episode(episode)
            for check in episode.native_checks
            if check.get("status") == "verified_pass"
            and isinstance(check.get("constraint"), dict)
            and check["constraint"].get("relation") in _PREDICATES
            and _plain_selector(check["constraint"].get("subjects"))
            == _category(episode.subject)
            and _plain_selector(check["constraint"].get("targets"))
            == _category(episode.anchor)
        }
    return frozenset(
        item.constraint_id
        for item in obligations
        if (item.relation, item.subject, item.target) in verified
        or (
            item.relation in {"near", "next_to"}
            and (item.relation, item.target, item.subject) in verified
        )
    )


def _previous_placement_direction(instruction: str, relation: str, episode: Any) -> bool | None:
    """Reproduce v2 for same-pool audit only."""
    text = instruction.strip().lower().removesuffix(".")
    action = _PLACEMENT.match(text)
    boundaries = list(_RELATION_WORDS[relation].finditer(text))
    if (
        action is None
        or len(boundaries) != 1
        or re.search(r"[;.!?\n]|\b(?:not|never|avoid|without|then|or|but)\b", text)
        or not pair_scope_matches(text, episode)
    ):
        return None
    match = boundaries[0]
    moved = text[action.end() : match.start()]
    anchor = text[match.end() :]
    left, right = aliases(episode.subject), aliases(episode.anchor)
    if (
        mentions(moved, left)
        and mentions(anchor, right)
        and not mentions(moved, right)
        and not mentions(anchor, left)
    ):
        return True
    if (
        relation != "on_top_of"
        and mentions(moved, right)
        and mentions(anchor, left)
        and not mentions(moved, left)
        and not mentions(anchor, right)
    ):
        return False
    return None


def _placement_direction(instruction: str, relation: str, episode: Any) -> bool | None:
    """Certify only an affirmative imperative with two exact object phrases."""
    text = instruction.strip().lower().removesuffix(".")
    action = _AFFIRMATIVE_PLACEMENT[relation].fullmatch(text)
    if action is None or not pair_scope_matches(text, episode):
        return None

    def noun(value: str) -> str:
        return re.sub(r"^(?:the|an?)\s+", "", value.strip()).replace("_", " ").replace("-", " ")

    def endpoints(obj: dict) -> set[str]:
        # Use the bound category or its exact instance. Free-form names can
        # themselves contain spatial modifiers, polarity or another object.
        return {noun(value) for value in (_category(obj), str(obj.get("object_id") or "")) if value}

    moved, anchor = noun(action["subject"]), noun(action["anchor"])
    left, right = endpoints(episode.subject), endpoints(episode.anchor)
    if moved in left - right and anchor in right - left:
        return True
    if relation != "on_top_of" and moved in right - left and anchor in left - right:
        return False
    return None


def coverage_certificates(
    record: SuccessCase | FailureCase | Skill,
    obligations: list[Obligation],
    *,
    previous: bool = False,
    layout_only: bool = False,
    layouts: set[tuple[str, str]] | None = None,
) -> list[CoverageCertificate]:
    """Bind a source mutation, selected native check and compatible current pair."""
    if isinstance(record, FailureCase) or not obligations:
        return []
    experience = record.placement_experience
    if experience is None or not methods_valid(experience):
        return []
    episodes = {episode.episode_id: episode for episode in experience.episodes}
    direction = _previous_placement_direction if previous else _placement_direction
    require_execution = not (previous or layout_only)
    certificates = set()
    for index, step in enumerate(experience.method_steps):
        if step.binding != "explicit" or step.relation_binding_version != 1:
            continue
        for binding in step.relation_bindings:
            if binding.metric not in _POSITION_METRICS:
                continue
            episode = episodes[binding.episode_id]
            if success_scope(episode, experience.episodes, historical=previous) is None:
                continue
            execution = episode.source_execution
            execution_sha256 = (
                execution_identity(episode) if require_execution else None
            )
            if require_execution and execution_sha256 is None:
                continue
            subject, target = _category(episode.subject), _category(episode.anchor)
            if subject == target:
                continue
            for row in local_passes(episode, historical=previous):
                if (
                    layouts is not None
                    and (episode.episode_id, state_hash(row)) not in layouts
                ):
                    continue
                constraint = row["constraint"]
                relation = constraint["relation"]
                if (
                    relation not in _PREDICATES
                    or constraint.get("source") != "explicit_prompt"
                    or _plain_selector(constraint.get("subjects")) != subject
                    or _plain_selector(constraint.get("targets")) != target
                ):
                    continue
                primary, _ = check_object_ids(row["check"].get("observations") or {})
                if primary != binding.subject_id:
                    continue
                moves_subject = direction(step.instruction, relation, episode)
                if moves_subject is None:
                    continue
                source_moved, source_anchor = binding.subject_id, binding.anchor_id
                if not moves_subject:
                    source_moved, source_anchor = source_anchor, source_moved
                if require_execution:
                    check = row["check"]
                    if (
                        relation not in {"near", "next_to"}
                        or selected_pair(check)
                        != (binding.subject_id, binding.anchor_id)
                        or check.get("constraint_hash") != evidence_hash(constraint)
                        or check.get("observations", {}).get("evaluation_source")
                        != "rule_functional_dependency"
                        or not check.get("result_hash")
                        or (execution.moved_object_id, execution.anchor_object_id)
                        != (source_moved, source_anchor)
                        or execution.operation == "create"
                        and not re.match(
                            r"^(?:place|put|set)\s+", step.instruction.strip(), re.I
                        )
                    ):
                        continue
                for item in obligations:
                    if item.relation != relation:
                        continue
                    same_order = (item.subject, item.target) == (subject, target)
                    if relation == "on_top_of":
                        if (
                            not same_order
                            or not item.target_support_verified
                            or item.target_binding.startswith("create:")
                        ):
                            continue
                    elif not same_order and (item.target, item.subject) != (
                        subject,
                        target,
                    ):
                        continue
                    moved, anchor = item.subject_binding, item.target_binding
                    movable = item.subject_movable
                    if same_order != moves_subject:
                        moved, anchor = anchor, moved
                        movable = item.target_movable
                    if anchor.startswith("create:"):
                        continue
                    if require_execution and (
                        not movable
                        or moved.startswith("create:")
                        != (execution.operation == "create")
                    ):
                        continue
                    certificates.add(
                        CoverageCertificate(
                            item.constraint_id,
                            relation,
                            index,
                            state_hash(step.instruction),
                            episode.episode_id,
                            state_hash(row),
                            source_moved,
                            source_anchor,
                            moved,
                            anchor,
                            binding.metric,
                            (
                                execution.operation
                                if require_execution
                                else "layout_suggestion"
                            ),
                            execution_sha256,
                        )
                    )
    return sorted(
        certificates,
        key=lambda cert: (
            cert.obligation_id,
            cert.step_index,
            cert.episode_id,
            cert.native_check_sha256,
            cert.metric,
        ),
    )


def record_coverage(
    record: SuccessCase | FailureCase | Skill, obligations: list[Obligation]
) -> frozenset[str]:
    """Count each obligation with at least one applicable placement certificate."""
    return frozenset(
        cert.obligation_id for cert in coverage_certificates(record, obligations)
    )


def choose_cover(
    candidates: list[CoverCandidate],
    weights: dict[str, int],
    *,
    mode: CoverageMode,
    limits: dict[str, int],
    max_records: int,
    max_chars: int,
) -> tuple[tuple[CoverCandidate, ...], int]:
    """Compare two optimizers on exactly the same downwards-closed family."""
    if mode not in ("coverage_greedy", "coverage_exact"):
        raise ValueError(f"unknown coverage mode: {mode!r}")
    if not 0 <= max_records <= MAX_RECORDS or len(candidates) > MAX_CANDIDATES:
        raise ValueError(
            "coverage bounds require at most eight candidates and three records"
        )
    if any(type(weight) is not int or weight <= 0 for weight in weights.values()):
        raise ValueError("coverage weights must be positive integers")
    keys = {candidate.key for candidate in candidates}
    if len(keys) != len(candidates) or any(
        not candidate.covers <= weights.keys()
        or candidate.cost <= 0
        or candidate.key[0] not in limits
        or not candidate.excludes <= keys - {candidate.key}
        for candidate in candidates
    ):
        raise ValueError("invalid coverage candidate inventory")
    candidates = sorted(
        candidates, key=lambda candidate: (candidate.rank, candidate.key)
    )

    def value(pick: tuple[CoverCandidate, ...]) -> int:
        covered = set().union(*(record.covers for record in pick))
        return sum(weights[key] for key in covered)

    def feasible(pick: tuple[CoverCandidate, ...]) -> bool:
        return feasible_cover(
            pick, limits=limits, max_records=max_records, max_chars=max_chars
        )

    chosen: tuple[CoverCandidate, ...] = ()
    if mode == "coverage_exact":
        chosen = min(
            (
                pick
                for count in range(max_records + 1)
                for pick in combinations(candidates, count)
                if feasible(pick)
            ),
            key=lambda pick: (
                -value(pick),
                sum(item.cost for item in pick),
                tuple((item.rank, item.key) for item in pick),
            ),
            default=(),
        )
    else:
        while len(chosen) < max_records:
            options = [
                item
                for item in candidates
                if item not in chosen
                and feasible((*chosen, item))
                and value((*chosen, item)) > value(chosen)
            ]
            if not options:
                break
            item = min(
                options,
                key=lambda row: (-value((*chosen, row)), row.cost, row.rank, row.key),
            )
            chosen = (*chosen, item)
    return chosen, value(chosen)


def feasible_cover(
    pick: tuple[CoverCandidate, ...],
    *,
    limits: dict[str, int],
    max_records: int,
    max_chars: int,
) -> bool:
    """Apply the same resource and compatibility limits to any selector."""
    counts = Counter(candidate.key[0] for candidate in pick)
    keys = {candidate.key for candidate in pick}
    return (
        len(pick) <= max_records
        and sum(item.cost for item in pick) <= max_chars
        and len({item.payload_key for item in pick}) == len(pick)
        and not any(item.excludes & keys for item in pick)
        and all(count <= limits[kind] for kind, count in counts.items())
    )
