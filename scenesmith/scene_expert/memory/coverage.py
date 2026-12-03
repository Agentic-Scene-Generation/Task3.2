"""Decision-time obligations and deterministic selection over a small recall pool."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

from scenesmith.scene_expert.memory.adaptation import required_roles
from scenesmith.scene_expert.memory.placement import valid_episode
from scenesmith.scene_expert.memory.schemas import FailureCase, Skill, SuccessCase
from scenesmith.scene_expert.memory.skill_policy import _object_role
from scenesmith.scene_expert.schemas import SceneTaskSpec, StageRelationContext

CoverageMode = Literal["coverage_greedy", "coverage_exact"]
MAX_CANDIDATES = 8
MAX_RECORDS = 3
_PREDICATES = frozenset({"on_top_of", "near", "next_to"})


@dataclass(frozen=True)
class Obligation:
    constraint_id: str
    relation: str
    subject: str
    target: str
    subject_binding: str
    target_binding: str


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
            Obligation(key, relation, subject, target, subject_id, target_id)
        )
    return sorted(obligations, key=lambda item: item.constraint_id), omitted


def record_coverage(
    record: SuccessCase | FailureCase | Skill, obligations: list[Obligation]
) -> frozenset[str]:
    """Use exact source evidence with actionable guidance for the same directed pair."""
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
