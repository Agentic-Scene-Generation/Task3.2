"""Code-level safety guardrails for furniture refinement loops.

The controller keeps repeated tool use bounded, tracks the best hard-valid
checkpoint, and decides whether a new critique candidate should be accepted or
rolled back. Bedroom layout checks are deliberately deterministic: prompt-only
advice was not enough to stop common failure modes such as nightstands embedded
in the bed footprint or wardrobes blocking openings.
"""

from __future__ import annotations

import copy
import logging
import re

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scenesmith.agent_utils.furniture_layout_planning import (
    evaluate_bedroom_layout_plausibility,
    is_bedroom_scene,
)
from scenesmith.agent_utils.scoring import CritiqueWithScores

console_logger = logging.getLogger(__name__)


DEFAULT_SCORE_WEIGHTS = {
    "prompt_following": 0.25,
    "functionality": 0.20,
    "layout_plausibility": 0.20,
    "layout": 0.15,
    "realism": 0.10,
    "reachability": 0.05,
    "holistic_completeness": 0.05,
}

DEFAULT_ALIASES = {
    "twin_bed": ["twin bed", "single bed"],
    "bed": ["bed", "beds"],
    "nightstand": [
        "nightstand", "nightstands", "bedside table", "bedside tables",
        "night table", "night tables",
    ],
    "wardrobe": ["wardrobe", "wardrobes", "closet", "closets"],
    "dresser": ["dresser", "dressers", "chest of drawers"],
    "office_chair": [
        "office chair",
        "office chairs",
        "desk chair",
        "desk chairs",
        "task chair",
        "task chairs",
        "swivel chair",
        "swivel chairs",
    ],
    "guest_chair": [
        "guest chair",
        "guest chairs",
        "visitor chair",
        "visitor chairs",
        "guest armchair",
        "guest armchairs",
        "visitor armchair",
        "visitor armchairs",
    ],
    "student_desk": ["student desk", "student desks"],
    "teacher_desk": [
        "teacher desk",
        "teacher desks",
        "teacher's desk",
        "teachers desk",
        "teachers' desk",
        "instructor desk",
        "instructor desks",
        "instructor's desk",
    ],
    "dining_chair": ["dining chair", "dining chairs"],
    "student_chair": ["student chair", "student chairs"],
    "sofa_chair": ["sofa chair", "sofa chairs"],
    "armchair": ["armchair", "armchairs", "arm chair", "arm chairs"],
    "desk": ["desk", "desks"],
    "chair": ["chair", "chairs"],
    "sofa": ["sofa", "sofas", "couch", "couches"],
    "side_table": [
        "side table", "side tables", "end table", "end tables", "accent table", "accent tables",
    ],
    "console_table": ["console table", "console tables"],
    "coffee_table": ["coffee table", "coffee tables"],
    "dining_table": ["dining table", "dining tables"],
    "conference_table": [
        "conference table",
        "conference tables",
        "meeting table",
        "meeting tables",
        "boardroom table",
        "boardroom tables",
    ],
    "dressing_table": [
        "dressing table",
        "dressing tables",
        "vanity table",
        "vanity tables",
        "makeup table",
        "makeup tables",
    ],
    "table": ["table", "tables"],
    "storage_cabinet": [
        "storage cabinet",
        "storage cabinets",
        "storage cupboard",
        "storage cupboards",
    ],
    "cabinet": ["cabinet", "cabinets"],
    "bookshelf": ["bookshelf", "bookshelves", "bookcase", "bookcases"],
    "plant": ["plant", "plants", "potted plant", "potted plants"],
    "rug": ["rug", "rugs", "area rug", "area rugs"],
    "floor_lamp": ["floor lamp", "floor lamps", "floorlamp", "floorlamps"],
    "floor_speaker": [
        "floor speaker",
        "floor speakers",
        "floor-standing speaker",
        "floor-standing speakers",
        "speaker tower",
        "speaker towers",
    ],
    "speaker": ["speaker", "speakers", "loudspeaker", "loudspeakers"],
    "tv_stand": [
        "tv stand",
        "tv stands",
        "tvstand",
        "tvstands",
        "tv console",
        "media console",
    ],
    "television": [
        "television",
        "televisions",
        "tv",
        "tvs",
        "flat-screen television",
        "flat-screen tv",
    ],
    "sideboard": ["sideboard", "sideboards"],
    "buffet": ["buffet", "buffets", "buffet cabinet", "buffet cabinets"],
    "water_dispenser": [
        "water dispenser",
        "water dispensers",
        "water cooler",
        "water coolers",
        "drinking water dispenser",
        "drinking water dispensers",
    ],
}

# Keep specific categories for asset selection and repair, while allowing a
# concrete subtype to satisfy an explicitly broader inventory requirement.
FURNITURE_CATEGORY_PARENTS: dict[str, frozenset[str]] = {
    "twin_bed": frozenset({"bed"}),
    "student_desk": frozenset({"desk"}),
    "teacher_desk": frozenset({"desk"}),
    "office_chair": frozenset({"chair"}),
    "guest_chair": frozenset({"chair"}),
    "dining_chair": frozenset({"chair"}),
    "student_chair": frozenset({"chair"}),
    "sofa_chair": frozenset({"chair"}),
    "armchair": frozenset({"chair"}),
    "dining_table": frozenset({"table"}),
    "conference_table": frozenset({"table"}),
    "floor_speaker": frozenset({"speaker"}),
}

# Compound labels can contain another valid category token without being that
# second physical object.  Remove the component requirement only when no
# independent mention remains after masking every compound occurrence.
FURNITURE_CATEGORY_COMPONENT_SHADOWS: dict[str, frozenset[str]] = {
    "sofa_chair": frozenset({"sofa", "chair"}),
}

# Retrieval uses ``cabinet`` as the stable semantic name for the freestanding
# storage-cabinet assets selected for an explicit ``storage cabinet`` prompt.
# Treat only this pair as interchangeable for inventory counting.  Other
# cabinet variants keep their own semantics and must not satisfy the request.
_RETRIEVED_ASSET_CATEGORY_COMPATIBILITIES: dict[str, frozenset[str]] = {
    "cabinet": frozenset({"storage_cabinet"}),
    "storage_cabinet": frozenset({"cabinet"}),
}

_NON_STORAGE_CABINET_PATTERN = re.compile(
    r"\b(?:file|filing|wall|mounted)\s+cabinet\b", re.IGNORECASE
)


def _is_explicit_non_storage_cabinet(text: object) -> bool:
    """Keep named filing/wall cabinet variants out of storage-cabinet fallback."""
    normalized = str(text or "").lower().replace("_", " ")
    return _NON_STORAGE_CABINET_PATTERN.search(normalized) is not None


_AUXILIARY_TABLE = re.compile(
    r"\b(?:(?:side|end|accent|coffee|bedside|night|console|dressing|vanity|makeup)"
    r"\s+tables?|nightstands?)\b"
)
_STORAGE_ROLE = re.compile(r"\b(buffet|sideboard)s?\b")


def auxiliary_table_category(text: str) -> str:
    """Recognize specialized tables before taxonomy reduction loses the modifier."""
    match = _AUXILIARY_TABLE.search(re.sub(r"[_-]+", " ", text.lower()))
    if not match:
        return ""
    head = match[0].split()[0]
    if head in {"night", "bedside", "nightstand", "nightstands"}:
        return "nightstand"
    if head in {"end", "accent"}:
        return "side_table"
    if head in {"vanity", "makeup"}:
        return "dressing_table"
    return f"{head}_table"


def standalone_table_text(prompt: str) -> str:
    """Mask typed tables before counting independent generic table mentions."""
    text = re.sub(r"[_-]+", " ", prompt.lower())
    text = re.sub(r"\btable\s+(?:settings?|lamps?)\b", ",", text)
    masked = _AUXILIARY_TABLE.sub(
        lambda match: "," if "table" in match[0] else match[0], text
    )
    masked = re.sub(r"\b(?:dining|conference|meeting|boardroom)\s+tables?\b", ",", masked)
    if masked != text:
        # A definite reference to a typed table does not introduce a second one.
        masked = re.sub(
            r"\b(?:the|this|that|these|those|its|their)\s+"
            r"(?:(?!(?:a|an|one|and|on|to)\b)[a-z]+\s+){0,2}?tables?\b",
            ",",
            masked,
        )
    return masked


def dining_storage_role(text: str) -> str:
    """Keep the requested role separate from the shared retrieval category."""
    match = _STORAGE_ROLE.search(text.lower().replace("_", " "))
    return match.group(1) if match else ""


def has_distinct_dining_storage(prompt: str) -> bool:
    """Distinguish independent cabinets from alternative names for one cabinet."""
    text = prompt.lower().replace("_", " ")
    mentions = [
        m
        for m in _STORAGE_ROLE.finditer(text)
        if not _is_negated_inventory_mention(text, m.start())
    ]
    for first, second in zip(mentions, mentions[1:]):
        if first[1] == second[1]:
            continue
        between = text[first.end():second.start()]
        if re.search(r"\b(?:or|aka|called|known as|also named)\b", between):
            continue
        if re.search(r"[.,;!?]|\b(?:and|plus|beside|next to|another|a|one)\b", between):
            return True
    return False


def _remove_redundant_generic_furniture_requirements(
    requirements: set[str] | dict[str, int], prompt: str
) -> None:
    """Drop a broad role only when typed members fully explain its mention."""
    if "table" in requirements:
        count = _infer_prompt_category_count(standalone_table_text(prompt), "table")
        if isinstance(requirements, dict):
            if count:
                requirements["table"] = count
            else:
                requirements.pop("table")
        elif not count:
            requirements.discard("table")
    if "buffet" in requirements and not has_distinct_dining_storage(prompt):
        # A single buffet uses the existing sideboard retrieval and repair spec.
        if isinstance(requirements, dict):
            requirements["sideboard"] = max(
                requirements.get("sideboard", 0), requirements.pop("buffet")
            )
        else:
            requirements.discard("buffet")
            requirements.add("sideboard")

    for compound, shadowed_categories in FURNITURE_CATEGORY_COMPONENT_SHADOWS.items():
        if compound not in requirements:
            continue
        for category in shadowed_categories:
            if category not in requirements:
                continue
            standalone_text = _prompt_without_masked_categories(prompt, {compound})
            standalone_count = _infer_prompt_category_count(standalone_text, category)
            if standalone_count > 0:
                if isinstance(requirements, dict):
                    requirements[category] = standalone_count
                continue
            if isinstance(requirements, dict):
                requirements.pop(category, None)
            else:
                requirements.discard(category)


def _prompt_mentions_standalone_category(
    prompt: str,
    *,
    category: str,
    masked_categories: set[str],
) -> bool:
    """Return whether a category remains after longer compound spans are removed."""
    remainder = _prompt_without_masked_categories(prompt, masked_categories)
    return any(
        _contains_alias(remainder, alias, category=category)
        for alias in [category.replace("_", " "), *DEFAULT_ALIASES.get(category, [])]
    )


def _prompt_without_masked_categories(prompt: str, masked_categories: set[str]) -> str:
    """Remove complete compound-category spans from prompt text."""
    remainder = str(prompt or "").lower().replace("_", " ")
    for masked in masked_categories:
        aliases = [masked.replace("_", " "), *DEFAULT_ALIASES.get(masked, [])]
        for alias in sorted(set(aliases), key=len, reverse=True):
            alias_pattern = re.escape(alias.lower()).replace(r"\ ", r"\s+")
            remainder = re.sub(
                rf"(?<![a-z0-9]){alias_pattern}(?![a-z0-9])", " ", remainder
            )
    return remainder


NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "couple": 2,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


def _infer_prompt_category_count(prompt: str, canonical: str) -> int:
    """Infer one category count from text whose longer compound spans are masked."""
    text = str(prompt or "").lower().replace("_", " ")
    number_pattern = "|".join([r"\d+", *NUMBER_WORDS.keys()])
    best_count = 0
    for alias in DEFAULT_ALIASES.get(canonical, [canonical.replace("_", " ")]):
        escaped_alias = re.escape(alias.lower())
        pattern = (
            rf"(^|[^a-z0-9])(?:(?P<count>{number_pattern})\s+)?"
            rf"(?:(?!(?:{number_pattern})\b)\w+\s+){{0,3}}{escaped_alias}"
            rf"([^a-z0-9]|$)"
        )
        for match in re.finditer(pattern, text):
            count_text = match.groupdict().get("count")
            count = 1
            if count_text:
                count = (
                    int(count_text)
                    if count_text.isdigit()
                    else NUMBER_WORDS.get(count_text, 1)
                )
            best_count = max(best_count, count)
    return best_count


DISTINCT_FURNITURE_ROLES = (
    "student",
    "teacher",
    "guest",
    "visitor",
    "office",
    "dining",
)


@dataclass
class SafetyEvaluation:
    """Hard-validity and weighted score for one critique candidate."""

    weighted_score: float
    hard_valid: bool
    hard_reasons: list[str] = field(default_factory=list)
    soft_reasons: list[str] = field(default_factory=list)


@dataclass
class HardStateEvaluation:
    """Deterministic hard-check result independent of critic scoring."""

    hard_valid: bool
    hard_reasons: list[str] = field(default_factory=list)
    soft_reasons: list[str] = field(default_factory=list)
    weighted_score_penalty: float = 0.0
    plausibility_report: dict[str, Any] | None = None
    typed_failures: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CandidateDecision:
    """Decision after evaluating a newly critiqued scene state."""

    accepted: bool
    rollback_to_best: bool
    should_finish: bool
    message: str
    evaluation: SafetyEvaluation


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    try:
        if hasattr(cfg, "get"):
            return cfg.get(key, default)
    except Exception:
        pass
    return getattr(cfg, key, default)


def _plain_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    try:
        return {str(k): v for k, v in value.items()}
    except Exception:
        return dict(value)


def _normalize_score_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def _contains_alias(
    text: str,
    alias: str,
    *,
    category: str | None = None,
) -> bool:
    normalized = text.lower().replace("_", " ")
    escaped = re.escape(alias.lower())
    for match in re.finditer(rf"(^|[^a-z0-9]){escaped}([^a-z0-9]|$)", normalized):
        if category == "table" and _is_non_furniture_table_reference(
            normalized, match.end() - 1
        ):
            continue
        if category == "television" and _is_non_standalone_television_mention(
            normalized, match, alias
        ):
            continue
        return True
    return False


def _is_negated_inventory_mention(text: str, start: int) -> bool:
    """Return whether an inventory alias is directly negated in its clause."""
    prefix = text[:start]
    if start < len(text) and not text[start].isalnum():
        prefix += text[start]
    clause = re.split(r"[.!?;]", prefix)[-1]
    # "not only a TV ..." introduces a positive item, and must not be
    # mistaken for the standalone negator "not".
    if re.search(
        r"\bnot\s+only\s+(?:(?:a|an|any|one|the)\s+)?" r"(?:[a-z0-9-]+\s+){0,3}$",
        clause,
    ):
        return False

    # Evaluate the words between the last negator and the alias.  A
    # ``and``/``but`` end a negated inventory phrase (for example, "no sofa
    # and a TV"). ``or`` continues it: "no TV or television" negates both
    # aliases and must not reintroduce television through its second mention.
    for negation in reversed(
        list(re.finditer(r"\b(?:no|without|neither|not)\b", clause))
    ):
        suffix = clause[negation.end() :]
        if re.search(r"\b(?:and|but)\b", suffix):
            continue
        if re.fullmatch(
            r"\s+(?:(?:a|an|any|one|the)\s+)?(?:[a-z0-9-]+\s+){0,3}",
            suffix,
        ):
            return True

    for directive in reversed(
        list(
            re.finditer(
                r"\b(?:do not|does not|don't|doesn't)\s+"
                r"(?:include|contain|have|feature|show)\b",
                clause,
            )
        )
    ):
        suffix = clause[directive.end() :]
        if re.search(r"\b(?:and|but)\b", suffix):
            continue
        if re.fullmatch(
            r"\s+(?:(?:a|an|any|one|the)\s+)?(?:[a-z0-9-]+\s+){0,3}",
            suffix,
        ):
            return True
    return False


def _is_non_standalone_television_mention(
    text: str, match: re.Match[str], alias: str
) -> bool:
    """Exclude TV/television when it names a stand or console, not a display."""
    alias_text = alias.lower().replace("_", " ")
    matched_text = text[match.start() : match.end()]
    alias_offset = matched_text.lower().rfind(alias_text)
    if alias_offset < 0:
        return False
    alias_start = match.start() + alias_offset
    alias_end = alias_start + len(alias_text)
    if _is_negated_inventory_mention(text, alias_start):
        return True
    return re.match(r"\s+(?:stand|console)\b", text[alias_end:]) is not None


def infer_furniture_category(text: str) -> str | None:
    """Return the most specific configured category found in object text."""
    matches: list[tuple[int, int, str]] = []
    for canonical, aliases in DEFAULT_ALIASES.items():
        for alias in [canonical.replace("_", " "), *aliases]:
            if _contains_alias(text, alias, category=canonical):
                normalized = alias.lower().replace("_", " ")
                matches.append((len(normalized.split()), len(normalized), canonical))
    category = max(matches)[2] if matches else None
    # The intent contract counts both roles in the sideboard family. Keep
    # repair counts in the same units so a two-cabinet contract cannot become three.
    return "sideboard" if category == "buffet" else category


def furniture_category_matches(text: str, required_category: str) -> bool:
    """Return whether object text satisfies a canonical inventory category."""
    required_category = str(required_category).lower()
    if required_category == "buffet":
        return dining_storage_role(text) == "buffet"
    if required_category == "storage_cabinet" and _is_explicit_non_storage_cabinet(
        text
    ):
        return False
    object_category = infer_furniture_category(text)
    if object_category is not None:
        return furniture_category_satisfies(object_category, required_category)
    if required_category not in DEFAULT_ALIASES:
        return _contains_alias(
            text, required_category.replace("_", " "), category=required_category
        )
    return False


def furniture_category_satisfies(
    object_category: str | None, required_category: str | None
) -> bool:
    """Return whether a category fulfills itself or any transitive parent role."""
    observed = str(object_category or "").lower()
    required = str(required_category or "").lower()
    if not observed or not required:
        return False
    if required in _RETRIEVED_ASSET_CATEGORY_COMPATIBILITIES.get(observed, ()):
        return True
    pending = [observed]
    visited: set[str] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        if current == required:
            return True
        visited.add(current)
        pending.extend(FURNITURE_CATEGORY_PARENTS.get(current, ()))
    return False


def infer_furniture_object_category(
    object_id: object,
    name: object,
    description: object,
) -> str | None:
    """Classify structured identity before free-form asset description.

    Asset descriptions often mention related furniture parts, such as a sideboard
    with ``cabinet doors``.  The explicit object ID/name is the stronger signal and
    must not be overwritten by an incidental alias in the description.
    """
    identity_category = infer_furniture_category(f"{object_id} {name}")
    if identity_category is not None:
        return identity_category
    return infer_furniture_category(str(description or ""))


def furniture_object_category_matches(
    object_id: object,
    name: object,
    description: object,
    required_category: str,
) -> bool:
    """Return whether a structured scene object satisfies an inventory category."""
    normalized_required = str(required_category).lower().replace("_", " ")
    identity_text = f"{object_id} {name}"
    if normalized_required == "buffet":
        return (
            dining_storage_role(identity_text)
            or dining_storage_role(str(description or ""))
        ) == "buffet"
    if str(
        required_category
    ).lower() == "storage_cabinet" and _is_explicit_non_storage_cabinet(
        f"{object_id} {name}"
    ):
        return False
    # SceneTaskSpec categories can be more specific than this controller's
    # legacy alias table (for example, ``fridge`` or ``pantry_shelf``).  A
    # structured object id/name is authoritative enough to satisfy those
    # categories even when the free-form description uses a synonym.
    if normalized_required not in {
        alias.lower().replace("_", " ") for alias in DEFAULT_ALIASES
    } and _contains_alias(
        identity_text, normalized_required, category=required_category
    ):
        return True
    object_category = infer_furniture_object_category(object_id, name, description)
    if object_category is not None:
        return furniture_category_satisfies(object_category, required_category)
    return furniture_category_matches(str(description or ""), required_category)


def _is_non_furniture_table_reference(text: str, end: int) -> bool:
    """Exclude table-lamp/settings phrases from furniture-table matching."""
    suffix = text[end + 1 :].lstrip()
    return re.match(r"(?:lamp|lamps|setting|settings)\b", suffix) is not None


def _has_unnegated_collision(text: str) -> bool:
    normalized = text.lower()
    negated_patterns = (
        r"\b(?:no|zero)\s+(?:(?:new|remaining|detectable|physical)\s+)?"
        r"(?:collisions?|penetration)\b",
        r"\b0\s+(?:collisions?|penetration)\b",
        r"\bno\s+(?:(?:physics|physical)\s+)?violations?\s+"
        r"(?:or|and)\s+(?:collisions?|penetration)\b",
        r"\bwithout\s+(?:any\s+|new\s+)?(?:collisions?|penetration)\b",
        r"\bfree\s+of\s+(?:any\s+)?(?:collisions?|penetration)\b",
        r"\b(?:collisions?|penetration)[ -]free\b",
        r"\bnon[ -]?colliding\b",
        r"\b(?:collisions?|penetration)\s*(?:is|are|was|were|has been|have been)?"
        r"\s*(?:absent|resolved|cleared|not detected)\b",
        r"\bcollision\s+(?:check|test|validation)\s+" r"(?:passes|passed|is clear)\b",
        r"\bcollision\s+count\s*(?:is|=|:)\s*(?:zero|0)\b",
        r"\bcollisions?\s*(?:is|are|=|:)\s*(?:none|zero|0)\b",
    )
    for pattern in negated_patterns:
        normalized = re.sub(pattern, " ", normalized)
    return (
        re.search(r"\b(?:collisions?|colliding|penetration)\b", normalized) is not None
    )


def _has_unnegated_door_blockage(text: str) -> bool:
    normalized = text.lower()
    opening = r"(?:doors?|doorways?|door\s+swings?|open\s+connections?)"
    negated_patterns = (
        rf"\bno\s+(?:blocked|obstructed)\s+{opening}\b",
        rf"\bno\s+{opening}\s+(?:is\s+|are\s+)?(?:blocked|obstructed)\b",
        rf"\b{opening}\s+(?:is\s+|are\s+|remains?\s+)?"
        r"(?:clear|unblocked|unobstructed|accessible)\b",
        rf"\b(?:does\s+not|doesn't|do\s+not|don't|not)\s+"
        rf"(?:block|obstruct)\s+(?:the\s+)?(?:\w+\s+){{0,2}}{opening}\b",
        rf"\bwithout\s+(?:\w+\s+){{0,2}}(?:blocking|obstructing)\s+"
        rf"(?:the\s+)?(?:\w+\s+){{0,2}}{opening}\b",
        rf"\bnothing\s+(?:is\s+)?(?:blocking|obstructing)\s+"
        rf"(?:the\s+)?(?:\w+\s+){{0,2}}{opening}\b",
        rf"\b{opening}\s+clearance\s+(?:is\s+|remains?\s+)?"
        r"(?:adequate|sufficient|maintained|clear|unobstructed|passes|passed)\b",
        rf"\b(?:adequate|sufficient)\s+{opening}\s+clearance\b",
    )
    for pattern in negated_patterns:
        normalized = re.sub(pattern, " ", normalized)

    asserted_patterns = (
        rf"\b(?:blocked|obstructed)\s+(?:the\s+)?(?:\w+\s+){{0,2}}{opening}\b",
        rf"\b{opening}\s+(?:is\s+|are\s+|remains?\s+)?"
        r"(?:blocked|obstructed|inaccessible)\b",
        rf"\b(?:blocks|obstructs)\s+(?:the\s+)?(?:\w+\s+){{0,2}}{opening}\b",
        rf"\b{opening}\s+clearance\s+(?:is\s+)?"
        r"(?:insufficient|inadequate|violated|violation|violations|failing|failed)\b",
        rf"\b(?:insufficient|inadequate|violated|failing|failed)\s+"
        rf"{opening}\s+clearance\b",
        rf"\b{opening}\b[^.;:\n]{{0,24}}\b(?:cannot|can't|unable\s+to)\s+"
        r"(?:fully\s+)?open\b",
    )
    return any(re.search(pattern, normalized) for pattern in asserted_patterns)


class FurnitureSafetyController:
    """Safety controller for furniture placement refinement.

    The controller keeps hard constraints out of prompt-only behavior. A planner
    can still ask for extra changes, but the controller refuses expensive or
    destructive calls and restores the best hard-valid checkpoint at the end.
    """

    def __init__(self, cfg: Any | None = None):
        self.enabled = bool(_cfg_get(cfg, "enabled", False))
        self.max_critique_design_cycles = int(
            _cfg_get(cfg, "max_critique_design_cycles", 3)
        )
        self.max_move_calls = int(_cfg_get(cfg, "max_move_calls", 80))
        self.max_moves_initial_design = int(
            _cfg_get(cfg, "max_moves_initial_design", 30)
        )
        self.max_moves_design_change = int(_cfg_get(cfg, "max_moves_design_change", 12))
        self.max_moves_per_object_per_call = int(
            _cfg_get(cfg, "max_moves_per_object_per_call", 4)
        )
        self.max_physics_checks_per_designer_call = int(
            _cfg_get(cfg, "max_physics_checks_per_designer_call", 4)
        )
        self.max_blocked_tool_calls_per_designer_call = int(
            _cfg_get(cfg, "max_blocked_tool_calls_per_designer_call", 3)
        )
        self.max_rescales_per_object = int(_cfg_get(cfg, "max_rescales_per_object", 1))
        self.max_generate_assets_calls_after_initial = int(
            _cfg_get(cfg, "max_generate_assets_calls_after_initial", 0)
        )
        self.max_generate_assets_recovery_calls = int(
            _cfg_get(cfg, "max_generate_assets_recovery_calls", 1)
        )
        self.min_accept_delta = float(_cfg_get(cfg, "min_accept_delta", 0.05))
        self.accept_score_threshold = float(
            _cfg_get(cfg, "accept_score_threshold", 0.78)
        )
        self.rescale_min_factor = float(_cfg_get(cfg, "rescale_min_factor", 0.8))
        self.rescale_max_factor = float(_cfg_get(cfg, "rescale_max_factor", 1.25))
        self.prompt_following_hard_min = int(
            _cfg_get(cfg, "prompt_following_hard_min", 8)
        )
        self.functionality_hard_min = int(_cfg_get(cfg, "functionality_hard_min", 4))
        self.reachability_hard_min = int(_cfg_get(cfg, "reachability_hard_min", 5))
        self.score_thresholds_are_hard = bool(
            _cfg_get(cfg, "score_thresholds_are_hard", False)
        )
        self.room_bounds_tolerance_m = float(
            _cfg_get(cfg, "room_bounds_tolerance_m", 0.02)
        )

        self.score_weights = {
            **DEFAULT_SCORE_WEIGHTS,
            **_plain_dict(_cfg_get(cfg, "score_weights", {})),
        }
        self.size_bounds = _plain_dict(_cfg_get(cfg, "size_bounds", {}))
        self.bedroom_layout_cfg = _cfg_get(cfg, "bedroom_layout", {})
        self.window_blocking_is_hard = bool(
            _cfg_get(self.bedroom_layout_cfg, "window_blocking_is_hard", False)
        )
        self.bedroom_hard_plausibility_issues = bool(
            _cfg_get(self.bedroom_layout_cfg, "hard_plausibility_issues", True)
        )
        self.bedroom_hard_issue_terms = [
            str(term).lower()
            for term in list(
                _cfg_get(
                    self.bedroom_layout_cfg,
                    "hard_issue_terms",
                    [
                        "no bed object",
                        "bed headboard faces",
                        "bed headboard is not anchored",
                        "bed headboard overlaps",
                        "nightstands are not on opposite bed sides",
                        "wardrobe is floating away from walls",
                    ],
                )
                or []
            )
        ]
        self.nightstand_bed_overlap_tolerance_m = float(
            _cfg_get(
                self.bedroom_layout_cfg,
                "nightstand_bed_overlap_tolerance_m",
                0.03,
            )
        )
        self.nightstand_bed_max_gap_m = float(
            _cfg_get(self.bedroom_layout_cfg, "nightstand_bed_max_gap_m", 0.55)
        )
        self.storage_wall_max_distance_m = float(
            _cfg_get(self.bedroom_layout_cfg, "storage_wall_max_distance_m", 0.35)
        )
        self.storage_pair_max_gap_m = float(
            _cfg_get(self.bedroom_layout_cfg, "storage_pair_max_gap_m", 0.25)
        )
        self.required_object_names = [
            str(x).lower()
            for x in list(_cfg_get(cfg, "required_object_names", []) or [])
        ]

        self.scene_description = ""
        self.required_terms: set[str] = set()
        self.required_counts: dict[str, int] = {}
        self.design_change_calls = 0
        self.move_calls = 0
        self.active_designer_call: str | None = None
        self.move_calls_this_call = 0
        self.physics_checks_this_call = 0
        self.blocked_tool_calls_this_call = 0
        self.moves_by_object_this_call: dict[str, int] = {}
        self.generate_asset_calls = 0
        self.asset_generation_recovery_calls = 0
        self.last_asset_generation_had_failures = False
        self.rescale_counts: dict[str, int] = {}
        self.should_finish = False

        self.best_scene_state: dict[str, Any] | None = None
        self.best_scores: CritiqueWithScores | None = None
        self.best_render_dir: Path | None = None
        self.best_weighted_score = -1.0
        self.best_reasons: list[str] = []
        self.best_plausibility_report: dict[str, Any] | None = None

    def reset_best_checkpoint(self) -> None:
        """Discard only candidate-ranking state for a new authoritative baseline."""
        self.best_scene_state = None
        self.best_scores = None
        self.best_render_dir = None
        self.best_weighted_score = -1.0
        self.best_reasons = []
        self.best_plausibility_report = None

    def reset_for_scene(self, scene_description: str) -> None:
        """Reset counters and infer required objects for a new scene."""
        self.scene_description = scene_description or ""
        self.required_terms = self._infer_required_terms(self.scene_description)
        self.required_counts = self._infer_required_counts(self.scene_description)
        # A style-only bedroom prompt still semantically requires a bed.  Do
        # not infer the rest of a bedroom set unless the task requests it.
        if "bedroom" in self.scene_description.lower():
            self.required_terms.add("bed")
            self.required_counts.setdefault("bed", 1)
        if self.required_object_names:
            self.required_terms.update(self.required_object_names)
            for name in self.required_object_names:
                self.required_counts.setdefault(name, 1)
        self.design_change_calls = 0
        self.move_calls = 0
        self.active_designer_call = None
        self.move_calls_this_call = 0
        self.physics_checks_this_call = 0
        self.blocked_tool_calls_this_call = 0
        self.moves_by_object_this_call = {}
        self.generate_asset_calls = 0
        self.asset_generation_recovery_calls = 0
        self.last_asset_generation_had_failures = False
        self.rescale_counts = {}
        self.should_finish = False
        self.reset_best_checkpoint()
        console_logger.info(
            "Furniture safety controller reset: required_terms=%s",
            sorted(self.required_terms),
        )

    def _infer_required_terms(self, prompt: str) -> set[str]:
        terms = set()
        text = prompt.lower()
        for canonical, aliases in DEFAULT_ALIASES.items():
            if any(
                _contains_alias(text, alias, category=canonical) for alias in aliases
            ):
                terms.add(canonical)
        if "twin_bed" in terms:
            terms.discard("bed")
        _remove_redundant_generic_furniture_requirements(terms, text)
        return terms

    def _infer_required_counts(self, prompt: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        text = prompt.lower().replace("_", " ")
        number_pattern = "|".join([r"\d+", *NUMBER_WORDS.keys()])
        for canonical, aliases in DEFAULT_ALIASES.items():
            best_count = 0
            for alias in aliases:
                escaped_alias = re.escape(alias.lower())
                pattern = (
                    rf"(^|[^a-z0-9])(?:(?P<count>{number_pattern})\s+)?"
                    rf"(?:(?!(?:{number_pattern})\b)\w+\s+){{0,2}}{escaped_alias}"
                    rf"([^a-z0-9]|$)"
                )
                for match in re.finditer(pattern, text):
                    if (
                        canonical == "television"
                        and _is_non_standalone_television_mention(text, match, alias)
                    ):
                        continue
                    if canonical == "table" and _is_non_furniture_table_reference(
                        text, match.end() - 1
                    ):
                        continue
                    count_text = match.groupdict().get("count")
                    count = 1
                    if count_text:
                        count = (
                            int(count_text)
                            if count_text.isdigit()
                            else NUMBER_WORDS.get(count_text, 1)
                        )
                    best_count = max(best_count, count)
            if best_count > 0:
                counts[canonical] = best_count
        if "twin_bed" in counts:
            counts.pop("bed", None)
        _remove_redundant_generic_furniture_requirements(counts, text)
        self._infer_bilateral_bedside_counts(text, counts)
        self._propagate_each_relation_counts(text, counts)
        self._combine_distinct_role_counts(text, counts)
        return counts

    def _infer_bilateral_bedside_counts(
        self, text: str, counts: dict[str, int]
    ) -> None:
        """Treat a bedside item on each bed side as two nightstands.

        Prompts often use the compact form ``a nightstand with a lamp on each
        side of the bed``.  The leading article describes the furniture type,
        not the final inventory count: satisfying the bilateral relation needs
        one nightstand on each side.
        """
        if "nightstand" not in counts:
            return
        nightstand_mentioned = any(
            _contains_alias(text, alias, category="nightstand")
            for alias in DEFAULT_ALIASES["nightstand"]
        )
        bilateral_bedside = re.search(
            r"(?:on|at)\s+(?:the\s+)?(?:each|either|both)\s+side(?:s)?\s+of\s+"
            r"(?:the\s+)?bed\b",
            text,
        )
        paired_nightstands = re.search(
            r"\bnightstands?\b.{0,80}\b(?:one\s+on\s+each|both)\s+side",
            text,
        )
        if nightstand_mentioned and (bilateral_bedside or paired_nightstands):
            counts["nightstand"] = max(counts.get("nightstand", 0), 2)

    def _combine_distinct_role_counts(self, text: str, counts: dict[str, int]) -> None:
        """Sum explicitly distinct desk/chair roles without double-counting briefs."""
        number_pattern = "|".join([r"\d+", *NUMBER_WORDS.keys()])
        for canonical in ("desk", "chair"):
            role_counts: dict[str, int] = {}
            for role in DISTINCT_FURNITURE_ROLES:
                best_count = 0
                for alias in DEFAULT_ALIASES[canonical]:
                    pattern = (
                        rf"(^|[^a-z0-9])(?:(?P<count>{number_pattern})\s+)?"
                        rf"{role}(?:'s)?\s+(?:\w+\s+){{0,1}}"
                        rf"{re.escape(alias)}([^a-z0-9]|$)"
                    )
                    for match in re.finditer(pattern, text):
                        count_text = match.groupdict().get("count")
                        count = 1
                        if count_text:
                            count = (
                                int(count_text)
                                if count_text.isdigit()
                                else NUMBER_WORDS.get(count_text, 1)
                            )
                        best_count = max(best_count, count)
                if best_count:
                    role_counts[role] = best_count
            if len(role_counts) >= 2:
                counts[canonical] = max(
                    counts.get(canonical, 0), sum(role_counts.values())
                )

    def _propagate_each_relation_counts(
        self, text: str, counts: dict[str, int]
    ) -> None:
        """Handle requirements such as ``six desks, each with a chair``."""
        for source, source_count in list(counts.items()):
            if source_count <= 1:
                continue
            source_aliases = DEFAULT_ALIASES.get(source, [source])
            for target, target_aliases in DEFAULT_ALIASES.items():
                if source == target:
                    continue
                found = False
                for source_alias in source_aliases:
                    for target_alias in target_aliases:
                        pattern = (
                            rf"{re.escape(source_alias)}\s*,?\s*each\s+"
                            rf"(?:with|having)\s+(?:(?:a|an|one)\s+)?"
                            rf"(?:\w+\s+){{0,2}}{re.escape(target_alias)}"
                        )
                        if re.search(pattern, text):
                            counts[target] = max(counts.get(target, 0), source_count)
                            source_match = re.fullmatch(
                                rf"({'|'.join(DISTINCT_FURNITURE_ROLES)})_(desk|chair)",
                                source,
                            )
                            if source_match and target in {"desk", "chair"}:
                                role_target = f"{source_match.group(1)}_{target}"
                                if role_target in DEFAULT_ALIASES:
                                    counts[role_target] = max(
                                        counts.get(role_target, 0), source_count
                                    )
                            found = True
                            break
                    if found:
                        break

    def _infer_category(self, text: str) -> str | None:
        return infer_furniture_category(text)

    @staticmethod
    def _required_category_for_text(
        text: str, required_counts: dict[str, int]
    ) -> str | None:
        if "buffet" in required_counts and "sideboard" in required_counts:
            role = dining_storage_role(text)
            if role:
                return role
        exact_category = infer_furniture_category(text)
        if exact_category in required_counts:
            return exact_category
        return next(
            (
                category
                for category in required_counts
                if furniture_category_matches(text, category)
            ),
            None,
        )

    def infer_object_category(self, text: str) -> str | None:
        """Return the canonical configured furniture category for object text."""
        return self._infer_category(text)

    def is_required_object(self, object_id: str, object_text: str = "") -> bool:
        """Return whether the object appears to satisfy a prompt-required term."""
        if not self.required_terms:
            return False
        text = f"{object_id} {object_text}".lower().replace("_", " ")
        for term in self.required_terms:
            if furniture_category_matches(text, term):
                return True
        return False

    def _count_category_in_scene(self, scene: Any, category: str) -> int:
        """Count non-immutable scene objects matching a furniture category."""
        count = 0
        separate_storage = (
            category in {"buffet", "sideboard"}
            and {"buffet", "sideboard"} <= self.required_counts.keys()
        )
        for object_id, obj in getattr(scene, "objects", {}).items():
            if getattr(obj, "immutable", False):
                continue
            if separate_storage:
                role = dining_storage_role(f"{object_id} {getattr(obj, 'name', '')}")
                role = role or dining_storage_role(getattr(obj, "description", "") or "")
                count += int(role == category)
                continue
            if furniture_object_category_matches(
                object_id,
                getattr(obj, "name", ""),
                getattr(obj, "description", ""),
                category,
            ):
                count += 1
        return count

    def record_design_change(self, has_prior_critique: bool) -> tuple[bool, str]:
        """Gate critique-design cycles."""
        if not self.enabled or not has_prior_critique:
            return True, ""
        if self.should_finish:
            if self.best_scene_state is not None:
                return (
                    False,
                    "Safety controller: a hard-valid checkpoint is already accepted; "
                    "do not request further design changes. Finish the furniture stage.",
                )
            if self.design_change_calls < self.max_critique_design_cycles:
                self.should_finish = False
                self.active_designer_call = None
                console_logger.info(
                    "Safety controller cleared finish flag because no hard-valid "
                    "checkpoint exists yet; allowing one repair design change."
                )
            else:
                return (
                    False,
                    "Safety controller: critique-design cycle budget exhausted, "
                    "but no hard-valid checkpoint exists. Finish the stage as "
                    "FAILED and preserve the critic report for repair/memory "
                    "instead of claiming success.",
                )
        if self.design_change_calls >= self.max_critique_design_cycles:
            self.should_finish = True
            if self.best_scene_state is not None:
                return (
                    False,
                    "Safety controller: critique-design cycle budget exhausted "
                    f"({self.max_critique_design_cycles}). Finish with the best "
                    "hard-valid checkpoint instead of making more changes.",
                )
            return (
                False,
                "Safety controller: critique-design cycle budget exhausted "
                f"({self.max_critique_design_cycles}) and no hard-valid "
                "checkpoint exists. Finish the stage as FAILED; do not report a "
                "successful furniture layout.",
            )
        self.design_change_calls += 1
        return True, ""

    def begin_designer_call(self, call_kind: str) -> None:
        """Start per-designer-call budgets."""
        if not self.enabled:
            return
        self.active_designer_call = call_kind
        self.move_calls_this_call = 0
        self.physics_checks_this_call = 0
        self.blocked_tool_calls_this_call = 0
        self.moves_by_object_this_call = {}

    def end_designer_call(self) -> None:
        """Clear per-designer-call budget state."""
        if not self.enabled:
            return
        self.active_designer_call = None
        self.move_calls_this_call = 0
        self.physics_checks_this_call = 0
        self.blocked_tool_calls_this_call = 0
        self.moves_by_object_this_call = {}

    def _record_tool_denial(self, message: str) -> str:
        """Escalate repeated blocked calls without stranding an invalid scene.

        A tool-call model can ignore a textual stop instruction and continue
        issuing calls in the same turn.  Ending the whole stage solely because
        two calls were rejected makes that behavior unrecoverable when the
        initial layout still lacks required objects.  A hard-valid checkpoint,
        when available, is the only safe basis for ending the stage here.
        """
        self.blocked_tool_calls_this_call += 1
        if (
            self.active_designer_call
            and self.max_blocked_tool_calls_per_designer_call > 0
            and self.blocked_tool_calls_this_call
            >= self.max_blocked_tool_calls_per_designer_call
        ):
            if self.best_scene_state is not None:
                self.should_finish = True
                next_step = (
                    "A hard-valid checkpoint is available, so finish the furniture "
                    "stage without further changes."
                )
            else:
                next_step = (
                    "Do not repeat rejected operations. Return a concise summary so "
                    "the next critique-guided repair call can continue completing the "
                    "required layout."
                )
            return (
                f"{message} STOP: {self.blocked_tool_calls_this_call} tool calls "
                f"have been blocked in this designer call. {next_step}"
            )
        return message

    def _designer_stop_message(self) -> str | None:
        if self.active_designer_call and self.should_finish:
            return (
                "STOP: the Safety Controller has ended this designer call. "
                "Return your concise designer summary now without calling another tool."
            )
        return None

    def _current_move_limit(self) -> int:
        if self.active_designer_call == "initial":
            return self.max_moves_initial_design
        return self.max_moves_design_change

    def record_move(self, object_id: str) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        stop_message = self._designer_stop_message()
        if stop_message:
            return False, stop_message
        if self.move_calls >= self.max_move_calls:
            return (
                False,
                self._record_tool_denial(
                    "Safety controller blocked move_furniture_tool: move budget "
                    f"exhausted ({self.max_move_calls}). Request a critique or finish."
                ),
            )
        call_limit = self._current_move_limit()
        if self.active_designer_call and call_limit > 0:
            if self.move_calls_this_call >= call_limit:
                return (
                    False,
                    self._record_tool_denial(
                        "Safety controller blocked move_furniture_tool: this designer "
                        f"call already used {call_limit} move(s). Request a critique "
                        "or finish instead of continuing local search."
                    ),
                )
        object_moves = self.moves_by_object_this_call.get(object_id, 0)
        if (
            self.active_designer_call
            and self.max_moves_per_object_per_call > 0
            and object_moves >= self.max_moves_per_object_per_call
        ):
            return (
                False,
                self._record_tool_denial(
                    "Safety controller blocked move_furniture_tool: object "
                    f"{object_id} has already been moved {object_moves} time(s) in "
                    "this designer call. Stop iterating on the same object and "
                    "request a critique."
                ),
            )
        self.move_calls += 1
        self.move_calls_this_call += 1
        self.moves_by_object_this_call[object_id] = object_moves + 1
        return True, ""

    def record_physics_check(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        stop_message = self._designer_stop_message()
        if stop_message:
            return False, stop_message
        if (
            self.active_designer_call
            and self.max_physics_checks_per_designer_call > 0
            and self.physics_checks_this_call
            >= self.max_physics_checks_per_designer_call
        ):
            return (
                False,
                self._record_tool_denial(
                    "Safety controller blocked check_physics: this designer call "
                    f"already used {self.max_physics_checks_per_designer_call} "
                    "physics check(s). Use the latest result, request critique, or "
                    "finish instead of continuing local search."
                ),
            )
        self.physics_checks_this_call += 1
        return True, ""

    def record_generate_assets(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        stop_message = self._designer_stop_message()
        if stop_message:
            return False, stop_message
        max_calls = 1 + self.max_generate_assets_calls_after_initial
        if self.generate_asset_calls >= max_calls:
            if (
                not self.last_asset_generation_had_failures
                or self.asset_generation_recovery_calls
                >= self.max_generate_assets_recovery_calls
            ):
                return (
                    False,
                    self._record_tool_denial(
                        "Safety controller blocked generate_assets: asset generation "
                        "already succeeded or exhausted its recovery allowance for "
                        "this furniture stage. Reuse available assets, repair "
                        "placement, or finish with the best checkpoint."
                    ),
                )
            self.asset_generation_recovery_calls += 1
        self.generate_asset_calls += 1
        return True, ""

    def record_asset_generation_result(self, *, had_failures: bool) -> None:
        """Allow one bounded retry when a batch left required assets unresolved."""
        self.last_asset_generation_had_failures = bool(had_failures)

    def record_add(
        self,
        scene: Any,
        asset_text: str = "",
    ) -> tuple[bool, str]:
        """Block adding extra copies of prompt-required furniture categories."""
        if not self.enabled:
            return True, ""
        stop_message = self._designer_stop_message()
        if stop_message:
            return False, stop_message
        required_counts = self.required_counts or {
            term: 1 for term in self.required_terms
        }
        if not required_counts:
            return True, ""
        category = self._required_category_for_text(asset_text, required_counts)
        if category is None:
            return True, ""
        current_count = self._count_category_in_scene(scene, category)
        required_count = required_counts[category]
        if current_count >= required_count:
            return (
                False,
                self._record_tool_denial(
                    "Safety controller blocked add_furniture_to_scene_tool: prompt "
                    f"requires {required_count} {category}(s), and {current_count} "
                    "are already present. Move existing objects instead of adding "
                    "duplicates."
                ),
            )
        return True, ""

    def record_remove(
        self,
        object_id: str,
        object_text: str = "",
        scene: Any | None = None,
    ) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        stop_message = self._designer_stop_message()
        if stop_message:
            return False, stop_message
        required_counts = self.required_counts or {
            term: 1 for term in self.required_terms
        }
        category = self._required_category_for_text(
            f"{object_id} {object_text}", required_counts
        )
        if (
            scene is not None
            and category is not None
            and category in required_counts
            and self._count_category_in_scene(scene, category)
            > required_counts[category]
        ):
            return True, ""
        if category in required_counts or self.is_required_object(
            object_id, object_text
        ):
            return (
                False,
                self._record_tool_denial(
                    "Safety controller blocked remove_furniture_tool: this object "
                    "appears to satisfy a prompt-required furniture item, and "
                    "removing it would drop the scene below the requested count. "
                    "Move it locally instead of deleting it."
                ),
            )
        return True, ""

    def record_rescale(
        self,
        object_id: str,
        scale_factor: float,
        object_text: str = "",
        current_dimensions: tuple[float, float, float] | None = None,
    ) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        stop_message = self._designer_stop_message()
        if stop_message:
            return False, stop_message
        if not (self.rescale_min_factor <= scale_factor <= self.rescale_max_factor):
            return (
                False,
                self._record_tool_denial(
                    "Safety controller blocked rescale_furniture_tool: scale_factor "
                    f"{scale_factor:.3f} is outside "
                    f"[{self.rescale_min_factor}, {self.rescale_max_factor}]."
                ),
            )
        count = self.rescale_counts.get(object_id, 0)
        if count >= self.max_rescales_per_object:
            return (
                False,
                self._record_tool_denial(
                    "Safety controller blocked rescale_furniture_tool: each object "
                    f"may be rescaled at most {self.max_rescales_per_object} time(s)."
                ),
            )
        bounds_message = self._check_size_bounds(
            object_id=object_id,
            object_text=object_text,
            scale_factor=scale_factor,
            current_dimensions=current_dimensions,
        )
        if bounds_message:
            return False, self._record_tool_denial(bounds_message)
        self.rescale_counts[object_id] = count + 1
        return True, ""

    def _check_size_bounds(
        self,
        object_id: str,
        object_text: str,
        scale_factor: float,
        current_dimensions: tuple[float, float, float] | None,
    ) -> str:
        if current_dimensions is None:
            return ""
        category = self._infer_category(f"{object_id} {object_text}")
        if category is None:
            return ""
        bounds = _plain_dict(self.size_bounds.get(category))
        if not bounds:
            return ""
        min_dims = list(bounds.get("min", []))
        max_dims = list(bounds.get("max", []))
        if len(min_dims) != 3 or len(max_dims) != 3:
            return ""
        new_dims = [float(dim) * scale_factor for dim in current_dimensions]
        for idx, dim in enumerate(new_dims):
            if dim < float(min_dims[idx]) or dim > float(max_dims[idx]):
                return (
                    "Safety controller blocked rescale_furniture_tool: resulting "
                    f"{category} dimensions {new_dims} would exceed configured "
                    f"category bounds min={min_dims}, max={max_dims}."
                )
        return ""

    def evaluate_scores(
        self,
        scores: CritiqueWithScores,
        hard_state_evaluation: HardStateEvaluation | None = None,
    ) -> SafetyEvaluation:
        """Compute quality while keeping deterministic hard evidence authoritative."""
        score_by_name = {
            _normalize_score_name(score.name): score for score in scores.get_scores()
        }
        weighted_sum = 0.0
        weight_sum = 0.0
        for name, weight in self.score_weights.items():
            score = score_by_name.get(_normalize_score_name(name))
            if score is None:
                continue
            weighted_sum += float(weight) * (float(score.grade) / 10.0)
            weight_sum += float(weight)
        if weight_sum == 0:
            all_scores = scores.get_scores()
            weighted_score = (
                sum(float(score.grade) for score in all_scores)
                / (10.0 * len(all_scores))
                if all_scores
                else 0.0
            )
        else:
            weighted_score = weighted_sum / weight_sum

        critique_text = scores.critique.lower()
        comments_text = " ".join(score.comment.lower() for score in scores.get_scores())
        text = f"{critique_text} {comments_text}"

        hard_reasons: list[str] = []
        soft_reasons: list[str] = []

        if self.score_thresholds_are_hard:
            prompt_following = score_by_name.get("prompt_following")
            if (
                prompt_following
                and prompt_following.grade < self.prompt_following_hard_min
            ):
                hard_reasons.append(
                    f"prompt_following={prompt_following.grade} below "
                    f"{self.prompt_following_hard_min}"
                )

            functionality = score_by_name.get("functionality")
            if functionality and functionality.grade < self.functionality_hard_min:
                hard_reasons.append(
                    f"functionality={functionality.grade} below "
                    f"{self.functionality_hard_min}"
                )

            reachability = score_by_name.get("reachability")
            if reachability and reachability.grade < self.reachability_hard_min:
                hard_reasons.append(
                    f"reachability={reachability.grade} below "
                    f"{self.reachability_hard_min}"
                )

        # Free-form critic prose is only a fallback when no deterministic hard
        # state is available. Physics and opening-clearance checks are structured
        # upstream, so wording such as "collision-free" must not override them.
        if hard_state_evaluation is None:
            if _has_unnegated_collision(text):
                hard_reasons.append("physics collision indicated by critique")
            if _has_unnegated_door_blockage(text):
                hard_reasons.append(
                    "door or open-connection blockage indicated by critique"
                )
        else:
            hard_reasons.extend(hard_state_evaluation.hard_reasons)
            soft_reasons.extend(hard_state_evaluation.soft_reasons)

        if "window" in text and not hard_reasons:
            soft_reasons.append(
                "window-related concern is treated as soft/medium unless paired with "
                "collision, missing required objects, or door blockage"
            )

        return SafetyEvaluation(
            weighted_score=weighted_score,
            hard_valid=(
                not hard_reasons
                and (hard_state_evaluation is None or hard_state_evaluation.hard_valid)
            ),
            hard_reasons=hard_reasons,
            soft_reasons=soft_reasons,
        )

    def evaluate_scene_state(
        self, scene: Any, physics_context: str | None = None
    ) -> HardStateEvaluation:
        """Run deterministic hard checks that do not depend on critic judgment."""
        # Prompt compilation also imports the inventory helpers. Keep geometry
        # dependencies local to the stage that actually evaluates containment.
        from scenesmith.scenebenchmark_critic.metrics.functional_dependency.extensions.room_containment import (
            ROOM_CONTAINMENT_FAILURE_CODE,
        )

        hard_reasons: list[str] = []
        soft_reasons: list[str] = []
        typed_failures: list[dict[str, Any]] = []

        required_counts = self.required_counts or {
            term: 1 for term in self.required_terms
        }
        if required_counts:
            observed_counts = {
                term: self._count_category_in_scene(scene, term)
                for term in required_counts
            }
            for term, required_count in required_counts.items():
                if observed_counts.get(term, 0) < required_count:
                    hard_reasons.append(
                        f"missing required {term}: expected {required_count}, "
                        f"found {observed_counts.get(term, 0)}"
                    )

        room_bounds = self._room_bounds_xy(scene)
        if room_bounds is not None:
            min_x, min_y, max_x, max_y = room_bounds
            tol = self.room_bounds_tolerance_m
            for object_id, obj in getattr(scene, "objects", {}).items():
                if getattr(obj, "immutable", False):
                    continue
                if not self._is_furniture_object(obj):
                    continue
                world_bounds = obj.compute_world_bounds()
                if world_bounds is None:
                    continue
                world_min, world_max = world_bounds
                if (
                    world_min[0] < min_x - tol
                    or world_max[0] > max_x + tol
                    or world_min[1] < min_y - tol
                    or world_max[1] > max_y + tol
                ):
                    # This is deliberately only a fast AABB guard. The critic's
                    # floor-polygon/OBB result is authoritative, but both paths
                    # publish the same typed failure identity for repair routing.
                    typed_failures.append(
                        {
                            "relation_type": ROOM_CONTAINMENT_FAILURE_CODE,
                            "primary_object": str(object_id),
                            "label": "fail",
                            "scoring_tier": "core",
                            "diagnostics": {
                                "object_id": str(object_id),
                                "bbox_world": {
                                    "min": [float(value) for value in world_min[:2]],
                                    "max": [float(value) for value in world_max[:2]],
                                },
                                "room_bounds_xy": [min_x, min_y, max_x, max_y],
                                "tolerance_m": tol,
                                "geometry_authority": "scenebenchmark_room_containment",
                            },
                            "evaluation_source": "furniture_safety_bbox_guard",
                        }
                    )

        bedroom_scene = is_bedroom_scene(scene)
        if physics_context:
            hard_from_physics, soft_from_physics = self._parse_physics_context(
                physics_context,
                window_blocking_is_hard=(
                    self.window_blocking_is_hard and bedroom_scene
                ),
            )
            hard_reasons.extend(hard_from_physics)
            soft_reasons.extend(soft_from_physics)

        plausibility_report = None
        if bedroom_scene:
            try:
                plausibility_report = evaluate_bedroom_layout_plausibility(
                    scene=scene,
                    cfg=self.bedroom_layout_cfg,
                )
            except Exception as exc:
                soft_reasons.append(
                    "bedroom plausibility check failed: " f"{type(exc).__name__}: {exc}"
                )

            if plausibility_report is not None and plausibility_report.issues:
                hard_plausibility, soft_plausibility = (
                    self._classify_bedroom_plausibility_issues(
                        plausibility_report.issues, scene=scene
                    )
                )
                hard_reasons.extend(hard_plausibility)
                soft_reasons.extend(soft_plausibility)

            hard_reasons.extend(self._evaluate_bedroom_relation_hard_reasons(scene))

        return HardStateEvaluation(
            hard_valid=not hard_reasons and not typed_failures,
            hard_reasons=hard_reasons,
            soft_reasons=soft_reasons,
            weighted_score_penalty=(
                plausibility_report.penalty if plausibility_report is not None else 0.0
            ),
            plausibility_report=(
                plausibility_report.to_dict()
                if plausibility_report is not None
                else None
            ),
            typed_failures=typed_failures,
        )

    def _room_bounds_xy(self, scene: Any) -> tuple[float, float, float, float] | None:
        room_geometry = getattr(scene, "room_geometry", None)
        if room_geometry is None:
            return None
        length = float(getattr(room_geometry, "length", 0.0) or 0.0)
        width = float(getattr(room_geometry, "width", 0.0) or 0.0)
        if length <= 0 or width <= 0:
            return None
        return (-length / 2.0, -width / 2.0, length / 2.0, width / 2.0)

    def _is_furniture_object(self, obj: Any) -> bool:
        object_type = getattr(obj, "object_type", "")
        value = getattr(object_type, "value", object_type)
        return str(value).lower() == "furniture"

    def _classify_bedroom_plausibility_issues(
        self, issues: list[str], *, scene: Any
    ) -> tuple[list[str], list[str]]:
        if not self.bedroom_hard_plausibility_issues:
            return [], list(issues)

        hard_reasons: list[str] = []
        soft_reasons: list[str] = []
        for issue in issues:
            issue_l = issue.lower()
            # Generated bedside furniture is decorative unless the user asked for
            # it.  Its bilateral layout remains useful feedback, but must not
            # reject an otherwise valid bedroom that only requested a bed/style.
            if "nightstand" in issue_l and not self._prompt_requires_nightstands(scene):
                soft_reasons.append(issue)
                continue
            if any(term in issue_l for term in self.bedroom_hard_issue_terms):
                hard_reasons.append(issue)
            else:
                soft_reasons.append(issue)
        return hard_reasons, soft_reasons

    def _evaluate_bedroom_relation_hard_reasons(self, scene: Any) -> list[str]:
        """Catch bedroom furniture relation failures using only object bounds."""
        objects_by_category: dict[str, list[tuple[str, Any]]] = {
            "bed": [],
            "nightstand": [],
            "wardrobe": [],
            "dresser": [],
        }
        for object_id, obj in getattr(scene, "objects", {}).items():
            if getattr(obj, "immutable", False) or not self._is_furniture_object(obj):
                continue
            category = self._infer_category(
                f"{object_id} {getattr(obj, 'name', '')} "
                f"{getattr(obj, 'description', '')}"
            )
            if category in objects_by_category:
                objects_by_category[category].append((str(object_id), obj))

        beds = objects_by_category["bed"]
        nightstands = objects_by_category["nightstand"]
        hard_reasons: list[str] = []
        if beds and self._prompt_requires_dresser_wall_anchor(scene):
            room_bounds = self._room_bounds_xy(scene)
            if room_bounds is not None:
                min_x, min_y, max_x, max_y = room_bounds
                expected_wall = self._bed_foot_wall(beds[0][1])
                for dresser_id, dresser in objects_by_category["dresser"]:
                    dresser_bounds = self._safe_world_bounds(dresser)
                    if dresser_bounds is None:
                        continue
                    world_min, world_max = dresser_bounds
                    expected_wall_gap = {
                        "west": abs(float(world_min[0]) - min_x),
                        "east": abs(max_x - float(world_max[0])),
                        "south": abs(float(world_min[1]) - min_y),
                        "north": abs(max_y - float(world_max[1])),
                    }[expected_wall]
                    if expected_wall_gap > self.storage_wall_max_distance_m:
                        hard_reasons.append(
                            f"bedroom relation: {dresser_id} is not backed against "
                            f"the {expected_wall} wall opposite the bed (gap "
                            f"{expected_wall_gap:.2f}m, max "
                            f"{self.storage_wall_max_distance_m:.2f}m)"
                        )

        if self._prompt_requires_wardrobe_next_to_dresser(scene):
            dressers = objects_by_category["dresser"]
            wardrobes = objects_by_category["wardrobe"]
            if dressers and wardrobes:
                dresser_bounds = self._safe_world_bounds(dressers[0][1])
                wardrobe_bounds = self._safe_world_bounds(wardrobes[0][1])
                if dresser_bounds is not None and wardrobe_bounds is not None:
                    pair_gap = self._xy_aabb_gap_m(dresser_bounds, wardrobe_bounds)
                    if pair_gap > self.storage_pair_max_gap_m:
                        hard_reasons.append(
                            f"bedroom relation: {wardrobes[0][0]} is {pair_gap:.2f}m "
                            f"from {dressers[0][0]}, above the requested next-to "
                            f"gap {self.storage_pair_max_gap_m:.2f}m"
                        )

        if not beds or not nightstands or not self._prompt_requires_nightstands(scene):
            return hard_reasons

        bed_id, bed = beds[0]
        bed_bounds = self._safe_world_bounds(bed)
        if bed_bounds is None:
            return hard_reasons

        bed_forward = self._object_forward_xy(bed)

        for nightstand_id, nightstand in nightstands:
            nightstand_bounds = self._safe_world_bounds(nightstand)
            if nightstand_bounds is None:
                continue
            overlap_x, overlap_y = self._xy_overlap_depths(
                bed_bounds, nightstand_bounds
            )
            if (
                overlap_x > self.nightstand_bed_overlap_tolerance_m
                and overlap_y > self.nightstand_bed_overlap_tolerance_m
            ):
                hard_reasons.append(
                    f"bedroom relation: {nightstand_id} overlaps {bed_id} footprint "
                    f"by {overlap_x:.2f}m x {overlap_y:.2f}m"
                )
                continue

            gap = self._xy_aabb_gap_m(bed_bounds, nightstand_bounds)
            if gap > self.nightstand_bed_max_gap_m:
                hard_reasons.append(
                    f"bedroom relation: {nightstand_id} is {gap:.2f}m from {bed_id}, "
                    f"above max bedside gap {self.nightstand_bed_max_gap_m:.2f}m"
                )
            nightstand_forward = self._object_forward_xy(nightstand)
            if (
                bed_forward is not None
                and nightstand_forward is not None
                and sum(a * b for a, b in zip(bed_forward, nightstand_forward)) < 0.85
            ):
                hard_reasons.append(
                    f"bedroom relation: {nightstand_id} use direction is not "
                    f"aligned with {bed_id}"
                )

        return hard_reasons

    @staticmethod
    def _object_forward_xy(obj: Any) -> Any:
        try:
            rotation = obj.transform.rotation().matrix()
            try:
                forward = [float(rotation[0, 1]), float(rotation[1, 1])]
            except (TypeError, IndexError):
                forward = [float(rotation[0][1]), float(rotation[1][1])]
            norm = (forward[0] ** 2 + forward[1] ** 2) ** 0.5
            if norm <= 1e-8:
                return None
            return (forward[0] / norm, forward[1] / norm)
        except Exception:
            return None

    def _bed_foot_wall(self, bed: Any) -> str:
        forward = self._object_forward_xy(bed)
        if forward is None:
            return "south"
        if abs(float(forward[0])) > abs(float(forward[1])):
            return "east" if float(forward[0]) > 0 else "west"
        return "north" if float(forward[1]) > 0 else "south"

    def _prompt_requires_dresser_wall_anchor(self, scene: Any) -> bool:
        text = str(
            getattr(scene, "scene_expert_original_description", "")
            or getattr(scene, "text_description", "")
            or ""
        ).lower()
        dresser = r"(?:dresser|chest\s+of\s+drawers)"
        wall_relation = r"(?:against|along|back(?:ed)?\s+up\s+to|flush\s+with)"
        return bool(
            re.search(rf"{dresser}.{{0,100}}{wall_relation}.{{0,40}}wall", text)
            or re.search(rf"{wall_relation}.{{0,40}}wall.{{0,100}}{dresser}", text)
        )

    def _prompt_requires_wardrobe_next_to_dresser(self, scene: Any) -> bool:
        text = str(
            getattr(scene, "scene_expert_original_description", "")
            or getattr(scene, "text_description", "")
            or ""
        ).lower()
        wardrobe = r"(?:wardrobe|closet|armoire)"
        dresser = r"(?:dresser|chest\s+of\s+drawers)"
        return bool(
            re.search(
                rf"{wardrobe}.{{0,50}}(?:next|adjacent)\s+to.{{0,30}}{dresser}", text
            )
            or re.search(
                rf"{dresser}.{{0,50}}(?:next|adjacent)\s+to.{{0,30}}{wardrobe}", text
            )
        )

    @staticmethod
    def _prompt_requires_nightstands(scene: Any) -> bool:
        """Return whether bedside furniture is part of the original user task."""
        text = str(
            getattr(scene, "scene_expert_original_description", "")
            or getattr(scene, "text_description", "")
            or ""
        ).lower()
        return bool(re.search(r"\b(?:nightstand|bedside\s+table)s?\b", text))

    def _safe_world_bounds(
        self, obj: Any
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        try:
            bounds = obj.compute_world_bounds()
        except Exception:
            return None
        if bounds is None:
            return None
        world_min, world_max = bounds
        if len(world_min) < 2 or len(world_max) < 2:
            return None
        return tuple(float(x) for x in world_min), tuple(float(x) for x in world_max)

    def _xy_overlap_depths(
        self,
        bounds_a: tuple[tuple[float, ...], tuple[float, ...]],
        bounds_b: tuple[tuple[float, ...], tuple[float, ...]],
    ) -> tuple[float, float]:
        min_a, max_a = bounds_a
        min_b, max_b = bounds_b
        overlap_x = min(max_a[0], max_b[0]) - max(min_a[0], min_b[0])
        overlap_y = min(max_a[1], max_b[1]) - max(min_a[1], min_b[1])
        return max(0.0, float(overlap_x)), max(0.0, float(overlap_y))

    def _xy_aabb_gap_m(
        self,
        bounds_a: tuple[tuple[float, ...], tuple[float, ...]],
        bounds_b: tuple[tuple[float, ...], tuple[float, ...]],
    ) -> float:
        min_a, max_a = bounds_a
        min_b, max_b = bounds_b
        dx = max(min_a[0] - max_b[0], min_b[0] - max_a[0], 0.0)
        dy = max(min_a[1] - max_b[1], min_b[1] - max_a[1], 0.0)
        return (float(dx) ** 2 + float(dy) ** 2) ** 0.5

    def _parse_physics_context(
        self,
        physics_context: str,
        *,
        window_blocking_is_hard: bool | None = None,
    ) -> tuple[list[str], list[str]]:
        text = physics_context.lower()
        if "no physics violations detected" in text:
            return [], []

        hard_reasons: list[str] = []
        soft_reasons: list[str] = []

        hard_sections = (
            "collisions (",
            "thin covering overlaps",
            "thin covering boundary violations",
            "door clearance violations",
            "open connection blocked",
            "wall height exceeded",
            "geometry construction failed",
            "drake/qhull geometry construction failed",
        )
        for section in hard_sections:
            if section in text:
                hard_reasons.append(f"physics hard violation: {section.rstrip(' (')}")

        if "geometry construction failed" in text or "drake/qhull" in text:
            matched_category = False
            for category in ("bed", "nightstand", "wardrobe", "closet", "armoire"):
                if category in text:
                    hard_reasons.append(
                        f"geometry construction failed for likely {category} asset"
                    )
                    matched_category = True
            if not matched_category:
                hard_reasons.append("geometry construction failed for unknown asset")

        if "window access warnings" in text:
            if (
                self.window_blocking_is_hard
                if window_blocking_is_hard is None
                else window_blocking_is_hard
            ):
                hard_reasons.append("window access warning")
            else:
                soft_reasons.append("window access warning")

        if not hard_reasons and "physics violations detected" in text:
            soft_reasons.append("non-hard physics warning")

        return hard_reasons, soft_reasons

    def remember_hard_valid_scene_state(
        self,
        scene_state: dict[str, Any],
        source: str,
        weighted_score: float | None = None,
        scores: CritiqueWithScores | None = None,
        render_dir: Path | None = None,
    ) -> bool:
        """Save a deterministic hard-valid checkpoint when useful."""
        if not self.enabled:
            return False
        candidate_score = 0.0 if weighted_score is None else weighted_score
        if self.best_scene_state is not None and weighted_score is None:
            return False
        if (
            self.best_scene_state is not None
            and weighted_score is not None
            and candidate_score < self.best_weighted_score + self.min_accept_delta
        ):
            return False

        self.best_scene_state = copy.deepcopy(scene_state)
        self.best_scores = copy.deepcopy(scores) if scores is not None else None
        self.best_render_dir = render_dir
        self.best_weighted_score = max(candidate_score, self.best_weighted_score)
        self.best_reasons = [f"deterministic hard-valid checkpoint from {source}"]
        console_logger.info(
            "Safety controller saved deterministic hard-valid checkpoint from %s",
            source,
        )
        return True

    def _summarize_reasons(self, reasons: list[str], limit: int = 3) -> str:
        if not reasons:
            return ""
        shown = reasons[:limit]
        suffix = "" if len(reasons) <= limit else f"; +{len(reasons) - limit} more"
        return "; ".join(shown) + suffix

    def consider_candidate(
        self,
        scores: CritiqueWithScores,
        scene_state: dict[str, Any],
        render_dir: Path | None,
        hard_state_evaluation: HardStateEvaluation | None = None,
    ) -> CandidateDecision:
        """Evaluate a critiqued candidate and update/rollback best state metadata."""
        evaluation = self.evaluate_scores(
            scores,
            hard_state_evaluation=hard_state_evaluation,
        )
        if hard_state_evaluation is not None:
            if hard_state_evaluation.weighted_score_penalty > 0:
                raw_score = evaluation.weighted_score
                evaluation.weighted_score = max(
                    0.0,
                    evaluation.weighted_score
                    - hard_state_evaluation.weighted_score_penalty,
                )
                evaluation.soft_reasons.append(
                    "deterministic plausibility penalty "
                    f"{hard_state_evaluation.weighted_score_penalty:.3f} "
                    f"applied to critic score {raw_score:.3f}"
                )
        accepted = False
        rollback_to_best = False

        if evaluation.hard_valid:
            improvement = evaluation.weighted_score - self.best_weighted_score
            if self.best_scene_state is None or improvement >= self.min_accept_delta:
                self.best_scene_state = copy.deepcopy(scene_state)
                self.best_scores = copy.deepcopy(scores)
                self.best_render_dir = render_dir
                self.best_weighted_score = evaluation.weighted_score
                self.best_reasons = []
                self.best_plausibility_report = (
                    copy.deepcopy(hard_state_evaluation.plausibility_report)
                    if hard_state_evaluation is not None
                    else None
                )
                accepted = True
                message = (
                    "Safety controller accepted new best hard-valid checkpoint "
                    f"(weighted_score={evaluation.weighted_score:.3f})."
                )
            else:
                rollback_to_best = self.best_scene_state is not None
                message = (
                    "Safety controller rejected candidate: hard constraints pass, "
                    f"but weighted_score={evaluation.weighted_score:.3f} does not "
                    f"improve best={self.best_weighted_score:.3f} by "
                    f"{self.min_accept_delta:.3f}."
                )
        else:
            if self.best_scene_state is not None and self.best_scores is None:
                # A transaction records a deterministic baseline before the
                # first critic pass so a physically invalid designer call can
                # still roll back.  That baseline has not earned acceptance
                # from the critic, however.  Restoring it and finishing on the
                # first low-scoring critique prevents the designer from ever
                # repairing the reported functional issue.
                message = (
                    "Safety controller rejected the unscored baseline: hard "
                    f"constraints failed ({'; '.join(evaluation.hard_reasons)}). "
                    "Keep the current state and allow a critique-guided repair."
                )
            else:
                rollback_to_best = self.best_scene_state is not None
                message = (
                    "Safety controller rejected candidate: hard constraints failed "
                    f"({'; '.join(evaluation.hard_reasons)})."
                )

        if rollback_to_best:
            self.should_finish = True
        if (
            evaluation.hard_valid
            and evaluation.weighted_score >= self.accept_score_threshold
        ):
            self.should_finish = True
        if self.design_change_calls >= self.max_critique_design_cycles:
            self.should_finish = True

        soft_summary = self._summarize_reasons(evaluation.soft_reasons)
        if soft_summary:
            message += f" Soft issues: {soft_summary}."

        if self.should_finish:
            message += " Stage should finish now."

        decision = CandidateDecision(
            accepted=accepted,
            rollback_to_best=rollback_to_best,
            should_finish=self.should_finish,
            message=message,
            evaluation=evaluation,
        )
        console_logger.info(decision.message)
        return decision
