"""Conservative, sentence-grounded public obligations for the offline floor fork.

The moving noun phrase has a closed grammar. Other objects are frozen. Their
descriptive constraints are carried to delivery, never certified from prose.
"""

from __future__ import annotations

import re
from .oriented import _has
from .responses_wire import digest

# Relations that can be carried through a rigid edit of a *different* object.
# Store the entire original sentence for count, material and other qualifiers.
_CONTEXT = (
    (r"\b(?:positioned )?near\b", "near", "furniture"),
    (r"\bclose to\b", "near", "furniture"),
    (r"\bagainst\b", "against", "furniture"),
    (r"\bunder\b", "under", "furniture"),
    (r"\bside by side\b", "side_by_side", "furniture"),
    (r"\bnext to\b", "beside", "furniture"),
    (r"\babove\b", "above", "wall_mounted"),
    (r"\bhangs on\b", "mounted", "wall_mounted"),
    (r"\bhangs from\b", "mounted", "ceiling_mounted"),
    (r"\b(?:holds|sit on|sitting on)\b", "supports", "manipuland"),
)
# Noun heads, not task codes or private annotations. Longest phrase wins.
_NOUNS = (
    "washing machine",
    "tool chest",
    "ironing board",
    "laundry hamper",
    "box of nails",
    "paint can",
    "hammer",
    "screwdriver",
    "detergent bottle",
    "towels",
    "iron",
    "pegboard",
    "shelf",
    "window",
    "wall",
    "door",
    "ceiling",
    "light",
)
_ARTICLE = r"(?:(?:the|a|an) )?"
_DESCRIPTORS = r"(?:(?:wooden|metal|small|red|blue|green|low|sturdy|gray) )*"


def compile_floor(prompt: str, terms: tuple, objects: dict) -> dict:
    """Resolve the editable dependency cone using only text and observed descriptions."""
    from scenesmith.scenebenchmark_critic.intent_compiler import prompt_catalog

    subject, anchor, alias = terms
    catalog, _, normalized = prompt_catalog(prompt)
    result = dict(
        raw=digest(prompt),
        normalized=normalized,
        obligations=[],
        blocked=[],
        beside=[],
        minimum=None,
        centered=False,
        locked=False,
    )
    noun = re.compile(
        r"\b(?:"
        + "|".join(
            map(re.escape, sorted(set((*_NOUNS, *terms)), key=lambda x: (-len(x), x)))
        )
        + r")\b",
        re.I,
    )
    names = {
        alias.casefold(): anchor,
        subject.casefold(): subject,
        anchor.casefold(): anchor,
    }
    front = re.compile(
        rf"(?:(?:place|position|move|put|locate|keep) )?"
        rf"{_ARTICLE}{_DESCRIPTORS}{re.escape(subject)} "
        r"(?:(?:is |stands |sits )?(?:(?:placed|located|parked|positioned|set) )?)"
        r"(?P<center>centered |centred )?(?:in front of|ahead of) "
        rf"{_ARTICLE}(?:{re.escape(alias)}|{re.escape(anchor)})"
        r"(?: with at least (?P<gap>[0-9]+(?:\.[0-9]+)?) (?:m|meters?|metres?) clearance)?"
        r"(?:,? (?:supporting|holding|carrying) (?:a |the )?(?P<child>[\w -]+))?"
        r"[.!]?",
        re.I,
    )
    index = count = 0
    for key, sentence in catalog.items():
        match = re.compile(r"\s+".join(map(re.escape, sentence.split()))).search(
            prompt, index
        )
        if match is None:
            raise ValueError("unmapped prompt span")
        start, index = match.span()
        heads = [
            (m.start(), m.end(), names.get(m[0].casefold(), m[0].casefold()))
            for m in noun.finditer(sentence)
        ]

        def ids(term: str) -> list:
            return sorted(
                k for k, body in objects.items() if _has(body["description"], term)
            )

        def add(
            relation: str,
            roles: list,
            stage: str,
            status: str,
            reason: str = "",
            *,
            key: str = key,
            start: int = start,
            index: int = index,
        ) -> None:
            result["obligations"].append(
                dict(
                    source=key,
                    span=[start, index],
                    text=prompt[start:index],
                    relation=relation,
                    roles=roles,
                    candidates={r: ids(r) for r in roles},
                    stage=stage,
                    status=status,
                    reason=reason,
                )
            )
            if reason:
                result["blocked"].append(f"{key}/{relation}/{reason}")

        spans = [h[2] for h in heads]
        low = sentence.casefold()
        if re.fullmatch(
            r"(?:do not move|don't move|keep fixed) (?:the )?.+?[.!]?", low
        ):
            if len(spans) == 1 and re.fullmatch(
                r"(?:do not move|don't move|keep fixed) (?:the )?"
                + re.escape(heads and sentence[heads[0][0] : heads[0][1]].casefold())
                + r"[.!]?",
                low,
            ):
                result["locked"] |= spans[0] == subject
                add(
                    "fixed",
                    spans,
                    "furniture",
                    "protect",
                    "" if len(ids(spans[0])) == 1 else "missing_or_ambiguous",
                )
            else:
                add("fixed", spans, "furniture", "unresolved", "unknown_protection")
            continue
        if subject in spans:
            # Parse the whole subject clause, including its left and right dependents.
            parts = re.split(
                r"\s+(?:beside|next to|adjacent to)\s+", sentence, flags=re.I
            )
            primary = front.fullmatch(parts[-1])
            if (
                len(parts) == 2
                and re.fullmatch(
                    rf"(?:{_ARTICLE}{_DESCRIPTORS}[\w ]+ (?:sit|rest|stand) on )?{_ARTICLE}{_DESCRIPTORS}shelf",
                    parts[0],
                    re.I,
                )
                and spans.count(subject) == 1
                and not re.search(
                    r"\b(?:not|never|behind|move|avoid|must)\b", parts[0], re.I
                )
            ):
                targets = ids("shelf")
                add(
                    "beside",
                    [subject, "shelf"],
                    "furniture",
                    "protect",
                    "" if len(targets) == 1 else "missing_or_ambiguous_neighbor",
                )
                result["beside"].extend(targets)
                if " on " in parts[0].casefold():
                    add(
                        "supports",
                        ["shelf", *spans[: spans.index("shelf")]],
                        "manipuland",
                        "deferred",
                    )
            elif len(parts) != 1:
                primary = None
            if not primary or spans.count(subject) != 1 or spans.count(anchor) != 1:
                reason = (
                    "conflicting_direction"
                    if re.search(r"\b(?:behind|not|never)\b", low)
                    else "unparsed_moving_clause"
                )
                add("subject_constraint", spans, "furniture", "unresolved", reason)
                continue
            count += 1
            result["centered"] = bool(primary["center"])
            if primary["gap"]:
                result["minimum"] = float(primary["gap"])
            add("in_front_of", [subject, anchor], "furniture", "repair")
            if result["centered"]:
                add("centered", [subject, anchor], "furniture", "repair")
            if primary["gap"]:
                add("clearance_m", [subject, anchor], "furniture", "repair")
            if child := primary["child"]:
                # Unresolved modifiers, coordinated clauses and attached objects
                # cannot be dismissed as a future placement.
                child = child.casefold()
                known = child in _NOUNS and child not in {
                    "wall",
                    "door",
                    "window",
                    "ceiling",
                }
                add(
                    "supports",
                    [subject, child],
                    "manipuland",
                    "deferred",
                    (
                        "unresolved_load"
                        if not known
                        else "load_requires_joint_motion" if ids(child) else ""
                    ),
                )
            continue
        # A pronoun or a physical restriction with an unbound referent could
        # constrain the moving object. Do not silently project it away.
        if re.search(
            r"\b(it|its|this|that|them|former|latter|other|both|avoid|keep|must|never|not|clearance|path|access|passage|behind|move|block|clear)\b",
            low,
        ) and not re.fullmatch(
            r"(?:a|an|the) [\w ]+ (?:stands|sits) under (?:the |a )?window with (?:an? |the )?\w+ sitting on its surface[.!]?",
            low,
        ):
            add(
                "context",
                spans,
                "furniture",
                "unresolved",
                "possible_moving_dependency",
            )
            continue
        add("description", spans, "delivery", "preserve_text")
        for pattern, rel, stage in _CONTEXT:
            for token in re.finditer(pattern, low):
                left = [r for _, e, r in heads if e <= token.start()]
                right = [r for b, _, r in heads if b >= token.end()]
                if rel == "side_by_side":
                    deps = left[-2:]
                    if "holds" in low[: token.start()]:
                        stage = "manipuland"
                elif rel == "above":
                    deps = right[:2][::-1]
                elif rel == "supports":
                    # Stop at a new predicate coordinated with the original subject.
                    next_clause = re.search(
                        r"\band (?:stands|sits|is|hangs|rests)\b", low[token.end() :]
                    )
                    if next_clause:
                        right = [
                            r
                            for b, _, r in heads
                            if token.end() <= b < token.end() + next_clause.start()
                        ]
                    deps = (
                        left[-2:][::-1]
                        if token[0] == "sitting on"
                        else [*left[-1:], *right]
                    )
                    if token[0] == "sitting on" and len(left) > 2:
                        deps = [left[0], left[-1]]
                else:
                    deps = [*left[-1:], *right[:1]]
                    if " and stands " in low and left:
                        deps = [left[0], *right[:1]]
                    if rel in ("against", "near") and "side by side" in low:
                        deps = [*left[:2], *right[:1]]
                    elif rel == "near" and left and left[-1] == "wall":
                        deps = [left[0], *right[:1]]
                pending = stage != "furniture"
                reason = ""
                if (
                    rel == "side_by_side"
                    and anchor in deps
                    and any(len(ids(r)) != 1 for r in deps)
                ):
                    reason = "missing_or_ambiguous_anchor_peer"
                add(
                    rel, deps, stage, "deferred" if pending else "freeze_others", reason
                )
    if count != 1:
        result["blocked"].append("in_front_of/not_uniquely_resolved")
    return result
