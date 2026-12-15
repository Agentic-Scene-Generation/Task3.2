"""Conservative, sentence-grounded public obligations for the offline floor fork.

The moving noun phrase has a closed grammar. Other objects are frozen. Their
descriptive constraints are carried to delivery, never certified from prose.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class References:
    """Shared sentence catalog with raw offsets and observation-bound role mentions."""

    prompt: str
    terms: tuple
    normalized: str
    clauses: dict
    candidates: dict
    mentions: list
    blocked: list

    def ids(self, name: str) -> list:
        return self.candidates.get(name, [])


def resolve(prompt: str, terms: tuple, objects: dict) -> References:
    """Expand only uniquely grounded definite mentions, including forward references."""
    from scenesmith.scenebenchmark_critic.intent_compiler import prompt_catalog

    subject, anchor, alias = terms
    catalog, _, normalized = prompt_catalog(prompt)
    roles = (subject, anchor)
    aliases = {}
    for term in roles:
        for name in {term, term.split()[-1]}:
            aliases.setdefault(name.casefold(), set()).add(term)
    aliases.setdefault(alias.casefold(), set()).add(anchor)
    names = set(_NOUNS) | set(aliases)
    noun = re.compile(
        r"\b(?:"
        + "|".join(map(re.escape, sorted(names, key=lambda x: (-len(x), x))))
        + r")\b",
        re.I,
    )
    ids = {
        term: sorted(
            k for k, body in objects.items() if _has(body["description"], term)
        )
        for term in names | set(roles)
    }
    mentions, blocked, clauses = [], [], {}
    indefinite = {term: 0 for term in roles}
    tokens = iter(re.finditer(r"\S+", prompt))
    for key, sentence in catalog.items():
        # Map offsets through the compiler's whitespace normalization.
        offsets = {}
        for word in re.finditer(r"\S+", sentence):
            raw = next(tokens)
            if raw[0] != word[0]:
                raise ValueError("unmapped prompt span")
            offsets.update(
                (word.start() + i, raw.start() + i) for i in range(len(raw[0]))
            )
        start, end = offsets[0], offsets[len(sentence) - 1] + 1
        heads, parts = [], []
        pos = size = 0
        for m in noun.finditer(sentence):
            word = m[0].casefold()
            choices = aliases.get(word, {word})
            term = next(iter(choices)) if len(choices) == 1 else word
            options = set(ids[word])
            if word in aliases:
                for role in choices:
                    options.update(ids[role])
                prefix = sentence[: m.start()].casefold()
                definite = re.search(rf"\bthe {_DESCRIPTORS}$", prefix) is not None
                reason = ""
                if (
                    len(choices) != 1
                    or len(options) != 1
                    or sorted(options) != ids[term]
                ):
                    reason = "ambiguous_reference"
                elif word != term.casefold() and (
                    not definite or not _has(prompt, term)
                ):
                    reason = "unparsed_indefinite_reference"
                elif re.search(rf"\b(?:a|an) {_DESCRIPTORS}$", prefix):
                    indefinite[term] += 1
                    if indefinite[term] > 1:
                        reason = "ambiguous_introduction"
                if reason:
                    blocked.append(f"{key}/{word}/{reason}")
                lo, hi = offsets[m.start()], offsets[m.end() - 1] + 1
                mentions.append(
                    dict(
                        source=key,
                        span=[lo, hi],
                        text=prompt[lo:hi],
                        roles=sorted(choices),
                        candidates=sorted(options),
                        resolved=None if reason else term,
                    )
                )
                if reason:
                    term = word
            parts.extend([sentence[pos : m.start()], term])
            size += m.start() - pos
            heads.append((size, size + len(term), term))
            size += len(term)
            pos = m.end()
        parts.append(sentence[pos:])
        clauses[key] = (sentence, "".join(parts), heads, start, end)
    return References(prompt, tuple(terms), normalized, clauses, ids, mentions, blocked)


def compile_floor(
    prompt: str, terms: tuple, objects: dict, *, refs: References | None = None
) -> dict:
    """Intersect the editable obligations before sampling any candidate."""
    subject, anchor, alias = terms
    refs = refs or resolve(prompt, terms, objects)
    if refs.prompt != prompt or refs.terms != tuple(terms):
        raise ValueError("reference drift")
    ids = refs.ids
    result = dict(
        raw=digest(prompt),
        normalized=refs.normalized,
        references=refs.mentions,
        obligations=[],
        blocked=list(refs.blocked),
        beside=[],
        minimum=None,
        centered=False,
        locked=False,
    )
    clearance = re.compile(
        rf"the {re.escape(subject)} has at least (?P<gap>[0-9]+(?:\.[0-9]+)?) "
        rf"(?:m|meters?|metres?) clearance from the {re.escape(anchor)}[.!]?",
        re.I,
    )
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
    count = 0
    for key, (_, sentence, heads, start, index) in refs.clauses.items():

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
            if gap := clearance.fullmatch(sentence):
                result["minimum"] = max(result["minimum"] or 0.0, float(gap["gap"]))
                add("clearance_m", [subject, anchor], "furniture", "repair")
                continue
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
            result["centered"] |= bool(primary["center"])
            if primary["gap"]:
                result["minimum"] = max(result["minimum"] or 0.0, float(primary["gap"]))
            add("in_front_of", [subject, anchor], "furniture", "repair")
            if primary["center"]:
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
            r"\b(it|its|this|that|them|former|latter|other|both|avoid|keep|must|never|not|clearance|path|access|passage|behind|move|block|clear|in front of|ahead of)\b",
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
    if not count:
        result["blocked"].append("in_front_of/not_uniquely_resolved")
    return result
