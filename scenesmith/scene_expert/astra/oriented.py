"""B-only oriented furniture semantics. Never reinterpret an opening-distance plan."""

from __future__ import annotations

import csv
import math
import re
import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .obligations import References
from pathlib import Path

from scenesmith.scene_expert.memory.evidence import (
    constraint_observation,
    selected_pair,
)
from scenesmith.scene_expert.memory.schemas import SpatialRelationMemory
from scenesmith.scene_expert.slow_memory import repair_index
from scenesmith.scenebenchmark_critic.intent_schema import (
    canonical_selector_category as category,
)
from scenesmith.scenebenchmark_critic.relation_registry import relation_spec
from .responses_wire import digest, require, sha

VERSION = "oriented_furniture.v2"
PROTECTIONS = {"collision", "door", "inside", "passage", "support", "group"}
_ALIASES = {"workbench": {"bench"}}


def _has(name: str, term: str) -> bool:
    # The category normalizer can collapse a complete sentence to its final noun.
    # Match lexical boundaries first and canonicalize the noun phrase alone.
    tokens = re.findall(r"[^\W_]+", name.casefold())
    words = category(term).split("_")
    return any(tokens[i : i + len(words)] == words for i in range(len(tokens)))


def register(
    prompt: str,
    subject: str,
    target: str,
    anchor_phrase: str,
    *,
    offline: bool = False,
    refs: References | None = None,
) -> dict:
    """Resolve a single ordered phrase against the real compiler sentence catalog."""
    from scenesmith.scenebenchmark_critic.intent_compiler import prompt_catalog

    registry = relation_spec("in_front_of")
    require(
        (registry.earliest_stage, registry.target_arity) == ("furniture", 1),
        "registry drift",
    )
    s, t = category(subject), category(target)
    require(s and t and s != t and not {s, t} & {"door", "window"}, "invalid roles")
    if refs is not None:
        require(
            offline
            and refs.prompt == prompt
            and refs.terms == (subject, target, anchor_phrase),
            "unbound references",
        )
        catalog = {key: row[1] for key, row in refs.clauses.items()}
        normalized = refs.normalized
    else:
        catalog, _, normalized = prompt_catalog(prompt)
    matches = []
    for key, sentence in catalog.items():
        text = sentence.lower()
        phrase = "in front of"
        if offline and phrase not in text and "ahead of" in text:
            phrase = "ahead of"
        before, sep, after = text.partition(phrase)
        if sep and _has(before, s) and _has(after, t if refs else anchor_phrase):
            require(
                phrase not in after
                and not _has(after, s)
                and not _has(before, t if refs else anchor_phrase),
                "ambiguous phrase",
            )
            matches.append((key, refs.clauses[key][0] if refs else sentence))
    require(
        (bool(matches) if refs else len(matches) == 1)
        and _has(prompt, t)
        and category(anchor_phrase) in {t, *_ALIASES.get(t, set())},
        "unbound ordered phrase",
    )
    key, sentence = matches[0]

    def role(c: str) -> dict:
        from scenesmith.scenebenchmark_critic.intent_schema import IntentSelector

        return IntentSelector(category=c, count=1, quantifier="exactly").model_dump(
            exclude_none=True
        )

    predicate = dict(
        stage="furniture",
        strength="hard",
        source="explicit_prompt",
        relation="in_front_of",
        subjects=role(s),
        targets=role(t),
        groups=[],
    )
    rule = dict(
        predicate=predicate,
        spans=[raw for _, raw in matches],
        grounding=dict(
            source_id=key,
            normalized_sha256=normalized,
            predicate_sha256=digest(predicate),
        ),
    )
    return dict(
        version=VERSION,
        prompt_sha256=sha(prompt.encode()),
        anchor_phrase=anchor_phrase,
        semantics={"primary": rule},
        constraints={"primary": "furniture"},
    )


def source(
    path: Path, case: str, subject: str, target: str, anchor_phrase: str
) -> tuple[dict, dict]:
    """Audit actual CSV clause direction and cardinality without passing labels to the model."""
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    import io

    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    found = []
    start = 1
    for row in reader:
        if row["ID"] == case:
            found.append((row, b"".join(lines[start : reader.line_num])))
        start = reader.line_num
    require(len(found) == 1, "missing or duplicate row")
    row, raw = found[0]
    require(
        row["Difficulty"] == "hard"
        and row["SceneScope"] == "single_room"
        and int(case) > 100,
        "source scope",
    )

    def clauses(name: str) -> list:
        return [c.strip().split(",") for c in row[name].split(";") if c.strip()]

    for term in (subject, target):
        require(
            [r[:2] for r in clauses("ObjCount") if category(r[2]) == category(term)]
            == [["eq", "1"]],
            "not unique",
        )
    require(
        sum(
            len(r) == 6
            and r[:2] == ["eq", "1"]
            and r[2] in ("front", "in_front", "in_front_of")
            and r[3] == "0"
            and category(r[4]) == category(target)
            and category(r[5]) == category(subject)
            for r in clauses("OORel")
        )
        == 1,
        "ordered label",
    )
    spec = register(row["Description"], subject, target, anchor_phrase)
    return spec, dict(
        namespace="sceneeval500",
        case_id=case,
        dataset_sha256=sha(data),
        raw_row_sha256=sha(raw),
        row_sha256=digest(row),
        prompt_sha256=spec["prompt_sha256"],
        counts={
            name: len(clauses(name))
            for name in ("ObjCount", "ObjAttr", "OORel", "OARel")
        },
    )


def endpoints(spec: dict) -> tuple:
    row = spec["semantics"]["primary"]["predicate"]
    return row["subjects"]["category"], row["targets"]["category"]


def observation_contract(prompt: str, task: object, existing: dict) -> dict:
    """Ground a private observation when the optional benchmark critic is off.

    Only the public text and the live TaskCompiler inventory are inputs. Never
    repair a present contract, consult registration or inject this into a brief.
    Unsupported readings remain empty for the ordinary strict bind to reject.
    """
    if existing or getattr(task, "compiler_status", None) != "ok":
        return existing
    from scenesmith.scenebenchmark_critic.intent_compiler import prompt_catalog
    from scenesmith.scenebenchmark_critic.intent_schema import (
        IntentContract,
        IntentRelation,
        IntentSelector,
    )
    from .obligations import _DESCRIPTORS

    catalog, normalized, pin = prompt_catalog(prompt)
    text = " ".join(prompt.casefold().split())
    cue = "in front of"
    if text.count(cue) != 1:
        return {}
    names = [category(name) for name in task.required_large_objects]
    forms: dict[str, list[str]] = {}
    for name in names:
        for term in {name, *_ALIASES.get(name, set())}:
            forms.setdefault(term.replace("_", " "), []).append(name)
    if not forms:
        return {}
    noun = "|".join(map(re.escape, sorted(forms, key=len, reverse=True)))
    pattern = re.compile(
        rf"\b(?P<s>{noun})\s+(?:is )?(?:placed |parked |positioned |sits |stands )?"
        rf"(?:directly )?{cue} (?:the |a |an ){_DESCRIPTORS}(?P<t>{noun})\b"
    )
    matches = [
        (sentence, m)
        for sentence in catalog.values()
        for m in pattern.finditer(sentence.casefold())
        if not re.search(r"\b(?:not|never|no|avoid|or|without)\b", sentence, re.I)
    ]
    if len(matches) != 1:
        return {}
    sentence, match = matches[0]
    roles = []
    for side in ("s", "t"):
        term = match[side]
        if len(forms[term]) != 1:
            return {}
        name = forms[term][0]
        full = name.replace("_", " ")
        # Require one singular introduction. All other references, including
        # short forms, must be definite. Reject plural or unparsed mentions.
        variants = "|".join(map(re.escape, [full, *_ALIASES.get(name, set())]))
        introductions = []
        for mention in re.finditer(rf"\b(?:{variants})(?:es|s)?\b", text):
            prefix = text[: mention.start()]
            if mention[0] == full and re.search(rf"\b(?:a|an|one) {_DESCRIPTORS}$", prefix):
                introductions.append(mention.start())
            elif mention[0] not in {full, *_ALIASES.get(name, set())} or not re.search(
                rf"\bthe {_DESCRIPTORS}$", prefix
            ):
                return {}
        if len(introductions) != 1:
            return {}
        roles.append(IntentSelector(category=name, count=1, quantifier="exactly"))
    if roles[0] == roles[1]:
        return {}
    row = IntentRelation(
        constraint_id="public_front_" + pin[:16],
        relation="in_front_of",
        source="explicit_prompt",
        stage="furniture",
        subjects=roles[0],
        targets=roles[1],
        evidence_span=sentence,
    )
    return IntentContract(
        prompt=normalized, prompt_sha256=pin, constraints=[row]
    ).model_dump(exclude_none=True)


def bind(spec: dict, prompt: str, contract: dict) -> str:
    """Require an exact, unique compilation. Empty deterministic compilation abstains."""
    require(
        spec == register(prompt, *endpoints(spec), spec["anchor_phrase"]),
        "changed registration",
    )
    cid = repair_index.bind(spec, contract)["primary"]
    require(cid, "absent or ambiguous compiled predicate")
    row = next(c for c in contract["constraints"] if c["constraint_id"] == cid)
    for side in ("subjects", "targets"):
        require(type(row[side]["count"]) is int, "invalid count")
    return cid


def candidates(spec: dict, state: dict) -> dict:
    """Match trusted category first. Otherwise use whole canonical noun phrases."""
    require(spec["version"] == VERSION, "unknown observation version")

    def match(term: str) -> list:
        result = []
        for oid, obj in state["objects"].items():
            if obj.get("object_type") != "furniture":
                continue
            known = obj.get("verified_category")
            if category(known) == term if known else _has(obj.get("name", ""), term):
                result.append(oid)
        return sorted(result)

    return {"primary": [match(t) for t in endpoints(spec)]}


def relative(subject: list, anchor: list, front: list) -> tuple[float, float]:
    """Public frame coordinates for action description only."""
    require(
        all(
            isinstance(p, (tuple, list))
            and len(p) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in p)
            for p in (subject, anchor, front)
        ),
        "missing pose",
    )
    require(math.isclose(math.hypot(*front), 1, abs_tol=1e-6), "untrusted axis")
    x, y = (a - b for a, b in zip(subject, anchor))
    u, v = front
    return x * u + y * v, y * u - x * v


def native(
    report: dict, spec: dict, prompt: str, pair: tuple, public_front: list
) -> dict:
    """Join all core results for the signed constraint and reject contrary readings."""
    contract = report["case_pack"]["intent_contract"]
    cid = bind(spec, prompt, contract)
    rule = next(c for c in contract["constraints"] if c["constraint_id"] == cid)
    rows = [
        r
        for r in report["results"]
        if r.get("evidence", {}).get("intent_constraint", {}).get("constraint_id")
        == cid
        and r.get("scoring_tier") == "core"
        and not str(r.get("check_id", "")).startswith("intent_execution__")
    ]
    require(len(rows) == 1, "ambiguous core checks")
    r = rows[0]
    check = constraint_observation(r, rule, "furniture")
    require(
        r["evidence"]["intent_constraint"] == rule
        and r["relation_type"] == "front_axis_alignment"
        and r["metric"] == "functional_dependency"
        and r["evaluation_source"] == "scenesmith_intent_contract"
        and check["evaluation_state"] == "evaluated"
        and selected_pair(check) == pair,
        "unverified native pair",
    )
    diag = r["diagnostics"]
    require(diag["target_id"] == pair[1], "mismatched anchor")
    axis = diag["target_front_xy"]
    relative([0, 0], [0, 0], axis)
    relative([0, 0], [0, 0], public_front)
    require(
        all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(axis, public_front)),
        "public axis mismatch",
    )
    relation = SpatialRelationMemory(
        relation_type="in_front_of",
        subject_role=endpoints(spec)[0],
        target_role=endpoints(spec)[1],
        evidence_source="critic",
        evidence_ref=cid,
        verification_status="verified_" + check["label"],
        verification_evidence=[check],
    )
    relation.claim_hash = relation.current_claim_hash()
    require(
        relation.has_verified_geometry or relation.has_verified_failure,
        "inconclusive relation",
    )
    return relation.model_dump(mode="json")


def assess(event: dict) -> dict:
    """Classify a complete observed reply without selecting an intermediate tool winner."""
    try:
        return _assess(event)
    except (
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AttributeError,
        OSError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ):
        return {"credit": "unknown", "Y": 0}


def _assess(e: dict) -> dict:
    from .audit import verify

    verify(e)
    spec = e["spec"]
    frames = e["frames"]
    phases = [f["phase"] for f in frames]
    idx = phases.index("before")
    runner = phases.index("runner")
    adopted = phases.index("adopted")
    require(
        [p for p in phases if p not in ("prior", "step", "subsequent")]
        == ["before", "runner", "adopted", "returned", "furniture", "final"]
        and runner - idx == len(e["calls"]),
        "incomplete timeline",
    )
    require(
        e["complete"] is True
        and type(e["scene_passed"]) is bool
        and e["prior_complete"] is True
        and e["guards"]
        and PROTECTIONS <= set(e["guards"]),
        "incomplete review",
    )
    ids = [candidates(spec, r["state"]) for r in frames]
    pair = repair_index.first_pair(ids, "primary")
    require(ids[idx]["primary"][1] == [pair[1]], "anchor not yet visible")
    checks = []
    protections = set()
    damaged = False
    for n, frame in enumerate(frames):
        flags = frame["protected"]
        require(
            set(flags) == set(e["guards"])
            and all(type(v) is bool for v in flags.values()),
            "unknown protection",
        )
        passed = {k for k, v in flags.items() if v}
        if n > 0:
            damaged |= not protections <= passed
        protections |= passed
        if any(not role for role in ids[n]["primary"]):
            require(n < runner, "missing endpoint")
            checks.append(None)
            continue
        require(frame["front_visible"] is True, "unobservable anchor")
        checks.append(native(frame["report"], spec, e["prompt"], pair, frame["front"]))
    ok = [c and c["verification_status"] == "verified_pass" for c in checks]
    require(
        all(checks[runner:]) and frames[idx]["front_visible"] is True,
        "missing evidence",
    )
    require(
        e["review"]["adopted"] is ok[adopted]
        and e["review"]["final"] is ok[-1]
        and e["review"]["damage"] is damaged,
        "unresolved blind review",
    )
    y = int(ok[adopted] and ok[-1] and not damaged)
    actions = e["calls"]
    require(
        actions
        and len({c["call_id"] for c in actions}) == len(actions)
        and all(c["call_id"] and c["returned"] is True for c in actions),
        "missing tool result",
    )

    def positions(frame: dict) -> dict:
        return {
            obj["id"]: obj
            for obj in frame["report"]["case_pack"]["scene_geometry"]["objects"]
        }

    before, after = positions(frames[idx]), positions(frames[runner])

    def location(objects: dict, key: str) -> list:
        return objects[key]["bbox_world"]["center"][:2]

    offset = relative(
        location(after, pair[0]), location(after, pair[1]), frames[idx]["front"]
    )
    require(
        frames[idx]["state"]["objects"][pair[1]]["transform"]
        == frames[runner]["state"]["objects"][pair[1]]["transform"]
        and frames[idx]["front"] == frames[runner]["front"],
        "changed anchor",
    )
    previous = (
        relative(
            location(before, pair[0]), location(before, pair[1]), frames[idx]["front"]
        )
        if pair[0] in before
        else None
    )
    if damaged:
        return dict(credit="damage", Y=0)
    if (
        e["rollback"] is not False
        or e["controller"] is not False
        or e["next_writer"] is not None
        or e["actor"] != "designer"
        or previous == offset
    ):
        return dict(credit="non_model", Y=y)
    require(
        e["action_replay"]
        == digest([actions, frames[idx]["state"], frames[runner]["state"]])
        and e["proposal_matches_execution"] is True,
        "proposal/transform mismatch",
    )
    if ok[idx]:
        return dict(credit="maintained" if all(ok[idx:]) else "lost", Y=y)
    if not ok[runner]:
        return dict(credit="non_model" if any(ok[runner + 1 :]) else "failure", Y=y)
    if not all(ok[runner:]):
        return dict(credit="lost", Y=y)
    if any(ok[:idx]):
        return dict(credit="restored", Y=y)
    label = "first_placement" if previous is None else "net_repair"
    return dict(
        credit=label,
        Y=y,
        relation=checks[-1],
        pair=pair,
        previous=previous,
        offset=offset,
        checks=[digest(c) for c in checks],
        proposal=digest(actions),
        execution=e["action_replay"],
    )
