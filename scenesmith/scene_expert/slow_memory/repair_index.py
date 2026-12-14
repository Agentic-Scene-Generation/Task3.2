"""Read-only, preregistered intent and reversible request boundaries."""

from __future__ import annotations

from copy import deepcopy
import json
import re
from pathlib import Path
from typing import Any

from .repair_edits import _digest


def preregister(spec: dict, prompt: str, anchors: dict[str, list[str]]) -> dict:
    """Build immutable-plan metadata without access to the model response."""
    from hashlib import sha256
    from scenesmith.scenebenchmark_critic.intent_compiler import prompt_catalog

    catalog, _, digest = prompt_catalog(prompt)
    result = deepcopy(spec)
    result["prompt_sha256"] = sha256(prompt.encode()).hexdigest()
    if set(anchors) != set(result["semantics"]):
        raise ValueError("incomplete anchor inventory")
    seen = set()
    for alias, rule in result["semantics"].items():
        parts = anchors[alias]
        if (
            not isinstance(parts, list)
            or not parts
            or any(not isinstance(p, str) or not p.strip() for p in parts)
            or len(set(parts)) != len(parts)
        ):
            raise ValueError("invalid source anchors")
        matches = [(key, s) for key, s in catalog.items() if all(p in s for p in parts)]
        if len(matches) != 1 or any(matches[0][1].count(p) != 1 for p in parts):
            raise ValueError("missing or ambiguous source sentence")
        key, sentence = matches[0]
        relation = _digest(rule["predicate"])
        if (key, relation) in seen:
            raise ValueError("duplicate semantic observation")
        seen.add((key, relation))
        rule["spans"] = [sentence]
        rule["grounding"] = dict(
            anchors=list(parts),
            source_id=key,
            normalized_sha256=digest,
            predicate_sha256=relation,
        )
    validate_semantics(result, prompt)
    return result


def preflight_semantics(spec: dict, prompt: str) -> None:
    """Rebuild the signed observation audit using only the selected CSV prompt."""
    validate_semantics(spec, prompt)
    rules = spec["semantics"]
    if not all(isinstance(r.get("grounding"), dict) for r in rules.values()):
        raise ValueError("missing production source audit")
    anchors = {alias: rule["grounding"].get("anchors") for alias, rule in rules.items()}
    if preregister(spec, prompt, anchors) != spec:
        raise ValueError("observation differs from compiler catalog")


def validate_semantics(spec: dict, prompt: str | None = None) -> None:
    """Freeze ordered semantic roles, independently of compiler-generated IDs."""
    from hashlib import sha256

    if set(spec["semantics"]) != set(spec["constraints"]):
        raise ValueError("incomplete semantic inventory")
    if not re.fullmatch("[0-9a-f]{64}", spec["prompt_sha256"]) or (
        prompt is not None
        and sha256(prompt.encode()).hexdigest() != spec["prompt_sha256"]
    ):
        raise ValueError("different semantic prompt")
    for alias, rule in spec["semantics"].items():
        spans = rule["spans"]
        c = rule["predicate"]
        if (
            not isinstance(spans, list)
            or not spans
            or len(set(spans)) != len(spans)
            or any(
                not s.strip()
                or (prompt is not None and s not in " ".join(prompt.split()))
                for s in spans
            )
            or set(c)
            != {
                "stage",
                "relation",
                "strength",
                "source",
                "subjects",
                "targets",
                "groups",
            }
            or (c["stage"], c["strength"], c["source"])
            != ("furniture", "hard", "explicit_prompt")
            or c["relation"] not in ("near", "next_to")
            or c["groups"] != []
            or any(
                type(c[k]["count"]) is not int
                or c[k]["count"] != 1
                or not c[k]["category"]
                for k in ("subjects", "targets")
            )
            or (c["targets"]["category"] in ("door", "window"))
            != (spec["constraints"][alias] == "opening")
        ):
            raise ValueError("invalid ordered semantic predicate")


def bind(spec: dict, contract: dict) -> dict:
    """Never choose a winner between ambiguous matches, even by confidence."""
    result = {}
    rows = contract.get("constraints", [])
    for alias, rule in spec["semantics"].items():
        hits = [
            r.get("constraint_id")
            for r in rows
            if contract.get("prompt_sha256")
            == rule.get("grounding", {}).get("normalized_sha256", spec["prompt_sha256"])
            and r.get("evidence_span") in rule["spans"]
            and {
                k: v
                for k, v in r.items()
                if k
                not in {
                    "constraint_id",
                    "confidence",
                    "evidence_span",
                    "inference_reason",
                }
            }
            == rule["predicate"]
        ]
        result[alias] = (
            hits[0]
            if len(hits) == 1
            and hits[0]
            and sum(r.get("constraint_id") == hits[0] for r in rows) == 1
            else None
        )
    return result


def record(path: Path, data: dict) -> None:
    """A bind or boundary is write-once, including a miss."""
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def candidates(spec: dict, state: dict) -> dict:
    """Observe unique native names conservatively. The critic must confirm the pair."""

    def objects(category: str) -> list:
        def tokens(value):
            return re.findall(r"[^\W_]+", value.casefold()) if isinstance(value, str) else []

        words = tokens(category)
        found = []
        if not words:
            return found
        for oid, obj in state["objects"].items():
            if obj.get("object_type") != "furniture":
                continue
            known = obj.get("verified_category")
            name = tokens(obj.get("name"))
            if known is not None:
                match = tokens(known) == words
            else:
                match = any(name[i : i + len(words)] == words for i in range(len(name)))
            if match:
                found.append(oid)
        return sorted(found)

    def anchors(category: str, kind: str) -> list:
        if kind == "opening":
            return sorted(
                x["opening_id"]
                for x in (state.get("room_geometry") or {}).get("openings", [])
                if x["opening_type"] == category
            )
        return objects(category)

    return {
        alias: [
            objects(rule["predicate"]["subjects"]["category"]),
            anchors(
                rule["predicate"]["targets"]["category"], spec["constraints"][alias]
            ),
        ]
        for alias, rule in spec["semantics"].items()
    }


def first_pair(history: list, alias: str) -> tuple:
    """Each role binds at first visibility. Disappearance, ambiguity or drift vetoes."""
    pair = [None, None]
    for row in history:
        for i, ids in enumerate(row[alias]):
            if len(ids) > 1 or (pair[i] is not None and ids != [pair[i]]):
                raise ValueError("ambiguous or replaced semantic instance")
            if ids:
                pair[i] = ids[0]
    if not all(pair) or pair[0] == pair[1]:
        raise ValueError("no unique semantic pair")
    return tuple(pair)


def snapshot(scene: Any, room: Path) -> dict:
    """Detach nested scene metadata before any tool can mutate it."""
    from .repair_boundaries import asset_hashes

    state = json.loads(json.dumps(scene.to_state_dict(), allow_nan=False))
    return dict(state=state, assets=asset_hashes(room, state))


def delta(before: dict, after: dict) -> dict:
    """Reversible sparse edits, including additions, removals and non-object data."""

    def parts(frame: dict) -> dict:
        return dict(
            objects=frame["state"]["objects"],
            assets=frame["assets"],
            room={k: v for k, v in frame["state"].items() if k != "objects"},
        )

    a, b = parts(before), parts(after)
    changes = {}
    for field, old in a.items():
        new = b[field]
        keys = sorted(
            k
            for k in old.keys() | new.keys()
            if k not in old or k not in new or _digest(old[k]) != _digest(new[k])
        )
        changes[field] = [{k: m[k] for k in keys if k in m} for m in (old, new)]
    return dict(start=_digest(before), end=_digest(after), changes=changes)


def apply(frame: dict, patch: dict, reverse: bool = False) -> dict:
    """Reject a gap in either direction before using a reconstructed frame."""
    a, b = ("end", "start") if reverse else ("start", "end")
    if _digest(frame) != patch[a]:
        raise ValueError("broken request chain")
    result = deepcopy(frame)
    for field, pair in patch["changes"].items():
        target = {
            "room": result["state"],
            "objects": result["state"]["objects"],
            "assets": result["assets"],
        }[field]
        old, new = pair[::-1] if reverse else pair
        for key in old:
            del target[key]
        target.update(deepcopy(new))
    if (
        _digest(result) != patch[b]
        or delta(*((result, frame) if reverse else (frame, result))) != patch
    ):
        raise ValueError("corrupt request delta")
    return result
