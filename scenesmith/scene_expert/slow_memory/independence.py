"""Derive split units from task, decision input, and observed trajectory identity."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from scenesmith.scene_expert.slow_memory.schemas import DPOPreferencePair

Identity = tuple[str, str]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prefix_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep behavior-visible content and canonicalize tool transport identifiers."""
    prompt = deepcopy(messages)
    identifiers: dict[str, str] = {}
    for message in prompt:
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = [{"type": "text", "text": content}]
        for call in message.get("tool_calls") or []:
            raw_id = call.pop("id", None) or call.get("call_id")
            call.pop("call_id", None)
            if raw_id:
                call["id"] = identifiers.setdefault(raw_id, str(len(identifiers)))
        tool_id = message.get("tool_call_id")
        if isinstance(tool_id, str):
            message["tool_call_id"] = identifiers.setdefault(
                tool_id, str(len(identifiers))
            )
    return prompt


class DecisionIdentities:
    """Hash packaged media once per validation and preserve model input ordering."""

    def __init__(self, dataset_dir: Path) -> None:
        self.root = dataset_dir.resolve()
        self._media: dict[Path, str] = {}

    def _media_digest(self, value: str) -> str:
        path = Path(value)
        resolved = (self.root / path).resolve()
        if path.is_absolute() or not resolved.is_relative_to(self.root):
            raise ValueError(f"image escapes dataset directory: {value!r}")
        if not resolved.is_file():
            raise ValueError(f"missing packaged image: {value!r}")
        if resolved not in self._media:
            digest = _sha256_file(resolved)
            stem = path.stem
            if len(stem) == 64 and all(c in "0123456789abcdef" for c in stem):
                if stem != digest:
                    raise ValueError(f"packaged image digest mismatch: {value!r}")
            self._media[resolved] = digest
        return self._media[resolved]

    def prefix(self, pair: DPOPreferencePair) -> str:
        value = {
            "messages": _prefix_messages(pair.prompt),
            "tools": pair.tools,
            "images": [self._media_digest(image) for image in pair.images],
        }
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def keys(self, pair: DPOPreferencePair) -> set[Identity]:
        prefix = self.prefix(pair)
        claimed_prefix = pair.provenance.get("decision_prefix_sha256")
        if claimed_prefix is not None and claimed_prefix != prefix:
            raise ValueError("decision_prefix_sha256 differs from packaged inputs")
        keys = {
            ("decision_prefix", prefix),
            ("task", pair.task_id),
            ("family", pair.leakage_group),
            ("context", pair.context_hash),
            ("trajectory", pair.chosen_trajectory_id),
            ("trajectory", pair.rejected_trajectory_id),
        }
        fallback_family = pair.provenance.get("source_scenario_family_id")
        if isinstance(fallback_family, str) and fallback_family:
            keys.add(("source_family", fallback_family))
        for side in ("chosen", "rejected"):
            ancestor = pair.provenance.get(f"{side}_original_trajectory_id")
            if isinstance(ancestor, str) and ancestor:
                keys.add(("trajectory", ancestor))
            run = pair.provenance.get(f"{side}_run_id")
            refs = pair.provenance.get(f"{side}_source_refs")
            if isinstance(run, str) and run and isinstance(refs, list):
                keys.update(
                    ("source_event", json.dumps([run, ref]))
                    for ref in refs
                    if isinstance(ref, str) and ref
                )
        return {(kind, value) for kind, value in keys if value.strip()}


def connected_indices(rows: list[set[Identity]]) -> list[list[int]]:
    """Keep transitive overlap in a single split and count it only once."""
    parents = list(range(len(rows)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first_by_key: dict[Identity, int] = {}
    for index, keys in enumerate(rows):
        for key in sorted(keys):
            left, right = sorted(
                (root(index), root(first_by_key.setdefault(key, index)))
            )
            parents[right] = left
    groups: dict[int, list[int]] = {}
    for index in range(len(rows)):
        groups.setdefault(root(index), []).append(index)
    return list(groups.values())
