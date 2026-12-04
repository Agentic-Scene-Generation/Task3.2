"""Regression checks for bounded publication under retries and concurrency."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from scenesmith.scene_expert.slow_memory import paired


def test_interruption_before_publication_does_not_spend_a_slot(tmp_path, monkeypatch):
    replace = Path.replace

    def interrupt(source, target):
        if source.name == "identity.json.tmp":
            raise OSError("interrupted before publication")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            paired.reserve_group(tmp_path, "original", 1)
    assert not list(tmp_path.glob("group_*"))
    published = paired.reserve_group(tmp_path, "retry", 1)
    assert published.name == "group_000"
    assert paired.read_json(published / "identity.json") == {"identity": "retry"}


def test_interruption_after_publication_preserves_identity_and_existing_slots(
    tmp_path, monkeypatch
):
    incomplete = tmp_path / "group_000"
    incomplete.mkdir()
    pending = incomplete / "identity.json.tmp"
    pending.write_bytes(b"legacy source work")
    rename = Path.rename

    def interrupt(source, target):
        path = rename(source, target)
        if path.name == "group_001":
            raise RuntimeError("publisher stopped after rename")
        return path

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(RuntimeError, match="after rename"):
            paired.reserve_group(tmp_path, "kept", 3)
    assert pending.read_bytes() == b"legacy source work"
    assert paired.reserve_group(tmp_path, "kept", 3) is None
    assert paired.reserve_group(tmp_path, "different", 3).name == "group_002"


def test_concurrent_publication_deduplicates_and_keeps_the_full_capacity(tmp_path):
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(paired.reserve_group, tmp_path, identity, 4)
            for identity in ("shared", "one", "shared", "two", "three", "shared")
        ]
        published = [future.result(timeout=30) for future in futures]
    assert len([path for path in published if path]) == 4
    assert {
        paired.read_json(path / "identity.json")["identity"]
        for path in tmp_path.glob("group_*")
    } == {"shared", "one", "two", "three"}
