"""Bind a furniture attempt to reconstructible native room-state bytes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.memory.state import build_memory_scene_state

_CHECKPOINT = Path("scene_states/scene_after_furniture/scene_state.json")


def _room_path(scene: Path, entry: dict) -> Path:
    scene = scene.resolve()
    declared = Path(entry["scene_state_path"]).absolute()
    room = declared.resolve()
    if room != declared or not room.is_relative_to(scene) or room == scene:
        raise ValueError("furniture checkpoint room differs from its source scene")
    return room


def _restore(data: bytes, room: Path, expected: dict) -> None:
    from scenesmith.agent_utils.room import RoomScene

    raw = json.loads(data)
    objects = raw.get("objects")
    if (
        not isinstance(objects, dict)
        or not objects
        or any(obj.get("object_id") != key for key, obj in objects.items())
    ):
        raise ValueError("invalid native furniture checkpoint object inventory")
    restored = RoomScene(room_geometry=None, scene_dir=room, room_id=room.name)
    restored.restore_from_state_dict(raw)
    if build_memory_scene_state(restored) != expected:
        raise ValueError(
            "restored furniture checkpoint differs from the stage observation"
        )


def _binding(
    scene: Path, room: Path, digest: str, report: dict, entry: dict, run: str
) -> dict:
    return {
        "room": room.relative_to(scene).as_posix(),
        "original": (room / _CHECKPOINT).relative_to(scene).as_posix(),
        "path": f"scene_expert/placement_evidence/room-{digest}.json",
        "sha256": digest,
        "stage": "furniture",
        "scene": scene.name,
        "run_id": run,
        "prepared_at_epoch": entry["prepared_at_epoch"],
        "report_sha256": report["sha256"],
        "observation_sha256": entry["post_scene_state"]["fingerprint"],
    }


def seal_checkpoint(scene: Path, entry: dict, report: dict, run: str) -> dict:
    """Read the just-saved checkpoint and retain its bytes across stage retries."""
    scene = scene.resolve()
    room = _room_path(scene, entry)
    original = room / _CHECKPOINT
    if original.resolve() != original:
        raise ValueError("unexpected furniture checkpoint location")
    data = original.read_bytes()
    _restore(data, room, entry["post_scene_state"])
    ref = _binding(scene, room, hashlib.sha256(data).hexdigest(), report, entry, run)
    copy = scene / ref["path"]
    try:
        with copy.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if copy.is_symlink() or copy.read_bytes() != data:
            raise ValueError("retained furniture checkpoint differs from its digest")
    return ref


def verify_checkpoint(
    scene: Path, entry: dict, report: dict, run: str, *, latest: bool
) -> None:
    """Reconstruct the signed attempt and check the current save for its latest attempt."""
    room = _room_path(scene, entry)
    ref = entry.get("placement_checkpoint") or {}
    digest = ref.get("sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or ref != _binding(scene, room, digest, report, entry, run)
    ):
        raise ValueError(
            "missing or mismatched same-attempt furniture checkpoint binding"
        )
    path = scene / ref["path"]
    paths = [path, room / _CHECKPOINT] if latest else [path]
    missing = None
    data = None
    for candidate in paths:
        if candidate.resolve() != candidate or (
            candidate.exists() and not candidate.is_file()
        ):
            raise ValueError("unexpected furniture checkpoint location")
        try:
            data = candidate.read_bytes()
        except FileNotFoundError as exc:
            missing = exc
            continue
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(
                "retained or latest on-disk furniture checkpoint bytes changed"
            )
    if missing is not None:
        raise missing
    _restore(data, room, entry["post_scene_state"])
