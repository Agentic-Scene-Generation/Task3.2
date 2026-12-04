"""Bind a furniture attempt to reconstructible native room-state bytes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.memory.state import build_memory_scene_state

_CHECKPOINT = Path("scene_states/scene_after_furniture/scene_state.json")


def _room_path(scene: Path, entry: dict) -> Path:
    scene = scene.resolve()
    room = Path(entry["scene_state_path"]).resolve(strict=True)
    if not room.is_relative_to(scene) or not room.is_dir():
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
        or ref != _binding(scene, room, digest, report, entry, run)
    ):
        raise ValueError(
            "missing or mismatched same-attempt furniture checkpoint binding"
        )
    path = scene / ref["path"]
    if path.resolve() != path or not path.is_file():
        raise ValueError("missing retained furniture checkpoint")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("retained furniture checkpoint bytes changed")
    original = room / _CHECKPOINT
    if latest and (
        original.resolve() != original
        or not original.is_file()
        or original.read_bytes() != data
    ):
        raise ValueError("latest on-disk furniture checkpoint missing or changed")
    _restore(data, room, entry["post_scene_state"])
