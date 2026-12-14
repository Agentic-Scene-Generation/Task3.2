"""Private per-arm scene witnesses. No conversations, reasoning or training files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .responses_wire import digest, require, sha


def witness(runtime: Any, phase: str, scene: Any, **data: Any) -> None:
    """Index immutable states in event order. Bundle packaging never walks this tree."""
    if scene is None or not hasattr(runtime, "scope"):
        return
    root = Path(runtime.scope["dir"]) / "private"
    root.mkdir(exist_ok=True, mode=0o700)
    from ..slow_memory.repair_index import snapshot

    if phase == "prefix":
        from .audit import checker

        data["checker"] = checker()
    payload = {
        **snapshot(scene, Path(scene.scene_dir)),
        "room": str(scene.room_id),
        "room_type": getattr(scene, "room_type", None),
        "phase": phase,
        **data,
    }
    raw = json.dumps(
        payload, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    pin = sha(raw)
    path = root / pin
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    require(sha(path.read_bytes()) == pin, "changed state witness")
    with runtime.ledger.transaction() as db:
        runtime.ledger.log(
            db,
            "frame",
            phase=phase,
            pin=pin,
            state=digest(payload["state"]),
            call_id_ref=data.get("call_id"),
            seq=data.get("seq"),
        )


def delivery(checkpoint: Path) -> None:
    """Pin the native final house without inferring physics or passage success."""
    from .provider import current

    rt = current()
    if rt and rt.mode == "astra":
        with rt.ledger.transaction() as db:
            rt.ledger.log(
                db,
                "house",
                sha256=sha(checkpoint.read_bytes()),
                path=str(checkpoint.resolve()),
            )
