"""Disconnected, audit-only readback. Never import a client or run code from a package."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

FILES = {"events.json", "accounting.json", "evidence_index.json"}
MOVE = "move_furniture_tool"


def _check(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def _hash(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def geometry_digest(objects: dict) -> str:
    """Canonicalize only signed zero. Do not round nonzero coordinates."""
    return _hash(
        {
            key: dict(
                scale=row["scale"],
                pose=[[0.0 if x == 0 else x for x in line] for line in row["pose"]],
            )
            for key, row in objects.items()
        }
    )


def disconnect() -> None:
    """Install an inherited, synchronized Linux syscall filter before opening inputs."""
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    _check(bool(ctx.value), "seccomp unavailable")
    try:
        _check(lib.seccomp_attr_set(ctx, 4, 1) == 0, "seccomp TSYNC")
        for name in (
            b"socket",
            b"connect",
            b"bind",
            b"listen",
            b"accept",
            b"accept4",
            b"io_uring_setup",
            b"io_uring_enter",
        ):
            number = lib.seccomp_syscall_resolve_name(name)
            _check(
                number >= 0
                and lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0) == 0,
                "seccomp rule",
            )
        _check(lib.seccomp_load(ctx) == 0, "seccomp load")
    finally:
        lib.seccomp_release(ctx)
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            socket.socket(family).close()
        except PermissionError as exc:
            _check(exc.errno == errno.EPERM, "unexpected socket error")
        else:
            raise RuntimeError("network isolation failed")


def read_handoff(root: Path, grant: dict, now: int) -> dict:
    """Read a flat, independently allowlisted package. No recursive references."""
    from ..astra.responses_wire import parse

    _check(
        grant["purpose"] == "offline_replay_v1"
        and grant["scope"] == "audit_only"
        and type(grant["expires"]) is int
        and now < grant["expires"]
        and bool(grant["run_id"]),
        "missing or expired audit authority",
    )
    _check(
        not root.is_symlink()
        and set(grant["files"]) == FILES
        and {p.name for p in root.iterdir()} == FILES,
        "package membership",
    )
    data = {}
    for name in sorted(FILES):
        path = root / name
        _check(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_nlink == 1
            and path.stat().st_size <= 16 << 20,
            "unsafe package member",
        )
        raw = path.read_bytes()
        _check(hashlib.sha256(raw).hexdigest() == grant["files"][name], name)
        data[name] = parse(raw)
    return data


def check_window(
    now: int,
    deadlines: list[int],
    worst: int,
    save: int,
    remaining: int,
    reserved: int,
    pending: int,
) -> None:
    """Refuse unknown caps, unresolved calls and equality at the closing boundary."""
    _check(
        len(deadlines) == 3
        and all(
            type(x) is int and x > 0
            for x in [now, *deadlines, worst, save, remaining, reserved]
        )
        and type(pending) is int
        and pending == 0
        and remaining >= reserved
        and now + worst + save + 300 < min(*deadlines, 1797739200),
        "closed",
    )


async def replay(room: Path, spec: dict, scratch: Path) -> list[dict]:
    """Verify recorded moves against an independent native restore, in order."""
    import numpy as np
    from hydra import compose, initialize_config_dir
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from ..slow_memory.repair_boundaries import asset_hashes
    from ..slow_memory.repair_edits import _digest, _objects
    from ..slow_memory.repair_fork import restore

    frame = spec["frame"]
    state = frame["state"]
    for row in [state["room_geometry"] or {}, *state["objects"].values()]:
        for field in ("geometry_path", "sdf_path"):
            if row.get(field):
                path = room / row[field]
                _check(
                    path.resolve(strict=True).is_relative_to(room.resolve()),
                    "asset escape",
                )
    _check(
        spec["actions"] and len(spec["actions"]) <= spec["budget"],
        "empty or over budget",
    )
    random.seed(spec["seed"])
    np.random.seed(spec["seed"])
    trial = restore(
        dict(room=room, frames=dict(before=frame), hashes=dict(before=spec["before"]))
    )
    trial.scene_dir = scratch
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[3] / "configurations"),
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    tool = FurnitureTools(scene=trial, asset_manager=None, cfg=cfg).tools[MOVE]
    _check(spec["tools"] == {MOVE: _hash(tool.params_json_schema)}, "registered tools")
    seen = set()
    trace = []
    for i, row in enumerate(spec["actions"]):
        prefix = f"step {i}: "
        call = row["call_id"]
        _check(
            type(row["step"]) is int
            and row["step"] == i
            and row["name"] == MOVE
            and isinstance(call, str)
            and call
            and call not in seen,
            prefix + "identity",
        )
        seen.add(call)
        before = geometry_digest(_objects(trial))
        _check(before == row["before"], prefix + "before")
        result = json.loads(
            await tool.on_invoke_tool(
                SimpleNamespace(context=None, tool_call_id=call),
                json.dumps(row["arguments"], allow_nan=False),
            )
        )
        _check(
            result.get("success") is True
            and not result.get("error")
            and result["object_id"] == row["arguments"]["object_id"]
            and _hash(result) == row["receipt"],
            prefix + "receipt",
        )
        objects = _objects(trial)
        after = geometry_digest(objects)
        _check(
            before != after
            and set(objects) == set(state["objects"])
            and after == row["after"],
            prefix + "objects or geometry",
        )
        trace.append(dict(step=i, before=before, after=after, receipt=row["receipt"]))
    _check(
        asset_hashes(room, state) == frame["assets"]
        and _digest(state) == spec["before"],
        "source drift",
    )
    return trace


def main() -> None:
    """Run in a fresh private process. The caller supplies an external approval digest."""
    parser = argparse.ArgumentParser()
    for name in ("package", "grant", "room", "private", "result"):
        parser.add_argument(name, type=Path)
    parser.add_argument("authority")
    args = parser.parse_args()
    disconnect()
    from ..astra.responses_wire import parse

    raw = args.grant.read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == args.authority, "authority digest")
    grant = parse(raw)
    data = read_handoff(args.package, grant, int(time.time()))
    private = args.private.read_bytes()
    _check(hashlib.sha256(private).hexdigest() == grant["private"], "private state")
    spec = parse(private)
    _check(
        spec["run_id"] == grant["run_id"]
        and spec["session"]
        and len(set(spec["views"])) == len(spec["views"]) == 2,
        "identity or views",
    )
    _check(
        data["events.json"] == spec["public_events"]
        and data["accounting.json"] == spec["accounting"]
        and data["evidence_index.json"] == spec["index"],
        "private mapping",
    )
    _check(
        spec["public_events"]
        == [
            {k: a[k] for k in ("step", "call_id", "name", "before", "after", "receipt")}
            | {"arguments_sha256": _hash(a["arguments"])}
            for a in spec["actions"]
        ],
        "event order or action mapping",
    )
    _check(
        spec["accounting"]
        == dict(
            run_id=spec["run_id"],
            pending=0,
            executed=len(spec["actions"]),
            budget=spec["budget"],
        )
        and spec["index"]
        == {
            k: _hash(spec[k])
            for k in (
                "frame",
                "views",
                "session",
                "tools",
                "seed",
                "budget",
                "public_events",
            )
        },
        "index or usage",
    )
    with tempfile.TemporaryDirectory() as scratch:
        trace = asyncio.run(replay(args.room, spec, Path(scratch)))
    _check(int(time.time()) < grant["expires"], "expired during replay")
    with args.result.open("x", encoding="utf-8") as stream:
        json.dump(
            dict(
                audit_only=True,
                trainable=0,
                requests=0,
                network="seccomp",
                index=spec["index"],
                trace=trace,
                pid=os.getpid(),
            ),
            stream,
        )


if __name__ == "__main__":
    main()
