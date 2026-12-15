"""CPU rehearsal using a native recorded move, no model calls or production data."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert.qwen4 import restore_check as rc


def test_stop_before_deadline_and_pending() -> None:
    args = [100, [601, 700, 800], 150, 50, 30, 30, 0]
    rc.check_window(*args)
    for i, value in [
        (1, [600, 700, 800]),
        (1, [601, None, 800]),
        (6, 1),
        (4, 29),
        (0, 1797739200),
    ]:
        with pytest.raises(ValueError):
            rc.check_window(*(args[:i] + [value] + args[i + 1 :]))


def _dump(path: Path, data: dict | list) -> str:
    raw = json.dumps(data, allow_nan=False).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_reject_incomplete_or_changed(tmp_path: Path) -> None:
    g = dict(
        scope="audit_only",
        purpose="offline_replay_v1",
        expires=42,
        run_id="cpu",
        files={n: _dump(tmp_path / n, {}) for n in rc.FILES},
    )
    for key, value in [("scope", "training"), ("purpose", "fixture"), ("expires", 1)]:
        with pytest.raises(ValueError):
            rc.read_handoff(tmp_path, dict(g, **{key: value}), 1)
    rc.read_handoff(tmp_path, g, 1)
    _dump(tmp_path / "events.json", [])
    with pytest.raises(ValueError, match="events.json"):
        rc.read_handoff(tmp_path, g, 1)
    _dump(tmp_path / "extra", {})
    with pytest.raises(ValueError, match="membership"):
        rc.read_handoff(tmp_path, g, 1)


def _capture(room: Path, arm: int, frame: dict, cfg: object) -> dict:
    from tests.unit.test_q4_visit import _visible, MOVES
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.scene_expert.slow_memory.repair_fork import restore
    from scenesmith.scene_expert.slow_memory.repair_edits import _objects

    state = frame["state"]
    scene = restore(
        dict(room=room, frames=dict(before=frame), hashes=dict(before=rc._hash(state)))
    )
    tool = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[rc.MOVE]
    row = dict(
        step=0,
        name=rc.MOVE,
        arguments=MOVES[arm],
        call_id=f"move_{arm}",
        before=rc.geometry_digest(_objects(scene)),
    )
    output = asyncio.run(
        tool.on_invoke_tool(
            SimpleNamespace(context=None, tool_call_id=row["call_id"]),
            json.dumps(row["arguments"]),
        )
    )
    row.update(
        receipt=rc._hash(json.loads(output)), after=rc.geometry_digest(_objects(scene))
    )
    public = {k: v for k, v in row.items() if k != "arguments"}
    public["arguments_sha256"] = rc._hash(row["arguments"])
    spec = dict(
        run_id="dry",
        session=["start"],
        seed=42,
        budget=1,
        views=[
            rc._hash(i) for i in _visible()[0]["content"] if i["type"] == "input_image"
        ],
        before=rc._hash(state),
        frame=frame,
        actions=[row],
        public_events=[public],
        tools={rc.MOVE: rc._hash(tool.params_json_schema)},
        accounting=dict(run_id="dry", pending=0, executed=1, budget=1),
    )
    spec["index"] = {
        k: rc._hash(spec[k])
        for k in (
            "frame",
            "views",
            "session",
            "tools",
            "seed",
            "budget",
            "public_events",
        )
    }
    return spec


@pytest.mark.skipif(sys.platform != "linux", reason="requires seccomp")
def test_independent_replays(tmp_path: Path) -> None:
    from tests.unit.test_q4_visit import _native
    from scenesmith.scene_expert.slow_memory.repair_boundaries import asset_hashes
    from scenesmith.scene_expert.slow_memory.repair_edits import _objects

    original = tmp_path / "original"
    scene, cfg = _native(original)
    state = json.loads(json.dumps(scene.to_state_dict()))
    frame = dict(
        state=state,
        assets=asset_hashes(original, state),
        room_id=scene.room_id,
        room_type=scene.room_type,
    )
    runs = []
    for arm in range(2):
        root = tmp_path / str(arm)
        package = root / "approved"
        package.mkdir(parents=True)
        shutil.copytree(original, root / "room")
        spec = _capture(root / "room", arm, frame, cfg)
        assert spec["actions"][0]["before"] == rc.geometry_digest(_objects(scene))
        hashes = {
            k + ".json": _dump(package / (k + ".json"), spec[v])
            for k, v in (
                ("events", "public_events"),
                ("accounting", "accounting"),
                ("evidence_index", "index"),
            )
        }
        pin = _dump(
            root / "grant",
            dict(
                files=hashes,
                purpose="offline_replay_v1",
                scope="audit_only",
                run_id="dry",
                expires=int(time.time()) + 900,
                private=_dump(root / "private", spec),
            ),
        )
        runs.append((root, pin))
    results = []
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "LANG", "OMP_NUM_THREADS")
        if k in os.environ
    }
    env.update(
        HOME=str(tmp_path),
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OPENAI_AGENTS_DISABLE_TRACING="1",
        PYTHONNOUSERSITE="1",
    )
    for i, arm in enumerate((0, 1, 1, 0)):
        root, pin = runs[arm]
        out = tmp_path / f"out_{i}"
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                rc.__name__,
                root / "approved",
                root / "grant",
                root / "room",
                root / "private",
                out,
                pin,
            ],
            check=True,
            timeout=150,
            env=env,
        )
        results.append(json.loads(out.read_bytes()))
        for folder in (original, *(r / "room" for r, _ in runs)):
            assert asset_hashes(folder, state) == frame["assets"]
    assert len({r.pop("pid") for r in results}) == 4
    a, b, c, d = results
    assert a == d and b == c
    assert a["trace"][0]["before"] == b["trace"][0]["before"]
    assert a["trace"][0]["after"] != b["trace"][0]["after"]
    for name in ("session", "views", "tools", "seed", "budget", "frame"):
        assert a["index"][name] == b["index"][name], name
    if output := os.environ.get("WORKER_RESTORE_OUTPUT"):
        with Path(output).open("x") as stream:
            json.dump(
                dict(
                    scope="synthetic_native_move",
                    order="PMMP",
                    copies=2,
                    first_difference=None,
                    results=results,
                    omissions=["model", "true checkpoint", "render", "delivery"],
                ),
                stream,
            )


def test_synthetic_reader_rejects_live_authority_and_broken_session() -> None:
    from scenesmith.scene_expert.qwen4 import audit_b_fixture as reader

    with pytest.raises(ValueError, match="synthetic only"):
        reader.read_fixture(dict(scope="synthetic offline only", approved=True), "M")
    with pytest.raises(ValueError, match="history order"):
        reader._views([dict(role="user", content=[])])
    assert rc.geometry_digest(
        {"a": dict(scale=1.0, pose=[[-0.0]])}
    ) == rc.geometry_digest({"a": dict(scale=1.0, pose=[[0.0]])})
    assert rc.geometry_digest(
        {"a": dict(scale=1.0, pose=[[1e-16]])}
    ) != rc.geometry_digest({"a": dict(scale=1.0, pose=[[0.0]])})
