"""Verify one ordered native furniture reply. No inferred decisions or per-move credit."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import numpy as np

from .repair_edits import _digest, _json_object, _objects, action_outcome
from .repair_event import _require
from .repair_index import apply

MOVE = "move_furniture_tool"


def _identity(frame: dict, oid: str) -> tuple:
    obj = frame["state"]["objects"][oid]
    mesh, sdf = obj["geometry_path"], obj.get("sdf_path")
    _require(mesh and obj["object_id"] == oid, "missing moved object")
    return (
        _digest({k: v for k, v in obj.items() if k != "transform"}),
        frame["assets"][mesh],
        frame["assets"][sdf] if sdf else None,
    )


def _frame(frame: dict) -> dict:
    return {k: frame[k] for k in ("state", "assets")}


def checked_steps(sample: dict, calls: list, execution_trace: list) -> list:
    """Reconstruct intermediate states from sealed edits and the independent reply cut."""
    from .repair_credit import _matches_edit

    (reply,) = sample["calls"]
    did = sample["decision_id"]
    rid = reply["request_id"]
    ids = [a["id"] for a in calls]
    _require(
        did
        and rid
        and reply["decision_id"] == did
        and len(ids) == len(set(ids)) == len(execution_trace) >= 1
        and all(isinstance(i, str) and i for i in ids)
        and all(a["name"] == MOVE for a in calls)
        and sample["overlap"] is False
        and sample["completed"] == ids
        and _digest(calls) == _digest(reply["actions"])
        and _digest(execution_trace) == _digest(sample["edits"]),
        "not one complete ordered move reply",
    )
    frames = sample["frames"]
    frame = _frame(frames["before"])
    steps = []
    for i, (action, edit) in enumerate(zip(calls, execution_trace, strict=True)):
        row = edit["witness"]
        step = row["step"]
        result = sample["results"][did, action["id"]]
        _require(
            step["request_id"] == rid
            and step["ordinal"] == i
            and step["input_sha256"]
            == _digest([action["id"], MOVE, action["arguments"]])
            and step["result_sha256"] == _digest(_json_object(result))
            and row["decision_id"] == did
            and _digest(edit["action"]) == _digest(action)
            and action_outcome(action, result, row)
            == edit["status"]
            == "verified_edit",
            "missing, failed or mismatched move",
        )
        after = apply(frame, step["patch"])
        oid = action["arguments"]["object_id"]
        _require(
            _matches_edit(dict(before=frame, runner=after), edit)
            and _identity(frame, oid) == _identity(after, oid)
            and not any(step["patch"]["changes"]["room"]),
            "unexplained state change",
        )
        steps.append((after, _json_object(result)))
        frame = after
    _require(
        _digest(frame) == _digest(_frame(frames["runner"])), "wrong reply endpoint"
    )
    return steps


def supported_group(sample: dict, pair: tuple) -> bool:
    """Exclude missing evidence and changed identities before requesting native review."""
    try:
        (reply,) = sample["calls"]
        calls = reply["actions"]
        if len(calls) < 2:
            return False  # Keep the existing single-move credit path distinct.
        checked_steps(sample, calls, sample["edits"])
        moved = {a["arguments"]["object_id"] for a in calls}
        frames = sample["frames"]
        return bool(moved.intersection(pair)) and all(
            _identity(frames[k], oid) == _identity(frames["before"], oid)
            for oid in moved
            for k in ("adopted", "returned", *sample.get("subsequent", []))
        )
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        return False


def _same_poses(actual: dict, expected: dict) -> bool:
    return actual.keys() == expected.keys() and all(
        actual[k]["scale"] == expected[k]["scale"]
        and np.allclose(actual[k]["pose"], expected[k]["pose"], rtol=0, atol=1e-10)
        for k in actual
    )


def _restored_objects(scene: Any, room: Path) -> str:
    """Normalize paths against the source room even on the scratch branch."""
    objects = {}
    for key, obj in scene.objects.items():
        fields = obj.to_dict(scene_dir=room)
        objects[str(key)] = {k: v for k, v in fields.items() if k != "transform"}
    return _digest(objects)


async def replay_reply_group(
    before: dict, calls: list, execution_trace: list, *, furniture_cfg: Any = None
) -> dict:
    """Replay one sealed reply event on a fresh branch. Keep the no-action control isolated."""
    from .repair_fork import restore
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    steps = checked_steps(before, calls, execution_trace)
    if furniture_cfg is None:
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(
            version_base=None,
            config_dir=str(Path(__file__).resolve().parents[3] / "configurations"),
        ):
            furniture_cfg = compose(
                config_name="config", overrides=["experiment=scene_rsi_community"]
            ).furniture_agent
    trial = restore(before)
    keep = restore(before)
    start = _objects(keep)
    identities = _restored_objects(keep, before["room"])
    _require(_same_poses(_objects(trial), start), "different starting state")
    trace = []
    with TemporaryDirectory(prefix="group_replay_") as scratch:
        trial.scene_dir = Path(scratch)
        tool = FurnitureTools(scene=trial, asset_manager=None, cfg=furniture_cfg).tools[
            MOVE
        ]
        for action, (after, result) in zip(calls, steps, strict=True):
            receipt = json.loads(
                await tool.on_invoke_tool(
                    SimpleNamespace(context=None, tool_call_id=action["id"]),
                    json.dumps(action["arguments"], allow_nan=False),
                )
            )
            expected = restore(
                dict(
                    before,
                    frames={**before["frames"], "step": after},
                    hashes={"step": _digest(after["state"])},
                ),
                "step",
            )
            actual = _objects(trial)
            _require(
                _digest(receipt) == _digest(result)
                and _same_poses(actual, _objects(expected))
                and _restored_objects(trial, before["room"]) == identities
                and _restored_objects(expected, before["room"]) == identities,
                "native group replay diverged",
            )
            trace.append(
                dict(
                    call_id=action["id"],
                    input_sha256=_digest([action["id"], MOVE, action["arguments"]]),
                    result_sha256=_digest(receipt),
                    frame_sha256=_digest(after),
                    poses_sha256=_digest(actual),
                )
            )
    _require(
        _same_poses(actual, _objects(restore(before, "runner")))
        and not _same_poses(actual, start)
        and _objects(keep) == start,
        "no net move or changed control",
    )
    (reply,) = before["calls"]
    return dict(
        decision_id=before["decision_id"],
        request_id=reply["request_id"],
        request_sha256=reply["request_sha256"],
        response_sha256=reply["response_sha256"],
        before_sha256=_digest(_frame(before["frames"]["before"])),
        keep_sha256=_digest(start),
        steps=trace,
        training_authorized=False,
        bank_write=False,
    )
