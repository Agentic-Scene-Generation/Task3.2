"""Exercise provider.model_for with a native registry, isolated synthetic HTTP and real SQLite."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def test_unknown_outcomes() -> None:
    """Keep the choice but do not infer a physical effect on any non-dispatched path."""
    import pytest
    from scenesmith.scene_expert.qwen4.prefix_readback import MOVE, _selection, digest

    scene = SimpleNamespace(objects={})
    args = dict(object_id="missing", x=1, y=2)
    move = dict(tool=MOVE, call_id="m", arguments_sha256=digest(args))
    other = dict(move, tool="remove_furniture_tool", call_id="r")
    copy = dict(
        state={"asset": "rebased"}, assets={}, room_id="test", room_type="fixture"
    )
    for calls, reason in [
        ([], "no_call"),
        ([other], "unverified_tool"),
        ([move, other], "indivisible_group"),
        ([move], "unsafe_arguments"),
    ]:
        row = dict(
            missing_reason=reason,
            response_sha256=digest(calls),
            calls=calls,
            executed=False,
            receipt_sha256=None,
            post_sha256=None,
        )
        last = dict(
            kind="selected",
            reason=reason,
            seq=1,
            response_sha=digest(calls),
            calls=[c["call_id"] for c in calls],
        )
        one = calls[0] if len(calls) == 1 else {}
        item = dict(
            action=row,
            copy_before=dict(state=copy["state"], assets={}),
            after=copy,
            receipt=None,
            tool=one.get("tool"),
            call_id=one.get("call_id"),
            arguments=args if one else None,
        )
        assert _selection(scene, item, last, copy) == "unknown"
        for bad in [
            dict(receipt={}),
            dict(after=dict(copy, state={})),
            dict(copy_before={}),
            dict(action=dict(row, post_sha256=digest(copy))),
        ]:
            with pytest.raises(ValueError):
                _selection(scene, dict(item, **bad), last, copy)


def test_serial_accounting() -> None:
    """Reject price drift even if the ledger and the exported totals agree."""
    import pytest
    from scenesmith.scene_expert.qwen4.prefix_readback import digest, reconcile

    def build(cost: int) -> tuple[list, dict]:
        rows = [dict(kind="open", pin="test")]
        book = dict(
            campaign="test",
            arms={},
            pending_unknown=0,
            pending_cost=0,
            stopped=False,
            actual_cost_units=0,
            currency="test",
            units_per_currency=100,
            charges=[],
        )
        for a in "XYMP":
            one = dict(arm=a, seq=1)
            usage = dict(input=7, cached=2, output=3, cost=cost)
            charge = dict(**one, **usage, response_sha=digest(a))
            rows.extend(
                [
                    dict(kind="start", arm=a),
                    dict(kind="sent", reserved=50, **one),
                    dict(kind="dispatch", **one),
                    dict(kind="settled", response=a, **charge),
                    dict(kind="closed", arm=a),
                ]
            )
            book["arms"][a] = dict(requests=1, closed=True, **usage)
            book["charges"].append(charge)
        return rows, dict(book, chain=digest(rows))

    rows, book = build(4)
    reconcile(rows, book, campaign="test")
    with pytest.raises(ValueError, match="tariff"):
        reconcile(*build(5), campaign="test")
    for bad in (dict(pending_unknown=1), dict(actual_cost_units=4), dict(charges=[])):
        with pytest.raises(ValueError):
            reconcile(rows, dict(book, **bad), campaign="test")
    for bad in (rows[:-2], rows[:1] + rows[6:11] + rows[1:6] + rows[11:]):
        with pytest.raises(ValueError):
            reconcile(bad, dict(book, chain=digest(bad)), campaign="test")


def test_registry(tmp_path: Path) -> None:
    """Never install seccomp in the test runner."""
    import pytest

    if sys.platform != "linux":
        pytest.skip("seccomp")
    env = {
        k: os.environ[k]
        for k in ("LD_LIBRARY_PATH", "PATH", "LANG", "OMP_NUM_THREADS")
        if k in os.environ
    }
    env.update(
        HOME=str(tmp_path),
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OPENAI_AGENTS_DISABLE_TRACING="1",
    )
    target = Path(os.getenv("WORKER_PAIR_RESULT", tmp_path / "receipt.json"))
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.unit.test_q4_decision_readback",
            tmp_path,
            target,
        ],
        env=env,
        timeout=200,
        check=True,
    )
    assert json.loads(target.read_bytes())["dispatch"] == 0


async def _capture(root: Path, output: Path) -> None:
    from agents import ModelSettings
    from agents.models.interface import ModelTracing
    import httpx
    from hydra import compose, initialize_config_dir
    import pytest
    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )
    from scenesmith.scene_expert.astra import provider
    from scenesmith.scene_expert.astra.responses_wire import Ledger, digest, parse, sha
    from scenesmith.scene_expert.qwen4.decision_readback import (
        Capture,
        canonical,
        paired_receipt,
    )
    from tests.unit.test_astra_cycle_replay import _room, _panel
    from tests.unit.test_astra_provider import limits, response

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    scene = _room(root / "room", 0.0)
    dummy = SimpleNamespace(
        scene=scene,
        cfg=cfg,
        rendering_manager=None,
        blender_server=None,
        asset_manager=None,
    )
    native = StatefulFurnitureAgent._create_designer_tools(dummy)
    dispatch = []

    async def forbidden(*args: object, **kwargs: object) -> None:
        dispatch.append(1)
        raise AssertionError("automatic dispatch")

    tools = [replace(t, on_invoke_tool=forbidden) for t in native]
    assert len(tools) == 13
    history = [_panel(0, dict(success=True))]
    point = sha(canonical(scene.to_state_dict()))
    slots = {"M": "Synthetic order one.", "P": "Synthetic order two."}
    captures = {}

    class Slot:
        def decorate(self, stage: str, role: str, event: str, items: list) -> list:
            return [*items, dict(role="developer", content=slots[arm])]

        def check(self, identity: dict, raw: bytes, *, check_only: bool = False) -> str:
            b = parse(raw)
            assert identity["arm"] == arm and b["input"].pop() == dict(
                role="developer", content=slots[arm]
            )
            assert canonical(b) == baseline
            return digest(slots[arm])

    for arm in ("X", "M", "P"):
        ledger = Ledger(root / (arm + ".db"), dict(limits(), per_output=2048))
        rt = provider.Runtime(ledger, "mock_" + arm, arm)
        if arm != "X":
            rt.intervention = Slot()
        wires = []

        def mock(req: httpx.Request) -> httpx.Response:
            reply = httpx.Response(
                200,
                json=response(
                    arm,
                    [
                        dict(
                            type="function_call",
                            name="remove_furniture_tool",
                            arguments='{"object_id":"s"}',
                            id="item" + arm,
                            call_id="call" + arm,
                            status="completed",
                        )
                    ],
                ),
            )
            wires.append((req.content, reply.content))
            return reply

        with rt.bind("offline-test", httpx.MockTransport(mock)):
            model = provider.model_for(
                rt, "furniture", "designer", "request_design_change"
            )
            try:
                reply = await model.get_response(
                    system_instructions="Use visible fixture observations.",
                    input=history,
                    model_settings=ModelSettings(max_tokens=2048),
                    tools=tools,
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                )
            finally:
                await rt.aio.close()
        assert (
            len(wires) == 1
            and not dispatch
            and reply.output[0].name == "remove_furniture_tool"
        )
        assert point == sha(canonical(scene.to_state_dict()))
        wire, raw = wires[0]
        if arm == "X":
            baseline = wire
            continue
        with ledger.transaction() as db:
            rows = tuple(ledger.records(db))
        assert ledger.report()["executed_tools"] == 0
        captures[arm] = Capture(
            wire,
            raw,
            rows,
            point,
            sha(canonical(scene.to_state_dict())),
            rt.run,
            None,
            None,
        )
    registry = parse(baseline)["tools"]

    def check(pair: dict) -> dict:
        return paired_receipt(
            baseline,
            point,
            slots,
            pair,
            tools=registry,
            limit=2048,
            manifest=digest("fixture"),
            synthetic=True,
        )

    receipt = check(captures)
    p = captures["P"]
    for changes in [
        dict(after_capture="0" * 64),
        dict(wire=captures["M"].wire),
        dict(rows=p.rows[:-1]),
        dict(response=captures["M"].response),
        dict(wire=p.wire.replace(b"Use visible", b"See visible")),
    ]:
        with pytest.raises(ValueError):
            check(dict(captures, P=replace(p, **changes)))
    with output.open("x") as stream:
        json.dump(
            dict(
                receipt=receipt,
                synthetic=True,
                tools=len(tools),
                dispatch=len(dispatch),
                live_calls=0,
                negative_controls=5,
            ),
            stream,
        )


if __name__ == "__main__":
    from scenesmith.scene_expert.qwen4.restore_check import disconnect

    disconnect()
    asyncio.run(_capture(Path(sys.argv[1]), Path(sys.argv[2])))
