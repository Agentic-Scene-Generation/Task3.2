"""Run as a module on a CPU host with Drake. No model or real task data."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from scenesmith.scene_expert.astra import bank, provider
from scenesmith.scene_expert.astra.campaign_budget import Campaign
from scenesmith.scene_expert.astra.dev_memory import (
    READ_FIRST,
    Card,
    Observation,
    Opportunity,
    Version,
    publish,
    read_version,
)
from scenesmith.scene_expert.astra.dev_replay import (
    attach,
    encode,
    restore_point,
)
from scenesmith.scene_expert.astra.responses_wire import digest, parse, require, sha
from tests.unit.test_astra_campaign import terms, writer

MOVE = "move_furniture_tool"
OBSERVE = "get_current_scene_state"
PURPOSE = "offline_protocol"


def _save(path: Path, data: object) -> str:
    raw = encode(data)
    with path.open("xb") as f:
        f.write(raw)
    return sha(raw)


def _deny(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("network forbidden")


def _panel(index: int, observation: str) -> dict:
    # Synthetic pixels only. Verify order and pixel identity, never score visibility.
    from PIL import Image

    parts = [{"type": "input_text", "text": observation}]
    for view in range(2):
        stream = io.BytesIO()
        Image.new("RGB", (3, 3), (index, view, 33)).save(stream, "PNG")
        data = base64.b64encode(stream.getvalue()).decode()
        parts.append(
            {
                "type": "input_image",
                "image_url": "data:image/png;base64," + data,
                "detail": "auto",
            }
        )
    return {"role": "user", "content": parts}


def _room(path: Path, dx: float) -> Any:
    from tests.unit.test_furniture_relation_repair import _object, _scene

    path.mkdir()
    (path / "room.sdf").write_text("<sdf/>")
    objects = []
    for oid, name, x, y in [
        ("a", "anchor", dx, 0.0),
        ("s", "subject", -1.0, -1.0),
        ("k", "peer", 1.6, 0.4),
    ]:
        obj = _object(oid, name, (x, y, 0.0), (0.5, 0.5, 0.6))
        obj.metadata["semantic_name"] = name
        obj.bbox_min[2] = 0.0
        obj.bbox_max[2] = 0.6
        obj.geometry_path = path / f"{oid}.obj"
        obj.geometry_path.write_text("# synthetic " + oid)
        objects.append(obj)
    scene = _scene(path, *objects, text="Check the anonymous fixture.")
    for wall in scene.room_geometry.walls:
        scene.objects[wall.object_id] = wall
    return scene


def _frame(scene: Any, path: Path) -> dict:
    from scenesmith.scene_expert.slow_memory.repair_index import snapshot

    return dict(
        **snapshot(scene, path), room_id=str(scene.room_id), room_type=scene.room_type
    )


def _plan() -> Campaign:
    d = terms().model_dump()
    d["returned_model"] = "deployment-version"
    for s in d["segments"].values():
        s.update(roles={"designer": 2}, per_input=32000, per_output=2048)
    d["available"] = {"requests": 8, "input": 256000, "output": 16384, "cost": 100000}
    return Campaign.model_validate(d)


async def _process(root: Path, arm: str, pin: str, version: str) -> None:
    import httpx
    from agents import Agent, ModelSettings, RunConfig, Runner
    from hydra import compose, initialize_config_dir

    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from tests.unit.test_astra_provider import response

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    private = root / "private"
    archive = private / "b461_dev_cycle_v1"
    point = private / "point.json"
    replay = arm.startswith("replay_")
    label = arm.split("_")[-1]
    work = private / arm
    work.mkdir()
    plan = _plan()
    if label in ("M", "P"):
        p, scene = restore_point(point.read_bytes(), pin, work / "independent")
        room = Path(p["room"])
        seed = p["seed"]
        history = p["session"]
        card = read_version(archive, version).card
        require(card is not None and version == p["version"], "no donor")
    else:
        seed = 1 if label == "X" else 2
        random.seed(seed)
        room = work / "room"
        scene = _room(room, 0.2 if label == "X" else 0.0)
        history = [_panel(0, SceneTools(scene, cfg)._get_current_scene_impl())]
    before = _frame(scene, room)
    tool = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[MOVE]
    read = SceneTools(scene, cfg).tools[OBSERVE]
    if replay:
        e = parse((private / f"{label}.json").read_bytes())
        require(
            e["before"] == before
            and e["tool"] == tool.name
            and e["point_sha256"] == pin
            and p["tools"] == e["tools"]
            and p["session"] == e["session"],
            "replay prefix",
        )
        receipt = parse(
            await tool.on_invoke_tool(
                SimpleNamespace(context=None, tool_call_id=e["call_id"]),
                json.dumps(e["arguments"]),
            )
        )
        require(
            receipt == e["receipt"] and _frame(scene, room) == e["after"],
            "replay divergence",
        )
        _save(
            work / "replayed.json",
            {"post": digest(e["after"]["state"]), "receipt": digest(receipt)},
        )
        return
    ledger = writer(private / "journals", label, plan=plan)
    rt = provider.Runtime(ledger, ledger.window.run, label)
    if label in ("P", "M"):
        visible = Observation(
            subject_unique=True,
            anchor_unique=True,
            visible_front=True,
            geometry_complete=True,
            safe=True,
            front_gap=0.5,
            lateral_offset=0.2,
            min_gap=0.2,
            max_gap=0.6,
            options=dict(
                orders=["read_first", "use_views"],
                door_observed=True,
                support_observed=True,
                neighbor_observed=True,
                state_already_checked=False,
                tools=[MOVE, OBSERVE],
            ),
        )
        point_event = Opportunity(
            index=0,
            event="request_design_change",
            pre=pin,
            observation=visible,
            already_placed=True,
            indivisible_batch=False,
        )
        attach(rt, p, card, [point_event], pin)

    bodies = []
    replies = []

    def wire(request: httpx.Request) -> httpx.Response:
        b = parse(request.content)
        bodies.append(b)
        n = len(bodies)
        require(n <= 2, "unexpected call")
        out = None
        if n == 1:
            name = OBSERVE if arm == "Y" else MOVE
            args = (
                {}
                if name == OBSERVE
                else {
                    "object_id": "s",
                    "x": 0.2 if arm == "X" else 0.0,
                    "y": 0.8 if arm == "M" else 1.0,
                    "yaw": 0.0,
                }
            )
            out = [
                {
                    "type": "function_call",
                    "id": "item" + arm,
                    "name": name,
                    "call_id": "call" + arm,
                    "arguments": json.dumps(args),
                    "status": "completed",
                }
            ]
        res = response(arm + str(n), out)
        replies.append(res)
        return httpx.Response(200, json=res)

    with rt.bind("offline-test", httpx.MockTransport(wire)):
        owner = rt.wrap_tools(
            Agent(
                name="Designer",
                instructions="Use visible fixture observations.",
                tools=[read, tool],
                model_settings=ModelSettings(max_tokens=2048),
            ),
            scene,
        )
        rc = RunConfig(
            tracing_disabled=True,
            model=provider.model_for(
                rt, "furniture", "designer", "request_design_change"
            ),
        )
        try:
            result = await Runner.run(owner, input=history, run_config=rc, max_turns=2)
        finally:
            await rt.aio.close()
        require(len(bodies) == 2, "missing reply")
        report = ledger.report()
        _save(work / "private_wire.json", {"requests": bodies, "replies": replies})
        require(report["clean"] and report["executed_tools"] == 1, "execution receipt")
        after = _frame(scene, room)
        if label == "Y":
            require(before == after, "observation mutated scene")
            history = result.to_input_list() + [
                _panel(1, SceneTools(scene, cfg)._get_current_scene_impl())
            ]
            from scenesmith.scene_expert.astra.dev_replay import freeze_point

            data = freeze_point(
                scene,
                room,
                rt,
                encode(dict(bodies[0], input=history)),
                seed=seed,
                version=version,
                budget=plan.segments["M"].model_dump(exclude={"run"}),
                source={"fixture": True},
                layout={"fixture": "Y"},
                image_policy={"engine": "fixture"},
            )
            pin = _save(point, parse(data))
            require(pin == sha(data), "prefix order changed")
        else:
            call = replies[0]["output"][0]
            output = bodies[1]["input"][-1]
            receipt = parse(output["output"])
            require(
                receipt["success"]
                and output["call_id"] == call["call_id"]
                and before != after,
                "no native action",
            )
            if label == "X":
                # A typed stimulus to test the transport, not learned evidence.
                card = Card(
                    kind="net_repair",
                    instruction=READ_FIRST,
                    evidence=digest([before, after, receipt]),
                    control_supported=False,
                )
                v = Version(
                    development_only=True,
                    training=False,
                    official_test=False,
                    arm="X",
                    parent=bank.EMPTY,
                    review=digest(receipt),
                    card=card,
                    reason="accepted",
                )
                version = publish(archive, v, approved=digest([v.model_dump(), {}]))
            else:
                require(
                    report["exposed_requests"] == [1] and rt.intervention.sent,
                    "one exposure",
                )
                _save(
                    private / f"{label}.json",
                    {
                        "room": str(room),
                        "before": before,
                        "after": after,
                        "arguments": parse(call["arguments"]),
                        "tool": MOVE,
                        "call_id": call["call_id"],
                        "receipt": receipt,
                        "session": p["session"],
                        "budget": p["budget"],
                        "seed": seed,
                        "images": p["images"],
                        "tools": p["tools"],
                        "point_sha256": pin,
                        "baseline": rt.intervention.original,
                        "wire": rt.intervention.wire,
                        "slot_bytes": len(rt.intervention.slot.encode()),
                        "first_input_tokens": replies[0]["usage"]["input_tokens"],
                    },
                )
    ledger.close_segment(digest([report, pin, version]))
    if label in ("M", "P"):
        # A separate, strictly synthetic rehearsal of the two-decision controller.
        from scenesmith.scene_expert.astra.dev_cycle import one_decision

        d = plan.model_dump()
        d.update(
            mode="decisions",
            campaign_id="short_mock",
            segments={
                k: dict(d["segments"][k], roles={"designer": 1}, seconds=800)
                for k in "MP"
            },
        )
        short = Campaign.model_validate(d)
        folder = private / "journals" / "short"
        folder.mkdir(exist_ok=True)
        single = writer(folder, label, plan=short)
        short_rt = provider.Runtime(single, single.window.run, label)
        q = dict(p, budget=single.seg.model_dump(exclude={"run"}))
        raw = encode(q)
        q, copy = restore_point(raw, sha(raw), work / "short")
        attach(
            short_rt,
            q,
            card,
            [point_event.model_copy(update={"pre": sha(raw)})],
            sha(raw),
        )
        bodies.clear()
        outcome = await one_decision(
            short_rt, copy, cfg, q, card, mock=httpx.MockTransport(wire)
        )
        require(
            len(bodies) == 1
            and outcome["receipt"] == receipt
            and _frame(copy, room) == after,
            "short-path divergence",
        )
        single.close_segment(digest(outcome))
        _save(work / "decision_only.json", single.balance())
    _save(
        work / "status.json",
        {
            "pin": pin,
            "version": version,
            "report": report,
            "balance": ledger.balance(),
            "pid": os.getpid(),
        },
    )


def _tree(path: Path) -> dict:
    return {
        str(p.relative_to(path)): sha(p.read_bytes())
        for p in path.rglob("*")
        if p.is_file()
    }


def rehearse(root: Path) -> None:
    """Run isolated OS processes, then replay recorded native actions in reverse."""
    root.mkdir(parents=True, mode=0o700)
    private = root / "private"
    (private / "journals").mkdir(parents=True)
    review = root / "review"
    review.mkdir()
    run = root.name
    pin = version = ""
    durations = {}
    immutable = {}
    summaries = {}
    for arm in ("X", "Y", "M", "P", "replay_P", "replay_M"):
        start = time.monotonic()
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "tests.unit.test_astra_cycle_replay",
                str(root),
                arm,
                pin,
                version,
            ],
            timeout=240,
            check=False,
        )
        durations[arm] = round(time.monotonic() - start, 3)
        if proc.returncode:
            _save(
                review / "failure.json",
                {"arm": arm, "exit_code": proc.returncode, "seconds": durations},
            )
            raise RuntimeError("failed dry segment " + arm)
        if arm in ("X", "Y", "P", "M"):
            s = parse((private / arm / "status.json").read_bytes())
            summaries[arm] = s
            pin, version = s["pin"], s["version"]
        files = _tree(private)
        require(all(files.get(k) == v for k, v in immutable.items()), "sibling writes")
        immutable = {k: v for k, v in files.items() if not k.startswith("journals/")}
    events = []
    arms = {}
    for label in ("M", "P"):
        path = private / f"{label}.json"
        raw = path.read_bytes()
        record = arms[label] = parse(raw)
        events.append(
            {
                "event_id": label,
                "run_id": run,
                "arm": label,
                "step": 1,
                "purpose": PURPOSE,
                "provenance_chain": ["Astra", "mock"],
                "pre_sha256": digest(record["before"]["state"]),
                "post_sha256": digest(record["after"]["state"]),
                "tool": record["tool"],
                "arguments_sha256": digest(record["arguments"]),
                "result_sha256": digest(record["receipt"]),
                "evidence_sha256": sha(raw),
            }
        )
    m, p = arms["M"], arms["P"]
    require(
        m["baseline"] == p["baseline"]
        and m["wire"] != p["wire"]
        and m["point_sha256"] == p["point_sha256"] == pin
        and m["after"] != p["after"],
        "unmatched arms or ineffective isolation test",
    )
    es = _save(review / "events.json", events)
    b = summaries["P"]["balance"]
    require(
        not b["pending_unknown"]
        and not b["stopped"]
        and all(r["closed"] for r in b["arms"].values()),
        "incomplete campaign",
    )
    ac = _save(
        review / "accounting.json",
        {
            "run_id": run,
            "purpose": PURPOSE,
            "real_requests": 0,
            "real_cost": 0,
            "mock_unit": "test",
            "mock": b,
            "separate_short_mock": parse(
                (private / "P" / "decision_only.json").read_bytes()
            ),
            "actual_token_difference": None,
            "simulated_input_difference": m["first_input_tokens"]
            - p["first_input_tokens"],
        },
    )
    _save(
        review / "evidence_index.json",
        {
            "run_id": run,
            "schema_version": "scenersi.b.offline.v1",
            "purpose": PURPOSE,
            "training": False,
            "official_test": False,
            "development_only": True,
            "events_sha256": es,
            "accounting_sha256": ac,
            "omitted": {
                "private": "restricted native fixtures, inline pixels, sessions, journals and SDK messages"
            },
        },
    )
    _save(
        review / "config.json",
        {"run_id": run, "fixture": True, "mock_terms": _plan().model_dump()},
    )
    _save(
        review / "trace.json",
        {
            "order": list(durations),
            "seconds": durations,
            "segments": {a: s["report"] for a, s in summaries.items()},
        },
    )
    _save(
        review / "metrics.json",
        {
            "assigned_real": 0,
            "delivered_real": 0,
            "trainable": 0,
            "observed_effect": None,
            "independent_families": 0,
        },
    )
    _save(
        review / "summary.json",
        {
            "run_id": run,
            "protocol_only": True,
            "baseline": m["baseline"],
            "point": pin,
            "native_replayed": 2,
            "separate_mock_single_decisions": 2,
            "immutable_files": len(immutable),
            "ordered_views": len(m["images"]),
            "delivery_verified": False,
            "slot_bytes": {a: r["slot_bytes"] for a, r in arms.items()},
            "live_authorized": False,
            "readers": 0,
            "version": version,
            "total_seconds": sum(durations.values()),
        },
    )


if __name__ == "__main__":
    socket.socket.connect = socket.create_connection = socket.getaddrinfo = _deny
    os.environ.pop("SCENERSI_B_ASTRA_KEY", None)
    os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    path = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        rehearse(path)
    else:
        asyncio.run(_process(path, *sys.argv[2:]))
