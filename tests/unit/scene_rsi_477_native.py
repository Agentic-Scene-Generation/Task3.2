"""Real 477 Worker and tool loop with a scripted, loopback-only model (requires AFS)."""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
from threading import Thread
from unittest.mock import MagicMock, patch

import pytest


def exercise_worker(root, project, destination, original_plan, repair_args, mode):
    """Exercise critique then native design, archive the allocation in a temporary bank."""
    from tests.unit.test_scene_rsi_group import fixture_allocation, write
    from scenesmith.scene_expert import (
        group_capture as capture,
        group_guard as guard,
        group_source as source,
        group_trial as trial,
    )
    from scenesmith.scene_expert.group_bank import freeze
    from scenesmith.scene_expert.group_memory import select_hints
    from scenesmith.scene_expert.slow_memory.paired import read_json, write_json, digest
    from scenesmith.experiments.indoor_scene_generation import (
        IndoorSceneGenerationExperiment as Exp,
    )
    from scenesmith.furniture_agents.base_furniture_agent import BaseFurnitureAgent
    from scenesmith.agent_utils.base_stateful_agent import BaseStatefulAgent
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    for name in ("inputs", "scripts", "scenesmith"):
        shutil.copytree(project / name, destination / name)
    p = deepcopy(original_plan)
    pre = read_json(destination / p.pop("prestate_review")["path"])
    restored = source.restore

    # Both restores construct their own native room from the shared read-only AFS tree.
    def restore_original(_, plan, work):
        return restored(root, plan, work)

    with patch.object(source, "restore", restore_original):
        prepared = destination / "prepared"
        source.prepare_execution(destination, p, prepared)
    p["executable_start"] = read_json(prepared / "executable_start.json")
    initial = read_json(prepared / "executable_state.json")
    identity = digest(initial)
    assert identity == p["executable_start"]["executable_sha256"]
    pre.update(
        raw_state_sha256=identity,
        effective_state_sha256=identity,
        executable_start=p["executable_start"],
    )
    for item in pre["observations"].values():
        item["evidence"] = capture.reference(destination, prepared / "measurement.json")
    p["prestate_review"] = write(destination, "inputs/worker_pre.json", pre)

    class Stop(BaseException):
        pass

    class VisualBoundary(Exception):
        pass

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert (
                self.path == "/v1/chat/completions"
                and req["model"] == p["backbone"]["base_model_alias"]
            )
            tools = {x["function"]["name"] for x in req["tools"]}
            call = None
            if "request_critique" in tools:
                call = (
                    ("request_critique", {})
                    if not self.server.critiqued
                    else (
                        "request_design_change",
                        {"instruction": "Apply the assigned local change."},
                    )
                )
                self.server.critiqued = True
            elif "move_furniture_tool" in tools and not self.server.moved:
                call = ("move_furniture_tool", args)
                self.server.moved = True
            message = {"role": "assistant", "content": "Done."}
            if call:
                message.update(
                    content=None,
                    tool_calls=[
                        dict(
                            id="native_" + call[0],
                            type="function",
                            function=dict(name=call[0], arguments=json.dumps(call[1])),
                        )
                    ],
                )
            output = dict(
                id="chatcmpl-fixture",
                object="chat.completion",
                created=1,
                model=req["model"],
                choices=[
                    dict(
                        index=0,
                        message=message,
                        finish_reason="tool_calls" if call else "stop",
                    )
                ],
                usage=dict(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            )
            raw = json.dumps(output).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    def native_init(agent, *args, **kw):
        agent.blender_server = agent.collision_server = agent.scene = None
        for field in (
            "asset_manager",
            "rendering_manager",
            "vlm_service",
            "scene_analyzer",
        ):
            setattr(agent, field, MagicMock())

    actual_critique = BaseStatefulAgent._request_critique_impl

    async def critique(agent, *args, **kw):
        try:
            return await actual_critique(agent, *args, **kw)
        except VisualBoundary:
            return "Scripted visual feedback: adjust the assigned layout."

    def visual(agent):
        assert digest(agent.scene.to_state_dict()) == identity
        raise VisualBoundary()

    target = "altar_table_0" if mode == "damage" else "floor_cushion_1"
    pos = initial["objects"][target]["transform"]["translation"]
    args = dict(repair_args)
    if mode in {"damage", "interrupted"}:
        args.update(
            object_id=target, x=pos[0] + (0.03 if mode == "damage" else 0.02), y=pos[1]
        )
    original_capture = capture.capture_designer
    later_id = None

    async def designer(invoke, owner, **kw):
        nonlocal later_id
        assert digest(owner.scene.to_state_dict()) == identity
        if mode == "later":
            tools = FurnitureTools(scene=owner.scene, asset_manager=None, cfg=owner.cfg)
            reply = tools._move_furniture_impl(
                object_id=target,
                x=pos[0] + 0.02,
                y=pos[1],
                z=0.0,
                roll=0.0,
                pitch=0.0,
                yaw=None,
            )
            assert json.loads(reply)["success"]
            later_id = digest(owner.scene.to_state_dict())
            assert later_id != identity

        async def end_invoke(*a, **k):
            result = await invoke(*a, **k)
            if mode == "interrupted":
                raise Stop()
            return result

        await original_capture(end_invoke, owner, **kw)
        raise Stop()

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server, ExitStack() as stack:
        server.moved = server.critiqued = False
        Thread(target=server.serve_forever, daemon=True).start()
        stack.callback(server.shutdown)
        p["endpoint"] = f"http://127.0.0.1:{server.server_port}/v1"
        out, _, _, plan_ref, launch = fixture_allocation(destination, p)
        batch = write(
            destination,
            "inputs/worker_batch.json",
            dict(
                schema_version=trial.BATCH,
                kind="source",
                cohort=p["cohort"],
                plans=[plan_ref],
            ),
        )
        stack.enter_context(
            patch.dict(
                os.environ,
                dict(
                    PROJECT_ROOT=str(destination),
                    SCENEEXPERT_GROUP_OUTPUT=str(out),
                    OPENAI_BASE_URL=p["endpoint"],
                    OPENAI_API_KEY="loopback-fixture",
                    OPENAI_AGENTS_DISABLE_TRACING="1",
                    CUDA_VISIBLE_DEVICES="",
                ),
            )
        )
        # This archived geometric replay uses a scripted reader as well as a scripted model.
        stack.enter_context(
            patch("scenesmith.scene_expert.group_calibration.require_coverage")
        )
        stack.enter_context(patch.object(source, "restore", restore_original))
        for service in ("geometry", "hssd", "objaverse", "articulated", "materials"):
            for action in ("start", "stop"):
                stack.enter_context(
                    patch.object(Exp, f"_{action}_{service}_server", lambda self: None)
                )
        stack.enter_context(patch.object(BaseFurnitureAgent, "__init__", native_init))
        stack.enter_context(
            patch.object(BaseStatefulAgent, "_request_critique_impl", critique)
        )
        stack.enter_context(
            patch.object(
                BaseStatefulAgent, "_build_scenebenchmark_critic_context", visual
            )
        )
        stack.enter_context(patch.object(capture, "capture_designer", designer))
        with pytest.raises(Stop):
            source.run_worker(out / "plan.json")
        assert server.critiqued and server.moved
    assert read_json(out / "first_state.json")["restored_sha256"] == identity
    refs = [
        capture.reference(destination, x)
        for x in (out / "windows").glob("*/window.json")
    ]
    write_json(
        out / "terminal.json",
        dict(**launch, windows=refs, exit_code=int(mode == "interrupted")),
    )
    if mode == "interrupted":
        assert not refs
        counts = trial.inspect(destination, p, plan_ref["sha256"])["arms"]["collect"][
            "counts"
        ]
        assert (
            counts["action_observed"]
            == counts["successful_tool_calls"]
            == counts["interrupted_windows"]
            == 1
        )
        assert counts["determinate"] == counts["safe_repaired"] == 0
        return
    (ref,) = refs
    window = read_json(destination / ref["path"])
    before, after = (
        read_json(destination / window[s]["state"]["path"]) for s in ("before", "after")
    )
    assert digest(before) == (later_id or identity)
    obs = guard.packet(destination, p, after)
    rule = guard.load_rubric(destination, p["spec"])
    labels = guard.decide(
        rule, obs["measurements"], initial["objects"][rule["altar_id"]]["transform"]
    )
    measured = write(destination, "inputs/worker_after_mesh.json", obs)
    post = write(
        destination,
        "inputs/worker_post.json",
        dict(
            reviewer="isolated CPU fixture",
            window=ref,
            rubric=p["spec"]["mesh_rubric"],
            raw_state_sha256=digest(after),
            prestate_review=p["prestate_review"],
            observations={
                k: dict(label=v, evidence=measured) for k, v in labels.items()
            },
        ),
    )
    annex = write(
        destination,
        "inputs/worker_annex.json",
        dict(
            schema_version="sceneexpert.group_outcomes.v1",
            parent_batch_sha256=batch["sha256"],
            reviewer="isolated CPU fixture",
            post_reviews={ref["sha256"]: post},
        ),
    )
    bank = freeze(
        destination,
        destination / batch["path"],
        destination / "bank_worker.json",
        outcomes=destination / annex["path"],
    )
    (row,) = bank["windows"]
    assert row["designer_service_attribution"] and all(
        action["status"] == "matched" for action in row["designer_service_attribution"]
    )
    if mode == "repair":
        # Hide exactly the acknowledged designer bodies, leaving planner and journal intact.
        bodies = set()
        frame = (destination / ref["path"]).parent
        for req in frame.glob("request_*.json"):
            if any(
                t["function"]["name"] == "move_furniture_tool"
                for t in read_json(req).get("tools", [])
            ):
                bodies.add(req.with_name(req.name.replace("request_", "response_", 1)))
        assert len(bodies) == 2 and all(path.is_file() for path in bodies)
        exists = Path.is_file
        with patch.object(
            Path, "is_file", lambda path: path not in bodies and exists(path)
        ):
            hidden = freeze(
                destination,
                destination / batch["path"],
                destination / "bank_masked.json",
                outcomes=destination / annex["path"],
            )
        for result, matched in [(bank, 1), (hidden, 0)]:
            count = result["counts"][p["pair_id"]]
            assert len(result["entries"]) == count["positive_windows"] == 1
            assert count["service_attributed_positive"] == matched
            assert count["service_unknown_positive"] == 1 - matched
    expected = {"repair": "positive", "later": "unknown", "damage": "damage"}[mode]
    assert row["status"] == expected and row["before"]["native_angle"] == "fail"
    assert row["after"]["native_angle"] == ("fail" if mode == "damage" else "pass")
    report = read_json(destination / window["after"]["report"]["path"])
    selected = select_hints(
        destination,
        p,
        bank["entries"],
        "verified",
        report["case_pack"]["scene_geometry"]["objects"],
        {"move_furniture_tool"},
    )
    assert len(selected["selected"]) == len(bank["entries"]) == int(mode == "repair")
    print(
        "native_worker",
        mode,
        identity,
        digest(before),
        digest(after),
        expected,
        bank["counts"][p["pair_id"]],
    )
