"""Replay archived TRAIN furniture selection and the native five stage HTTP settings on CPU."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import httpx
from hydra import compose, initialize_config_dir
from openai import APIStatusError, OpenAI

from scenesmith.agent_utils.base_stateful_agent import BaseStatefulAgent, _run_routed_agent
from scenesmith.agent_utils.room import RoomScene
from scenesmith.agent_utils.scene_analyzer import SceneAnalyzer
from scenesmith.agent_utils.vlm_service import VLMService
from scenesmith.manipuland_agents.stateful_manipuland_agent import StatefulManipulandAgent
from scenesmith.scene_expert.base_worker_observer import observed_service, reconcile
from scenesmith.scene_expert.experiment_identity import FIRST_VISIT_TRANSPORT
from scenesmith.scene_expert.joint_release import file_hash
from scenesmith.scene_expert.routing_dispatch import routed_invocation, sync_dispatch_options
from scripts.verify_sceneexpert_first_visit import backend


async def check_designers(cfg, scene, model):
    from agents import Agent, RunConfig
    from agents.models.openai_provider import OpenAIProvider

    for stage, section in (("floor_plan", "floor_plan"), ("furniture", "furniture"),
                           ("wall_mounted", "wall"), ("ceiling_mounted", "ceiling"),
                           ("manipuland", "manipuland")):
        owner = SimpleNamespace(cfg=cfg[section + "_agent"], logger=SimpleNamespace(output_dir=scene),
                                agent_type=SimpleNamespace(value=stage), _provider_max_retries=lambda: 0)
        for method in ("_reasoning_request_provider", "_role_max_output_tokens"):
            setattr(owner, method, MethodType(getattr(BaseStatefulAgent, method), owner))
        settings = BaseStatefulAgent._get_model_settings(owner, "designer")
        client = BaseStatefulAgent._new_provider_client(owner)
        try:
            agent = Agent(name="designer", model=model, model_settings=settings)
            conf = RunConfig(model_provider=OpenAIProvider(openai_client=client, use_responses=False),
                             tracing_disabled=True)
            result, _ = await _run_routed_agent(owner, role="designer", event="request_initial_design",
                                                 starting_agent=agent, input="CPU timeout probe", run_config=conf)
            assert result.final_output == "Done"
        finally:
            await client.close()


def run(args):
    root = Path.cwd()
    proof = json.loads(args.reference.read_bytes())
    wiring = json.loads(args.wiring.read_bytes())
    assert wiring["scope"] == "engineering_control"
    plan_path = root / wiring["plan"]
    native = json.loads(args.native_runner.read_bytes())
    assert native["dry_run"] and Path(native["source_plan"]).resolve() == plan_path
    dry = subprocess.check_output(["bash", "scripts/run_sceneexpert_policy_pair.sh", "--dry-run", "--plan", str(plan_path)])
    os.environ.update(json.loads(dry)["controls"])
    with initialize_config_dir(version_base=None, config_dir=str(root / "configurations")):
        cfg = compose(config_name="config", overrides=native["hydra_argv"][2:])
    launch = json.loads((root / wiring["output"] / "policy_run_receipt.json").read_bytes())
    assert launch["source"] == "engineering_control"
    state = root / proof["state"]["path"]
    assert file_hash(state) == proof["state"]["sha256"]
    images = [root / k for k, v in proof["images"].items() if file_hash(root / k) == v]
    assert len(images) == len(proof["images"]) == 2
    room = RoomScene(room_geometry=None, scene_dir=state.parents[2])
    room.restore_from_state_dict(json.loads(state.read_bytes()))
    fixture_id = proof["fixed_backend_selection"]
    assert fixture_id in {str(o.object_id) for o in room.objects.values()}
    work = Path(tempfile.mkdtemp(prefix="visit_transport_", dir=plan_path.parent)).resolve()
    weights = [work / name for name in ("control.gguf", "projection.gguf")]
    for p in weights:
        p.write_bytes(p.name.encode() * 300)
    policy = launch["repair_policy"]
    policy.update(base_sha256=file_hash(weights[0]), mmproj_sha256=file_hash(weights[1]))
    time.sleep(1.2)
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(False)
    child = ctx.Process(target=backend, args=(weights, send, ctx.Event(), fixture_id))
    child.start()
    try:
        assert recv.poll(10)
        service = dict(service=dict(port=recv.recv(), base_path=str(weights[0]), mmproj_path=str(weights[1])))

        @contextmanager
        def observer(name):
            output = work / name
            scene = output / launch["native_scene"]
            scene.mkdir(parents=True)
            (output / "policy_run_receipt.json").write_text(json.dumps(launch))
            os.environ.update(SCENEEXPERT_ROUTING_CAPTURE_ROOT=str(output), SCENEEXPERT_NATURAL_VISIT_ROOT=str(output))
            with observed_service(root, output, service, launch, shared_root=work) as endpoint:
                os.environ.update(OPENAI_BASE_URL=endpoint, OPENAI_API_KEY="offline-fixture")
                yield output, scene, endpoint
            reconcile(output, launch, "engineering", policy["fast_sha256"])

        with observer("normal") as (output, scene, _):
            vlm = VLMService(scene_path=scene, stage="manipuland")
            analyzer = SceneAnalyzer(vlm, SimpleNamespace(render_scene=lambda **kw: images[0].parent),
                                     cfg.manipuland_agent, None)
            selected = asyncio.run(StatefulManipulandAgent._analyze_furniture_for_placement(
                SimpleNamespace(scene_analyzer=analyzer), room))
            assert [str(s.furniture_id) for s in selected] == [fixture_id]
            asyncio.run(check_designers(cfg, scene, policy["base_model"]))
        inv = json.loads((output / "worker_inventory.json").read_bytes())
        assert inv["complete"] and len(inv["requests"]) == 6 and not inv["rejected_count"]
        receipts = [json.loads(p.read_bytes()) for p in output.glob("application_dispatch/*/*.dispatch.json")]
        visual, = [r for r in receipts if r["role"] == "scene_analyzer"]
        assert (visual["stage"], visual["event"]) == ("manipuland", "select_furniture")
        reference_sha = proof["controls"]["routed_control"]["http"][0]["body_sha256"]
        assert visual["request_sha256"] == reference_sha and not list((output / "repair_wire").rglob("*.json"))
        by_id = {r["request_id"]: r for r in inv["requests"]}
        for row in receipts:
            assert row["http_read_timeout_sec"] == 630
            assert row["request_sha256"] == by_id[row["request_id"]]["request_sha256"]
            assert by_id[row["request_id"]]["http_status"] == 200
        with patch.dict(FIRST_VISIT_TRANSPORT, worker_timeout_sec=1, read_timeout_sec=3):
            with observer("negative") as (output, scene, endpoint):
                reject = httpx.post(endpoint + "/chat/completions", json={})
                assert reject.status_code == 502
                with OpenAI(max_retries=0, **sync_dispatch_options()) as client:
                    try:
                        with routed_invocation(scene, stage="manipuland", role="scene_analyzer", event="delayed_control"):
                            client.chat.completions.create(model=policy["base_model"], messages=[
                                {"role": "user", "content": "delayed upstream fixture"}])
                    except APIStatusError as err:
                        assert err.status_code == 504
                        rid = err.response.request.headers["X-SceneExpert-request-id"]
                        terminal = json.loads((output / "worker_requests" / (rid + ".end.json")).read_bytes())
                        assert terminal["http_status"] == 504 and terminal["terminal_reason"] == "upstream_timeout"
                    else:
                        raise AssertionError("late backend returned success")
            negative = json.loads((output / "worker_inventory.json").read_bytes())
            assert not negative["complete"] and negative["rejected_count"] == 1
            assert negative["rejected_requests"][0]["request_id"] is None
            assert len(negative["requests"]) == 1 and negative["requests"][0]["request_id"] == rid
        report = dict(visual_request=reference_sha, selected=fixture_id, normal_http_200=len(receipts),
                      timeout_seconds={r["stage"] + "/" + r["role"]: r["http_read_timeout_sec"] for r in receipts},
                      upstream_status=terminal["http_status"], rejected=negative["rejected_count"],
                      incomplete_inventory=not negative["complete"], target_bodies=0)
        (work / "result.json").write_text(json.dumps(report, indent=2))
        print(work.relative_to(root), flush=True)
    finally:
        child.terminate()
        child.join()
        recv.close()
        send.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "wiring", "native-runner"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
