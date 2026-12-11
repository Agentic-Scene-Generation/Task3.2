"""CPU-only production wiring check. Requires the signed-off engineering plan and AFS originals."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mmap
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from scenesmith.scene_expert import natural_visit
from scenesmith.scene_expert.bank_admission import certified_plan_bytes
from scenesmith.scene_expert.base_worker_observer import observed_service
from scenesmith.scene_expert.group_census import row_sha256
from scenesmith.scene_expert.joint_release import file_hash


def backend(files, pipe, adapter, visual_selection=None, invalid_ir=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, data, status=200):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.send_json(([{"scale": 1}] if adapter.is_set() else []) if self.path == "/lora-adapters" else {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/responses":
                if self.server.fail_next:
                    self.server.fail_next = False
                    self.send_json({"error": {"message": "fixture outage"}}, 503)
                    return
                self.send_json(dict(id="resp_fixture", object="response", model=body["model"],
                    created_at=1, output=[dict(type="message", role="assistant", id="msg_fixture",
                    status="completed", content=[dict(type="output_text", text="summary fixture", annotations=[])])]))
                return
            messages = body["messages"]
            if messages[-1].get("content") == "delayed upstream fixture":
                time.sleep(4)
            tool = any(x["function"]["name"] == "move_furniture_tool" for x in body.get("tools", []))
            message = {"role": "assistant", "content": "Done"}
            finish = "stop"
            if tool and not any(m.get("role") == "tool" for m in messages):
                finish = "tool_calls"
                message.update(content=None, tool_calls=[dict(id="call_move", type="function",
                    function=dict(name="move_furniture_tool", arguments=json.dumps(dict(object_id="chair", x=1., y=2.))))])
            elif (body.get("response_format", {}).get("json_schema") or {}).get("name") == "compiler_semantic_ir":
                from scenesmith.scenebenchmark_critic.intent_schema import INTENT_COMPILER_SEMANTIC_IR_VERSION
                semantic_ir = dict(schema_version=INTENT_COMPILER_SEMANTIC_IR_VERSION, requirements=[
                    dict(requirement_id=f"fixture{i}", kind="unresolved", grounding=f"prompt:{i}",
                         reason="offline wiring fixture only", target_ref=None) for i in range(4)])
                message["content"] = json.dumps({} if invalid_ir is not None and invalid_ir.is_set() else semantic_ir)
            elif visual_selection and body.get("response_format") and any(
                isinstance(m.get("content"), list) and any(b.get("type") == "image_url" for b in m["content"])
                for m in messages
            ):
                message["content"] = json.dumps({"furniture_selections": [
                    {"furniture_id": visual_selection, "suggested_items": "fixture only"}]})
            elif body.get("response_format") or self.headers.get("X-SceneExpert-role") == "task_compiler":
                message["content"] = json.dumps(dict(room_type="office", style="modern"))
            self.send_json(dict(id="completion_fixture", object="chat.completion", created=1,
                model=body["model"], choices=[dict(index=0, finish_reason=finish, message=message)]))

    with ExitStack() as stack:
        for f in files:
            fp = stack.enter_context(f.open("rb"))
            stack.enter_context(mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ))
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        server.fail_next = True
        pipe.send(server.server_port)
        server.serve_forever()


async def exercise_roles(cfg, scene, model):
    from agents import Agent, RunConfig, SQLiteSession, function_tool
    from agents.models.openai_provider import OpenAIProvider
    from scenesmith.agent_utils.base_stateful_agent import BaseStatefulAgent, _run_routed_agent
    from scenesmith.agent_utils.turn_trimming_session import TurnTrimmingSession

    owner = SimpleNamespace(agent_type=SimpleNamespace(value="furniture"),
                            logger=SimpleNamespace(output_dir=scene), _provider_max_retries=lambda: 0)
    client = BaseStatefulAgent._new_provider_client(owner)
    moves = []

    @function_tool
    def move_furniture_tool(object_id: str, x: float, y: float) -> str:
        """CPU furniture tool fixture; acknowledge the requested move."""
        moves.append((object_id, x, y))
        return json.dumps({"success": True})

    try:
        session = TurnTrimmingSession(SQLiteSession("cpu", str(scene / "floor.db")), cfg.floor_plan_agent,
                    stage="floor_plan", scene_path=scene, client_factory=lambda: client)
        items = [dict(role="user", content="original " * 140), dict(role="assistant", content="first answer"),
                 dict(role="user", content="second turn")]
        await session.wrapped_session.add_items(items)
        assert await session.get_items() == items
        recovered = await session.get_items()
        assert "summary fixture" in recovered[0]["content"]
        assert await session.get_items() == recovered
        config = RunConfig(model_provider=OpenAIProvider(openai_client=client, use_responses=False), tracing_disabled=True)
        for role, event in (("designer", "request_initial_design"), ("designer", "request_design_change"),
                            ("critic", "request_critique"), ("planner", "coordinate_stage")):
            tools = [move_furniture_tool] if event == "request_design_change" else []
            agent = Agent(name=role, model=model, tools=tools)
            result, key = await _run_routed_agent(owner, role=role, event=event, starting_agent=agent,
                                                   input="fixture turn", run_config=config)
            assert key and result.final_output == "Done"
        assert moves == [("chair", 1., 2.)]
    finally:
        await client.close()


def control(template: Path, evidence: Path, shared: Path):
    from hydra import initialize_config_dir, compose
    from omegaconf import OmegaConf
    from scenesmith.scene_expert.hooks import build_hook_runner
    from scenesmith.scene_expert.slow_memory.visit_receipts import SUFFIX, seal_native_state, expected_states

    root = Path.cwd().resolve()
    plan = json.loads(template.read_bytes())
    if plan["purpose"] != "engineering_control" or plan["target"]["case_id"] != "419":
        raise ValueError("use the reviewed 419 engineering control only")
    plan["pair_id"] = evidence.name
    for ref in plan["source_files"]:
        ref["sha256"] = file_hash(root / ref["path"])
    weights = [shared / name for name in ("fixture.gguf", "mmproj.gguf")]
    for f in weights:
        f.write_bytes(f.name.encode() * 300)
    policy = json.loads((root / plan["behavior_policy"]["path"]).read_bytes())
    policy.update(base_sha256=file_hash(weights[0]), mmproj_sha256=file_hash(weights[1]))
    policy_path = evidence / "policy.json"
    policy_path.write_text(json.dumps(policy))
    plan["behavior_policy"] = dict(path=policy_path.relative_to(root).as_posix(), sha256=file_hash(policy_path))
    plan["policy_content_sha256"] = row_sha256(policy)
    time.sleep(1.2)
    ctx = multiprocessing.get_context("fork")
    reader, sender = ctx.Pipe(False)
    adapter = ctx.Event()
    listener = ctx.Process(target=backend, args=(weights, sender, adapter))
    listener.start()
    try:
        if not reader.poll(10):
            raise RuntimeError("fixture backend did not start")
        plan["service"] = dict(port=reader.recv(), base_path=str(weights[0]), mmproj_path=str(weights[1]))
        path = evidence / "plan.json"
        path.write_text(json.dumps(plan))
        cmd = ["bash", "scripts/run_sceneexpert_policy_pair.sh", "--plan", str(path)]
        preview = json.loads(subprocess.check_output([*cmd, "--dry-run"]))
        output = Path(preview["controls"]["OUTPUT_ROOT"])
        output.mkdir(parents=True, exist_ok=False)
        launch = dict(preview["launch_preview"], source="engineering_control")
        (output / "policy_run_receipt.json").write_text(json.dumps(launch))
        target, case = natural_visit.selected_target(root, plan)
        (output / "bank_admission.json").write_bytes(certified_plan_bytes(root, plan, {target["case_id"]: case}))
        os.environ.update(preview["controls"])
        scene = output / launch["native_scene"]
        scene.mkdir(parents=True)
        def must_reject(operation, message):
            try:
                operation()
            except ValueError as exc:
                assert message in str(exc), exc
            else:
                raise AssertionError(f"unexpected acceptance: {message}")

        def probe(service, policy_controls, model_root):
            dest = Path(tempfile.mkdtemp(dir=evidence))
            with observed_service(root, dest, dict(plan, service=service),
                                  dict(launch, repair_policy=policy_controls), shared_root=model_root):
                pass

        service = plan["service"]
        must_reject(lambda: probe(service, policy, root), "outside deployed")
        must_reject(lambda: probe(service, dict(policy, base_sha256="0"*64), shared), "frozen base")
        must_reject(lambda: probe(service, dict(policy, mmproj_sha256="0"*64), shared), "projection differs")
        impostor = shared / "unmapped.gguf"
        impostor.write_bytes(weights[0].read_bytes())
        must_reject(lambda: probe(dict(service, base_path=str(impostor)), policy, shared), "does not map")
        adapter.set()
        must_reject(lambda: probe(service, policy, shared), "adapter inventory")
        adapter.clear()
        with observed_service(root, output, plan, launch, shared_root=shared) as endpoint:
            os.environ.update(OPENAI_BASE_URL=endpoint, OPENAI_API_KEY="offline-fixture")
            with initialize_config_dir(version_base=None, config_dir=str(root / "configurations")):
                cfg = compose(config_name="config", overrides=["experiment=scene_rsi_community"])
            resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)
            import copy
            from scenesmith.scene_expert.experiment_identity import NATURAL_VISIT, stable_control_signature
            from scenesmith.scene_expert.bank_admission import verify_bank_bytes
            import shutil
            for field in ("arm", "writer", "resume"):
                invalid = copy.deepcopy(resolved)
                se = invalid["experiment"]["scene_expert"]
                if field == "arm":
                    se.setdefault("evaluation", {})["arm"] = "adapter"
                elif field == "writer":
                    se["components"]["memory_writer"]["enabled"] = True
                else:
                    invalid["experiment"]["pipeline"]["resume_from_path"] = "/fixture"
                must_reject(lambda: stable_control_signature(invalid, controlled_dimension=NATURAL_VISIT), "single-base")
            invalid_bank = evidence / "altered_bank"
            invalid_bank.mkdir()
            for name in plan["memory_sha256"]:
                shutil.copyfile(root / plan["memory_dir"] / name, invalid_bank / name)
            (invalid_bank / "events.jsonl").write_text("changed")
            must_reject(lambda: verify_bank_bytes(invalid_bank, plan["memory_sha256"]), "changed")
            hook = build_hook_runner(prompt=case.prompt, scene_id=case.scene_index, output_dir=scene.parent, cfg_dict=resolved)
            assert hook is not None
            asyncio.run(exercise_roles(cfg, scene, policy["base_model"]))
        for stage, suffix in SUFFIX.items():
            state = scene / suffix
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_text(json.dumps({"fixture": stage}))
            seal_native_state(stage, state)
        seals = expected_states(root, output, launch)
        assert set(seals) == set(SUFFIX)
        from scenesmith.scene_expert.base_worker_observer import reconcile
        from scenesmith.scene_expert.policy_pair import _write_terminal

        reconcile(output, launch, plan["behavior_policy"]["sha256"], policy["fast_sha256"])
        _write_terminal(output, launch, 0, assigned={target["case_id"]: case})
        inspect = subprocess.run([*cmd, "--inspect"], capture_output=True)
        assert inspect.returncode == 0, (inspect.stderr, inspect.stdout)
        ledger = json.loads(inspect.stdout)
        assert not ledger["trajectories"] and len(ledger["ledger"]) == 1
        row, = ledger["ledger"]
        assert row["reach"] == "yes" and row["delivery"] == "unknown" and not row["integrity_errors"]
        assert row["tool_returns"] == dict(accepted=1, rejected=0, unknown=0) and row["verified_responses"] == 2
        dispatch_dir = output / "application_dispatch" / target["case_id"]
        rows = [json.loads(p.read_bytes()) for p in dispatch_dir.glob("*.dispatch.json")]
        worker = output / "worker_requests"
        summaries = [json.loads((worker / (r["request_id"]+".end.json")).read_bytes())["http_status"]
                     for r in rows if r["role"] == "session_summary"]
        assert sorted(summaries) == [200, 503]
        repair = [r for r in rows if "request_body" in r]
        assert len(repair) == 2 and all(r["event"] == "request_design_change" for r in repair)
        assert all((worker / (r["request_id"]+".end.json")).is_file() for r in rows)
        assert len(list((output / "repair_wire").rglob("*.json"))) == 4
        report = dict(plan=path.relative_to(root).as_posix(), output=output.relative_to(root).as_posix(),
                      scope="engineering_control", hook=type(hook).__name__, transport=launch["transport"],
                      roles=[(r["role"],r["event"]) for r in rows], summary_statuses=sorted(summaries),
                      repair_calls=len(repair), tool_returns=1, seals=seals, export_ledger=ledger["ledger"],
                      eligible_natural_trajectories=0)
        (evidence / "wiring.json").write_text(json.dumps(report, indent=2))
        print(evidence)
    finally:
        listener.terminate()
        listener.join()
        reader.close()
        sender.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engineering-plan", required=True, type=Path)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHON_BIN=sys.executable, HF_HUB_OFFLINE="1",
                      OPENAI_AGENTS_DISABLE_TRACING="1")
    out = Path(tempfile.mkdtemp(prefix="native_visit_", dir="tmp/sceneexpert_loop")).resolve()
    print(out, flush=True)
    with tempfile.TemporaryDirectory() as shared:
        control(args.engineering_plan, out, Path(shared))
