"""Serial Astra acceptance. Real SDK and tools, synthetic room, no network."""

import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace
from pathlib import Path

import httpx
import pytest

from scenesmith.scene_expert.astra import (
    audit,
    bank,
    capture,
    oriented as o,
    provider,
    run,
)
from scenesmith.scene_expert.astra.responses_wire import digest, sha, MODEL
from scenesmith.scene_expert.astra.worker import astra_worker
from tests.unit.test_astra_memory import compiled, CSV
from tests.unit.test_astra_provider import response, limits, Runtime


def _packet(root, rev, prompt, spec):
    flags = dict(
        enabled=True, mode="harness_only", components=dict(structured_llm=True)
    )
    cfg = {k + "_agent": {"openai": {"model": MODEL}} for k in run.STAGES}
    cfg.update(
        scene_expert=flags,
        experiment=dict(
            scene_expert=flags,
            prompts=[prompt],
            num_workers=1,
            scene_retry_attempts=0,
            pipeline=dict(
                start_stage="floor_plan", stop_stage="manipuland", parallel_rooms=False
            ),
        ),
    )
    roles = run.SOURCES["461"]
    gates = "assignment family_audit geometry_audit outbound_media retention reuse protocol billing runtime".split()
    packet = dict(
        roles=roles,
        spec=spec,
        source=o.source(CSV, "461", *roles)[1],
        revision=rev,
        split="development",
        run=root.name,
        arm="X",
        parent=bank.EMPTY,
        purpose="fast_only",
        export=False,
        teacher_eligible=False,
        expiry=4102444800,
        family="fixture",
        approved_roles=sorted(limits()["roles"]),
        pins={k: digest(k) for k in gates},
        limits=dict(limits(), currency="mock", returned_model="deployment-version"),
        resolved_config=cfg,
    )

    roster = dict(
        owner="B",
        phase="development",
        execution_order=["A", "B"],
        approved=True,
        reviewer="mock_PI",
        isolated=True,
        training=False,
        official_test=False,
        family=packet["family"],
        source=packet["source"],
        run=root.name,
        budget=digest(packet["limits"]),
        a_terminal_sha256=digest("mock_A_terminal"),
    )
    packet["development"] = roster
    packet["pins"]["assignment"] = digest(roster)
    return packet


def test_development_only(tmp_path):
    packet = _packet(tmp_path, {}, None, {})
    assert run.development_assignment(packet)["training"] is False
    for key, value in (("split", "TRAIN"), ("run", "different"), ("limits", {})):
        with pytest.raises(ValueError):
            run.development_assignment(dict(packet, **{key: value}))
    for key, value in (
        ("training", True),
        ("official_test", True),
        ("approved", False),
        ("execution_order", ["B", "A"]),
        ("a_terminal_sha256", ""),
    ):
        bad = deepcopy(packet)
        bad["development"][key] = value
        bad["pins"]["assignment"] = digest(bad["development"])
        with pytest.raises(ValueError):
            run.development_assignment(bad)
    with pytest.raises(ValueError):
        bank.publish(tmp_path, bank.EMPTY, packet, {}, approved_review_sha="")


def _trial(tmp_path, mode, monkeypatch):
    pytest.importorskip("pydrake")
    from agents import Runner, ModelSettings
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from tests.unit.test_furniture_relation_repair import _object, _scene
    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )
    from scenesmith.experiments import indoor_scene_generation
    from scenesmith.scene_expert.slow_memory import repair_group as group

    with initialize_config_dir(
        version_base=None, config_dir=str(CSV.parents[2] / "configurations")
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    root = tmp_path / "cold"
    root.mkdir()
    spec, prompt, contract = compiled("461")
    rev = run.revision()
    packet = _packet(root, rev, prompt, spec)
    plan = tmp_path / "mock.json"
    plan.write_text(json.dumps(packet))
    for k in (
        "SCENERSI_B_WORKER",
        "SCENERSI_B_SCOPE",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    for k in (
        "OPENAI_AGENTS_DISABLE_TRACING",
        "OPENAI_AGENTS_DONT_LOG_MODEL_DATA",
        "OPENAI_AGENTS_DONT_LOG_TOOL_DATA",
    ):
        monkeypatch.setenv(k, "1")
    monkeypatch.setenv("SCENERSI_B_APPROVED_PLAN_SHA256", sha(plan.read_bytes()))
    monkeypatch.setenv("SCENERSI_B_ASTRA_KEY", "offline-test")
    sent = []
    inventory = []
    agents = []

    def wire(req):
        b = json.loads(req.content)
        sent.append(b)
        assert b["parallel_tool_calls"] is False
        assert [t["name"] for t in b["tools"]] == inventory
        assert group.MOVE in inventory and len(inventory) > 6
        i = len(sent)
        args = [
            dict(object_id="s", x=0.0, y=y, yaw=0.0)
            for y in ([0.7] if mode == "single" else [-1.0, 0.7])
        ]

        def call(n):
            return dict(
                type="function_call",
                id=f"fc_{n}",
                name=group.MOVE,
                call_id=f"call_{n}",
                arguments=json.dumps(args[n]),
                status="completed",
            )

        if mode == "parallel":
            return httpx.Response(200, json=response(i, [call(0), call(1)]))
        if i > 1:
            out = b["input"][-1]
            assert (
                out["type"] == "function_call_output"
                and out["call_id"] == f"call_{i-2}"
            )
            assert json.loads(out["output"])["success"]
        return httpx.Response(
            200, json=response(i, [call(i - 1)] if i <= len(args) else None)
        )

    bind = Runtime.bind
    monkeypatch.setattr(
        Runtime,
        "bind",
        lambda self, key: bind(self, "offline-test", httpx.MockTransport(wire)),
    )

    @astra_worker
    def furniture_fixture(cfg_dict):
        rt = provider.current()
        room = root / "scene/one/room_test_room"
        room.mkdir(parents=True)
        (room / "room.sdf").write_text("<sdf/>")
        items = []
        for oid, name, pos in [
            ("a", "workbench", (0.0, 0.0, 0.0)),
            ("s", "stool", (-1.0, -1.0, 0.0)),
        ]:
            obj = _object(oid, name, pos, (0.6, 0.6, 0.6))
            obj.metadata["semantic_name"] = name
            obj.bbox_min[2] = 0.0
            obj.bbox_max[2] = 0.6
            obj.geometry_path = room / f"{oid}.obj"
            obj.geometry_path.write_text(f"# fixture {oid}")
            items.append(obj)
        scene = _scene(room, *items, text=prompt)
        for wall in scene.room_geometry.walls:
            scene.objects[wall.object_id] = wall
        capture.witness(rt, "prefix", scene, contract=contract)
        assert not bank.planner_pack(rt, "furniture", prompt, contract, {}).selections
        cls = provider.agent_class(StatefulFurnitureAgent)
        owner = object.__new__(cls)
        owner.cfg = cfg
        owner.scene = scene
        owner.asset_manager = owner.rendering_manager = owner.blender_server = (
            owner.context_image_path
        ) = None
        owner._get_agent_instructions = (
            lambda **kw: "Move the stool using visible information."
        )
        owner._get_model_settings = lambda **kw: ModelSettings(max_tokens=2048)
        tools = owner._create_designer_tools()
        inventory.extend(t.name for t in tools)
        agent = owner._create_designer_agent(tools=tools)
        agents.append(agent)
        config = owner._create_run_config(
            role="designer", event="request_design_change"
        )
        config.tracing_disabled = True
        result = asyncio.run(
            Runner.run(agent, input=prompt, run_config=config, max_turns=3)
        )
        assert result.final_output == '{"ok":true}'
        for phase in ("adopted", "returned", "furniture"):
            capture.witness(rt, phase, scene)
        house = room.parent / "combined_house/house_state.json"
        house.parent.mkdir()
        house.write_text(json.dumps(dict(rooms={scene.room_id: scene.to_state_dict()})))
        capture.delivery(house)
        with rt.ledger.transaction() as db:
            rows = rt.ledger.records(db)
        (start,) = [r for r in rows if r["kind"] == "decision_start"]
        assert {r["decision"] for r in rows if r["kind"] == "sent"} == {
            start["decision"]
        }

    monkeypatch.setattr(
        indoor_scene_generation,
        "IndoorSceneGenerationExperiment",
        lambda config: SimpleNamespace(
            generate_scenes=lambda: furniture_fixture(
                OmegaConf.to_container(config, resolve=True)
            )
        ),
    )
    if mode == "parallel":
        with pytest.raises(Exception) as err:
            run.cold(plan, root, rev)
        cause = err.value
        while cause.__cause__ is not None:
            cause = cause.__cause__
        assert "parallel or duplicate calls" in str(cause)
        assert (
            json.loads((root / "accounting.json").read_bytes())["executed_tools"] == 0
        )
        return []
    run.cold(plan, root, rev)
    accounting = json.loads((root / "accounting.json").read_bytes())
    assert accounting["clean"] and accounting["executed_tools"] == len(sent) - 1
    events = []
    for seq in range(1, len(sent)):
        e = dict(
            audit.collect(root, seq, "cold", "X"),
            archive=str(root),
            run="cold",
            arm="X",
        )
        fs = e["frames"]
        for f in fs:
            f.update(
                protected=dict.fromkeys(o.PROTECTIONS, True),
                front=[0, 1],
                front_visible=True,
            )
        start, end = [f["state"] for f in fs if f["phase"] in ("before", "runner")]
        e.update(
            spec=spec,
            prompt=prompt,
            complete=True,
            prior_complete=True,
            scene_passed=False,
            guards=sorted(o.PROTECTIONS),
            review=dict(adopted=True, final=True, damage=False),
            actor="designer",
            # Historical mock-bank regression only. The development plan cannot publish.
            task="461",
            event_id=str(seq),
            family="fixture",
            geometry="one",
            split="TRAIN",
            purpose="fast_only",
            frozen_bank=bank.EMPTY,
            condition="misaligned_front",
            proposal_matches_execution=True,
            action_replay=digest([e["calls"], start, end]),
        )
        s = audit.handoff(e)
        assert not group.supported_group(s, ("s", "a"))
        proof = asyncio.run(
            group.replay_reply_group(
                s, s["calls"][0]["actions"], s["edits"], furniture_cfg=cfg
            )
        )
        assert audit._matched_replay(e, proof) and len(proof["steps"]) == 1
        assert not audit._matched_replay(e, None)
        events.append((e, proof))
    monkeypatch.setattr(Runtime, "bind", bind)
    monkeypatch.delenv("SCENERSI_B_WORKER", raising=False)
    return events, agents[0], sent[0]["tools"]


@pytest.mark.parametrize("mode", ["single", "parallel", "serial"])
def test_serial_cold(tmp_path, mode, monkeypatch):
    events = _trial(tmp_path, mode, monkeypatch)
    if mode == "parallel":
        assert not events
        return
    events, agent, tools = events
    if mode == "serial":
        (first, _), (last, _) = events
        assert first["next_writer"] == "model" and not first["controller"]
        assert first["group"]["decision"] == last["group"]["decision"]
        assert all(not bank.procedure(e, o.assess(e)) for e, _ in events)
        assert audit.sequence(events)["eligible"]
        assert not audit.sequence(events[::-1])["eligible"]
        for key in ("feedback", "decision", "returned_feedback"):
            altered = deepcopy(events)
            altered[1][0]["group"][key] = []
            assert not audit.sequence(altered)["eligible"]
        for key in ("rollback", "controller"):
            altered = deepcopy(events)
            altered[0][0][key] = True
            assert not audit.sequence(altered)["eligible"]
        return
    ((e, proof),) = events
    reading = o._assess(e)
    assert reading["credit"] == "net_repair" and bank.procedure(e, reading)
    r = dict(
        scope="fast_only",
        parent=bank.EMPTY,
        event_sha=digest(e),
        readings=[dict(reviewer=k, blind=True, states=e["review"]) for k in "ab"],
        credit=reading["credit"],
        step_sha=digest(bank.procedure(e, reading)),
        novel_over_program=True,
        evidence_confirmed=True,
        replay=dict(
            producer="A",
            run=e["run"],
            ledger=e["ledger"],
            checker=e["checker"],
            group=e["group"],
            pre=e["calls"][0]["pre"],
            steps=[[c["call_id"], c["post"], c["result"]] for c in e["calls"]],
            observations=[
                digest(
                    [
                        f["pin"],
                        f["assets"],
                        f["report"],
                        f["protected"],
                        f["front"],
                        f["front_visible"],
                    ]
                )
                for f in e["frames"]
            ],
            house=e["frames"][-1]["pin"],
        ),
    )

    def publish():
        return bank.publish(
            tmp_path / "fixture_bank", bank.EMPTY, e, r, approved_review_sha=digest(r)
        )[0]

    assert publish() == "NOOP"
    for key in (
        "result_sha256",
        "input_sha256",
        "frame_sha256",
        "call_id",
        "keep_sha256",
    ):
        bad = deepcopy(proof)
        (bad if key == "keep_sha256" else bad["steps"][0])[key] = "invalid"
        r["replay"]["native_replay"] = bad
        assert publish() == "NOOP"
    for name in ("duplicate", "mixed", "missing"):
        bad = deepcopy(e)
        if name == "duplicate":
            bad["calls"] *= 2
        elif name == "missing":
            bad["calls"] = []
        else:
            bad["calls"].append(dict(name="observe_scene"))
        assert not audit._matched_replay(bad, proof)
    r["replay"]["native_replay"] = proof
    assert publish() == "published"
    _read_only(tmp_path / "fixture_bank", agent, tools)
    (Path(e["room"]) / "s.obj").write_bytes(b"wrong asset")
    assert not audit._matched_replay(e, proof)


def _read_only(root, agent, tools):
    from agents import Runner, RunConfig
    from scenesmith.scene_expert.astra.joint import ordered_digest
    from tests.unit.test_astra_memory import allocation
    from scenesmith.scene_expert.astra.responses_wire import Ledger

    parent = bank.load(root)[0]
    spec, prompt, contract = compiled("467")
    obs = dict(
        anchor_front_visible=True,
        subject_visible=True,
        misaligned_front=True,
        repaired=False,
        front_gap=2.0,
        min_gap=0.2,
        max_gap=0.8,
        lateral_offset=1.0,
    )
    assert bank.geometry_program(obs) == bank.REDUCE + " " + bank.GUIDE
    assert (
        bank.geometry_program(dict(obs, front_gap=-1.0))
        == bank.EXTEND + " " + bank.GUIDE
    )
    assert bank.geometry_program(dict(obs, front_gap=None)) == bank.PROGRAM
    images = [
        dict(type="input_image", image_url="data:image/png;base64," + k)
        for k in ("YQ==", "Yg==")
    ]
    history = [
        dict(
            role="user",
            content=[
                dict(type="input_text", text=prompt),
                *images,
                dict(type="input_text", text=json.dumps(obs, sort_keys=True)),
            ],
        )
    ]
    for trial, control, size, gap in (
        ("short", "generic", 220, -1.0),
        ("memory", "generic", 350, -1.0),
        ("strong", "geometry", 350, -1.0),
        ("conflict", "geometry", 350, 2.0),
    ):
        obs["front_gap"] = gap
        history[0]["content"][-1]["text"] = json.dumps(obs, sort_keys=True)
        binding = "Subject %s, anchor %s. " % bank.endpoints(spec)
        plan = bank.design("misaligned_front", "MPH", size, control, binding)
        branch_budget = dict(
            limits(), input=200000, per_input=100000, cost=1000000, context=110000
        )
        r = dict(
            allocation([obs]),
            task="467",
            family="laundry",
            geometry="two",
            split="TRAIN",
            parent=parent,
            spec=spec,
            prompt=prompt,
            contract=contract,
        )
        r.update(plan=plan, plan_pin=digest(plan))
        for k, p in r["points"].items():
            p.update(
                visible_history=[dict(history[0], public_observation=obs)],
                images=list(map(ordered_digest, images)),
                tools=tools,
                directory=str(root.parent / (trial + k)),
                budget=branch_budget,
            )
        bad = deepcopy(r)
        bad["points"]["H"]["images"].reverse()
        with pytest.raises(ValueError):
            bank.repair_fork(root, parent, bad)
        bad = deepcopy(r)
        bad["observations"][0]["front_gap"] = gap + 1.0
        with pytest.raises(ValueError):
            bank.repair_fork(root, parent, bad)
        miss = deepcopy(r)
        miss["observations"][0]["repaired"] = True
        for p in miss["points"].values():
            p["visible_history"][0]["content"][-1]["text"] = json.dumps(
                miss["observations"][0], sort_keys=True
            )
        assert bank.repair_fork(root, parent, miss)["arms"] == {}
        fork = bank.repair_fork(root, parent, r)
        assert (
            fork["reached"] and fork["read_only"] and list(fork["arms"]) == list("MPH")
        )
        received = {}
        from scenesmith.scene_expert.astra.fork import Batch

        batch = Batch(fork, len)

        async def dispatch(k, branch):
            path = Path(branch["directory"])
            path.mkdir()
            rt = Runtime(Ledger(path / "wire.db", branch_budget), k, k)
            rt.attach_repair(branch, batch)

            def receive(req):
                received[k] = json.loads(req.content)
                return httpx.Response(200, json=response(1))

            with rt.bind("fixture", httpx.MockTransport(receive)):
                config = RunConfig(
                    model=provider.model_for(
                        rt, "furniture", "designer", "request_design_change"
                    ),
                    tracing_disabled=True,
                )
                await Runner.run(
                    agent.clone(instructions="Use only visible information."),
                    input=deepcopy(history),
                    run_config=config,
                    max_turns=1,
                )
                await rt.aio.close()
            assert rt.repair_seen

        asyncio.run(batch.run(dispatch))
        assert received["H"]["input"] == history
        for k in "PM":
            ref = deepcopy(received["H"])
            ref["input"].append(dict(role="developer", content=fork["arms"][k]["slot"]))
            assert ordered_digest(ref) == ordered_digest(received[k])
        if trial == "short":
            assert (
                received["M"] == received["P"]
                and fork["arms"]["M"]["rejections"][-1][1] == "slot budget"
            )
        elif trial == "memory":
            assert (
                received["M"] != received["P"]
                and bank.EXTEND in received["M"]["input"][-1]["content"]
            )
        else:
            assert received["M"] == received["P"]
            assert bool(fork["arms"]["M"]["rejections"]) == (trial == "conflict")
            assert (bank.REDUCE if trial == "conflict" else bank.EXTEND) in received[
                "P"
            ]["input"][-1]["content"]
    assert bank.load(root)[0] == parent
