"""Offline SDK acceptance. Only artificial tasks and rooms."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from scenesmith.scene_expert.astra import provider, shadow, bank
from scenesmith.scene_expert.astra.fork import Batch, seal, reconstruct
from scenesmith.scene_expert.astra.joint import ordered_digest
from scenesmith.scene_expert.astra.responses_wire import Ledger, digest
from tests.unit.test_astra_provider import limits, response, Runtime


def test_capacity():
    for binding in (
        "Subject laundry_cart, anchor dryer. ",
        "物体 洗衣车，锚点 烘干机。",
    ):
        for control in ("generic", "geometry"):
            n = len(binding.encode()) + (
                len(bank.PROGRAM.encode())
                if control == "generic"
                else max(
                    len((m + " " + bank.GUIDE).encode())
                    for m in (bank.EXTEND, bank.REDUCE)
                )
            )
            bank.design("misaligned_front", "HPM", n, control, binding)
            with pytest.raises(ValueError):
                bank.design("misaligned_front", "HPM", n - 1, control, binding)


@pytest.fixture
def room(tmp_path):
    pytest.importorskip("pydrake")
    from hydra import compose, initialize_config_dir
    from tests.unit.test_furniture_relation_repair import _scene, _object

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent

    def build(name, dx=0.0):
        path = tmp_path / name
        path.mkdir()
        items = []
        for oid, x, y, w in [
            ("anchor", 0.0, 0.0, 0.6),
            ("subject", 0.8, 0.8, 0.6),
            ("peer", -1.5, 0.0, 0.4),
        ]:
            obj = _object(oid, oid, (x + dx, y, 0.0), (w, w, 0.6))
            obj.bbox_min[2] = 0.0
            obj.bbox_max[2] = 0.6
            items.append(obj)
        return _scene(path, *items)

    return build, cfg


ROLES = dict(subject="subject", anchor="anchor")


def public(dx=0.0):
    return dict(
        roles=ROLES,
        relation="in_front_of",
        centered_boxes=True,
        support="floor",
        preserve=["anchor", "peer"],
        protected=["peer"],
        repaired=False,
        passage=0.1,
        room=[-2.4 + dx, -1.9, 2.4 + dx, 1.9],
        gap=[0.2, 0.8],
    )


def test_receivers(tmp_path, room, monkeypatch, record_property):
    from agents import Agent, Runner, RunConfig
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)

    def count(raw):
        return len(tok.encode(raw.decode()).ids)

    monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")
    build, cfg = room
    lim = dict(limits(), input=120000, per_input=30000, cost=1000000, context=35000)
    identity = dict(
        family="target", geometry="room2", session="receiver", roles=ROLES, budget=lim
    )

    def agent(rt, scene, instructions):
        tools = [
            SceneTools(scene, cfg).tools["get_current_scene_state"],
            FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[
                "move_furniture_tool"
            ],
        ]
        return rt.wrap_tools(
            Agent(name="designer", instructions=instructions, tools=tools), scene
        )

    def config(rt):
        return RunConfig(
            model=provider.model_for(
                rt, "furniture", "designer", "request_design_change"
            ),
            tracing_disabled=True,
        )

    inputs = [
        dict(
            role="user",
            content=[
                dict(type="input_text", text=json.dumps(public())),
                *[
                    dict(type="input_image", image_url="data:image/png;base64," + v)
                    for v in ("YQ==", "Yg==")
                ],
            ],
        )
    ]

    async def collect():
        rt = Runtime(Ledger(tmp_path / "prefix.db", lim), "receiver", "H")
        rt.record_receiver(identity)

        def mock(req):
            if rt.turns:
                return httpx.Response(200, json=response(2))
            call = dict(
                type="function_call",
                id="fc_seen",
                call_id="seen",
                name="get_current_scene_state",
                arguments="{}",
                status="completed",
            )
            return httpx.Response(200, json=response(1, [*response(1)["output"], call]))

        with rt.bind("fixture", httpx.MockTransport(mock)):
            await Runner.run(
                agent(rt, build("receiver"), "Repair"),
                input=inputs,
                run_config=config(rt),
                max_turns=2,
            )
            data = seal(rt, identity)
            await rt.aio.close()
        return data

    data = asyncio.run(collect())
    pin = ordered_digest(data)
    *_, history = reconstruct(data, identity, pin)
    manifest = dict(
        purpose="fast_only",
        offline=True,
        prefix_pin=pin,
        receiver=identity,
        excluded=["held"],
        family="source",
        geometry="room1",
        slot_bytes=350,
        record=bank.EMPTY,
    )

    def plan(source=None):
        m = dict(manifest, record=digest(source) if source else bank.EMPTY)
        return shadow.prepare(data, m, digest(m), source, tmp_path)

    empty = plan()
    assert empty["rank"]["program"] == empty["rank"]["shadow"] == "near"
    assert not empty["rank"]["hit"]
    source = asyncio.run(_paired(room))
    match = plan(source)
    mismatch = plan(dict(source, signature=["other"]))
    audit = {}
    for kind in (
        "instructions",
        "order",
        "orphan",
        "duplicate",
        "image",
        "model",
        "budget",
        "token",
        "valid",
        "match",
        "mismatch",
    ):
        fork = deepcopy({"match": match, "mismatch": mismatch}.get(kind, empty))
        received = {}
        batch = Batch(
            fork,
            count if kind != "token" else lambda _: lim["per_input"] + 1,
            prefix=data,
        )

        async def dispatch(k, b):
            path = Path(b["directory"])
            path.mkdir(exist_ok=True)
            rt = Runtime(
                Ledger(
                    path / (kind + ".db"),
                    dict(lim, context=1) if k == "M" and kind == "budget" else lim,
                ),
                b["session"],
                k,
            )
            rt.attach_repair(b, batch)
            h = deepcopy(history)
            if k == "M":
                if kind == "order":
                    h[1], h[2] = h[2], h[1]
                if kind == "orphan":
                    del h[2]
                if kind == "duplicate":
                    h.extend(h[2:4])
                if kind == "image":
                    h[0]["content"][1:] = reversed(h[0]["content"][1:])

            def receive(req):
                received[k] = json.loads(req.content)
                return httpx.Response(200, json=response(3))

            with rt.bind("fixture", httpx.MockTransport(receive)):
                try:
                    cfg_run = config(rt)
                    if k == "M" and kind == "model":
                        cfg_run.model.model = "other"
                    await Runner.run(
                        agent(
                            rt,
                            build(kind + k),
                            (
                                "altered"
                                if k == "M" and kind == "instructions"
                                else "Repair"
                            ),
                        ),
                        input=h,
                        run_config=cfg_run,
                        max_turns=1,
                    )
                finally:
                    await rt.aio.close()

        if kind in ("valid", "match", "mismatch"):
            asyncio.run(batch.run(dispatch))
            assert (
                received["H"]["input"] == history
                and received["M"] == received["P"]
                and len(batch.tokens) == 3
            )
        else:
            with pytest.raises(ExceptionGroup):
                asyncio.run(batch.run(dispatch))
            assert not received
        audit[kind] = dict(
            transports=len(received),
            body={arm: ordered_digest(body) for arm, body in received.items()},
        )
    with pytest.raises(ValueError):
        reconstruct(data, dict(identity, session="other"), pin)
    bad = deepcopy(data)
    bad["turns"][0][1]["output"][0]["content"][0]["text"] = "foreign"
    with pytest.raises(ValueError):
        reconstruct(bad, identity, pin)
    for key in ("gap", "support", "room"):
        h = deepcopy(history)
        c = public()
        del c[key]
        h[0]["content"][0]["text"] = json.dumps(c)
        assert shadow.observe(h, ROLES) is None
    shifted = asyncio.run(_paired(room, dx=-0.15))
    assert plan(shifted)["rank"] == match["rank"]
    assert audit["valid"]["body"] == audit["match"]["body"] == audit["mismatch"]["body"]
    for key, val in (
        ("damage", True),
        ("pre", "foreign"),
        ("writer", "unknown"),
        ("follow", None),
    ):
        bad = deepcopy(source)
        bad["pair"]["near"][key] = val
        assert plan(bad)["rank"] == empty["rank"]
    record_property(
        "fork_audit",
        json.dumps(
            dict(
                offline=True,
                simulated=True,
                transmission=audit,
                ranking=[f["rank"] for f in (empty, match, mismatch)],
                costs={k: v["cost"] for k, v in empty["view"]["choices"].items()},
                paired_fixture=source["pair"],
            )
        ),
    )
    assert match["rank"]["shadow"] == "far" and match["rank"]["advantage"] > 0
    assert match["rank"]["selected"] == "near" and not match["rank"]["calibrated"]
    assert plan(dict(source, signature=["other"]))["rank"] == empty["rank"]
    assert plan(dict(source, task="renamed"))["rank"] == match["rank"]
    with pytest.raises(ValueError):
        plan(dict(source, family="target"))
    missing = deepcopy(source)
    missing["pair"]["near"]["future_loss"] = None
    assert plan(missing)["rank"] == empty["rank"]


async def _paired(room, dx=0.15, future=0.65, *, pending=None):
    """Two independent native source replays with one fixed synthetic continuation."""
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    build, cfg = room
    paths = {}
    contract = public(dx)
    if pending is not None:
        # Public assignment and per-path move allowance precede both paths.
        contract.update(pending=pending, budget={k: [1, 1] for k in ("near", "far")})
    initial = None
    for label in ("near", "far"):
        scene = build("source" + str(dx) + label + str(future), dx)

        def read():
            return SceneTools(scene, cfg)._get_current_scene_impl()

        start = read()
        hist = [
            dict(
                role="user",
                content=[dict(type="input_text", text=json.dumps(contract))],
            ),
            dict(
                type="function_call",
                name="get_current_scene_state",
                call_id="q",
                arguments="{}",
            ),
            dict(type="function_call_output", call_id="q", output=start),
        ]
        v = shadow.observe(hist, ROLES)
        pt = v["choices"][label]
        tool = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[
            "move_furniture_tool"
        ]

        def frame():
            world = {}
            for key in ("subject", "anchor", "peer"):
                obj = scene.objects[key]
                world[key] = [v.tolist() for v in obj.compute_world_bounds()]
            return dict(unit="m", state=read(), world=world)

        if initial is None:
            initial = frame()
        assert initial["state"] == start and frame() == initial
        steps = paths[label] = []
        for actor, oid, x, y in (
            ("program_fixture", "subject", pt["x"], pt["y"]),
            ("script_fixture", "peer", dx + 0.56, future),
        ):
            cid = f"{future}-{label}-{oid}"
            args = dict(object_id=oid, x=x, y=y, yaw=0.0)
            pre = digest(frame())
            reply = json.loads(
                await tool.on_invoke_tool(
                    SimpleNamespace(context=None, tool_call_id=cid), json.dumps(args)
                )
            )
            steps.append(
                dict(
                    id=cid,
                    pre=pre,
                    tool=tool.name,
                    actor=actor,
                    args=args,
                    reply=reply,
                    post=frame(),
                )
            )
    from scenesmith.scene_expert.astra.continuation import rebuild

    witness = dict(contract=contract, initial=initial, paths=paths)
    return dict(
        fixture=True, family="source", geometry="room1", **witness, **rebuild(**witness)
    )


def test_continuations(tmp_path, room, record_property):
    """Only public text and state returns are available at the decision point."""
    import csv
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.vision_tools import VisionTools
    from scenesmith.scene_expert.astra import run
    from scenesmith.scene_expert.astra.visible import coverage
    from scenesmith.scene_expert.astra.continuation import verified

    build, cfg = room
    with run.CSV.open(encoding="utf-8-sig", newline="") as f:
        prompts = {
            r["ID"]: r["Description"]
            for r in csv.DictReader(f)
            if r["ID"] in run.SOURCES
        }
    reports = {}
    for case, terms in run.SOURCES.items():
        scene = build("public" + case)
        for key, term in zip(("subject", "anchor"), terms[:2]):
            scene.objects[key].description = term
        tool = SceneTools(scene, cfg).tools["get_current_scene_state"]
        allowed = {tool.name}
        hist = [dict(role="user", content=prompts[case])]
        assert coverage(hist, terms, allowed)["action"] == "observe"
        for cid in ("first", "latest"):
            state = asyncio.run(
                tool.on_invoke_tool(
                    SimpleNamespace(context=None, tool_call_id=cid), "{}"
                )
            )
            hist.extend(
                [
                    dict(
                        type="function_call",
                        name=tool.name,
                        call_id=cid,
                        arguments="{}",
                    ),
                    dict(type="function_call_output", call_id=cid, output=state),
                ]
            )
        auxiliary = VisionTools(scene, None, cfg, None).tools["check_reachability"]
        enhanced = allowed | {auxiliary.name}
        assert coverage(hist, terms, enhanced)["next_observations"] == [auxiliary.name]
        summary = asyncio.run(
            auxiliary.on_invoke_tool(
                SimpleNamespace(context=None, tool_call_id="access"), "{}"
            )
        )
        assert isinstance(summary, str) and summary.startswith("Room ")
        enriched = hist + [
            dict(
                type="function_call",
                name=auxiliary.name,
                call_id="access",
                arguments="{}",
            ),
            dict(type="function_call_output", call_id="access", output=summary),
        ]
        record = reports[case] = coverage(enriched, terms, enhanced)
        assert record["auxiliary_returns"][auxiliary.name] == summary
        assert record["unverified_proposal"]["executable"] is False
        assert record["unverified_proposal"]["move_lateral_m"] == pytest.approx(-0.8)
        assert record["bindings"] == ROLES and record["direction"] == [0, 1], record
        assert record["state"]["call"] == "latest" and record["action"] == "abstain"
        assert not record["choices"] and record["interval"] is None
        assert coverage(hist[:-1], terms, allowed)["missing"] == [
            "invalid_public_prefix"
        ]
        assert coverage(hist + hist[-2:], terms, allowed)["missing"] == [
            "invalid_public_prefix"
        ]
        dirty = hist + [
            dict(type="function_call", name="move_furniture_tool", call_id="edit"),
            dict(type="function_call_output", call_id="edit", output="ok"),
        ]
        assert "fresh_state" in coverage(dirty, terms, allowed)["missing"]
        bad = deepcopy(hist)
        bad[-1]["call_id"] = "foreign"
        assert coverage(bad, terms, allowed)["missing"] == ["invalid_public_prefix"]
        bad = deepcopy(hist)
        result = json.loads(state)
        next(row for row in result["objects"] if row["object_id"] == "peer")[
            "description"
        ] = terms[0]
        bad[-1]["output"] = json.dumps(result)
        assert "subject" in coverage(bad, terms, allowed)["missing"]
    probes = {}
    for y, delta in ((0.55, 2 / 3), (0.65, 2 / 3), (1.5, -4 / 3)):
        data = asyncio.run(_paired(room, future=y))
        pair = verified(data)
        near, far = pair["near"], pair["far"]
        assert near["pre"] == far["pre"]
        assert near["receipt"] != far["receipt"] and near["follow"] != far["follow"]
        assert near["harm"]["anchor"] == far["harm"]["anchor"] == (y == 0.55)
        diff = (
            near["immediate"]
            + near["future_loss"]
            - far["immediate"]
            - far["future_loss"]
        )
        assert diff == pytest.approx(delta)
        probes[str(y)] = dict(delta=diff, evidence=data)
    assert (
        len({item["evidence"]["pair"]["near"]["pre"] for item in probes.values()}) == 1
    )
    assert len({digest(item["evidence"]["signature"]) for item in probes.values()}) == 1
    source = probes["0.65"]["evidence"]
    raw = source["initial"]["state"]
    view = shadow.observe(
        [
            dict(role="user", content=json.dumps(source["contract"])),
            dict(
                type="function_call",
                name="get_current_scene_state",
                call_id="q",
                arguments="{}",
            ),
            dict(type="function_call_output", call_id="q", output=raw),
        ],
        ROLES,
    )
    assert not shadow.rank(view, probes["0.55"]["evidence"])["hit"]
    assert shadow.rank(view, source)["shadow"] == "far"
    assert shadow.rank(view, probes["1.5"]["evidence"])["shadow"] == "near"
    rejected = []
    for fault in (
        "link",
        "gap",
        "loss",
        "swap",
        "omit",
        "support",
        "unit",
        "script",
        "landing",
        "actor",
        "id",
        "reply",
        "path",
    ):
        bad = deepcopy(probes["0.55"]["evidence"] if fault == "omit" else source)
        row = bad["pair"]["near"]
        first, second = bad["paths"]["near"]
        if fault == "link":
            second["pre"] = first["pre"]
        if fault == "gap":
            row["clearance"] = 0.77
        if fault == "loss":
            row["future_loss"] = 0
        if fault == "swap":
            bad["paths"]["near"], bad["paths"]["far"] = (
                bad["paths"]["far"],
                bad["paths"]["near"],
            )
        if fault == "omit":
            for r in bad["pair"].values():
                r["damage"] = False
                r["harm"]["anchor"] = False
        if fault == "support":
            first["post"]["world"]["subject"][0][2] = 0.05
        if fault == "unit":
            first["post"]["unit"] = "cm"
        if fault == "script":
            bad["paths"]["near"][1] = deepcopy(
                probes["1.5"]["evidence"]["paths"]["near"][1]
            )
        if fault == "landing":
            first["post"]["world"]["anchor"][0][0] += 0.01
        if fault == "actor":
            first["actor"] = "model"
        if fault == "id":
            second["id"] = first["id"]
        if fault == "reply":
            first["reply"]["success"] = False
        if fault == "path":
            row["checks"][-1]["regions"] = 5
        with pytest.raises(ValueError):
            verified(bad)
        assert not shadow.rank(view, bad)["hit"]
        rejected.append(fault)
    record_property(
        "continuations",
        json.dumps(
            dict(
                public_on_mock_rooms=reports,
                probes=probes,
                rejected=rejected,
                independent_families=0,
                live_requests=0,
            )
        ),
    )
