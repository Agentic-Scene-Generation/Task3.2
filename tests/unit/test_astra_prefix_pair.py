"""Offline-only, anonymous controls. No images or outcomes from a real task."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scenesmith.scene_expert.astra import bank, dev_memory as dm, provider
from scenesmith.scene_expert.astra import prefix_pair as pair
from scenesmith.scene_expert.astra.campaign_budget import (
    Campaign,
    CampaignLedger,
    Window,
    TARGET_CLOSE,
)
from scenesmith.scene_expert.astra.decision_audit import DecisionAudit, synthetic_audit
from scenesmith.scene_expert.astra.dev_replay import encode
from scenesmith.scene_expert.astra.responses_wire import digest, parse, require, sha
from tests.unit.test_astra_campaign import NOW, terms, writer
from tests.unit.test_astra_dev_cycle import _obs, _card


def _plan() -> Campaign:
    d = terms().model_dump()
    d.update(mode="prefix_pair", returned_model="deployment-version")
    for a, s in d["segments"].items():
        cold = a in "XY"
        roles = (
            dict(designer=3, critic=1, planner=1, task_compiler=1, global_planner=1)
            if cold
            else dict(designer=1)
        )
        s.update(
            roles=roles, per_input=32000, per_output=2048, seconds=1300 if cold else 850
        )
    d["available"] = dict(requests=16, input=512000, output=32768, cost=170000)
    return Campaign.model_validate(d)


def _grid() -> list:
    rows = []
    for gap in (-0.1, 0.1, 0.7, 1.0):
        for lateral in (-0.2, 0.2):
            for text in (bank.EXTEND, bank.REDUCE):
                c = _card().model_copy(update={"instruction": text})
                o = _obs(front_gap=gap, lateral_offset=lateral)
                pt = dm.Opportunity(
                    index=0,
                    event=c.event,
                    pre=digest(0),
                    observation=o,
                    already_placed=True,
                    indivisible_batch=False,
                )
                result = dm.project(c, o, o.options)
                assert result == ("redundant" if text in o.program() else "conflict")
                assert dm.first_opportunity(c, [pt]) is None
                with pytest.raises(ValueError):
                    dm.slots(c, pt)
                rows.append(
                    dict(gap=gap, lateral=lateral, step=text, verdict=result, sent=0)
                )
    return rows


def test_projection_and_rotation() -> None:
    assert len(_grid()) == 16

    def rectangle(d: float, x: float, y: float) -> list:
        return [[d + i * x, j * y] for i in (-1, 1) for j in (-1, 1)]

    anchor = rectangle(0, 0.3, 0.3)
    assert dm.offsets(anchor, rectangle(1, 0.1, 0.4), [1, 0])[0] == pytest.approx(0.6)
    assert dm.offsets(anchor, rectangle(1.1, 0.4, 0.1), [1, 0])[0] == pytest.approx(0.4)
    for axis in ([0, 0], [float("nan"), 1]):
        with pytest.raises(ValueError):
            dm.offsets(anchor, anchor, axis)
    for gap in (0.1, 0.2, 0.6, 0.7):
        o = _obs(front_gap=gap, lateral_offset=0.0)
        card = _card()
        assert dm.project(card, o, o.options) == "eligible"
        for update, outcome in (
            (dict(orders=[]), "unknown"),
            (dict(orders=["use_views"]), "conflict"),
            (dict(orders=["read_first"]), "redundant"),
            (dict(door_observed=False), "unknown"),
            (dict(state_already_checked=True), "redundant"),
            (dict(support_observed=False), "unknown"),
            (dict(tools=[dm.READ]), "unknown"),
        ):
            assert dm.project(card, o, o.options.model_copy(update=update)) == outcome
        for bad in (_obs(safe=False), _obs(front_gap=None), _obs(visible_front=None)):
            assert dm.project(card, bad, bad.options) == "unknown"
        assert (
            dm.project(
                _card(True),
                o,
                o.options.model_copy(update={"tools": [dm.MOVE, dm.READ]}),
            )
            == "unknown"
        )
        for lateral in (0.0, 0.2):
            pt = dm.Opportunity(
                index=0,
                event=card.event,
                pre=digest(0),
                observation=_obs(front_gap=gap, lateral_offset=lateral),
                already_placed=True,
                indivisible_batch=False,
            )
            hints = dm.slots(card, pt)
            assert all(
                t.count(bank.GUIDE) == 1 and t.startswith(pt.observation.program())
                for t in hints.values()
            )
            assert card.instruction in hints["M"] and card.instruction not in hints["P"]


def test_prefix_reservations(tmp_path: Path) -> None:
    plan = _plan()
    assert plan.order == tuple("XYMP")
    with pytest.raises(ValueError):
        writer(tmp_path, "M", plan=plan)
    for key in ("requests", "input", "output", "cost"):
        raw = plan.model_dump()
        raw["available"][key] = 1
        with pytest.raises(ValueError):
            Campaign.model_validate(raw)
    for arm in "XMP":
        raw = plan.model_dump()
        raw["segments"][arm]["roles"].pop("designer")
        with pytest.raises(ValueError):
            Campaign.model_validate(raw)
    (tmp_path / "late").mkdir()
    with pytest.raises(ValueError, match="late prefix"):
        writer(
            tmp_path / "late",
            clock=lambda: TARGET_CLOSE - 30600 - 28800 - 300,
            plan=plan,
        )


def test_synthetic_audit_cannot_be_promoted() -> None:
    for key, val in (("training", True), ("official_test", True), ("synthetic", False)):
        with pytest.raises(ValueError):
            DecisionAudit.model_validate(dict(synthetic_audit(), **{key: val}))
    for key, val in (
        ("pre_sha256", digest(123)),
        ("point_sha256", digest(123)),
        ("terminal", digest(123)),
        ("executed", True),
        ("cost_units", -1),
    ):
        data = synthetic_audit()
        data["arms"]["M"][key] = val
        with pytest.raises(ValueError):
            DecisionAudit.model_validate_json(encode(data))
    data = synthetic_audit()
    del data["arms"]["P"]
    with pytest.raises(ValueError):
        DecisionAudit.model_validate(data)


def _call(name: str, suffix: str) -> dict:
    args = {} if name in (dm.READ, dm.ACCESS, "observe_scene") else {"object_id": "s"}
    if name == dm.MOVE:
        args.update(x=0.0, y=0.9, yaw=0.0)
    return dict(
        type="function_call",
        name=name,
        arguments=json.dumps(args),
        id="msg" + suffix,
        call_id="id" + suffix,
        status="completed",
    )


async def _source(private: Path, ledger: CampaignLedger, cfg: object) -> None:
    import httpx
    from agents import Agent, ModelSettings, RunConfig, Runner
    from tests.unit.test_astra_cycle_replay import _room, _panel
    from tests.unit.test_astra_provider import response
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools

    arm = ledger.window.arm
    root = private / arm
    root.mkdir()
    room = root / "room"
    scene = _room(room, 0.2 if arm == "X" else 0.0)
    scene.scene_dir = room
    tools = pair.native_tools(scene, cfg)
    history = [_panel(0, SceneTools(scene, cfg)._get_current_scene_impl())]
    rt = provider.Runtime(ledger, ledger.window.run, arm)
    rt.scope = {"dir": str(root)}
    wires = []

    def wire(req: httpx.Request) -> httpx.Response:
        idx = len(wires)
        require(len(parse(req.content)["tools"]) == 13, "lost declaration")
        wires.append(sha(req.content))
        require(len(wires) <= (3 if arm == "X" else 1), "extra baseline")
        calls = (
            None
            if arm == "Y" or idx == 2
            else [_call([dm.READ, dm.MOVE][idx], arm + str(idx))]
        )
        return httpx.Response(200, json=response(arm + str(idx), calls))

    observation = _obs()
    observed = observation.model_copy(
        update={
            "options": observation.options.model_copy(
                update={"tools": [t.name for t in tools]}
            )
        }
    )
    if arm == "Y":
        version = ledger.proof("X")
        donor = dm.read_version(private / "b461_dev_cycle_v1", version)
        require(donor.provenance == "synthetic" and donor.card, "expected test card")

        def observe(body: dict) -> tuple:
            view = observed if len(body["input"]) > 1 else _obs(options=None)
            return (
                view,
                True,
                False,
                dict(
                    scene=scene,
                    room=room,
                    seed=46102,
                    source={"fixture": True},
                    layout={"fixture": arm},
                    image_policy={"engine": "fixture"},
                ),
            )

        rt.receiver_boundary = pair.Boundary(private, donor.card, version, observe)
    with rt.bind("offline-test", httpx.MockTransport(wire)):
        agent = rt.wrap_tools(
            Agent(
                name="Designer",
                instructions="Use public fixture observations.",
                tools=tools,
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
            result = await Runner.run(agent, input=history, run_config=rc, max_turns=3)
            if arm == "Y":
                prefix = result.to_input_list() + [
                    _panel(1, SceneTools(scene, cfg)._get_current_scene_impl())
                ]
                await Runner.run(agent, input=prefix, run_config=rc, max_turns=1)
                raise AssertionError("missed fork")
        except provider.PrefixCaptured:
            require(
                arm == "Y" and rt.receiver_boundary.pin and len(wires) == 1,
                "wrong STOP",
            )
        finally:
            await rt.aio.close()
    require(ledger.report()["clean"], "cold protocol failed")
    if arm == "X":
        with ledger.transaction() as db:
            rows = ledger.records(db)
        require(
            dm.witnessed_order(rows, 2, rt.run, "X", "net_repair"),
            "missing read-before-move",
        )
        # This witnessed order has no five-stage outcome. It is a synthetic transport stimulus only.
        card = dm.Card(
            kind="net_repair",
            instruction=dm.READ_FIRST,
            evidence=digest(rows),
            control_supported=False,
        )
        require(
            dm.project(card, observed, observed.options) == "eligible",
            "uninformative fixture",
        )
        v = dm.Version(
            development_only=True,
            training=False,
            official_test=False,
            arm="X",
            parent=bank.EMPTY,
            review=digest(wires),
            card=card,
            reason="accepted",
        )
        pin = dm.publish(
            private / "b461_dev_cycle_v1", v, approved=digest([v.model_dump(), {}])
        )
    else:
        pin = rt.receiver_boundary.pin
    if arm == "Y":
        with ledger.transaction() as db:
            ledger.log(db, "prefix_captured", point=pin)
        ledger.close_prefix(pin, pin)
    else:
        ledger.close_segment(pin)
    pair.store(root / "report.json", encode(ledger.report()))


def stage(root: Path, arm: str) -> None:
    """Run a single process with no network access and no generation service."""
    from scenesmith.scene_expert.qwen4.restore_check import disconnect

    disconnect()
    import httpx
    from hydra import compose, initialize_config_dir
    from tests.unit.test_astra_provider import response

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    private = root / "private"
    ledger = writer(private / "journals", arm, plan=_plan())
    if arm in ("X", "Y"):
        asyncio.run(_source(private, ledger, cfg))
        return
    raw = (private / "point.json").read_bytes()
    require(sha(raw) == ledger.proof("Y"), "wrong prefix")
    donor = dm.read_version(private / "b461_dev_cycle_v1", ledger.proof("X"))
    stream = [
        dm.Opportunity.model_validate(row)
        for row in parse((private / "prefix.json").read_bytes())
    ]

    def mock(req: httpx.Request) -> httpx.Response:
        require(len(parse(req.content)["tools"]) == 13, "missing tool")
        return httpx.Response(200, json=response(arm + "0", [_call(dm.MOVE, arm)]))

    row, combined = pair.decision(
        ledger, private, raw, stream, donor.card, cfg, mock=httpx.MockTransport(mock)
    )
    require(
        row["executed"]
        and parse((private / (arm + ".json")).read_bytes())["receipt"]["success"],
        "replay",
    )
    if combined:
        require(
            combined["arms"]["M"]["post_sha256"] == row["post_sha256"],
            "identical fixture moves diverged",
        )
        pair.review_pack(
            root / "review",
            ledger,
            status="synthetic_pair",
            synthetic=True,
            events=list(combined["arms"].values()),
            pair=combined,
            trace=[
                *(_grid()),
                {
                    "first_opportunity": len(stream) - 1,
                    "extra_baseline": 0,
                    "registry": len(parse(raw)["tools"]),
                },
            ],
            run_id=root.name,
        )


def rehearse(root: Path) -> None:
    """Run X, Y, M and P serially, each in a new interpreter."""
    require(not root.exists() and root.resolve() == root.absolute(), "occupied")
    (root / "private" / "journals").mkdir(mode=0o700, parents=True)
    for arm in "XYMP":
        start = time.monotonic()
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "tests.unit.test_astra_prefix_pair",
                str(root),
                arm,
            ],
            check=True,
            timeout=240,
        )
        pair.store(
            root / "private" / (arm + ".seconds"),
            str(time.monotonic() - start).encode(),
        )


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 2:
        rehearse(Path(sys.argv[1]).absolute())
    else:
        stage(Path(sys.argv[1]).absolute(), sys.argv[2])


def _ledger_to_m(path: Path) -> CampaignLedger:
    from tests.unit.test_astra_campaign import reserve, settle

    path.mkdir(parents=True)
    for arm in "XY":
        ledger = writer(path, arm, plan=_plan())
        n, wire = reserve(ledger)
        ledger.sending(n, wire)
        settle(ledger, n, "reply_" + arm, "deployment-version")
        ledger.close_segment(digest(arm))
    return writer(path, "M", plan=_plan())


def test_pending_fences_selection_and_successor(tmp_path: Path) -> None:
    from tests.unit.test_astra_campaign import reserve

    ledger = _ledger_to_m(tmp_path / "pending")
    n, wire = reserve(ledger)
    ledger.sending(n, wire)
    with pytest.raises(ValueError):
        ledger.selection_only([], "no_call", digest("missing"))
    assert ledger.balance()["pending_unknown"] == 1
    with pytest.raises(ValueError):
        writer(ledger.root, "P", plan=ledger.plan)
    with pytest.raises(ValueError):
        reserve(ledger)


def test_missing_or_redundant_source(tmp_path: Path) -> None:
    root = tmp_path / "b461_dev_cycle_v1"
    version = dm.Version(
        development_only=True,
        training=False,
        official_test=False,
        arm="X",
        parent=bank.EMPTY,
        review=digest([]),
        card=None,
        reason="no_transfer",
    )
    pin = dm.publish(root, version, approved=digest([version.model_dump(), {}]))
    assert dm.read_version(root, pin).card is None
    card = _card()
    prefix = [
        dm.Opportunity(
            index=i,
            event=card.event,
            pre=digest(i),
            already_placed=True,
            observation=_obs(options=None),
            indivisible_batch=False,
        )
        for i in range(3)
    ]
    assert dm.first_opportunity(card, prefix) is None


def controls(source: Path, target: Path) -> None:
    """Use an actual frozen synthetic prefix once per distinct non-dispatch stimulus."""
    from scenesmith.scene_expert.qwen4.restore_check import disconnect

    disconnect()
    import httpx
    from hydra import compose, initialize_config_dir
    from tests.unit.test_astra_provider import response

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    raw = (source / "point.json").read_bytes()
    donor = dm.read_version(source / "b461_dev_cycle_v1", parse(raw)["version"])
    require(donor.provenance == "synthetic" and donor.card, "no real input")
    stream = [
        dm.Opportunity.model_validate(row)
        for row in parse((source / "prefix.json").read_bytes())
    ]
    rows = []
    for reason, calls in (
        ("unverified_tool", [_call("remove_furniture_tool", "external")]),
        ("no_call", None),
        (
            "indivisible_group",
            [_call(dm.MOVE, "one"), _call("remove_furniture_tool", "two")],
        ),
    ):
        path = target / reason
        ledger = _ledger_to_m(path / "journals")

        def reply(request: httpx.Request) -> httpx.Response:
            assert len(parse(request.content)["tools"]) == 13
            return httpx.Response(200, json=response(reason, calls))

        event, _ = pair.decision(
            ledger, path, raw, stream, donor.card, cfg, mock=httpx.MockTransport(reply)
        )
        assert not event["executed"] and event["post_sha256"] is None
        assert (
            event["missing_reason"] == reason
            and ledger.balance()["arms"]["M"]["closed"]
        )
        assert ledger.report()["executed_tools"] == 0 and ledger.report()["clean"]
        with pytest.raises(ValueError):
            ledger.selection_only(
                [c["call_id"] for c in event["calls"]], reason, event["response_sha256"]
            )
        rows.append(event)
    pair.store(target / "controls.json", encode(rows))


def test_sealed_prefix_requires_acknowledgement(tmp_path: Path) -> None:
    from tests.unit.test_astra_campaign import reserve, settle

    for a in "XY":
        ledger = writer(tmp_path, a, plan=_plan())
        n, wire = reserve(ledger)
        ledger.sending(n, wire)
        settle(ledger, n, "reply" + a, "deployment-version")
        if a == "X":
            ledger.close_segment(digest("cold"))
    proof, point = digest("receiver"), digest("point")
    with pytest.raises(ValueError):
        ledger.close_prefix(proof, point)
    with ledger.transaction() as db:
        ledger.log(db, "prefix_captured", point=point)
    with pytest.raises(ValueError):
        ledger.close_prefix(proof, digest("different"))
    ledger.close_prefix(proof, point)
    with pytest.raises(ValueError):
        ledger.close_prefix(proof, point)
    assert writer(tmp_path, "M", plan=_plan()).proof("Y") == proof


def test_native_access_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pydrake")
    from types import SimpleNamespace
    from hydra import compose, initialize_config_dir
    from scenesmith.agent_utils.house import ClearanceOpeningData
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.vision_tools import VisionTools
    from scenesmith.scene_expert.astra import prefix_native as native
    from scenesmith.scene_expert.astra.dev_replay import pictures
    from scenesmith.scene_expert.astra.oriented import VERSION
    from tests.unit.test_furniture_relation_repair import _object
    from tests.unit.test_astra_cycle_replay import _room, _panel

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    scene = _room(tmp_path / "room", 0.2)
    g = scene.room_geometry
    g.floor = _object("base", "floor", (0.0, 0.0, -0.05), (5.0, 4.0, 0.1))
    g.openings = [
        ClearanceOpeningData(
            opening_id=kind,
            opening_type=kind,
            wall_direction="west",
            center_world=[-2.5, y, 1.05],
            width=0.9,
            height=2.1,
            sill_height=0.0,
            clearance_bbox_min=[-2.5, y - 0.45, 0.0],
            clearance_bbox_max=[-1.6, y + 0.45, 2.1],
            wall_start=[-2.5, -2.0],
            wall_end=[-2.5, 2.0],
            position_along_wall=y + 1.55,
        )
        for kind, y in (("door", 0.0), ("window", 1.2))
    ]
    spec = dict(
        version=VERSION,
        semantics={
            "primary": dict(
                predicate={
                    "subjects": {"category": "subject"},
                    "targets": {"category": "anchor"},
                }
            )
        },
    )
    lineage = {k: digest(k) for k in ("family_shell", "parent", "source")}
    scope = dict(
        run="native_X",
        excluded=[digest("excluded")],
        dir=str(tmp_path),
        arm="X",
        lineage={**lineage, "chain": [digest("other")]},
        spec=spec,
        seed=46101,
        slot="",
    )
    (tmp_path / "private").mkdir()
    rt = SimpleNamespace(
        arm="X",
        scope=scope,
        run=scope["run"],
        ledger=SimpleNamespace(
            pin=digest(0), window=SimpleNamespace(allocation=digest(1))
        ),
    )
    native.configure(rt, scope, "_generate_single_scene")
    native.bind_scene(rt, scene)

    def pair_of(name: str, output: object) -> list:
        return [
            dict(type="function_call", name=name, call_id=name),
            dict(type="function_call_output", call_id=name, output=output),
        ]

    view = _panel(0, "public")["content"]
    state = SceneTools(scene, cfg)._get_current_scene_impl()
    history = pair_of(dm.READ, state) + pair_of("observe_scene", view)
    assert [p["view"] for p in pictures(history)] == ["top", "side"]
    with pytest.raises(ValueError):
        pictures(history + pair_of("observe_scene", view[:-1]))
    body = dict(
        input=history, tools=[dict(name=t.name) for t in pair.native_tools(scene, cfg)]
    )
    obs, placed = native.public_read(scene, body, spec)
    assert placed and obs.options and len(obs.options.tools) == 13
    assert rt.donor_observation(body, digest(body)) == digest(obs.model_dump())
    card = _card().model_copy(update=dict(instruction=dm.ACCESS_FIRST))
    assert dm.project(card, obs, obs.options) == "eligible"
    assert dm.project(_card(), obs, obs.options) == "redundant"
    point = dm.Opportunity(
        index=0,
        pre=digest("p"),
        already_placed=True,
        indivisible_batch=False,
        observation=obs,
        event=card.event,
    )
    hints = dm.slots(card, point)
    assert len(hints["M"].encode()) == len(hints["P"].encode())
    assert all(x.count(bank.GUIDE) == 1 for x in hints.values())
    actual = VisionTools._check_reachability_impl(SimpleNamespace(scene=scene, cfg=cfg))
    assert actual.startswith(("Room is fully reachable -", "Room has "))
    for suffix in (
        pair_of(dm.ACCESS, actual),
        pair_of(dm.MOVE, "{}"),
        [dict(role="user", content="check_reachability")],
    ):
        unknown, _ = native.public_read(
            scene, {**body, "input": history + suffix}, spec
        )
        assert dm.project(card, unknown, unknown.options) == "unknown"
    from scenesmith.prompts.registry import FurnitureAgentPrompts as F, PromptRegistry
    from scenesmith.prompts.manager import PromptManager

    registry = PromptRegistry(PromptManager(Path("scenesmith/prompts/data")))

    def prompt(feedback: str) -> str:
        return registry.get_prompt(
            F.DESIGNER_CRITIQUE_INSTRUCTION_STATEFUL, instruction=feedback
        )

    ordinary = prompt("Review the subject relative to the anchor.")
    assert dm.ACCESS in ordinary
    for initial, eligible in (
        (ordinary, True),
        (prompt("Passage blocking at door."), False),
        (ordinary + "\nCheck reachability.", False),
    ):
        turns = [dict(role="user", content=initial), *history]
        assert (
            native.public_read(scene, {**body, "input": turns}, spec)[0].options
            is not None
        ) == eligible
    stale = parse(state)
    stale["objects"][0]["object_id"] = "stale"
    assert (
        native.public_read(
            scene,
            {
                **body,
                "input": pair_of(dm.READ, json.dumps(stale))
                + pair_of("observe_scene", view),
            },
            spec,
        )[0].options
        is None
    )
    asyncio.run(_native_path(tmp_path, scene, spec, cfg, ordinary, monkeypatch))
    g.floor = None
    assert native.public_read(scene, body, spec)[0].options is None


async def _native_path(
    root: Path,
    scene: object,
    spec: dict,
    cfg: object,
    prompt: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real SDK history shape. Only pixels and model replies are simulated."""
    import httpx
    from agents import Agent, ModelSettings, RunConfig, Runner
    from scenesmith.scene_expert.astra import prefix_native as native
    from scenesmith.furniture_agents.tools.vision_tools import (
        VisionTools,
        ToolOutputImage,
    )
    from tests.unit.test_astra_cycle_replay import _panel
    from tests.unit.test_astra_provider import response

    def synthetic_images(_self: object) -> list:
        return [
            ToolOutputImage(image_url=v["image_url"])
            for v in _panel(2, "views")["content"][1:]
        ]

    monkeypatch.setattr(VisionTools, "_observe_scene_impl", synthetic_images)
    plan = _plan().model_dump()
    plan["segments"]["X"]["roles"]["designer"] = plan["segments"]["Y"]["roles"][
        "designer"
    ] = 5
    plan["available"] = dict(requests=20, input=640000, output=40960, cost=215000)
    envelope = Campaign.model_validate(plan)
    journal = root / "access"
    journal.mkdir()
    previous = {}
    for arm in ("X", "Y"):
        ledger = writer(journal, arm, plan=envelope)
        rt = provider.Runtime(ledger, ledger.window.run, arm)
        directory = journal / arm
        (directory / "private").mkdir()
        rt.scope = dict(
            arm=arm,
            run=rt.run,
            dir=str(directory),
            seed=native.SEEDS[arm],
            slot="",
            spec=spec,
            lineage={
                **{k: digest([arm, k]) for k in ("parent", "family_shell", "source")},
                "chain": [],
            },
            excluded=[digest("unrelated")],
            **previous,
        )
        if arm == "Y":
            # A distinct anonymous fixture, never a donor state reused as Y.
            from tests.unit.test_astra_cycle_replay import _room
            from copy import deepcopy

            fresh = _room(root / "second", 0.0)
            fresh.room_geometry.floor = deepcopy(scene.room_geometry.floor)
            fresh.room_geometry.openings = deepcopy(scene.room_geometry.openings)
            fresh.room_geometry.openings[1].center_world[1] = 1.42
            scene = fresh
        native.configure(rt, rt.scope, "_generate_single_scene")
        native.bind_scene(rt, scene)
        calls = []

        def reply(req: httpx.Request) -> httpx.Response:
            assert len(parse(req.content)["tools"]) == 13
            idx = len(calls)
            assert idx < (5 if arm == "X" else 2), "extra reply"
            calls.append(sha(req.content))
            group = (
                None
                if idx == 4
                else [
                    _call(
                        [dm.READ, "observe_scene", dm.ACCESS, dm.MOVE][idx],
                        arm + str(idx),
                    )
                ]
            )
            return httpx.Response(200, json=response(arm + str(idx), group))

        with rt.bind("offline-test", httpx.MockTransport(reply)):
            agent = rt.wrap_tools(
                Agent(
                    name="Designer",
                    instructions="Review the design.",
                    tools=pair.native_tools(scene, cfg),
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
                await Runner.run(agent, input=prompt, run_config=rc, max_turns=5)
                assert arm == "X"
            except provider.PrefixCaptured:
                assert arm == "Y"
                native.acknowledge_prefix(rt)
            finally:
                await rt.aio.close()
        with ledger.transaction() as db:
            rows = ledger.records(db)
        assert ledger.report()["clean"]
        if arm == "X":
            assert len(calls) == 5 and dm.witnessed_order(
                rows, 4, rt.run, "X", "net_repair", tool=dm.ACCESS
            )
            from scenesmith.scene_expert.astra.audit import _reply

            pos = next(
                i for i, r in enumerate(rows)
                if r["kind"] == "http_receipt" and r["seq"] == 4
            )
            receipt = rows[pos]
            legacy = [r for r in rows if r["kind"] != "http_receipt"]
            assert _reply(legacy, 4, rt.run, "X") == _reply(rows, 4, rt.run, "X")
            for edit in (
                [receipt, receipt, rows[pos + 1]],
                [rows[pos + 1], receipt],
                [dict(receipt, usage={}), rows[pos + 1]],
                [dict(receipt, model="other"), rows[pos + 1]],
            ):
                with pytest.raises(ValueError):
                    _reply(rows[:pos] + edit + rows[pos + 2:], 4, rt.run, "X")
            event = dict(
                run=rt.run,
                arm=arm,
                archive=str(directory),
                group={"seq": 4},
                ledger=digest(rows),
            )
            obs = dm.Observation.model_validate_json(
                (directory / "private" / ("public_" + calls[2] + ".json")).read_bytes()
            )
            assert dm._source_order(event, "net_repair", obs) == dm.ACCESS_FIRST
            assert not dm._source_order(
                event, "net_repair", obs.model_copy(update={"safe": False})
            )
            card = dm.Card(
                kind="net_repair",
                instruction=dm.ACCESS_FIRST,
                evidence=digest(rows),
                control_supported=False,
            )
            assert dm.project(card, obs, obs.options) == "eligible"
            previous = dict(
                X=rt.prefix_layout.model_dump(mode="json"),
                card=card.model_dump(),
                version=digest("stimulus_only"),
            )
            ledger.close_segment(digest("not_a_house"))
        else:
            assert len(calls) == 2 and len(rt.receiver_boundary.stream) == 3
            point = rt.receiver_boundary.pin
            assert sha((directory / "private" / "point.json").read_bytes()) == point
            assert dm.first_opportunity(card, rt.receiver_boundary.stream).index == 2
            ledger.close_prefix(digest("test_only"), point)
            assert ledger.balance()["pending_unknown"] == 0

    # Both controls request the read. This tests registration and settlement,
    # not the probability of choosing it. No next reply or implicit tool call.
    raw = (directory / "private" / "point.json").read_bytes()
    stream = rt.receiver_boundary.stream
    target = root / "access_pair"
    target.mkdir()
    for arm in "MP":
        arm_ledger = writer(journal, arm, plan=envelope)

        def select(req: httpx.Request) -> httpx.Response:
            assert len(parse(req.content)["tools"]) == 13
            return httpx.Response(200, json=response(arm, [_call(dm.ACCESS, arm)]))

        event, exported = await asyncio.to_thread(
            pair.decision,
            arm_ledger,
            target,
            raw,
            stream,
            card,
            cfg,
            mock=httpx.MockTransport(select),
        )
        assert event["missing_reason"] == "unverified_tool" and not event["executed"]
        assert arm_ledger.report()["executed_tools"] == 0
        assert arm_ledger.balance()["pending_unknown"] == 0
    assert exported["synthetic"] is True
    assert all(
        not r["executed"] and r["terminal"] is None for r in exported["arms"].values()
    )
    m, p = [parse((target / (a + ".json")).read_bytes()) for a in "MP"]
    assert m["slot_bytes"] == p["slot_bytes"] and m["baseline"] == p["baseline"]
