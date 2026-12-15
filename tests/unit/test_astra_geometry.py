"""Offline native-tool controls. No model calls or real task executions."""

import asyncio
import csv
from copy import deepcopy
import json
import math
from types import SimpleNamespace

import pytest

from tests.unit.test_astra_fork import ROLES, room as room
from scenesmith.scene_expert.astra import run, visible
from scenesmith.scene_expert.astra.geometry import GeometrySession, TOOL
from scenesmith.scene_expert.astra.responses_wire import digest, sha

TERMS = ("stool", "workbench", "workbench")
TEXT = (
    "Place the stool centered in front of the workbench with at least 0.05 m clearance."
)


def setup_scene(build, name, terms=TERMS, offset=-0.25, angle=0.0, shift=0.0):
    from tests.unit.test_furniture_relation_repair import _object
    from scenesmith.agent_utils.room import ObjectType

    scene = build(name, shift)
    for key, term in zip(("subject", "anchor"), terms[:2]):
        obj = scene.objects[key]
        obj.description = term
        obj.bbox_min[1] = -0.375 + (offset if key == "subject" else 0.0)
        obj.bbox_max[1] = 0.375 + (offset if key == "subject" else 0.0)
        if angle:
            from pydrake.math import RigidTransform, RollPitchYaw

            rot = RollPitchYaw(0.0, 0.0, angle)
            obj.transform = RigidTransform(
                rpy=rot, p=rot.ToRotationMatrix().matrix() @ obj.transform.translation()
            )
    scene.room_geometry.floor = _object(
        "floor",
        "floor",
        (0.0, 0.0, -0.05),
        (5.0, 4.0, 0.1),
        object_type=ObjectType.FLOOR,
    )
    return scene


def call(tool, args, cid):
    return asyncio.run(
        tool.on_invoke_tool(
            SimpleNamespace(context=None, tool_call_id=cid), json.dumps(args)
        )
    )


def read(scene, cfg, text=TEXT, terms=TERMS):
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.vision_tools import VisionTools

    hist = [dict(role="user", content=text)]
    session = GeometrySession(scene, cfg)
    state = SceneTools(scene, cfg).tools["get_current_scene_state"]
    check = VisionTools(scene, None, cfg, None).tools["check_reachability"]
    tools = {state.name, check.name, TOOL}

    def append(tool, cid, args):
        raw = call(tool, args, cid)
        hist.extend(
            [
                dict(
                    type="function_call",
                    call_id=cid,
                    name=tool.name,
                    arguments=json.dumps(args),
                ),
                dict(type="function_call_output", call_id=cid, output=raw),
            ]
        )
        return raw

    old = append(state, "scene", {})
    access = append(check, "access", {})
    if visible.coverage(hist, terms, tools)["bindings"] == ROLES:
        assert TOOL in visible.coverage(hist, terms, tools)["next_observations"]
    raw = append(session.tool, "geometry", ROLES)
    assert old == call(state, {}, "unchanged")

    def decide():
        return visible.coverage(hist, terms, tools, session=session)

    return (
        session,
        hist,
        decide,
        dict(
            state=sha(old.encode()), access=sha(access.encode()), packet=json.loads(raw)
        ),
    )


def move(scene, cfg, session, args, checked=False):
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    tool = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[
        "move_furniture_tool"
    ]
    return json.loads(
        call(
            (
                session.checked_move(tool)
                if checked
                else session.guard_write(tool, unchecked_fixture=True)
            ),
            args,
            "move",
        )
    )


def bounds(scene, key):
    return [p.tolist() for p in scene.objects[key].compute_world_bounds()]


def test_offset_pair(room, record_property):
    """Replay the PI ambiguity, then separate observation from an explicit test clause."""
    build, cfg = room
    with run.CSV.open(encoding="utf-8-sig", newline="") as f:
        texts = {
            r["ID"]: r["Description"]
            for r in csv.DictReader(f)
            if r["ID"] in run.SOURCES
        }
    evidence = {}
    for case, terms in run.SOURCES.items():
        rows = []
        for offset in (0.0, -0.25):
            for protected in (False, True):
                scene = setup_scene(
                    build, case + str(offset) + str(protected), terms, offset
                )
                raw, h, review, witness = read(scene, cfg, texts[case], terms)
                assert review()["action"] == "abstain" and not review()["choices"]
                assert any(
                    "missing_or_ambiguous" in reason for reason in review()["missing"]
                ), review()
                anchor = bounds(scene, "anchor")
                before = bounds(scene, "subject")
                assert before[0][0] - anchor[1][0] == pytest.approx(0.2)
                if protected:
                    clause = f"Place the {terms[0]} centered in front of the {terms[1]} with at least 0.05 m clearance."
                    session, _, decide, extra = read(
                        scene, cfg, clause, (terms[0], terms[1], terms[1])
                    )
                    assert extra == witness
                    proposal = decide()
                    assert proposal["action"] == "move", proposal
                    args = proposal["choices"]["projection"]["args"]
                else:
                    # Intentionally unsafe baseline in a disposable scene.
                    session = raw
                    args = dict(object_id="subject", x=0.0, y=0.8, yaw=0.0)
                reply = move(scene, cfg, session, args, checked=protected)
                assert reply["success"] and bounds(scene, "anchor") == anchor
                after = bounds(scene, "subject")
                sep = max(after[0][i] - anchor[1][i] for i in (0, 1))
                assert sep == pytest.approx(0.05 if protected else 0.05 + offset)
                if protected:
                    assert not decide()["choices"]
                final = json.loads(call(session.tool, ROLES, "after"))
                assert (
                    final["scene"]["objects"]["anchor"]
                    == witness["packet"]["scene"]["objects"]["anchor"]
                )
                rows.append(
                    dict(
                        offset=offset,
                        projected=protected,
                        old=witness["state"],
                        access=witness["access"],
                        before=witness["packet"],
                        args=args,
                        reply=reply,
                        post=final,
                        sep=sep,
                        delivery=None,
                    )
                )
        assert len({r["old"] for r in rows}) == len({r["access"] for r in rows}) == 1
        assert len({r["before"]["pre"] for r in rows}) == 2
        evidence[case] = rows
    record_property("offsets", json.dumps(evidence))


@pytest.mark.parametrize(
    "case",
    [
        "shift",
        "rotate",
        "oblique",
        "concave",
        "multi",
        "door",
        "unsupported",
        "ambiguous",
        "stale",
        "tamper",
        "write",
        "hold",
        "unknown",
        "disconnected",
        "wrong_id",
        "explicit",
        "measured",
        "unresolved",
        "late_change",
    ],
)
def test_floor_controls(room, case, record_property):
    from tests.unit.test_furniture_relation_repair import _object
    from pydrake.math import RigidTransform

    build, cfg = room
    angle = {"rotate": math.pi / 2, "oblique": math.pi / 6}.get(case, 0.0)
    shift = 0.2 if case == "shift" else 0.0
    scene = setup_scene(build, case, angle=angle, shift=shift)
    g = scene.room_geometry
    text = TEXT
    if case == "concave":
        g.footprint_vertices = [
            (-2.5, -2),
            (2.5, -2),
            (2.5, 2),
            (0.35, 2),
            (0.35, 0.4),
            (-0.35, 0.4),
            (-0.35, 2),
            (-2.5, 2),
        ]
    if case == "multi":
        for k, x, y in (("left", -0.85, 0.7), ("block", 0.0, 0.57)):
            scene.objects[k] = _object(k, k, (x, y, 0.3), (0.16, 0.16, 0.6))
    if case == "door":
        g.openings = [
            dict(
                wall_direction="north",
                opening_type="door",
                width=0.9,
                center_world=[0, 2, 0],
                clearance_bbox_min=[-0.45, 0.4, 0],
                clearance_bbox_max=[0.45, 2, 2.1],
            )
        ]
    if case == "unsupported":
        scene.objects["subject"].bbox_min[2] = 0.1
    if case == "ambiguous":
        scene.objects["peer"].description = "stool"
    if case == "hold":
        scene.objects["subject"].transform = RigidTransform([0.0, 1.1, 0.0])
    if case == "unknown":
        g.floor = None
    if case in ("measured", "unresolved"):
        text = "Position the stool centered in front of the workbench."
        if case == "measured":
            scene.objects["subject"].transform = RigidTransform([0.8, 1.17, 0.0])
    if case == "explicit":
        text = TEXT.replace("0.05", "0.21")
    if case == "disconnected":
        scene.objects["block"] = _object(
            "block", "block", (-0.8, 0.0, 0.3), (0.1, 3.8, 0.6)
        )
    session, h, decide, witness = read(scene, cfg, text)
    if case == "late_change":
        args = decide()["choices"]["projection"]["args"]
        scene.objects["peer"].bbox_max[1] += 0.01
        with pytest.raises(ValueError, match="stale"):
            move(scene, cfg, session, args, checked=True)
    if case == "stale":
        scene.objects["subject"].bbox_min[1] -= 0.01
    if case == "tamper":
        packet = deepcopy(witness["packet"])
        packet["scene"]["openings"] = [{}]
        packet["pre"] = digest(packet["scene"])
        h[-1]["output"] = json.dumps(packet)
    if case == "wrong_id":
        h[-1]["call_id"] = h[-2]["call_id"] = "other"
    if case == "write":
        args = decide()["choices"]["projection"]["args"]
        assert move(scene, cfg, session, args)["success"]
        assert move(scene, cfg, session, dict(args, x=0.8, y=0.8))["success"]
    result = decide()
    valid = case in (
        "shift",
        "rotate",
        "oblique",
        "multi",
        "explicit",
        "measured",
        "unresolved",
    )
    audit = dict(
        action=result["action"], missing=result["missing"], choices=result["choices"]
    )
    if valid:
        assert result["action"] == "move", result
        proposal = result["choices"]["projection"]
        args = proposal["args"]
        expected = {"explicit": 1.21, "measured": 1.17}.get(case, 1.05)
        if case == "unresolved":
            assert result["minimum_gap_m"] is None and proposal["gap"] > 0.0
        elif case != "multi":
            assert [args["x"], args["y"]] == pytest.approx(
                [shift - expected * math.sin(angle), expected * math.cos(angle)],
                abs=1e-7,
            )
        else:
            assert args["y"] > 1.27
        with pytest.raises(ValueError, match="unissued"):
            move(scene, cfg, session, dict(args, y=args["y"] + 0.1), checked=True)
        with pytest.raises(ValueError, match="unissued"):
            move(scene, cfg, session, args, checked=True)
        # A rejected first attempt also burns the observation. Obtain a fresh one.
        session, _, decide, _ = read(scene, cfg, text)
        assert decide()["choices"]["projection"]["args"] == args
        audit["reply"] = move(scene, cfg, session, args, checked=True)
        with pytest.raises(ValueError, match="stale"):
            move(scene, cfg, session, args, checked=True)
        assert audit["reply"]["success"]
        post = json.loads(call(session.tool, ROLES, "new"))["scene"]
        pre = witness["packet"]["scene"]
        for k in pre["objects"]:
            if k != "subject":
                assert post["objects"][k] == pre["objects"][k]
        landed = post["objects"]["subject"]
        assert landed["origin"][:2] == pytest.approx([args["x"], args["y"]])
        assert landed["floor_contact"] and post["reach"]["components"] == 1
        assert landed["front"] == pytest.approx(pre["objects"]["subject"]["front"])
        audit["post"] = post
    else:
        assert result["action"] == ("hold" if case == "hold" else "abstain") and (
            result["choices"]["projection"]["action"] == "hold"
            if case == "hold"
            else not result["choices"]
        ), result
        reasons = dict(
            unknown="unsupported_or_immutable",
            door="no_verified_projection",
            concave="no_verified_projection",
            unsupported="unsupported_or_immutable",
            ambiguous="subject",
            disconnected="uncertain_access",
        )
        if case in reasons:
            assert reasons[case] in result["missing"], result
    record_property("control", json.dumps(audit))


def sdk_agent(rt, session):
    from agents import Agent
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    scene, cfg = session.scene, session.cfg
    return rt.wrap_tools(
        Agent(
            name="designer",
            instructions="Repair",
            tools=[
                SceneTools(scene, cfg).tools["get_current_scene_state"],
                session.tool,
                session.checked_move(
                    FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[
                        "move_furniture_tool"
                    ]
                ),
            ],
        ),
        scene,
    )


def sdk_prefix(scene, cfg, tmp_path, text=TEXT, terms=TERMS):
    import httpx
    from agents import Runner, RunConfig
    from scenesmith.scene_expert.astra import bank, provider
    from scenesmith.scene_expert.astra.fork import seal
    from scenesmith.scene_expert.astra.joint import ordered_digest
    from scenesmith.scene_expert.astra.responses_wire import Ledger
    from tests.unit.test_astra_provider import Runtime, limits, response

    session = GeometrySession(scene, cfg)
    lim = dict(limits(), input=120000, per_input=30000, cost=1000000, context=35000)
    lim["roles"]["designer"] = 7
    identity = dict(
        family="target",
        geometry="target-room",
        session="public",
        roles=ROLES,
        terms=list(terms),
        budget=lim,
    )

    async def collect():
        rt = Runtime(Ledger(tmp_path / "sdk.db", lim), "public", "H")
        rt.record_receiver(identity)

        def mock(req):
            n = len(rt.turns) + 1
            if n > 2:
                return httpx.Response(200, json=response(n))
            call = dict(
                type="function_call",
                id=f"fc_{n}",
                call_id=f"obs{n}",
                name="get_current_scene_state" if n == 1 else TOOL,
                arguments=json.dumps({} if n == 1 else ROLES),
                status="completed",
            )
            return httpx.Response(200, json=response(n, [*response(n)["output"], call]))

        with rt.bind("fixture", httpx.MockTransport(mock)):
            agent = sdk_agent(rt, session)
            config = RunConfig(
                model=provider.model_for(
                    rt, "furniture", "designer", "request_design_change"
                ),
                tracing_disabled=True,
            )
            await Runner.run(
                agent,
                input=[dict(role="user", content=[dict(type="input_text", text=text)])],
                run_config=config,
                max_turns=3,
            )
            data = seal(rt, identity)
            await rt.aio.close()
        return data

    data = asyncio.run(collect())
    m = dict(
        purpose="fast_only",
        offline=True,
        prefix_pin=ordered_digest(data),
        receiver=identity,
        excluded=[],
        family="origin",
        geometry="other",
        slot_bytes=350,
        record=bank.EMPTY,
    )

    return data, m, session


def test_geometry_prefix(room, tmp_path, record_property):
    """The signed mock SDK receiver must expose the same public choice to P and M."""
    from scenesmith.scene_expert.astra import shadow

    build, cfg = room
    scene = setup_scene(build, "sdk")
    data, m, session = sdk_prefix(scene, cfg, tmp_path)

    def prepare():
        return shadow.prepare(data, m, digest(m), None, tmp_path, session=session)

    plan = prepare()
    assert plan["reached"], plan
    arms = plan["arms"]
    for key in ("history", "budget", "tools", "slot"):
        assert arms["P"][key] == arms["M"][key]
    assert arms["P"]["slot"] and not arms["H"]["slot"]
    assert move(
        scene, cfg, session, plan["view"]["choices"]["projection"]["args"], checked=True
    )["success"]
    assert not prepare()["reached"]
    record_property(
        "control",
        json.dumps(
            dict(
                P=arms["P"]["slot"],
                M=arms["M"]["slot"],
                prefix=m["prefix_pin"],
                visible_input=plan["visible_input"],
                after_write=False,
            )
        ),
    )
