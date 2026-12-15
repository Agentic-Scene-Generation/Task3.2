"""Public-text counterfactuals, frozen ranking and actual Agents SDK writes (mock transport)."""

import asyncio
import csv
from copy import deepcopy
import json
import math
from pathlib import Path

import httpx
import pytest

from scenesmith.scene_expert.astra import bank, provider, run, shadow
from scenesmith.scene_expert.astra.geometry import GeometrySession, _same_position
from scenesmith.scene_expert.astra.fork import reconstruct, Batch
from scenesmith.scene_expert.astra.joint import ordered_digest
from scenesmith.scene_expert.astra.responses_wire import digest, Ledger, parse
from tests.unit.test_astra_provider import response
from tests.unit.test_astra_fork import ROLES, _paired
from tests.unit.test_astra_fork import room as room
from tests.unit.test_astra_geometry import setup_scene, read, call, TEXT, bounds


def _texts():
    with run.CSV.open(encoding="utf-8-sig", newline="") as f:
        return {
            row["ID"]: row["Description"]
            for row in csv.DictReader(f)
            if row["ID"] in run.SOURCES
        }


def _peer(scene, name, xyz, size):
    from tests.unit.test_furniture_relation_repair import _object

    scene.objects[name] = _object(name, name, xyz, size)


def _complete(build, case, terms, offset, name):
    from pydrake.math import RigidTransform

    scene = setup_scene(build, name, terms, offset)
    scene.objects["subject"].transform = RigidTransform([0.8, 1.25, 0.0])
    if case == "461":
        _peer(scene, "shelf", (-0.12, 1.21, 0.4), (0.14, 0.5, 0.8))
        _peer(scene, "tool_chest", (-1.5, 1.48, 0.35), (0.6, 0.42, 0.7))
    else:
        _peer(scene, "washing_machine", (-0.74, 0.0, 0.4), (0.6, 0.72, 0.8))
        _peer(scene, "ironing_board", (-1.42, 1.30, 0.4), (0.88, 0.38, 0.8))
        scene.objects["peer"].description = "laundry hamper"
    return scene


def _summary(report):
    return dict(
        action=report["action"],
        missing=report["missing"],
        minimum=report.get("minimum_gap_m"),
        pre=report.get("pre"),
        frozen=report.get("frozen"),
        count=len(report["choices"]),
        positions=[
            [v["args"]["x"], v["args"]["y"], v["gap"], v["travel"]]
            for v in report["choices"].values()
        ],
    )


def test_original_dependencies(room, record_property):
    from pydrake.math import RigidTransform

    build, cfg = room
    audit = {}
    for case, text in _texts().items():
        terms = run.SOURCES[case]
        rows = []
        for offset in (0.0, -0.25):
            scene = _complete(build, case, terms, offset, case + str(offset))
            session, _, decide, witness = read(scene, cfg, text, terms)
            result = decide()
            assert result["action"] == "move", _summary(result)
            assert result["minimum_gap_m"] is None and len(result["choices"]) > 1
            obligations = result["rules"]["obligations"]
            assert all(text[slice(*r["span"])] == r["text"] for r in obligations)
            assert " ".join(dict.fromkeys(r["text"] for r in obligations)) == text
            assert result["public_task"] == text and not result["rules"]["centered"]
            assert all(v["gap"] > 0 for v in result["choices"].values())
            if case == "461":
                assert result["rules"]["beside"] == ["shelf"]
                assert all(
                    v["neighbors"]["shelf"] <= 0.55 + 1e-8
                    for v in result["choices"].values()
                )
                assert any(
                    r["roles"] == ["shelf", "box of nails", "paint can"]
                    for r in obligations
                )
            else:
                assert any(
                    r["roles"] == ["laundry cart", "detergent bottle"]
                    and r["status"] == "deferred"
                    and r["stage"] == "manipuland"
                    for r in obligations
                )
            args = result["choices"]["projection"]["args"]
            # Already admissible with the same public prompt and neighboring furniture.
            scene.objects["subject"].transform = RigidTransform(
                [args["x"], args["y"], 0.0]
            )
            hold = read(scene, cfg, text, terms)[2]()
            assert (
                hold["action"] == "hold"
                and hold["choices"]["projection"]["travel"] == 0
            )
            rows.append(
                dict(**_summary(result), hold=_summary(hold), state=witness["state"])
            )
        audit[case] = dict(obligations=obligations, rows=rows)
    record_property("choice", json.dumps(audit))


def test_wording_controls(room, record_property):
    build, cfg = room
    rows = []
    for case, text in _texts().items():
        terms = run.SOURCES[case]
        subject, anchor, _ = terms
        front = f"Place the {subject} centered in front of the {anchor}"
        explicit = front + " with at least 0.05 m clearance."
        for off in (0.0, -0.25):
            scene = setup_scene(build, case + str(off), terms, off)
            records = {}
            for name, wording in dict(
                full=text,
                plain=front.replace(" centered", "") + ".",
                centered=front + ".",
                explicit=explicit,
                extra=explicit + f" Do not move the {anchor}.",
            ).items():
                report = read(
                    scene,
                    cfg,
                    wording,
                    terms if name == "full" else (subject, anchor, anchor),
                )[2]()
                records[name] = _summary(report)
                if name == "full":
                    assert report["action"] == "abstain" and any(
                        "missing_or_ambiguous" in k for k in report["missing"]
                    )
                else:
                    assert report["action"] == "move", records
                    if name in ("plain", "centered"):
                        assert report["minimum_gap_m"] is None
            assert len({v["pre"] for v in records.values()}) == 1
            assert records["explicit"]["positions"] == records["extra"]["positions"]
            rows.append(dict(case=case, offset=off, records=records))
    record_property("choice", json.dumps(rows))


def test_dependency_and_frame_controls(room, record_property):
    from pydrake.math import RigidTransform, RollPitchYaw

    build, cfg = room
    audit = {}
    scene = setup_scene(build, "words")
    clause = "Put the wooden stool ahead of the workbench."
    first = read(scene, cfg, clause)[2]()
    assert first["action"] == "move" and first["choices"]["projection"]["lateral"] != 0
    for label, text, reason in [
        ("unrelated", "The ceiling is white. \n  " + clause, None),
        (
            "pronoun",
            clause + " Keep it against the wall.",
            "possible_moving_dependency",
        ),
        ("protect", clause + " Do not move the stool.", "fixed"),
        (
            "conflict",
            clause + " The stool must be behind the workbench.",
            "conflicting_direction",
        ),
        (
            "swapped",
            "Put the workbench in front of the stool.",
            "ambiguous_or_reversed_roles",
        ),
        (
            "ambiguous",
            clause + " The stool is next to a cabinet.",
            "unparsed_moving_clause",
        ),
        (
            "negative",
            "Do not put the stool in front of the workbench.",
            "conflicting_direction",
        ),
        (
            "modifier",
            clause.replace(".", " and behind a chair."),
            "conflicting_direction",
        ),
    ]:
        result = read(scene, cfg, text)[2]()
        if reason:
            assert result["action"] == "abstain" and any(
                reason in k for k in result["missing"]
            ), (label, result["missing"])
        else:
            assert _summary(first)["positions"] == _summary(result)["positions"]
        audit[label] = _summary(result)
    for case, text in _texts().items():
        terms = run.SOURCES[case]
        scene = _complete(build, case, terms, 0.0, case)
        if case == "467":
            _peer(scene, "detergent_bottle", (1.7, 0.0, 0.1), (0.1, 0.1, 0.2))
            reason = "load_requires_joint_motion"
        else:
            scene.objects["shelf"].transform = RigidTransform([-0.1, -1.0, 0.4])
            reason = "beside/unverified_initial"
        failure = read(scene, cfg, text, terms)[2]()
        assert not failure["choices"] and any(
            reason in k for k in failure["missing"]
        ), failure["missing"]
        audit[reason] = _summary(failure)
    scene = setup_scene(build, "lateral", offset=0.0)
    scene.objects["subject"].transform = RigidTransform([0.25, -0.95, 0.0])
    lateral = read(scene, cfg, clause)[2]()
    assert lateral["action"] == "move" and lateral["choices"]["projection"][
        "lateral"
    ] == pytest.approx(0.25)
    # Transform the entire physical room including walls, floor and all furniture.
    # A half-turn and translation preserve all relative positions and distances.
    g = scene.room_geometry
    rpy = RollPitchYaw(0.0, 0.0, math.pi)
    transform = RigidTransform(rpy=rpy, p=[0.1, 0.2, 0.0])
    corners = g.room_local_footprint_vertices
    g.footprint_vertices = [(0.1 - x, 0.2 - y) for x, y in corners]
    for obj in [g.floor, *g.walls, *scene.objects.values()]:
        obj.transform = transform @ obj.transform
    rotated = read(scene, cfg, clause)[2]()
    assert rotated["action"] == "move", _summary(rotated)
    aa, bb = _summary(lateral)["positions"], _summary(rotated)["positions"]
    assert len(aa) == len(bb)
    for (x, y, sep, travel), values in zip(aa, bb, strict=True):
        assert values == pytest.approx([0.1 - x, 0.2 - y, sep, travel], abs=1e-7)
    audit["frame"] = [aa, bb]
    assert _same_position({"x": 0.0, "y": 1.05}, {"x": 0.0, "y": 1.05000001})
    record_property("choice", json.dumps(audit))


def _retrieval_room(build, name):
    scene = setup_scene(build, name, offset=0.0)
    for key in ("subject", "anchor"):
        obj = scene.objects[key]
        obj.bbox_min[1], obj.bbox_max[1] = -0.3, 0.3
    return scene


def test_same_prefix_counterfactual(room, tmp_path, record_property):
    from tests.unit.test_astra_geometry import sdk_prefix

    build, cfg = room
    scene = _retrieval_room(build, "receiver")
    data, m, session = sdk_prefix(scene, cfg, tmp_path, TEXT.replace("0.05", "0.2"))
    m.update(family="source", geometry="room1")

    def plan(source=None):
        manifest = dict(m, record=digest(source) if source else bank.EMPTY)
        return shadow.prepare(
            data, manifest, digest(manifest), source, tmp_path, session=session
        )

    empty = plan()
    # Rebuild from independent native moves. The hashes are pinned to the old
    # checks.json evidence, not supplied by the current ranker.
    samples = {}
    for future, pin in [
        (0.55, "862f3092e41697cf345c1fccc5ab2135341ba8dbc9f3d55f68c5fc413f0c08e6"),
        (0.65, "0522a0bd1caf947b47d2e9e02d46cc5268fb523efb4a07420bcd6497c04e17a9"),
        (1.5, "0a232d107ba44e727df88df5430dc090ebd18cc638fa8266c365d2f257c79335"),
    ]:
        source = asyncio.run(_paired(room, future=future))
        assert digest(source) == pin
        samples[future] = plan(source)
    damaged, far, near = samples.values()
    removed = plan()
    assert not damaged["rank"]["hit"] and removed["rank"] == empty["rank"]
    assert all(v["view"] == empty["view"] for v in samples.values())
    assert all(v["visible_input"] == empty["visible_input"] for v in samples.values())
    assert all(
        v["arms"][k]["slot"] == empty["arms"][k]["slot"]
        for v in samples.values()
        for k in "HPM"
    )

    def y(plan, key):
        return plan["view"]["choices"][plan["rank"][key]]["args"]["y"]

    assert far["rank"]["hit"] and near["rank"]["hit"], (
        far["rank"],
        _summary(far["view"]),
    )
    assert y(far, "shadow") == pytest.approx(1.4)
    assert y(near, "shadow") == pytest.approx(0.8)
    assert y(far, "shuffled") == pytest.approx(0.8) and y(
        near, "shuffled"
    ) == pytest.approx(1.4)
    assert y(far, "selected") == y(removed, "shadow") == pytest.approx(0.8)
    assert shadow.funnel(far, [])["shadow_change"] == 1
    bad = deepcopy(source)
    bad["pair"]["near"]["future_loss"] = 999
    assert (
        not plan(bad)["rank"]["hit"]
        and plan(bad)["rank"]["shadow"] == empty["rank"]["program"]
    )
    with pytest.raises(ValueError, match="overlap"):
        wrong = dict(m, geometry="target-room")
        shadow.prepare(data, wrong, digest(wrong), None, tmp_path, session=session)
    bad_view = deepcopy(empty["view"])
    bad_view["choices"]["projection"]["args"]["x"] += 0.2
    with pytest.raises(ValueError, match="candidate drift"):
        shadow._floor_rank(bad_view, source)
    # A second independent seal must expose the same model input. Keep both pins.
    again = tmp_path / "independent"
    again.mkdir()
    d2, m2, s2 = sdk_prefix(
        _retrieval_room(build, "copy"), cfg, again, TEXT.replace("0.05", "0.2")
    )
    copy = shadow.prepare(d2, m2, digest(m2), None, again, session=s2)
    assert copy["visible_input"] == empty["visible_input"]
    record_property(
        "choice",
        json.dumps(
            dict(
                public=empty["visible_input"],
                seals=[empty["prefix_pin"], copy["prefix_pin"]],
                candidates=empty["view"]["choices"],
                fixture_families=0,
                ranks={
                    name: plan["rank"]
                    for name, plan in dict(
                        empty=empty,
                        damaged=damaged,
                        forward=far,
                        reversed=near,
                        removed=removed,
                    ).items()
                },
            )
        ),
    )


async def _dispatch(rt, session, history, produce):
    from agents import Runner, RunConfig
    from tests.unit.test_astra_geometry import sdk_agent

    requests = []

    def mock(req):
        n = 4 + len(requests)
        requests.append(ordered_digest(parse(req.content)))
        args = produce() if n == 4 else None
        if args is None:
            return httpx.Response(200, json=response(n))
        tool = dict(
            type="function_call",
            id=f"fc_{n}",
            call_id=f"move{n}",
            name="move_furniture_tool",
            arguments=json.dumps(args),
            status="completed",
        )
        return httpx.Response(200, json=response(n, [*response(n)["output"], tool]))

    with rt.bind("fixture", httpx.MockTransport(mock)):
        try:
            config = RunConfig(
                model=provider.model_for(
                    rt, "furniture", "designer", "request_design_change"
                ),
                tracing_disabled=True,
            )
            await Runner.run(
                sdk_agent(rt, session),
                input=deepcopy(history),
                run_config=config,
                max_turns=2,
            )
        finally:
            await rt.aio.close()
    return requests


@pytest.mark.parametrize("case", ["461", "467"])
def test_public_sdk_triplet(case, room, tmp_path, record_property):
    from tests.unit.test_astra_geometry import sdk_prefix

    build, cfg = room
    terms = run.SOURCES[case]

    def scene(name):
        return _complete(build, case, terms, -0.25, name)

    data, m, initial = sdk_prefix(scene("first"), cfg, tmp_path, _texts()[case], terms)
    *_, history = reconstruct(data, m["receiver"], m["prefix_pin"])
    plan = shadow.prepare(data, m, digest(m), None, tmp_path, session=initial)
    assert plan["reached"] and not plan["rank"]["hit"]
    batch = Batch(plan, len, prefix=data)
    audit = {}

    from types import SimpleNamespace

    async def branch(k, arm):
        path = Path(arm["directory"])
        path.mkdir()
        session = GeometrySession(scene("scene_" + k), cfg)
        await session.tool.on_invoke_tool(
            SimpleNamespace(context=None, tool_call_id="obs2"), json.dumps(ROLES)
        )
        copy = shadow.prepare(data, m, digest(m), None, tmp_path, session=session)
        assert copy == plan and session.scene is not initial.scene
        rt = provider.Runtime(
            Ledger(path / "write.db", m["receiver"]["budget"]), arm["session"], k
        )
        rt.attach_repair(arm, batch)
        choice = plan["view"]["choices"][plan["rank"]["selected"]]
        requests = await _dispatch(
            rt, session, history, lambda: None if k == "H" else choice["args"]
        )
        counters = shadow.funnel(plan, session.writes)
        assert counters["native"] == int(k != "H") and counters["delivered"] is None
        if k != "H":
            assert session.writes[0]["sent"] == digest(choice["args"])
            assert session.writes[0]["unchanged"]
        audit[k] = dict(requests=requests, writes=session.writes, funnel=counters)

    asyncio.run(batch.run(branch))
    assert audit["P"]["requests"] == audit["M"]["requests"]
    assert set(batch.followups) == {"P", "M"}
    assert all(
        batch.followups[k]["body"] == audit[k]["requests"][1] for k in ("P", "M")
    )
    record_property(
        "choice",
        json.dumps(
            dict(
                arms=audit,
                rank=plan["rank"],
                seal=m["prefix_pin"],
                public=plan["visible_input"],
                choices=plan["view"]["choices"],
                rules=plan["view"]["constraints"],
                pre=plan["view"]["pre"],
            )
        ),
    )


@pytest.mark.parametrize(
    "fault", ["tamper", "unselected", "replay", "stale", "other_write"]
)
def test_sdk_ticket_burn(fault, room, tmp_path, record_property):
    from agents.exceptions import UserError
    from tests.unit.test_astra_geometry import sdk_prefix, move

    build, cfg = room
    scene = setup_scene(build, "controlled")
    data, m, session = sdk_prefix(scene, cfg, tmp_path)
    plan = shadow.prepare(data, m, digest(m), None, tmp_path, session=session)
    choices = plan["view"]["choices"]
    args = choices["projection"]["args"]

    def send(tag, params):
        rt = provider.Runtime(
            Ledger(tmp_path / (tag + ".db"), m["receiver"]["budget"]), tag, "H"
        )
        asyncio.run(
            _dispatch(rt, session, [dict(role="user", content=TEXT)], lambda: params)
        )

    wrong = args
    if fault == "replay":
        send("once", args)
        assert session.writes[-1]["executed"]
    if fault == "stale":
        scene.objects["peer"].bbox_max[1] += 0.01
    if fault == "other_write":
        assert move(scene, cfg, session, dict(args, object_id="peer", x=-1.3, y=0.1))[
            "success"
        ]
    if fault == "unselected":
        wrong = choices["alternative_1"]["args"]
    if fault == "tamper":
        wrong = dict(args, y=0.8)
    before = bounds(scene, "subject")
    for i, attempt in enumerate((wrong, args)):
        with pytest.raises(UserError, match="unissued|stale") as caught:
            send(f"bad{i}", attempt)
        assert isinstance(caught.value.__cause__, ValueError) or isinstance(
            caught.value.__context__, ValueError
        )
        assert session.last is None and session.writes[-1]["accepted"] is False
        assert bounds(scene, "subject") == before
    record_property("choice", json.dumps(session.writes))


def test_assignment_support_and_observation(room, tmp_path, record_property):
    from pydrake.math import RigidTransform
    from tests.unit.test_astra_geometry import sdk_prefix
    from tests.unit.test_furniture_relation_repair import _scene_with_supported_child
    from scenesmith.scene_expert.astra import visible

    build, cfg = room
    scene = setup_scene(build, "locked")
    scene.objects["subject"].transform = RigidTransform([0.0, 1.15, 0.0])
    text = TEXT + " Do not move the stool."
    data, m, session = sdk_prefix(scene, cfg, tmp_path, text)
    singleton = shadow.prepare(data, m, digest(m), None, tmp_path, session=session)
    counters = shadow.funnel(singleton, session.writes)
    assert (
        counters["assigned"] == counters["feasible"] == 1 and counters["multiple"] == 0
    )
    assert singleton["view"]["action"] == "hold" and not session.writes
    assert (
        singleton["arms"]["H"]["slot"] == ""
        and "Hold" in singleton["arms"]["M"]["slot"]
    )

    missing = setup_scene(build, "incomplete", run.SOURCES["461"])
    s, h, decide, _ = read(missing, cfg, _texts()["461"], run.SOURCES["461"])
    abstain = shadow.funnel(dict(public=decide()), [])
    assert abstain["assigned"] and abstain["feasible"] == 0
    allowed = {"observe_scene", s.tool.name, "get_current_scene_state"}
    pending = visible.coverage(h, run.SOURCES["461"], allowed, session=s)
    assert pending["action"] == "observe" and pending["next_observations"] == [
        "observe_scene"
    ]
    h.extend(
        [
            dict(
                type="function_call",
                name="observe_scene",
                call_id="inspect",
                arguments="{}",
            ),
            dict(type="function_call_output", call_id="inspect", output="inconclusive"),
        ]
    )
    assert (
        visible.coverage(h, run.SOURCES["461"], allowed, session=s)["action"]
        == "abstain"
    )

    _, seat, child, _ = _scene_with_supported_child(tmp_path)
    cart = _complete(build, "467", run.SOURCES["467"], 0.0, "loaded")
    cart.objects["subject"].support_surfaces = seat.support_surfaces
    child.description = "detergent bottle"
    cart.objects[child.object_id] = child
    session = GeometrySession(cart, cfg)
    packet = parse(call(session.tool, ROLES, "loaded"))
    assert packet["unavailable"] and not session.last
    record_property(
        "choice", json.dumps(dict(singleton=counters, abstain=abstain, attached=packet))
    )
