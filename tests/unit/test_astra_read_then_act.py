"""B2 offline controls. No paid transport or official task input."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from scenesmith.scene_expert.astra import action_effect as ae, dev_memory as dm
from scenesmith.scene_expert.astra import read_then_act as rx
from scenesmith.scene_expert.astra.dev_replay import encode
from scenesmith.scene_expert.astra.responses_wire import digest, parse, sha
from tests.unit.test_astra_prefix_pair import _call, _plan
from tests.unit.test_astra_provider import response


def move(x: float, y: float, yaw: float) -> dict:
    return dict(
        _call(dm.MOVE, "write"),
        arguments=json.dumps(dict(object_id="s", x=x, y=y, yaw=yaw)),
    )


def fixture(root: Path) -> dict:
    from agents.models.openai_responses import Converter
    from hydra import compose, initialize_config_dir
    from pydrake.math import RigidTransform
    from scenesmith.agent_utils.house import ClearanceOpeningData
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.scene_expert.astra import prefix_native as native
    from scenesmith.scene_expert.astra.oriented import VERSION
    from scenesmith.scene_expert.astra.responses_wire import INCLUDE
    from tests.unit.test_furniture_relation_repair import _object
    from tests.unit.test_astra_cycle_replay import _room, _frame, _panel

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    room = root / "anonymous"
    scene = _room(room, -1.0)
    g = scene.room_geometry
    g.floor = _object("base", "floor", (0.0, 0.0, -0.05), (5.0, 4.0, 0.1))
    g.openings = [
        ClearanceOpeningData(
            opening_id="door",
            opening_type="door",
            wall_direction="west",
            center_world=[-2.5, 0.0, 1.05],
            width=0.9,
            height=2.1,
            sill_height=0.0,
            clearance_bbox_min=[-2.5, -0.45, 0.0],
            clearance_bbox_max=[-1.6, 0.45, 2.1],
            wall_start=[-2.5, -2.0],
            wall_end=[-2.5, 2.0],
            position_along_wall=1.55,
        )
    ]
    s = scene.objects["s"]
    s.transform = RigidTransform([0.35, 0.0, 0.0])
    s.bbox_min[1], s.bbox_max[1] = -1.75, 1.75
    pre = ae.passage(scene, cfg)
    assert pre.regions == 2 and "s" in pre.blockers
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
    state = SceneTools(scene, cfg)._get_current_scene_impl()
    tools = rx.native_tools(scene, cfg)
    history = [dict(role="user", content="Review the subject relative to the anchor.")]
    for name, value in [
        (dm.READ, state),
        ("observe_scene", _panel(0, "views")["content"][1:]),
    ]:
        history.extend(
            [
                _call(name, name),
                dict(type="function_call_output", call_id="id" + name, output=value),
            ]
        )
    body = dict(
        include=INCLUDE,
        input=history,
        instructions="Review the design.",
        max_output_tokens=2048,
        model=rx.MODEL,
        parallel_tool_calls=False,
        reasoning={"effort": "medium"},
        store=False,
        tools=Converter.convert_tools(tools, []).tools,
    )
    obs, placed = native.public_read(scene, body, spec)
    assert placed and obs.options
    card = dm.Card(
        kind="net_repair",
        instruction=dm.ACCESS_FIRST,
        evidence=digest("anonymous"),
        control_supported=False,
    )
    budget = _plan().segments["M"].model_copy(update=dict(roles={"designer": 2}))
    wire = encode(body)
    point = dm.Opportunity(
        index=0,
        event=card.event,
        pre=sha(wire),
        observation=obs,
        already_placed=True,
        indivisible_batch=False,
    )
    start = _frame(scene, room)
    plan = rx.prepare([point], [wire], card, budget, frame_pin=digest(start))
    return dict(
        start=start,
        frame_pin=digest(start),
        room=room,
        cfg=cfg,
        card=card,
        stream=[point],
        requests=[wire],
        budget=budget,
        plan_pin=digest(plan),
    )


def pair_of_reads() -> list[dict]:
    return [_call(dm.ACCESS, "reach"), _call(dm.READ, "state")]


def run(case: dict, directory: Path, arm: str, *calls: list[dict] | None) -> dict:
    replies = tuple(encode(response(f"step{i}", c)) for i, c in enumerate(calls))
    return asyncio.run(rx.branch(arm=arm, workspace=directory, replies=replies, **case))


def test_native_followup(tmp_path: Path) -> None:
    pytest.importorskip("pydrake")
    case = fixture(tmp_path)
    output = []
    for arm, write in (("M", move(0.0, -1.35, 90.0)), ("P", move(0.0, 0.0, 0.0))):
        directory = tmp_path / arm
        record = run(case, directory, arm, pair_of_reads(), [write])
        output.append(record)
        assert record["executed"] and record["transition"]["success"], record["reason"]
        assert (
            record["terminal"] is None
            and record["transition"]["protected_improvement"] is None
        )
        request = parse((directory / "request_2.json").read_bytes())
        assert [m["call_id"] for m in request["input"][-2:]] == ["idreach", "idstate"]
        assert [digest(m["output"]) for m in request["input"][-2:]] == [
            r["result"] for r in record["reads"]
        ]
        assert sum(m.get("role") == "developer" for m in request["input"]) == 1
        assert record["transition"]["pre"] == record["transition"]["hold"]
        assert len(record["requests"]) == 2 and record["paid"] == 0
    m, p = output
    assert (
        m["requests"][0]["reply"] == p["requests"][0]["reply"]
        and m["reads"] == p["reads"]
    )
    assert m["plan"] == p["plan"] and m["pre"] == p["pre"]
    assert [m["reason"], p["reason"]] == ["connectivity_improved", "regression"]
    plan = parse((tmp_path / "P" / "preregistration.json").read_bytes())
    assert (
        not plan["distinguishable"] and plan["opportunities"][0]["identical_to_fixed"]
    )


def test_followup_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pydrake")
    case = fixture(tmp_path)
    first = move(0.0, -1.35, 90.0)
    later = dict(first, call_id="idlate", id="latemove")
    direct = run(case, tmp_path / "direct", "M", [first], [later])
    assert direct["executed"] and len(direct["requests"]) == 1
    for reason, replies in [
        ("no_call", (None,)),
        ("indivisible_group", ([first, later],)),
        ("indivisible_group", ([first, *pair_of_reads()],)),
        ("second_read", (pair_of_reads(), [_call(dm.READ, "second")])),
        ("missing_reply", (pair_of_reads(),)),
        ("invalid_response", (pair_of_reads(), pair_of_reads())),
        (
            "unsafe_arguments",
            (
                [
                    dict(
                        first,
                        arguments=json.dumps(
                            dict(object_id="unknown", x=0.0, y=1.0, yaw=0.0)
                        ),
                    )
                ],
            ),
        ),
    ]:
        directory = tmp_path / (reason + str(len(replies[0] or [])))
        rec = run(case, directory, "P", *replies)
        assert rec["reason"] == reason and not rec["executed"]
        assert rec["transition"] is rec["terminal"] is None and rec["paid"] == 0
        assert not (directory / "move").exists()
        assert not (directory / "feedback_2.json").exists()
    with pytest.raises(ValueError, match="unregistered"):
        run(dict(case, frame_pin=digest("other")), tmp_path / "changed", "M", [first])
    with pytest.raises(ValueError, match="unregistered"):
        run(case, tmp_path / "third", "P", pair_of_reads(), pair_of_reads(), [first])
    original = rx._read_group

    async def corrupt(*args: Any) -> tuple[list, list]:
        receipts, returns = await original(*args)
        returns[0]["output"] = "altered"
        return receipts, returns

    monkeypatch.setattr(rx, "_read_group", corrupt)
    rec = run(case, tmp_path / "corrupt", "M", pair_of_reads(), [first])
    assert rec["reason"] == "failed_read" and len(rec["requests"]) == 1
    assert not (tmp_path / "corrupt" / "request_2.json").exists()

    (point,) = case["stream"]
    none = rx.prepare([point], case["requests"], None, case["budget"])
    (row,) = none["opportunities"]
    assert row["no_slot"] == row["retrieval_policy"] != row["fixed"]
    assert not none["eligible"] and not row["triggered"] and row["neutral"] is None
    assert not rx.prepare([], [], case["card"], case["budget"])["eligible"]
    with pytest.raises(ValueError, match="bypassed"):
        rx.census(
            [point, point.model_copy(update={"index": 1})],
            case["requests"] * 2,
            case["card"],
        )
    with pytest.raises(ValueError, match="invalid two-reply"):
        rx.prepare([], [], None, _plan().segments["M"])


def test_restore_keeps_archived_wall_order_and_checks_geometry(tmp_path: Path) -> None:
    pytest.importorskip("pydrake")
    from tests.unit.test_astra_cycle_replay import _frame, _room

    room = tmp_path / "room"
    start = parse(json.dumps(_frame(_room(room, -1.0), room), sort_keys=True))
    walls = start["state"]["room_geometry"]["walls"]
    order = [wall["object_id"] for wall in walls]
    assert order != sorted(order)
    assert list(start["state"]["objects"]) == sorted(start["state"]["objects"])
    pin = digest(start)
    restored = ae.copy_scene(start, room, tmp_path / "fork")
    assert digest(start) == pin
    assert [str(w.object_id) for w in restored.room_geometry.walls] == order
    assert all(restored.objects[w.object_id] is w for w in restored.room_geometry.walls)
    assert digest(ae.frame(restored, room)["state"]) == digest(start["state"])

    walls[0]["object_id"] = order[1]
    with pytest.raises(ValueError, match="inconsistent wall identities"):
        ae.copy_scene(start, room, tmp_path / "duplicate")
    walls[0]["object_id"] = order[0]
    walls[0]["bbox_max"][0] += 0.01
    with pytest.raises(ValueError, match="drift at restore"):
        ae.copy_scene(start, room, tmp_path / "changed_geometry")


def test_original_against_hold(tmp_path: Path) -> None:
    pytest.importorskip("pydrake")
    case = fixture(tmp_path)
    start, room, cfg = (case[k] for k in ("start", "room", "cfg"))
    original = ae.copy_scene(start, room, tmp_path / "original")
    write = move(0.0, -1.35, 90.0)
    native = next(x for x in rx.native_tools(original, cfg) if x.name == dm.MOVE)
    raw = asyncio.run(ae.invoke(native, write))
    expected = digest(ae.frame(original, room)["state"])
    result = asyncio.run(
        ae.compare(
            start,
            room,
            tmp_path,
            cfg,
            write,
            expected_result=digest(raw),
            expected_state=expected,
        )
    )
    assert result["matched_original"] and result["success"]
    assert result["hold"] == result["pre"] != result["post"]
    assert result["effect"] == "connectivity_improved" and result["delivery"] is None
    rx.store(tmp_path / "effect.json", encode(result))
    bad = tmp_path / "different"
    bad.mkdir()
    with pytest.raises(ValueError, match="unreproduced write"):
        asyncio.run(
            ae.compare(
                start,
                room,
                bad,
                cfg,
                write,
                expected_result=digest("fake"),
                expected_state=expected,
            )
        )


def test_negative_controls() -> None:
    full = ae.Passage(regions=1, ratio=1.0, blockers=())
    t146 = ae.Passage(regions=2, ratio=0.999, blockers=("same",))
    assert ae.change(full, full, "s") == "no_matching_defect"
    assert (
        ae.change(t146, t146.model_copy(update={"ratio": 0.992}), "same")
        == "regression"
    )
    assert ae.change(t146, t146, "same") == "unresolved_or_new_blocker"
    assert ae.change(t146, full, "unrelated") == "no_matching_defect"
    for tool, value in [
        (dm.ACCESS, "Room has 2 disconnected regions"),
        (dm.READ, '{"success":false}'),
        ("check_physics", "geometry construction failed"),
        ("observe_scene", []),
    ]:
        with pytest.raises(ValueError):
            ae.signal(tool, value)


def test_maximal_read_window(tmp_path: Path) -> None:
    from copy import deepcopy
    from scenesmith.scene_expert.astra.source_window import first_move, read_window

    rows, payloads, values, results = [], {}, {}, []
    for seq, batch in enumerate(
        [
            [(dm.READ, '{"success":true,"objects":[],"furniture_count":0}')],
            [
                (
                    dm.ACCESS,
                    "Room has 2 disconnected regions\nReachability ratio: 99.9%\nBlocking furniture: chair",
                ),
                ("check_physics", "Physics violations detected (1)"),
                ("check_facing_tool", '{"success":true,"is_facing":false}'),
            ],
            [(dm.MOVE, "write")],
        ],
        1,
    ):
        ids = [f"id{seq}_{i}" for i in range(len(batch))]
        rows.extend(
            [
                dict(
                    seq=seq,
                    kind="sent",
                    stage="furniture",
                    role="designer",
                    event="request_design_change",
                    arm="X",
                    run="source",
                    decision="same",
                    wire_sha=digest(seq),
                    feedback=results.copy(),
                ),
                dict(
                    seq=seq,
                    kind="settled",
                    calls=ids,
                    response=str(seq),
                    response_sha=digest(ids),
                ),
                dict(seq=seq, kind="sdk", response=str(seq)),
            ]
        )
        for cid, (name, value) in zip(ids, batch, strict=True):
            args = {"object_id": "chair"} if name == dm.MOVE else {}
            rows.append(
                dict(
                    kind="executing",
                    seq=seq,
                    call_id=cid,
                    name=name,
                    arguments_sha=digest(args),
                )
            )
            for phase in ["before", "runner"]:
                pin = digest([cid, phase])
                frame = dict(
                    kind="frame",
                    seq=seq,
                    call_id_ref=cid,
                    phase=phase,
                    state=digest("pre"),
                    pin=pin,
                )
                payloads[pin] = dict(
                    name=name,
                    proposal=args,
                    feedback_sha=digest(value),
                    assets={"o": "digest"},
                )
                if phase == "runner" and name != dm.MOVE:
                    payloads[pin]["read_signal"] = ae.signal(name, value)
                rows.append(frame)
            rows.append(
                dict(
                    seq=seq,
                    kind="executed",
                    call_id=cid,
                    result=digest(value),
                    changed=name == dm.MOVE,
                )
            )
            results.append([cid, digest(value)])
            values[cid] = value

    def reconstruct(records: list, data: dict, supplied: dict) -> list:
        return read_window(records, "source", 3, lambda x: data[x["pin"]], supplied)

    assert first_move(rows, "source") == 3
    ok = reconstruct(rows, payloads, {})
    assert ok == reconstruct(rows, payloads, values)
    assert [r["seq"] for r in ok] == [1, 2, 2, 2]
    assert ok[1]["findings"]["partitioned"] and ok[2]["findings"]["hard"]
    assert not ok[3]["findings"]["facing"]
    rx.store(tmp_path / "group.json", encode(ok))
    tx = next(i for i, r in enumerate(rows) if r["seq"] == 3)
    for mode in (
        "reverse",
        "rollback",
        "asset",
        "write",
        "signal",
        "reply",
        "mixed",
        "missing",
        "late",
        "state",
    ):
        test, frames, observed = deepcopy(rows), deepcopy(payloads), {}
        if mode == "reverse":
            test[tx]["feedback"].reverse()
        if mode == "rollback":
            test.insert(tx, dict(kind="frame", phase="rollback"))
        if mode == "asset":
            frames[test[5]["pin"]]["assets"] = {}
        if mode == "write":
            test[6]["changed"] = True
        if mode == "signal":
            frames[test[5]["pin"]]["read_signal"] = None
        if mode == "reply":
            observed["id1_0"] = "corrupted"
        if mode == "mixed":
            test[10]["name"] = dm.MOVE
        if mode == "missing":
            test[7]["feedback"] = []
        if mode == "late":
            test[tx - 1], test[tx] = test[tx], test[tx - 1]
        if mode == "state":
            test[5]["state"] = digest("changed")
        with pytest.raises(ValueError):
            reconstruct(test, frames, observed)
    rows[tx]["decision"] = "another"
    assert not reconstruct(rows, payloads, {})


def test_cold_native_registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A resolved B config must support native trace and all five worker factories."""
    from scenesmith.experiments.indoor_scene_generation import (
        IndoorSceneGenerationExperiment,
    )
    from scenesmith.scene_expert.astra.x_release import STAGES, native_config

    monkeypatch.setenv("SCENEEXPERT_HSSD_DATA_DIR", str(tmp_path))
    cfg = native_config()
    assert cfg["name"] and "hydra" not in cfg
    assert cfg["experiment"]["_name"] == "scene_rsi_community"
    for stage in STAGES:
        registry = getattr(IndoorSceneGenerationExperiment, f"compatible_{stage}_agents")
        assert callable(registry[cfg[stage + "_agent"]["_name"]])


def test_unsigned_envelope(tmp_path: Path) -> None:
    """Only arithmetic and rejection checks. Never create approval or credential files."""
    from scenesmith.scene_expert.astra import x_release as x
    from scenesmith.scene_expert.astra.source_window import sealed_source

    campaign = "offline_arithmetic"
    journal = tmp_path / campaign
    journal.mkdir()
    draft = dict(
        campaign_id=campaign,
        registration={},
        resolved_config={},
        runtime={},
        ledger_root=str(journal),
    )
    cap = dict(cost=10**9, requests=818, input=818 * 65536, output=818 * 24576)
    args = dict(
        project="offline",
        returned_model="arithmetic-only",
        prices=dict(
            currency="USD",
            units_per_currency=100000,
            block=1000000,
            input_price=100,
            cached_price=100,
            output_price=200,
            extras=0,
            all_charges_covered=True,
        ),
        available=cap,
        other_reservations=dict.fromkeys(cap, 0),
        grant_end=x.STOP,
        quota_end=x.STOP,
        queue_seconds=1,
        lineage=dict(
            source=digest(1), parent=digest(2), family_shell=digest(3), chain=[]
        ),
        excluded=[digest(4)],
    )

    def create(now: int = x.TARGET_CLOSE - 100000, **kwargs: Any) -> dict:
        return x.materialize(draft, x.Inputs.model_validate(dict(args, **kwargs)), now)

    plan = create()
    assert plan["bindings"]["seed"] == 46101 and plan["arm"] == "X"
    meter = dict(
        basis="owner_authorized_usage",
        currency="TOKENS",
        units_per_currency=1,
        authorization=digest("independent grant"),
        usd_budget=10000,
        usd_cost=None,
    )
    tokens = dict(cap, cost=cap["input"] + cap["output"])
    usage = x.Campaign.model_validate(
        create(prices=meter, available=tokens)["campaign"]
    )
    assert usage.prices.charge(10, 2, 7) == 12
    assert usage.segments["X"].reserve(usage.prices).cost == 408 * (65536 + 24576)
    from tests.unit.test_astra_campaign import reserve, settle, writer
    from tests.unit.test_astra_dev_cycle import _lock, _order

    reg = x.prefix_registration(encode(_lock()), sha(encode(_lock())))
    order = _order(reg, usage)
    wrong = encode(order)
    with pytest.raises(ValueError, match="usage authorization mismatch"):
        x.check_order(wrong, sha(wrong), reg, usage, x.TARGET_CLOSE - 100000)
    order["pins"]["billing"] = usage.prices.authorization
    signed = encode(order)
    x.check_order(signed, sha(signed), reg, usage, x.TARGET_CLOSE - 100000)
    sample = usage.model_dump()
    for arm, seg in sample["segments"].items():
        seg["run"] = "dry_" + arm
        if arm in ("X", "Y"):
            seg["seconds"] = 1300  # Match the mock allocation used by writer().
    trial = tmp_path / "meter"
    trial.mkdir()
    ledger = writer(trial, plan=x.Campaign.model_validate(sample))
    seq, wire = reserve(ledger)
    ledger.sending(seq, wire)
    assert ledger.balance()["pending_cost"] == 65536 + 6
    with pytest.raises(ValueError):
        reserve(ledger)
    settle(ledger, seq, model=usage.returned_model)
    assert ledger.balance()["arms"]["X"]["cost"] == 12
    for bad in (
        dict(prices=meter, available=cap),
        dict(prices=dict(meter, usd_cost=0), available=tokens),
        dict(prices=dict(meter, usd_budget=10001), available=tokens),
        dict(prices=dict(meter, currency="USD"), available=tokens),
        dict(prices=meter, available=dict(tokens, requests=817)),
    ):
        with pytest.raises(ValueError):
            create(**bad)
    assert (
        sum(sum(row["roles"].values()) for row in plan["campaign"]["segments"].values())
        == 818
    )
    with pytest.raises(ValueError, match="missing cold"):
        sealed_source(plan, journal)
    for kw in [
        dict(available=dict(cap, requests=817)),
        dict(available=dict(cap, cost=1)),
        dict(excluded=[]),
        dict(excluded=[digest(1)]),
        dict(prices=None),
        dict(returned_model="deployment-version"),
        dict(grant_end=x.STOP + 1),
        dict(other_reservations=dict.fromkeys(cap, 1)),
        dict(now=x.TARGET_CLOSE - 30600 - 28800 - x.SAFETY - 1),
    ]:
        with pytest.raises(ValueError):
            create(**kw)
    assert not list(journal.iterdir())


def test_maxima_preserve_native_roles() -> None:
    from scenesmith.scene_expert.astra import x_release as x

    cfg = {
        stage + "_agent": dict(openai=dict(max_output_tokens=None))
        for stage in x.STAGES
    }
    cfg["furniture_agent"]["openai"]["max_output_tokens"] = dict(
        planner=1536, designer=24576, critic=12288
    )
    cfg["scene_expert"] = dict(
        structured_llm=dict(
            roles=dict(
                task_compiler=dict(max_tokens=768), global_planner=dict(max_tokens=2048)
            )
        )
    )
    with pytest.raises(ValueError, match="native response"):
        x.role_limits(cfg, 8192)
    bounds = x.role_limits(cfg, x.limits("arithmetic")["X"].per_output)
    assert bounds["furniture"] == cfg["furniture_agent"]["openai"]["max_output_tokens"]
