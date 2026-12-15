"""Isolated SceneRSI controls. No remote client, model, delivery or memory update."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert.astra import run, visible
from scenesmith.scene_expert.astra.geometry import _audit_landing
from scenesmith.scene_expert.astra.responses_wire import digest
from tests.unit.test_astra_choices import _complete, _peer, _summary, _texts
from tests.unit.test_astra_fork import ROLES, room as room
from tests.unit.test_astra_geometry import move, read


def test_references(room, record_property):
    build, cfg = room
    orig = _texts()["467"]
    terms = run.SOURCES["467"]
    extra = "The cart is centered in front of the dryer."
    evidence = {}
    expected = None
    for tag, text in {
        "main": orig.replace("parked in front", "parked centered in front"),
        "short": orig + " " + extra,
        "repeat": orig + " " + extra.replace("cart", "laundry cart"),
        "first": extra + "\n  " + orig,
        "spaces": orig + "   " + extra.replace("cart is", "cart \n is"),
        "twice": orig + " " + extra + " " + extra,
        "unrelated": orig + " A wall is white.",
        "plain": orig,
    }.items():
        scene = _complete(build, "467", terms, -0.25, tag)
        session, _, decide, _ = read(scene, cfg, text, terms)
        decision = decide()
        rules = decision["rules"]
        record = evidence[tag] = _summary(decision)
        centered = tag not in {"unrelated", "plain"}
        assert rules["centered"] is centered and decision["action"] == "move", record
        assert record["count"] == (2 if centered else 8)
        assert all(
            text[slice(*r["span"])] == r["text"]
            for r in rules["references"] + rules["obligations"]
        )
        assert all(
            r["resolved"] and len(r["candidates"]) == 1 for r in rules["references"]
        )
        assert any(
            r["relation"] == "supports"
            and r["roles"] == ["laundry cart", "detergent bottle"]
            and r["status"] == "deferred"
            for r in rules["obligations"]
        )
        if centered:
            assert all(abs(p[0]) < 1e-8 for p in record["positions"])
            expected = expected or record["positions"]
            assert record["positions"] == expected
        args = decision["choices"]["projection"]["args"]
        assert move(scene, cfg, session, args, checked=True)["success"]
        record.update(
            writes=session.writes,
            references=rules["references"],
            rules=decision["constraints"],
        )
        assert session.writes[0]["measured"]["lateral_m"] == pytest.approx(
            0 if centered else 0.30
        )
        assert read(scene, cfg, text, terms)[2]()["action"] == "hold"
    assert len({v["pre"] for v in evidence.values()}) == 1
    record_property("blind", json.dumps(evidence))


def test_uncertainty(room, record_property):
    build, cfg = room
    orig = _texts()["467"]
    terms = run.SOURCES["467"]
    extra = "The cart is centered in front of the dryer."
    rows = {}
    for tag, suffix in {
        "indefinite": extra.replace("The", "A"),
        "second_intro": extra.replace("The cart", "A laundry cart"),
        "second_object": extra,
        "same_type": extra,
        "loaded": extra,
        "reversed": "The dryer is in front of the cart.",
        "unknown": "The cart stands near a wall.",
        "opposite": "The cart must be behind the dryer.",
        "protected": "Do not move the cart.",
        "unresolved": "Its wheels must stay clear.",
        "alias_only": "The other cart is behind the dryer.",
    }.items():
        scene = _complete(build, "467", terms, -0.25, tag)
        if tag in ("second_object", "same_type", "loaded"):
            _peer(
                scene,
                {
                    "loaded": "detergent_bottle",
                    "second_object": "tea_cart",
                    "same_type": "laundry_cart",
                }[tag],
                (1.65, 0.0, 0.1),
                (0.1, 0.1, 0.2),
            )
        session, h, decide, witness = read(scene, cfg, orig + " " + suffix, terms)
        result = decide()
        assert (
            result["action"] == "abstain"
            and not result["choices"]
            and not session.writes
        ), (tag, _summary(result))
        rows[tag] = dict(
            missing=result["missing"], writes=session.writes, action=result["action"]
        )
        if tag == "second_object":
            mention = next(x for x in result["references"] if x["text"] == "cart")
            assert len(mention["candidates"]) == 2 and not mention["resolved"]
            allowed = {"get_current_scene_state", "observe_scene", session.tool.name}
            assert visible.coverage(h, terms, allowed, session=session)[
                "next_observations"
            ] == ["observe_scene"]
            h.extend(
                [
                    dict(
                        type="function_call",
                        call_id="extra",
                        name="observe_scene",
                        arguments="{}",
                    ),
                    dict(
                        type="function_call_output", call_id="extra", output="unknown"
                    ),
                ]
            )
            assert (
                visible.coverage(h, terms, allowed, session=session)["action"]
                == "abstain"
            )
            rows[tag]["reference"] = mention
        assert session._issued is None
    record_property("blind", json.dumps(rows))


def test_rejected_reinterpretation_revokes_ticket(room):
    build, cfg = room
    terms = run.SOURCES["467"]
    text = _texts()["467"]
    scene = _complete(build, "467", terms, -0.25, "superseded")
    session, h, decide, _ = read(scene, cfg, text, terms)
    old = decide()["choices"]["projection"]["args"]
    h[0]["content"] = "Place the dryer in front of the laundry cart."
    assert decide()["action"] == "abstain"
    with pytest.raises(ValueError, match="unissued"):
        move(scene, cfg, session, old, checked=True)


def test_intersection_and_independent_check(room):
    build, cfg = room
    terms = ("utility trolley", "drying machine", "drying machine")
    scene = _complete(build, "467", terms, -0.25, "intersection")
    # Neither head is a hard-coded synonym. Remove the ambiguous machine first.
    scene.objects["washing_machine"].description = "basin"
    first = "A utility trolley is parked in front of the drying machine with at least 0.10 m clearance."
    second = "The trolley is centered in front of the machine with at least 0.20 m clearance."
    third = "The trolley has at least 0.15 m clearance from the machine."
    for wording in ([first, second, third], [second, third, first]):
        session, _, decide, witness = read(scene, cfg, " ".join(wording), terms)
        report = decide()
        assert report["action"] == "move" and report["minimum_gap_m"] == 0.2, _summary(
            report
        )
        assert all(
            c["gap"] >= 0.2 - 1e-8 and abs(c["lateral"]) < 1e-8
            for c in report["choices"].values()
        )
        assert (
            len(
                [
                    r
                    for r in report["rules"]["obligations"]
                    if r["relation"] == "centered"
                ]
            )
            == 1
        )
    snap = witness["packet"]["scene"]
    assert move(
        scene, cfg, session, report["choices"]["projection"]["args"], checked=True
    )["success"]
    from scenesmith.scene_expert.astra.geometry import _scene

    post = _scene(scene, cfg)
    for dx, dy in ((0.1, 0), (0, -0.55)):
        damaged = deepcopy(post)
        for pt in damaged["objects"]["subject"]["footprint"]:
            pt[0] += dx
            pt[1] += dy
        with pytest.raises(ValueError, match="landing obligation"):
            _audit_landing(snap, damaged, ROLES, report["rules"])


# This is a constructed policy shift, not four independent scene families.
# Only the scoring side sees receiver assignments. Inward 5 cm offsets from
# the source scripts avoid replaying the exact same destination as evidence.
DUTIES = (
    "The peer awaits placement for reading.",
    "The peer awaits placement for sorting.",
)
EXAMPLES = ((DUTIES[0], 0.65), (DUTIES[1], 1.5))
SCRIPTS = (0.70, 1.45, 0.70, 1.45)
PUBLIC = (*DUTIES, "", "")
MODES = ("matched", "shuffled", "removed")


def _pool(room):
    from tests.unit.test_astra_fork import _paired

    return [asyncio.run(_paired(room, pending=text, future=y)) for text, y in EXAMPLES]


def _prefix(room, base, index, text):
    from tests.unit.test_astra_geometry import sdk_prefix, TEXT
    from tests.unit.test_astra_choices import _retrieval_room

    folder = base / f"prefix{index}"
    folder.mkdir()
    build, cfg = room
    prompt = (TEXT.replace("0.05", "0.2") + " " + text).strip()
    return sdk_prefix(_retrieval_room(build, f"observer{index}"), cfg, folder, prompt)


def _trial(prefix, pool, folder, mode, n):
    from scenesmith.scene_expert.astra.blind import BlindBatch, VERSION

    data, m, session = prefix
    protocol = dict(
        manifest=m, version=VERSION, pool=digest(pool), mode=mode, sequence=n
    )
    return BlindBatch(data, protocol, digest(protocol), pool, folder, session), protocol


async def _send(room, batch, trial, fault=None):
    from scenesmith.scene_expert.astra import provider
    from scenesmith.scene_expert.astra.geometry import GeometrySession
    from scenesmith.scene_expert.astra.responses_wire import Ledger
    from tests.unit.test_astra_choices import _dispatch, _retrieval_room

    build, cfg = room
    arms, sessions = {}, {}

    async def branch(k, arm):
        path = Path(arm["directory"])
        path.mkdir(parents=True)
        session = sessions[k] = GeometrySession(
            _retrieval_room(build, f"scene{trial}{k}"), cfg
        )
        await session.tool.on_invoke_tool(
            SimpleNamespace(context=None, tool_call_id="obs2"), json.dumps(ROLES)
        )
        if k != "H":
            batch.prepare_session(session, k)
        rt = provider.Runtime(
            Ledger(path / "write.db", batch.identity["budget"]), arm["session"], k
        )
        rt.attach_repair(arm, batch)

        def produce():
            if k == "H":
                return None
            # The mock only echoes its own visible proposal, never the target or history.
            args = json.loads(rt.slot[rt.slot.index("{") :])
            if k == "M" and fault:
                fault(session, rt, args)
            return args

        requests = await _dispatch(rt, session, batch.history, produce)
        arms[k] = dict(requests=requests, writes=deepcopy(session.writes))
        if k == "H":
            assert len(requests) == 1 and not session.writes
        else:
            (w,) = session.writes
            assert (
                len(requests) == 2
                and w["executed"]
                and w["unchanged"]
                and w["delivery"] is None
            )
            assert (
                w["selection"] == arm["selection"]
                and w["candidate"] == w["selection"]["selected"]
            )
            assert w["signed_args"] == w["sent_args"] and w["sent_args"]["yaw"] is None
            assert w["expected"] == w["sent"] == w["selection"]["args"]
            assert batch.followups[k]["body"] == requests[1]

    await batch.run(branch)
    assert set(batch.followups) == {"P", "M"} and len(set(batch.requests.values())) == 1
    return arms, sessions


def _score(session, y):
    """One fixed peer move. Compute loss from measured world AABBs, never from proposed args."""
    from scenesmith.scene_expert.astra.geometry import _scene
    from tests.unit.test_astra_geometry import bounds
    import math

    scene, cfg = session.scene, session.cfg
    original = _scene(scene, cfg)
    args = dict(object_id="peer", x=0.56, y=y, yaw=None)
    reply = move(scene, cfg, session, args)
    post = _scene(scene, cfg)
    assert reply["success"] and reply["object_id"] == "peer"
    assert math.dist(post["objects"]["peer"]["origin"][:2], [args["x"], y]) < 1e-8
    a, b = bounds(scene, "peer")

    def clearance(key):
        lo, hi = bounds(scene, key)
        return max(max(lo[i] - b[i], a[i] - hi[i]) for i in (0, 1))

    gap = clearance("subject")
    anchor = clearance("anchor")
    damage = (
        not all(v["floor_contact"] for v in post["objects"].values())
        or post["reach"]["components"] != 1
        or anchor < 0.1
        or gap < 0
        or any(
            original["objects"][k] != post["objects"][k] for k in ("subject", "anchor")
        )
    )
    assert not damage
    return dict(
        pre=digest(original),
        post=digest(post),
        script=args,
        actor="script_fixture",
        reply=reply,
        landed=post["objects"]["peer"]["origin"],
        clearance=gap,
        anchor_clearance=anchor,
        components=post["reach"]["components"],
        loss=int(gap < 0.1),
        damage=damage,
        delivery=None,
    )


def test_blind_forks(room, tmp_path, record_property):
    """Freeze all twelve triplets before dispatch, finish all sends before scoring."""
    pool = _pool(room)
    pin = digest(pool)
    scoring = dict(y=SCRIPTS, x=0.56, metric="axis_clearance_m", threshold=0.10)
    commitment = digest(scoring)
    trials = []
    for i, text in enumerate(PUBLIC):
        prefix = _prefix(room, tmp_path, i, text)
        for mode in MODES:
            seq = len(trials)
            batch, protocol = _trial(prefix, pool, tmp_path / f"trial{seq}", mode, seq)
            trials.append((i, batch, protocol))
    assert len({b.rank["pool"] for _, b, _ in trials}) == 1
    assert len({b.view["pre"] for _, b, _ in trials}) == 1
    assert (
        len(
            {
                digest([v["args"] for v in b.view["choices"].values()])
                for _, b, _ in trials
            }
        )
        == 1
    )
    assert len({b.visible for i, b, _ in trials if i >= 2}) == 1
    assert len({b.view["frozen"] for i, b, _ in trials if i >= 2}) == 1
    for i in range(len(PUBLIC)):
        assert (
            len(
                {
                    (b.pin, b.visible, b.view["frozen"], b.view["constraints"])
                    for j, b, _ in trials
                    if i == j
                }
            )
            == 1
        )

    def decisions():
        return [
            dict(
                index=i,
                protocol=digest(p),
                rank=b.rank,
                selections={k: b.arms[k]["selection"] for k in "PM"},
            )
            for i, b, p in trials
        ]

    frozen = digest(decisions())
    dispatches = [
        asyncio.run(_send(room, b, seq)) for seq, (_, b, _) in enumerate(trials)
    ]
    assert (
        digest(decisions()) == frozen
        and digest(scoring) == commitment
        and digest(pool) == pin
    )
    rows = []
    serials = set()
    for (i, b, p), (arms, sessions) in zip(trials, dispatches, strict=True):
        for k in "PM":
            row = arms[k]
            (w,) = row["writes"]
            assert w["selection"]["serial"] not in serials
            serials.add(w["selection"]["serial"])
            row["outcome"] = _score(sessions[k], scoring["y"][i])
            assert row["outcome"]["pre"] == w["post"]
            row["travel_m"] = next(
                c["travel"]
                for c in b.view["choices"].values()
                if c["id"] == w["candidate"]
            )
        wp, wm = [arms[k]["writes"][0] for k in "PM"]
        changed = wp["candidate"] != wm["candidate"]
        assert changed == (wp["sent"] != wm["sent"]) == (wp["landed"] != wm["landed"])
        assert changed == (arms["P"]["requests"][0] != arms["M"]["requests"][0])
        assert changed == (
            (i == 0 and p["mode"] == "matched") or (i == 1 and p["mode"] == "shuffled")
        )
        loss = [arms[k]["outcome"]["loss"] for k in "PM"]
        assert loss == [int(i % 2 == 0), int((i % 2 == 0) ^ changed)]
        rows.append(
            dict(
                index=i,
                protocol=digest(p),
                public=b.visible,
                seal=b.pin,
                pre=b.view["pre"],
                rules=b.view["constraints"],
                choices=b.view["choices"],
                rank=b.rank,
                arms=arms,
            )
        )
    assert len(serials) == 24
    record_property(
        "blind",
        json.dumps(
            dict(
                pool=pool,
                source_version=pin,
                public=PUBLIC,
                decisions=decisions(),
                frozen=frozen,
                commitment=commitment,
                scoring=scoring,
                trials=rows,
            )
        ),
    )


def test_common_support(room, tmp_path, record_property):
    from scenesmith.scene_expert.astra.blind import compare
    from tests.unit.test_astra_fork import _paired

    pool = _pool(room)
    prefix = _prefix(room, tmp_path, 0, "")
    batch, _ = _trial(prefix, pool, tmp_path, "matched", 0)
    assert batch.rank["families"] == 1 and batch.rank["records"] == 2
    p = batch.view["program"]
    # Same tick and prefix, with deliberately perturbed evidence only.
    bad = deepcopy(pool[0])
    bad["contract"]["budget"]["far"] = [2, 1]
    missing = deepcopy(pool[0])
    missing["paths"].pop("far")
    wrong = deepcopy(pool[0])
    wrong["pair"]["near"]["delivered"] = True
    wrong["pair"]["near"]["future_loss"] = 0
    wrong["paths"]["near"][0]["post"]["world"]["peer"][1][0] += 0.1
    broken = deepcopy(pool[0])
    broken["paths"]["near"][0]["pre"] = digest("other")
    damaged = asyncio.run(_paired(room, future=0.55, pending=DUTIES[0]))
    tie = asyncio.run(_paired(room, future=1.1, pending=DUTIES[0]))
    examples = dict(
        combined=pool,
        reverse=pool[::-1],
        duplicate=[pool[0]] * 4 + [pool[1]],
        empty=[],
        forward=pool[:1],
        negative=pool[1:],
        budget=[pool[0], bad],
        missing=[pool[0], missing],
        unverified=[pool[0], wrong],
        broken=[pool[0], broken],
        damage=[pool[0], damaged],
        tie=[pool[0], tie],
    )
    rows = {k: compare(batch.view, v, "matched") for k, v in examples.items()}
    assert all((v["selected"] != p) == (k == "forward") for k, v in rows.items())
    assert rows["forward"]["advantage"] == 1
    assert all(
        rows[k]["gain"] == batch.rank["gain"] and rows[k]["records"] == 2
        for k in ("reverse", "duplicate")
    )
    assert set(batch.rank["gain"].values()) == {-1, 0}
    assert len(batch.rank["common"]) == 2 < len(batch.view["choices"])
    assert rows["tie"]["hit"] and set(rows["tie"]["gain"].values()) == {0}
    assert all(
        rows[k]["fallback"] == "incomplete_comparison"
        for k in ("damage", "missing", "unverified", "broken", "budget")
    )
    for changed in (
        {"openings": [{}], "robot_width": 0.3},
        {"openings": [], "robot_width": 0.5},
    ):
        assert (
            compare(dict(batch.view, access=changed), pool[:1], "matched")["selected"]
            == p
        )
    for label, duty in enumerate(DUTIES, 1):
        context = _prefix(room, tmp_path, label, duty)
        matching, _ = _trial(context, pool, tmp_path, "matched", label)
        permuted = compare(matching.view, pool[::-1], "matched")
        assert matching.rank["selected"] == permuted["selected"]
        assert matching.rank["families"] == matching.rank["records"] == 1
    record_property("blind", json.dumps(rows))


def test_isolated_dispatch(room, tmp_path, record_property):
    from scenesmith.scene_expert.astra.blind import BlindBatch
    from scenesmith.scene_expert.astra.fork import Batch
    from scenesmith.scene_expert.astra.geometry import GeometrySession
    from scenesmith.scene_expert.astra import shadow
    from tests.unit.test_astra_choices import _retrieval_room
    from tests.unit.test_astra_geometry import call, bounds

    build, cfg = room
    pool = _pool(room)
    prefix = _prefix(room, tmp_path, 0, DUTIES[0])
    data, m, observer = prefix
    batch, protocol = _trial(prefix, pool, tmp_path, "matched", 0)
    selected = batch.rank["selected"]
    assert selected != batch.view["program"]
    alternate = batch.view["choices"][selected]["args"]
    with pytest.raises(ValueError, match="unsealed trial"):
        BlindBatch(data, protocol, digest(protocol), pool[::-1], tmp_path, observer)
    overlap = deepcopy(pool)
    overlap[0]["geometry"] = m["receiver"]["geometry"]
    with pytest.raises(ValueError, match="overlap"):
        _trial(prefix, overlap, tmp_path, "matched", 1)
    baseline = shadow.prepare(data, m, digest(m), None, tmp_path, session=observer)
    baseline["rank"]["selected"] = selected
    with pytest.raises(ValueError, match="unfrozen move"):
        Batch(baseline, len, prefix=data)
    with pytest.raises(ValueError, match="unissued parameters"):
        move(observer.scene, cfg, observer, alternate, checked=True)

    def fresh(tag):
        s = GeometrySession(_retrieval_room(build, tag), cfg)
        call(s.tool, ROLES, "obs2")
        return s

    issued = fresh("issued")
    batch.prepare_session(issued, "M")
    with pytest.raises(ValueError, match="duplicate trial"):
        batch.prepare_session(fresh("second"), "M")
    # The failed default move above consumed the observer stamp. Rebuild
    # that read on a fresh scene to isolate the durable serial check.
    replica, _ = _trial((data, m, fresh("reobserved")), pool, tmp_path, "matched", 0)
    with pytest.raises(ValueError, match="duplicate trial serial"):
        replica.prepare_session(fresh("replica"), "M")
    with pytest.raises(ValueError, match="unissued fixture dispatch"):
        move(issued.scene, cfg, issued, alternate, checked=True)
    with pytest.raises(ValueError, match="stale"):
        move(issued.scene, cfg, issued, alternate, checked=True)
    assert not any(w["accepted"] for w in issued.writes)

    prefix = _prefix(room, tmp_path, 1, DUTIES[0])
    receipts = {}
    for n, case in enumerate(("changed", "stale", "different_arm", "wrong_args"), 10):
        executor, _ = _trial(prefix, pool, tmp_path / f"fault{n}", "matched", n)
        if case == "changed":
            executor.arms["M"]["selection"]["selected"] = digest("wrong")
            with pytest.raises(ValueError, match="trial changed"):
                executor.prepare_session(fresh("changed"), "M")
            continue
        seen = {}

        def fault(session, rt, args, case=case, seen=seen):
            seen.update(session=session, before=bounds(session.scene, "subject"))
            if case == "different_arm":
                rt.repair["selection"]["arm"] = "P"
            elif case == "stale":
                session.scene.objects["peer"].bbox_max[1] += 0.02
            else:
                args["y"] = 0.8

        with pytest.raises(ExceptionGroup):
            asyncio.run(_send(room, executor, n, fault))
        failed = seen["session"]
        assert (
            len(failed.writes) == 1
            and not failed.writes[0]["accepted"]
            and failed.last is None
        )
        with pytest.raises(ValueError, match="stale"):
            move(failed.scene, cfg, failed, alternate, checked=True)
        assert bounds(failed.scene, "subject") == seen["before"]
        receipts[case] = failed.writes
    record_property("blind", json.dumps(receipts))
