"""Sealed, offline controls. No live model, private data or bank updates."""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from tests.unit import test_repair_boundaries as controls
from scenesmith.scene_expert.slow_memory import (
    repair_index as idx,
    repair_boundaries as rb,
    repair_credit as cr,
    repair_event as revent,
    repair_fork as rf,
)


def test_lost_with_copied_report(tmp_path, monkeypatch):
    args = controls.fixture(tmp_path, monkeypatch, "lost")
    row = controls.review_for(revent.read_event(*args), "lost")
    m = row["c"]["measurements"]
    assert m["before"]["state_sha256"] == m["returned"]["state_sha256"]
    for key in ("independent_label", "report"):
        m["returned"][key] = deepcopy(m["adopted"][key])
    path = tmp_path / "wrong.json"
    outcome = cr.inspect(*args, path, controls.save(path, row))
    assert (
        outcome["status"] == "missing_evidence"
        and "report conflict" in outcome["reason"]
    )
    assert not outcome.get("review_candidates")


def test_first_exposure():
    r = dict(memory_type="success", memory_id="s", content_hash="1" * 64)
    frag = "check anchor"
    text = "Memory\n1. " + frag

    def audit(old, now, **kw):
        return revent.delivery_audit(
            {"records": {"success": {"s": r}}},
            [r],
            dict(text=text, decisions=[dict(**r, decision="delivered")]),
            [
                dict(role="user", content=old),
                dict(role="user", content=[dict(type="text", text=s) for s in now]),
            ],
            [dict(**r, text=frag)],
            **kw,
        )

    rows = [
        audit("", [text]),
        audit(text, ["change"]),
        audit(text, [text]),
        audit("", [text, frag]),
        audit("", [text, text]),
    ]
    assert [len(x["delivered"]) for x in rows] == [1, 0, 0, 0, 0]
    assert [bool(x["repeated"]) for x in rows] == [False, False, True, True, True]
    assert audit("", [text], history_complete=False)["unknown"]
    assert audit(
        "", [text], prior=[[dict(**r, text_sha256=idx._digest(frag), copies=1)]]
    )["repeated"]
    assert audit("", [text], prior=[[]])["unknown"]


def _predicate(row):
    return {
        k: v
        for k, v in row.items()
        if k not in ("constraint_id", "evidence_span", "confidence", "inference_reason")
    }


def test_semantic_binding(tmp_path, monkeypatch):
    from scenesmith.scenebenchmark_critic.intent_schema import validate_intent_contract
    from scenesmith.scenebenchmark_critic.intent_contract import SCHEMA_VERSION

    spans = ["a folding red stool stands near the door", "stool stands near the door"]
    prompt = spans[0] + "."
    sha = hashlib.sha256(prompt.encode()).hexdigest()

    def compile_one(span):
        return validate_intent_contract(
            dict(
                schema_version=SCHEMA_VERSION,
                prompt_sha256=sha,
                constraints=[
                    dict(
                        relation="near",
                        subjects=dict(category="stool", count=1),
                        targets=dict(category="door", count=1),
                        source="explicit_prompt",
                        evidence_span=span,
                    )
                ],
            )
        )["constraints"][0]

    a, b = map(compile_one, spans)
    spec = dict(
        controls.SPEC,
        constraints={"primary": "opening"},
        prompt_sha256=sha,
        semantics=dict(primary=dict(predicate=_predicate(a), spans=spans)),
    )
    rb.check_spec(spec)
    idx.validate_semantics(spec, prompt)
    contract = dict(prompt_sha256=sha, constraints=[a])

    def resolve(rows):
        return idx.bind(spec, dict(contract, constraints=rows))["primary"]

    assert resolve([a]) != resolve([b]) and all(
        resolve([i]) == i["constraint_id"] for i in (a, b)
    )
    for bad in (
        [],
        [a, b],
        [dict(a, strength="soft")],
        [dict(a, subjects=b["targets"])],
        [dict(a, evidence_span="door")],
        [dict(b, relation="next_to")],
    ):
        assert resolve(bad) is None
    monkeypatch.setenv("SCENEEXPERT_NATURAL_VISIT_ROOT", str(tmp_path))
    launch = dict(
        assignment_id="a",
        attempt_id="b",
        plan_sha256=sha,
        job_uid="j",
        worker_uid="w",
        target=dict(case_id="control"),
        repair_observation=spec,
    )
    controls.save(tmp_path / "policy_run_receipt.json", launch)
    rb.seal_contract(prompt, contract)
    rb.seal_contract(prompt, dict(contract, constraints=[b]))
    sealed = json.loads(
        (tmp_path / "repair_boundaries/control/semantics.json").read_bytes()
    )
    assert sealed["bindings"]["primary"] == a["constraint_id"]
    monkeypatch.setattr(controls, "SPEC", spec)
    args = controls.fixture(
        tmp_path / "indexed", monkeypatch, "model", semantic=(prompt, contract)
    )
    event = revent.read_event(*args)
    assert event["bindings"] == sealed["bindings"]
    assert len(event["turns"]) == 1 and len(event["turns"][0]["call"]["actions"]) == 2
    assert event["pairs"][a["constraint_id"]] is None
    assert cr.inspect(*args)["reply_index"][0]["writes"] == 1
    next((args[0] / "repair_boundaries/control").glob("*.end.cut.json")).write_bytes(
        b"{}"
    )
    assert cr.inspect(*args)["status"] == "missing_evidence"
    history = [dict(primary=[[], ["d"]]), dict(primary=[["s"], ["d"]])]
    assert idx.first_pair(history, "primary") == ("s", "d")
    for end in ([], ["s", "t"], ["t"]):
        with pytest.raises(ValueError):
            idx.first_pair(history + [dict(primary=[end, ["d"]])], "primary")


def test_cuts_two_replies_and_parallel_group():
    def frame(a, b):
        return dict(state=dict(objects=dict(a=a, b=b), meta=[a]), assets=dict(a="a"))

    x, y, z = frame(0, 0), frame(1, 0), frame(1, 1)
    actions = [dict(id=i, name="move_furniture_tool") for i in ("a", "b")]
    edits = [dict(action=a) for a in actions]

    def cut(i, start, end, ids):
        return dict(
            ordinal=i, patch=idx.delta(start, end), overlap=False, completed=ids
        )

    cuts = [cut(0, x, x, []), cut(1, x, y, ["a"]), cut(2, y, z, ["b"])]
    calls = [dict(actions=[a]) for a in actions]
    turns = revent.recover_turns(x, z, cuts, calls, edits)
    assert [len(t["edits"]) for t in turns] == [1, 1]
    assert (
        turns[0]["runner"]
        == turns[1]["before"]
        == idx.apply(z, cuts[-1]["patch"], True)
        == y
    )
    merged = revent.recover_turns(
        x, z, [cuts[0], cut(1, x, z, ["a", "b"])], [dict(actions=actions)], edits
    )
    assert len(merged) == 1 and len(merged[0]["edits"]) == 2
    for broken in (
        dict(completed=[]),
        dict(overlap=True),
        dict(ordinal=1),
        dict(patch=cuts[1]["patch"]),
    ):
        with pytest.raises(ValueError):
            revent.recover_turns(
                x, z, [*cuts[:-1], dict(cuts[-1], **broken)], calls, edits
            )


def test_later_break_and_repair(tmp_path, monkeypatch):
    ev = revent.read_event(*controls.fixture(tmp_path, monkeypatch, "model"))
    ev.update(subsequent=["lost", "fixed"])
    review = controls.review_for(ev, "model")["c"]
    m = review["measurements"]
    for key, old in (("lost", "before"), ("fixed", "runner")):
        ev["frames"][key] = ev["frames"][old]
        ev["hashes"][key] = ev["hashes"][old]
        m[key] = dict(m[old], phase=key)
    assert cr._measure(ev, review, "c")["status"] == "not_retained"


def _late_subject_controls(root, original, labels, cid, pair):
    """Use real RoomScene measurements and substitute only the recovered event."""
    from unittest.mock import patch

    early = deepcopy(original["frames"]["before"])
    early["state"]["objects"].pop(pair[0])
    early["assets"].pop("dummy.obj", None)
    before, after = (original["frames"][k] for k in ("before", "runner"))
    calls = [
        dict(
            request_id=str(i),
            request_sha256="1" * 64,
            response_sha256="2" * 64,
            actions=[dict(id=str(i))],
        )
        for i in range(2)
    ]
    event = dict(
        original,
        decision_id="d",
        decision_order=["d"],
        calls=calls,
        target="engineering_fixture",
        fast=None,
        bindings={"primary": cid},
        frames=dict(original["frames"], before=early),
        turns=[
            dict(
                call=calls[0],
                before=early,
                runner=before,
                edits=[dict(status="unresolved")],
            ),
            dict(call=calls[1], before=before, runner=after, edits=original["edits"]),
        ],
    )
    reply = cr.reply_event(event, 1)
    row = dict(
        event_id=reply["event_id"],
        constraint_id=cid,
        pair=pair,
        keep_no_edit=True,
        matched_budget=True,
        keep_start=reply["hashes"]["before"],
        measurements=labels,
    )
    verdict = dict(
        invocation={"status": "subject_not_yet_present"},
        replies={"0": None, "1": {cid: row}},
    )
    for mode in (
        "valid",
        "null",
        "false_absence",
        "missing_reply",
        "wrong_report",
        "damaged",
        "unknown_protection",
        "wrong_receipt",
        "mismatch_pair",
        "unbound",
        "missing_anchor",
        "many_writes",
    ):
        ev = deepcopy(event)
        review = deepcopy(verdict)
        m = review["replies"]["1"][cid]["measurements"]
        if mode == "null":
            review["invocation"] = None
        if mode == "false_absence":
            ev["frames"]["before"] = before
        if mode == "missing_reply":
            del review["replies"]["0"]
        if mode == "wrong_report":
            m["returned"]["report"] = m["before"]["report"]
        if mode == "damaged":
            m["returned"]["protections"]["access"] = "fail"
        if mode == "unknown_protection":
            m["returned"]["protections"]["access"] = "unknown"
        if mode == "wrong_receipt":
            ev["turns"][1]["edits"][0]["status"] = "unknown"
        if mode == "mismatch_pair":
            ev["pairs"][cid] = ("other", pair[1])
        if mode == "unbound":
            ev["bindings"]["primary"] = None
        if mode == "missing_anchor":
            ev["frames"]["before"]["state"]["room_geometry"]["openings"] = []
        if mode == "many_writes":
            ev["turns"][1]["edits"] *= 2
        path = root / (mode + ".json")
        with patch.object(cr, "read_event", return_value=ev):
            result = cr.inspect(root, "a" * 64, "d", path, controls.save(path, review))
        assert not result["training_authorized"] and not result["bank_write"]
        assert len(result.get("review_candidates", [])) == int(mode == "valid"), (
            mode,
            result.get("reason"),
        )
        if mode == "valid":
            assert (
                result["invocation_status"] == "subject_not_yet_present"
                and result["relations"] == {}
            )
            assert result["replies"][0]["status"] == "unreviewed"
            assert result["replies"][1]["relations"][cid]["values"] == dict(
                before=0, keep=0, runner=1, adopted=1, returned=1
            )


def test_decision_census():
    def check(order):
        return revent.decision_order(
            [dict(request_id=str(i), decision_id=d) for i, d in enumerate(order)],
            {"d", "e"},
            {"d", "e"},
        )

    assert check("ddee") == ["d", "e"]
    for order in ["", "d", "ded", "def"]:
        with pytest.raises(ValueError):
            check(order)


def test_restoring_a_previous_pass_is_not_net_gain(tmp_path, monkeypatch):
    event = revent.read_event(*controls.fixture(tmp_path, monkeypatch, "model"))
    event["prior"] = ["prior_frame"]
    event["pairs"] = {"c": ("cart", "desk")}
    event["frames"]["prior_frame"] = event["frames"]["runner"]
    passed = controls.review_for(event, "model")["c"]["measurements"]["runner"][
        "report"
    ]
    stamp = cr._stamp(event, event["frames"]["prior_frame"], "c", event["pairs"]["c"])
    assert cr._prior_veto(event, "c", {stamp: passed}) == "restored_prior_success"
    failed = controls.review_for(event, "model")["c"]["measurements"]["before"][
        "report"
    ]
    assert cr._prior_veto(event, "c", {stamp: failed}) is None


def test_cross_decision_retention(tmp_path, monkeypatch):
    root, pin, did = controls.fixture(tmp_path, monkeypatch, "model")
    ev = revent.read_event(root, pin, did)
    ev["decision_order"] = [did, "next"]
    ev["frames"]["adopted"].update(observed_ns=1)
    other = deepcopy(ev)
    other["decision_id"] = "next"
    other["frames"]["before"] = dict(ev["frames"]["runner"], observed_ns=2)
    other["turns"] = [
        dict(call=dict(request_id="lost"), runner=ev["frames"]["before"]),
        dict(call=dict(request_id="restored"), runner=ev["frames"]["runner"]),
    ]
    monkeypatch.setattr(cr, "read_event", lambda *a: other)
    joint = cr.timeline(root, pin, ev)
    review = controls.review_for(joint, "model")["c"]
    measurements = review["measurements"]
    for key in joint["subsequent"]:
        measurements[key] = dict(
            measurements["before" if key.endswith("_lost") else "runner"], phase=key
        )
    assert cr._measure(joint, review, "c")["status"] == "not_retained"
    del measurements["next_next_lost"]
    with pytest.raises(KeyError):
        cr._measure(joint, review, "c")
    other["frames"]["before"]["observed_ns"] = 1
    with pytest.raises(ValueError, match="overlapping"):
        cr.timeline(root, pin, ev)


def test_same_id_substitution(tmp_path, monkeypatch):
    ev = revent.read_event(*controls.fixture(tmp_path, monkeypatch, "model"))
    ev["frames"]["returned"]["state"]["objects"]["cart"]["name"] = "substitute"
    ev["hashes"]["returned"] = idx._digest(ev["frames"]["returned"]["state"])
    with pytest.raises(ValueError, match="object drift"):
        cr._measure(ev, controls.review_for(ev, "model")["c"], "c")


def test_no_install_by_default(monkeypatch):
    monkeypatch.delenv("SCENEEXPERT_NATURAL_VISIT_ROOT", raising=False)
    agent = Obj()
    rb.install(agent)
    assert not vars(agent)


def test_geometry_rejections():
    pytest.importorskip("shapely")
    subject = Obj(
        compute_world_bounds=lambda: (
            np.array([-0.3, -0.3, 0]),
            np.array([0.3, 0.3, 1]),
        )
    )
    geometry = Obj(
        length=0.4,
        width=0.4,
        wall_thickness=0.05,
        room_local_footprint_vertices=[
            (-2, -2),
            (2, -2),
            (2, 0),
            (0, 0),
            (0, 2),
            (-2, 2),
        ],
    )
    target = Obj(
        object_id="s",
        relation_type="generic_near_relation",
        target_center_xy=(1.0, 1.0),
    )
    room = Obj(room_geometry=geometry, objects={"s": subject})
    assert rf._project(room, target) is None
    geometry.length = geometry.width = 4.0
    assert rf._project(room, target) is None
    R = np.eye(4)
    a = 0.001
    R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    assert not rf._translation_only(R, np.eye(4))


def test_native_four_walls(tmp_path):
    pytest.importorskip("pydrake")
    from hydra import initialize_config_dir, compose
    from tests.unit.test_furniture_relation_repair import (
        _scene,
        _object,
        ClearanceOpeningData,
        _attach_intent_contract,
        CriticConfig,
        compute_door_clearance_violations,
    )
    from scenesmith.scenebenchmark_critic.intent_schema import validate_intent_contract
    from scenesmith.scene_expert.natural_visit import official_rows, SOURCE

    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(
        version_base=None, config_dir=str(root / "configurations")
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    critic = CriticConfig(enabled=True, metrics=("functional_dependency",))
    txt = next(
        x["Description"] for x in official_rows(root / SOURCE) if x["ID"] == "434"
    )
    fail = unknown = 0
    for side in ("west", "east", "north", "south"):
        for size, yaw, offset, door_width in [
            ((0.4, 0.4, 0.55), 0.0, 0.0, 0.9),
            ((0.52, 0.38, 0.55), 27.0, 0.23, 1.05),
        ]:
            p = tmp_path / (side + str(yaw))
            p.mkdir()
            (p / "room.sdf").write_text("<sdf/>")
            a = _object("stool_0", "stool", (0.0, 0.0, 0.0), size, yaw_deg=yaw)
            a.bbox_min[2] = 0.0
            a.bbox_max[2] = 0.55
            (p / "dummy.obj").write_text("# synthetic, transform tests only")
            a.geometry_path = p / "dummy.obj"
            scene = _scene(p, a, text=txt)
            for wall in scene.room_geometry.walls:
                scene.objects[wall.object_id] = wall
            i = 0 if side in ("west", "east") else 1
            j = 1 - i
            sg = -1 if side in ("west", "south") else 1
            hw = np.array([2.5, 2.0])
            c = np.zeros(3)
            c[i] = sg * hw[i]
            c[j] = offset
            c[2] = 1.05
            lo = c.copy()
            hi = c.copy()
            lo[2] = 0.0
            hi[2] = 2.1
            lo[j] -= door_width * 0.5
            hi[j] += door_width * 0.5
            lo[i] = min(c[i], c[i] - sg * 0.9)
            hi[i] = max(c[i], c[i] - sg * 0.9)
            st = c[:2].copy()
            en = c[:2].copy()
            st[j] = -hw[j]
            en[j] = hw[j]
            scene.room_geometry.openings = [
                ClearanceOpeningData(
                    opening_id="door_0",
                    opening_type="door",
                    wall_direction=side,
                    center_world=c.tolist(),
                    width=door_width,
                    sill_height=0.0,
                    height=2.1,
                    clearance_bbox_min=lo.tolist(),
                    clearance_bbox_max=hi.tolist(),
                    wall_start=st.tolist(),
                    wall_end=en.tolist(),
                    position_along_wall=float(hw[j] + offset - door_width * 0.5),
                )
            ]
            _attach_intent_contract(
                scene,
                [
                    dict(
                        relation="near",
                        subjects=dict(category="stool", count=1),
                        targets=dict(category="door", count=1),
                        source="explicit_prompt",
                        evidence_span="a folding red stool stands near the door",
                    )
                ],
            )
            con = validate_intent_contract(scene.scenebenchmark_intent_contract)
            scene.metadata["scenebenchmark_intent_contract"] = (
                scene.scenebenchmark_intent_contract
            ) = con
            cid = con["constraints"][0]["constraint_id"]
            frame = dict(
                idx.snapshot(scene, p), room_id=scene.room_id, room_type=scene.room_type
            )
            ev = dict(
                event_id="0" * 64,
                room=p,
                frames=dict(before=frame),
                hashes=dict(before=cr._digest(frame["state"])),
            )
            pair = ("stool_0", "door_0")
            assert idx.candidates(
                {
                    "semantics": {"x": {"predicate": con["constraints"][0]}},
                    "constraints": {"x": "opening"},
                },
                frame["state"],
            )["x"] == [[pair[0]], [pair[1]]]
            before = cr.native_report(ev, "before")
            try:
                assert cr._verdict(before, cid, pair, "opening")[0] == 0
                fail += 1
            except ValueError as error:
                assert "conflicting or degraded" in str(error)
                unknown += 1
            originals = set(p.rglob("*"))
            result = asyncio.run(rf.propose(ev, cfg, critic))
            assert set(p.rglob("*")) == originals
            assert result["status"] == "tool_reproduced", (
                side,
                yaw,
                result.get("receipt"),
            )
            trial = rf.restore(ev)
            trial.restore_from_state_dict(result["trial"])
            assert not compute_door_clearance_violations(trial)
            moved = idx.snapshot(trial, p)
            ev["frames"]["runner"] = moved
            ev["hashes"]["runner"] = idx._digest(moved["state"])
            after = cr.native_report(ev, "runner")
            assert cr._verdict(after, cid, pair, "opening")[0] == 1
            assert cr._report_hash(before) != cr._report_hash(after)
            assert cr._report_hash(after) == cr._report_hash(
                cr.native_report(ev, "runner")
            )
            if side == "west" and yaw == 0.0:
                ev.update(
                    source="natural",
                    pairs={cid: pair},
                    spec=dict(constraints={cid: "opening"}, protections=["access"]),
                )
                # A consistent but swapped whole report must fail on the very first remeasurement.
                original = frame["state"]["room_geometry"]
                m = dict(
                    phase="before",
                    state_sha256=ev["hashes"]["before"],
                    report=after,
                    independent_label="pass",
                    opening=dict(
                        id=pair[1],
                        bound=True,
                        opening_sha256=idx._digest(original["openings"][0]),
                        geometry_sha256=frame["assets"][original["sdf_path"]],
                    ),
                )
                with pytest.raises(ValueError, match="before: report conflict"):
                    cr._measure(
                        ev,
                        dict(
                            event_id=ev["event_id"],
                            constraint_id=cid,
                            pair=pair,
                            keep_no_edit=True,
                            matched_budget=True,
                            keep_start=ev["hashes"]["before"],
                            measurements=dict(before=m),
                        ),
                        cid,
                    )
                for phase in ("adopted", "returned"):
                    ev["frames"][phase] = dict(moved, rollbacks=0)
                    ev["hashes"][phase] = ev["hashes"]["runner"]
                ev["edits"] = [
                    dict(
                        status="verified_edit",
                        action=dict(
                            name="move_furniture_tool",
                            arguments=result["private_arguments"],
                        ),
                        witness=dict(
                            object_id=pair[0],
                            before=rf._objects(scene)[pair[0]],
                            after=rf._objects(trial)[pair[0]],
                        ),
                    )
                ]
                labels = {}
                for phase in cr.PHASES:
                    start = phase in ("before", "keep")
                    labels[phase] = dict(
                        m,
                        phase=phase,
                        report=before if start else after,
                        independent_label="fail" if start else "pass",
                        protections={"access": "pass"},
                        state_sha256=ev["hashes"]["before" if start else phase],
                    )
                reports = {}
                credit = cr._measure(
                    ev,
                    dict(
                        event_id=ev["event_id"],
                        constraint_id=cid,
                        pair=pair,
                        keep_no_edit=True,
                        matched_budget=True,
                        keep_start=ev["hashes"]["before"],
                        measurements=labels,
                    ),
                    cid,
                    reports,
                )
                assert credit["status"] == "retained_tool_change" and len(reports) == 2
                _late_subject_controls(p, ev, labels, cid, pair)
                assert len(asyncio.run(rf.replay_move(ev, cfg))) == 64
                from tests.unit.test_repair_group import check_native_credit

                check_native_credit(ev, cfg, labels, cid, pair)
                pos = trial.objects["stool_0"].transform.translation()
                block = _object("obstacle", "table", tuple(pos), (0.35, 0.35, 0.45))
                trial.objects[block.object_id] = block
                origin = rf._objects(trial)
                origin[pair[0]] = rf._objects(scene)[pair[0]]
                assert not rf._clear(trial, origin)
    assert (fail, unknown) == (2, 6)
