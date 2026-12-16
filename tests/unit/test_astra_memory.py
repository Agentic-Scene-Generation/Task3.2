"""Offline directional contract and group-credit regressions, no model/scene."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import csv

import pytest
from scenesmith.scene_expert.astra import bank, oriented as o
from scenesmith.scene_expert.astra.responses_wire import digest, Ledger
from scenesmith.scene_expert.slow_memory import repair_index

CSV = Path(__file__).resolve().parents[2] / "scripts/assets/annotations.csv"


def target(i="467"):
    args = (
        ("laundry cart", "dryer", "dryer")
        if i == "467"
        else ("stool", "workbench", "bench")
    )
    spec, origin = o.source(CSV, i, *args)
    with CSV.open(encoding="utf-8-sig") as f:
        prompt = next(row["Description"] for row in csv.DictReader(f) if row["ID"] == i)
    rule = spec["semantics"]["primary"]
    row = dict(**rule["predicate"], constraint_id="cx", evidence_span=rule["spans"][0])
    return (
        spec,
        origin,
        prompt,
        dict(constraints=[row], prompt_sha256=rule["grounding"]["normalized_sha256"]),
    )


@pytest.mark.parametrize(
    "case,span,count,pin",
    [
        (
            "461",
            "prompt:3",
            10,
            "386f12dafc0425f2c5ea5af02b4157c41a028879aa6bdf58825f2155aa53ded4",
        ),
        (
            "467",
            "prompt:2",
            8,
            "b61fbfb014f268f57f82e439808511dea1cc4c117e087a40762599ff9ad0c820",
        ),
    ],
)
def test_source(case, span, count, pin):
    spec, origin, prompt, contract = target(case)
    assert origin["row_sha256"] == pin and origin["counts"]["ObjCount"] == count
    assert spec["semantics"]["primary"]["grounding"]["source_id"] == span
    with pytest.raises(ValueError):
        repair_index.validate_semantics(spec, prompt)
    assert o.bind(spec, prompt, contract) == "cx"
    for bad in (
        [],
        contract["constraints"] * 2,
        [dict(contract["constraints"][0], relation="near")],
    ):
        with pytest.raises(ValueError):
            o.bind(spec, prompt, dict(contract, constraints=bad))
    with pytest.raises(ValueError):
        o.register(prompt, *reversed(o.endpoints(spec)), spec["anchor_phrase"])


def furniture(name, pos):
    return dict(object_type="furniture", name=name, center_xy=pos)


@pytest.mark.parametrize(
    "name,hit",
    [
        ("laundry cart", True),
        ("Red laundry_cart large", True),
        ("cart", False),
        ("laundry cartridge", False),
        ("laundry dirty cart", False),
    ],
)
def test_candidates(name, hit):
    spec = target()[0]
    obj = furniture(name, [0, 0])
    assert bool(o.candidates(spec, {"objects": {"s": obj}})["primary"][0]) == hit
    obj["verified_category"] = "shelf"
    assert not o.candidates(spec, {"objects": {"s": obj}})["primary"][0]


def test_geometry():
    assert (
        o.relative([2, 3], [1, 1], [1, 0])
        == o.relative([7, 12], [9, 11], [0, 1])
        == (1, 2)
    )
    assert o.relative([2, 3], [1, 1], [-1, 0]) == (-1, -2)
    with pytest.raises(ValueError):
        o.relative([1, 2], [0, 0], [])


def raw_item(oid, name, x, y):
    return dict(
        object_type="furniture",
        object_id=oid,
        name=name,
        description=name,
        metadata={"semantic_name": name},
        support_surfaces=[],
        geometry_path=oid + ".obj",
        sdf_path=None,
        image_path=None,
        immutable=False,
        bbox_min=[-0.3] * 3,
        bbox_max=[0.3] * 3,
        scale_factor=1.0,
        transform=dict(translation=[x, y, 0.3], rotation_wxyz=[1.0, 0.0, 0.0, 0.0]),
    )


def sample(
    tmp_path,
    first=False,
    start_y=-1.0,
    *,
    arm="X",
    restored=False,
    reverse=False,
    swap=False,
    overlap=False,
    rollback=False,
    controller=False,
):
    """Exercise the native adapter, production capture and reader with a temporary room."""
    pytest.importorskip("pydrake")
    import json, tempfile
    from scenesmith.scene_expert.astra import audit, capture
    from tests.unit.test_astra_provider import limits, Runtime

    spec, _, prompt, contract = target()
    root = Path(tempfile.mkdtemp(dir=tmp_path))
    room = root / "scene" / "one" / "room_r"
    room.mkdir(parents=True)
    for key in ("a", "s", "other"):
        (room / (key + ".obj")).write_bytes(key.encode())
    house = room.parent / "combined_house" / "house_state.json"
    house.parent.mkdir()
    ledger = Ledger(root / "wire.db", limits())
    rt = Runtime(ledger, "synthetic", "X")
    rt.scope = dict(dir=str(root))

    def log(kind, **data):
        with ledger.transaction() as db:
            ledger.log(db, kind, **data)

    objects = {"a": raw_item("a", "dryer", 0.0, 0.0)}
    state = dict(objects=objects, room_geometry=None)
    scene = SimpleNamespace(room_id="r", scene_dir=room, to_state_dict=lambda: state)
    if restored:
        objects["s"] = raw_item("s", "laundry_cart", 0.0, 0.7)
    capture.witness(rt, "prefix", scene, contract=contract)
    if not first:
        objects["s"] = raw_item("s", "laundry_cart", -1.0, start_y)
    log(
        "sent",
        seq=1,
        stage="furniture",
        role="designer",
        run="synthetic",
        arm=arm,
        decision="d",
        wire_sha=digest("wire"),
    )
    log("settled", seq=1, response="r", response_sha=digest("reply"), calls=["x", "y"])
    log("sdk", seq=1, response="r")
    for cid in ("x", "y"):
        name = "place" if first and cid == "x" else "move"
        args = dict(axis=cid, value=0.0 if cid == "x" else 0.7)
        log("executing", seq=1, call_id=cid, name=name, arguments_sha=digest(args))
        capture.witness(
            rt, "before", scene, seq=1, call_id=cid, name=name, proposal=args
        )
        if cid == "x":
            objects["s"] = raw_item("s", "laundry_cart", 0.0, start_y)
        elif not controller:
            objects["s"]["transform"]["translation"][1] = 0.7
        if overlap and cid == "x":
            log("executing", seq=2, call_id="concurrent")
        capture.witness(
            rt, "runner", scene, seq=1, call_id=cid, feedback_sha=digest(["moved", cid])
        )
        log("executed", seq=1, call_id=cid, result=digest(["moved", cid]))
    if rollback:
        capture.witness(rt, "rollback", scene)
    if controller:
        objects["s"]["transform"]["translation"][1] = 0.7
    capture.witness(rt, "adopted", scene)
    if swap:
        objects["s"]["geometry_path"] = "other.obj"
    capture.witness(rt, "returned", scene)
    capture.witness(rt, "furniture", scene)
    if reverse:
        objects["s"]["transform"]["translation"] = [-1.0, -1.0, 0.3]
    house.write_text(json.dumps(dict(rooms={"r": state})))
    from scenesmith.scene_expert.astra.responses_wire import sha

    log("house", path=str(house), sha256=sha(house.read_bytes()))
    observed = audit.collect(root, 1, "synthetic", arm)
    frames = observed["frames"]
    for f in frames:
        f.update(
            protected=dict.fromkeys(o.PROTECTIONS, True),
            front=[0, 1],
            front_visible=True,
        )
    return dict(
        **observed,
        archive=str(root),
        spec=spec,
        prompt=prompt,
        complete=True,
        scene_passed=False,
        prior_complete=True,
        guards=sorted(o.PROTECTIONS),
        review=dict(adopted=True, final=not reverse, damage=False),
        actor="designer",
        action_replay=digest(
            [observed["calls"], frames[1]["state"], frames[3]["state"]]
        ),
        proposal_matches_execution=True,
        task="synthetic-task",
        run="synthetic",
        event_id="e",
        family="first",
        geometry="origin",
        split="TRAIN",
        arm=arm,
        purpose="fast_only",
        frozen_bank=bank.EMPTY,
        condition="support_pending" if first else "misaligned_front",
        observed_order=["anchor", "subject", "dependent"],
    )


def independent_fixture(e):
    """Controlled second implementation. Apply instructions from the pre-state only."""
    frames = e["frames"]
    pre = next(f for f in frames if f["phase"] == "before")
    state = deepcopy(pre["state"])
    steps = []
    for c in e["calls"]:
        cid = c["call_id"]
        if c["name"] == "place":
            state["objects"]["s"] = raw_item("s", "laundry_cart", 0.0, -1.0)
        state["objects"]["s"]["transform"]["translation"][
            "xy".index(c["args"]["axis"])
        ] = c["args"]["value"]
        steps.append([cid, digest(state), digest(["moved", cid])])
    return dict(
        producer="A",
        run=e["run"],
        ledger=e["ledger"],
        checker=e["checker"],
        group=deepcopy(e["group"]),
        pre=digest(pre["state"]),
        steps=steps,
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
            for f in frames
        ],
        house=frames[-1]["pin"],
    )


def test_credit(tmp_path):
    assert o.assess(sample(tmp_path, True))["credit"] == "first_placement"
    e = sample(tmp_path)
    assert o.assess(e)["credit"] == "net_repair"
    assert o.assess(dict(e, controller=True))["credit"] == "non_model"
    assert o.assess(dict(e, rollback=True))["credit"] == "non_model"
    assert o.assess(dict(e, complete=False)) == dict(credit="unknown", Y=0)
    e = sample(tmp_path, restored=True)
    assert o.assess(e)["credit"] == "restored"
    e["frames"][0]["front_visible"] = False
    assert o.assess(e)["credit"] == "unknown"


@pytest.mark.parametrize(
    "fault", ["rollback", "swap", "reverse", "controller", "restored"]
)
def test_native_non_publication(tmp_path, fault):
    e = sample(tmp_path, **{fault: True})
    assert (
        o.assess(e)["credit"]
        == dict(
            rollback="non_model",
            swap="unknown",
            reverse="lost",
            controller="non_model",
            restored="restored",
        )[fault]
    )
    assert put(tmp_path, e) == ("NOOP", bank.EMPTY)


@pytest.mark.parametrize(
    "fault",
    [
        "stale_pose",
        "stale_path",
        "new_bytes",
        "missing",
        "order",
        "old_checker",
        "absent_A",
        "feedback",
        "replayed_pose",
        "stale_guard",
        "wrong_frame",
    ],
)
def test_reject_stale_evidence(tmp_path, fault):
    e = sample(tmp_path)
    f = e["frames"][-1]
    if fault == "stale_pose":
        f["state"]["objects"]["s"]["transform"]["translation"][:2] = [-1.0, -1.0]
    if fault == "stale_path":
        for frame in e["frames"][5:]:
            frame["state"]["objects"]["s"]["geometry_path"] = "unverified.obj"
    if fault == "new_bytes":
        (Path(e["archive"]) / "scene/one/room_r/s.obj").write_bytes(b"replaced")
    if fault == "wrong_frame":
        f["report"] = deepcopy(e["frames"][3]["report"])
    if fault == "missing":
        del e["frames"][2]
    if fault == "order":
        e["calls"].reverse()
    if fault == "old_checker":
        e["checker"] = "old"
    e["action_replay"] = digest(
        [
            e["calls"],
            e["frames"][1]["state"],
            next(x["state"] for x in e["frames"] if x["phase"] == "runner"),
        ]
    )
    r = review(e)
    if fault == "absent_A":
        del r["replay"]
    if fault == "feedback":
        r["replay"]["steps"][-1][2] = digest("different")
    if fault == "replayed_pose":
        r["replay"]["steps"][-1][1] = digest("different")
    if fault == "stale_guard":
        r["replay"]["observations"][-1] = digest("stale")
    assert bank.publish(tmp_path, bank.EMPTY, e, r, approved_review_sha=digest(r)) == (
        "NOOP",
        bank.EMPTY,
    )


def test_overlapping_calls(tmp_path):
    with pytest.raises(ValueError, match="overlapping"):
        sample(tmp_path, overlap=True)


@pytest.mark.parametrize(
    "kind",
    [
        "replace",
        "duplicate",
        "axis",
        "flip",
        "native",
        "missing",
        "wrong_pair",
        "orphan",
        "controller",
        "loss",
        "damage",
    ],
)
def test_no_credit(kind, tmp_path):
    e = sample(tmp_path)
    f = e["frames"][-1]
    objects = f["state"]["objects"]
    r = f["report"]["results"][0]
    if kind == "replace":
        objects["new"] = objects.pop("s")
    if kind == "duplicate":
        objects["new"] = objects["s"]
    if kind == "axis":
        f["front_visible"] = False
    if kind == "flip":
        f["front"] = [-1, 0]
    if kind == "native":
        f["report"]["results"].append(dict(r, label="fail"))
    if kind == "missing":
        f["protected"].pop("support")
    if kind == "wrong_pair":
        r["primary_object"] = "a"
    if kind == "orphan":
        e["calls"][0]["returned"] = False
    if kind == "controller":
        e["frames"][3]["report"]["results"][0]["label"] = "fail"
    if kind == "loss":
        r["label"] = "fail"
        e["review"]["final"] = False
    if kind == "damage":
        f["protected"]["support"] = False
        e["review"]["damage"] = True
    assert o.assess(e)["credit"] in ("unknown", "non_model", "lost", "damage")


def review(e):
    result = o.assess(e)
    return dict(
        replay=independent_fixture(e),
        scope="fast_only",
        parent=e["frozen_bank"],
        event_sha=digest(e),
        readings=[dict(reviewer=k, blind=True, states=e["review"]) for k in "ab"],
        credit=result["credit"],
        step_sha=digest(bank.procedure(e, result)),
        novel_over_program=True,
        evidence_confirmed=True,
    )


def put(root, e):
    r = review(e)
    return bank.publish(root, e["frozen_bank"], e, r, approved_review_sha=digest(r))


@pytest.fixture
def simulated_move(monkeypatch):
    # Storage-only fixture, separate from test_serial_cold's actual native proof.
    from scenesmith.scene_expert.astra import audit

    monkeypatch.setattr(
        audit,
        "_matched_replay",
        lambda e, r: all(c["name"] == "move" for c in e["calls"]),
    )


def test_publish_reload(tmp_path, simulated_move):
    e = sample(tmp_path)
    assert put(tmp_path, dict(e, rollback=True)) == ("NOOP", bank.EMPTY)
    status, v = put(tmp_path, e)
    assert status == "published" and v != bank.EMPTY
    assert put(tmp_path, e) == ("NOOP", v)
    assert not bank.load(tmp_path)[1][0]["record"]["source_scene_passed"]
    with pytest.raises(ValueError):
        put(tmp_path, dict(e, arm="P"))
    assert put(tmp_path, dict(sample(tmp_path, True), event_id="different")) == (
        "NOOP",
        v,
    )
    m = dict(
        sample(tmp_path, start_y=1.5, arm="M"),
        event_id="second",
        arm="M",
        frozen_bank=v,
        family="next",
        geometry="different",
        task="next-task",
    )
    _, v2 = put(tmp_path, m)
    assert (
        v2 != v
        and len(bank.load(tmp_path, v)[1]) == 1
        and len(bank.load(tmp_path)[1]) == 2
    )
    receiver = dict(
        task="other",
        family="other",
        geometry="other",
        split="TRAIN",
        **allocation(
            [
                dict(
                    anchor_front_visible=True,
                    subject_visible=True,
                    misaligned_front=True,
                    front_gap=-1.0,
                    min_gap=0.2,
                    max_gap=0.8,
                    lateral_offset=1.0,
                    repaired=False,
                )
            ]
        ),
    )
    for a in "HPM":
        text, _ = bank.select(tmp_path, v, a, receiver)
        assert "synthetic" not in text and "dryer" not in text
        assert bool(text) == (a != "H")
    assert bank.select(tmp_path, v, "M", receiver)[0] != bank.PROGRAM
    for observations in [
        [],
        [
            dict(
                anchor_front_visible=True,
                subject_visible=False,
                misaligned_front=True,
                repaired=False,
            )
        ],
        receiver["observations"] * 2,
    ]:
        missed = dict(
            receiver, **allocation(observations), conditions=["misaligned_front"]
        )
        assert (
            bank.select(tmp_path, v, "M", missed)[0]
            == bank.select(tmp_path, v, "P", missed)[0]
            == ""
        )
    with pytest.raises(ValueError):
        bank.select(tmp_path, v, "M", dict(receiver, family="first"))
    (tmp_path / v / "complete").write_text("bad")
    with pytest.raises(ValueError):
        bank.load(tmp_path)


def allocation(observations):
    plan = bank.design(
        "misaligned_front", "MPH", 350, binding="Subject laundry_cart, anchor dryer. "
    )
    points = {
        k: dict(
            dict.fromkeys(bank.FIELDS, "shared"),
            visible_history=[{"public_observation": v} for v in observations],
            directory=k,
            session=k,
            arm=k,
            consumer="before_designer_repair",
            exposures=[],
            tools=[{"name": "move", "parameters": {"x": 0, "y": 1}}],
        )
        for k in "HPM"
    }
    return dict(
        plan=plan, plan_pin=digest(plan), points=points, observations=observations
    )


def test_order_and_trigger():
    obs = [
        dict(
            anchor_front_visible=True,
            subject_visible=True,
            misaligned_front=True,
            repaired=False,
        )
    ]
    data = allocation(obs)

    def run():
        return bank.trigger(
            data["plan"], data["plan_pin"], data["points"], data["observations"]
        )

    assert run()["reached"]
    data["points"]["M"]["tools"][0]["parameters"] = {"y": 1, "x": 0}
    with pytest.raises(ValueError):
        run()
    data = allocation(obs)
    data["plan"]["order"] = "PHM"
    with pytest.raises(ValueError):
        run()
    data = allocation(obs)
    data["observations"] = []
    with pytest.raises(ValueError):
        run()


def test_prefix_and_denominator():
    def arm(k):
        point = dict.fromkeys(bank.FIELDS, "shared")
        point.update(
            visible_history=[],
            directory=k,
            session=k,
            arm=k,
            consumer="before_global_planner",
            exposures=[],
        )
        return dict(
            prefix=point,
            complete=k != "M",
            adopted=True,
            final=True,
            damage=False,
            replies=[[dict(name="move", call_id=k, arguments={"x": 1})]],
        )

    arms = {k: arm(k) for k in "HPM"}
    assert bank.comparison(arms)["primary"] == -1
    assert bank.comparison(arms)["first_difference"] == {"P": None, "H": None}
    arms["P"]["replies"][0][0]["arguments"] = '{"x":2}'
    assert bank.comparison(arms)["first_difference"] == {"P": 0, "H": None}
    arms["M"]["replies"] = []
    arms["M"]["final"] = None
    result = bank.comparison(arms)
    assert (
        result["program"] == 0
        and result["unknown"] == ["M"]
        and result["first_difference"]["P"] is None
    )
    arms["H"]["prefix"]["exposures"] = ["summary"]
    with pytest.raises(ValueError):
        bank.comparison(arms)
    arms["H"] = arm("H")
    arms["P"]["prefix"]["rng"] = "changed"
    with pytest.raises(ValueError):
        bank.comparison(arms)


def test_from_pack_to_real_injection(tmp_path):
    from scenesmith.scene_expert.schemas import StageBrief, StageRelationContext
    from scenesmith.scene_expert.global_planner import _format_memory_for_prompt
    from scenesmith.scene_expert.memory.injection import build_memory_injection_bundle
    from scenesmith.scene_expert.astra.provider import Runtime

    spec, _, prompt, contract = target()
    limits = dict.fromkeys(
        "requests input output cost seconds per_input per_output input_price output_price cached_price extras".split(),
        10,
    )
    rt = Runtime(
        Ledger(tmp_path / "x.db", limits), "mock", "M", slot="Observe the anchor first."
    )
    rt.scope = dict(spec=spec, rejections=[])
    pack = bank.planner_pack(rt, "furniture", prompt, contract, {"objects": []})
    assert rt.slot in _format_memory_for_prompt(pack)
    with pytest.raises(ValueError):
        bank.planner_pack(rt, "furniture", prompt, contract, {})
    chosen = pack.selections[0]
    ctx = StageRelationContext(
        stage="furniture", hard_constraints=contract["constraints"]
    )
    brief = StageBrief(stage="furniture", stage_objective="Place requested objects.")

    def inject():
        return build_memory_injection_bundle(
            stage="furniture", stage_brief=brief, memory_pack=pack, relation_context=ctx
        )

    assert not inject().accepted_items
    from scenesmith.scene_expert.schemas import MemoryAdaptation

    brief.memory_adaptations = [
        MemoryAdaptation(
            memory_type="skill",
            memory_id=chosen.memory_id,
            source_content_hash=chosen.content_hash,
            decision="accepted",
            bindings=[dict(source_role=k, current_role=k) for k in o.endpoints(spec)],
            actions=["Observe the dryer front before positioning the laundry cart."],
            checks=["Keep the door accessible."],
        )
    ]
    result = inject()
    assert len(result.accepted_items) == 1, result.adaptation_decisions
    bank.accepted(rt, result)
    assert "Keep the door accessible." in rt.delivery


def test_joint_program_needs_an_independent_pin(tmp_path, simulated_move):
    from scenesmith.scene_expert.astra.fixture import fixture
    from scenesmith.scene_expert.astra.joint import skill_from_version

    _, version = put(tmp_path, sample(tmp_path))
    _, _, grant = fixture()
    with pytest.raises(ValueError):
        skill_from_version(tmp_path, version, grant)
    grant.purpose = "joint_inference"
    grant.allowed["joint_inference"] = True
    grant.bank_parent = bank.EMPTY
    grant.bank_version = version
    data = skill_from_version(tmp_path, version, grant)
    assert data["steps"] == ["advance_recenter"]
    assert data["role_selectors"] == ["subject", "anchor"]


@pytest.mark.parametrize("case", ["461", "467"])
def test_real_native_critic_on_synthetic_geometry(case):
    pytest.importorskip("shapely")
    from scenesmith.scenebenchmark_critic.metrics.functional_dependency.extensions.intent_contract import (
        evaluate_intent_contract_extensions,
    )

    spec, _, prompt, contract = target(case)
    subject, anchor = o.endpoints(spec)

    def record(oid, name, x, y, yaw):
        return dict(
            id=oid,
            category=name,
            category_norm=name,
            name=name,
            yaw_deg=yaw,
            bbox_world=dict(
                center=[x, y, 0.3],
                size=[0.6, 0.6, 0.6],
                min=[x - 0.3, y - 0.3, 0.0],
                max=[x + 0.3, y + 0.3, 0.6],
            ),
        )

    def run(x, y, dx, dy, yaw):
        pack = dict(
            stage="furniture",
            intent_contract=contract,
            scene_geometry=dict(
                objects=[
                    record("a", anchor, x, y, yaw),
                    record("s", subject, x + dx, y + dy, yaw + 180.0),
                ]
            ),
        )
        return dict(case_pack=pack, results=evaluate_intent_contract_extensions(pack))

    for report, front in [
        (run(0, 0, 0, 0.7, 0.0), [0, 1]),
        (run(3, 4, -0.7, 0, 90.0), [-1, 0]),
    ]:
        assert report["results"][0]["label"] == "pass"
        relation = o.native(report, spec, prompt, ("s", "a"), front)
        assert relation["verification_status"] == "verified_pass"
        with pytest.raises(ValueError):
            o.native(report, spec, prompt, ("s", "a"), [-v for v in front])
    assert run(0, 0, 0, 0.1, 0.0)["results"][0]["label"] != "pass"
    assert run(0, 0, 0, 0.7, 180.0)["results"][0]["label"] != "pass"


def compiled(case, explicit=True):
    """Use the production catalog and compiler, replacing only the remote completion."""
    import json
    from scenesmith.scenebenchmark_critic.intent_compiler import (
        IntentCompiler,
        _grounding_catalog,
    )
    from scenesmith.scenebenchmark_critic.intent_schema import (
        INTENT_COMPILER_SEMANTIC_IR_VERSION,
    )

    spec, _, prompt, _ = target(case)
    subject, anchor = o.endpoints(spec)
    task = dict(required_large_objects=[subject.replace("_", " "), anchor])
    catalog, _ = _grounding_catalog(prompt, task)
    sid = spec["semantics"]["primary"]["grounding"]["source_id"]
    args = dict(
        kind="relation",
        subject_ref="inventory:" + subject,
        target_ref="inventory:" + anchor,
        relation="in_front_of",
    )
    if explicit:
        args.update(
            subject_count=1,
            subject_quantifier="exactly",
            target_count=1,
            target_quantifier="exactly",
        )
    rows = [
        dict(
            requirement_id=f"r{n}",
            grounding=k,
            **{
                "target_ref": None,
                **(
                    args
                    if k == sid
                    else dict(
                        kind="unsupported", reason="Outside selected relation test"
                    )
                ),
            },
        )
        for n, k in enumerate(catalog)
    ]
    content = json.dumps(
        dict(schema_version=INTENT_COMPILER_SEMANTIC_IR_VERSION, requirements=rows)
    )
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content), finish_reason="stop"
            )
        ],
        usage=SimpleNamespace(prompt_tokens=64, completion_tokens=32, total_tokens=96),
    )
    compiler = object.__new__(IntentCompiler)
    compiler._model = "test-model"
    compiler._max_tokens = 256
    compiler._temperature = 0.0
    compiler.last_trace = {}
    compiler._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: reply))
    )
    return spec, prompt, compiler.compile(prompt, task_spec=task)


@pytest.mark.parametrize("case", ["461", "467"])
def test_compiled_binding_and_abstention(tmp_path, case):
    from tests.unit.test_astra_provider import limits, Runtime

    spec, prompt, co = compiled(case)
    (row,) = [r for r in co["constraints"] if r["relation"] == "in_front_of"]
    assert o.bind(spec, prompt, co) == row["constraint_id"]
    assert len(row["subjects"]) == len(row["targets"]) == 10
    altered = deepcopy(row)
    altered["subjects"]["role"] = "unexpected"
    default = compiled(case, False)[2]
    assert any(
        c["subjects"]["quantifier"] == "all"
        for c in default["constraints"]
        if c["relation"] == "in_front_of"
    )
    for n, bad in enumerate(
        [
            default,
            dict(co, constraints=[]),
            dict(co, constraints=[row, row]),
            dict(co, constraints=[altered]),
            dict(co, prompt_sha256="wrong"),
        ]
    ):
        rt = Runtime(Ledger(tmp_path / f"{n}.db", limits()), "fixture", "X")
        rt.scope = dict(spec=spec, rejections=[])
        with pytest.raises(ValueError):
            bank.planner_pack(rt, "furniture", prompt, bad, {})
        with rt.ledger.transaction() as db:
            assert rt.ledger.records(db)[-1]["kind"] == "binding_unknown"


@pytest.mark.parametrize(
    "case,inventory",
    [
        ("461", ["workbench", "tool_chest", "shelf", "stool"]),
        ("467", ["washing_machine", "dryer", "laundry_cart", "ironing_board"]),
    ],
)
def test_public_observation_cold_bind(tmp_path, case, inventory):
    from tests.unit.test_astra_provider import limits, Runtime

    spec, _, prompt, _ = target(case)
    task = SimpleNamespace(compiler_status="ok", required_large_objects=inventory)
    observed = o.observation_contract(prompt, task, {})
    assert o.bind(spec, prompt, observed).startswith("public_front_")
    rt = Runtime(Ledger(tmp_path / "cold.db", limits()), "cold", "X")
    rt.scope = dict(spec=spec, rejections=[])
    pack = bank.planner_pack(rt, "furniture", prompt, observed, {})
    assert not pack.selections and not pack.skill_texts
    with rt.ledger.transaction() as db:
        assert rt.ledger.records(db)[-1]["kind"] == "retrieval"


def test_public_observation_never_fills_disputed_roles():
    spec, _, prompt, _ = target("461")
    task = SimpleNamespace(compiler_status="ok", required_large_objects=["stool", "workbench"])
    present = {"constraints": []}
    assert o.observation_contract(prompt, task, present) is present
    for bad in (
        prompt.replace("placed", "not placed"),
        prompt.replace("a wooden stool", "two wooden stools"),
        prompt.replace("the bench.", "a bench."),
        prompt + " A stool stands beside the workbench.",
        prompt + " A lamp stands in front of the shelf.",
    ):
        assert not o.observation_contract(bad, task, {})
    for extra in ("bench", "workbench", "stool"):
        task.required_large_objects = ["stool", "workbench", extra]
        assert not o.observation_contract(prompt, task, {})
    task.required_large_objects = ["stool", "workbench"]
    task.compiler_status = "degraded"
    assert not o.observation_contract(prompt, task, {})
    task.compiler_status = "ok"
    with pytest.raises(ValueError):
        o.bind(spec, prompt, o.observation_contract("A stool is placed in front of a workbench.", task, {}))


def test_handoff_through_native_group_replay(tmp_path):
    """Execute two native moves on an isolated fixture and let A restore and repeat them."""
    pytest.importorskip("pydrake")
    import asyncio, json, httpx
    from hydra import compose, initialize_config_dir
    from tests.unit.test_furniture_relation_repair import _object, _scene
    from tests.unit.test_astra_provider import limits, Runtime
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.scene_expert.slow_memory import repair_group
    from scenesmith.scene_expert.astra import audit, capture

    with initialize_config_dir(
        version_base=None, config_dir=str(CSV.parents[2] / "configurations")
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    room = tmp_path / "scene" / "one" / "room_test_room"
    room.mkdir(parents=True)
    (room / "room.sdf").write_text("<sdf/>")
    items = []
    for oid, name, pos in [
        ("a", "dryer", (0.0, 0.0, 0.0)),
        ("s", "laundry_cart", (-1.0, -1.0, 0.0)),
    ]:
        obj = _object(oid, name, pos, (0.6, 0.6, 0.6))
        # Synthetic IDs alone cannot supply native semantic inventory.
        obj.metadata["semantic_name"] = name
        obj.bbox_min[2] = 0.0
        obj.bbox_max[2] = 0.6
        obj.geometry_path = room / f"{oid}.obj"
        obj.geometry_path.write_text(f"# fixture {oid}")
        items.append(obj)
    spec, _, prompt, contract = target()
    scene = _scene(room, *items, text=prompt)
    for wall in scene.room_geometry.walls:
        scene.objects[wall.object_id] = wall
    ledger = Ledger(tmp_path / "wire.db", limits())
    rt = Runtime(ledger, "native", "X")
    rt.scope = dict(dir=str(tmp_path))
    capture.witness(rt, "prefix", scene, contract=contract)
    with ledger.transaction() as db:
        ledger.log(
            db,
            "sent",
            seq=1,
            stage="furniture",
            role="designer",
            run="native",
            arm="X",
            decision="did",
            wire_sha=digest("synthetic"),
        )
        ledger.log(
            db,
            "settled",
            seq=1,
            response="r",
            response_sha=digest("reply"),
            calls=["x", "y"],
        )
        ledger.log(db, "sdk", seq=1, response="r")
    tool = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[
        repair_group.MOVE
    ]
    agent = SimpleNamespace(tools=[tool], clone=SimpleNamespace)

    async def exercise():
        with rt.bind("fake", httpx.MockTransport(lambda _: pytest.fail("no network"))):
            wrapped = rt.wrap_tools(agent, scene).tools[0]
            for cid, y in [("x", -1.0), ("y", 0.7)]:
                args = dict(object_id="s", x=0.0, y=y, yaw=0.0)
                rt.calls[cid] = (1, repair_group.MOVE, digest(args))
                result = await wrapped.on_invoke_tool(
                    SimpleNamespace(context=None, tool_call_id=cid), json.dumps(args)
                )
                assert json.loads(result)["success"]
            for label in ("adopted", "returned", "furniture"):
                capture.witness(rt, label, scene)
            house = room.parent / "combined_house" / "house_state.json"
            house.parent.mkdir()
            house.write_text(
                json.dumps(dict(rooms={scene.room_id: scene.to_state_dict()}))
            )
            capture.delivery(house)
            await rt.aio.close()

    asyncio.run(exercise())
    e = dict(
        audit.collect(tmp_path, 1, "native", "X"),
        archive=str(tmp_path),
        run="native",
        arm="X",
    )
    sample_a = audit.handoff(e)
    proof = asyncio.run(
        repair_group.replay_reply_group(
            sample_a,
            sample_a["calls"][0]["actions"],
            sample_a["edits"],
            furniture_cfg=cfg,
        )
    )
    assert audit._matched_replay(e, proof)
    assert not audit._matched_replay(e, {})
    for frame in e["frames"]:
        frame.update(
            protected=dict.fromkeys(o.PROTECTIONS, True),
            front=[0, 1],
            front_visible=True,
        )
    e.update(
        spec=spec,
        prompt=prompt,
        complete=True,
        prior_complete=True,
        scene_passed=False,
        guards=sorted(o.PROTECTIONS),
        review=dict(adopted=True, final=True, damage=False),
        actor="designer",
        task="fixture",
        event_id="native",
        family="fixture",
        geometry="one",
        split="TRAIN",
        purpose="fast_only",
        frozen_bank=bank.EMPTY,
        condition="misaligned_front",
        proposal_matches_execution=True,
        action_replay=digest(
            [
                e["calls"],
                sample_a["frames"]["before"]["state"],
                sample_a["frames"]["runner"]["state"],
            ]
        ),
    )
    assert o._assess(e)["credit"] == "net_repair"
    reading = o.assess(e)
    # Test pins only. The A module supplies the actual native replay result.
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
    proof["steps"].reverse()
    r["replay"]["native_replay"] = proof
    assert not audit._matched_replay(e, proof)
    assert publish() == "NOOP"
    proof["steps"].reverse()
    assert publish() == "published"
