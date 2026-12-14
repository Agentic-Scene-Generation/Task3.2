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


def sample(first=False):
    spec, _, prompt, contract = target()
    frames = []
    for n, phase in enumerate(
        ("before", "runner", "adopted", "returned", "furniture", "final")
    ):
        objects = {"a": furniture("dryer", [0, 0])}
        if n or not first:
            objects["s"] = furniture("laundry_cart", [2, 0] if n else [-1, 1])
        row = dict(
            check_id="native",
            scoring_tier="core",
            metric="functional_dependency",
            contract_state="evaluated",
            evaluation_source="scenesmith_intent_contract",
            relation_type="front_axis_alignment",
            label="pass" if n else "fail",
            primary_object="s",
            related_objects=["a"],
            evidence={"intent_constraint": contract["constraints"][0]},
            diagnostics=dict(target_id="a", target_front_xy=[1, 0]),
        )
        report = dict(case_pack=dict(intent_contract=contract), results=[row])
        frames.append(
            dict(
                phase=phase,
                front=[1, 0],
                front_visible=True,
                report=report,
                protected=dict.fromkeys(o.PROTECTIONS, True),
                state={"objects": objects},
            )
        )
    calls = [
        dict(
            call_id="c",
            returned=True,
            name="place" if first else "move",
            args={"x": 2, "y": 0},
        )
    ]
    return dict(
        spec=spec,
        prompt=prompt,
        frames=frames,
        complete=True,
        scene_passed=False,
        prior_complete=True,
        guards=sorted(o.PROTECTIONS),
        review=dict(adopted=True, final=True, damage=False),
        calls=calls,
        rollback=False,
        controller=False,
        actor="designer",
        action_replay=digest([calls, frames[0]["state"], frames[1]["state"]]),
        proposal_matches_execution=True,
        task="synthetic-task",
        run="synthetic",
        event_id="e",
        family="first",
        geometry="origin",
        split="TRAIN",
        arm="X",
        purpose="fast_only",
        frozen_bank=bank.EMPTY,
        condition="support_pending" if first else "misaligned_front",
        observed_order=["anchor", "subject", "dependent"],
    )


def test_credit():
    assert o.assess(sample(True))["credit"] == "first_placement"
    e = sample()
    assert o.assess(e)["credit"] == "net_repair"
    assert o.assess(dict(e, controller=True))["credit"] == "non_model"
    assert o.assess(dict(e, rollback=True))["credit"] == "non_model"
    assert o.assess(dict(e, complete=False)) == dict(credit="unknown", Y=0)
    e["frames"].insert(0, dict(deepcopy(e["frames"][2]), phase="prior"))
    assert o.assess(e)["credit"] == "restored"
    e["frames"][0]["front_visible"] = False
    assert o.assess(e)["credit"] == "unknown"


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
def test_no_credit(kind):
    e = sample()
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
        e["frames"][1]["report"]["results"][0]["label"] = "fail"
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


def test_publish_reload(tmp_path):
    e = sample()
    assert put(tmp_path, dict(e, rollback=True)) == ("NOOP", bank.EMPTY)
    status, v = put(tmp_path, e)
    assert status == "published" and v != bank.EMPTY
    assert put(tmp_path, e) == ("NOOP", v)
    assert not bank.load(tmp_path)[1][0]["record"]["source_scene_passed"]
    with pytest.raises(ValueError):
        put(tmp_path, dict(e, arm="P"))
    with pytest.raises(ValueError):
        put(tmp_path, dict(sample(True), event_id="different"))
    m = dict(
        sample(True),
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
        conditions=["misaligned_front"],
    )
    for a in "HPM":
        text, _ = bank.select(tmp_path, v, a, receiver)
        assert "synthetic" not in text and "dryer" not in text
        assert bool(text) == (a != "H")
    with pytest.raises(ValueError):
        bank.select(tmp_path, v, "M", dict(receiver, family="first"))
    (tmp_path / v / "complete").write_text("bad")
    with pytest.raises(ValueError):
        bank.load(tmp_path)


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


def test_joint_program_needs_an_independent_pin(tmp_path):
    from scenesmith.scene_expert.astra.fixture import fixture
    from scenesmith.scene_expert.astra.joint import skill_from_version

    _, version = put(tmp_path, sample())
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
