"""A's isolated F1 fixtures. No scheduler, model, private input or issued grant."""

from __future__ import annotations

import json
import re

import pytest

from scenesmith.scene_expert.memory import experience_v2 as api
from scenesmith.scene_expert.slow_memory.opsd import calibration_v2 as c
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd import sources
from scenesmith.scene_expert.slow_memory.opsd.schema import (
    Assignment,
    Job,
    Task,
    digest,
)

BUDGET = c.Budget(calls=2, tokens=256, milliseconds=1000)


def h(text: str) -> str:
    return digest(text.encode())


@pytest.mark.parametrize(
    "case,y,p,z,m,change,harm,expected",
    [
        ("F04", "1111", "a", "a", "a", False, False, "FAST_ONLY"),
        ("F05", "1111", "a", "a", "ab", True, False, "QUALIFY_LOCAL"),
        ("F06", "0001", None, None, None, True, False, "QUALIFY_RESCUE"),
        ("F07", "1111", "ab", "a", "ac", True, False, "FAST_ONLY"),
        ("F08", "11?1", "a", None, "ab", True, False, "UNKNOWN"),
        ("F09", "1111", "a", "a", "ab", True, True, "STOP_HARM"),
        ("F10", "1111", "a", "a", "ab", False, False, "FAST_ONLY"),
        ("F11", "1011", None, "a", "ab", True, False, "QUALIFY_LOCAL"),
        ("missing", "1111", None, "a", "ab", True, False, "UNKNOWN"),
        ("lost", "1000", "a", "a", "ab", True, False, "STOP_HARM"),
        ("one-tie", "1111", "ab", "a", "ab", True, False, "FAST_ONLY"),
    ],
)
def test_vectors(
    case: str,
    y: str,
    p: str | None,
    z: str | None,
    m: str | None,
    change: bool,
    harm: bool,
    expected: str,
) -> None:
    def slots(value: str | None) -> frozenset[str] | None:
        return None if value is None else frozenset(value)

    result = c.classify(y, (slots(p), slots(z), slots(m)), ((change,) * 2), harm=harm)
    assert result.status == expected
    assert result.strict_rescue == (case == "F06")
    assert result.authorized is False and result.promoted is False
    if case == "F11":
        assert result.vs_p == "rescue" and result.vs_z == "local"


def test_vector_errors() -> None:
    for bad in ("111", "11X1", "11110"):
        with pytest.raises(ValueError):
            c.classify(bad, (None, None, None), (True, True), harm=False)


def edit(obj, **changes):
    """Make fresh records rather than mutating a shared fixture."""
    return type(obj).model_validate({**obj.model_dump(by_alias=True), **changes})


def encode(raw: bytes) -> tuple[int, ...]:
    """Synthetic lexical codec. No assumption of actual Qwen token parity."""
    return tuple(int(h(w.decode())[:4], 16) for w in re.findall(rb"\w+|[^\w\s]", raw))


def assignment(role: str) -> Assignment:
    key = "DCRV".index(role) if role != "R2" else 4
    return Assignment(
        task=Task(
            namespace="sceneeval500",
            case=str(220 + key),
            raw_row=h("row" + role),
            family="synthetic" + role,
            component=h("component" + role),
            parent="parent" + role,
            shell=h("shell" + role),
        ),
        role=role,
        split="development" if role == "V" else "train",
        decisions=("decision" + role,) if role in ("R", "R2") else (),
    )


def job(key: str) -> Job:
    return Job(run="run" + key, job="job" + key, worker="worker" + key)


def observation(role: str, index: int = 0) -> f.Observation:
    reg = f.Registry(
        protocol=f.VERSION, version=7, status="success", available_assets=("seat",)
    )
    w = api.WitnessPlan.from_verified(
        [h(x) for x in "abc"],
        generator_sha=h("generator"),
        tolerance_sha=h("tolerance"),
        obligation_sha=h("demand" + role),
    )
    alt = f.Pose(asset_id="seat", x=5.0, y=0.0)
    p = api.Pre(
        schema=f.VERSION,
        role="furniture.designer",
        stage="furniture",
        phase="request_initial_design",
        prompt_sha=h("task" + role),
        tools_sha=h("tools"),
        template_sha=h("template"),
        policy_sha=h("policy"),
        observation_sha=h("public" + role),
        history_sha=h("history" + role),
        images=(h("top" + role), h("side" + role)),
        scene_version=7,
        assets_sha=reg.pin,
        instances_sha=h("[]"),
        candidates_sha=digest(alt.encode()),
        budget_sha=BUDGET.pin,
        opportunity=index,
        obligation_sha=w.obligation_sha,
        witnesses_sha=digest(w.encode()),
        kind="joint",
        duty_sha=h("competing_seat"),
    )
    context = api.PublicContext(
        views=tuple(
            api.View(
                view=name,
                scene_version=p.scene_version,
                state_sha=p.instances_sha,
                image_sha=im,
            )
            for name, im in zip(("top", "side"), p.images, strict=True)
        ),
        applicability=api.Applicability(
            duty_class_sha=h("seat"),
            constraint_class_sha=h("table"),
            relation="joint_fit",
            boundary_sha=h("boundary"),
        ),
    )
    return f.Observation(
        pre=edit(p, context=context),
        registry=reg,
        instances=(),
        witnesses=w,
        pending=True,
        current=7,
        required_observation=False,
        program_equivalent=False,
        alternatives=(alt,),
    )


def raw(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def trace(
    obs: f.Observation, x: int = 1, y: str = "1", slots: str = "a", harm: bool = False
) -> f.Trace:
    args = {"asset_id": "seat", "x": x, "y": 2}
    proposal = raw([{"id": "call", "function": {"name": f.ADD, "arguments": args}}])
    receipts = raw(
        [
            {
                "tool_call_id": "call",
                "output": {
                    "success": True,
                    "asset_id": "seat",
                    "object_id": "new",
                    "position": {"x": x, "y": 2, "z": 0},
                    "rotation": {"roll": 0, "pitch": 0, "yaw": 0},
                    "has_geometry": True,
                },
            }
        ]
    )

    def outcome(stage: str) -> f.Outcome:
        state = h(stage + obs.pin + str(x))
        guards = f.Guards(
            collision=not harm,
            support=True,
            passage=True,
            quantity=True,
            constraints=True,
        )
        reads = tuple(
            f.Reading(
                reader=h(name),
                state=state,
                guards=guards,
                target=None if y == "?" else y == "1",
                retained=y == "1",
                survivors=tuple(h(k) for k in slots),
            )
            for name in ("one", "two")
        )
        return f.Outcome(
            state=state,
            version=8,
            instances=("new",),
            instance_id="new",
            pose=f.Measured(**args, z=0, roll=0, pitch=0, yaw=0),
            reads=reads,
        )

    return f.Trace(
        observation=obs.pin,
        proposal=proposal,
        dispatch=proposal,
        receipts=receipts,
        origin="designer",
        subsequent=(),
        immediate=outcome("instant"),
        delivery=outcome("terminal"),
    )


def donor(role: str = "D", parent_u: str | None = None) -> f.Window:
    obs = observation(role)
    return f.Window(
        source=f.component(assignment(role), "synthetic"),
        observations=(obs,),
        traces=(trace(obs, slots="ab"),),
        completed=10,
        parent_u=parent_u or digest(bytes(248320 * 8 * 4)),
    )


def review(w: f.Window, parent: str) -> f.Review:
    return f.Review(
        extraction=f.extract(w).pin,
        parent=parent,
        reviewed=w.completed + 1,
        published=w.completed + 2,
        approval=h("synthetic-review"),
    )


def trial(
    y: str = "1111",
    pattern: tuple = ("a", "a", "a", "ab"),
    changed: bool = True,
    harm: bool = False,
    policy: str | None = None,
    history: str | None = None,
) -> c.Trial:
    w = donor()
    if policy:
        o = w.observations[0]
        o = edit(o, pre=edit(o.pre, policy_sha=policy))
        w = edit(w, observations=(o,), traces=(trace(o, slots="ab"),))
    rev = review(w, h("root"))
    bank = f.snapshot(w, rev, rev.pin)
    obs = observation("C")
    if policy:
        obs = edit(obs, pre=edit(obs.pre, policy_sha=policy))
    source = f.component(assignment("C"), "synthetic")
    reg = c.prepare(
        bank, source, (obs,), BUDGET, b"base\nimages", 5, 13, h("cpu-codec"), encode
    )
    arms = tuple(
        c.Arm(
            arm=k,
            job=job(k),
            start=14 + i * 2,
            end=15 + i * 2,
            pre=obs.pin,
            cache=h("cache" + k),
            session=h("session" + k),
            rng=h("rng" + k),
            log=h("log" + k),
            sent=c.inject(reg.original, reg.offset, k, api.visible("joint")),
            trace=trace(
                obs,
                2 if changed and k == "M" else 1,
                y[i],
                pattern[i],
                harm and k == "M",
            ),
            cost=BUDGET,
            missing=None,
        )
        for i, k in enumerate(c.ARMS)
    )
    cal = c.Calibration(registration=reg, arms=arms, completed=23)
    from scenesmith.scene_expert.slow_memory.opsd.schema import Prompt

    student = observation("R")
    if policy:
        student = edit(
            student, pre=edit(student.pre, policy_sha=policy, history_sha=history)
        )
    r = student.pre
    n = len(encode(c.PROGRAM))
    expected = Prompt(
        ids=encode(c.PROGRAM) + (0, 0),
        positions=tuple((i, i, i) for i in range(n + 2)),
        views=r.images,
        spans=((n, n + 1), (n + 1, n + 2)),
        public_state=r.observation_sha,
        history=r.history_sha,
        receipts=r.assets_sha,
    )
    return c.Trial(
        version=f.VERSION,
        purpose="synthetic",
        roster=tuple(map(assignment, "DCR")),
        window=w,
        review=rev,
        bank=bank,
        calibration=cal,
        qualification=c.qualify(cal, bank, encode),
        observations=(student,),
        inputs=(
            c.Input(
                observation=student.pin,
                request=digest(c.PROGRAM + b"images"),
                controller=h("controller"),
                token_offset=n,
                byte_offset=len(c.PROGRAM),
                expanded=expected.pin,
            ),
        ),
        collect_job=job("collect"),
        start=24,
        expiry=200,
    )


def test_donor_credit() -> None:
    w = donor()
    t = w.traces[0]
    obs = w.observations[0]
    e = f.extract(w).event
    assert e and e.prevention_sha is None and e.instance_id == "new"
    alt = f.Alternative(
        observation=obs.pin, pose=obs.alternatives[0], legal=True, survivors=(h("a"),)
    )
    result = f.extract(edit(w, traces=(edit(t, alternative=alt),)))
    assert result.event.prevention_sha == alt.pin
    for changes in (
        {"delivery": None},
        {"delivery": edit(t.delivery, instances=())},
        {"origin": "controller"},
        {"receipts": None},
        {"dispatch": t.proposal + b" "},
    ):
        assert f.extract(edit(w, traces=(edit(t, **changes),))).status == "UNKNOWN"
    for receipts in (b"[]", raw(json.loads(t.receipts) * 2)):
        with pytest.raises(ValueError, match="receipt order"):
            f.extract(edit(w, traces=(edit(t, receipts=receipts),)))
    late = observation("D", 1)
    second = edit(
        w, observations=(obs, late), traces=(edit(t, delivery=None), trace(late))
    )
    assert f.extract(second).rejected == ((0, "unattributed"), (1, "already_tried"))
    assert f.first((obs, late)) == obs
    with pytest.raises(ValueError):
        f.extract(donor("V"))


@pytest.mark.parametrize(
    "y,pattern,changed,harm,status",
    [
        ("1111", ("a", "a", "a", "a"), False, False, "FAST_ONLY"),
        ("1111", ("a", "a", "a", "ab"), True, False, "QUALIFY_LOCAL"),
        ("0001", ("", "", "", ""), True, False, "QUALIFY_RESCUE"),
        ("1111", ("a", "ab", "a", "ac"), True, False, "FAST_ONLY"),
        ("11?1", ("a", "a", "a", "ab"), True, False, "UNKNOWN"),
        ("1111", ("a", "a", "a", "ab"), True, True, "STOP_HARM"),
        ("1111", ("a", "a", "a", "ab"), False, False, "FAST_ONLY"),
        ("1011", ("a", "a", "a", "ab"), True, False, "QUALIFY_LOCAL"),
    ],
)
def test_bound_cases(y, pattern, changed, harm, status) -> None:
    plan = trial(y, pattern, changed, harm)
    assert plan.qualification.verdict.status == status
    if status.startswith("QUALIFY"):
        assert c.approve_v2(plan, plan.pin, encode) == plan.qualification
    else:
        with pytest.raises(ValueError, match="advantage"):
            c.approve_v2(plan, plan.pin, encode)


def test_admission_and_sources(monkeypatch, tmp_path) -> None:
    roster = tuple(map(assignment, "DCR"))
    monkeypatch.setattr(sources, "exclusions", lambda _: (set(), set(), set()))
    monkeypatch.setattr(sources, "source", lambda *_: {"Description": "synthetic"})
    roots = [h("parent")]
    for i, role in enumerate("DCR"):
        if i == 1:
            roots.extend([h("bank"), h("card")])
        if i == 2:
            roots.append(h("cal"))
        roots.append(roster[i].task.shell)
        a = sources.Audit(
            version="opsd.source.v1",
            assignments=tuple(x.pin for x in roster[: i + 1]),
            protected_components=(h("forbidden"),),
            protected_shells=(),
            component_review=h("review"),
            public_roles_verified=True,
            fresh_geometry=True,
            prior_ineligible=(),
            graph=tuple(
                sources.Ancestor(artifact=v, provider="q8", parents=()) for v in roots
            ),
        )
        args = {
            "parent_u": h("parent"),
            "bank": h("bank") if i else None,
            "card": h("card") if i else None,
            "calibration": h("cal") if i == 2 else None,
        }
        assert len(f.intake(tmp_path, a, a.pin, roster[: i + 1], role, **args)) == i + 1
        with pytest.raises(ValueError):
            f.intake(tmp_path, a, h("stale"), roster[: i + 1], role, **args)
    with pytest.raises(ValueError):
        f.check_parent("house9", frozenset({9}), frozenset())
    with pytest.raises(ValueError):
        f.isolate((roster[0], edit(roster[1], task=roster[0].task)), "C")


def test_drift_and_exclusions() -> None:
    p = trial()
    cal = p.calibration
    m = cal.arms[-1]

    def branch(**kw):
        return edit(cal, arms=(*cal.arms[:-1], edit(m, **kw)))

    for bad in (
        branch(sent=m.sent + b" "),
        branch(cache=cal.arms[0].cache),
        edit(cal, arms=cal.arms[::-1]),
    ):
        with pytest.raises(ValueError):
            c.qualify(bad, p.bank, encode)
    assert c.qualify(branch(pre=h("other")), p.bank, encode).verdict.status == "UNKNOWN"
    obs = p.observations[0]
    for o in (
        edit(obs, program_equivalent=True),
        edit(obs, current=8),
        edit(obs, pre=edit(obs.pre, duty_sha=h("other"))),
        edit(obs, pre=edit(obs.pre, tools_sha=h("other"))),
    ):
        drift = edit(p, observations=(o,))
        with pytest.raises(ValueError):
            c.approve_v2(drift, drift.pin, encode)
    with pytest.raises(ValueError):
        p.bank.retrieve(edit(p.window.source, domain="closed"), obs)
    with pytest.raises(ValueError):
        c.Trial.decode(
            p.encode().replace(
                b'"purpose":"synthetic"',
                b'"purpose":"synthetic","purpose":"synthetic"',
                1,
            )
        )
    with pytest.raises(ValueError):
        c.approve_v2(p, h("old"), encode)
    with pytest.raises(ValueError):
        edit(p, promoted=True)
    with pytest.raises(ValueError):
        edit(obs.alternatives[0], x=float("nan"))
    for kind, want in (
        ("joint", "451627dc35dcb95f503b4634f5bbcb0bba474e94f542d71147c4aff6105e78e4"),
        ("access", "423ea75aaf2131f3fdf73512678a52d79bd59e42697afe8aa0b197a042da6948"),
    ):
        assert digest(api.visible(kind)) == want
        with pytest.raises(ValueError):
            api.parse_visible(
                raw(dict(reversed(list(json.loads(api.visible(kind)).items()))))
            )


def test_pairs() -> None:
    plan = trial("1011")
    reg = plan.calibration.registration
    obs = reg.observations[0]
    assert (
        c.coverage(plan.bank, reg.source, (edit(obs, pending=False),))
        == "NO_OPPORTUNITY"
    )
    assert (
        c.coverage(plan.bank, reg.source, (edit(obs, program_equivalent=True),))
        == "REDUNDANT"
    )
    assert (
        c.coverage(
            plan.bank,
            reg.source,
            (edit(obs, pre=edit(obs.pre, kind="access", context=None)),),
        )
        == "FALLBACK"
    )
    pairs = c.paired_report((plan.qualification,))
    assert (
        pairs["delivery"]["P"]["correction"] == 1
        and pairs["immediate"]["Z"]["net"] == 0
    )
    with pytest.raises(ValueError):
        c.paired_report((plan.qualification, plan.qualification))
    t = c.transitions([("0", "1"), ("1", "1"), ("?", "1"), ("1", "0")])
    assert (t["total"], t["known"], t["net"], t["bounds"]) == (4, 3, 0.0, (-0.25, 0.25))
    assert c.transitions([])["net"] is None


def test_blindness_and_recovery() -> None:
    w = donor()
    obs = w.observations[0]
    stale = edit(obs, required_observation=True)
    t = trace(stale)
    assert t.harm(stale)
    read = raw(
        [{"id": "recheck", "function": {"name": "observe_scene", "arguments": {}}}]
    )
    assert not edit(t, dispatch=read, proposal=read).harm(stale)
    late = observation("D", 1)
    old = edit(obs, pending=False)
    refused = f.extract(
        edit(w, observations=(old, late), traces=(trace(old), trace(late)))
    )
    assert refused.rejected == ((0, "ineligible"), (1, "already_tried"))
    assert (
        f.extract(
            edit(
                w, observations=(obs, late), traces=(trace(obs), trace(late, harm=True))
            )
        ).status
        == "STOP_HARM"
    )


def test_observe_and_ordered_callbacks(monkeypatch) -> None:
    from types import SimpleNamespace

    from scenesmith.scene_expert.qwen4 import designer_feedback
    from scenesmith.scene_expert.qwen4.observation import VIEWS

    o = observation("D")
    pre = o.pre
    session = SimpleNamespace(
        initial=True,
        state="sent",
        live="frame",
        epoch=o.current,
        _current=lambda: True,
        rid="req",
        turn=0,
        decision="synthetic",
        observations={
            "frame": {
                "scene_sha256": pre.observation_sha,
                "views": [
                    {"view": v, "sha256": img} for v, img in zip(VIEWS, pre.images)
                ],
            }
        },
        intent=SimpleNamespace(
            template_sha256=pre.template_sha,
            tools_sha256=pre.tools_sha,
            images=tuple((1, i, x) for i, x in enumerate(pre.images)),
        ),
    )
    monkeypatch.setattr(designer_feedback, "check_intent", lambda intent, data: {})
    dispatch = f.observe(session, o, b"synthetic", h("synthetic"))
    with pytest.raises(ValueError):
        f.observe(session, o, b"synthetic", h("other"))
    t = trace(o)
    calls = json.loads(t.proposal)
    args = json.dumps(calls[0]["function"]["arguments"])
    calls[0]["function"]["arguments"] = args
    reply = raw({"choices": [{"message": {"tool_calls": calls}}]})
    session.state = "tools"
    session.turn = 1
    session.previous = digest(reply)
    session.calls = {"call": (f.ADD, args)}
    session.started = {"call"}
    output = json.dumps(json.loads(t.receipts)[0]["output"])
    session.results = {"call": output}
    receipts = raw([{"tool_call_id": "call", "output": output}])
    bound = edit(t, proposal=raw(calls), dispatch=raw(calls), receipts=receipts)
    f.verify_exchange(session, dispatch, reply, o, bound)
    session.results = {}
    with pytest.raises(ValueError):
        f.verify_exchange(session, dispatch, reply, o, bound)
    calls.insert(
        0,
        {"id": "ro", "function": {"name": "get_current_scene_state", "arguments": {}}},
    )
    results = [{"tool_call_id": "ro", "output": "{}"}, *json.loads(receipts)]
    multi = edit(t, proposal=raw(calls), dispatch=raw(calls), receipts=raw(results))
    assert multi.action(o)[-1] == 1
    with pytest.raises(ValueError, match="receipt order"):
        edit(multi, receipts=raw(results[::-1])).action(o)
    calls[0]["function"]["name"] = "move_furniture_tool"
    assert edit(multi, proposal=raw(calls), dispatch=raw(calls)).action(o) is None


def test_halt_and_pair_evidence() -> None:
    p = trial()
    cal = p.calibration
    n, *others = cal.arms
    o = cal.registration.observations[0]
    harmed = edit(n, trace=trace(o, harm=True))
    with pytest.raises(ValueError, match="dispatch after stop"):
        c.qualify(edit(cal, arms=(harmed, *others)), p.bank, encode)
    halted = tuple(
        edit(
            a,
            job=None,
            trace=None,
            sent=None,
            cost=c.Budget(calls=0, tokens=0, milliseconds=0),
            missing="not_run",
        )
        for a in others
    )
    q = c.qualify(edit(cal, arms=(harmed, *halted)), p.bank, encode)
    assert (
        q.verdict.status == "STOP_HARM"
        and q.protected is False
        and q.delivery.endswith("???")
    )
    m = others[-1]
    t = m.trace
    i = t.immediate

    def verdict(v):
        return c.qualify(
            edit(cal, arms=(*cal.arms[:-1], edit(m, trace=v))), p.bank, encode
        ).verdict

    assert verdict(edit(t, receipts=None)).status == "UNKNOWN"
    a, b = i.reads
    mismatch = edit(i, reads=(a, edit(b, target=False)))
    assert verdict(edit(t, immediate=mismatch)).status == "UNKNOWN"
    bad = edit(i, reads=(a, edit(b, survivors=(h("unregistered"),))))
    with pytest.raises(ValueError, match="foreign witness"):
        verdict(edit(t, immediate=bad))
    assert verdict(edit(t, origin="controller")).status == "FAST_ONLY"
    reg = cal.registration
    with pytest.raises(ValueError, match="unmatched control"):
        c.prepare(
            p.bank,
            reg.source,
            reg.observations,
            BUDGET,
            reg.original,
            reg.offset,
            reg.issued,
            h("length"),
            lambda raw: tuple(raw),
        )
    with pytest.raises(ValueError, match="opportunity"):
        c.prepare(
            p.bank,
            reg.source,
            (o, observation("C", 1)),
            BUDGET,
            reg.original,
            reg.offset,
            reg.issued,
            h("length"),
            encode,
        )


def noise_pose(profile: str) -> f.Pose:
    """Use the unmodified placement RNG. A test carrier replaces Drake only if absent."""
    import importlib.util
    import math
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    try:
        from pydrake.all import RigidTransform, RollPitchYaw

        from scenesmith.agent_utils.placement_noise import apply_placement_noise
    except ModuleNotFoundError as err:
        if err.name not in ("pydrake", "pydrake.all"):
            raise

        class RollPitchYaw:
            def __init__(self, *args):
                self.xyz = args if len(args) == 3 else args[0].xyz

            def roll_angle(self):
                return self.xyz[0]

            def pitch_angle(self):
                return self.xyz[1]

            def yaw_angle(self):
                return self.xyz[2]

        class RigidTransform:
            def __init__(self, rpy, p):
                self.rpy, self.p = rpy, p

            def translation(self):
                return self.p

            def rotation(self):
                return self.rpy

        path = (
            Path(__file__).resolve().parents[2]
            / "scenesmith/agent_utils/placement_noise.py"
        )
        spec = importlib.util.spec_from_file_location("f2_noise_probe", path)
        mod = importlib.util.module_from_spec(spec)
        carrier = SimpleNamespace(
            RigidTransform=RigidTransform, RollPitchYaw=RollPitchYaw
        )
        with pytest.MonkeyPatch.context() as substitute:
            substitute.setitem(sys.modules, "pydrake.all", carrier)
            spec.loader.exec_module(mod)
        apply_placement_noise = mod.apply_placement_noise
    xy, yaw = {"off": (0.0, 0.0), "perfect": (0.001, 0.1), "natural": (0.03, 1.0)}[
        profile
    ]
    out = apply_placement_noise(
        RigidTransform(rpy=RollPitchYaw(0.0, 0.0, 0.0), p=[1.0, 2.0, 0.0]), xy, yaw
    )
    x, y, _ = out.translation()
    return f.Pose(
        asset_id="seat",
        x=x,
        y=y,
        yaw=math.degrees(RollPitchYaw(out.rotation()).yaw_angle()),
    )


def actual_add(
    obs: f.Observation,
    profile: str = "natural",
    *,
    copy: bool = False,
    dx: float = 0.0,
    wrong: bool = False,
    rewrite: bool = False,
) -> f.Trace:
    """Synthetic SDK call and FurniturePlacementResult-shaped JSON strings."""
    t = trace(obs)
    measured = f.Measured(**noise_pose(profile).model_dump(), z=0, roll=0, pitch=0)
    call = json.loads(t.proposal)[0]
    call["type"] = "function"
    call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
    proposal = raw([call])
    if rewrite:
        call["function"]["arguments"] = json.dumps({"asset_id": "seat", "x": 0, "y": 2})
    result = {
        "success": True,
        "message": "synthetic",
        "asset_id": "seat",
        "object_id": "different" if wrong else "new",
        "position": {"x": measured.x + dx, "y": measured.y, "z": 0.0},
        "rotation": {"yaw": measured.yaw, "roll": 0.0, "pitch": 0.0},
        "has_geometry": True,
        "error_type": None,
        "suggested_action": None,
    }
    receipt = raw([{"tool_call_id": "call", "output": json.dumps(result)}])
    return edit(
        t,
        proposal=proposal,
        dispatch=raw([call]),
        receipts=receipt,
        immediate=t.immediate if copy else edit(t.immediate, pose=measured),
        delivery=t.delivery if copy else edit(t.delivery, pose=measured),
    )


def probe_f2() -> dict:
    """Keep identical adversarial input bytes on both sides of the code change."""
    w = donor()
    obs = w.observations[0]
    cases = {k: actual_add(obs, k) for k in ("off", "perfect", "natural")}
    cases.update(
        copy=actual_add(obs, copy=True),
        metre=actual_add(obs, "off", copy=True, dx=1.0),
        wrong=actual_add(obs, wrong=True),
        rewrite=actual_add(obs, rewrite=True),
        empty=edit(cases["natural"], proposal=b"[]", dispatch=b"[]", receipts=b"[ ]"),
    )
    decisions = {k: f.extract(edit(w, traces=(v,))).status for k, v in cases.items()}
    plan = trial()
    arms = plan.calibration.arms
    for data in (b"[]", b"[ ]", b"null"):
        n = edit(arms[0], trace=edit(arms[0].trace, origin="unknown", receipts=data))
        group = edit(plan.calibration, arms=(n, *arms[1:]))
        decisions["N_" + data.decode()] = c.qualify(
            group, plan.bank, encode
        ).verdict.status
    return {
        "poses": {k: noise_pose(k).model_dump() for k in ("off", "perfect", "natural")},
        "cases": decisions,
        "input_sha": {
            k: digest(v.proposal + v.dispatch + v.receipts) for k, v in cases.items()
        },
    }


def test_f2_real_add_series():
    data = probe_f2()
    positive = {"off", "perfect", "natural"}
    assert {k for k, v in data["cases"].items() if v == "first_placement"} == positive
    assert all(v == "UNKNOWN" for k, v in data["cases"].items() if k not in positive)
    w = donor()
    o = w.observations[0]
    t = actual_add(o)

    def accept(v):
        return f.extract(edit(w, traces=(v,))).event is not None

    assert t.action(o)[0].yaw is None
    i, d = t.immediate, t.delivery
    snap = edit(i.pose, x=round(i.pose.x, 4), y=round(i.pose.y, 4))
    assert not accept(edit(t, immediate=edit(i, pose=snap)))
    assert accept(edit(t, immediate=edit(i, pose=snap, serializer="xy4")))
    for delta in (1e-7, 0.001, 1):
        assert not accept(
            edit(t, delivery=edit(d, pose=edit(d.pose, x=d.pose.x + delta)))
        )
    for field in ("immediate", "delivery"):
        frame = getattr(t, field)
        for other in (
            edit(frame, instance_id="another"),
            edit(frame, instances=()),
            edit(frame, pose=edit(frame.pose, z=1.0)),
            edit(frame, pose=edit(frame.pose, asset_id="another")),
        ):
            assert not accept(edit(t, **{field: other}))
    rewrites = tuple(
        f.Write(version=k, call_id=f"x{k}", affected=("new",)) for k in (9, 10)
    )
    later = edit(t, delivery=edit(d, version=10))
    assert not accept(later) and not accept(edit(later, subsequent=rewrites))
    assert accept(
        edit(later, subsequent=tuple(edit(x, affected=("another",)) for x in rewrites))
    )
    assert not accept(edit(t, subsequent=None))
    assert not accept(edit(t, delivery=edit(d, pose=None)))
    assert not accept(edit(t, delivery=None))
    assert not accept(edit(t, receipts=None))
    for key, value in (
        ("has_geometry", False),
        ("success", False),
        ("position", {}),
        ("rotation", None),
    ):
        r = json.loads(t.receipts)
        r[0]["output"] = json.dumps({**json.loads(r[0]["output"]), key: value})
        assert not accept(edit(t, receipts=raw(r)))
    with pytest.raises(ValueError):
        edit(i, reads=())
    with pytest.raises(ValueError):
        edit(i, reads=(i.reads[0],) * 2)
    late = observation("D", 1)
    empty = edit(
        t, proposal=b"[]", dispatch=b"[]", receipts=b"[]", immediate=None, delivery=None
    )
    assert not f.extract(
        edit(w, observations=(o, late), traces=(empty, trace(late)))
    ).event


def cold_fixtures():
    """In-memory control records with an invalid signature, never a production permit."""
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    row, family = sources.CANDIDATES["108"]
    source = assignment("D")
    a = edit(
        source,
        task=edit(
            source.task,
            namespace=sources.NAMESPACE,
            case="108",
            raw_row=row,
            family=family,
        ),
    )
    plan = e.ColdPlan(
        schema_id="scenersi.f2.cold.1",
        kind="f1_d",
        owner="A",
        job=job("fake"),
        assignment=a,
        audit=h("audit"),
        parent_u=h("cold"),
        bundle=e.contract.BUNDLE_SHA,
        policy=h("policy"),
        tools=h("tools"),
        source=h("source"),
        driver=h("driver"),
        inputs=h("inputs"),
        entry=h("entry"),
        readers=(h("one"), h("two")),
        budget=BUDGET,
        free_bytes=100,
        start_ns=5,
        expiry_ns=50,
    )
    allocation = e.Allocation(
        job=plan.job, replicas=1, restarts=0, gpu=1, gpu_gb=80, deadline_ns=40
    )
    grant = e.ColdGrant(
        order="SR-20261217-BF16-F2",
        purpose="f1_d",
        plan=plan.pin,
        allocation=allocation.pin,
        signature_hex="00" * 64,
    )
    return plan, allocation, grant


def test_f2_cold_limits(tmp_path):
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    plan, allocation, g = cold_fixtures()
    assert e.ColdPlan.decode(plan.encode()) == plan
    assert e.cold_gate(plan, g, allocation, plan.job, 5) == 40
    with pytest.raises(ValueError, match="untrusted"):
        g.verify(bytes(range(32)))
    for when in (4, 40, 51):
        with pytest.raises(ValueError):
            e.cold_gate(plan, g, allocation, plan.job, when)
    for old in ({"schema_id": "scenersi.f1.v2"}, {"kind": "f1_r"}, {"owner": "B"}):
        with pytest.raises(ValueError):
            edit(plan, **old)
    with pytest.raises(ValueError):
        e.cold_gate(plan, g, allocation, job("new"), 10)
    with pytest.raises(ValueError):
        e.cold_gate(edit(plan, inputs=h("replacement")), g, allocation, plan.job, 10)
    with pytest.raises(ValueError):
        edit(g, order="SR-20261217-F1")
    e.claim_once(tmp_path, plan.job.run, plan.pin)
    with pytest.raises(FileExistsError):
        e.claim_once(tmp_path, plan.job.run, h("different"))


def test_f2_cold_session(tmp_path, monkeypatch):
    """Real receive, SDK wrapper and callback. No HTTP, scene, key, weights or scheduler."""
    import asyncio
    import tarfile
    import time
    from dataclasses import dataclass
    from types import SimpleNamespace

    import numpy as np

    from scenesmith.scene_expert.qwen4 import designer_intent, designer_session
    from scenesmith.scene_expert.qwen4 import observation as vision
    from scenesmith.scene_expert.qwen4.observation import VIEWS
    from scenesmith.scene_expert.slow_memory.demonstration_cli import pack
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    plan, _, _ = cold_fixtures()
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "outputs" / "scenersi" / plan.job.run
    private = dest / "private"
    private.mkdir(parents=True)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + img},
                }
                for img in ("dG9w", "c2lkZQ==")
            ],
        }
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": f.ADD, "parameters": {"type": "object"}},
        },
        {
            "type": "function",
            "function": {
                "name": "list_available_assets",
                "parameters": {"type": "object"},
            },
        },
    ]
    intent = designer_intent.freeze_turn(messages, tools)
    wire = raw(
        {
            "model": intent.model,
            "messages": messages,
            "tools": tools,
            **designer_intent.chat_template_kwargs_from_effort(
                designer_intent.effort("furniture", "designer"), intent.model
            ),
        }
    )
    plan = edit(plan, tools=intent.tools_sha256)
    cap = e.ColdCapture(plan, private, time.time_ns() + 10**10)
    session = designer_session.DesignerSession("decision", "synthetic", initial=True)
    scene = SimpleNamespace(objects={}, content_hash=lambda: "synthetic")
    session.scene = session.writes.scene = scene
    obs = observation("D")
    images = tuple(v[2] for v in intent.images)
    context = edit(
        obs.pre.context,
        views=tuple(
            edit(v, image_sha=img)
            for v, img in zip(obs.pre.context.views, images, strict=True)
        ),
    )
    obs = edit(
        obs,
        pre=edit(
            obs.pre,
            template_sha=e.contract.TEMPLATE_SHA,
            images=images,
            observation_sha=vision.version(scene),
            tools_sha=plan.tools,
            context=context,
        ),
    )
    t = actual_add(obs)
    session.state = "projected"
    session.epoch = obs.current
    session.writes.epoch = obs.current
    session.live = "frame"
    session.rid = "req"
    session.enabled = {f.ADD}
    session.observations = {
        "frame": {
            "scene_sha256": obs.pre.observation_sha,
            "views": [
                {"view": v, "sha256": img} for v, img in zip(VIEWS, obs.pre.images)
            ],
        }
    }
    session.intent = intent
    session.slot = None
    session.outputs = {}
    session.projected = []
    row = {
        "plan_sha256": plan.pin,
        "arm": "D",
        "job_uid": plan.job.job,
        "worker_uid": plan.job.worker,
        "case_id": plan.assignment.task.case,
        "role": "designer",
        "stage": "furniture",
        "event": "request_initial_design",
        "decision_id": session.decision,
        "request_id": "req",
        "request_sha256": digest(wire),
    }

    @dataclass
    class ReadTool:
        name: str
        on_invoke_tool: object

    async def listing(ctx, args):
        return '{"success":true,"assets":["seat"]}'

    initial = designer_session.DesignerSession("look", "synthetic", initial=True)
    initial.state = "projected"
    initial.scene = initial.writes.scene = scene
    initial.slot = None
    initial.outputs = {}
    initial.projected = []
    initial.enabled = {"list_available_assets", f.ADD}
    initial.intent = intent
    first = {**row, "request_id": "read", "decision_id": "look"}
    initial.dispatch(first, wire)
    cap.sent(initial, None, wire, first)
    answer = raw(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "list",
                                "type": "function",
                                "function": {
                                    "name": "list_available_assets",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"completion_tokens": 10},
        }
    )
    initial.receive("read", answer)
    read_tool = initial.wrap(cap.watch(ReadTool("list_available_assets", listing)))
    asyncio.run(read_tool.on_invoke_tool(SimpleNamespace(tool_call_id="list"), "{}"))
    cap.returned(initial, answer, None)
    assert (
        cap.spent == 10 and not cap.observations and (private / "0.receipts").exists()
    )
    session.dispatch(row, wire)
    with pytest.raises(ValueError, match="cold context"):
        cap.sent(session, obs, wire, {**row, "worker_uid": "other"})
    cap.sent(session, obs, wire, row)
    calls = json.loads(t.proposal)
    reply = raw(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "tool_calls": calls},
                }
            ],
            "usage": {"completion_tokens": 15},
        }
    )
    session.receive("req", reply)

    @dataclass
    class Tool:
        name: str
        on_invoke_tool: object

    async def handler(ctx, arguments):
        import math
        import runpy
        import sys
        from pathlib import Path

        # Independently perturb the tool input; serialize the actual DTO from
        # this transform. Neither the requested pose nor a receipt seeds the reader.
        from types import SimpleNamespace

        check = json.loads(arguments)
        if check != {"x": 1, "y": 2, "asset_id": "seat"}:
            raise ValueError("unexpected synthetic ADD")
        physical = noise_pose("natural")
        matrix = np.eye(4)
        theta = math.radians(physical.yaw)
        matrix[0, :2] = [math.cos(theta), -math.sin(theta)]
        matrix[1, :2] = [math.sin(theta), math.cos(theta)]
        matrix[:3, 3] = [physical.x, physical.y, 0.0]
        scene.objects["new"] = SimpleNamespace(
            object_id="new",
            transform=SimpleNamespace(GetAsMatrix4=lambda: matrix),
            scale_factor=1.0,
        )
        # Only type imports are needed by the real placement response dataclass.
        dto_path = (
            Path(__file__).resolve().parents[2]
            / "scenesmith/furniture_agents/tools/response_dataclasses.py"
        )
        with pytest.MonkeyPatch.context() as sub:
            sub.setitem(
                sys.modules, "pydrake.all", SimpleNamespace(RollPitchYaw=object)
            )
            sub.setitem(
                sys.modules,
                "scenesmith.agent_utils.room",
                SimpleNamespace(SceneObject=object),
            )
            dto = runpy.run_path(str(dto_path))
        return dto["FurniturePlacementResult"](
            success=True,
            message="synthetic",
            asset_id="seat",
            object_id="new",
            position=dto["Position3D"](*matrix[:3, 3]),
            rotation=dto["Rotation3D"](0.0, 0.0, physical.yaw),
            has_geometry=True,
        ).to_json()

    tool = session.wrap(cap.watch(Tool(f.ADD, handler)))
    asyncio.run(
        tool.on_invoke_tool(
            SimpleNamespace(tool_call_id="call"), calls[0]["function"]["arguments"]
        )
    )
    state = vision.version(scene)

    def read(x):
        return edit(x, state=state, reads=tuple(edit(r, state=state) for r in x.reads))

    with pytest.raises(ValueError, match="foreign translation"):
        e._scene_read(
            scene, read(edit(t.immediate, pose=edit(t.immediate.pose, x=2.0)))
        )
    with pytest.raises(ValueError, match="foreign rotation"):
        e._scene_read(
            scene, read(edit(t.immediate, pose=edit(t.immediate.pose, yaw=90.0)))
        )
    cap.returned(session, reply, read(t.immediate))
    w = cap.finish({0: (read(t.delivery), ())})
    result = f.extract(f.Window.decode(w.encode()))
    assert (
        result.event
        and result.event.instance_id == "new"
        and result.event.call_id == "call"
    )
    e._d_review(dest / "review", plan, cap, result)
    pack(dest / "review")
    prefix = (dest / "review").relative_to(tmp_path).as_posix()
    with tarfile.open(dest / "review" / "review.tar.gz") as bundle:
        entries = json.load(bundle.extractfile(prefix + "/manifest.json"))
        assert len(entries) == 7 and len(bundle.getnames()) == 8
        for row in entries:
            assert row["path"].startswith(prefix + "/") and not row["omission"]
            assert digest(bundle.extractfile(row["path"]).read()) == row["sha256"]


def test_f2_fallback_boundaries_and_denominator():
    p = trial()
    reg = p.calibration.registration
    o = reg.observations[0]

    def send(bank, obs):
        return c.history_check(
            bank, reg.source, obs, reg.original, reg.offset, p.calibration.arms[3].sent
        )

    assert send(None, o)[0] == p.calibration.arms[1].sent
    assert send(p.bank, o)[1] == "SAME_INPUT"
    different = edit(o.pre.context.applicability, constraint_class_sha=h("door"))
    changed = edit(
        o, pre=edit(o.pre, context=edit(o.pre.context, applicability=different))
    )
    assert send(p.bank, changed)[0] == p.calibration.arms[1].sent
    assert (
        send(p.bank, edit(o, pre=edit(o.pre, duty_sha=h("local-instance"))))[1]
        == "SAME_INPUT"
    )
    assert (
        send(p.bank, edit(o, pre=edit(o.pre, context=None)))[0]
        == p.calibration.arms[1].sent
    )
    with pytest.raises(ValueError):
        edit(o.pre, images=o.pre.images[::-1])
    assert p.bank.card.obligation_sha != o.pre.obligation_sha
    assert all(digest(v) == c.binding_v2.CONTROL_SHA[k] for k, v in c.CONTROL.items())

    def fused(v):
        return encode(v) + ((33,) if b"\n\n" in v else ())

    with pytest.raises(ValueError, match="empty boundary"):
        c.prepare(
            p.bank,
            reg.source,
            (o,),
            BUDGET,
            b"base\n\nimages",
            5,
            13,
            h("merge"),
            fused,
        )
    rest = tuple(
        edit(reg.source, family_sha=h(key)) for key in ("no", "miss", "notrun")
    )
    report = c.assigned_report(
        (reg.source, *rest),
        (p.qualification,),
        {
            digest(rest[0].encode()): "NO_OPPORTUNITY",
            digest(rest[1].encode()): "FALLBACK",
        },
    )
    assert list(report["outcomes"].values()) == [
        "QUALIFY_LOCAL",
        "NO_OPPORTUNITY",
        "FALLBACK",
        "NOT_RUN",
    ]
    assert report["delivery"]["P"]["counts"]["unknown"] == 3
    assert report["delivery"]["P"]["total"] == 4


def test_f2_circular_and_receipts_all_arms():
    p = trial()
    cal = p.calibration
    for k, arm in enumerate(cal.arms):
        t = arm.trace
        results = json.loads(t.receipts)
        bad = json.loads(t.receipts)
        bad[0]["output"]["position"]["x"] += 1
        for missing in (b"[]", b"[ ]", b"null", raw(results * 2), raw(bad)):
            arms = list(cal.arms)
            arms[k] = edit(arm, trace=edit(t, receipts=missing))
            q = c.qualify(edit(cal, arms=tuple(arms)), p.bank, encode)
            assert (
                q.verdict.status == "UNKNOWN"
                and not q.parameters
                and q.delivery[k] == "?"
            )
    arms = []
    for arm in trial(changed=False).calibration.arms:
        yaw = 360 if arm.arm == "M" else 0
        t = arm.trace
        proposal = json.loads(t.proposal)
        proposal[0]["function"]["arguments"]["yaw"] = yaw
        arms.append(
            edit(arm, trace=edit(t, proposal=raw(proposal), dispatch=raw(proposal)))
        )
    q = c.qualify(edit(cal, arms=tuple(arms)), p.bank, encode)
    assert not q.parameters and q.verdict.status == "FAST_ONLY"
    w = donor()
    o = w.observations[0]
    alt = f.Pose(asset_id="seat", x=1, y=2, yaw=360)
    o = edit(
        o, pre=edit(o.pre, candidates_sha=digest(alt.encode())), alternatives=(alt,)
    )
    evidence = f.Alternative(observation=o.pin, pose=alt, legal=True, survivors=())
    result = f.extract(
        edit(w, observations=(o,), traces=(edit(trace(o), alternative=evidence),))
    )
    assert result.event.prevention_sha is None


def bf_pair():
    """Synthetic byte partitions and two active vocabulary entries, no model call."""
    import numpy as np

    from scenesmith.scene_expert.qwen4 import binding_v2 as b
    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    bf = l.bf
    policy = l.Policy(
        revision=bf.REVISION,
        index=bf.INDEX_SHA,
        role=bf.DESIGNER,
        parent=h("adapter0"),
        processor=h("processor"),
        sampling=h("sampling"),
    )
    history = ((h("call"), h("receipt"), h("reobservation")),)
    plan = trial(policy=policy.pin, history=l.contract.digest(history))
    src = f.component(plan.roster[-1], "synthetic")
    o = plan.observations[0]
    pre = o.pre
    header = b"<tool_call>\n<function=add_furniture_to_scene_tool>\n"

    def field(k, v):
        return b"<parameter=" + k + b">\n" + v + b"\n</parameter>\n"

    body = (
        header
        + field(b"asset_id", b"seat")
        + field(b"x", b"-12.5")
        + field(b"y", b"2")
        + b"</function>\n</tool_call>"
    )
    pieces = tuple(re.findall(rb"seat|12|.", body, re.DOTALL))
    ids = tuple(
        encode(v)[0] if v == b"seat" else 1000 + v[0] if len(v) == 1 else 2000
        for v in pieces
    )
    ctx = bf.PairIdentity(
        origin="synthetic",
        revision=bf.REVISION,
        index_sha=bf.INDEX_SHA,
        role=bf.DESIGNER,
        family_sha=src.family_sha,
        parent_house_sha=src.parent_house_sha,
        purpose="R-reference",
        turn=0,
        library_sha=plan.bank.pin,
        state_sha=pre.observation_sha,
        budget_sha=pre.budget_sha,
        instance_sha=pre.instances_sha,
        policy_sha=policy.pin,
        adapter_sha=policy.parent,
        sampling_sha=policy.sampling,
        processor_sha=policy.processor,
        history=history,
        raw=body,
        pieces=pieces,
        reply_ids=ids,
        registry_sha=o.registry.pin,
        assets=frozenset({"seat"}),
        observed=True,
        terminal=b"",
        approved=frozenset({"x"}),
    )
    ticket = l.Ticket(
        purpose="synthetic",
        trial=plan.pin,
        policy=policy,
        library=plan.bank.pin,
        code=h("code"),
        batch=(ctx.fingerprint(),),
    )

    def stream(name):
        card = api.visible("joint") if name == "teacher" else b""
        wire = c.PROGRAM + card + b"images"
        tok = encode(c.PROGRAM) + encode(card)
        n = len(tok)
        snap = l.add_gate.AddSnapshot(
            role="furniture/designer",
            observed_version=7,
            current_version=7,
            assets=(encode(b"seat"),),
            registry_sha=o.registry.pin,
            tokenizer_sha=l.add_gate.TOKENIZER,
        )
        tr = b.Trace(
            origin="synthetic",
            stream=name,
            role=bf.DESIGNER,
            policy_sha=policy.pin,
            controller_sha=h("controller"),
            tools_sha=pre.tools_sha,
            history_sha=pre.history_sha,
            cache_sha=h(name),
            observation=snap,
            wire=wire,
            wire_sha=digest(wire),
            byte_offset=len(c.PROGRAM),
            card=card,
            token_offset=len(encode(c.PROGRAM)),
            inserted=encode(card),
            prompt=tok + (None, None),
            coordinates=tuple((i, i, i) for i in range(n + 2)),
            views=tuple(
                b.Span(image_sha=m, start=n + j, end=n + j + 1)
                for j, m in enumerate(pre.images)
            ),
            reply=ctx.reply_ids,
            clipped=False,
        )

        def row(i):
            a = np.full(bf.V, -1000.0, dtype=np.float32)
            a[:2] = [np.log(3.0) if card else 0.0, 0.0]
            return bf.ScoreRow(i, n + 2 + i - 1, bf.prefix_pin(tr, ctx, i), a.copy(), a)

        return bf.ScoreStream(tr, ctx, tuple(row(i) for i in ctx.mask()))

    return plan, ticket, ((stream("student"), stream("teacher")),)


def test_f2_measure_and_drift():
    import math
    from dataclasses import replace

    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    p, t, pairs = bf_pair()
    proof = l.evaluate(p, t, t.pin, pairs, encode)
    assert len(proof.weights) == 4
    assert sum(x["approved"] for x in proof.coverage) == 1
    assert sum(x["legacy"] for x in proof.coverage) == 0
    assert proof.loss == pytest.approx(
        0.75 * math.log(1.5) + 0.25 * math.log(0.5), abs=1e-6
    )

    def item(fam, r, k, idx):
        return l.Decision(fam, r, 0, k, idx)

    w = l.weights(
        (
            item("a", "r", "x", (1, 2)),
            item("a", "r", "y", (3,)),
            item("a", "s", "asset", (0,)),
            item("b", "t", "x", (3,)),
        )
    )
    assert list(w.values()) == [1 / 16, 1 / 16, 1 / 8, 1 / 4, 1 / 2]
    assert not l.weights(())
    s, teacher = pairs[0]
    for key in (
        "library_sha",
        "instance_sha",
        "state_sha",
        "policy_sha",
        "sampling_sha",
        "adapter_sha",
        "processor_sha",
        "budget_sha",
        "family_sha",
        "parent_house_sha",
    ):
        ctx = edit(s.identity, **{key: h("drift")})
        altered = edit(t, batch=(ctx.fingerprint(),))
        with pytest.raises(ValueError):
            l.evaluate(
                p,
                altered,
                altered.pin,
                ((replace(s, identity=ctx), replace(teacher, identity=ctx)),),
                encode,
            )
    for change in (
        {"role": "critic"},
        {"revision": "GGUF"},
        {"history": s.identity.history * 2},
    ):
        with pytest.raises(ValueError):
            edit(s.identity, **change)
    with pytest.raises(ValueError):
        l.evaluate(
            p,
            t,
            t.pin,
            (
                (
                    s,
                    replace(
                        teacher,
                        rows=(replace(teacher.rows[0], causal=0), *teacher.rows[1:]),
                    ),
                ),
            ),
            encode,
        )
    with pytest.raises(ValueError):
        l.evaluate(
            p, t, t.pin, ((s, replace(teacher, rows=teacher.rows[:-1])),), encode
        )
    with pytest.raises(ValueError):
        l.evaluate(
            p,
            t,
            t.pin,
            ((s, replace(teacher, trace=edit(teacher.trace, history_sha=h("lost")))),),
            encode,
        )
    with pytest.raises(ValueError):
        l.evaluate(
            p,
            t,
            t.pin,
            (
                (
                    s,
                    replace(
                        teacher,
                        trace=edit(teacher.trace, views=teacher.trace.views[::-1]),
                    ),
                ),
            ),
            encode,
        )
    with pytest.raises(ValueError):
        l.evaluate(trial(), t, t.pin, pairs, encode)


def test_f2_candidate_and_validation(tmp_path):
    import subprocess
    import sys

    import numpy as np

    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    p, t, pairs = bf_pair()
    proof = l.evaluate(p, t, t.pin, pairs, encode)
    bf = l.bf
    # Manufactured test factors, no optimization. Project into two synthetic logits.
    data = np.ones(bf.validate_targets(bf.TARGETS), dtype="<f4").tobytes()
    pin = bf.adapter_pin(data, t.policy.parent)
    model = bf.Adapter(data, parent=t.policy.parent, pin=pin)

    def score(model, s, i):
        out = next(r.forced.copy() for r in s.rows if r.i == i)
        runtime = bf.SerialRuntime(t.policy.parent)
        x = np.zeros(2048, np.float32)
        x[0] = np.log(2) / 16
        with runtime.turn(bf.DESIGNER, model, expected=pin) as (apply, _cache):
            out[0] += apply(next(iter(bf.TARGETS)), x, np.zeros(8192, np.float32))[0]
        return out

    after = l.check_fit(proof, model, pairs, score)
    assert 0 < after < proof.loss
    note = l.Candidate(
        ticket=t.pin,
        baseline=proof.score_pin,
        adapter=pin,
        after=after,
        b_gradients=(1.0, 1.0, 1.0, 1.0),
        base_frozen=True,
        isolated=True,
        protected=True,
    )

    def consume(path, note, raw=data):
        return l.consume(
            path, proof, note, raw, expected=note.pin, pairs=pairs, score=score
        )

    for k, changes in enumerate(
        (
            {"after": proof.loss},
            {"after": 0.0},
            {"protected": False},
            {"base_frozen": False},
            {"isolated": False},
        )
    ):
        assert consume(tmp_path / str(k), edit(note, **changes)) == "ROLLBACK"
    assert consume(tmp_path / "zero", edit(note, b_gradients=(0.0,) * 4)) == "NO_UPDATE"
    assert consume(tmp_path / "bad", note, data[:-1]) == "ROLLBACK"
    assert consume(tmp_path, note) == "REFERENCE_ONLY"
    with pytest.raises(FileExistsError):
        consume(tmp_path, note)
    # A distinct interpreter must reload exactly once and cannot claim it again.
    code = """import sys
from pathlib import Path
from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l
root=Path(sys.argv[1])
ticket=l.Ticket.decode((root/sys.argv[2]/'ticket').read_bytes())
if l.reload_reference(root,ticket,sys.argv[3]).pin!=sys.argv[4]:raise SystemExit(3)
try:l.claim_once(root,ticket.key,ticket.pin)
except FileExistsError:raise SystemExit(0)
raise SystemExit(4)
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path), t.key, note.pin, pin],
        check=True,
        timeout=40,
    )
    obs = observation("V")
    obs = edit(obs, pre=edit(obs.pre, policy_sha=t.policy.pin))

    def validate(arms):
        return l.validation(
            tmp_path,
            t,
            note.pin,
            p,
            assignment("V"),
            obs,
            BUDGET,
            b"base\nimages",
            5,
            arms,
            tuple(a.pin for a in arms),
        )

    arms = tuple(
        l.VArm(
            source=assignment("V").pin,
            job=job("v" + str(i)),
            receipt=h("exec" + str(i)),
            adapter=t.policy.parent if i % 2 == 0 else pin,
            library=None if i < 2 else t.library,
            pre=obs.pin,
            sent=c.inject(
                b"base\nimages", 5, "M" if i >= 2 else "P", api.visible("joint")
            ),
            trace=trace(obs, x=1 + i, y="0111"[i]),
            cost=BUDGET,
            started=50 + 2 * i,
            finished=51 + 2 * i,
        )
        for i in range(4)
    )
    result = validate(arms)
    assert result["status"] == "READ_ONLY" and result["delivery"]["off"] == 1
    assert (
        result["immediate"]["old_memory"] == 1 and result["delivery"]["new_memory"] == 0
    )
    with pytest.raises(ValueError):
        validate((*arms[:3], arms[0]))
    with pytest.raises(ValueError):
        validate((arms[1], arms[0], *arms[2:]))
    harmed = edit(arms[-1], trace=edit(trace(obs, harm=True), delivery=None))
    assert validate((*arms[:3], harmed))["status"] == "STOP_HARM"
    with pytest.raises(ValueError):
        l.reload_reference(tmp_path, edit(t, batch=(h("new"),)), note.pin)


def test_f2_zero_signal_and_cli_rejections(monkeypatch, tmp_path):
    import sys
    from dataclasses import replace

    import numpy as np

    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    p, t, pairs = bf_pair()
    s, teacher = pairs[0]
    zeros = replace(
        teacher,
        rows=tuple(
            replace(r, forced=x.forced.copy(), incremental=x.forced.copy())
            for x, r in zip(s.rows, teacher.rows, strict=True)
        ),
    )
    proof = l.evaluate(p, t, t.pin, ((s, zeros),), encode)
    assert proof.loss == 0
    invalid = np.full(l.bf.V, np.nan, np.float32)
    with pytest.raises(ValueError):
        l.evaluate(
            p,
            t,
            t.pin,
            (
                (
                    s,
                    replace(
                        teacher,
                        rows=(
                            replace(teacher.rows[0], forced=invalid),
                            *teacher.rows[1:],
                        ),
                    ),
                ),
            ),
            encode,
        )
    with pytest.raises(ValueError):
        l.evaluate(
            p,
            t,
            t.pin,
            (
                (
                    s,
                    replace(
                        teacher, trace=edit(teacher.trace, cache_sha=s.trace.cache_sha)
                    ),
                ),
            ),
            encode,
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ACP_JOB_UID", raising=False)
    for kind in ("f1_d", "f1_c_n", "f1_r", "f1_update", "f1_v_1on", "f1_r2"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "entry",
                kind,
                "no_job",
                "control/PLAN.json",
                "control/APPROVAL.json",
                "control/ALLOCATION.json",
            ],
        )
        assert e.main() == 2
    assert not (tmp_path / "outputs").exists()


def test_f2_recheck_action_scope():
    p = trial()
    cal = p.calibration
    a = cal.arms[3]
    t = a.trace
    wrong = edit(t, origin="controller")
    r = c.qualify(edit(cal, arms=(*cal.arms[:3], edit(a, trace=wrong))), p.bank, encode)
    assert r.delivery == "1111" and not r.native[3] and not r.parameters
    immediate = edit(
        t.immediate,
        reads=tuple(
            edit(x, guards=edit(x.guards, collision=False)) for x in t.immediate.reads
        ),
    )
    interrupted = edit(
        a, trace=edit(t, immediate=immediate, delivery=None), missing="interrupted"
    )
    q = c.qualify(edit(cal, arms=(*cal.arms[:3], interrupted)), p.bank, encode)
    assert q.verdict.status == "STOP_HARM" and not q.parameters
    # Local gains against P on x and against Z on y do not identify a shared label.
    z = cal.arms[2]
    baseline = trace(cal.registration.observations[0], x=2)
    calls = json.loads(baseline.proposal)
    calls[0]["function"]["arguments"]["y"] = 4
    results = json.loads(baseline.receipts)
    results[0]["output"]["position"]["y"] = 4
    changed = edit(
        baseline,
        proposal=raw(calls),
        dispatch=raw(calls),
        receipts=raw(results),
        immediate=edit(baseline.immediate, pose=edit(baseline.immediate.pose, y=4)),
        delivery=edit(baseline.delivery, pose=edit(baseline.delivery.pose, y=4)),
    )
    q = c.qualify(
        edit(cal, arms=(*cal.arms[:2], edit(z, trace=changed), a)), p.bank, encode
    )
    assert q.verdict.status == "QUALIFY_LOCAL" and not q.parameters
