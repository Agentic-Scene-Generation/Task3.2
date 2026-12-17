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
    return f.Observation(
        pre=p,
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
) -> c.Trial:
    w = donor()
    rev = review(w, h("root"))
    bank = f.snapshot(w, rev, rev.pin)
    obs = observation("C")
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

    r = observation("R").pre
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
        observations=(observation("R"),),
        inputs=(
            c.Input(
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
            plan.bank, reg.source, (edit(obs, pre=edit(obs.pre, kind="access")),)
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

    from scenesmith.scene_expert.qwen4 import designer_feedback, designer_session
    from scenesmith.scene_expert.qwen4.observation import VIEWS
    from scenesmith.scene_expert.slow_memory.demonstration_cli import pack
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    plan, _, _ = cold_fixtures()
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "outputs" / "scenersi" / plan.job.run
    private = dest / "private"
    private.mkdir(parents=True)
    cap = e.ColdCapture(plan, private, time.time_ns() + 10**10)
    session = designer_session.DesignerSession("decision", "synthetic", initial=True)
    obs = observation("D")
    obs = edit(obs, pre=edit(obs.pre, template_sha=e.contract.TEMPLATE_SHA))
    t = actual_add(obs)
    session.state = "sent"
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
    session.intent = SimpleNamespace(
        template_sha256=obs.pre.template_sha,
        tools_sha256=obs.pre.tools_sha,
        images=tuple((1, i, x) for i, x in enumerate(obs.pre.images)),
    )
    monkeypatch.setattr(session, "_current", lambda: True)
    monkeypatch.setattr(designer_feedback, "check_intent", lambda *a: None)
    cap.sent(session, obs, b"synthetic")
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
        return json.loads(t.receipts)[0]["output"]

    tool = session.wrap(cap.watch(Tool(f.ADD, handler)))
    asyncio.run(
        tool.on_invoke_tool(
            SimpleNamespace(tool_call_id="call"), calls[0]["function"]["arguments"]
        )
    )
    cap.returned(session, reply, t.immediate)
    w = cap.finish({0: (t.delivery, ())})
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
