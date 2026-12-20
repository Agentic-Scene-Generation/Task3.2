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
        instances_sha=f.view_pin(
            (), h("public" + role), 7, reg.pin, (h("top" + role), h("side" + role))
        ),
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
    obs: f.Observation,
    x: int = 1,
    y: str = "1",
    slots: str = "a",
    harm: bool = False,
    call_id: str = "call",
) -> f.Trace:
    args = {"asset_id": "seat", "x": x, "y": 2}
    proposal = raw([{"id": call_id, "function": {"name": f.ADD, "arguments": args}}])
    receipts = raw(
        [
            {
                "tool_call_id": call_id,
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
        state = h(obs.pin + str(x))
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
    cross: bool = False,
    native=None,
) -> c.Trial:
    w = native[1] if native else donor()
    offset = w.completed - 10
    if policy and not native:
        o = w.observations[0]
        o = edit(
            o,
            pre=edit(
                o.pre,
                policy_sha=h("pure Q8") if cross else policy,
                template_sha=c.contract.TEMPLATE_SHA if cross else c.bf.EFFECTIVE_SHA,
            ),
        )
        w = edit(w, observations=(o,), traces=(trace(o, slots="ab"),))
    rev = review(w, h("root"))
    bank = f.snapshot(w, rev, rev.pin)
    obs = observation("C")
    if policy:
        obs = edit(
            obs,
            pre=edit(
                obs.pre,
                policy_sha=policy,
                template_sha=c.bf.EFFECTIVE_SHA,
                tools_sha=w.observations[0].pre.tools_sha,
            ),
        )
    source = f.component(assignment("C"), "synthetic")
    # Synthetic rooms have fixed, independently checkable clearance constraints.
    all_centers = ((-3.0, -3.0, 3.0, 5.0),)
    areas = {"a": all_centers, "b": ((1.5, 1.5, 2.5, 2.5),), "c": ()}
    if pattern == ("a", "ab", "a", "ac"):
        areas = {
            "a": all_centers,
            "b": ((0.5, 1.5, 1.5, 2.5),),
            "c": ((1.5, 1.5, 2.5, 2.5),),
        }
    elif pattern in (("ac", "a", "a", "ab"), ("abc", "a", "a", "ab")):
        # N is at x=-1. M moves to x=2 and loses c, even if counts tie.
        native_cell = ((-1.4, 1.5, -0.6, 2.5),)
        areas["c"] = native_cell
        if "b" in pattern[0]:
            areas["b"] += native_cell
    elif pattern == ("", "", "", ""):
        areas = {k: () for k in "abc"}
    fit = c.Feasibility(
        kind="synthetic-translation-v1",
        frame=obs.pre.observation_sha,
        obligation=obs.pre.obligation_sha,
        tolerance=obs.witnesses.tolerance_sha,
        asset="seat",
        readers=(h("one"), h("two")),
        cells=tuple(sorted((h(k), v) for k, v in areas.items())),
    )
    witnesses = edit(obs.witnesses, generator_sha=fit.pin)
    obs = edit(
        obs,
        witnesses=witnesses,
        pre=edit(obs.pre, witnesses_sha=digest(witnesses.encode())),
    )
    reg = c.prepare(
        bank,
        source,
        (obs,),
        BUDGET,
        b"base\nimages",
        5,
        offset + 13,
        h("cpu-codec"),
        encode,
        fit,
    )
    arms = tuple(
        c.Arm(
            arm=k,
            job=job(k),
            start=offset + 14 + i * 2,
            end=offset + 15 + i * 2,
            pre=obs.pin,
            cache=h("cache" + k),
            session=h("session" + k),
            rng=h("rng" + k),
            log=h("log" + k),
            sent=c.inject(reg.original, reg.offset, k, api.visible("joint")),
            trace=trace(
                obs,
                (-1, 1, 0, 2 if changed else 1)[i],
                y[i],
                pattern[i],
                harm and k == "M",
                call_id="call" + k,
            ),
            cost=BUDGET,
            missing=None,
        )
        for i, k in enumerate(c.ARMS)
    )
    cal = c.Calibration(registration=reg, arms=arms, completed=offset + 23)
    from scenesmith.scene_expert.slow_memory.opsd.schema import Prompt

    student = observation("R")
    if policy:
        student = edit(
            student,
            pre=edit(
                student.pre,
                policy_sha=policy,
                history_sha=history,
                template_sha=c.bf.EFFECTIVE_SHA,
                tools_sha=w.observations[0].pre.tools_sha,
            ),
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
        roster=(
            native[0].assignment if native else assignment("D"),
            assignment("C"),
            assignment("R"),
        ),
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
        start=offset + 24,
        expiry=offset + 200,
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_cold_donor_never_credits_a_mixed_reply(reverse: bool) -> None:
    """Read the original receipts but keep a mixed edit out of the D bank."""
    window = donor()
    tr = window.traces[0]
    calls = json.loads(tr.proposal)
    results = json.loads(tr.receipts)
    calls.append(
        {"id": "read", "function": {"name": "get_current_scene_state", "arguments": {}}}
    )
    results.append({"tool_call_id": "read", "output": "{}"})
    if reverse:
        calls.reverse()
        results.reverse()
    mixed = edit(tr, proposal=raw(calls), dispatch=raw(calls), receipts=raw(results))
    assert mixed.action(window.observations[0]) is not None
    invalid = edit(window, traces=(mixed,))
    assert f.extract(invalid).rejected == ((0, "unattributed"),)
    assert f.audit_use(invalid).status == "NO_EVENT"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("list_available_assets", f.ADD),
        (f.ADD, "get_current_scene_state"),
        (f.ADD, "move_furniture_tool"),
    ],
)
def test_cold_rejects_mixed_edit_before_any_callback(tmp_path, first, second) -> None:
    """Keep the first attempt but dispatch no part of an invalid tool batch."""
    import asyncio
    import time
    from types import SimpleNamespace

    from agents import FunctionTool

    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    async def unexpected(ctx, args):
        pytest.fail("invalid batch reached a tool")

    plan, _, _ = cold_fixtures()
    capture = e.ColdCapture(plan, tmp_path, time.time_ns() + 60 * 10**9, rehearsal=True)
    capture.requests.add("active")
    capture.active = SimpleNamespace(
        started={"one", "two"},
        calls={"one": (first, "{}"), "two": (second, "{}")},
        previous=h("mixed"),
    )
    for cid, name in (("one", first), ("two", second)):
        tool = FunctionTool(
            name=name,
            description="Synthetic callback",
            params_json_schema={"type": "object", "properties": {}},
            on_invoke_tool=unexpected,
        )
        wrapped = capture.watch(tool)
        with pytest.raises(ValueError, match="D mutation must be the only call"):
            asyncio.run(wrapped.on_invoke_tool(SimpleNamespace(tool_call_id=cid), "{}"))
    assert not capture.calls and not tuple(tmp_path.glob("*.callback"))
    attempt = json.loads((tmp_path / "attempt.json").read_bytes())
    assert attempt["turn"] == 0 and attempt["reason"] == "REJECTED"
    assert attempt["response_sha256"] == h("mixed")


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
        ("1111", ("a", "a", "a", "ab"), False, False, "UNKNOWN"),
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


@pytest.mark.parametrize(
    "outcomes,original,legacy,report",
    [
        ("1111", "ac", "QUALIFY_LOCAL", "TRADEOFF"),
        ("1111", "abc", "QUALIFY_LOCAL", "TRADEOFF"),
        ("1011", "ac", "QUALIFY_LOCAL", "UNKNOWN"),
        ("1001", "ac", "QUALIFY_RESCUE", "UNKNOWN"),
        ("0001", "ac", "QUALIFY_RESCUE", "UNKNOWN"),
    ],
)
def test_teaching_rejects_loss_of_original_choices(
    outcomes: str, original: str, legacy: str, report: str
) -> None:
    from scenesmith.scene_expert.slow_memory.opsd import c_members

    plan = trial(outcomes, (original, "a", "a", "ab"))
    audit = c_members.compare(plan.calibration, plan.bank, encode)
    assert plan.qualification.verdict.status == audit.legacy == legacy
    assert audit.member_status == report
    with pytest.raises(ValueError, match="native choice loss"):
        c.approve_v2(plan, plan.pin, encode)


def test_teaching_requires_a_native_baseline() -> None:
    plan = trial()
    first, *others = plan.calibration.arms
    first = edit(first, trace=edit(first.trace, origin="controller"))
    cal = edit(plan.calibration, arms=(first, *others))
    q = c.qualify(cal, plan.bank, encode)
    assert q.verdict.status == "QUALIFY_LOCAL"
    modified = edit(plan, calibration=cal, qualification=q)
    with pytest.raises(ValueError, match="non-native calibration"):
        c.approve_v2(modified, modified.pin, encode)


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
    late = edit(t, delivery=edit(d, version=10))
    assert not accept(late)
    with pytest.raises(ValueError):
        f.Write(version=9, call_id="missing", affected=())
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
        schema_id="scenersi.f2.cold.2",
        visit=h("visit"),
        channel="base",
        prompt=h("taskD"),
        rendered=h("rendered"),
        provider=h("provider"),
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


def sdk_visit(
    tmp_path,
    case="control",
    *,
    native=False,
    sequence=None,
    release=False,
    asset_root=None,
    prefix=None,
    original="A seat near a table.",
):
    """A three-turn real SDK rehearsal. All world and model inputs are synthetic."""
    import asyncio
    import time
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    import httpx
    import numpy as np
    from agents import (
        Agent,
        FunctionTool,
        ModelSettings,
        OpenAIChatCompletionsModel,
        RunConfig,
    )
    from agents.tool import ToolOutputImage, ToolOutputText
    from openai import AsyncOpenAI
    from PIL import Image

    from control import d_native
    from scenesmith.scene_expert import natural_visit
    from scenesmith.scene_expert.qwen4 import designer_intent as di
    from scenesmith.scene_expert.qwen4 import designer_session, visit
    from scenesmith.scene_expert.qwen4 import observation as vision
    from scenesmith.scene_expert.slow_memory import repair_boundaries, repair_policy
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    plan, _, _ = cold_fixtures()

    instructions = "Use the public furniture tools."
    text = "Design the room. " + original
    inventory = ({"id": "seat", "name": "fixture"},)
    if not native:
        text += "\n" + json.dumps(inventory)
    private = tmp_path / "outputs" / "scenersi" / plan.job.run / "private"
    if not release:
        private.mkdir(parents=True)
    else:
        assert native and asset_root == tmp_path / "private"
        asset_root.mkdir(parents=True)
    scene = SimpleNamespace(objects={}, content_hash=lambda: "fixture-room")
    pixels = tmp_path / "pixels"
    pixels.mkdir()
    for idx, view in enumerate(vision.VIEWS):
        Image.new("RGB", (1536, 1536), (40 + idx, 108, 22)).save(
            pixels / (view + ".png")
        )

    async def look(ctx, args):
        assert args == "{}"
        if case == "new_view" and ctx.tool_call_id != "look":
            Image.new("RGB", (1536, 1536), (3, 12, 22)).save(
                pixels / (vision.VIEWS[0] + ".png")
            )
        urls = vision.CAPTURE.get()(pixels)
        return [
            *(ToolOutputImage(image_url=url) for url in urls),
            ToolOutputText(text="views recorded"),
        ]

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
            asset_id="seat",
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
            object_id="wrong" if case == "wrong" else "new",
            position=dto["Position3D"](*matrix[:3, 3]),
            rotation=dto["Rotation3D"](
                0.0, 0.0, math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
            ),
            has_geometry=True,
        ).to_json()

    def tool(name, fn, properties):
        return FunctionTool(
            name=name,
            description=name,
            params_json_schema={
                "type": "object",
                "properties": properties,
                "required": [k for k in properties if k != "yaw"],
                "additionalProperties": False,
            },
            strict_json_schema=False,
            on_invoke_tool=fn,
        )

    tools = [
        tool("observe_scene", look, {}),
        tool(
            f.ADD,
            handler,
            {
                "asset_id": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "yaw": {"type": "number"},
            },
        ),
    ]
    intent = di.freeze_sdk_turn(
        designer_session.initial_messages(
            instructions, [{"role": "user", "content": text}]
        ),
        tools,
    )
    policy = {
        "schema": repair_policy.SCHEMA,
        "base_model": visit.ALIAS,
        "condition": "base",
        "base_sha256": visit.BUNDLE_SHA,
        "fast_sha256": h("empty"),
        "processor_sha256": h("proc"),
    }
    task = plan.assignment.task
    target = {
        "namespace": task.namespace,
        "case_id": task.case,
        "raw_row_sha256": task.raw_row,
        "family": task.family,
        "prompt_sha256": h(original),
        "geometry_source": "fresh_text",
    }
    semantics = {
        "spans": ["seat near a table"],
        "predicate": {
            "stage": "furniture",
            "relation": "near",
            "strength": "hard",
            "source": "explicit_prompt",
            "subjects": {"category": "seat", "count": 1},
            "targets": {"category": "table", "count": 1},
            "groups": [],
        },
    }
    repair = {
        "schema": repair_boundaries.SCHEMA,
        "template_sha256": h("processor-template"),
        "prompt_sha256": h(original),
        "constraints": {"pair": "furniture"},
        "protections": ["seat"],
        "semantics": {"pair": semantics},
    }
    mapping = {
        "gguf_bundle_sha256": visit.BUNDLE_SHA,
        "processor_sha256": h("proc"),
        "template_sha256": visit.TEMPLATE_SHA,
        "processor_template_sha256": repair["template_sha256"],
        "base_source_sha256": h("test source"),
    }
    spec = {
        "schema": visit.VERSION,
        "profile": visit.profile(),
        "views": ["top", "side"],
        "render": {"engine": "EEVEE", "pixels": 1536, "samples": 4},
        "stage_budget": natural_visit.baseline_stage_budget(),
        "attempts": 1,
        "training": False,
        "mapping": mapping,
    }
    inner = raw(
        {
            "q4_visit": spec,
            "target": target,
            "policy_content_sha256": natural_visit.row_sha256(policy),
            "arm_order": ["base"],
            "assignment_id": plan.assignment.pin,
            "attempt_id": plan.job.run,
            "purpose": "natural_first_visit",
            "training_authorized": False,
            "f2_use": "D_candidate_only",
            "repair_observation": repair,
            "fast_condition": "cold_empty",
        }
    )
    data = raw({"visit": inner.decode(), "policy": policy})
    plan = edit(
        plan,
        prompt=h(original),
        policy=natural_visit.row_sha256(policy),
        visit=digest(inner),
        inputs=digest(data),
        rendered=intent.messages_sha256,
        tools=intent.tools_sha256,
        budget=edit(
            BUDGET,
            calls=12 if prefix else (6 if sequence is not None else 3),
            milliseconds=60000,
        ),
    )
    cap = e.ColdCapture(plan, private, time.time_ns() + 60 * 10**9, rehearsal=True)
    sent = []

    def transport(req):
        idx = len(sent)
        sent.append(req.content)
        if idx == 1 and case == "receipt":
            # Swap the sealed application request after dispatch, before receive.
            rid = req.extensions["q4_dispatch"]["request_id"]
            path = (
                private / "application_dispatch" / task.case / (rid + ".dispatch.json")
            )
            path.write_bytes(
                raw({**json.loads(path.read_bytes()), "worker_uid": "foreign"})
            )
        if case == "interrupt" and idx == 1:
            raise httpx.ReadError("synthetic interruption")
        message = {"role": "assistant"}
        steps = sequence if sequence is not None else ("look", "add")
        if idx < len(steps):
            ops = []
            for j, op in enumerate(steps[idx].split("+")):
                name, args, cid = {
                    "seat0": (
                        f.ADD,
                        {"asset_id": "seat", "x": -1.3, "y": 2.0, "yaw": 180.0},
                        "first_seat",
                    ),
                    "lamp": (
                        f.ADD,
                        {"asset_id": "lamp", "x": 0, "y": -2},
                        "placed_lamp",
                    ),
                    "table0": (
                        f.ADD,
                        {"asset_id": "table", "x": -0.15, "y": 2.0},
                        "first_table",
                    ),
                    "look": ("observe_scene", {}, "look"),
                    "list": ("list_available_assets", {}, "list"),
                    "add": (f.ADD, {"x": 1, "y": 2, "asset_id": "seat"}, "call"),
                    "fail": (f.ADD, {"x": 50, "y": 2, "asset_id": "seat"}, "fail"),
                }[op]
                if op in steps[:idx] or j:
                    cid += f"_{idx}_{j}"
                ops.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                )
            message.update(tool_calls=ops)
        else:
            message.update(content="Finished.")
        return httpx.Response(
            200,
            json={
                "id": "test-" + str(idx),
                "model": visit.ALIAS,
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if idx < len(steps) else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 24,
                    "completion_tokens": 10,
                    "total_tokens": 34,
                },
            },
        )

    endpoint = "https://offline.invalid/v1"

    @asynccontextmanager
    async def designer(source, hooks):
        assert source == original
        async with httpx.AsyncClient(
            event_hooks=hooks, transport=httpx.MockTransport(transport), trust_env=False
        ) as http:
            client = AsyncOpenAI(
                api_key="unused-offline",
                base_url=endpoint,
                http_client=http,
                max_retries=0,
            )
            model = OpenAIChatCompletionsModel(visit.ALIAS, client)
            settings = ModelSettings(
                extra_body=di.chat_template_kwargs_from_effort(
                    di.effort("furniture", "designer"), visit.ALIAS
                )
            )
            agent = Agent(
                name="Designer",
                instructions=instructions,
                model=visit.ALIAS,
                tools=tools,
                model_settings=settings,
            )
            config = RunConfig(
                model=visit.ALIAS,
                model_provider=SimpleNamespace(get_model=lambda n: model),
                tracing_disabled=True,
            )
            yield config, {"starting_agent": agent, "input": text, "max_turns": 3}

    def observe(snap, live, index, *, request, listed):
        assert listed and request
        obs = observation("D")
        reg = edit(obs.registry, version=snap.version)
        images = tuple(row["sha256"] for row in live["views"])
        state = f.view_pin(
            snap.ids, snap.state, snap.version, reg.pin, images, snap.pin
        )
        ctx = edit(
            obs.pre.context,
            views=tuple(
                edit(v, scene_version=snap.version, state_sha=state, image_sha=img)
                for v, img in zip(obs.pre.context.views, images, strict=True)
            ),
        )
        p = edit(
            obs.pre,
            prompt_sha=h("other") if case == "prompt" else h(original),
            opportunity=index + int(case == "skip"),
            assets_sha=reg.pin,
            template_sha=visit.TEMPLATE_SHA,
            policy_sha=plan.policy,
            tools_sha=plan.tools,
            images=images,
            observation_sha=snap.state,
            instances_sha=state,
            scene_version=snap.version,
            context=ctx,
            budget_sha=plan.budget.pin,
        )
        return edit(
            obs,
            pre=p,
            instances=snap.ids,
            geometry=snap.pin,
            current=snap.version,
            registry=reg,
        )

    def poses(blob):
        import math

        table = {}
        for obj in e.Snapshot.decode(blob).objects:
            m = obj.matrix
            table[obj.identity] = f.Measured(
                asset_id=obj.asset,
                x=m[3],
                y=m[7],
                z=m[11],
                roll=0.0,
                pitch=0.0,
                yaw=math.degrees(math.atan2(m[4], m[0])),
            )
        return table

    def reading(author, state, ok):
        return f.Reading(
            reader=author,
            state=state,
            target=ok,
            retained=ok,
            survivors=(h("a"),),
            guards=f.Guards(
                collision=case != "harm",
                support=True,
                passage=True,
                quantity=True,
                constraints=True,
            ),
        )

    def one(blob, phase):
        snap = e.Snapshot.decode(blob)
        return reading(
            h("one"),
            snap.state,
            any(o.asset == "seat" and 0 < o.matrix[3] < 2 for o in snap.objects),
        )

    def two(blob, phase):
        if case == "missing":
            return None
        doc = json.loads(blob)
        chairs = [r for r in doc["objects"] if r["asset"] == "seat"]
        return reading(
            h("two"),
            doc["state"],
            len(chairs) == 1 and abs(chairs[0]["matrix"][3] - 1) < 1,
        )

    async def deliver(record):
        if case in ("noop", "duplicate", "gap"):
            record(
                "call" if case == "duplicate" else "unchanged",
                3 if case == "gap" else 2,
            )
        if case in ("extra", "delete"):
            scene.objects["extra"] = SimpleNamespace(
                object_id="extra",
                asset_id="lamp",
                scale_factor=1.0,
                transform=SimpleNamespace(GetAsMatrix4=lambda: np.eye(4)),
            )
            record("later", 2)
            if case == "delete":
                del scene.objects["extra"]
        if case == "move":
            scene.objects["new"].transform.GetAsMatrix4()[0, 3] += 1
        if case == "reverse":
            record("late", 0)

    runtime = SimpleNamespace(
        scene=scene,
        inventory=inventory,
        endpoint=endpoint,
        admission={"records": {"success": [], "failure": []}},
        case=SimpleNamespace(
            scene_id="scene_000",
            artifacts=lambda path: {
                "status": path / "scene_000/status.json",
                "trace": path / "trace",
            },
        ),
        asset=lambda obj: obj.asset_id,
        designer=designer,
        observe=observe,
        readers={h("one"): one, h("two"): two},
        poses=poses,
        deliver=deliver,
    )
    if case == "uid":
        original_bind = cap.bind

        def crossed(source, row, asset):
            return original_bind(source, {**row, "job_uid": "other"}, asset)

        cap.bind = crossed
    if case == "plan":
        cap.plan = edit(plan, visit=h("unrelated"))
    if case == "task":
        cap.plan = edit(
            plan, assignment=edit(plan.assignment, task=edit(task, case="105"))
        )
    if case == "rendered":
        cap.plan = edit(plan, rendered=h("other"))
    if native:
        runtime, data = _native_site(
            asset_root or tmp_path,
            cap,
            data,
            original,
            instructions,
            text,
            tools[0],
            httpx.MockTransport(transport),
            case,
            initial=sequence is None or case == "initial",
            paired=bool(release or prefix),
            empty=prefix is not None,
        )
    if prefix is not None:
        return prefix(cap, runtime, data, sent)
    if release:
        return _release_fixture(
            tmp_path,
            cap.plan,
            original,
            data,
            runtime,
            sent,
            fault=None if release is True else release,
        )
    deliveries = asyncio.run(d_native.exercise(cap, original, data, runtime))
    if case == "ghost":
        deliveries[0] = (edit(deliveries[0][0], instances=("new", "not_in_scene")), ())
    if case.startswith("late_"):
        # After callbacks, before credit. Only ever corrupt this test's temp files.
        target = {
            "late_reader": next(private.glob("0.instant.*.json")),
            "late_reply": next((private / "repair_wire").rglob("*.response.json")),
            "late_receipt": next(
                (private / "application_dispatch").rglob("*.response.json")
            ),
            "late_scene": private / "scene.0.json",
            "late_callback": private / "1.0.callback",
        }[case]
        target.write_bytes(b"{}")
    window = cap.finish(deliveries)
    if sequence is None:
        assert cap.spent == 30 and len(sent) == 3 and len(window.observations) == 1
    else:
        assert len(sent) == 1 + len(sequence) and cap.spent == 10 * len(sent)
    assert all(
        raw == (private / f"{i}.request").read_bytes() for i, raw in enumerate(sent)
    )
    cap._save("window.json", window.encode())
    result = f.extract(f.Window.decode(window.encode()))
    cap._save("extraction.json", result.encode())
    return cap, window, result


def test_f2_cold_session(tmp_path, monkeypatch):
    """Review only anonymized evidence. Keep synthetic raw data for offline replay."""
    import tarfile

    from scenesmith.scene_expert.slow_memory.demonstration_cli import pack
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    monkeypatch.chdir(tmp_path)
    cap, window, result = sdk_visit(tmp_path)
    plan = cap.plan
    assert window.source.domain == "synthetic"
    dest = cap.private.parent
    assert (
        result.event
        and result.event.instance_id == "new"
        and result.event.call_id == "call"
    )
    assert result.event.prevention_sha is None
    assert (cap.private / "0.receipts").exists() and (
        cap.private / "2.receipts"
    ).read_bytes() == b"[]"
    assert all(
        json.loads((cap.private / f"{i}.dispatch").read_bytes())["arm"] == "base"
        for i in range(3)
    )
    e._d_review(dest / "review", plan, cap, result)
    inventory = (cap.private / "evidence.sha256.json").read_bytes()
    audit = json.loads((dest / "review/audit.json").read_bytes())
    assert digest(inventory) == audit["private_evidence_sha256"]
    for filename, pin in json.loads(inventory).items():
        assert digest((cap.private / filename).read_bytes()) == pin
    pack(dest / "review")
    prefix = (dest / "review").relative_to(tmp_path).as_posix()
    with tarfile.open(dest / "review" / "review.tar.gz") as bundle:
        entries = json.load(bundle.extractfile(prefix + "/manifest.json"))
        assert len(entries) == 7 and len(bundle.getnames()) == 8
        for row in entries:
            assert row["path"].startswith(prefix + "/") and not row["omission"]
            assert digest(bundle.extractfile(row["path"]).read()) == row["sha256"]


def test_f2_synthetic_positive_signature():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    secret = Ed25519PrivateKey.generate()
    public = secret.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    p, a, g = cold_fixtures()
    g = edit(
        g,
        signature_hex=secret.sign(
            f"{g.order}/{g.purpose}/{p.pin}/{a.pin}".encode()
        ).hex(),
    )
    g.verify(public)
    assert e.cold_gate(p, g, a, p.job, 5) == 40
    for bad in (edit(g, plan=h("swap")), edit(g, allocation=h("other"))):
        with pytest.raises(ValueError, match="untrusted"):
            bad.verify(public)
    with pytest.raises(ValueError, match="untrusted"):
        g.verify(bytes(range(32)))


@pytest.mark.parametrize(
    "case,reason",
    [
        ("uid", "foreign visit"),
        ("plan", "changed visit plan"),
        ("task", "foreign D"),
        ("prompt", "cold pre-state"),
        ("skip", "cold pre-state"),
        ("ghost", "scene inventory"),
        ("rendered", "template source"),
        ("reverse", "write order"),
        ("duplicate", "write order"),
        ("gap", "write order"),
        ("move", "unlogged change"),
        ("delete", "unlogged change"),
        ("receipt", "changed dispatch"),
        ("late_reader", "evidence drift"),
        ("late_reply", "evidence drift"),
        ("late_receipt", "evidence drift"),
        ("late_scene", "evidence drift"),
        ("late_callback", "evidence drift"),
        ("harm", "STOP_HARM"),
    ],
)
def test_d_reject(tmp_path, case, reason):
    import openai
    from agents.exceptions import UserError

    with pytest.raises((ValueError, openai.APIConnectionError, UserError)) as caught:
        sdk_visit(tmp_path, case)
    failure = caught.value
    while failure.__cause__ is not None:
        failure = failure.__cause__
    assert isinstance(failure, ValueError) and reason in str(failure)


@pytest.mark.parametrize(
    "case,expected",
    [
        ("extra", "first_placement"),
        ("noop", "first_placement"),
        ("wrong", "UNKNOWN"),
        ("missing", "UNKNOWN"),
    ],
)
def test_d_receipt_and_inventory(tmp_path, case, expected):
    cap, window, result = sdk_visit(tmp_path, case)
    assert window.source.domain == "synthetic" and result.status == expected
    if case == "extra":
        assert window.traces[0].subsequent[0].affected == ("extra",)
        assert set(window.traces[0].delivery.instances) == {"extra", "new"}
        obs = window.observations[0]
        with pytest.raises(ValueError, match="unbound public"):
            edit(obs, pre=edit(obs.pre, observation_sha=h("state2")))
        with pytest.raises(ValueError, match="unbound public"):
            edit(obs, geometry=h("reused"))
        with pytest.raises(ValueError, match="foreign translation"):
            from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

            last = window.traces[0].delivery
            e._scene_read(cap.scene, edit(last, pose=edit(last.pose, x=2.0)))
        with pytest.raises(ValueError, match="foreign rotation"):
            e._scene_read(cap.scene, edit(last, pose=edit(last.pose, yaw=90.0)))


def test_d_interruption(tmp_path):
    import openai

    with pytest.raises(openai.APIConnectionError):
        sdk_visit(tmp_path, "interrupt")
    (receipt,) = tmp_path.rglob("interruption.json")
    row = json.loads(receipt.read_bytes())
    assert row["sent"] == 2 and row["returned"] == 1 and row["tokens"] == 10
    assert not (receipt.parent / "extraction.json").exists()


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
    for arm in trial(changed=False, pattern=("a",) * 4).calibration.arms:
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


def bf_pair(*, cross=False, native=None):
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
        processor=bf.PROCESSOR_PIN,
        runtime=h("BF16 reference CPU"),
        sampling=h("sampling"),
    )
    history = ((h("call"), h("receipt"), h("reobservation")),)
    plan = trial(
        policy=policy.pin,
        history=l.contract.digest(history),
        cross=cross,
        native=native,
    )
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
    baseline = trace(cal.registration.observations[0], x=2, call_id="z-alt")
    calls = json.loads(baseline.proposal)
    calls[0]["function"]["arguments"]["y"] = 4
    results = json.loads(baseline.receipts)
    results[0]["output"]["position"]["y"] = 4

    def moved(frame):
        state = h(frame.state + "y=4")
        return edit(
            frame,
            state=state,
            pose=edit(frame.pose, y=4),
            reads=tuple(edit(r, state=state) for r in frame.reads),
        )

    changed = edit(
        baseline,
        proposal=raw(calls),
        dispatch=raw(calls),
        receipts=raw(results),
        immediate=moved(baseline.immediate),
        delivery=moved(baseline.delivery),
    )
    q = c.qualify(
        edit(cal, arms=(*cal.arms[:2], edit(z, trace=changed), a)), p.bank, encode
    )
    assert q.verdict.status == "QUALIFY_LOCAL" and not q.parameters


def shifted_trace(t, *, x=None, y=None, yaw=None):
    """Build measured states and raw DTOs independently of the proposal."""
    results = json.loads(t.receipts)
    result = results[0]["output"]
    changes = {k: v for k, v in (("x", x), ("y", y), ("yaw", yaw)) if v is not None}
    for key, value in changes.items():
        result["rotation" if key == "yaw" else "position"][key] = value

    def move(frame):
        p = edit(frame.pose, **changes)
        state = digest(p.encode())
        return edit(
            frame,
            pose=p,
            state=state,
            reads=tuple(edit(r, state=state) for r in frame.reads),
        )

    return edit(
        t, receipts=raw(results), immediate=move(t.immediate), delivery=move(t.delivery)
    )


def after_effects():
    """Repeat the PI attacks with independently sealed policy evidence."""
    plan = trial()
    cal = plan.calibration
    n, p, z, m = cal.arms

    def grade(t):
        return c.qualify(edit(cal, arms=(n, p, z, edit(m, trace=t))), plan.bank, encode)

    def claimed(out):
        return edit(
            out, reads=tuple(edit(r, survivors=(h("a"), h("b"))) for r in out.reads)
        )

    copied = edit(p.trace, proposal=m.trace.proposal, dispatch=m.trace.dispatch)
    # The proposal retains the ID of P to test a byte-for-byte copied callback.
    calls = json.loads(copied.proposal)
    calls[0]["id"] = json.loads(p.trace.proposal)[0]["id"]
    copied = edit(copied, dispatch=raw(calls), proposal=raw(calls))
    conflict = edit(
        copied, immediate=claimed(p.trace.immediate), delivery=claimed(p.trace.delivery)
    )
    independent = shifted_trace(m.trace, x=1, yaw=360)
    independent = edit(
        independent,
        immediate=edit(p.trace.immediate, pose=independent.immediate.pose),
        delivery=edit(p.trace.delivery, pose=independent.delivery.pose),
    )
    both = json.loads(m.trace.proposal)
    both[0]["function"]["arguments"]["y"] = 2.25
    coupled = shifted_trace(
        edit(m.trace, proposal=raw(both), dispatch=raw(both)), y=2.25
    )
    return {
        "control": plan.qualification,
        "copied": grade(copied),
        "conflict": grade(conflict),
        "independent": grade(independent),
        "coupled": grade(coupled),
        "different_state_same_center": grade(shifted_trace(m.trace, x=1)),
    }


def test_no_teaching_from_aliases():
    q = after_effects()
    assert (
        q["control"].parameters == ("x",)
        and q["control"].static_comparison == "SAME_INPUT"
    )
    reg = trial().calibration.registration
    assert q["control"].static_input == reg.sent[3] != reg.sent[1]
    assert "reused_receipt" in q["copied"].issues
    assert (
        "state_conflict" in q["conflict"].issues
        and "witness_conflict" in q["conflict"].issues
    )
    for k in ("conflict", "copied", "different_state_same_center"):
        assert q[k].verdict.status == "UNKNOWN"
    assert (
        q["independent"].verdict.status == "FAST_ONLY"
        and q["independent"].verdict.vs_p == "tie"
    )
    assert q["coupled"].verdict.status == "QUALIFY_LOCAL"
    assert not any(v.parameters for k, v in q.items() if k != "control")
    with pytest.raises(ValueError, match="witness geometry"):
        edit(reg.fit, tolerance=h("unapproved")).verify(reg.observations[-1])
    obs = observation("D")
    alt = noise_pose("natural")
    obs = edit(
        obs, alternatives=(alt,), pre=edit(obs.pre, candidates_sha=digest(alt.encode()))
    )
    evidence = f.Alternative(observation=obs.pin, pose=alt, legal=True, survivors=())
    tr = edit(actual_add(obs), alternative=evidence)
    result = f.extract(edit(donor(), observations=(obs,), traces=(tr,)))
    assert result.event and result.event.prevention_sha is None
    instant = tr.immediate
    rounded = edit(instant.pose, x=round(instant.pose.x, 4), y=round(instant.pose.y, 4))
    stored = edit(tr, immediate=edit(instant, pose=rounded, serializer="xy4"))
    same = f.extract(edit(donor(), observations=(obs,), traces=(stored,)))
    assert same.event and same.event.prevention_sha is None


def cross_pair(native=None):
    """Fabricated review, historical context and new read, only for the CPU reference."""
    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    plan, ticket, pairs = bf_pair(cross=True, native=native)
    ctx = pairs[0][0].identity
    d = plan.roster[0]
    policy = ticket.policy
    event = f.extract(plan.window).event
    assert event is not None
    pre = event.pre
    rx = c.bf.Receiver(
        precision="BF16",
        parent=c.bf.INDEX_SHA,
        adapter=policy.parent,
        policy=policy.pin,
        runtime=policy.runtime,
        processor=policy.processor,
        template=c.bf.EFFECTIVE_SHA,
        tools=pre.tools_sha,
    )
    grant = c.bf.CardGrant(
        purpose="synthetic-card-only",
        donor_precision="Q8",
        donor_policy=pre.policy_sha,
        donor_event=plan.bank.card.event_sha,
        donor_lineage="pure-qwen",
        donor_tools=pre.tools_sha,
        donor_sample=event.proposal_sha,
        card=plan.bank.card.visible_sha,
        review=plan.bank.review,
        calibration=plan.calibration.pin,
        calibration_sample=digest(plan.calibration.arms[-1].trace.proposal),
        receiver=rx,
        fields=plan.qualification.parameters,
    )
    roots = (
        d.task.raw_row,
        d.task.shell,
        d.task.component,
        plan.window.parent_u,
        pre.policy_sha,
        grant.donor_sample,
    )
    audit = sources.Audit(
        version="opsd.source.v1",
        assignments=(d.pin,),
        protected_components=(h("excluded"),),
        protected_shells=(),
        component_review=h("cpu-review"),
        public_roles_verified=True,
        fresh_geometry=True,
        prior_ineligible=(),
        graph=tuple(
            sources.Ancestor(artifact=x, provider="q8", parents=()) for x in roots
        ),
    )
    plan = edit(plan, transfer=c.Transfer(grant=grant, lineage=audit))
    source = c.bf.FrozenSource(
        messages=pairs[0][0].trace.wire,
        tools=native[2] if native else b"tools",
        images=(b"topR", b"sideR"),
        registry=plan.observations[0].registry.encode(),
        control=c.CONTROL["joint"],
        card=api.visible("joint"),
        reply=ctx.raw,
    )
    sampled = plan.start + 1
    read = c.bf.StudentRead(
        receiver=rx,
        sample=l.contract.digest(
            [plan.collect_job.pin, plan.inputs[0].pin, sampled, digest(ctx.raw)]
        ),
        source=source.pin(),
        identity=ctx.fingerprint(),
        grant=grant.pin(),
    )
    sample = l.Sample(read, source, sampled)
    return (
        plan,
        edit(ticket, trial=plan.pin, grant=grant.pin(), reads=(read.pin(),)),
        pairs,
        sample,
    )


def test_f2_reviewed_q8_transfer_only():
    from dataclasses import replace

    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    plan, ticket, pairs, sample = cross_pair()
    grant = plan.transfer.grant
    proof = l.evaluate(plan, ticket, ticket.pin, pairs, encode, samples=(sample,))
    assert proof.weights and len(proof.weights) == 4
    assert plan.window.observations[0].pre.policy_sha != ticket.policy.pin
    with pytest.raises(ValueError, match="unapproved transfer"):
        c.approve_v2(plan, plan.pin, encode)
    unapproved = edit(plan, transfer=None)
    with pytest.raises(ValueError, match="policy or class drift"):
        c.approve_v2(unapproved, unapproved.pin, encode)
    audit = plan.transfer.lineage
    foreign = edit(
        audit, graph=(edit(audit.graph[0], provider="astra"), *audit.graph[1:])
    )
    mixed = edit(plan, transfer=edit(plan.transfer, lineage=foreign))
    with pytest.raises(ValueError, match="closed ancestor"):
        c.approve_v2(mixed, mixed.pin, encode, grant_pin=ticket.grant)
    for field in ("policy_sha", "template_sha", "tools_sha"):
        o = plan.observations[0]
        altered = edit(o, pre=edit(o.pre, **{field: h("other")}))
        moved = edit(
            plan,
            observations=(altered,),
            inputs=(edit(plan.inputs[0], observation=altered.pin),),
        )
        with pytest.raises(ValueError, match="policy or class drift"):
            c.approve_v2(moved, moved.pin, encode, grant_pin=ticket.grant)
    for k in ("adapter", "runtime", "policy", "tools"):
        altered = edit(grant.receiver, **{k: h("other")})
        ref = edit(sample.read, receiver=altered)
        new_ticket = edit(ticket, reads=(ref.pin(),))
        with pytest.raises(ValueError):
            l.evaluate(
                plan,
                new_ticket,
                new_ticket.pin,
                pairs,
                encode,
                samples=(replace(sample, read=ref),),
            )
    for old in (grant.donor_sample, grant.calibration_sample):
        ref = edit(sample.read, sample=old)
        new_ticket = edit(ticket, reads=(ref.pin(),))
        with pytest.raises(ValueError, match="stale sample"):
            l.evaluate(
                plan,
                new_ticket,
                new_ticket.pin,
                pairs,
                encode,
                samples=(replace(sample, read=ref),),
            )
    for bad in (
        replace(sample, sampled=0),
        replace(
            sample, source=replace(sample.source, reply=plan.window.traces[0].proposal)
        ),
        replace(sample, source=replace(sample.source, tools=b"mutated")),
    ):
        with pytest.raises(ValueError):
            l.evaluate(plan, ticket, ticket.pin, pairs, encode, samples=(bad,))
    with pytest.raises(ValueError, match="missing independent"):
        l.evaluate(plan, ticket, ticket.pin, pairs, encode)


def linked_replay(directory):
    """Connect the sealed SDK D window to the four synthetic arms and CPU R score."""
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    outer = e.ColdPlan.decode((directory / "outer.json").read_bytes())
    window = f.Window.decode((directory / "window.json").read_bytes())
    result = f.Extraction.decode((directory / "extraction.json").read_bytes())
    assert result == f.extract(window) and result.event is not None
    obs = window.observations[result.event.decision]
    bindings = [
        f.Dispatch.decode(path.read_bytes()) for path in directory.glob("*.binding")
    ]
    (binding,) = (x for x in bindings if x.pre == obs.pin)
    request = (directory / f"{binding.turn}.request").read_bytes()
    assert digest(request) == binding.request and obs.pre == result.event.pre
    tools = json.dumps(
        json.loads(request)["tools"], ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert digest(tools) == outer.tools == obs.pre.tools_sha
    assert window.source == f.component(outer.assignment, "synthetic")
    plan, ticket, pairs, sample = cross_pair((outer, window, tools))
    assert plan.bank.card.event_sha == digest(result.event.encode())
    assert plan.window.encode() == (directory / "window.json").read_bytes()
    proof = l.evaluate(plan, ticket, ticket.pin, pairs, encode, samples=(sample,))
    assert len(proof.weights) == 4 and proof.loss > 0
    assert plan.qualification.verdict.status == "QUALIFY_LOCAL"
    assert plan.qualification.static_comparison == "SAME_INPUT"
    return plan, ticket, sample, proof


def test_f2_one_sdk_window_through_calibration_and_scoring(tmp_path):
    cap, _, _ = sdk_visit(tmp_path)
    linked_replay(cap.private)


def _native_tools():
    """Use native placement, including grounding and bounds. Generation/rescale are out of scope."""
    import sys
    from pathlib import Path
    from types import ModuleType

    from scenesmith.agent_utils.house import RoomGeometry
    from scenesmith.agent_utils.room import RoomScene

    with pytest.MonkeyPatch.context() as mp:
        m = ModuleType("scenesmith.agent_utils.asset_manager")
        m.AssetGenerationRequest = m.AssetGenerationResult = m.AssetManager = object
        mp.setitem(sys.modules, m.__name__, m)
        b = ModuleType("scenesmith.agent_utils.rescale_helpers")
        b.rescale_object_common = None
        mp.setitem(sys.modules, b.__name__, b)
        ns = ModuleType("scenesmith.floor_plan_agents.tools")
        ns.__path__ = [
            str(
                Path(__file__).resolve().parents[2]
                / "scenesmith/floor_plan_agents/tools"
            )
        ]
        mp.setitem(sys.modules, ns.__name__, ns)
        from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    return RoomScene, RoomGeometry, FurnitureTools


def _roster_imports():
    """Only rendering, Blender, physics and reachability dependencies are stubbed."""
    import sys
    from contextvars import ContextVar
    from types import SimpleNamespace

    with pytest.MonkeyPatch.context() as mp:
        for name, stubs in (
            ("agent_utils.rendering_manager", {"RenderingManager": object}),
            (
                "agent_utils.physics_tools",
                {
                    "check_physics_violations": None,
                    "PHYSICS_READ": ContextVar("roster_physics_read", default=None),
                },
            ),
            (
                "agent_utils.reachability",
                {"compute_reachability": None, "format_reachability_result": None},
            ),
            ("utils.openai", {"encode_image_to_base64": None}),
        ):
            mp.setitem(sys.modules, "scenesmith." + name, SimpleNamespace(**stubs))
        from scenesmith.furniture_agents.tools.scene_tools import SceneTools
        from scenesmith.furniture_agents.tools.vision_tools import VisionTools

        assert VisionTools and SceneTools


def _native_site(
    root,
    cap,
    data,
    original,
    instructions,
    text,
    look,
    transport,
    case,
    *,
    initial,
    paired=False,
    empty=False,
):
    """Self-contained two-sofa obligation with two competing follow-on positions."""
    from dataclasses import replace
    from types import SimpleNamespace
    from xml.etree import ElementTree as ET

    import numpy as np
    from omegaconf import OmegaConf
    from pydrake.all import RigidTransform

    from control import d_provider as dp
    from scenesmith.scene_expert.qwen4 import designer_intent as di
    from scenesmith.scene_expert.qwen4 import designer_session
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as entry

    RoomScene, RoomGeometry, FurnitureTools = _native_tools()
    import trimesh
    from shapely.geometry import Polygon, box

    from scenesmith.agent_utils.asset_registry import AssetRegistry
    from scenesmith.agent_utils.room import (
        ObjectType,
        SceneObject,
        UniqueID,
        copy_scene_object_with_new_pose,
    )

    floor = root / "layout.sdf"
    floor.write_text('<sdf version="1.9"><model name="fixture"/></sdf>')
    geom = RoomGeometry(
        ET.parse(floor),
        floor,
        width=8.0,
        length=8.0,
        footprint_vertices=[(-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0)],
    )
    scene = RoomScene(geom, root, text_description=original)
    dims = {
        "seat": (0.55, 0.38),
        "table": (0.42, 0.42),
        "shelf": (0.45, 0.5),
        "lamp": (0.16, 0.16),
    }
    assets = {}
    for k, (x, y) in dims.items():
        path = root / (k + ".obj")
        trimesh.creation.box(
            extents=(2 * x, 2 * y, 0.7),
            transform=RigidTransform([0.0, 0.0, 0.35]).GetAsMatrix4(),
        ).export(path)
        assets[k] = SceneObject(
            UniqueID(k),
            ObjectType.FURNITURE,
            "sofa" if k == "seat" else k,
            k,
            RigidTransform(),
            geometry_path=path,
            bbox_min=np.array([-x, -y, 0.0]),
            bbox_max=np.array([x, y, 0.7]),
        )

    def place(k, x, y, yaw=0.0):
        obj = copy_scene_object_with_new_pose(
            scene, assets[k], x, y, 0.0, 0.0, 0.0, yaw
        )
        scene.add_object(obj)
        return obj

    if not empty:
        place("seat", -1.3, 2.0, np.pi if paired else 0.0)
        place("table", -0.15 if paired else 0.0, 2.0 if paired else 0.6)
        place("shelf", 2.9, 0.0)
    vis = tuple(assets)
    if initial:
        text += "\n" + json.dumps(dp.asset_rows(list(assets.values())))
    options = {h("a"): (0.0, -2.0), h("b"): (0.12, 2.0)}
    scene_record = scene.to_state_dict()
    frozen = RoomScene(None, root)
    frozen.restore_from_state_dict(scene_record)
    before = entry.Snapshot.read(frozen, 0, dp.catalog(list(assets.values()), vis))
    rule = api.Applicability(
        duty_class_sha=h("seat"),
        relation="joint_fit",
        constraint_class_sha=h("table"),
        boundary_sha=h("boundary"),
    )
    duty = dp.Duty(
        spans=("seat near a table",),
        roles=("seat", "table"),
        frame=h("room-meters"),
        boundary=h("boundary"),
        remaining=("lamp",),
        candidates=tuple(options),
        rule=rule,
        tolerance=h("closed"),
        generator=digest(raw(options)),
        initial=before.pin,
        required_asset="seat",
    )
    site = dp.Site(
        purpose="D_candidate_only",
        assignment=cap.plan.assignment.pin,
        case=cap.plan.assignment.task.case,
        index=0,
        origin=h(original),
        admission={"records": {"success": [], "failure": []}},
        endpoint="http://127.0.0.1:7999/v1",
        service_port=7998,
        instructions=instructions,
        prompt=text,
        visible=vis,
        assets={k: o.to_dict(scene_dir=root) for k, o in assets.items()},
        room=scene_record,
        config={},
        duty=duty,
    )
    if empty:
        draft = parent_example({"site": site.model_dump(mode="json")}, root)
        prepared = draft["site"]
        frozen.restore_from_state_dict(prepared["room"])
        prepared["duty"]["initial"] = entry.Snapshot.read(
            frozen, 0, lambda obj: None
        ).pin
        site = dp.Site.model_validate_json(entry._wire(prepared))
    scene, items = dp.restore(site, root)
    registry = AssetRegistry()
    for obj in items:
        registry.register(obj)
    manager = SimpleNamespace(
        get_asset_by_id=registry.get, list_available_assets=registry.list_all
    )
    std = {"perfect": (0.001, 0.1), "off": (0.0, 0.0)}.get(case, (0.03, 1.0))
    profile = {"position_xy_std_meters": std[0], "rotation_yaw_std_degrees": std[1]}
    cfg = OmegaConf.create(
        {
            "placement_noise": {"natural_profile": profile, "perfect_profile": profile},
            "loop_detection": {
                "enabled": True,
                "max_repeated_attempts": 3,
                "tracking_window": 5,
            },
        }
    )
    site = edit(site, config={**site.config, **OmegaConf.to_container(cfg)})
    furniture = FurnitureTools(scene, manager, cfg)
    if case == "wrong":
        add = furniture.tools[f.ADD]

        async def wrong(ctx, args):
            r = json.loads(await add.on_invoke_tool(ctx, args))
            r["object_id"] = "sofa_0"
            return json.dumps(r)

        furniture.tools[f.ADD] = replace(add, on_invoke_tool=wrong)
    if case in ("partial", "reordered", "edited", "false_list"):
        listing = furniture.tools["list_available_assets"]

        async def partial(ctx, args):
            reply = json.loads(await listing.on_invoke_tool(ctx, args))
            if case == "partial":
                reply["assets"].pop()
                reply["count"] -= 1
            elif case == "reordered":
                reply["assets"].reverse()
            elif case == "edited":
                reply["assets"][0]["description"] = "unrelated"
            else:
                reply["success"] = False
            return json.dumps(reply)

        furniture.tools["list_available_assets"] = replace(
            listing, on_invoke_tool=partial
        )
    tools = [look, *furniture.tools.values()]
    if paired:
        from control import d_prepare

        _roster_imports()
        renderer = SimpleNamespace(render_scene=prefix_render(root)) if empty else None
        tools = d_prepare.native_tools(scene, items, site.config, renderer=renderer)
    intent = di.freeze_sdk_turn(
        designer_session.initial_messages(
            instructions, [{"role": "user", "content": text}]
        ),
        tools,
    )
    data = raw({**json.loads(data), "site": site.model_dump(mode="json")})
    cap.plan = edit(
        cap.plan,
        inputs=digest(data),
        rendered=intent.messages_sha256,
        tools=intent.tools_sha256,
    )
    site = dp.validate_site(cap.plan, original, data)

    def read(blob, phase, second):
        if second and case == "missing":
            return None
        rows = json.loads(blob)["objects"]
        if second or case == "reverse_order":
            rows.reverse()
        corners = []
        supported = True
        seats = []
        for row in rows:
            a, b = dims[row["asset"]]
            m = np.array(row["matrix"]).reshape(4, 4)
            supported &= bool(m[2, 3] == 0 and row["scale"] == 1)
            if row["asset"] == "seat":
                seats.append(m[:2, 3])
            if second:
                points = np.array(
                    [
                        (m @ np.array([dx, dy, 0.0, 1.0]))[:2]
                        for dx, dy in ((-a, -b), (a, -b), (a, b), (-a, b))
                    ]
                )
            else:
                points = (
                    np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) @ m[:2, :2].T
                    + m[:2, 3]
                )
            corners.append(points)

        def overlap(a, b):
            if not second:
                return Polygon(a).intersects(Polygon(b))
            for edges in [a, b]:
                for edge in np.diff(edges[:3], axis=0):
                    n = np.array([-edge[1], edge[0]])
                    if max(a @ n) < min(b @ n) or max(b @ n) < min(a @ n):
                        return False
            return True

        clear = not any(
            overlap(a, b) for i, a in enumerate(corners) for b in corners[:i]
        )
        door = np.array(box(-4, -4, -3.0, -2.0).exterior.coords[:-1])
        passage = all(not overlap(p, door) for p in corners)
        within = all(np.max(abs(p)) <= 4 for p in corners)
        survivors = tuple(
            sorted(
                key
                for key, (x, y) in options.items()
                if not any(
                    overlap(
                        p,
                        np.array(
                            box(x - 0.16, y - 0.16, x + 0.16, y + 0.16).exterior.coords[
                                :-1
                            ]
                        ),
                    )
                    for p in corners
                )
            )
        )
        target = len(seats) == 2 and all(
            np.linalg.norm(pos - [0, 0.6]) < 2.1 for pos in seats
        )
        return f.Reading(
            reader=h("two" if second else "one"),
            state=json.loads(blob)["state"],
            target=bool(target),
            retained=bool(target),
            survivors=survivors,
            guards=f.Guards(
                collision=clear,
                support=supported,
                passage=passage,
                quantity=len(seats) <= 2,
                constraints=within,
            ),
        )

    readers = {
        h("one"): lambda blob, phase: read(blob, phase, False),
        h("two"): lambda blob, phase: read(blob, phase, True),
    }
    runtime = dp.Provider(
        cap.plan, site, scene, tools, items, readers, transport=transport
    )
    if case == "natural":
        for change in (
            {"case": "other"},
            {"admission": {"records": {"success": ["old"], "failure": []}}},
            {"visible": ["seat"]},
            {"endpoint": "http://example.com/v1"},
            {"service_port": 7999},
            {"service_port": 65536},
        ):
            changed = raw(
                {**json.loads(data), "site": {**json.loads(data)["site"], **change}}
            )
            with pytest.raises(ValueError):
                dp.validate_site(
                    edit(cap.plan, inputs=digest(changed)), original, changed
                )
        dirty = json.loads(data)
        dirty["policy"]["base_sha256"] = h("swapped")
        changed = raw(dirty)
        with pytest.raises(ValueError):
            dp.validate_site(edit(cap.plan, inputs=digest(changed)), original, changed)
        with pytest.raises(ValueError):
            dp.validate_site(cap.plan, "unrelated", data)
        with pytest.raises(ValueError):
            dp.catalog(items, vis[:-1])
    if case == "legacy":
        import math

        def legacy(blob):
            m = dp.poses(blob)
            return {
                x.identity: edit(
                    m[x.identity],
                    yaw=math.degrees(math.atan2(x.matrix[4], x.matrix[0])),
                )
                for x in f.Snapshot.decode(blob).objects
            }

        runtime.poses = legacy

    async def deliver(record):
        if case == "extra":
            place("lamp", 2.0, -2.0)
            record("later", 2)
        if case == "noop":
            record("noop", 2)
        if case == "reverse_order":
            scene.objects = dict(reversed(list(scene.objects.items())))
        if case in ("back", "rebuild", "harm"):
            key = UniqueID("sofa_1")
            saved = scene.objects[key]
            old = saved.transform
            if case == "rebuild":
                del scene.objects[key]
            else:
                saved.transform = RigidTransform(
                    [-1.3 if case == "harm" else 1.5, 2.0, 0.0]
                )
            record("change", 2)
            if case == "harm":
                raise RuntimeError("interruption after collision")
            saved.transform = old
            scene.objects[key] = saved
            record("undo", 3)

    if case in ("extra", "noop", "reverse_order", "back", "rebuild", "harm"):
        runtime.deliver = deliver
    return runtime, data


@pytest.mark.parametrize(
    "case",
    [
        "natural",
        "perfect",
        "off",
        "legacy",
        "reverse_order",
        "extra",
        "noop",
        "wrong",
        "missing",
        "back",
        "rebuild",
        "harm",
    ],
)
def test_f2_native_drake(tmp_path, case):
    pytest.importorskip("pydrake")
    if case == "harm":
        with pytest.raises(ValueError, match="STOP_HARM"):
            sdk_visit(tmp_path, case, native=True)
        assert json.loads(next(tmp_path.rglob("interruption.json")).read_bytes())[
            "halted"
        ]
        return
    cap, window, result = sdk_visit(tmp_path, case, native=True)
    assert len(cap.requests) == 3
    if case in ("legacy", "wrong", "missing", "back", "rebuild"):
        assert result.status == "UNKNOWN" and not result.event
    else:
        assert result.event and result.event.instance_id == "sofa_1"
        assert result.event.prevention_sha is None
        assert result.status == "first_placement"
        if case == "noop":
            (row,) = window.traces[0].subsequent
            assert not row.affected and row.before.state == row.after.state


def noisy_transform(x, y, angle, mode):
    """Generate each actual placement with the repository's unmodified tool function."""
    from math import radians

    from pydrake.all import RigidTransform, RollPitchYaw

    from scenesmith.agent_utils.placement_noise import apply_placement_noise

    xy, yaw = {"off": (0.0, 0.0), "natural": (0.03, 1.0), "perfect": (0.001, 0.1)}[mode]
    tf = RigidTransform(rpy=RollPitchYaw(0.0, 0.0, radians(angle)), p=[x, y, 0.0])
    return apply_placement_noise(tf, xy, yaw)


def noisy_xyz(x, y, angle, mode):
    from math import degrees

    from pydrake.all import RollPitchYaw

    out = noisy_transform(x, y, angle, mode)
    return (
        *map(float, out.translation()[:2]),
        degrees(RollPitchYaw(out.rotation()).yaw_angle()),
    )


def numeric_axis_matches(mode):
    """64 diagnostics, not 64 independent rooms."""
    count = 0
    for i in range(64):
        x = i * 0.02
        a = noisy_xyz(x, 2.0, 0.0, mode)
        b = noisy_xyz(x + 0.5, 2.0, 0.0, mode)
        count += int(a[0] != b[0] and a[1] == b[1] and f.same_angle(a[2], b[2]))
    return count


def noisy_translation(mode, positions=(-1.0, 1.0, 0.0, 2.0), joint=False, *, plan=None):
    """Regenerate both reader sets from measured positions, never from the winning arm."""
    plan = plan or trial()
    cal = plan.calibration
    reg = cal.registration
    obs = reg.observations[-1]
    arms = []
    for arm, x in zip(cal.arms, positions, strict=True):
        t = trace(obs, x=x, call_id="call" + arm.arm)
        y = 2.2 if joint and arm.arm == "M" else 2.0
        if y != 2.0:
            req = json.loads(t.proposal)
            req[0]["function"]["arguments"]["y"] = y
            t = edit(t, proposal=raw(req), dispatch=raw(req))
        ax, ay, angle = noisy_xyz(x, y, 0.0, mode)
        t = shifted_trace(t, x=ax, y=ay, yaw=angle)
        slots = tuple(sorted(reg.fit.compute(obs, t.immediate)))
        bound = edit(
            t.immediate,
            reads=tuple(edit(v, survivors=slots) for v in t.immediate.reads),
        )
        arms.append(edit(arm, trace=edit(t, immediate=bound, delivery=bound)))
    return edit(cal, arms=tuple(arms)), plan.bank


@pytest.mark.parametrize("mode,n", [("off", 64), ("perfect", 0), ("natural", 0)])
def test_f2_translation_join(mode, n):
    pytest.importorskip("pydrake")
    assert numeric_axis_matches(mode) == n
    cal, bank = noisy_translation(mode)
    q = c.qualify(cal, bank, encode)
    result = c.translation_audit(cal, bank, encode, mode)
    assert result.official == q and q.verdict.status == "QUALIFY_LOCAL"
    assert q.parameters == (("x",) if mode == "off" else ())
    assert result.decision == "NO_UPDATE" and result.candidate == "x"
    assert len(result.rows) == (1 if mode == "off" else 5)
    assert all(row.strict for row in result.rows)
    if mode != "off":
        plan = edit(trial(), calibration=cal, qualification=q, bank=bank)
        with pytest.raises(ValueError, match="no calibrated advantage"):
            c.approve_v2(plan, plan.pin, encode)
        assert c.translation_audit(cal, bank, encode, "off").status == "UNKNOWN"


@pytest.mark.parametrize(
    "positions,joint,reason",
    [
        ((-1.0, 2.0, 0.0, 2.0), False, "NO_GAIN"),
        ((-1.0, 1.0, 2.0, 2.0), False, "NO_GAIN"),
        ((-1.0, 1.0, 0.0, 1.5), False, "NO_GAIN"),
        ((-1.0, 1.0, 0.0, 1.51), False, "UNSTABLE"),
        ((-1.0, 1.0, 0.0, 1.52), False, "UNSTABLE"),
        ((-1.0, 1.0, 0.0, 2.5), False, "UNSTABLE"),
        ((-1.0, 1.0, 0.0, 2.0), True, "JOINT_OR_IMPLICIT"),
    ],
)
def test_f2_translation_reversal(positions, joint, reason):
    pytest.importorskip("pydrake")
    cal, bank = noisy_translation("natural", positions, joint)
    result = c.translation_audit(cal, bank, encode, "natural")
    assert result.status == reason and result.candidate is None
    assert result.decision == "NO_UPDATE"


def synthetic_geometry(
    trial_data=None,
    *,
    shell=False,
    native_loss=None,
    preregister=None,
    tie=False,
    scope_only=False,
):
    """Build signed-format inputs from private synthetic ADDs and a two-part obligation."""
    from control.d_provider import poses

    g = c.geometry
    trial_data = trial_data or trial()
    old = trial_data.calibration
    reg = old.registration
    obs = reg.observations[-1]
    structure = ()
    if shell:
        matrix = tuple(float(i % 5 == 0) for i in range(16))
        structure = (
            f.Instance(identity="floor_1", asset="floor", matrix=matrix, scale=1.0),
            f.Instance(identity="wall_1", asset="wall", matrix=matrix, scale=1.0),
        )
    pre = f.Snapshot(
        state=obs.pre.observation_sha, version=obs.current, objects=structure
    )
    binding = (
        c.SceneFrame(
            coordinates=h("floor-frame"),
            boundary=h("boundary"),
            room=(6.0, 5.0),
            lengths="m",
            axes="xy-center-z-up",
            yaw="ccw-degrees",
            shell=structure,
        )
        if shell
        else None
    )

    def box(key, x, y):
        return g.Box(
            key=key,
            asset="lamp",
            size=(0.4, 0.4),
            pose=(x, y, 0.0),
            z=0.0,
            roll=0.0,
            pitch=0.0,
        )

    def group(x):
        return (box("lampA", x, 2.0), box("lampB", x, 3.0))

    positions = (0.9, 1.0, 1.1, 3.0)
    groups = (group(1.0), group(5.0))
    expected = ((1,), (1,), (1,), (0, 1))
    if tie:
        positions = (*positions[:3], positions[1])
        expected = (*expected[:3], expected[1])
    if native_loss:
        positions = (2.05, 1.0, 1.1, 3.0)
        groups = (
            group(1.0),
            (box("lampA", 1.0, 2.0), box("lampB", 3.0, 2.0)),
            group(5.0),
        )
        expected = ((0, 1, 2), (2,), (2,), (0, 2))
        if native_loss == "exchange":
            groups += ((box("lampA", 1.0, 2.0), box("lampB", 2.05, 2.0)),)
            expected = (*expected[:3], (0, 2, 3))
        if native_loss == "none":
            positions = (*positions[:3], 4.0)
            expected = (*expected[:3], (0, 1, 2))
    layout = g.Layout(
        reader="upright-rect.v1",
        frame_sha=binding.pin if binding else h("floor-frame"),
        pre_sha=pre.state,
        obligation_sha=obs.pre.obligation_sha,
        room=(6.0, 5.0),
        fixed=(),
        openings=(box("door", 0.3, 4.0),),
        passages=(box("walk", 3.0, 0.5),),
        target=g.Part(key="seatRole", asset="seat", size=(0.9, 0.7)),
        required=tuple(item.part for item in group(1.0)),
        candidates=groups,
    )
    w = layout.witnesses
    state = f.view_pin(
        pre.ids, pre.state, obs.current, obs.registry.pin, obs.pre.images, pre.pin
    )
    ctx = edit(
        obs.pre.context,
        views=tuple(edit(v, state_sha=state) for v in obs.pre.context.views),
    )
    obs = edit(
        obs,
        geometry=pre.pin,
        instances=pre.ids,
        witnesses=w,
        pre=edit(
            obs.pre, context=ctx, instances_sha=state, witnesses_sha=digest(w.encode())
        ),
    )
    reg = edit(reg, observations=(obs,), fit=None)
    if scope_only:
        return (
            None,
            trial_data.bank,
            {
                "layout": layout,
                "binding": binding,
                "pre": pre,
                "readers": (h("one"), h("two")),
                "profile": "natural",
            },
        )
    if preregister is not None:
        preregister(
            reg,
            trial_data.bank,
            jobs=tuple(a.job for a in old.arms),
            layout=layout,
            pre=pre,
            binding=binding,
            readers=(h("one"), h("two")),
            profile="natural",
        )
    records = []
    arms = []
    for arm, x, kept_indices in zip(old.arms, positions, expected, strict=True):
        t = trace(obs, x=x, call_id="call" + arm.arm)
        attempt = noisy_xyz(x, 2.0, 0.0, "natural")
        ax, ay, _ = attempt
        tf = noisy_transform(x, 2.0, 0.0, "natural")
        mat = tuple(map(float, tf.GetAsMatrix4().flat))
        obj = f.Instance(identity="new", asset="seat", scale=1.0, matrix=mat)
        state = f.Snapshot(
            version=pre.version + 1,
            state=obj.pin,
            objects=tuple(sorted((*structure, obj), key=lambda a: a.identity)),
        )
        angle = poses(state.encode())["new"].yaw
        t = shifted_trace(t, x=ax, y=ay, yaw=angle)
        # The test oracle is specified before replay, including both native losses.
        kept = tuple(sorted(g._key(groups[i]) for i in kept_indices))
        frame = edit(
            t.immediate,
            instances=state.ids,
            state=state.state,
            reads=tuple(
                edit(a, state=state.state, survivors=kept) for a in t.immediate.reads
            ),
        )
        t = edit(t, immediate=frame, delivery=frame)
        arms.append(edit(arm, pre=obs.pin, trace=t))
        records.append(
            c.GeometryRecord(
                arm=arm.arm,
                receipt=digest(t.receipts),
                attempted=attempt,
                motion="xy_yaw",
                immediate=state,
                delivery=state,
            )
        )
    cal = edit(old, arms=tuple(arms), registration=reg)
    return (
        cal,
        trial_data.bank,
        {
            "layout": layout,
            "binding": binding,
            "pre": pre,
            "profile": "natural",
            "readers": (h("one"), h("two")),
            "records": tuple(records),
        },
    )


def test_f2_geometry_public_contract():
    pytest.importorskip("pydrake")
    cal, bank, kwargs = synthetic_geometry()
    result = c.compare_geometry(cal, bank, encode, **kwargs)
    assert result.official == c.qualify(cal, bank, encode)
    assert (
        result.official.issues == ("witness_conflict",)
        and result.official.verdict.status == "UNKNOWN"
    )
    assert (
        result.status == "STABLE_LOCAL"
        and result.candidate == "x"
        and result.decision == "NO_UPDATE"
    )
    assert result.diagnostic.observed.strict and len(result.diagnostic.trials) == 5
    assert not result.diagnostic.field_sets_equal and not result.official.parameters
    with pytest.raises(ValueError, match="translation fixture"):
        c.translation_audit(cal, bank, encode, "natural")


def test_f2_geometry_binding_negatives():
    pytest.importorskip("pydrake")
    cal, bank, kwargs = synthetic_geometry()
    n, p, z, m = kwargs["records"]

    def compare(**changes):
        return c.compare_geometry(cal, bank, encode, **{**kwargs, **changes})

    for changes in [
        {"layout": edit(kwargs["layout"], frame_sha=h("other"))},
        {"readers": (h("one"), h("three"))},
        {"pre": edit(kwargs["pre"], state=h("other"))},
        {"records": (n, z, p, m)},
        {"records": (n, p, z, edit(m, receipt=p.receipt))},
        {"records": (n, p, z, edit(m, delivery=p.delivery))},
    ]:
        with pytest.raises(ValueError):
            compare(**changes)
    for change in (
        {"motion": "controller"},
        {"motion": "fallback_bounds"},
        {"motion": "unknown"},
        {"attempted": (1.0, 2.0, 0.0)},
    ):
        out = compare(records=(n, p, z, edit(m, **change)))
        assert out.candidate is None and out.status in ("UNKNOWN", "UNVERIFIED_MOTION")
    arm = cal.arms[-1]
    t = arm.trace
    instant = t.immediate

    def modify(t):
        return c.compare_geometry(
            edit(cal, arms=(*cal.arms[:3], edit(arm, trace=t))), bank, encode, **kwargs
        )

    lied = edit(instant, reads=tuple(edit(r, survivors=()) for r in instant.reads))
    assert modify(edit(t, immediate=lied, delivery=lied)).status == "WITNESS_CONFLICT"
    hurt = edit(
        instant,
        reads=tuple(
            edit(r, guards=edit(r.guards, collision=False)) for r in instant.reads
        ),
    )
    assert modify(edit(t, delivery=hurt)).status == "STOP_HARM"
    assert modify(edit(t, origin="controller")).status == "UNKNOWN"
    assert modify(edit(t, receipts=cal.arms[1].trace.receipts)).candidate is None


def test_f2_funnel():
    assert all(row["numerator"] is None for row in c.opportunity_report(None)["rows"])
    d = donor()
    o = edit(d.observations[0], pending=False)
    no = edit(d, observations=(o,), traces=(trace(o),))
    assert c.opportunity_report(no)["first_failure"] == "NO_OPPORTUNITY"
    t = edit(d.traces[0], origin="controller")
    assert c.opportunity_report(edit(d, traces=(t,)))["first_failure"] == "UNATTRIBUTED"
    plan = trial()
    tally = c.opportunity_report(
        plan.window, bank=plan.bank, calibration=plan.calibration, encode=encode
    )
    assert [row["numerator"] for row in tally["rows"]] == [1] * 6 + [None] * 3
    assert tally["first_failure"] is None


def test_f2_c_seals_refuse_synthetic_even_with_matching_test_signatures(
    tmp_path, monkeypatch
):
    """Test-only key. The synthetic roster never reaches source/asset I/O."""
    pytest.importorskip("pydrake")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    trial_data, _, _, _ = cross_pair()
    cal, bank, kw = synthetic_geometry(trial_data)
    tree = (tmp_path / "release").resolve()
    ctrl = tree / "control"
    ctrl.mkdir(parents=True)
    (tree / "private").mkdir()
    monkeypatch.chdir(tree)
    monkeypatch.setenv("RELEASE_TREE", str(tree))
    audit = trial_data.transfer.lineage
    plan = c.CPlan(
        order="SR-20261217-BF16-F2",
        purpose="C-readonly-Q8-to-BF16",
        roster=trial_data.roster[:2],
        audit=audit.pin,
        window=trial_data.window.pin,
        review=trial_data.review.pin,
        bank=bank.pin,
        registration=cal.registration.pin,
        layout=kw["layout"].pin,
        readers=kw["readers"],
        receiver=trial_data.transfer.grant.receiver,
        jobs=tuple(a.job for a in cal.arms),
        noise="natural",
        signed_ns=1,
        expiry_ns=100,
    )
    archive = c.CArchive(
        audit=audit,
        window=trial_data.window,
        review=trial_data.review,
        calibration=cal,
        layout=kw["layout"],
        pre=kw["pre"],
        records=kw["records"],
    )
    assert c.CArchive.decode(archive.encode()) == archive
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    (tree.parent / "pi_f2_ed25519.pub").write_bytes(public)
    monkeypatch.setenv("PI_C_KEY_SHA", digest(public))
    prefix = f"{plan.order}/{plan.purpose}/{plan.pin}"
    seal = c.CSeal(
        plan=plan.pin,
        evidence=archive.pin,
        seal_ns=50,
        before_hex=key.sign(prefix.encode()).hex(),
        after_hex=key.sign(f"{prefix}/{archive.pin}/50".encode()).hex(),
    )
    (ctrl / "C_PLAN.json").write_bytes(plan.encode())
    (ctrl / "C_SEAL.json").write_bytes(seal.encode())
    (tree / "private/C_ARCHIVE.json").write_bytes(archive.encode())
    monkeypatch.setenv("PI_C_SEAL_SHA", seal.pin)
    for forged in (
        edit(seal, plan=h("fake")),
        edit(seal, evidence=h("fake")),
        edit(seal, seal_ns=49),
    ):
        with pytest.raises(ValueError, match="untrusted C"):
            forged.verify(public)
    with pytest.raises(ValueError, match="expired C"):
        c.review_c(tree, encode)
    monkeypatch.setattr(c.time, "time_ns", lambda: 51)
    with pytest.raises(ValueError, match="unapproved C scope"):
        c.review_c(tree, encode)
    # A change to the support domain invalidates the pre-action signature.
    # Even with fresh test signatures this fixture must stay synthetic.
    for layout, reason in (
        (h("wrong"), "foreign residual range"),
        (plan.layout, "unapproved C scope"),
    ):
        bounds = c.geometry.ResidualBox(
            layout_sha=layout,
            pivot="footprint_center",
            lower=(-0.09, -0.09, -3.0),
            upper=(0.09, 0.09, 3.0),
        )
        bounded = c.BoundedCPlan(**plan.model_dump(), bounds=bounds)
        (ctrl / "C_PLAN.json").write_bytes(bounded.encode())
        with pytest.raises(ValueError, match="release drift"):
            c.review_c(tree, encode)
        prefix = f"{bounded.order}/{bounded.purpose}/{bounded.pin}"
        updated = edit(
            seal,
            plan=bounded.pin,
            before_hex=key.sign(prefix.encode()).hex(),
            after_hex=key.sign(f"{prefix}/{archive.pin}/50".encode()).hex(),
        )
        (ctrl / "C_SEAL.json").write_bytes(updated.encode())
        monkeypatch.setenv("PI_C_SEAL_SHA", updated.pin)
        with pytest.raises(ValueError, match=reason):
            c.review_c(tree, encode)
    # A separate scope and archive, even if signed with the test key, must not
    # enter the real BF16 processor or the diagnostic via a domain switch.
    captured = c.CapturedCPlan(
        **bounded.model_dump(),
        protocol="C-captured-v1",
        scope=h("scope"),
        basis=h("basis"),
        text_scope=h("text"),
        expansion=h("expanded"),
        q8_tools=h("tools"),
    )
    framed = c.CapturedCArchive(
        **archive.model_dump(),
        binding=synthetic_geometry(shell=True)[2]["binding"],
        prefix=b"synthetic",
        range_basis=b"basis",
        materials=(b"N", b"P", b"Z", b"M"),
    )
    prefix = f"{captured.order}/{captured.purpose}/{captured.pin}"
    sealed = edit(
        seal,
        plan=captured.pin,
        evidence=framed.pin,
        before_hex=key.sign(prefix.encode()).hex(),
        after_hex=key.sign(f"{prefix}/{framed.pin}/50".encode()).hex(),
    )
    (ctrl / "C_PLAN.json").write_bytes(captured.encode())
    (ctrl / "C_SEAL.json").write_bytes(sealed.encode())
    (tree / "private/C_ARCHIVE.json").write_bytes(framed.encode())
    monkeypatch.setenv("PI_C_SEAL_SHA", sealed.pin)
    with pytest.raises(ValueError, match="unapproved C scope"):
        c.review_c(tree, encode)
    (ctrl / "C_PLAN.json").write_bytes(
        edit(captured, readers=captured.readers[::-1]).encode()
    )
    with pytest.raises(ValueError, match="release drift"):
        c.review_c(tree, encode)
    monkeypatch.setenv("PI_C_SEAL_SHA", h("drift"))
    with pytest.raises(ValueError, match="release drift"):
        c.review_c(tree, encode)


def test_f2_funnel_requires_actual_calibration():
    from scenesmith.scene_expert.slow_memory.opsd import internal_lora as l

    p, t, pairs, sample = cross_pair()
    proof = l.evaluate(p, t, t.pin, pairs, encode, samples=(sample,))
    out = c.opportunity_report(
        p.window,
        bank=p.bank,
        calibration=p.calibration,
        encode=encode,
        score=(p, proof),
    )
    assert [row["numerator"] for row in out["rows"]] == [1] * 7 + [None, None]
    assert out["rows"][6]["sha256"] == proof.score_pin
    with pytest.raises(ValueError, match="scoring evidence"):
        c.opportunity_report(
            p.window,
            bank=p.bank,
            calibration=edit(p.calibration, completed=p.calibration.completed + 1),
            encode=encode,
            score=(p, proof),
        )


def test_f2_native_claim_needs_separate_review():
    p = trial()
    reg = p.calibration.registration
    # Tampering only with an origin tag must not opt into the native entry.
    foreign = edit(reg, source=f.component(assignment("C"), "open"))
    with pytest.raises(ValueError, match="signed C archive"):
        c.compare_geometry(
            edit(p.calibration, registration=foreign),
            p.bank,
            encode,
            layout=None,
            pre=None,
            records=(),
            readers=(h("one"), h("two")),
            profile="natural",
        )


def test_f2_receipt_precedes_delivery_in_funnel():
    d = donor()
    partial = edit(d, traces=(edit(d.traces[0], delivery=None),))
    rows = c.opportunity_report(partial)
    assert rows["first_failure"] == "UNKNOWN"
    assert [r["numerator"] for r in rows["rows"][:4]] == [1, 1, 0, None]
    assert rows["rows"][3]["denominator"] == 0
    assert rows["rows"][4]["denominator"] is None


def _offline_slot(mp, runtime, sent, fault, seed=None):
    """Run the real owner and HTTP handler with synthetic process facts and in-memory I/O."""
    import io
    import sys
    from types import SimpleNamespace as NS

    import httpx

    from scenesmith.scene_expert.qwen4 import contract as ct
    from scenesmith.scene_expert.qwen4 import service as svc

    port = runtime.site.service_port
    spec = svc.bundle()
    paths = [svc.ROOT / p["name"] for p in spec["parts"]]
    files = {svc.ROOT / p["name"]: (1, 2, p["size"], 4, 5) for p in spec["parts"]}
    observed = set(files)
    if fault == "projection":
        observed.remove(paths[-1])
    if fault == "shard":
        observed.remove(paths[1])
    stamps = {**files, svc.SERVER: (1, 2, 3, 4, 5)}
    started = []
    ended = []

    bound = []

    class Probe:
        def __init__(self, family, kind):
            assert family == "inet" and kind == "stream"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, addr):
            assert addr == ("127.0.0.1", (port, 7999)[len(bound)])
            bound.append(addr)
            if fault == "occupied" and addr[1] == 7999:
                raise OSError("busy")

    ports = NS(socket=Probe, AF_INET="inet", SOCK_STREAM="stream")

    def spawn(argv, **kwargs):
        assert (
            len(bound) == 2
            and not started
            and argv == svc.service_command(spec, port, seed)
        )
        started.append(argv)
        return NS(
            pid=121,
            poll=lambda: None,
            terminate=lambda: ended.append(True),
            wait=lambda **kw: 0,
        )

    calls = []

    def creation():
        calls.append(len(sent))
        # Let the first response complete, then replace the PID's owner.
        return 11.0 if fault == "pid" and calls.count(1) >= 2 else 10.0

    proc = NS(
        pid=121,
        create_time=creation,
        is_running=lambda: True,
        exe=lambda: str(svc.SERVER),
        cmdline=lambda: started[0],
        net_connections=lambda **kw: [
            NS(status="LISTEN", laddr=NS(ip="127.0.0.1", port=port))
        ],
    )
    mp.setattr(svc, "check_files", lambda root, s: files)
    mp.setattr(svc, "dependencies", lambda: {svc.SERVER: stamps[svc.SERVER]})
    mp.setattr(svc, "environment", dict)
    mp.setattr(svc, "subprocess", NS(Popen=spawn, STDOUT=-2))
    mp.setitem(sys.modules, "psutil", NS(Process=lambda pid: proc))
    mp.setattr(svc, "_observe", lambda pid, expected: observed)
    mp.setattr(svc, "stamp", stamps.__getitem__)

    # The template constant also pins the visit itself. Substitute only inside the simulated props check.
    def props(models, settings, adapters):
        with pytest.MonkeyPatch.context() as tmp:
            tmp.setattr(ct, "EFFECTIVE_SHA", h("offline"))
            tmp.setattr(ct, "TEMPLATE_SHA", h("offline\n"))
            ct.check_service(models, settings, adapters)

    mp.setattr(svc, "check_service", props)

    def backend(req):
        if req.method == "POST":
            return runtime._transport.handle_request(req)
        return httpx.Response(
            200,
            json={
                "/health": {},
                "/v1/models": {"data": [{"id": svc.ALIAS}]},
                "/lora-adapters": ["unknown"] if fault == "adapter" else [],
                "/props": {
                    "chat_template": "offline",
                    "total_slots": 1,
                    "modalities": {"vision": True},
                    "default_generation_settings": {"n_ctx": 32768},
                },
            }[req.url.path],
        )

    client = httpx.Client
    mp.setattr(
        svc,
        "httpx",
        NS(
            Client=lambda **kw: client(transport=httpx.MockTransport(backend), **kw),
            TransportError=httpx.TransportError,
        ),
    )
    handlers = []

    class InMemory:
        def __init__(self, addr, handler):
            assert addr == ("127.0.0.1", 7999)
            self.server_port = addr[1]
            handlers.append(handler)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

    mp.setattr(svc, "ThreadingHTTPServer", InMemory)

    def forward(request):
        assert request.url.port == 7999 and len(handlers) == 1
        handler = object.__new__(handlers[0])
        handler.path = request.url.path
        handler.headers = request.headers
        handler.rfile = io.BytesIO(request.content)
        handler.wfile = io.BytesIO()
        code = []
        handler.send_response = code.append
        handler.send_header = lambda *args: None
        handler.end_headers = lambda: None
        handler.do_POST()
        return httpx.Response(
            code[0],
            content=handler.wfile.getvalue(),
            headers={"Content-Type": "application/json"},
        )

    return ports, httpx.MockTransport(forward), started, ended


def _release_fixture(
    tree,
    plan,
    original,
    data,
    runtime,
    sent,
    *,
    fault=None,
    registered=False,
    early=None,
):
    """Offline Python release rehearsal. No real credentials, sockets or service constructors."""
    import importlib.util
    import sys
    import time
    from pathlib import Path
    from types import SimpleNamespace

    import httpx
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    import control
    from scenesmith.agent_utils.asset_registry import AssetRegistry
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    _native_tools()
    assert plan.job == job("fake") and original == runtime.scene.text_description
    ctrl = tree / "control"
    ctrl.mkdir(parents=True)
    src = Path(__file__).resolve().parents[2] / "control"
    for name in ("d_native.py", "d_provider.py", "entry.sh"):
        (ctrl / name).write_bytes((src / name).read_bytes())
    from control import d_prepare

    draft = json.loads(data)
    for k in ("initial", "generator", "candidates", "tolerance"):
        del draft["site"]["duty"][k]
    draft["geometry"] = {
        "partner": "sofa_0",
        "table": "table_0",
        "local_front": [-1.0, 0.0],
        "limits": {
            "max_error_m": 0.12,
            "facing_deg": 8.0,
            "floor_error_m": 0.002,
            "uncertainty_m": 1e-8,
            "uncertainty_deg": 1e-7,
        },
        "passages": [[-4.0, -4.0, -3.0, -2.0]],
        "options": [
            [{"asset": "lamp", "x": x, "y": y, "yaw_deg": 0.0}]
            for x, y in [(0.0, -2.0), (1.0, 2.0)]
        ],
    }
    from unittest.mock import patch

    from control import d_render

    assert draft["site"].pop("preview", None) is None
    if registered:
        data, pins = _origin_fixture(tree, draft, runtime)
        plan = edit(plan, inputs=digest(data), schema_id="scenersi.f2.cold.3")
        report = {"fixture": "registered origin"}
    else:
        parent_example(draft, tree / "private")
        blob = e._wire(draft)

        def offline(site, scene, assets):
            renderer = SimpleNamespace(
                render_scene=lambda *args, **kwargs: tree / "pixels"
            )
            tools = d_prepare.native_tools(
                scene, assets, site.config, renderer=renderer
            )
            return tools, d_render.observe_tools(tree, tools)

        with patch.object(d_render, "native", offline):
            report = d_prepare.prepare(tree, blob, digest(blob))
        with pytest.raises(ValueError, match="already prepared"):
            d_prepare.prepare(tree, blob, digest(blob))
        pins = report["readers"]
        data = (tree / "private" / "inputs.json").read_bytes()
        assert (
            digest(data) == report["inputs"]
            and report["tools"] == plan.tools
            and report["rendered"] == plan.rendered
        )
        plan = edit(plan, inputs=digest(data))
        unverified = json.loads(data)
        del unverified["site"]["preview"]
        raw = e._wire(unverified)
        with pytest.raises(ValueError, match="unverified native preflight"):
            d_render.before_claim(tree, edit(plan, inputs=digest(raw)), original, raw)
    assert not (tree.parent / "opsd_ledger" / "cold" / plan.job.run).exists()
    (ctrl / "source.sha256").write_bytes(b"synthetic release only\n")
    audit = sources.Audit(
        version="opsd.source.v1",
        assignments=(plan.assignment.pin,),
        protected_components=(h("covered"),),
        protected_shells=(h("shell"),),
        component_review=h("only synthetic"),
        public_roles_verified=True,
        fresh_geometry=True,
        prior_ineligible=(),
        graph=(),
    )
    (tree / "private" / "audit.json").write_bytes(audit.wire())
    now = time.time_ns()
    plan = edit(
        plan,
        readers=tuple(pins),
        audit=audit.pin,
        source=digest((ctrl / "source.sha256").read_bytes()),
        entry=digest((ctrl / "entry.sh").read_bytes()),
        driver=digest((ctrl / "d_native.py").read_bytes()),
        provider=digest((ctrl / "d_provider.py").read_bytes()),
        start_ns=now,
        expiry_ns=now + 60 * 10**9,
    )
    _, a, g = cold_fixtures()
    a = edit(a, deadline_ns=plan.expiry_ns)
    key = Ed25519PrivateKey.generate()
    with (tree.parent / "pi_f2_ed25519.pub").open("xb") as stream:
        stream.write(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    g = edit(
        g,
        plan=plan.pin,
        allocation=a.pin,
        signature_hex=key.sign(
            f"{g.order}/{g.purpose}/{plan.pin}/{a.pin}".encode()
        ).hex(),
    )

    def intake(self, root, roster, roots):
        assert root == tree and self == audit and roster == (plan.assignment,)
        assert roots == {plan.parent_u, plan.assignment.task.shell}
        return {plan.assignment.pin: original}

    stages = []

    class Actor:
        def __init__(self, cfg, logger):
            self.cfg = cfg
            reg = AssetRegistry()
            self.asset_manager = SimpleNamespace(
                registry=reg,
                get_asset_by_id=reg.get,
                list_available_assets=reg.list_all,
            )

        def _configure_furniture_safety_for_scene(self, text):
            assert text == original
            stages.append("test_actor")

        def _synchronize_task_required_counts(self):
            assert self.scene is not runtime.scene

        def _create_designer_tools(self):
            renderer = SimpleNamespace(
                render_scene=prefix_render(tree)
                if registered
                else lambda *args, **kwargs: tree / "pixels"
            )
            return d_prepare.native_tools(
                self.scene,
                self.asset_manager.list_available_assets(),
                runtime.site.config,
                renderer=renderer,
            )

        def cleanup(self):
            stages.append("cleanup")

    original_client = httpx.AsyncClient.__init__

    def offline(self, *args, **kwargs):
        assert isinstance(runtime._transport, httpx.MockTransport)
        kwargs["transport"] = via_gateway
        original_client(self, *args, **kwargs)

    original_component = f.component
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tree)
        if registered:
            original_run = e.run_cold

            def checked_run(*args, recover=False):
                # This fixture is a normal first visit, never a D108 recovery.
                assert recover is False
                try:
                    return original_run(*args, recover=recover)
                except Exception as error:
                    if not (
                        tree
                        / "outputs/scenersi"
                        / plan.job.run
                        / "private"
                        / "extraction.json"
                    ).exists():
                        raise AssertionError("offline signed entry rejected") from error
                    raise

            mp.setattr(e, "run_cold", checked_run)
            expected_key = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
            # Stand-in for the independent PI signer. Only the receiver holds the ephemeral test key.
            original_save = e.ColdCapture._save

            def notify(cap, name, content):
                original_save(cap, name, content)
                if name == "continue_ready.sha256":
                    material = json.loads(
                        (cap.private / "continue_request.json").read_bytes()
                    )
                    assert len(sent) == material["k0"] and material["request"] not in {
                        digest(x) for x in sent
                    }
                    assert (
                        tree.parent / "pi_f2_ed25519.pub"
                    ).read_bytes() == expected_key
                    signature = key.sign(
                        b"SceneRSI/cold.3/continue\0" + e._wire(material)
                    )
                    with (
                        tree.parent
                        / "opsd_ledger"
                        / "cold"
                        / plan.job.run
                        / "CONTINUE.json"
                    ).open("xb") as out:
                        out.write(
                            e._wire(
                                {"material": material, "signature_hex": signature.hex()}
                            )
                        )

            mp.setattr(e.ColdCapture, "_save", notify)
        for name, obj in (("PLAN", plan), ("APPROVAL", g), ("ALLOCATION", a)):
            (ctrl / (name + ".json")).write_bytes(obj.encode())
            mp.setenv("PI_" + name + "_SHA", obj.pin)
        for k, v in {
            "ACP_JOB_UID": plan.job.job,
            "ACP_WORKER_UID": plan.job.worker,
            "PI_SOURCE_SHA": plan.source,
            "PI_ENTRY_SHA": plan.entry,
            "RELEASE_TREE": str(tree),
        }.items():
            mp.setenv(k, v)
        mp.setattr(
            sys,
            "argv",
            [
                "offline",
                "f1_d",
                plan.job.run,
                "control/PLAN.json",
                "control/APPROVAL.json",
                "control/ALLOCATION.json",
            ],
        )
        mp.setattr(httpx.AsyncClient, "__init__", offline)
        mp.setattr(sources.Audit, "intake", intake)
        mp.setattr(f, "component", lambda a, domain: original_component(a, "synthetic"))
        mp.setitem(
            sys.modules,
            "scenesmith.furniture_agents.stateful_furniture_agent",
            SimpleNamespace(StatefulFurnitureAgent=Actor),
        )
        mp.setitem(
            sys.modules,
            "scenesmith.utils.logging",
            SimpleNamespace(ConsoleLogger=lambda path: None),
        )
        for name in ("d_native", "d_provider"):
            spec = importlib.util.spec_from_file_location(
                "control." + name, ctrl / (name + ".py")
            )
            module = importlib.util.module_from_spec(spec)
            mp.setitem(sys.modules, spec.name, module)
            mp.setattr(control, name, module, raising=False)
            spec.loader.exec_module(module)
        ports, via_gateway, started, ended = _offline_slot(
            mp, runtime, sent, fault, 23 if registered else None
        )
        mp.setattr(control.d_native, "socket", ports)
        if fault:
            from agents.exceptions import AgentsException
            from openai import APIError

            try:
                first = e.main()
            except (APIError, AgentsException):
                first = 2
            assert first == 2 and stages == ["test_actor", "cleanup"]
            assert len(sent) == int(fault == "pid")
            assert len(started) == len(ended) == int(fault != "occupied")
            assert (
                e.main() == 2
                and len(sent) == int(fault == "pid")
                and len(started) == int(fault != "occupied")
            )
            private = tree / "outputs" / "scenersi" / plan.job.run / "private"
            assert (private / "owned_failure.json").is_file() and not (
                private / "window.json"
            ).exists()
            return {
                "fault": fault,
                "first": first,
                "duplicate": 2,
                "requests": len(sent),
                "launches": len(started),
            }
        first = e.main()
        assert len(started) == len(ended) == 1
        if early:
            private = tree / "outputs/scenersi" / plan.job.run / "private"
            assert (
                first == 3
                and len(sent) == 5
                and not (private / "continue_request.json").exists()
            )
            assert e.main() == 2 and len(sent) == 5
            return json.loads((private / "prefix/terminal.json").read_bytes())
        assert first == 0, (first, stages)
        expected = 8 if registered else 4
        assert len(sent) == expected and stages == ["test_actor", "cleanup"]
        assert (
            e.main() == 2
            and len(sent) == expected
            and stages == ["test_actor", "cleanup"]
        )
    out = tree / "outputs" / "scenersi" / plan.job.run
    win = f.Window.decode((out / "private" / "window.json").read_bytes())
    audit_out = json.loads((out / "review" / "audit.json").read_bytes())
    assert win.source.domain == "synthetic" and audit_out["bank_writes"] == 0
    if registered:
        pins = json.loads((out / "private" / "continue_request.json").read_bytes())[
            "readers"
        ]
    assert {
        r.reader for r in win.traces[0 if registered else -1].delivery.reads
    } == set(pins)
    return {
        "synthetic": True,
        "preflight": report,
        "use": f.audit_use(win).status,
        "first": first,
        "duplicate": 2,
        "requests": len(sent),
        "stages": stages,
        "readers": pins,
        "tools": [t.name for t in runtime.tools],
        "window": win.pin,
        "official": f.extract(win).status,
        "writes": audit_out["bank_writes"],
    }


@pytest.mark.parametrize("fault", ["occupied", "pid", "projection", "shard", "adapter"])
def test_f2_release_rejects_foreign_process(tmp_path, fault):
    pytest.importorskip("pydrake")
    tree = tmp_path / "offline"
    result = sdk_visit(
        tree,
        "base",
        native=True,
        sequence=("list", "look", "add"),
        release=fault,
        asset_root=tree / "private",
    )
    assert result["fault"] == fault


def test_f2_release_fixture(tmp_path):
    pytest.importorskip("pydrake")
    tree = tmp_path / "offline"
    result = sdk_visit(
        tree,
        "base",
        native=True,
        sequence=("list", "look", "add"),
        release=True,
        asset_root=tree / "private",
    )
    assert result["official"] == "first_placement"


def interval_matrix(root):
    """Exercise a single native asset tree. Only the mock SDK answer order varies."""
    from agents.exceptions import MaxTurnsExceeded, UserError

    success = "FIRST_WRITE_SUCCESS"
    official = "first_placement"
    unknown = "UNKNOWN"
    basic = "look list add"
    scenarios = [
        ("view_first", "base", basic, official, success),
        ("list_first", "base", "list look add", official, success),
        ("repeat_view", "base", "list look look add", unknown, success),
        ("repeat_list", "base", "list look list add", unknown, success),
        ("view_again", "base", "look list look add", unknown, success),
        ("embedded", "initial", "look add", official, success),
        *(
            (k, k, basic, unknown, unknown)
            for k in ("wrong", "missing", "back", "rebuild")
        ),
        ("harm", "harm", basic, None, "STOP_HARM"),
        ("no_list", "base", "look add", None, "BLIND_WRITE"),
        *(
            (k, k, basic, None, "BLIND_WRITE")
            for k in ("partial", "reordered", "edited", "false_list")
        ),
        ("first_failed", "new_view", "list look fail look add", unknown, unknown),
        ("mixed", "base", "list look add+list", None, "INCOMPLETE"),
        ("different_view", "new_view", "list look look add", unknown, "CHANGED"),
        ("finish", "base", "list look", unknown, "ENDED"),
        ("exhaust", "base", "list look look look look look", None, "BUDGET"),
    ]
    rows = {}
    before = None
    for name, case, seq, formal, diag in scenarios:
        tmp = root / name
        private = tmp / "outputs" / "scenersi" / job("fake").run / "private"
        row = {"steps": seq}
        try:
            cap, w, r = sdk_visit(
                tmp, case, native=True, sequence=tuple(seq.split()), asset_root=root
            )
        except (ValueError, UserError, MaxTurnsExceeded) as err:
            assert formal is None, (name, err)
            interrupted = json.loads(
                (private / "interval.interruption.json").read_bytes()
            )
            row.update(
                official=None, parallel=interrupted["status"], error=type(err).__name__
            )
            assert not (private / "window.json").exists()
            if name == "mixed":
                # The sealed attempt consumes this reply, but neither tool ran.
                assert "D mutation must be the only call" in str(err)
                assert interrupted["version"] == 0 and interrupted["callbacks"] == []
                assert interrupted["attempt"]["turn"] == 2
                assert interrupted["attempt"]["reason"] == "REJECTED"
                assert not tuple(private.glob("2.*.callback"))
            if diag == "BLIND_WRITE":
                assert (
                    interrupted["version"] == 0
                    and interrupted["attempt"]["reason"] == diag
                )
        else:
            assert formal is not None and w.source.domain == "synthetic"
            assert cap.interval.eligible_for_training is False
            row.update(
                official=r.status,
                parallel=cap.interval.status,
                ready=cap.interval.first_ready,
                attempted=cap.interval.attempted,
            )
            if diag == success:
                t = w.traces[-1]
                signature = (
                    w.observations[-1].geometry,
                    t.immediate.state,
                    t.delivery.state,
                    digest(t.receipts),
                    t.immediate.instance_id,
                )
                before = before or signature
                assert before == signature and signature[-1] == "sofa_1"
                row["identity"] = signature
            if name == "first_failed":
                assert cap.interval.attempted == 2 and cap.trace_turns == [2, 4]
                first, last = w.traces
                assert (
                    json.loads(json.loads(first.receipts)[0]["output"])["success"]
                    is False
                )
                assert (
                    not first.immediate and last.immediate.y == last.delivery.y == "1"
                )
                row["later_success_ignored"] = True
            if name == "repeat_view":
                t, last = w.traces
                altered = []
                for bad, idx in (
                    (edit(t, origin="controller"), 3),
                    (edit(t, receipts=last.receipts), 3),
                    (t, 2),
                ):
                    out = f.first_attempt(
                        edit(w, traces=(bad, last)),
                        tuple(cap.trace_turns),
                        tuple(cap.evidence[f"{k}.instant"] for k in cap.trace_turns),
                        idx,
                    )
                    altered.append(out.status)
                assert altered == [unknown] * 3
                row["tamper_origin_receipts_first"] = altered
        assert (row["official"], row["parallel"]) == (formal, diag), (name, row)
        spans = []
        for i, begin in enumerate(sorted(private.glob("*.begin"))):
            start = json.loads(begin.read_bytes())
            assert start["turn"] == i and start["request"] == digest(
                (private / f"{i}.request").read_bytes()
            )
            assert start["spent_before"] == 10 * i
            end = private / f"{i}.end"
            close = json.loads(end.read_bytes()) if end.exists() else None
            if close:
                assert close["time_ns"] >= start["time_ns"] and close["spent"] == 10 * (
                    i + 1
                )
                assert close["response"] == digest(
                    (private / f"{i}.reply").read_bytes()
                )
                assert close["callbacks"] == [
                    json.loads(x.read_bytes())["id"]
                    for x in sorted(private.glob(f"{i}.*.callback"))
                ]
            spans.append({"begin": start, "end": close})
        assert spans
        row["timeline"] = spans
        rows[name] = row
    return rows


def test_f2_native_interval(tmp_path):
    pytest.importorskip("pydrake")
    assert len(interval_matrix(tmp_path)) == 21
    root = (
        tmp_path / "view_first" / "outputs" / "scenersi" / job("fake").run / "private"
    )
    plan, _, _, proof = linked_replay(root)
    assert f.extract(plan.window).event.decision == 1 and len(proof.weights) == 4
    assert plan.transfer.grant.donor_sample != digest(plan.window.traces[0].proposal)


@pytest.mark.parametrize("profile", ["off", "natural"])
def test_f2_swap_keeps_legacy_and_blocks_shadow(profile):
    pytest.importorskip("pydrake")
    seed = trial(pattern=("a", "ab", "a", "ac"))
    cal, bank = noisy_translation(profile, (1.0, -1.0, 0.0, 2.0), plan=seed)
    audit = c.translation_audit(cal, bank, encode, profile)
    assert audit.official == c.qualify(cal, bank, encode)
    assert (
        audit.official.verdict.status == "QUALIFY_LOCAL" and audit.status == "TRADEOFF"
    )
    assert audit.candidate is None and audit.decision == "NO_UPDATE"
    assert len(audit.comparisons) == len(audit.rows) + 1
    n, p, z = audit.comparisons[0].differences
    assert n.lost == (h("b"),) and n.gained == (h("c"),) and n.loss == "exchange"
    assert p.relation == z.relation == "superset"
    assert all(not r.strict for r in audit.rows)
    last = c.ReplayRow(offset=None, sets=((h("a"),), (), (), ()))
    assert last.differences[0].loss == "last" and not last.strict


@pytest.mark.parametrize("loss", ["partial", "exchange", "none"])
def test_f2_signed_frame_replay_controls(loss):
    pytest.importorskip("pydrake")
    cal, bank, kw = synthetic_geometry(shell=True, native_loss=loss)
    out = c.compare_geometry(cal, bank, encode, **kw)
    assert out.official.issues == ("witness_conflict",)
    assert out.decision == "NO_UPDATE" and len(out.phases) == 8
    assert all(
        r.status == "MATCHED" and r.readers == (r.recomputed, r.recomputed)
        for r in out.phases
    )
    assert [len(r.recomputed) for r in out.phases[::2]] == [
        3,
        1,
        1,
        2 if loss == "partial" else 3,
    ]
    assert len(out.comparisons) == 6 and out.comparisons[0].offset is None
    for row in out.comparisons:
        n, p, z = row.differences
        assert n.loss == loss and p.relation == z.relation == "superset"
    assert out.status == ("STABLE_LOCAL" if loss == "none" else "TRADEOFF")
    assert out.candidate == ("x" if loss == "none" else None)
    assert c.SceneComparison.decode(out.encode()) == out


def test_f2_readback_boundaries():
    pytest.importorskip("pydrake")
    cal, bank, kw = synthetic_geometry(shell=True)

    def compare(**changes):
        return c.compare_geometry(cal, bank, encode, **{**kw, **changes})

    assert compare().status == "STABLE_LOCAL"
    for change in (
        {"boundary": h("different")},
        {"coordinates": h("other")},
        {"room": (2.0, 5.0)},
    ):
        with pytest.raises(ValueError, match="coordinate frame"):
            compare(binding=edit(kw["binding"], **change))
    for change in ({"lengths": "cm"}, {"yaw": "radian"}):
        with pytest.raises(ValueError):
            edit(kw["binding"], **change)
    with pytest.raises(ValueError, match="footprint inventory"):
        compare(binding=None)
    rec = kw["records"][-1]
    floor, subject, wall = rec.immediate.objects

    def replace_objects(objects):
        snap = edit(rec.immediate, objects=objects)
        return compare(
            records=(*kw["records"][:-1], edit(rec, immediate=snap, delivery=snap))
        )

    assert (
        replace_objects((floor, edit(subject, scale=2.0), wall)).status
        == "UNSUPPORTED_GEOMETRY"
    )
    with pytest.raises(ValueError):
        replace_objects((edit(floor, scale=2.0), subject, wall))
    with pytest.raises(ValueError):
        replace_objects((subject, wall))
    with pytest.raises(ValueError):
        replace_objects((floor, subject, wall, edit(subject, identity="z")))
    from pydrake.all import RigidTransform, RollPitchYaw

    mat = RigidTransform(
        rpy=RollPitchYaw(0.01, 0.0, 0.0), p=[1.0, 2.0, 0.0]
    ).GetAsMatrix4()
    assert (
        replace_objects(
            (floor, edit(subject, matrix=tuple(map(float, mat.flat))), wall)
        ).status
        == "UNSUPPORTED_GEOMETRY"
    )
    arm = cal.arms[-1]
    t = arm.trace
    ra, rb = t.immediate.reads
    for sets, expected in ((None, "MISSING_READ"), ((), "WITNESS_CONFLICT")):
        now = edit(t.immediate, reads=(ra, edit(rb, survivors=sets)))
        updated = edit(arm, trace=edit(t, immediate=now))
        result = c.compare_geometry(
            edit(cal, arms=(*cal.arms[:3], updated)), bank, encode, **kw
        )
        assert (
            result.status == expected
            and result.candidate is None
            and result.diagnostic is None
        )
        assert (
            result.phases[-2].status == expected
            and result.phases[-1].status == "MATCHED"
        )


def test_f2_geometry_range_needs_independent_scope():
    pytest.importorskip("pydrake")
    cal, bank, kw = synthetic_geometry(shell=True)
    point = c.compare_geometry(cal, bank, encode, **kw)
    assert point.range_audit.strict is None and point.range_audit.issues == (
        "missing_bounds",
    )
    box = c.geometry.ResidualBox(
        layout_sha=kw["layout"].pin,
        lower=(-0.09, -0.09, -3.0),
        upper=(0.09, 0.09, 3.0),
        pivot="footprint_center",
    )

    def bounded(bounds):
        out = c.compare_geometry(cal, bank, encode, **kw, bounds=bounds)
        assert out.official == point.official and out.diagnostic == point.diagnostic
        assert out.decision == "NO_UPDATE" and not out.official.parameters
        return out.range_audit

    audit = bounded(box)
    assert audit.strict is True and len(audit.margins) == 4
    assert all(row.slack_m > 0 for row in audit.margins)
    for changed, reason in (
        (edit(box, pivot="other"), "unsupported_pivot"),
        (edit(box, layout_sha=h("other")), "layout_mismatch"),
        (edit(box, lower=(0.0, 0.0, 0.0), upper=(0.0, 0.0, 0.0)), "outside_bounds"),
        (edit(box, lower=(-1.0, -1.0, -10.0), upper=(1.0, 1.0, 10.0)), "margin"),
    ):
        refused = bounded(changed)
        assert refused.strict is None and any(reason in i for i in refused.issues)


@pytest.mark.parametrize(
    "expected", ["MISSING", "CONFLICT", "NO_SPACE", "FOREIGN", "DRIFT"]
)
def test_f2_use_rechecked_at_freeze_and_readback(expected):
    seed = trial()
    w = seed.window
    t = w.traces[0]
    key = "delivery" if expected in {"FOREIGN", "DRIFT"} else "immediate"
    out = getattr(t, key)
    a, b = out.reads
    value = {
        "MISSING": None,
        "CONFLICT": (h("a"),),
        "NO_SPACE": (),
        "FOREIGN": (h("intruder"),),
        "DRIFT": (h("c"),),
    }[expected]
    reads = (
        edit(a, survivors=value),
        b if expected in {"MISSING", "CONFLICT"} else edit(b, survivors=value),
    )
    t = edit(t, **{key: edit(out, reads=reads)})
    w = f.Window.decode(edit(w, traces=(t,)).encode())
    assert f.extract(w).status == "first_placement"
    assert f.audit_use(w).status == expected
    rev = review(w, seed.review.parent)
    with pytest.raises(ValueError, match="unverified experience use"):
        f.freeze(w, rev, rev.pin)
    fake = edit(seed, window=w, review=rev, bank=edit(seed.bank, review=rev.pin))
    with pytest.raises(ValueError, match="unverified experience use"):
        c.approve_v2(fake, fake.pin, encode)


def test_f2_access_unaffected_by_joint_inventory():
    w = donor()
    obs = w.observations[0]
    ctx = obs.pre.context
    ctx = edit(ctx, applicability=edit(ctx.applicability, relation="access"))
    obs = edit(obs, pre=edit(obs.pre, kind="access", context=ctx))
    w = edit(w, observations=(obs,), traces=(trace(obs, slots=""),))
    assert f.audit_use(w).status == "ACCESS"
    rev = review(w, h("parent"))
    assert f.snapshot(w, rev, rev.pin).card.kind == "access"


@pytest.mark.parametrize(
    "mode", ["exact", "other_left", "still_free", "unverified", "noop", "drift"]
)
def test_f2_use_only_consumes_complete_frozen_group(mode):
    w = donor()
    obs = w.observations[0]
    chair = f.Instance(
        identity="new",
        asset="seat",
        scale=1.0,
        matrix=(
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            2.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ),
    )
    lamp = edit(
        chair,
        identity="lamp_1",
        asset="lamp",
        matrix=(
            1.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            1.0,
            0.0,
            2.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ),
    )
    pin = f.joint_member((lamp,))
    opts = edit(obs.witnesses, members=tuple(sorted((h("a"), h("b"), pin))))
    obs = edit(
        obs, witnesses=opts, pre=edit(obs.pre, witnesses_sha=digest(opts.encode()))
    )
    t = trace(obs)
    begin = f.Snapshot(version=8, state=t.immediate.state, objects=(chair,))
    placed = edit(lamp, scale=1.1) if mode == "unverified" else lamp
    end = (
        edit(begin, version=9)
        if mode in ("noop", "drift")
        else f.Snapshot(version=9, state=h("changed"), objects=(placed, chair))
    )
    change = f.Write(
        version=9,
        before=begin,
        after=end,
        call_id="second",
        affected=begin.changes(end),
    )
    kept = (pin, h("a")) if mode == "other_left" else (pin,)
    left = {"noop": (pin,), "still_free": (pin,), "other_left": (h("a"),)}.get(mode, ())
    instant = edit(
        t.immediate, reads=tuple(edit(r, survivors=kept) for r in t.immediate.reads)
    )
    delivery = edit(
        t.delivery,
        state=end.state,
        instances=end.ids,
        version=9,
        reads=tuple(edit(r, state=end.state, survivors=left) for r in t.delivery.reads),
    )
    w = edit(
        w,
        observations=(obs,),
        traces=(edit(t, immediate=instant, delivery=delivery, subsequent=(change,)),),
    )
    assert f.extract(w).status == "first_placement"
    result = f.audit_use(w)
    assert (
        result.status
        == {
            "exact": "CONSUMED",
            "other_left": "CONSUMED",
            "still_free": "MANUAL",
            "noop": "ELIGIBLE",
            "unverified": "MANUAL",
            "drift": "DRIFT",
        }[mode]
    )
    assert result.writes == (change.pin,)
    assert result.consumed == (pin if mode in {"exact", "other_left"} else None)


def test_f2_pinned_readers_rebuild_and_disagree_with_false_success(tmp_path):
    pytest.importorskip("pydrake")
    from control import d_prepare
    from control import d_provider as dp
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    tree = tmp_path / "standalone"
    out = sdk_visit(
        tree,
        "base",
        native=True,
        sequence=("look", "list", "add"),
        release=True,
        asset_root=tree / "private",
    )
    assert out["use"] == "ELIGIBLE"
    assert {
        "observe_scene",
        f.ADD,
        "list_available_assets",
        "get_current_scene_state",
        "check_physics",
    } <= set(out["tools"])
    raw_data = (tree / "private" / "inputs.json").read_bytes()
    site = dp.Site.model_validate_json(e._wire(json.loads(raw_data)["site"]))
    pins = tuple(out["readers"])
    readers = dp.load_readers(tree, site, pins)
    private = tree / "outputs" / "scenersi" / "runfake" / "private"
    frame = f.Snapshot.decode((private / "scene.1.json").read_bytes())
    new = next(row for row in frame.objects if row.identity == "sofa_1")

    def read(objects):
        snap = edit(frame, objects=tuple(reversed(objects)), state=h("probe"))
        a, b = (fn(snap.encode(), "delivery") for fn in readers.values())
        assert a != b and edit(a, reader=b.reader) == b
        return a

    result = read(frame.objects)
    assert result.guards.safe and result.target and len(result.survivors) == 1

    def change(x, y, rot=1.0):
        matrix = (
            rot,
            0.0,
            0.0,
            x,
            0.0,
            rot,
            0.0,
            y,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )
        return read(
            [o if o != new else edit(new, matrix=matrix) for o in frame.objects]
        )

    assert change(1.0, 2.0, -1.0).target is False
    assert change(1.5, 2.0).target is False
    assert change(-0.15, 2.0).guards.collision is False
    assert change(-3.4, -3.0).guards.passage is False
    assert change(4.0, 2.0).guards.constraints is False
    assert change(0.82, 2.0).guards.collision is None
    assert change(1.24, 2.0).target is None
    assert (
        read([o for o in frame.objects if o.identity != "shelf_0"]).guards.safe is False
    )
    for reader in readers.values():
        tilted = tuple(edit(o, scale=1.1) if o == new else o for o in frame.objects)
        assert reader(edit(frame, objects=tilted).encode(), "instant") is None
    with pytest.raises(ValueError):
        dp.load_readers(tree, site, (pins[0], pins[0]))
    with pytest.raises(ValueError):
        dp.load_readers(tree, edit(site, duty=edit(site.duty, frame=h("wrong"))), pins)
    path = tree / "control" / "readers" / (pins[0] + ".py")
    with path.open("ab") as stream:
        stream.write(b"# changed")
    with pytest.raises(ValueError, match="release drift"):
        dp.load_readers(tree, site, pins)
    with (tree / "private" / "seat.obj").open("ab") as stream:
        stream.write(b"# changed")
    with pytest.raises(ValueError, match="changed reader asset"):
        dp.load_readers(tree, site, tuple(reversed(pins)))
    with pytest.raises(ValueError, match="unexpected draft"):
        d_prepare.prepare(tree, b"{}", h("other"))


def parent_example(draft, root):
    """Supply a synthetic doorway, floor and actual SDF render and collision references."""
    site = draft["site"]
    site["config"]["rendering"] = {
        "layout": "top_plus_sides",
        "top_view_width": 1536,
        "top_view_height": 1536,
        "side_view_width": 1536,
        "side_view_height": 1536,
        "side_view_count": 1,
        "taa_samples": 4,
    }
    site["room"]["room_geometry"]["openings"] = [
        {
            "opening_id": "south_entry",
            "opening_type": "open",
            "wall_direction": "south",
            "center_world": [-3.45, -4.0, 1.05],
            "width": 0.9,
            "sill_height": 0.0,
            "height": 2.1,
            "clearance_bbox_min": None,
            "clearance_bbox_max": None,
            "wall_start": [-4.0, -4.0],
            "wall_end": [4.0, -4.0],
            "position_along_wall": 0.10,
            "wall_inward_normal": [0.0, 1.0],
        }
    ]

    def sdf(link, parts):
        return (
            '<sdf version="1.9"><model name="fixture"><link name="'
            + link
            + '">'
            + "".join(
                f'<{role} name="{role}_{i}"><pose>{pos} 0 0 0</pose><geometry>{shape}</geometry></{role}>'
                for i, (pos, shape) in enumerate(parts)
                for role in ("visual", "collision")
            )
            + "</link></model></sdf>"
        )

    parts = [
        ("0 0 -0.05", "8 8 0.1"),
        ("0 4.05 1.25", "8 0.1 2.5"),
        ("-4.05 0 1.25", "0.1 8 2.5"),
        ("4.05 0 1.25", "0.1 8 2.5"),
        ("0.5 -4.05 1.25", "7 0.1 2.5"),
        ("-3.95 -4.05 1.25", "0.1 0.1 2.5"),
    ]
    (root / "layout.sdf").write_text(
        sdf(
            "room_geometry_body_link",
            [(p, f"<box><size>{size}</size></box>") for p, size in parts],
        )
    )
    for k, asset in site["assets"].items():
        asset["sdf_path"] = k + ".sdf"
        (root / (k + ".sdf")).write_text(
            sdf("body", [("0 0 0", f"<mesh><uri>{k}.obj</uri></mesh>")])
        )
    for row in site["room"]["objects"].values():
        row["sdf_path"] = row["geometry_path"].replace(".obj", ".sdf")
    return draft


def change_parent(draft, root, case):
    """One independent change to the same unsigned parent."""
    import trimesh

    site = draft["site"]
    notes = draft["geometry"]
    options = notes["options"]
    fixed = site["room"]["objects"]["sofa_0"]
    if case in {"mesh_only", "all_wide"}:
        mesh = trimesh.load(root / "seat.obj", force="mesh")
        mesh.apply_scale([1 / 0.55, 1, 1])
        mesh.export(root / "seat.obj")
    if case in {"instance_only", "all_wide"}:
        for row in [fixed, site["assets"]["seat"]] if case == "all_wide" else [fixed]:
            row["bbox_min"][0], row["bbox_max"][0] = -1.0, 1.0
    if case in {"same", "turn", "uncertain"}:
        options[1][0].update(options[0][0])
        if case == "turn":
            options[1][0]["yaw_deg"] = 360.0
        if case == "uncertain":
            options[1][0]["x"] = 5e-9
    if case == "outside":
        notes["passages"] = [[9.0, 9.0, 11.0, 11.0]]
    if case == "island":
        notes["passages"].append([2.0, -3.0, 3.0, -2.0])
    if case == "no_door":
        site["room"]["room_geometry"]["openings"] = []
    if case == "sealed_door":
        p = root / "layout.sdf"
        p.write_text(
            p.read_text()
            .replace("0.5 -4.05", "0 -4.05")
            .replace("7 0.1 2.5", "8 0.1 2.5")
        )
    if case == "bad_render":
        site["config"]["rendering"].update(
            top_view_width=768,
            top_view_height=768,
            side_view_count=2,
            side_view_width=384,
            side_view_height=384,
        )
    if case in {"child", "child_drift"}:
        scene = trimesh.Scene()
        scene.graph.update(
            frame_to="parent",
            matrix=trimesh.transformations.translation_matrix([0, 0.35, 0]),
        )
        for sign in [-1, 1]:
            scene.add_geometry(
                trimesh.creation.box(extents=[0.55, 0.7, 0.76]),
                parent_node_name="parent",
                transform=trimesh.transformations.translation_matrix(
                    [sign * (0.5 if case == "child_drift" else 0.275), 0.0, 0.0]
                ),
            )
        (root / "seat.glb").write_bytes(scene.export(file_type="glb"))
        fixed["geometry_path"] = site["assets"]["seat"]["geometry_path"] = "seat.glb"
        p = root / "seat.sdf"
        p.write_text(p.read_text().replace("seat.obj", "seat.glb"))
    if case in {"collision", "proxy"}:
        p = root / "seat.sdf"
        mesh = trimesh.load(root / "seat.obj", force="mesh")
        if case == "collision":
            mesh.apply_translation([0.5, 0.0, 0.0])
        mesh.export(root / "proxy.obj")
        left, right = p.read_text().split("<collision")
        p.write_text(left + "<collision" + right.replace("seat.obj", "proxy.obj"))


def test_parent_geometry_before_claim(tmp_path, monkeypatch):
    """Use new draft bytes per scenario, never a replayed claim or stale file digest."""
    import shutil
    from types import SimpleNamespace
    from unittest.mock import patch

    from control import d_prepare, d_render
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    pytest.importorskip("pydrake")

    class Unsigned(Exception):
        pass

    def capture(tree, raw, expected):
        assert digest(raw) == expected
        raise Unsigned(raw)

    base = tmp_path / "base"
    with (
        patch.object(d_prepare, "prepare", capture),
        pytest.raises(Unsigned) as stopped,
    ):
        sdk_visit(
            base,
            "base",
            native=True,
            sequence=("list", "look", "add"),
            release=True,
            asset_root=base / "private",
        )
    for case in (
        "control",
        "child",
        "proxy",
        "child_drift",
        "mesh_only",
        "all_wide",
        "instance_only",
        "same",
        "turn",
        "outside",
        "bad_render",
        "island",
        "no_door",
        "sealed_door",
        "uncertain",
        "collision",
        "duplicate",
    ):
        tree = tmp_path / case
        shutil.copytree(base, tree)
        draft = json.loads(stopped.value.args[0])
        change_parent(draft, tree / "private", case)
        raw = e._wire(draft)
        if case == "duplicate":
            shutil.copyfile(
                tree / "pixels" / "0_top.png", tree / "pixels" / "0_side.png"
            )

        def render(site, scene, assets, tree=tree):
            renderer = SimpleNamespace(render_scene=lambda *a, **kw: tree / "pixels")
            tools = d_prepare.native_tools(
                scene, assets, site.config, renderer=renderer
            )
            return tools, d_render.observe_tools(tree, tools)

        monkeypatch.setattr(d_render, "native", render)
        if case in ("control", "child", "proxy"):
            row = d_prepare.prepare(tree, raw, digest(raw))
            assert len(row["options"]) == 2 and row["preview"]["inventory"] == 4
            assert len(row["preview"]["views"]) == 2
            if case == "proxy":
                assert "proxy.obj" in row["files"]
        else:
            with pytest.raises((ValueError, e.vision.FeedbackError)):
                d_prepare.prepare(tree, raw, digest(raw))
            assert not (tree / "private" / "inputs.json").exists()
        assert not (tmp_path / "opsd_ledger").exists()


def test_parent_indistinguishable_multisets():
    from control.d_prepare import Limits, Placement, geo

    limits = Limits(
        max_error_m=0.12,
        facing_deg=8.0,
        floor_error_m=0.002,
        uncertainty_m=1e-8,
        uncertainty_deg=1e-7,
    )
    left = Placement(asset="lamp", x=-0.0, y=0.0, yaw_deg=-360.0)
    right = Placement(asset="lamp", x=2.0, y=1.0, yaw_deg=90.0)
    same = Placement(asset="lamp", x=0.0, y=-0.0, yaw_deg=0.0)
    assert left.instance(0).pin == same.instance(0).pin
    with pytest.raises(ValueError, match="indistinguishable"):
        geo.distinct(((left, right), (right, same)), limits)


def probe_case(kind="positive", *, seed=None):
    """Register before constructing the first ADD. Nothing is frozen from a winning label."""
    from scenesmith.scene_expert.slow_memory.opsd import calibration_probe as probe

    frozen = []

    def register(reg, bank, **inputs):
        bound = (0.0, 0.0, 0.0) if kind == "outside" else (0.09, 0.09, 3.0)
        bounds = c.geometry.ResidualBox(
            layout_sha=inputs["layout"].pin,
            lower=tuple(-x for x in bound),
            upper=bound,
            pivot="footprint_center",
        )
        plan = probe.freeze(reg, bank, bounds=bounds, **inputs)
        frozen.append((plan, plan.pin))

    cal, bank, kw = synthetic_geometry(
        seed,
        shell=True,
        native_loss=kind if kind in {"exchange", "partial", "none"} else None,
        preregister=register,
        tie=kind == "tie",
    )
    plan, pin = frozen[0]
    records = kw["records"]
    m = cal.arms[-1]
    trace_m = m.trace
    now = trace_m.immediate
    if kind == "program":
        plan = None
    if kind == "receipt":
        records = (*records[:3], edit(records[-1], receipt=records[1].receipt))
    if kind == "changed":
        plan = edit(plan, program=h("different"))
    if kind in {
        "missing",
        "conflict",
        "drift",
        "harm",
        "consumed",
        "substitution",
        "partial_write",
    }:
        if kind == "missing":
            out = edit(now, reads=(edit(now.reads[0], survivors=None), now.reads[1]))
        elif kind == "harm":
            out = edit(
                now,
                reads=(
                    edit(
                        now.reads[0], guards=edit(now.reads[0].guards, collision=False)
                    ),
                    now.reads[1],
                ),
            )
        elif kind in {"drift", "conflict"}:
            out = edit(now, reads=tuple(edit(r, survivors=()) for r in now.reads))
        else:
            before = records[-1].immediate
            group = plan.layout.candidates[0]
            extras = tuple(
                f.Instance(
                    identity=f"extra_{k}",
                    asset="seat" if kind == "substitution" else box.asset,
                    scale=1.0,
                    matrix=(
                        1.0,
                        0.0,
                        0.0,
                        box.pose[0],
                        0.0,
                        1.0,
                        0.0,
                        box.pose[1],
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                    ),
                )
                for k, box in enumerate(group)
            )
            if kind == "partial_write":
                extras = extras[:1]
            after = f.Snapshot(
                version=before.version + 1,
                state=h("consumed"),
                objects=tuple(
                    sorted((*before.objects, *extras), key=lambda a: a.identity)
                ),
            )
            write = f.Write(
                version=after.version,
                before=before,
                after=after,
                call_id="later",
                affected=before.changes(after),
            )
            out = edit(
                now,
                version=after.version,
                state=after.state,
                instances=after.ids,
                reads=tuple(
                    edit(
                        r,
                        state=after.state,
                        survivors=(c.geometry._key(plan.layout.candidates[1]),),
                    )
                    for r in now.reads
                ),
            )
            trace_m = edit(trace_m, subsequent=(write,))
            records = (*records[:3], edit(records[-1], delivery=after))
        trace_m = edit(
            trace_m, immediate=out if kind == "conflict" else now, delivery=out
        )
        cal = edit(cal, arms=(*cal.arms[:3], edit(m, trace=trace_m)))
    return plan, pin, cal, bank, encode, records


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("positive", "TEST_CANDIDATE"),
        ("none", "TEST_CANDIDATE"),
        ("tie", "FAST_ONLY"),
        ("exchange", "NATIVE_LOSS"),
        ("partial", "NATIVE_LOSS"),
        ("outside", "UNPROVED_RANGE"),
        ("program", "MISSING_PROGRAM"),
        ("missing", "MISSING_READ"),
        ("drift", "UNLOGGED_DRIFT"),
        ("conflict", "WITNESS_CONFLICT"),
        ("harm", "STOP_HARM"),
        ("consumed", "CONSUMED"),
    ],
)
def test_precommitted_probe(kind, expected):
    pytest.importorskip("pydrake")
    from scenesmith.scene_expert.slow_memory.opsd import calibration_probe as probe

    inputs = probe_case(kind)
    legacy = c.qualify(*inputs[2:5]).encode()
    row = probe.evaluate(*inputs)
    assert row.status == expected
    assert row.decision == "NO_UPDATE"
    assert (
        c.qualify(*inputs[2:5]).encode() == legacy
        and inputs[2].registration.fit is None
    )
    if expected == "TEST_CANDIDATE":
        assert row.test_field == "x" and row.envelope.strict
        assert row.contrast.status == "QUALIFY_LOCAL" and not row.contrast.authorized
        assert row.legacy_status == "UNKNOWN"
        assert len(row.phases) == 8 and all(
            r.recomputed and r.status == "MATCHED" for r in row.phases
        )
    else:
        assert row.test_field is None
    if expected == "CONSUMED":
        assert len(row.phases) == 8 and row.consumed == (
            c.geometry._key(inputs[0].layout.candidates[0]),
        )


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("receipt", "receipt substitution"),
        ("changed", "changed program"),
        ("substitution", "unbound additions"),
        ("partial_write", "incomplete consumption"),
    ],
)
def test_rejected_probe(kind, reason):
    pytest.importorskip("pydrake")
    from scenesmith.scene_expert.slow_memory.opsd import calibration_probe as probe

    with pytest.raises(ValueError, match=reason):
        probe.evaluate(*probe_case(kind))


def linked_geometry_probe(tree):
    """Follow one synthetic sealed first placement through retrieval, without issuing C."""
    from scenesmith.scene_expert.slow_memory.opsd import calibration_probe as probe
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as entry

    cold = sdk_visit(
        tree,
        "base",
        native=True,
        sequence=("list", "look", "add"),
        release=True,
        asset_root=tree / "private",
    )
    directory = tree / "outputs" / "scenersi" / "runfake" / "private"
    for name, expected in json.loads(
        (directory / "evidence.sha256.json").read_bytes()
    ).items():
        assert digest((directory / name).read_bytes()) == expected
    outer = entry.ColdPlan.decode((directory / "outer.json").read_bytes())
    w = f.Window.decode((directory / "window.json").read_bytes())
    extracted = f.extract(w)
    assert extracted.encode() == (directory / "extraction.json").read_bytes()
    assert w.source == f.component(outer.assignment, "synthetic")
    assert w.pin == cold["window"] and cold["writes"] == 0
    assert extracted.status == "first_placement" and extracted.event
    # Reuse only the existing trial's registration template and arm isolation metadata.
    # Rebuild the arm traces after committing the joint geometry, not the legacy fit.
    seed = trial(native=(outer, w))
    inputs = probe_case(seed=seed)
    plan, pin, cal, bank, _, _ = inputs
    assert (
        bank.card.event_sha == digest(extracted.event.encode())
        and bank.card.evidence_sha == extracted.pin
    )
    obs = cal.registration.observations[-1]
    card = bank.retrieve(cal.registration.source, obs)
    assert card is not None and digest(card) == bank.card.visible_sha
    assert (
        c.inject(cal.registration.original, cal.registration.offset, "M", card)
        == cal.arms[-1].sent
    )
    row = probe.evaluate(*inputs)
    assert (
        plan.pin == pin == row.plan
        and row.test_field == "x"
        and row.decision == "NO_UPDATE"
    )
    return cold, inputs, row


def test_first_placement_to_geometry_probe(tmp_path):
    pytest.importorskip("pydrake")
    cold, _, row = linked_geometry_probe(tmp_path / "synthetic")
    assert cold["duplicate"] == 2 and cold["requests"] == 4
    assert row.status == "TEST_CANDIDATE" and row.legacy_status == "UNKNOWN"


def _origin_fixture(tree, draft, runtime):
    import shutil

    from control import d_registered, d_render
    from scenesmith.scene_expert.qwen4 import observation as vision

    root = tree / "private"
    args = draft["geometry"]
    args.update(partner="seat", table="table")
    args["options"] = [
        [{"asset": "lamp", "x": x, "y": y, "yaw_deg": 0.0}]
        for x, y in ((0.0, -2.0), (1.0, 2.0), (10.0, 2.0))
    ]
    # Frozen synthetic obligation. Real assets, regions and original-language spans are PI supplied.
    draft.update(
        seed=23,
        roster=[
            {
                "name": "next",
                "assets": ["lamp"],
                "count": 1,
                "span": "one lamp",
                "region": [-11.0, -4.0, 11.0, 4.0],
                "z": [-0.01, 0.01],
                "yaw": [0.0, 360.0],
                "upright_deg": 1.0,
            }
        ],
        menus={"1": args["options"]},
    )
    parent = d_registered.Parent(raw(draft), root, "seat", "table")
    shutil.copytree(tree / "pixels", root / "origin_views")
    draft["origin_review"] = {
        "files": parent.files,
        "parent": digest(parent.initial_bytes),
        "inventory": d_render._inventory(parent.initial),
        "registry": digest(d_render.e._wire(runtime.inventory)),
        "views": vision.media(vision.render_urls(root / "origin_views")),
        "assets_required_for_protection": ["seat", "table", "lamp"],
        "review_reserve_ms": 1000,
    }
    data = raw(draft)
    (root / "inputs.json").write_bytes(data)
    from pathlib import Path

    ctrl = tree / "control"
    pins = []
    for name in ("d_read_sat.py", "d_read_poly.py"):
        data_src = (Path(__file__).resolve().parents[2] / "control" / name).read_bytes()
        (ctrl / name).write_bytes(data_src)
        pins.append(digest(data_src))
    return data, pins


def registered_visit(tree, early=None):
    original = (
        "A seat near a table. Place a second facing seat. Leave space for one lamp."
    )

    def capture(cap, runtime, data, sent):
        return _release_fixture(
            tree, cap.plan, original, data, runtime, sent, registered=True, early=early
        )

    return sdk_visit(
        tree,
        "base",
        native=True,
        sequence=("list", "look", "seat0", "look", early, "table0", "look")
        if early
        else ("list", "look", "seat0", "look", "table0", "look", "add"),
        release=True,
        asset_root=tree / "private",
        prefix=capture,
        original=original,
    )


@pytest.fixture(scope="module")
def registered_sample(tmp_path_factory):
    pytest.importorskip("pydrake")
    tree = tmp_path_factory.mktemp("signed_origin") / "release"
    return tree, registered_visit(tree)


@pytest.mark.parametrize(
    "action,expected", [("add", "ALREADY_PLACED"), ("fail", "PRIOR_TARGET_ATTEMPT")]
)
def test_registered_earlier_target_stops_before_forward(tmp_path, action, expected):
    pytest.importorskip("pydrake")
    tree = tmp_path / "release"
    terminal = registered_visit(tree, early=action)
    assert terminal["reason"] == expected and terminal["checkpoint"] is None
    assert terminal["turns"][-2]["callbacks"][0]["role"] == "second_sofa"
    assert "reply" not in terminal["turns"][-1]


def test_registered_origin_to_signed_delivery(registered_sample):
    tree, report = registered_sample
    assert report["official"] == "first_placement" and report["writes"] == 0
    private = tree / "outputs/scenersi/runfake/private"
    view = json.loads((private / "local_view.json").read_bytes())
    intent = json.loads((private / "continue_request.json").read_bytes())
    assert view["k0"] == intent["k0"] == 6 and view["requests"] == 8
    assert view["request_map"][6]["request"] == intent["request"]
    assert view["events"][0]["instant"] and view["events"][0]["delivery"]
    checkpoint = json.loads((private / "prefix/checkpoint.json").read_bytes())
    row = checkpoint["turns"][-1]["opportunity"]
    assert (
        len(row["universe"]) == 3
        and len(row["options"]) == 2
        and row["roles"]["remaining"] == {"next": 1}
    )
    assert [
        c["role"] for t in view["request_map"] for c in t["callbacks"] if c["role"]
    ] == ["first_sofa", "table", "second_sofa"]
    assert report["duplicate"] == 2 and intent["remaining"]["calls"] == 6
    assert (private / "prefix/continuation.intent").is_file()


@pytest.mark.parametrize(
    "case", ["three", "one", "tampered_exclusion", "earlier_second"]
)
def test_registered_real_readers_on_captured_frame(registered_sample, case, tmp_path):
    from control import d_prefix, d_registered
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    tree, _ = registered_sample
    root = tree / "private"
    source = json.loads((root / "inputs.json").read_bytes())
    archive = tree / "outputs/scenersi/runfake/private/prefix"
    seal = json.loads((archive / "checkpoint.json").read_bytes())
    row = seal["turns"][-1]
    frame = d_prefix.Blobs(archive / "blobs").json(row["room"])
    if case in {"three", "one"}:
        alternatives = source["geometry"]["options"]
        alternatives[-1][0].update(x=2.5 if case == "three" else 10.5, y=-2.0)
        if case == "one":
            alternatives[1][0]["x"] = 10.0
        source["menus"]["1"] = alternatives
        fresh = d_registered.Parent(raw(source), root, "seat", "table")
        result = fresh.assess(frame, listed=True, viewed=True, missed=False)
        assert len(result["options"]) == (3 if case == "three" else 1), result
        assert result["status"] == ("READY" if case == "three" else "NO_SPACE")
    else:
        parent = d_registered.Parent(
            (root / "inputs.json").read_bytes(), root, "seat", "table"
        )
        if case == "earlier_second":
            # Same registered target is identified even when the actual native ADD was refused.
            prior = d_prefix._frame(
                d_prefix.Blobs(archive / "blobs"), row["room"], parent, seal["writes"]
            )
            call = {
                "function": {
                    "name": f.ADD,
                    "arguments": json.dumps({"asset_id": "seat"}),
                }
            }
            assert parent.execution_role(prior, call) == "second_sofa"
            assert (
                parent.assess(frame, listed=True, viewed=True, missed=True)["status"]
                == "ALREADY_PLACED"
            )
            return
        import shutil

        clone = tmp_path / "changed"
        shutil.copytree(archive, clone)
        outcome = row["opportunity"]
        rejected = next(k for k in outcome["universe"] if k not in outcome["options"])
        witness = next(iter(outcome["dispositions"].values()))
        flags = witness[rejected]
        flags[next(k for k, v in flags.items() if v is False)] = True
        altered = e._wire(seal)
        (clone / "checkpoint.json").write_bytes(altered)
        with pytest.raises(ValueError, match="unreproducible opportunity"):
            d_prefix.restore(
                clone,
                digest(altered),
                json.loads((clone / "scope.json").read_bytes()),
                parent,
            )


@pytest.mark.parametrize(
    "total,positions,overlap,status,remaining",
    [
        (1, [], False, "OUTSTANDING", 1),
        (1, [0.0], False, "FULFILLED", 0),
        (2, [0.0], False, "OUTSTANDING", 1),
        (1, [2.0], False, "NEEDS_REPAIR", 1),
        (1, [0.0], True, "AMBIGUOUS", 1),
        (1, [0.0, 0.5], False, "EXCESS", -1),
    ],
)
def test_registered_role_counts(total, positions, overlap, status, remaining):
    from control.d_registered import Role, account

    role = Role(
        name="lamp",
        count=total,
        assets=("test",),
        span="lamp",
        region=(-1.0, -1.0, 1.0, 1.0),
        z=(0.0, 0.1),
        yaw=(0.0, 360.0),
        upright_deg=1.0,
    )
    roster = [role, edit(role, name="desk")] if overlap else [role]
    poses = {
        str(i): f.Measured(
            asset_id="test", x=x, y=0.0, z=0.0, yaw=0.0, roll=0.0, pitch=0.0
        )
        for i, x in enumerate(positions)
    }
    result = account(roster, poses)
    assert result["status"] == status and result["remaining"]["lamp"] == remaining
    assigned = [obj for rows in result["satisfied"].values() for obj in rows]
    assert len(assigned) == len(set(assigned))


@pytest.mark.parametrize(
    "safe,expected", [(3, ["c", "a", "b"]), (2, ["c", "a"]), (1, ["c"])]
)
def test_registered_member_projection(safe, expected):
    from control.d_registered import decide

    ids = ["c", "a", "b"]
    witnesses = [
        {
            k: {
                "support": True,
                "collision": i < safe,
                "passage": True,
                "constraints": True,
            }
            for i, k in enumerate(ids)
        }
        for _ in range(2)
    ]
    assert decide(ids, witnesses) == expected


@pytest.mark.parametrize("fault", ["unknown", "dissent", "missing"])
def test_registered_member_stop(fault):
    from control.d_registered import decide

    rows = [
        {
            "x": {
                "support": True,
                "collision": True,
                "passage": True,
                "constraints": True,
            }
        }
        for _ in range(2)
    ]
    if fault == "missing":
        rows[0].clear()
    else:
        rows[0]["x"]["support"] = None if fault == "unknown" else False
    with pytest.raises(ValueError):
        decide(["x"], rows)


@pytest.mark.parametrize(
    "fault", ["request", "prefix", "scope", "key", "expiry", "domain"]
)
def test_registered_distinct_signed_continuation(fault):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from control.d_cold_visit import verify_continuation
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    key = Ed25519PrivateKey.generate()
    material = {
        "scope": h("original"),
        "request": h("pending"),
        "prefix": h("prefix"),
        "deadline_ns": 20,
    }
    encoded = e._wire(material)
    domain = b"SceneRSI/cold.3/continue\0"

    def proof(prefix):
        return e._wire(
            {"material": material, "signature_hex": key.sign(prefix + encoded).hex()}
        )

    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    assert verify_continuation(proof(domain), material, public, 19) is None
    wire = proof(b"prefix/" if fault == "domain" else domain)
    if fault == "key":
        public = (
            Ed25519PrivateKey.generate()
            .public_key()
            .public_bytes(Encoding.Raw, PublicFormat.Raw)
        )
    expected = (
        {**material, fault: h("foreign")}
        if fault in {"scope", "request", "prefix"}
        else material
    )
    with pytest.raises(ValueError):
        verify_continuation(wire, expected, public, 20 if fault == "expiry" else 19)


def prefix_render(root):
    """State-dependent synthetic orthographic views supplied only to the offline fixture."""
    from PIL import Image, ImageDraw

    from scenesmith.scene_expert.qwen4 import observation as vision

    path = root / "prefix_test_cameras"
    path.mkdir()

    def render(scene, **kwargs):
        for i, name in enumerate(vision.VIEWS):
            img = Image.new("RGB", (1536, 1536), (48, 80 + 40 * i, 64))
            draw = ImageDraw.Draw(img)
            for obj in scene.objects.values():
                x, y, z = obj.transform.translation()
                u, v = 768 + int(140 * x), 768 - int(140 * (y if not i else z))
                draw.rectangle((u - 20, v - 20, u + 20, v + 20), fill=(250, 195, 63))
            img.save(path / (name + ".png"))
        return path

    return render


def prefix_visit(
    tree,
    sequence=("list", "look", "seat0", "look", "table0", "look", "add"),
    *,
    hold=None,
):
    """Create an empty RoomScene. Only native SDK callbacks can place the first two objects."""
    import asyncio

    from agents import SQLiteSession

    from control import d_prefix
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as entry

    def capture(cap, runtime, data, sent):
        draft = json.loads(data)
        duty = draft["site"]["duty"]
        for key in ("initial", "generator", "tolerance", "candidates"):
            del duty[key]
        draft["geometry"] = {
            "partner": "seat",
            "table": "table",
            "local_front": [-1.0, 0.0],
            "limits": {
                "max_error_m": 0.12,
                "facing_deg": 8.0,
                "floor_error_m": 0.002,
                "uncertainty_m": 1e-8,
                "uncertainty_deg": 1e-7,
            },
            "passages": [[-4.0, -4.0, -3.0, -2.0]],
            "options": [
                [{"asset": "lamp", "x": x, "y": y, "yaw_deg": 0.0}]
                for x, y in [(0.0, -2.0), (1.0, 2.0)]
            ],
        }
        frozen = entry._wire(draft)
        root = runtime.scene.scene_dir
        parent = d_prefix.Parent(frozen, root, "seat", "table")
        (cap.private / "prefix_draft.json").write_bytes(frozen)
        sid = "synthetic-prefix-session"
        checked = []

        async def accept(journal, request):
            seal = json.loads((journal.directory / "checkpoint.json").read_bytes())
            assert len(sent) == seal["event"] and not journal.closed
            assert not (journal.directory / "continuation.intent").exists()
            if hold:
                hold(journal, request)
            saved, wire = d_prefix.restore(
                journal.directory, journal.first, journal.scope, parent
            )
            assert d_prefix.restore(
                journal.directory, journal.first, journal.scope, parent
            ) == (saved, wire)
            assert request.content == wire and saved == runtime.scene.to_state_dict()
            checked.append(digest(wire))
            return journal.first

        with_session = SQLiteSession(sid, db_path=tree / "session.sqlite")
        try:
            j = asyncio.run(
                d_prefix.rehearse(
                    runtime, parent, cap, cap.plan.budget, 23, with_session, accept
                )
            )
        finally:
            with_session.close()
        assert j.closed
        if j.first:
            marker = json.loads((j.directory / "checkpoint.json").read_bytes())
            assert checked == [digest(sent[marker["event"]])]
        return j, parent, sent

    return sdk_visit(tree, "base", native=True, sequence=sequence, prefix=capture)


@pytest.fixture(scope="module")
def first_prefix_example(tmp_path_factory):
    pytest.importorskip("pydrake")
    return prefix_visit(tmp_path_factory.mktemp("cold_origin"))


def test_prefix_recovery_first_opportunity(first_prefix_example):
    j, _, sent = first_prefix_example
    seal = json.loads((j.directory / "checkpoint.json").read_bytes())
    assert seal["event"] == 6 and seal["writes"] == 2
    assert [t["opportunity"]["status"] for t in seal["turns"]] == [
        "NO_OPPORTUNITY",
        "NO_OPPORTUNITY",
        "NO_OPPORTUNITY",
        "NO_OPPORTUNITY",
        "NO_OPPORTUNITY",
        "NEEDS_OBSERVATION",
        "READY",
    ]
    assert seal["remaining"]["calls"] == 6 and seal["remaining"]["tokens"] == 196
    assert len(seal["turns"][-1]["opportunity"]["options"]) == 2 and len(sent) == 8


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("wrong_receipt", "receipt/geometry mismatch"),
        ("swap_views", "bad observation callback"),
        ("missing_turn", "broken turn chain"),
        ("missing_callback", "missing callback"),
        ("new_session", "invalid stopping point"),
        ("more_budget", "invalid stopping point"),
        ("wrong_previous", "broken turn chain"),
        ("derived_draft", "unreproducible opportunity"),
        ("truncated_sqlite", "SDK history differs from original calls"),
    ],
)
def test_prefix_restore_rejects_inconsistent_evidence(
    first_prefix_example, tmp_path, fault, reason
):
    import os

    from control import d_prefix

    j, parent, _ = first_prefix_example
    seal = json.loads((j.directory / "checkpoint.json").read_bytes())
    os.link(j.directory / "scope.json", tmp_path / "scope.json")
    blobs = d_prefix.Blobs(tmp_path / "blobs")
    blobs.root.mkdir()
    for source in j.blobs.root.iterdir():
        os.link(source, blobs.root / source.name)
    turns = seal["turns"]
    if fault == "wrong_receipt":
        event = turns[2]["callbacks"][0]
        receipt = blobs.json(event["output"])
        receipt["position"]["x"] += 1
        event["output"] = blobs.put(raw(receipt))
    elif fault == "swap_views":
        turns[5]["callbacks"][0]["views"].reverse()
    elif fault == "missing_turn":
        del turns[3]
    elif fault == "missing_callback":
        turns[2]["callbacks"].clear()
    elif fault == "new_session":
        seal["session"] += ":fresh"
    elif fault == "more_budget":
        seal["remaining"]["calls"] += 1
    elif fault == "wrong_previous":
        request = blobs.json(turns[3]["dispatch"])
        request["designer_binding"]["previous_response_sha256"] = turns[0]["reply"]
        turns[3]["dispatch"] = blobs.put(raw(request))
    elif fault == "truncated_sqlite":
        seal["session_items"] = blobs.put(raw(blobs.json(seal["session_items"])[:-1]))
    else:
        turns[-1]["opportunity"]["draft"] = j.scope["draft"]
    changed = raw(seal)
    (tmp_path / "checkpoint.json").write_bytes(changed)
    with pytest.raises(ValueError, match=reason):
        d_prefix.restore(tmp_path, digest(changed), j.scope, parent)


@pytest.mark.parametrize(
    "actions,reason,writes,forwards",
    [
        (("list", "look"), "NO_OPPORTUNITY", 0, 3),
        (("list", "look", "seat0", "look"), "NO_OPPORTUNITY", 1, 5),
        (("list", "look", "table0", "look"), "NO_OPPORTUNITY", 1, 5),
        (
            ("list", "look", "seat0", "look", "add", "table0", "look"),
            "ALREADY_PLACED",
            2,
            5,
        ),
    ],
)
def test_prefix_no_choice_keeps_denominator(
    tmp_path, actions, reason, writes, forwards
):
    pytest.importorskip("pydrake")
    journal, _, sent = prefix_visit(tmp_path, sequence=actions)
    final = json.loads((journal.directory / "terminal.json").read_bytes())
    assert (
        final["status"] == "NO_OPPORTUNITY"
        and final.get("reason", final["status"]) == reason
    )
    assert len(sent) == forwards and final["writes"] == writes
    assert (
        journal.first is None
        and not (journal.directory / "continuation.intent").exists()
    )


@pytest.mark.parametrize(
    "case,expected,count",
    [
        ("missing_asset", "MISSING_ASSET", None),
        ("one_feasible", "NO_SPACE", 1),
        ("two_of_three", "READY", 2),
    ],
)
def test_prefix_registered_joint_space(first_prefix_example, case, expected, count):
    from control import d_prefix

    journal, origin, _ = first_prefix_example
    source = json.loads(origin.draft)
    placements = source["geometry"]["options"]
    if case == "missing_asset":
        source["site"]["visible"].remove("lamp")
        del source["site"]["assets"]["lamp"]
    else:
        # An out-of-room option must remain in the registered universe even when infeasible.
        outside = [{**placements[0][0], "x": 10.0}]
        if case == "one_feasible":
            placements[1] = outside
        else:
            placements.append(outside)
    parent = d_prefix.Parent(raw(source), origin.root, "seat", "table")
    seal = json.loads((journal.directory / "checkpoint.json").read_bytes())
    frame = journal.blobs.json(seal["turns"][-1]["room"])
    observed = parent.assess(frame, listed=True, viewed=True, missed=False)
    assert observed["status"] == expected
    if count is not None:
        assert len(observed["options"]) == count and len(
            observed["all_options"]
        ) == len(placements)


def test_prefix_live_continuation_rejects_replaced_or_spent_request(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from openai import APIConnectionError

    from control import d_prefix
    from scenesmith.scene_expert.qwen4 import designer_session as sdk

    pytest.importorskip("pydrake")
    seen = []

    def interfere(journal, request):
        deadline = journal.scope["deadline_ns"]
        ticks = iter((deadline - 1, deadline))
        with monkeypatch.context() as local:
            local.setattr(
                d_prefix, "time", SimpleNamespace(time_ns=lambda: next(ticks))
            )
            with pytest.raises(ValueError, match="expired during verification"):
                journal.resume_rehearsal(request, journal.first)
            assert not (journal.directory / "continuation.intent").exists()
        with monkeypatch.context() as local:
            local.setattr(
                d_prefix,
                "time",
                SimpleNamespace(time_ns=lambda: journal.scope["deadline_ns"]),
            )
            with pytest.raises(ValueError, match="invalid continuation"):
                journal.resume_rehearsal(request, journal.first)
        with pytest.raises(ValueError, match="invalid continuation"):
            journal.resume_rehearsal(object(), journal.first)
        token = sdk.ACTIVE.set(None)
        try:
            with pytest.raises(ValueError, match="invalid continuation"):
                journal.resume_rehearsal(request, journal.first)
        finally:
            sdk.ACTIVE.reset(token)
        journal.resume_rehearsal(request, journal.first)
        with pytest.raises(FileExistsError, match="already claimed"):
            journal.resume_rehearsal(request, journal.first)
        seen.append(journal)

    with pytest.raises(APIConnectionError) as failed:
        prefix_visit(tmp_path, hold=interfere)
    assert isinstance(failed.value.__cause__, FileExistsError)
    (journal,) = seen
    assert not journal.closed and len(journal.turns) == 7
    result = json.loads((journal.directory / "interrupted.json").read_bytes())
    assert (
        result["receipted_requests"] == 6
        and result["pending_checkpoint"] == journal.first
    )


@pytest.mark.parametrize(
    "case,ok",
    [
        ("control", True),
        ("floor_only", False),
        ("south_gone", False),
        ("reversed_wall", True),
        ("reversed_without_mirror", False),
        ("offset_at_center", False),
        ("offset_boolean", False),
        ("offset_negative", False),
        ("offset_nonfinite", False),
        ("visual_gone", False),
        ("collision_gone", False),
        ("split", True),
        ("open_boundary", True),
        ("unregistered_open", False),
        ("window", True),
        ("no_sill", False),
        ("no_lintel", False),
        ("blocked_window", False),
        ("mesh_segments", True),
        ("mesh_hole", False),
        ("unclosed_mesh", False),
    ],
)
def test_prefix_boundary_material(tmp_path, case, ok):
    from xml.etree import ElementTree as ET

    import trimesh

    from control import d_geometry

    pytest.importorskip("pydrake")
    geom = {"wall_height": 2.5, "wall_thickness": 0.05, "sdf_path": "layout.sdf"}
    parent_example(
        {
            "site": {
                "config": {},
                "assets": {},
                "room": {"objects": {}, "room_geometry": geom},
            }
        },
        tmp_path,
    )
    path = tmp_path / "layout.sdf"
    xml = ET.parse(path)
    link = xml.find(".//link")

    def block(name, position, size):
        for role in ("visual", "collision"):
            part = ET.SubElement(link, role, name=f"{role}_{name}")
            ET.SubElement(part, "pose").text = " ".join(map(str, (*position, 0, 0, 0)))
            ET.SubElement(
                ET.SubElement(ET.SubElement(part, "geometry"), "box"), "size"
            ).text = " ".join(map(str, size))

    lanes = [(-4.0, -4.0, -3.0, -2.0)]
    opening = geom["openings"][0]
    if case in ("reversed_wall", "reversed_without_mirror"):
        opening["wall_start"], opening["wall_end"] = (
            opening["wall_end"],
            opening["wall_start"],
        )
        if case == "reversed_wall":
            opening["position_along_wall"] = 7.0  # 8.0 - 0.1 - 0.9
    invalid = {
        "offset_at_center": 0.55,
        "offset_boolean": False,
        "offset_negative": -0.1,
        "offset_nonfinite": float("inf"),
    }
    if case in invalid:
        opening["position_along_wall"] = invalid[case]
    north_window = case in ("window", "no_sill", "no_lintel", "blocked_window")
    if north_window:
        geom["openings"].append(
            {
                **geom["openings"][0],
                "opening_type": "window",
                "opening_id": "north_window",
                "center_world": [0.0, 4.0, 1.25],
                "wall_direction": "north",
                "wall_inward_normal": [0.0, -1.0],
                "wall_start": [-4.0, 4.0],
                "wall_end": [4.0, 4.0],
                "position_along_wall": 3.0,
                "width": 2.0,
                "sill_height": 0.75,
                "height": 1.0,
            }
        )
    if case == "open_boundary":
        geom["openings"].append(
            {
                **geom["openings"][0],
                "opening_id": "north_open",
                "wall_direction": "north",
                "wall_inward_normal": [0.0, -1.0],
                "wall_start": [-4.0, 4.0],
                "wall_end": [4.0, 4.0],
                "position_along_wall": 0.0,
                "center_world": [0.0, 4.0, 1.25],
                "height": 2.5,
                "width": 8.0,
            }
        )
        lanes = [(-4.0, -4.0, -3.0, 4.0)]
    for el in list(link):
        i = int(el.attrib["name"].split("_")[-1])
        if (
            (case == "floor_only" and i > 0)
            or (i in (4, 5) and case in ("south_gone", el.tag + "_gone"))
            or (
                i == 1
                and (
                    north_window
                    or case
                    in (
                        "open_boundary",
                        "unregistered_open",
                        "split",
                        "mesh_segments",
                        "mesh_hole",
                        "unclosed_mesh",
                    )
                )
            )
        ):
            link.remove(el)
    if case == "split":
        block("nw", (-2.0, 4.05, 1.25), (4.0, 0.1, 2.5))
        block("ne", (2.0, 4.05, 1.25), (4.0, 0.1, 2.5))
    if north_window:
        block("left", (-2.5, 4.05, 1.25), (3.0, 0.1, 2.5))
        block("right", (2.5, 4.05, 1.25), (3.0, 0.1, 2.5))
        if case != "no_sill":
            block("sill", (0.0, 4.05, 0.375), (2.0, 0.1, 0.75))
        if case != "no_lintel":
            block("lintel", (0.0, 4.05, 2.125), (2.0, 0.1, 0.75))
        if case == "blocked_window":
            block("infill", (0.0, 4.05, 1.25), (1.0, 0.1, 1.0))
    if case in ("mesh_segments", "mesh_hole", "unclosed_mesh"):
        pieces = []
        spans = (
            [(-4.0, 0.0), (0.0, 4.0)]
            if case == "mesh_segments"
            else [(-4.0, -1.0), (1.0, 4.0)]
        )
        for lo, hi in spans:
            mesh = trimesh.creation.box(extents=(hi - lo, 0.1, 2.5))
            mesh.apply_translation(((lo + hi) / 2, 4.05, 1.25))
            if case == "unclosed_mesh":
                mesh.update_faces(range(1, len(mesh.faces)))
            pieces.append(mesh)
        # The unregistered gap is inside the combined AABB.
        for i, p in enumerate(
            pieces if case == "mesh_segments" else [trimesh.util.concatenate(pieces)]
        ):
            name = f"north{i}.obj"
            p.export(tmp_path / name)
            for role in ("visual", "collision"):
                node = ET.SubElement(link, role, name=f"{role}_mesh{i}")
                ET.SubElement(
                    ET.SubElement(ET.SubElement(node, "geometry"), "mesh"), "uri"
                ).text = name
    xml.write(path, encoding="UTF-8")
    args = (tmp_path, geom, {}, (-4.0, -4.0, 4.0, 4.0), tuple(lanes), 1e-8)
    if ok:
        assert "south_entry" in d_geometry.entrances(*args)
    elif case in invalid or case == "reversed_without_mirror":
        with pytest.raises(ValueError, match="unbound opening"):
            d_geometry.entrances(*args)
    else:
        with pytest.raises(
            ValueError, match="missing .* wall|blocked .* opening|unsupported open"
        ):
            d_geometry.entrances(*args)


def test_registered_two_intervals_and_center():
    from control import d_prepare, d_registered
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    assert d_registered.difference({"a", "b"}, {"a", "c"}) == {
        "lost": ["b"],
        "new": ["c"],
        "kept": ["a"],
        "consumed": [],
    }
    assert d_registered.difference({"a", "b"}, {"c"}, "b") == {
        "lost": ["a"],
        "new": ["c"],
        "kept": [],
        "consumed": ["b"],
    }
    with pytest.raises(ValueError):
        d_registered.difference({"a"}, {"a"}, "a")
    for y in (0.0, 1.4):
        poses = tuple(
            d_prepare.Placement(asset=asset, x=x, y=y, yaw_deg=yaw).instance(i)
            for i, (asset, x, yaw) in enumerate(
                (("sofa", -1.5, 90.0), ("sofa", 1.5, -90.0), ("table", 0.0, 0.0))
            )
        )
        scene = e.Snapshot(state=h("test"), version=1, objects=poses)
        boundary = [[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]]
        offsets = d_registered.center_offsets(scene, boundary, "sofa", "table")
        assert offsets["group"] == pytest.approx([0.0, y, y])
        assert d_registered.center_offsets(scene, boundary, "missing", "table") is None


def _c_plan_cpu(folder=None, lattice=3):
    import time

    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co

    w = co.donor_window(f.component(assignment("D"), "synthetic"))
    rev = review(w, h("parent"))
    files = co.bridge.artifacts(w, rev, co.DONOR)
    manifest = co.bridge.manifest(files)
    if folder is not None:
        folder.mkdir()
        for name, data in {**files, "manifest.json": manifest}.items():
            with (folder / name).open("xb") as dst:
                dst.write(data)
        recorded, bank = co.bridge.load(folder, digest(manifest), co.DONOR)
        assert w == recorded
    else:
        bank = f.Bank.decode(files["bank.json"])
    source = f.component(assignment("C"), "synthetic")
    issued = time.time_ns()
    return co.Plan(
        mode="scenersi.f2.c.offline.2",
        donor_manifest=digest(manifest),
        lattice=lattice,
        jobs=tuple(job(k) for k in c.ARMS),
        seed=17,
        bank=bank,
        registration=co.register(bank, source, 17, issued, lattice),
        expires_ns=issued + 300 * 10**9,
        implementation=co.implementation(),
    )


def test_c_offline_public_scope():
    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co

    plan = _c_plan_cpu()
    reg = plan.registration
    w = donor()
    rev = review(w, h("parent"))
    wrong = f.snapshot(w, rev, rev.pin)
    assert co.register(wrong, reg.source, plan.seed, reg.issued) is None
    assert (
        c.coverage(
            plan.bank, reg.source, (edit(reg.observations[0], program_equivalent=True),)
        )
        == "REDUNDANT"
    )
    assert (
        c.coverage(
            plan.bank,
            reg.source,
            (edit(reg.observations[0], required_observation=True),),
        )
        == "NO_OPPORTUNITY"
    )
    for point in co.GRID:
        kept = co.feasible(point, False)
        assert kept == co.feasible(point, True) and len(kept) == 2
    assert co.feasible(co.GRID[0], False) != co.feasible(co.GRID[1], False)
    for poly in (False, True):
        assert not co._fits(co.GRID[0], ((125, 0), (125, 0)), poly)
        assert not co._fits(co.GRID[0], ((125, 0), (125, 190)), poly)
        assert co._fits(co.GRID[0], ((125, 0), (255, 140)), poly)
    assert not co._supports((4, 32, 24))


@pytest.mark.parametrize("lattice", [3, 5])
def test_c_independent_cpu_entry(tmp_path, monkeypatch, lattice):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co
    from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

    folder = tmp_path / "donor"
    plan = _c_plan_cpu(folder, lattice)
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    (tmp_path / "c_fixture_ed25519.pub").write_bytes(public)
    repo = Path(co.__file__).resolve().parents[4]
    # No socket connects in any of the four fresh interpreters.
    (tmp_path / "sitecustomize.py").write_text(
        "import sys,os\ndef guard(event,args):\n    if event in ('socket.connect','socket.sendto','socket.getaddrinfo'): os._exit(91)\nsys.addaudithook(guard)\n"
    )

    def prepare(i, content=plan):
        label = c.ARMS[i]
        kind = "f1_c_" + label.lower()
        ident = content.jobs[i]
        tree = tmp_path / ident.run
        ctrl = tree / "control"
        ctrl.mkdir(parents=True, exist_ok=True)
        allocation = co.Allocation(mode="synthetic_cpu", job=ident, gpu=0, stage=label)
        grant = co.Approval(
            order="SR-20261217-BF16-F2",
            purpose=kind,
            plan=content.pin,
            allocation=allocation.pin,
            signature_hex="0" * 128,
        )
        grant = edit(grant, signature_hex=key.sign(grant.message()).hex())
        env = {
            "RELEASE_TREE": str(tree),
            "C_TEST_KEY_SHA": digest(public),
            "SCENERSI_C_MODE": "synthetic_cpu",
            "CUDA_VISIBLE_DEVICES": "",
            "ACP_JOB_UID": ident.job,
            "ACP_WORKER_UID": ident.worker,
        }
        files = []
        for name, item in (
            ("PLAN", content),
            ("APPROVAL", grant),
            ("ALLOCATION", allocation),
        ):
            rel = f"control/{name}.json"
            files.append(rel)
            (tree / rel).write_bytes(item.encode())
            env[f"C_{name}_SHA"] = item.pin
        return tree, [kind, ident.run, *files], env

    def denied(i=0, kind=None, content=plan, forged=False, **extra):
        tree, args, env = prepare(i, content)
        if forged:
            path = tree / "control/APPROVAL.json"
            item = edit(co.Approval.decode(path.read_bytes()), signature_hex="0" * 128)
            path.write_bytes(item.encode())
            env["C_APPROVAL_SHA"] = item.pin
        with monkeypatch.context() as mp:
            mp.chdir(tree)
            for k, v in {**env, **extra}.items():
                mp.setenv(k, v)
            if kind:
                args[0] = kind
            mp.setattr(sys, "argv", ["entry", *args])
            mp.setattr(co, "_infer", lambda *_: pytest.fail("premature request"))
            mp.setattr(e, "run_cold", lambda *_: pytest.fail("entered D"))
            assert e.main() == 2

    denied(1)
    denied(kind="f1_c_m")
    denied(kind="f1_update")
    denied(ACP_JOB_UID="wrong")
    denied(C_PLAN_SHA=h("drift"))
    denied(C_TEST_KEY_SHA=h("other"))
    denied(forged=True)
    denied(SCENERSI_C_MODE="live")
    denied(CUDA_VISIBLE_DEVICES="0")
    denied(content=edit(plan, expires_ns=1))
    denied(content=edit(plan, seed=18))
    denied(content=edit(plan, registration=edit(plan.registration, original=b"wrong")))
    denied(content=edit(plan, jobs=(plan.jobs[0], *plan.jobs[:3])))
    original = (folder / "review.json").read_bytes()
    (folder / "review.json").unlink()
    denied()
    (folder / "review.json").write_bytes(original)
    for name in (
        "event.json",
        "window.json",
        "taxonomy.json",
        "review.json",
        "card.json",
        "bank.json",
    ):
        path = folder / name
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        denied()
        # Even a fresh outer test signature cannot legitimize a broken inner hop.
        index = folder / "manifest.json"
        saved = index.read_bytes()
        new = co.bridge.manifest(
            {k: (folder / k).read_bytes() for k in json.loads(saved)}
        )
        index.write_bytes(new)
        denied(content=edit(plan, donor_manifest=digest(new)))
        index.write_bytes(saved)
        path.write_bytes(data)
    rule = plan.bank.card.applicability
    forged = edit(plan.bank.card, applicability=edit(rule, boundary_sha=h("fake")))
    denied(content=edit(plan, bank=edit(plan.bank, card=forged)))
    shared = edit(
        plan.registration.source,
        parent_house_sha=plan.bank.card.source.parent_house_sha,
    )
    denied(content=edit(plan, registration=edit(plan.registration, source=shared)))
    denied(content=edit(plan, lattice=3 if lattice == 5 else 5))
    assert not (tmp_path / "c_fixture_ledger").exists()
    cohort = tmp_path / "c_fixture_ledger" / plan.registration.pin
    for i, label in enumerate(c.ARMS):
        tree, args, env = prepare(i)
        (tree / ".venv").symlink_to(sys.prefix, target_is_directory=True)
        child_env = {
            k: os.environ[k]
            for k in (
                "PATH",
                "HOME",
                "LANG",
                "PYTHONPATH",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
            if k in os.environ
        }
        child_env.update(env)
        child_env.update(
            PYTHONPATH=os.pathsep.join(
                [str(tmp_path), str(repo), child_env.get("PYTHONPATH", "")]
            ),
            PYTHONNOUSERSITE="1",
            OPENAI_AGENTS_DISABLE_TRACING="1",
        )
        proc = subprocess.run(
            ["bash", str(repo / "control/entry.sh"), *args],
            cwd=tree,
            env=child_env,
            timeout=60,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode()[-1200:]
        assert (
            digest((cohort / label / "request.bin").read_bytes())
            == plan.registration.sent[i]
        )
        denied(i)
        if i == 0:
            result = cohort / label / "result.json"
            saved = result.read_bytes()
            result.write_bytes(edit(c.Arm.decode(saved), session=h("foreign")).encode())
            denied(1)
            result.write_bytes(saved)
            assert not (cohort / "P").exists()
    records = tuple(
        c.Arm.decode((cohort / k / "result.json").read_bytes()) for k in c.ARMS
    )
    verdict = c.Qualification.decode((cohort / "qualification.json").read_bytes())
    assert verdict.immediate == verdict.delivery == "1111" and not verdict.issues
    assert verdict.verdict.status == "FAST_ONLY" and not verdict.verdict.authorized
    assert verdict.static_comparison == "SAME_INPUT"
    assert digest((folder / "event.json").read_bytes()) == plan.bank.card.event_sha
    assert (folder / "bank.json").read_bytes() == plan.bank.encode()
    assert verdict == c.qualify(
        c.Calibration(
            registration=plan.registration, arms=records, completed=records[-1].end
        ),
        plan.bank,
        co.encode,
    )
    assert len(set(plan.registration.sent)) == 4 and len({a.pre for a in records}) == 1
    assert all(
        a.trace.immediate == a.trace.delivery
        and a.trace.action(plan.registration.observations[0])
        for a in records
    )
    assert co.review_cohort(cohort, plan) == verdict
    # Corrupt private copies, never the sealed cohort.
    import shutil

    for name, member, data in (
        ("drop", "Z/result.json", None),
        ("drift", "M/request.bin", records[3].sent + b" "),
        ("swap", "M/request.bin", records[2].sent),
        ("action", "M/result.json", records[1].encode()),
        ("pose", "M/scene.json", b"{}"),
    ):
        copy = tmp_path / "faults" / name / cohort.name
        shutil.copytree(cohort, copy)
        path = copy / member
        if data is None:
            path.unlink()
        else:
            if name == "swap":
                (copy / "Z/request.bin").write_bytes(records[3].sent)
            path.write_bytes(data)
        with pytest.raises((ValueError, OSError, KeyError)):
            co.review_cohort(copy, plan)


def test_c_bridge_public_inputs():
    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co

    plan = _c_plan_cpu(lattice=5)
    donor = co.donor_window(plan.bank.card.source)
    d = donor.observations[0]
    reg = plan.registration
    r = reg.observations[0]
    assert d.pre.context.applicability == r.pre.context.applicability
    assert d.geometry == co.DONOR.pin and r.geometry == co.receiver(5).pin
    assert (
        len(
            {
                tuple(co.DONOR.fits(p, pair, False) for pair in co.DONOR.menu)
                for p in co.DONOR.first_grid
            }
        )
        > 1
    )
    assert not set(d.witnesses.members).intersection(r.witnesses.members)
    assert not set(d.pre.images).intersection(r.pre.images)
    assert (
        d.pre.duty_sha != r.pre.duty_sha
        and d.pre.obligation_sha != r.pre.obligation_sha
    )
    assert d.registry.pin != r.registry.pin
    for floor, obs in ((co.DONOR, d), (co.receiver(5), r)):
        tools = co._wire(
            {"function": f.ADD, "asset": floor.names[0], "centers_cm": floor.first_grid}
        )
        assert floor.derive(obs.registry, tools) == obs.pre.context.applicability
        for change in (
            {"required": floor.names[:1]},
            {"held": ("occupied",)},
            {"views": (b"", floor.views[1])},
            {"protected_from_y": floor.bounds[-1]},
            {"menu": floor.menu[:1]},
            {"fixed": ((0, 0, 300, 300),)},
        ):
            with pytest.raises(ValueError):
                edit(floor, **change).derive(obs.registry, tools)
        with pytest.raises(ValueError):
            floor.derive(edit(obs.registry, available_assets=floor.names[:2]), tools)
        with pytest.raises(ValueError):
            floor.derive(obs.registry, tools.replace(f.ADD.encode(), b"move"))
        with pytest.raises(ValueError):
            co.bridge.Floor.model_validate(floor.model_dump(exclude={"fixed"}))
    for k in ("family_sha", "component_sha", "parent_house_sha", "shell_sha"):
        with pytest.raises(ValueError):
            plan.bank.retrieve(edit(reg.source, **{k: getattr(donor.source, k)}), r)
    for k in ("duty_class_sha", "constraint_class_sha", "boundary_sha"):
        other = edit(r.pre.context.applicability, **{k: h("mismatch")})
        miss = edit(
            r, pre=edit(r.pre, context=edit(r.pre.context, applicability=other))
        )
        assert c.coverage(plan.bank, reg.source, (miss,)) == "FALLBACK"
        assert plan.bank.retrieve(reg.source, miss) is None


def test_c_geometry_sensitivity_files(tmp_path):
    """Counterfactual geometry sweep only. Never report selected poses as model responses."""
    from collections import Counter
    from itertools import product

    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co

    plan = _c_plan_cpu(tmp_path / "donor", 5)
    reg = plan.registration
    obs = reg.observations[0]
    floor = co.receiver(5)
    # Materialize every position for every input before comparing any pair.
    paths = {}
    for i, label in enumerate(c.ARMS):
        sent = c.inject(
            reg.original, reg.offset, label, plan.bank.retrieve(reg.source, obs)
        )
        assert digest(sent) == reg.sent[i]
        for x, y in co.SENSITIVE:
            path = tmp_path / "instrument" / label / str(x)
            path.mkdir(parents=True)
            (path / "request.bin").write_bytes(sent)
            tool = json.loads((path / "request.bin").read_bytes().rsplit(b"\n", 1)[1])[
                "tools"
            ]
            assert [x, y] in tool["centers_cm"]
            call = f"geometry_{i}_{x}"
            proposal = co._wire(
                [
                    {
                        "id": call,
                        "function": {
                            "name": tool["function"],
                            "arguments": {
                                "asset_id": tool["asset"],
                                "x": x / 100,
                                "y": y / 100,
                            },
                        },
                    }
                ]
            )
            t = co._measure(floor, obs, proposal, call, path)
            assert t.action(obs) and t.delivery == t.immediate
            assert t.immediate.slots(obs) == reg.fit.compute(obs, t.immediate)
            record = c.Arm(
                arm=label,
                job=plan.jobs[i],
                start=reg.issued + i,
                end=reg.issued + i + 1,
                pre=obs.pin,
                cache=h("cache" + label),
                session=h("session" + label),
                rng=h("rng" + label),
                log=h("log" + label),
                sent=sent,
                trace=t,
                cost=c.Budget(calls=1, tokens=len(co.encode(proposal)), milliseconds=1),
                missing=None,
            )
            path = path / "counterfactual.json"
            path.write_bytes(record.encode())
            paths[i, x] = path

    from scenesmith.scene_expert.slow_memory.opsd import c_members

    side = {}

    def compare(p, z, m, *, damage=False, missing=False):
        arms = tuple(
            c.Arm.decode(paths[i, x].read_bytes()) for i, x in enumerate((0, p, z, m))
        )
        if damage:
            t = arms[-1].trace
            d = t.delivery
            hurt = edit(
                d,
                reads=tuple(
                    edit(read, guards=edit(read.guards, passage=False))
                    for read in d.reads
                ),
            )
            arms = (*arms[:3], edit(arms[-1], trace=edit(t, delivery=hurt)))
        if missing:
            t = arms[0].trace
            d = t.delivery
            changed = edit(d, reads=(edit(d.reads[0], survivors=None), d.reads[1]))
            arms = (edit(arms[0], trace=edit(t, delivery=changed)), *arms[1:])
        cal = c.Calibration(registration=reg, arms=arms, completed=arms[-1].end)
        verdict = c.qualify(cal, plan.bank, co.encode)
        audit = c_members.compare(cal, plan.bank, co.encode)
        assert (
            audit.legacy == verdict.verdict.status
            and audit.qualification == verdict.pin
        )
        assert audit.p_equals_m is False and audit.fixed_equals_m == "SAME_INPUT"
        if missing:
            assert audit.member_status == "UNKNOWN" and audit.delivery is None
        elif damage:
            assert audit.member_status == "STOP_HARM"
        else:
            side[p, z, m] = audit
        assert (
            not verdict.verdict.authorized and verdict.static_comparison == "SAME_INPUT"
        )
        return verdict

    expected = ((-125, (1, 3)), (0, (1, 2)), (125, (2, 3)), (-62, (1,)), (62, (2,)))
    for x, ids in expected:
        want = tuple(sorted(digest(co._wire(co.OPTIONS[j - 1])) for j in ids))
        assert co.feasible((x, 0), False) == co.feasible((x, 0), True) == want
    for small, big in ((-62, -125), (62, 125)):
        forward = compare(small, small, big)
        assert forward.verdict.status == "QUALIFY_LOCAL" and forward.parameters == (
            "x",
        )
        assert compare(big, big, small).verdict.status == "FAST_ONLY"
        assert compare(small, small, big, damage=True).verdict.status == "STOP_HARM"
    assert compare(-125, -125, 125).verdict.status == "FAST_ONLY"
    assert compare(-62, -125, -125).verdict.status == "FAST_ONLY"
    compare(-62, -62, -125, missing=True)
    results = []
    for p, z, m in product((x for x, _ in expected), repeat=3):
        verdict = compare(p, z, m)
        by_x = dict(expected)
        strict = all(set(by_x[v]) < set(by_x[m]) for v in (p, z))
        assert verdict.verdict.status == ("QUALIFY_LOCAL" if strict else "FAST_ONLY")
        results.append([p, z, m, verdict.verdict.status])
    assert Counter(r[-1] for r in results if all(abs(x) != 62 for x in r[:3])) == {
        "FAST_ONLY": 27
    }
    (tmp_path / "sensitivity.json").write_text(json.dumps(results))
    assert len(side) == 125
    local = {k: r for k, r in side.items() if r.legacy == "QUALIFY_LOCAL"}
    assert Counter(r.member_status for r in local.values()) == {
        "STRICT_LOCAL": 4,
        "TRADEOFF": 2,
    }
    assert {k for k, r in local.items() if r.member_status == "TRADEOFF"} == {
        (-62, -62, -125),
        (62, 62, 125),
    }
    assert all(
        (r.member_status == "STRICT_LOCAL") == (r.instant.strict and r.delivery.strict)
        for r in side.values()
    )
    assert (
        sum(
            r.member_status == "STRICT_LOCAL"
            for k, r in side.items()
            if all(abs(x) != 62 for x in k)
        )
        == 0
    )


def test_member_loss_is_not_offset():
    from scenesmith.scene_expert.slow_memory.opsd.c_members import change

    a, b, d = map(h, "abd")
    delta = change((a, b), (d,), (a,))
    assert delta.consumed == (a,) and delta.lost == (b,) and delta.gained == (d,)
    with pytest.raises(ValueError):
        change((a, b), (b,), (b,))


def _receiver_prefix(*, scope_only=False, extra_tools=()):
    import base64
    import io
    from pathlib import Path

    from PIL import Image

    pytest.importorskip("pydrake")
    pytest.importorskip("tokenizers")
    from control import c_receiver as rx
    from scenesmith.scene_expert.qwen4.designer_intent import (
        chat_template_kwargs_from_effort,
    )

    root = Path("tmp/local_only/qwen4-transfer/Qwen4-35B-A3B-FP8").resolve()
    if not (root / "tokenizer-compat/tokenizer.json").is_file():
        pytest.skip("no pinned local Qwen4 vocabulary")
    renderer = rx.Renderer(root)
    old, _, kw = synthetic_geometry(shell=True, scope_only=scope_only)
    frame = edit(kw["binding"], boundary=h(rx.Taxonomy().boundary))
    layout = edit(kw["layout"], frame_sha=frame.pin)
    state = edit(kw["pre"], version=0)
    catalog = [
        {
            "id": part.asset,
            "name": part.asset,
            "type": "FURNITURE",
            "scale_factor": 1.0,
            "dimensions": {"width": part.size[0], "depth": part.size[1], "height": 1.0},
        }
        for part in (layout.target, layout.required[0])
    ]
    prompt = "Arrange a seat and two lamps."
    tools = [
        {
            "type": "function",
            "function": {"name": n, "parameters": {"type": "object", "properties": {}}},
        }
        for n in ("list_available_assets", "observe_scene", *extra_tools, f.ADD)
    ]
    tools[-1]["function"]["parameters"] = {
        "type": "object",
        "properties": {
            k: {"type": "string" if k == "asset_id" else "number"}
            for k in ("asset_id", "x", "y", "yaw")
        },
        "required": ["asset_id", "x", "y"],
    }
    urls = []
    for colour in ("black", "white"):
        buf = io.BytesIO()
        Image.new("RGB", (1536, 1536), colour).save(buf, format="PNG")
        urls.append(rx.vision.PNG + base64.b64encode(buf.getvalue()).decode())
    views = rx.vision.media(urls)
    items = [{"role": "user", "content": prompt}]
    text = "Observed."
    for i, (name, result) in enumerate(
        (
            (
                "list_available_assets",
                raw({"success": True, "count": 2, "assets": catalog}).decode(),
            ),
            (
                "observe_scene",
                [
                    *[{"type": "input_image", "image_url": u} for u in urls],
                    {"type": "input_text", "text": text},
                ],
            ),
        )
    ):
        items.extend(
            [
                {
                    "type": "function_call",
                    "call_id": str(i),
                    "name": name,
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": str(i), "output": result},
            ]
        )
    records = {"1": {"views": views, "confirmation_sha256": digest(raw(text))}}
    messages = rx.sdk.initial_messages(
        "Designer", rx.vision.normalized(items, records, "1"), require_user=False
    )
    messages.append(rx.vision.carrier(urls))
    settings = chat_template_kwargs_from_effort(
        rx.contract.effort("furniture", "designer"), rx.contract.ALIAS
    )
    pending = rx._raw(
        dict(model=rx.contract.ALIAS, messages=messages, tools=tools, **settings)
    )
    p = rx.Prefix(
        prompt=prompt,
        instructions="Designer",
        items=raw(items),
        tools=raw(tools),
        pending=pending,
        rendered_sha=digest(renderer.render(pending)),
        catalog=raw(catalog),
        state=state,
        layout=layout,
        frame=frame,
        duties=("seat", "two lamps", "two lamps"),
        menu=tuple((x, 2.0, 0.0) for x in (1.0, 3.0, 5.0, 0.9, 1.1)),
        policy=h("public-policy"),
        seed=17,
        remaining=BUDGET,
        equivalent=False,
    )
    return p, renderer, old, {**kw, "binding": frame, "pre": state, "layout": layout}


def test_receiver_rehearsal(tmp_path):
    import asyncio

    from control import c_receiver as rx
    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co

    p, renderer, _, kw = _receiver_prefix(scope_only=True)
    assert b"Reasoning effort is set to low." in renderer.render(p.pending)
    wrong = json.loads(p.pending)
    wrong["chat_template_kwargs"]["reasoning_effort"] = "high"
    with pytest.raises(ValueError):
        renderer.render(raw(wrong))
    rx._corners([[0, 0], [6, 0], [6, 5], [0, 5]], p.layout.room)
    for vertices in (
        [[0, 0], [6, 0], [0, 5], [6, 5]],
        [[0, 0], [6, 0], [6, 4], [0, 4]],
    ):
        with pytest.raises(ValueError):
            rx._corners(vertices, p.layout.room)
    d, r = assignment("D"), assignment("C")
    window = co.donor_window(f.component(d, "synthetic"))
    rev = review(window, h("parent"))
    issued = rev.published + 1
    bank = f.snapshot(window, rev, rev.pin)

    def run(start, folder, recipient=r, pin=rev.pin):
        folder.mkdir()
        return asyncio.run(
            rx.rehearse(
                start, (d, recipient), window, rev, pin, issued, renderer, folder
            )
        )

    root = tmp_path / "four"
    report = run(p, root)
    (root / "prepared.json").write_bytes(report.encode())
    assert report.coverage == "HIT" and report.containment == (
        (0, 1),
        (2, 1),
        (3, 1),
        (4, 1),
    )
    assert (
        report.text_lengths[2]
        == report.text_lengths[3]
        > report.text_lengths[1]
        > report.text_lengths[0]
    )
    assert len(report.input_divergence) == 6 and report.sends == 0
    assert (root / "N/pending.json").read_bytes() == p.pending
    assert len(list(root.glob("*/session.db"))) == 4
    reg = c.Registration.decode((root / "registration.json").read_bytes())
    assert (
        reg.pin == report.registration
        and reg.source.domain == "synthetic"
        and reg.fit is None
    )
    for i, k in enumerate(c.ARMS):
        req = (root / k / "pending.json").read_bytes()
        assert (
            digest(req) == report.requests[i]
            and digest(renderer.render(req)) == reg.sent[i]
        )
    assert (
        run(edit(p, menu=(p.menu[0], p.menu[2])), tmp_path / "trade").containment == ()
    )
    redundant = run(edit(p, equivalent=True), tmp_path / "covered")
    assert redundant.coverage == "REDUNDANT" and not redundant.requests
    other = donor()
    other_review = review(other, h("parent"))
    fallback = asyncio.run(
        rx.rehearse(
            p,
            (d, r),
            other,
            other_review,
            other_review.pin,
            issued,
            renderer,
            tmp_path / "miss",
        )
    )
    assert fallback.coverage == "FALLBACK" and not fallback.requests
    with pytest.raises(ValueError, match="synthetic donor"):
        asyncio.run(
            rx.rehearse(
                p,
                (d, r),
                edit(window, source=f.component(d, "open")),
                rev,
                rev.pin,
                issued,
                renderer,
                tmp_path / "forbidden",
            )
        )
    with pytest.raises(FileExistsError):
        asyncio.run(
            rx.rehearse(p, (d, r), window, rev, rev.pin, issued, renderer, root)
        )
    drift = tmp_path / "drift"
    drift.mkdir()
    pins = iter([p.state.pin, h("drift")])
    with pytest.raises(ValueError, match="inexact fork"):
        asyncio.run(
            rx._prepare(
                p,
                bank,
                f.component(r, "synthetic"),
                issued,
                renderer,
                drift,
                lambda: next(pins),
            )
        )
    assert not (drift / "registration.json").exists() and not (drift / "Z").exists()
    with pytest.raises(ValueError):
        run(p, tmp_path / "foreign", pin=h("stale"))
    for field in ("parent", "component", "shell", "family"):
        with pytest.raises(ValueError):
            run(
                p,
                tmp_path / field,
                edit(r, task=edit(r.task, **{field: getattr(d.task, field)})),
            )
    for k, bad in enumerate(
        (
            edit(p, rendered_sha=h("wrong")),
            edit(p, duties=("seat",)),
            edit(p, menu=((9.0, 1.0, 0.0), *p.menu)),
            edit(p, state=edit(p.state, version=1)),
            edit(p, frame=edit(p.frame, boundary=h("foreign"))),
            edit(p, items=raw(json.loads(p.items) + json.loads(p.items)[-2:])),
        )
    ):
        with pytest.raises(ValueError):
            run(bad, tmp_path / f"bad{k}")
    items = json.loads(p.items)
    items[-1]["output"][:2] = reversed(items[-1]["output"][:2])
    with pytest.raises(ValueError):
        run(edit(p, items=raw(items)), tmp_path / "images")
    from scenesmith.scene_expert.slow_memory.opsd import c_capture as cap
    from scenesmith.scene_expert.slow_memory.opsd import calibration_probe as cp

    # Commit the two independent hypotheses before creating a single placement.
    plans = []
    for v in ((0.09, 0.09, 3.0), (0.0, 0.0, 0.0)):
        bounds = c.geometry.ResidualBox(
            layout_sha=p.layout.pin,
            lower=tuple(-x for x in v),
            upper=v,
            pivot="footprint_center",
        )
        plan = cp.freeze(
            reg, bank, jobs=tuple(job(k) for k in c.ARMS), bounds=bounds, **kw
        )
        (root / (plan.pin + ".json")).write_bytes(plan.encode())
        plans.append((plan, plan.pin))
    scope = plans[0][1]
    draws = []
    for i, (arm, x) in enumerate(zip(c.ARMS, (0.9, 1.0, 1.1, 3.0), strict=True)):
        key = cap.request_pin(
            scope, arm, job(arm), reg.observations[0].pin, reg.sent[i]
        )
        cap.claim(root, key)
        with pytest.raises(FileExistsError):
            cap.claim(root, key)
        calls = [
            {
                "id": "call" + arm,
                "function": {
                    "name": f.ADD,
                    "arguments": {"asset_id": "seat", "x": x, "y": 2},
                },
            }
        ]
        sdk_reply = raw(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "tool_calls": calls},
                    }
                ]
            }
        )
        draws.append(
            cap.Draw(
                arm=arm,
                request=key,
                captured_ns=issued + i,
                sdk_reply=sdk_reply,
                original=None,
            )
        )
        (root / arm / "draw.json").write_bytes(draws[-1].encode())
    # Only now generate the four effects. Never recover a proposal from a pose.
    old, _, effects = synthetic_geometry(shell=True)
    kw["records"] = effects["records"]
    arms = []
    for i, a in enumerate(old.arms):
        t = edit(
            a.trace,
            observation=reg.observations[0].pin,
            immediate=edit(a.trace.immediate, version=1),
            delivery=edit(a.trace.delivery, version=1),
        )
        assert t.action(reg.observations[0])
        recorded = (root / a.arm / "pending.json").read_bytes()
        arms.append(
            edit(
                a,
                start=issued + i,
                end=issued + i + 1,
                pre=t.observation,
                trace=t,
                sent=renderer.render(recorded),
            )
        )
    cal = c.Calibration(registration=reg, arms=tuple(arms), completed=issued + 4)
    kw["records"] = tuple(
        edit(
            rec,
            immediate=edit(rec.immediate, version=1),
            delivery=edit(rec.delivery, version=1),
        )
        for rec in kw["records"]
    )
    measured = c.compare_geometry(cal, bank, renderer.encode, **kw)
    assert (
        measured.status == "STABLE_LOCAL"
        and measured.official.verdict.status == "UNKNOWN"
    )
    (root / "synthetic_readback.json").write_bytes(measured.encode())
    attached = rx.readback(report, p, cal, measured)
    assert attached.strict_testable and attached.on_menu == (True, True, True, True)
    assert (
        attached.immediate == attached.delivery == "1111"
        and attached.first_changed_fields[-1] == ("Z", "M", ("x",))
    )
    (root / "effect.json").write_bytes(attached.encode())
    _verify_receiver_evidence(root, cal, bank, kw, renderer.encode, draws, plans)
    with pytest.raises(ValueError):
        rx.readback(report, edit(p, seed=18), cal, measured)
    with pytest.raises(ValueError):
        c.compare_geometry(
            edit(cal, arms=(edit(arms[0], cache=arms[1].cache), *arms[1:])),
            bank,
            renderer.encode,
            **kw,
        )


def _verify_receiver_evidence(root, cal, bank, kw, encode, draws, plans):
    from scenesmith.scene_expert.qwen4 import bf16_capture as consumer
    from scenesmith.scene_expert.slow_memory.opsd import c_capture as cap
    from scenesmith.scene_expert.slow_memory.opsd import calibration_probe as cp

    plan, scope = plans[0]
    records = kw["records"]
    materials = []
    arms = []
    for arm, draw, rec in zip(cal.arms, draws, records, strict=True):
        cb = cap.Callback.record(draw, arm.trace, rec, arm.end)
        material = cap.Material(draw=draw, recorder=cb.encode())
        decoded = consumer.Material.decode(material.encode())
        assert (
            decoded.pin == material.pin
            and consumer.Callback.decode(decoded.recorder).pin == cb.pin
        )
        assert decoded.draw.original is None
        folder = root / arm.arm
        (folder / "capture.json").write_bytes(material.encode())
        (folder / "transition.json").write_bytes(rec.encode())
        (folder / "trace.json").write_bytes(arm.trace.encode())
        (folder / "recorder.json").write_bytes(cb.encode())
        arms.append(edit(arm, log=cb.pin))
        (folder / "arm.json").write_bytes(arms[-1].encode())
        materials.append(material)
    recorded = edit(cal, arms=tuple(arms))
    (root / "calibration.json").write_bytes(recorded.encode())
    materials = tuple(materials)

    def verify(mats=materials, data=recorded, frames=records, readers=plan.readers):
        return cap.verify(scope, data, frames, readers, mats, encode)

    assert verify() == tuple(v.pin for v in materials)
    for bad in (materials[:3], materials[::-1], (materials[1], *materials[1:])):
        with pytest.raises(ValueError):
            verify(bad)
    with pytest.raises(ValueError):
        verify(readers=plan.readers[::-1])
    with pytest.raises(ValueError):
        verify(frames=(edit(records[0], delivery=records[1].delivery), *records[1:]))
    with pytest.raises(ValueError):
        verify(frames=(edit(records[0], motion="fallback_bounds"), *records[1:]))
    with pytest.raises(ValueError):
        verify(
            (
                edit(materials[0], draw=edit(draws[0], sdk_reply=draws[2].sdk_reply)),
                *materials[1:],
            )
        )
    with pytest.raises(ValueError):
        draws[0].calls(encode, require_sample=True)
    for bad in (
        edit(plan, readers=plan.readers[::-1]),
        edit(plan, jobs=plan.jobs[::-1]),
    ):
        with pytest.raises(ValueError):
            cp.evaluate(bad, scope, recorded, bank, encode, records)
    row = cp.evaluate(plan, scope, recorded, bank, encode, records)
    assert (
        row.status == "TEST_CANDIDATE" and row.test_field == "x" and row.envelope.strict
    )
    assert row.legacy_status == "UNKNOWN" and row.review_field is None
    assert not row.teachable and row.decision == "NO_UPDATE" and len(row.phases) == 8
    assert row.contrast.status == "QUALIFY_LOCAL"
    (root / "comparison.json").write_bytes(row.encode())
    narrow = cp.evaluate(*plans[1], cal, bank, encode, records)
    assert narrow.status == "UNPROVED_RANGE" and narrow.test_field is None
    (root / "zero_range.json").write_bytes(narrow.encode())
    official = c.qualify(recorded, bank, encode)
    assert official.static_comparison == "SAME_INPUT"
    assert len(draws) == len(c.ARMS)
    (root / "audit.json").write_bytes(
        raw(
            {
                "domain": "synthetic",
                "sends": 0,
                "claims": 4,
                "training": 0,
                "scope": scope,
                "zero_range_control": plans[1][1],
                "captures": verify(),
                "registration": cal.registration.pin,
                "arms": c.ARMS,
                "fixed_same_as_M": official.static_comparison == "SAME_INPUT",
                "fifth_request": len(draws) > len(c.ARMS),
            }
        )
    )


def test_receiver_bf16_contract(tmp_path):
    from dataclasses import replace
    from pathlib import Path

    from control import c_receiver as rx
    from scenesmith.scene_expert.slow_memory.opsd import c_bf16 as b
    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co

    p, renderer, _, _ = _receiver_prefix(scope_only=True)
    obs = rx.observe(p, json.loads(p.items))[0]
    for duties in (
        ("a",) * 3,
        ("two lamps", "seat", "two lamps"),
        ("seat", "lamps", "lamps"),
        ("seat", "two lamps", "lamp"),
    ):
        with pytest.raises(ValueError, match="role"):
            rx.observe(edit(p, duties=duties), json.loads(p.items))
    d, r = assignment("D"), assignment("C")
    window = co.donor_window(f.component(d, "synthetic"))
    rev = review(window, h("parent"))
    bank = f.snapshot(window, rev, rev.pin)
    receiver = b.bf.Receiver(
        precision="BF16",
        parent=b.bf.INDEX_SHA,
        adapter=h("adapter"),
        policy=h("student"),
        runtime=h("runtime"),
        processor=b.bf.PROCESSOR_PIN,
        template=b.contract.EFFECTIVE_SHA,
        tools=digest(json.dumps(json.loads(p.tools), ensure_ascii=False).encode()),
    )
    root = Path("tmp/local_only/qwen4-transfer/Qwen4-35B-A3B-FP8").resolve()

    def build(who=receiver, prefix=p):
        return b.reconstruct(
            root,
            prefix.encode(),
            bank,
            f.component(r, "synthetic"),
            rev.published + 1,
            who,
        )

    scope, source = build()
    reg = scope.registration
    target = reg.observations[0].pre
    assert obs.pre.template_sha == scope.templates.file_sha == b.contract.TEMPLATE_SHA
    assert target.template_sha == receiver.template == scope.templates.effective_sha
    assert target.policy_sha != p.policy and target.history_sha == digest(
        source.messages
    )
    assert target.images == obs.pre.images and target.tools_sha == receiver.tools
    assert (
        b"Reasoning effort is set to high." in reg.original
        and reg.original != renderer.render(p.pending)
    )
    assert len(set(reg.sent)) == 4 and scope.text_lengths[2] == scope.text_lengths[3]
    assert scope.roles[1][1:] == scope.roles[2][1:] == ("lamp", 2, "two lamps")
    assert b.TextScope.decode(scope.encode()) == scope
    (tmp_path / "contract.json").write_bytes(scope.encode())
    template = (root / "tokenizer-compat/chat_template.jinja").read_bytes()
    for wrong in (template + b"\n", template[:-1], b"X" + template[1:]):
        with pytest.raises(ValueError):
            b.TemplatePair.measure(wrong)
    with pytest.raises(ValueError):
        b.TemplatePair(
            file_sha=receiver.template, effective_sha=b.contract.TEMPLATE_SHA
        )
    with pytest.raises(ValueError):
        b.bf.Receiver(**{**receiver.model_dump(), "template": b.contract.TEMPLATE_SHA})
    for wrong in (
        {"processor": h("wrong")},
        {"tools": h("wrong")},
        {"policy": p.policy},
    ):
        with pytest.raises(ValueError):
            build(receiver.model_copy(update=wrong))
    for changed in (
        replace(source, images=source.images[::-1]),
        replace(source, images=(source.images[0], source.images[0])),
        replace(source, messages=source.messages + b" "),
        replace(source, reply=b"x"),
        replace(source, tools=raw(json.loads(source.tools)[::-1])),
    ):
        with pytest.raises(ValueError, match="scope drift"):
            b.expand(root, scope, changed, scope.pin)
    for changed in (
        {"policy": h("other")},
        {"runtime": h("other")},
        {"adapter": h("other")},
    ):
        other = edit(scope, receiver=receiver.model_copy(update=changed))
        with pytest.raises(ValueError, match="scope drift"):
            b.expand(root, other, source, scope.pin)
    with pytest.raises(ValueError, match="missing full tools"):
        b.expand(root, scope, source, scope.pin)


def test_receiver_original_reply():
    """A faithful transcription, a silent modification and a token swap."""
    from scenesmith.scene_expert.qwen4 import bf16_capture as consumer
    from scenesmith.scene_expert.slow_memory.opsd import c_capture as cap

    _, renderer, _, _ = _receiver_prefix(scope_only=True)

    args = {"asset_id": "seat", "x": 1.1, "y": 2, "yaw": 0}
    start = b"</think>\n<tool_call>\n<function=" + f.ADD.encode() + b">\n"
    values = b"".join(
        f"<parameter={key}>\n{val}\n</parameter>\n".encode()
        for key, val in args.items()
    )
    original = start + values + b"</function>\n</tool_call><|im_end|>"
    calls = [{"id": h("draw"), "function": {"name": f.ADD, "arguments": args}}]
    response = raw(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "tool_calls": calls},
                }
            ]
        }
    )
    draw = cap.Draw(
        arm="Z",
        request=h("draw"),
        sdk_reply=response,
        original=original,
        captured_ns=17,
        token_ids=renderer.encode(original),
    )
    assert draw.calls(renderer.encode, require_sample=True) == calls
    t = trace(observation("C"), x=1.1, call_id=h("draw"))
    t = edit(t, proposal=raw(calls), dispatch=raw(calls))
    assert consumer._proposal(
        consumer.Draw.decode(draw.encode()), t, renderer.vocab
    ) == h("draw")
    for bad in (
        edit(draw, sdk_reply=response.replace(b"1.1", b"1.2")),
        edit(draw, request=h("another")),
        edit(draw, token_ids=draw.token_ids[:-1]),
        edit(draw, original=original.replace(b"1.1", b"1.2")),
    ):
        with pytest.raises(ValueError):
            bad.calls(renderer.encode, require_sample=True)


def test_receiver_worker_fields(tmp_path):
    """Send only public structural assertions through the other side's checked types."""
    from pathlib import Path

    from control import c_receiver as rx
    from scenesmith.scene_expert.qwen4 import bf16_ingress as ingress
    from scenesmith.scene_expert.slow_memory.opsd import c_bf16 as b
    from scenesmith.scene_expert.slow_memory.opsd import c_offline as co

    # A's two-image example plus ten inert synthetics. No real roster or production credentials.
    p, _, _, _ = _receiver_prefix(
        scope_only=True, extra_tools=tuple(f"fixture_{i}" for i in range(10))
    )
    obs = rx.observe(p, json.loads(p.items))[0]
    receiver = b.bf.Receiver(
        precision="BF16",
        parent=b.bf.INDEX_SHA,
        adapter=h("adapter"),
        policy=h("student"),
        runtime=h("runtime"),
        processor=b.bf.PROCESSOR_PIN,
        template=b.contract.EFFECTIVE_SHA,
        tools=digest(json.dumps(json.loads(p.tools), ensure_ascii=False).encode()),
    )
    root = Path("tmp/local_only/qwen4-transfer/Qwen4-35B-A3B-FP8").resolve()
    w = co.donor_window(f.component(assignment("D"), "synthetic"))
    rev = review(w, h("parent"))
    scope, source = b.reconstruct(
        root,
        p.encode(),
        f.snapshot(w, rev, rev.pin),
        f.component(assignment("C"), "synthetic"),
        rev.published + 1,
        receiver,
    )
    target = scope.registration.observations[0].pre
    shared = ingress.Target.from_bytes(scope.shared_target())
    assert shared.protocol == target.schema_id
    templates = ingress.Templates.measure(
        (root / "tokenizer-compat/chat_template.jinja").read_bytes()
    )
    ingress.match_receiver(shared, receiver, templates)
    native, _ = b.native_history.NativeInput(
        wire=p.pending, schema_sha=receiver.tools, images=obs.pre.images
    ).project(source.control, source.card)
    assert native == source and scope.q8_tools == obs.pre.tools_sha != receiver.tools
    assert (
        p.state.version == 0
        and scope.initial.version == shared.scene_version == target.scene_version == 1
    )
    assert (
        scope.initial.objects == p.state.objects
        and scope.initial.state == p.state.state
    )
    assert scope.initial.pin == scope.registration.observations[0].geometry
    assert (
        scope.initial.pin != p.state.pin
        and shared.instances_sha != target.instances_sha
    )
    assert shared == ingress._target(
        native,
        receiver,
        templates,
        json.loads(native.registry)["version"],
        b.contract.digest(
            [
                b.native_replay.Instance(**x.model_dump()).model_dump()
                for x in p.state.objects
            ]
        ),
    )
    assert templates.model_dump() == scope.templates.model_dump()
    (tmp_path / "target.json").write_bytes(shared.model_dump_json().encode())
    (tmp_path / "full_text.json").write_bytes(scope.encode())
    assert digest((root / "config.json").read_bytes()) != b.codec.CONFIG_SHA
    with pytest.raises(ValueError, match="processor drift"):
        b.expand(root, scope, source, scope.pin)


def test_receiver_separate_permission(tmp_path):
    """Ephemeral verifier unit vectors only. No files or real approvals are issued."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from control import c_receiver as rx

    d, r = assignment("D"), assignment("C")

    def source(a, case):
        return edit(a, task=edit(a.task, namespace=rx.NAMESPACE, case=case))

    order = rx.Order(
        purpose="SR-20261217-BF16-F2/C-prepare-only/1",
        assignments=(source(d, "108"), source(r, "105")),
        window=h("test-window"),
        review=h("test-review"),
        bank=h("test-bank"),
        audit=h("test-audit"),
        prefix=h("test-prefix"),
        assets=h("test-assets"),
        files=h("test-files"),
        room=h("test-room"),
        issued=2,
        expires=4,
    )
    test = Ed25519PrivateKey.generate()
    public = test.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def vector(value):
        return test.sign(value.purpose.encode() + b"\0" + value.encode())

    sig = vector(order)
    rx.verify(rx.Order.decode(order.encode()), sig, public, 3)
    for point in (1, 4, 5):
        with pytest.raises(ValueError):
            rx.verify(order, sig, public, point)
    for name in (
        "window",
        "review",
        "bank",
        "prefix",
        "assets",
        "room",
        "audit",
        "files",
    ):
        with pytest.raises(ValueError):
            rx.verify(edit(order, **{name: h("changed")}), sig, public, 3)
    wrong = edit(order, assignments=(order.assignments[0], source(r, "146")))
    with pytest.raises(ValueError):
        rx.verify(wrong, vector(wrong), public, 3)
    with pytest.raises(ValueError):
        rx.verify(
            order, test.sign(b"SceneRSI/cold.3/continue\0" + order.encode()), public, 3
        )
    rx.e.claim_once(tmp_path, order.prefix, order.pin)
    with pytest.raises(FileExistsError):
        rx.e.claim_once(tmp_path, order.prefix, order.pin)
