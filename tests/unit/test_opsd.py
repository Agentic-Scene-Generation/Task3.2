"""No real samples, engine, scheduler or network. Test the actual vocabulary width."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scenesmith.scene_expert.slow_memory.opsd import (
    schema as s,
    collect as c,
    teacher as t,
    loss as l,
    update as u,
    sources,
)
from scenesmith.scene_expert.qwen4 import contract


def h(name):
    return s.digest(str(name).encode())


def task(i):
    return s.Task(
        namespace="sceneeval500",
        case=str(111 + i),
        raw_row=h(i),
        family=f"family{i}",
        component=h(("component", i)),
        parent=f"house{i}",
        shell=h(("shell", i)),
    )


def change(obj, **kw):
    return type(obj).model_validate({**obj.model_dump(), **kw})


def setup(
    root, segments=("observe", "reasoning", "format", "tool", "object", "parameter")
):
    root.mkdir(exist_ok=True)
    weights = np.zeros((s.V, 8), dtype="<f4")
    (root / "parent.f32").write_bytes(weights.tobytes())
    roster = tuple(
        s.Assignment(
            task=task(i), role=r, split="train", decisions=("turn",) if r == "R" else ()
        )
        for i, r in enumerate(("D", "C", "R"))
    )
    policy = s.Policy(
        model=contract.ALIAS,
        bundle=contract.BUNDLE_SHA,
        template=contract.TEMPLATE_SHA,
        mmproj=h(1),
        engine=h(2),
        tools=h(3),
        tokenizer=h(4),
        decoding=h(5),
        grammar=h(6),
        controller=h(7),
        projection=l.PERMUTATION,
        parent_u=s.digest(weights.tobytes()),
        bank=h(8),
        generation=0,
        vocab=s.V,
    )
    card = t.Card(
        donor=task(0).pin,
        bank=policy.bank,
        published=1,
        lineage="verified_pure_q8",
        evidence=h(9),
        condition="anchor_visible",
        relation="access",
        procedure="check_joint_fit",
        boundary="blocked_path",
        reobserve=True,
    )
    cal = t.Calibration(
        task=task(1).pin,
        policy=policy.pin,
        card=card.pin,
        matched_state_budget=h(10),
        blind_reviews=h(11),
        terminal_pcm=(False, False, True),
        safe_known=True,
        natural_action_difference=True,
        completed=2,
    )
    job = s.Job(run="control", job="fixture", worker="cpu")
    plan = s.Plan(
        version="opsd.plan.v1",
        purpose="opsd_offline_control",
        job=job,
        start=3,
        expiry=9,
        policy=policy,
        source_audit=h(12),
        roster=roster,
        sampling_role="R",
        calibration=cal.pin,
        card=card.pin,
    )
    prompt = s.Prompt(
        ids=(0, 1, 2),
        positions=((0,) * 3, (1,) * 3, (2,) * 3),
        views=(h(13), h(14)),
        spans=((1, 2), (2, 3)),
        public_state=h(15),
        history=h(16),
        receipts=h(17),
    )
    generated = tuple(range(7, 7 + len(segments)))
    steps = tuple(
        s.Step(
            prefix=pin,
            segment=segment,
            support=h("all"),
            active=segment not in ("reasoning", "format"),
        )
        for pin, segment in zip(c.prefixes(prompt, generated), segments, strict=True)
    )
    sample = s.Sample(
        version="opsd.student.v1",
        job=job,
        plan=plan.pin,
        policy=policy.pin,
        task=task(2).pin,
        event="sample",
        decision="turn",
        sampled=4,
        role="furniture.designer",
        source="current_q8_native",
        retrieval="off",
        request=h(18),
        response=h(19),
        controller_trace=h(20),
        prompt=prompt,
        observation_current=True,
        generated=generated,
        steps=steps,
        mask=c.select(steps, True),
    )
    c.seal(root, plan, sample.wire(), sample.pin, 0, 5)
    payload = card.visible()
    k = len(payload)
    teacher = change(
        prompt,
        ids=(0, *payload, 1, 2),
        positions=tuple((i,) * 3 for i in range(k + 3)),
        spans=((1 + k, 2 + k), (2 + k, 3 + k)),
    )
    enc = t.Encoding(
        sample=sample.pin,
        card=card.pin,
        policy=policy.pin,
        offset=1,
        card_ids=tuple(payload),
        payload_sha256=s.digest(payload),
        prompt=teacher,
        encoding_receipt=h(21),
    )
    enc = change(enc, encoding_receipt=enc.commitment(prompt))
    permit = u.Permit(
        version="opsd.update.v1",
        purpose="opsd_offline_control",
        job=job,
        plan=plan.pin,
        samples=(sample.pin,),
        encodings=(enc.pin,),
        worker_alignment=h(22),
        worker_reload=h(23),
        noise_kl=0.0,
        noise_gradient=0.0,
        start=6,
        expiry=12,
    )
    for key, value in (
        ("plan", plan),
        ("calibration", cal),
        ("card", card),
        ("0.teacher", enc),
        ("permit", permit),
    ):
        (root / (key + ".json" if key != "0.teacher" else key)).write_bytes(
            value.wire()
        )
    return plan, sample, enc, permit


def fixture_scores(request, mode="signal"):
    def feed(teacher):
        logits = np.stack(
            [
                np.random.default_rng(r.j + int(teacher and mode != "zero") + 1)
                .normal(size=s.V)
                .astype("<f4")
                for r in request.rows
            ]
        )
        if mode == "nonfinite":
            logits[0, 0] = np.nan
        return l.Scores(
            request.policy,
            tuple(
                (r.teacher_row if teacher else r.student_row) + int(mode == "shift")
                for r in request.rows
            ),
            tuple(
                r.teacher_prefix if teacher else r.student_prefix for r in request.rows
            ),
            tuple(h("wrong") if mode == "grammar" else r.support for r in request.rows),
            logits,
            "raw_q8_before_head",
        )

    return feed(False), feed(True)


def test_alignment(tmp_path):
    plan, sample, enc, permit = setup(tmp_path, ("observe",) * 129)
    reqs = list(t.align(sample, enc, plan.card))
    assert len(reqs) == 8 and all(len(r.rows) == 16 for r in reqs)
    assert reqs[0].rows[0].student_row == 2 and reqs[0].rows[0].teacher_row == 2 + len(
        enc.card_ids
    )
    assert reqs[-1].forced == sample.generated[:127] and len(sample.generated) == 129
    with pytest.raises(FileExistsError):
        c.seal(tmp_path, plan, sample.wire(), sample.pin, 0, 5)
    for bad in (
        change(sample, generated=(0,) * 129),
        change(sample, policy=h(99)),
        change(sample, mask=(0,)),
        change(sample, sampled=9),
        change(sample, plan=h(99)),
    ):
        with pytest.raises(ValueError):
            c.validate(plan, bad, 0)
    for bad in (
        change(enc, prompt=change(enc.prompt, receipts=h(44))),
        change(enc, card=h(99)),
        change(
            enc, prompt=change(enc.prompt, positions=((3,) * 3,) * len(enc.prompt.ids))
        ),
        change(enc, prompt=change(enc.prompt, views=enc.prompt.views[::-1])),
    ):
        with pytest.raises(ValueError):
            list(t.align(sample, bad, plan.card))
    with pytest.raises(ValidationError):
        change(sample, source="astra")
    with pytest.raises(ValidationError):
        change(plan, roster=plan.roster + (plan.roster[-1],))
    with pytest.raises(ValueError):
        u.load_batch(tmp_path, change(permit, purpose="opsd_update"))


def test_mask_and_calibration(tmp_path):
    plan, sample, enc, permit = setup(tmp_path)
    assert sample.mask == (0, 3, 4, 5)
    (req,) = t.align(sample, enc, plan.card)
    assert req.forced == sample.generated[:5] and [r.j for r in req.rows] == [
        0,
        3,
        4,
        5,
    ]
    for segment in ("reasoning", "format", "unseen", "invalid", "forced", "object"):
        with pytest.raises(ValueError):
            c.select((change(sample.steps[0], segment=segment),), False)
    broken = change(sample.steps[0], segment="invalid", active=False)
    assert c.select((*sample.steps[:3], broken), False) == (0,)
    with pytest.raises(ValueError):
        c.select((broken, sample.steps[0]), True)
    card = s.read(tmp_path / "card.json", plan.card, t.Card)
    cal = s.read(tmp_path / "calibration.json", plan.calibration, t.Calibration)
    for bad in (
        change(cal, safe_known=False),
        change(cal, terminal_pcm=(True, False, True)),
        change(cal, completed=9),
        change(cal, task=task(2).pin),
    ):
        with pytest.raises(ValueError):
            t.approve(change(plan, calibration=bad.pin), card, bad)
    with pytest.raises(ValidationError):
        change(card, procedure="move to x=1")


def test_loss_and_candidate(tmp_path):
    root = tmp_path / "private"
    plan, sample, enc, permit = setup(root)
    _, parent, batch = u.load_batch(root, permit)
    ids = l.projection()
    z = np.random.default_rng(2).normal(size=s.V)
    assert np.max(np.abs(l.feature(z, ids) - l.feature(z + 3, ids))) < 1e-11
    assert np.array_equal(z + parent @ l.feature(z, ids), z)

    def calc(mode, weights=parent):
        return l.evaluate(
            batch, plan.card, ids, parent, weights, lambda r: fixture_scores(r, mode)
        )

    for mode in ("shift", "nonfinite", "grammar"):
        with pytest.raises(ValueError):
            calc(mode)
    zero = calc("zero")
    assert zero.kl == 0 and not zero.gradient.any()
    res = calc("signal")
    idx = np.unravel_index(np.argmax(abs(res.gradient)), res.gradient.shape)
    plus = parent.copy()
    plus[idx] = 2**-12
    diff = (calc("signal", plus).kl - calc("signal", -plus).kl) / (2 * plus[idx])
    err = float(abs(float(diff) - res.gradient[idx]))
    assert err < 1e-9

    def run():
        return u.update(
            root,
            tmp_path / "ledger",
            permit.pin,
            permit.job,
            fixture_scores,
            clock=lambda: 7,
        )

    result = run()
    assert result["status"] == "offline_candidate" and not result["promoted"]
    assert result["after"] < result["before"] and result["tokens"] == 4
    assert result["teacher_gap_before"] == 4 and result["student_flip_after"] == 0
    assert [r["fp32"]["student_before"] for r in result["positions"]] == [
        30266,
        120891,
        236368,
        209232,
    ]
    assert not any(r["fp32"]["student_flip_after"] for r in result["positions"])
    assert result["native_action_changed"] is result["delivered"] is None
    assert "changed_argmax" not in result
    with pytest.raises(FileExistsError):
        run()
    out = tmp_path / "ledger" / plan.pin
    (out / "candidate.f32").write_bytes(b"tamper")
    with pytest.raises(ValueError):
        u.verify(out, result["manifest"])
    if report := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(report) / "opsd.json").write_text(
            json.dumps(dict(result, finite_difference_error=err))
        )


def test_noop(tmp_path):
    for kind, segments in (("empty", ("reasoning",)), ("noise", ("tool",))):
        root = tmp_path / kind
        plan, _, _, permit = setup(root, segments)
        result = u.update(
            root,
            root / "ledger",
            permit.pin,
            permit.job,
            lambda r: fixture_scores(r, "zero"),
            clock=lambda: 7,
        )
        assert (
            result["status"] == "noop_" + kind
            and not (root / "ledger" / plan.pin / "candidate.f32").exists()
        )


def test_restricted():
    gen = np.random.default_rng(12)
    p, q = [np.exp(l.logp(gen.normal(size=s.V))) for _ in range(2)]
    bias = np.array([1.0, -0.7])
    lp = np.log(p)
    lp[:2] += bias
    assert (
        abs(l.restricted_delta(p[:2], q[:2], bias) - q @ (np.log(p) - l.logp(lp)))
        < 1e-13
    )
    with pytest.raises(ValueError):
        l.restricted_delta(p[:2] / sum(p[:2]), q[:2], bias)


def test_ancestry():
    p = sources.Ancestor(artifact=h(1), provider="q8", parents=())
    r = sources.Ancestor(artifact=h(2), provider="q8", parents=(h(1),))
    proof = sources.Audit(
        version="opsd.source.v1",
        assignments=(),
        protected_components=(h(8),),
        protected_shells=(),
        component_review=h(9),
        public_roles_verified=True,
        fresh_geometry=True,
        prior_ineligible=(),
        graph=(p, r),
    )
    proof.pure({h(2)})
    for graph in ((r, p), (r,), (change(p, provider="astra"), r)):
        with pytest.raises(ValueError):
            change(proof, graph=graph).pure({h(2)})


@pytest.mark.skipif(not os.getenv("A_PROBE_ROOT"), reason="original CSV mount")
def test_extended_source():
    root = Path(os.environ["A_PROBE_ROOT"])
    for key, (pin, _) in sources.CANDIDATES.items():
        row = sources.source(root, sources.NAMESPACE, key, pin)
        assert row["ID"] == key and row["ObjCount"]
        with pytest.raises(ValueError):
            sources.source(root, "sceneeval500", key, pin)


def test_frozen_scores(tmp_path):
    from scenesmith.scene_expert.slow_memory.opsd import entry as e

    plan, sample, enc, permit = setup(tmp_path)
    card = s.read(tmp_path / "card.json", plan.card, t.Card)
    assert not set(json.loads(card.visible())) & {
        "donor",
        "bank",
        "published",
        "evidence",
    }
    (req,) = t.align(sample, enc, plan.card)

    def blob(scores):
        raw = scores.logits.tobytes()
        pin = s.digest(raw)
        (tmp_path / (pin + ".f32")).write_bytes(raw)
        return e.Side(
            rows=scores.rows,
            prefixes=scores.prefixes,
            support=scores.supports,
            raw_f32le=pin,
        )

    a, b = fixture_scores(req)
    block = e.Block(student=blob(a), teacher=blob(b))
    index = e.ScoreIndex(
        version="opsd.w2.v1",
        job=plan.job,
        plan=plan.pin,
        policy=plan.policy.pin,
        domain="raw_q8_before_head",
        forced_student_ids=True,
        online_gate_verified=True,
        masked_private_reasoning=True,
        blocks=(block,),
    )
    engine = e.EngineCheck(
        policy=plan.policy.pin,
        controlled_role="furniture.designer",
        full_vocabulary=True,
        zero_equivalent=True,
        nonzero_above_noise=True,
        restart_reproduced=True,
        unload_equivalent=True,
        other_roles_unchanged=True,
        proof=h("fixture"),
    )
    (tmp_path / "scores.json").write_bytes(index.wire())
    (tmp_path / "engine.json").write_bytes(engine.wire())
    permit = change(permit, worker_alignment=index.pin, worker_reload=engine.pin)
    reader = e.FrozenScores(tmp_path, permit)
    aa, bb = reader(req)
    assert np.array_equal(aa.logits, a.logits) and np.array_equal(bb.logits, b.logits)
    path = tmp_path / (block.student.raw_f32le + ".f32")
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError):
        reader(req)


def test_family_macro(tmp_path):
    plan, a, enc, _ = setup(tmp_path, ("tool", "parameter"))
    ids = l.projection()
    u0 = np.zeros((s.V, 8), dtype="<f4")

    def pair(name, task_pin, mask):
        sample = change(a, event=name, task=task_pin, mask=mask)
        return sample, change(enc, sample=sample.pin)

    x = pair("x", task(2).pin, (0,))
    y = pair("y", task(2).pin, (0, 1))
    z = pair("z", task(3).pin, (1,))

    def calc(batch):
        return l.evaluate(batch, plan.card, ids, u0, u0, fixture_scores).kl

    assert calc((x, y, z)) == pytest.approx(
        (calc((x,)) + calc((y,))) / 4 + calc((z,)) / 2, abs=1e-12, rel=0
    )


def test_batch_drift(tmp_path):
    root = tmp_path / "private"
    _, _, _, permit = setup(root)

    def bad(req):
        (root / "parent.f32").write_bytes(b"wrong")
        return fixture_scores(req)

    with pytest.raises(ValueError, match="fingerprint"):
        u.update(
            root, tmp_path / "ledger", permit.pin, permit.job, bad, clock=lambda: 7
        )
    assert not list((tmp_path / "ledger").rglob("candidate*"))


def test_w3_control():
    p = np.array([[0.1, 0.05], [0.25, 0.3]])
    q = np.array([[0.2, 0.1], [0.3, 0.05]])
    x = np.array([[False, False, True], [True, True, False]])
    w = np.array([0.5, 0.5])
    assert l.restricted_delta(p[0], p[0], np.zeros(2)) == 0.0
    delta, diff = l.restricted_step(p, q, x, w)
    assert diff < 0 and delta.shape == (2, 4)
    with pytest.raises(ValueError):
        l.restricted_step(p, p, x, w)


def test_approval_boundary(tmp_path):
    from scenesmith.scene_expert.slow_memory.opsd import entry as e

    plan, sample, enc, permit = setup(tmp_path / "private")
    job = permit.job
    control = tmp_path / "control"
    control.mkdir()
    out = tmp_path / "outputs" / "scenersi" / job.run
    auth = e.Authorization(
        owner="A",
        purpose="opsd_update",
        permit=permit.pin,
        job=job,
        reviewer="offline",
        approved=True,
        start=6,
        expiry=12,
    )
    release = e.Release(
        version="opsd.release.v1",
        owner="A",
        kind="a_update",
        job=job,
        permit=permit.pin,
        source=h("source"),
        approval=auth.pin,
        allocation=job.pin,
        destination=str(out.resolve()),
    )
    for name, item in (("PLAN", release), ("APPROVAL", auth), ("ALLOCATION", job)):
        (control / (name + ".json")).write_bytes(item.wire())
    (control / "source.sha256").write_bytes(b"source")
    for kind, identity in (
        ("a_eval", job),
        ("a_update", change(job, worker="other")),
        ("a_update", job),
    ):
        with pytest.raises(ValueError):
            e.execute(tmp_path, kind, identity, release.pin)
    assert not out.exists()


def test_worker_prefix_gate(tmp_path):
    from scenesmith.scene_expert.qwen4 import score_adapter as w

    _, a, _, _ = setup(tmp_path)
    tokens = (248069, *w.CHOICE, w.D[0])
    steps = (change(a.steps[0], segment="format", active=False),) * (
        len(tokens) - 1
    ) + (
        change(a.steps[0], segment="tool"),
    )
    valid = change(a, generated=tokens, steps=steps, mask=(len(tokens) - 1,))
    with pytest.raises(ValueError, match="current observation"):
        c.check_native_mask(valid)
    with pytest.raises(ValueError):
        c.check_native_mask(change(valid, observation_current=False))
    with pytest.raises(ValueError):
        c.check_native_mask(change(valid, generated=tokens[1:]))


def test_wrong_tokens_with_same_card(tmp_path):
    plan, sample, enc, permit = setup(tmp_path)
    bad_ids = (36, 37, *enc.card_ids[2:])
    wrong = change(
        enc, card_ids=bad_ids, prompt=change(enc.prompt, ids=(0, *bad_ids, 1, 2))
    )
    with pytest.raises(ValueError, match="commitment"):
        list(t.align(sample, wrong, plan.card))
    wrong = change(wrong, encoding_receipt=wrong.commitment(sample.prompt))
    (tmp_path / "0.teacher").write_bytes(wrong.wire())
    with pytest.raises(ValueError, match="codec"):
        u.load_batch(tmp_path, change(permit, encodings=(wrong.pin,)))


def test_crossing_and_legal_jacobian(tmp_path):
    plan, a, enc, _ = setup(tmp_path, ("parameter",))
    step = change(a.steps[0], legal=(0, 1), field="x")
    a = change(a, steps=(step,))
    batch = ((a, change(enc, sample=a.pin)),)
    parent = np.zeros((s.V, 8), dtype="<f4")

    def boundary(request):
        x, y = fixture_scores(request)
        x.logits[:] = np.linspace(-1, 0, s.V)
        x.logits[0, :2] = [1, 0.9]
        y.logits[0, 1] = 100
        return x, y

    def score(weights):
        return l.evaluate(batch, plan.card, l.projection(), parent, weights, boundary)

    start = score(parent)
    assert not start.gradient[2:].any()
    end = score((parent - start.gradient / start.bound).astype("<f4"))
    assert end.kl < start.kl and end.rounded_kl < start.rounded_kl
    for row in (end.positions[0], end.positions[0]["fp32"]):
        assert row["teacher_gap_before"] and row["student_flip_after"]
        assert row["legal_margin_before"] < 0 < row["legal_margin_after"]
        assert row["teacher_logp_delta"] > 0
    if report := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(report) / "crossing.json").write_text(json.dumps(end.positions))


@pytest.mark.parametrize("failure", [None, "ValueError"])
def test_review_boundary(tmp_path, failure):
    from scenesmith.scene_expert.slow_memory.opsd import entry as e

    e.write_review(
        tmp_path,
        dict(owner="A"),
        (
            dict(
                status="offline_candidate",
                positions=[
                    dict(
                        teacher_preferred=999999,
                        teacher_gap_before=True,
                        student_flip_after=False,
                        fp32=dict(teacher_gap_before=True, student_flip_after=False),
                    )
                ],
            )
            if not failure
            else {}
        ),
        failure,
    )
    assert {p.name for p in tmp_path.iterdir()} == {
        "config.json",
        "metrics.json",
        "summary.json",
        "audit.json",
        "trace.json",
        "run.log",
        "evidence_index.json",
    }
    data = json.loads((tmp_path / "evidence_index.json").read_bytes())
    assert len(data["files"]) == 6 and data["missing_reason"]
    for name, pin in data["files"].items():
        raw = (tmp_path / name).read_bytes()
        assert b"teacher_preferred" not in raw and s.digest(raw) == pin
    assert json.loads((tmp_path / "metrics.json").read_bytes())["delivered"] is None
