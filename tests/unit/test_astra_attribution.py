"""B algebraic bookkeeping and exclusion checks, with no scene access."""

from __future__ import annotations

import pytest

from scenesmith.scene_expert.astra.attribution import (
    Choices,
    Decision,
    Delivery,
    Observation,
    daily,
    receipt_digest,
    roster_digest,
    shared_digest,
)
from scenesmith.scene_expert.astra.fork_review import isolation
from scenesmith.scene_expert.astra.responses_wire import digest


def _plan(k: str, same: bool = False) -> Decision:
    a, b = map(digest, ("hold", "move"))
    return Decision(
        family=k,
        group=digest(k),
        source=("example", k, digest(("row", k))),
        pre=digest(("pre", k)),
        tools=digest("tools"),
        observation=digest("inputs"),
        pool=digest("pool"),
        budget=digest("budget"),
        seed=123,
        render=digest("render"),
        continuation_policy=digest("follow"),
        safe_actions=(a, b),
        selection=digest(("panel", k)),
        choices=Choices(p0=a, p=a, m=a if same else b, lookup=a, removed=a, shuffled=a),
    )


def _row(plan: Decision, *, win: bool = True) -> Observation:
    k = plan.family

    def receipt(action: str, quality: bool) -> Delivery:
        def ref(name: str) -> str:
            return digest((k, action, name))

        return Delivery(
            protocol=plan.protocol(k),
            action=action,
            native=ref("native"),
            post=ref("post"),
            continuation=ref("full"),
            final=ref("delivery"),
            review=ref("blind"),
            target=quality,
            protected=True,
        )

    p = receipt(plan.choices.p, not win)
    m = receipt(plan.choices.m, win) if plan.choices.m != p.action else p
    return Observation(
        family=k,
        visible=True,
        safe_count=2,
        p=p,
        m=m,
        lookup=p,
        calls=4,
        seconds=10.0,
        cost=0.1,
    )


def _audit(plans: dict, rows: dict, *, confirm: bool = True) -> dict:
    pins = set()
    for k, row in rows.items():
        proto = plans[k].protocol(k)
        pins.add(receipt_digest(proto, row))
        if confirm:
            groups = {}
            for arm in ("p", "m", "lookup"):
                if r := getattr(row, arm):
                    groups.setdefault(r.action, []).append(arm)
            for arms in groups.values():
                if len(arms) > 1:
                    pins.add(shared_digest(proto, row, tuple(arms)))
    return daily(
        plans, rows, roster_sha256=roster_digest(plans), verified=frozenset(pins)
    )


def test_paired_denominator_including_failure_unreviewed_and_missing() -> None:
    plans = {
        k: _plan(k, k == "tie")
        for k in ("win", "loss", "tie", "failed", "partial", "absent")
    }
    rows = {
        k: _row(plans[k], win=k != "loss") for k in ("win", "loss", "tie", "partial")
    }
    rows["failed"] = Observation(
        family="failed", visible=False, safe_count=0, m_not_executed=True
    )
    plans["failed"] = plans["failed"].model_copy(
        update={"choices": None, "safe_actions": ()}
    )
    row = rows["partial"]
    rows["partial"] = row.model_copy(
        update={"m": row.m.model_copy(update={"protected": None})}
    )
    stats = _audit(plans, rows)
    assert (
        stats["vs_p"]
        == stats["vs_lookup"]
        == {"w": 1, "l": 1, "t": 1, "u": 3, "judged": 3, "bounds": [-0.5, 0.5]}
    )
    assert stats["assigned"] == 6 and stats["changed"] == 3
    assert stats["m_not_executed"] == 1 and stats["m_unknown_protection"] == 2
    assert stats["m_safe"] == 3 and stats["m_damage"] == 0
    assert stats["cost_known"] == pytest.approx(0.4) and stats["calls_known"] == 16
    assert stats["missing_seconds"] == 2
    hurt = rows["win"].model_copy(
        update={"m": rows["win"].m.model_copy(update={"protected": False})}
    )
    observed = _audit({"win": plans["win"]}, {"win": hurt})
    assert observed["m_damage"] == 1 and observed["vs_p"]["t"] == 1
    assert (
        _audit(
            {"win": plans["win"]}, {"win": rows["win"].model_copy(update={"m": None})}
        )["vs_p"]["u"]
        == 1
    )


@pytest.mark.parametrize("pin", ["native", "review", "final"])
def test_cross_decision_reuse_quarantines_both_even_after_relabelling(pin: str) -> None:
    a, b, c = map(_plan, ("a", "b", "c"))
    x, y, z = map(_row, (a, b, c))
    y = y.model_copy(update={"m": y.m.model_copy(update={pin: getattr(x.m, pin)})})
    stats = _audit({"a": a, "b": b, "c": c}, {"a": x, "b": y, "c": z})
    assert stats["rejected"] == {"a": "reused_evidence", "b": "reused_evidence"}
    assert stats["vs_p"]["w"] == 1 and stats["vs_lookup"]["u"] == 2
    assert stats["vs_p"]["bounds"] == [-1 / 3, 1.0]
    assert stats["calls_known"] == 4 and stats["missing_calls"] == 2


def test_same_replay_requires_independent_equivalence_and_consistent_labels() -> None:
    a = _plan("a", True)
    r = _row(a)
    assert _audit({"a": a}, {"a": r})["vs_p"]["t"] == 1
    assert _audit({"a": a}, {"a": r}, confirm=False)["vs_p"]["u"] == 1
    for field in ("post", "continuation", "native", "final", "target", "protected"):
        value = (
            not getattr(r.m, field)
            if field in ("target", "protected")
            else digest("foreign")
        )
        changed = r.model_copy(update={"m": r.m.model_copy(update={field: value})})
        result = _audit({"a": a}, {"a": changed})
        assert not result["vs_p"]["judged"] and not result["changed"]
    silent = r.model_copy(
        update={"safe_count": 0, "m": r.m.model_copy(update={"target": True})}
    )
    report = _audit({"a": a.model_copy(update={"safe_actions": ()})}, {"a": silent})
    assert not report["vs_p"]["w"] and report["same_action_conflicts"] == 1


def test_branch_binding_and_third_control_not_run() -> None:
    plan = _plan("a")
    r = _row(plan)
    roster = {"a": plan}
    proof = frozenset([receipt_digest(plan.protocol("a"), r)])
    assert daily(roster, {"a": r}, verified=proof)["vs_p"]["u"] == 1
    mutated = r.model_copy(
        update={"lookup": None, "m": r.m.model_copy(update={"target": False})}
    )
    assert not daily(
        roster, {"a": mutated}, verified=proof, roster_sha256=roster_digest(roster)
    )["vs_p"]["judged"]
    for f in (
        "pre",
        "pool",
        "budget",
        "continuation_policy",
        "seed",
        "observation",
        "tools",
        "selection",
        "render",
    ):
        other = plan.model_copy(update={f: 456 if f == "seed" else digest(f + "2")})
        assert _audit({"a": other}, {"a": r})["vs_p"]["u"] == 1
    extra = digest("third")
    plan = plan.model_copy(
        update={
            "choices": plan.choices.model_copy(update={"lookup": extra}),
            "safe_actions": (*plan.safe_actions, extra),
        }
    )
    r = _row(plan).model_copy(update={"lookup": None, "safe_count": 3})
    result = _audit({"a": plan}, {"a": r})
    assert result["vs_lookup"]["u"] == 1 and result["vs_p"]["w"] == 1


def test_transitive_isolation_and_protection() -> None:
    families = {
        "394": ("a", "chair"),
        "422": ("b", "chair"),
        "390": ("a", "coffee"),
        "424": ("b", "coffee"),
        "independent": ("c", "other"),
    }
    groups, edges = isolation(families)
    assert groups == [["390", "394", "422", "424"], ["independent"]] and len(edges) == 4
    a, b = _plan("a"), _plan("b")
    with pytest.raises(ValueError, match="roster"):
        daily({"a": a, "b": b.model_copy(update={"group": a.group})}, {})
    for case in [*groups[0], "0424"]:
        d = a.model_copy(update={"source": ("sceneeval500", case, digest(case))})
        assert _audit({"a": d}, {"a": _row(d)})["rejected"] == {
            "a": "isolated_text_only"
        }


def test_relabelled_replay_and_reported_harm_remain_visible() -> None:
    a, b = map(_plan, ("a", "b"))
    x, y = map(_row, (a, b))
    forged = y.m.model_copy(
        update={"post": x.m.post, "continuation": x.m.continuation, "protected": False}
    )
    r = _audit({"a": a, "b": b}, {"a": x, "b": y.model_copy(update={"m": forged})})
    assert r["vs_p"]["u"] == 2 and r["m_unknown_protection"] == 2
    assert r["reported_damage_ids"] == ["b"] and not r["m_safe"]
    assert r["missing_cost"] == 2
    no_p = x.model_copy(update={"p": None})
    assert _audit({"a": a}, {"a": no_p})["vs_lookup"]["w"] == 0
    wrong = x.model_copy(update={"m_not_executed": True})
    assert _audit({"a": a}, {"a": wrong})["rejected"]["a"] == "execution_conflict"
