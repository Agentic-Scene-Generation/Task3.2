"""Original text and algebraic unit checks only. No room, receiver or client."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from scenesmith.scene_expert.astra.front_audit import (
    _quantity_conflicts,
    _rows,
    public_front,
)
from scenesmith.scene_expert.astra.opportunity import (
    Delivery,
    Observation,
    PendingSpace,
    Screening,
    compare_space,
    daily,
)
from scenesmith.scene_expert.astra.responses_wire import digest

CSV = Path(__file__).resolve().parents[2] / "scripts/assets/annotations.csv"


def test_priority_review_and_strata() -> None:
    """Manual PI grouping is an evaluation label, not a production lookup."""
    corpus = _rows(CSV)
    ids = (390, 394, 410, 422, 424, 431, 432, 449, 451, 454, 459, 469, 471, 491)
    readings = {i: public_front(corpus[i][0]["Description"]) for i in ids}
    assert Counter(r["kind"] for r in readings.values()) == {
        "chair_desk": 2,
        "coffee_table_sofa": 2,
        "layer": 5,
        "layer_reference_unknown": 1,
        "multiple_at_door": 1,
        "window_anchor": 1,
        "container_support": 1,
        "paired_peripherals": 1,
    }
    for i, d in readings.items():
        prompt = corpus[i][0]["Description"]
        for part in d["evidence"].values():
            assert part["raw"] == prompt[slice(*part["span"])]
        assert "state_permission" in d["missing"]
        assert bool(_quantity_conflicts(corpus[i][0])) == (i == 422)
    assert readings[390]["order"] == "inverted" and readings[424]["anchor"] == "couch"
    assert readings[471]["kind"] == "layer_reference_unknown"
    assert [i for i, r in readings.items() if r.get("legacy_direct")] == [394, 422]
    assert [i for i, r in readings.items() if r.get("check_load")] == [390, 424]
    assert [
        i for i, r in readings.items() if r.get("cues", {}).get("shared_floor")
    ] == [390, 422, 424]


def test_raw_grounding_and_unresolved_roles() -> None:
    """Minimal language mutations on actual text, without constructing a state."""
    r = _rows(CSV)[424][0]["Description"]
    shifted = r.replace("in front", "in \nfront")
    d = public_front(shifted)
    assert d["normalized"] == public_front(r)["normalized"]
    assert d["prompt_sha256"] != public_front(r)["prompt_sha256"]
    assert "in \nfront" in d["evidence"][d["source"]]["raw"]
    for bad in (
        r.replace("in front of", "behind"),
        r + " A sofa stands nearby.",
        r + " Another coffee table is in front of the couch.",
        r.replace("in front of", "is not in front of"),
        r.replace("in front of the couch", "in front of it"),
    ):
        assert "subject" not in public_front(bad)


def _rect(x: float, size: float = 1.0) -> tuple:
    return ((x, 0.0), (x + size, 0.0), (x + size, size), (x, size))


def _inputs(frame: str = "floor") -> tuple:
    """Unit squares and a square public domain for testing translation algebra."""
    snap = {
        "objects": {
            "s": {"origin": [0.0, 0.0], "immutable": False, "footprint": _rect(0.0)}
        }
    }
    pre = digest(snap)
    pool = {}
    for label, x in (("projection", 0.0), ("alternative_1", 2.0)):
        item = {
            "travel": x,
            "footprint": _rect(x),
            "args": {"object_id": "s", "x": x, "y": 0.0, "yaw": None},
        }
        item["id"] = digest([pre, "rules", item])
        pool[label] = item
    view = {
        "pre": pre,
        "constraints": "rules",
        "original": {"object_id": "s"},
        "choices": pool,
        "frozen": digest(pool),
        "rules": {"locked": False, "blocked": []},
    }
    domain = PendingSpace(frame=frame, centres=_rect(0.0, 2.0), offsets=_rect(0.0))
    review = Screening(
        pre=pre,
        frozen=view["frozen"],
        safe_ids=frozenset(c["id"] for c in pool.values()),
        unloaded=True,
        domains_complete=True,
        domains=(domain,),
    )
    return view, snap, review


def test_equal_area_translation_and_hold() -> None:
    """Carry-over translation cannot create surface. Hold wins a tie."""
    for frame in ("floor", "carrier", "fixed_surface"):
        view, snap, s = _inputs(frame)
        report = compare_space(view, snap, s)
        assert report["proposal"] == view["choices"]["projection"]["id"]
        assert report["diagnostic_alternative"] != report["proposal"]
        assert report["before_m2"] == [3.0 if frame == "floor" else 4.0]
        assert all(r["minimum"] == 1.0 for r in report["residuals"].values())
        view["choices"] = dict(reversed(list(view["choices"].items())))
        assert report == compare_space(view, snap, s)


def test_public_domain_only_and_protected_alternatives() -> None:
    """A square domain shifted left gives a public 2/1 ratio at x=2."""
    view, snap, s = _inputs()
    domain = s.domains[0].model_copy(update={"centres": _rect(-1.0, 2.0)})
    s = s.model_copy(update={"domains": (domain,)})
    report = compare_space(view, snap, s)
    cid = report["proposal"]
    assert report["program"] != cid
    assert report["before_m2"] == [2.0]
    assert report["residuals"][cid]["minimum"] == 2.0
    # Min over all roles, not the best protected one.
    other = domain.model_copy(update={"centres": _rect(1.0, 2.0)})
    both = compare_space(view, snap, s.model_copy(update={"domains": (domain, other)}))
    assert both["proposal"] == report["program"]
    for missing in (
        domain.model_copy(update={"offsets": None}),
        domain.model_copy(update={"centres": _rect(0.0)}),
    ):
        out = compare_space(view, snap, s.model_copy(update={"domains": (missing,)}))
        assert (
            out["status"] == "unknown_or_zero_denominator"
            and out["proposal"] == out["program"]
        )
    for edit in ({"unloaded": False}, {"unloaded": None}, {"safe_ids": frozenset()}):
        assert compare_space(view, snap, s.model_copy(update=edit))["proposal"] is None
    single = s.model_copy(update={"safe_ids": s.safe_ids - {cid}})
    assert compare_space(view, snap, single)["status"] == "single_safe_action"
    with pytest.raises(ValidationError):
        PendingSpace.model_validate(
            {**domain.model_dump(), "purpose": "use", "future": 1.0}
        )
    view["choices"]["projection"]["travel"] = 1.0
    with pytest.raises(ValueError, match="stale"):
        compare_space(view, snap, s)


def test_legacy_daily_cannot_certify_or_pool_receipts() -> None:
    """The old label-only shape retains every assigned row but has no authority."""
    assert daily({}, {})["vs_p"]["bounds"] is None
    with pytest.raises(ValueError, match="roster"):
        daily({"1": "same", "2": "same"}, {})
    p = Delivery(
        protocol="a" * 64,
        action="b" * 64,
        review="c" * 64,
        target=False,
        protected=True,
    )
    m = Delivery(
        protocol="a" * 64, action="d" * 64, review="e" * 64, target=True, protected=True
    )
    first = Observation(family="i", visible=True, safe_count=2, p=p, m=m, lookup=p)
    rows = {"a": first, "b": first.model_copy(update={"family": "j"})}
    result = daily({"a": "i", "b": "j"}, rows)
    assert result["vs_p"]["u"] == result["vs_lookup"]["u"] == 2
    assert result["rejected"] == {"a": "reused_evidence", "b": "reused_evidence"}
    same = first.model_copy(
        update={"p": p.model_copy(update={"action": m.action}), "safe_count": 0}
    )
    result = daily({"a": "i"}, {"a": same})
    assert result["vs_p"]["w"] == 0 and result["same_action_conflicts"] == 1
    assert result["m_unknown_protection"] == 1 and not result["m_safe"]


def test_joint_before_area_and_no_bad_fallback() -> None:
    """PI algebra: the smaller area fits two objects on opposite sides."""
    v, s, r = _inputs()
    item = v["choices"]["alternative_1"]
    del item["id"]
    item["travel"] = item["args"]["x"] = 0.7
    item["footprint"] = _rect(0.7)
    item["id"] = digest([v["pre"], "rules", item])
    v["frozen"] = digest(v["choices"])
    d = PendingSpace(
        frame="floor",
        centres=((-0.6, 0.0), (2.0, 0.0), (2.0, 0.6), (-0.6, 0.6)),
        offsets=((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)),
    )
    r = Screening(
        pre=v["pre"],
        frozen=v["frozen"],
        safe_ids=frozenset(x["id"] for x in v["choices"].values()),
        unloaded=True,
        domains_complete=True,
        domains=(d, d),
    )
    out = compare_space(v, s, r)
    keep = v["choices"]["projection"]["id"]
    for cid, area, can_fit in ((keep, 0.36, True), (item["id"], 0.48, False)):
        entry = out["residuals"][cid]
        assert entry["after_m2"] == pytest.approx([area, area])
        assert entry["joint"]["possible"] is can_fit
    assert out["proposal"] == keep and out["eligible_ids"] == [keep]
    assert out["diagnostic_alternative"] is None
    assert out["safe_count"] == 1 and out["screened_count"] == 2
    assert (
        compare_space(v, s, r.model_copy(update={"safe_ids": frozenset([item["id"]])}))[
            "proposal"
        ]
        is None
    )
    for edit in (
        {"contact": None},
        {"domains": (d, d, d)},
        {"independent_domains": False},
        {"domains": (d, d.model_copy(update={"orientation_known": False}))},
        {"domains": (d, d.model_copy(update={"frame": "carrier"}))},
    ):
        decision = compare_space(v, s, r.model_copy(update=edit))
        assert (
            not decision["eligible_ids"]
            and decision["status"] == "unknown_joint_constraints"
        )
    one = compare_space(v, s, r.model_copy(update={"domains": (d,)}))
    assert one["proposal"] == item["id"]  # preserve the single-role result


def test_static_certificates_include_boundary_and_rotated_footprints() -> None:
    """Check edge-only contact, open intervals and unequal non-box shapes."""
    from fractions import Fraction

    from shapely.affinity import translate
    from shapely.geometry import Polygon, box

    from scenesmith.scene_expert.astra.packing import two_centres

    square = box(-0.5, -0.5, 0.5, 0.5)
    exact = box(0, 0, 1, 0.25)
    far = box(5, 5, 6, 6)
    assert two_centres(far, (exact, exact), (square, square), strict=False)["possible"]
    assert not two_centres(far, (exact, exact), (square, square), strict=True)[
        "possible"
    ]
    # Only a zero-area edge survives; shapely.difference would lose it.
    thin = box(-0.5, 0, 0, 2)
    assert two_centres(box(0, 0, 1, 2), (thin, thin), (square, square), strict=False)[
        "possible"
    ]
    assert not two_centres(
        box(0, 0, 1, 2), (thin, thin), (square, square), strict=True
    )["possible"]
    diamond = Polygon([(-0.55, 0), (0, -0.55), (0.55, 0), (0, 0.55)])
    smaller = Polygon([(-0.4, 0), (0, -0.4), (0.4, 0), (0, 0.4)])
    partial = box(0, 0, 0.6, 0.6)
    result = two_centres(far, (partial, partial), (diamond, smaller), strict=True)
    assert result["possible"]
    x, y = ([float(Fraction(v)) for v in q] for q in result["centres"])
    assert translate(diamond, *x).disjoint(translate(smaller, *y))
    # Separation requires the near body to approach x=-.5 from the left.
    # Its supremum is excluded. An inward move must preserve the pair gap.
    left = box(-1.6, 0, -1.55, 0.25)
    right = box(-1.0, 0, 0.5, 0.25)
    blocker = box(0, 0, 1, 1)
    result = two_centres(blocker, (left, right), (square, square), strict=True)
    assert result["possible"]
    assert Fraction("-0.6") < Fraction(result["centres"][1][0]) < Fraction("-0.5")
    for q in result["centres"]:
        assert translate(square, *[float(Fraction(v)) for v in q]).disjoint(blocker)


def test_same_public_pool_for_six_suggestions_and_no_donor_leakage() -> None:
    """Only frozen, disjoint donor outcomes can amend the geometric baseline."""
    from scenesmith.scene_expert.astra.attribution import Decision, Registration
    from scenesmith.scene_expert.astra.opportunity import (
        Panel,
        Transfer,
        freeze_decision,
    )

    v, s, r = _inputs()
    for item in v["choices"].values():
        del item["id"]
        item["action"] = "hold" if not item["travel"] else "move"
        item["id"] = digest([v["pre"], v["constraints"], item])
    v["frozen"] = digest(v["choices"])
    r = r.model_copy(
        update={
            "frozen": v["frozen"],
            "safe_ids": frozenset(c["id"] for c in v["choices"].values()),
        }
    )
    d = Registration(
        family="receiver",
        group=digest("receiver"),
        source=("example", "r", digest("raw")),
        pre=v["pre"],
        tools=digest("tools"),
        observation=digest("obs"),
        pool=v["frozen"],
        budget=digest("budget"),
        seed=9,
        render=digest("render"),
        continuation_policy=digest("policy"),
    )
    baseline = freeze_decision(d, v, s, r)
    p, other = baseline.safe_actions
    assert set(baseline.choices.model_dump().values()) == {p}
    assert (
        freeze_decision(
            d, v, s, r.model_copy(update={"independent_domains": None})
        ).choices
        is None
    )
    key = digest("purpose")
    history = Transfer(
        source=("example", "s", digest("s")),
        group=digest("outside"),
        purpose=key,
        evidence=digest("history"),
        outcomes=((p, False), (other, True)),
    )
    contrast = Transfer(
        source=("example", "t", digest("t")),
        group=digest("outside2"),
        purpose=digest("different"),
        evidence=digest("history2"),
        outcomes=((p, True), (other, False)),
    )
    panel = Panel(purpose=key, lookup=p, pairs=(history, contrast))
    screen = compare_space(v, s, r)["screen"]

    def sealed(table: Panel) -> Decision:
        return freeze_decision(
            d, v, s, r, panel=table, approved_panel=table.binding(d, screen)
        )

    out = sealed(panel)
    assert out.safe_actions == baseline.safe_actions and out.choices.m == other
    assert (
        out.choices.lookup
        == out.choices.removed
        == out.choices.shuffled
        == out.choices.p
        == p
    )
    assert out.selection != baseline.selection
    assert (
        sealed(
            panel.model_copy(
                update={
                    "pairs": (history, contrast.model_copy(update={"purpose": key}))
                }
            )
        ).choices.m
        == p
    )
    with pytest.raises(ValueError, match="unverified"):
        freeze_decision(d, v, s, r, panel=panel, approved_panel=digest("other"))
    for bad in (
        history.model_copy(update={"group": d.group}),
        history.model_copy(update={"source": d.source}),
        history.model_copy(update={"source": ("sceneeval500", "424", digest("raw"))}),
    ):
        with pytest.raises(ValueError, match="nonindependent"):
            sealed(panel.model_copy(update={"pairs": (bad,)}))
