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


def test_daily_uses_full_assignments_and_does_not_copy_missing_arms() -> None:
    """Bookkeeping checks. Digest sentinels never authorize a decision."""
    assert daily({}, {})["vs_p"]["bounds"] is None
    with pytest.raises(ValueError, match="roster"):
        daily({"1": "same", "2": "same"}, {})
    roster = {str(i): str(i) for i in range(5)}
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

    def pair(i: int, control: Delivery, other: Delivery) -> Observation:
        return Observation(
            family=str(i), visible=True, safe_count=2, p=control, m=other
        )

    rows = {
        "0": pair(0, p, m),
        "1": pair(1, m, p),
        "2": pair(2, m, m),
        "3": pair(3, p, m.model_copy(update={"review": None})),
    }
    summary = daily(roster, rows)
    assert summary["changed"] == 3 and summary["vs_lookup"]["u"] == 5
    assert summary["vs_p"] == {
        "w": 1,
        "t": 0,
        "l": 1,
        "u": 3,
        "judged": 2,
        "bounds": [-0.6, 0.6],
    }
    rows["1"] = pair(1, m, p.model_copy(update={"protocol": "0" * 64}))
    rows["2"] = pair(2, p, m.model_copy(update={"protected": False}))
    report = daily(roster, rows)
    assert report["m_damage"] == 1 and report["vs_p"]["t"] == 1
    assert report["vs_p"]["bounds"] == [-0.4, 0.8]
