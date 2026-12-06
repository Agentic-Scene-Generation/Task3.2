"""Geometric fixtures exercise the shadow protocol without allocating research cases."""

import math

import pytest

from scenesmith.scene_expert.group_transfer_shadow import (
    encode_move,
    project_move,
    screen_target,
)


def polar(theta, radius=1.0):
    return (
        radius * math.cos(math.radians(theta)),
        radius * math.sin(math.radians(theta)),
    )


ORIGIN = (0.0, 0.0)
BEFORE = {"a": polar(0), "b": polar(40), "c": polar(95)}
AFTER = dict(BEFORE, b=polar(248, 1.25))
TARGET = {"family": "target", "raw_row_sha256": "target row", "split": "development"}


def test_relative_move_and_distinct_operation():
    op = encode_move(ORIGIN, BEFORE, AFTER, "b")
    assert op["radius_ratio"] == pytest.approx(1.25)
    assert op["arc_fraction"] == pytest.approx((248 - 95) / 265)
    assert project_move(op, ORIGIN, BEFORE)["xy"] == pytest.approx(AFTER["b"])

    def transform(point):
        x, y = point
        return 10 - 4 * y, 5 + 4 * x

    target = {str(n): transform(BEFORE[k]) for n, k in enumerate("abc")}
    result = project_move(op, transform(ORIGIN), target)
    assert result["member"] == "1" and result["xy"] == pytest.approx(
        transform(AFTER["b"])
    )
    other = encode_move(ORIGIN, BEFORE, dict(AFTER, b=polar(230)), "b")
    assert project_move(other, ORIGIN, BEFORE)["xy"] != pytest.approx(AFTER["b"])
    assert (
        project_move(op, ORIGIN, dict(BEFORE, d=polar(70)))["reason"]
        == "geometric_candidate"
    )


@pytest.mark.parametrize(
    "after", [BEFORE, dict(AFTER, c=polar(105)), dict(AFTER, b=ORIGIN)]
)
def test_abstain_on_unsupported_source(after):
    assert encode_move(ORIGIN, BEFORE, after, "b") is None


def test_target_has_its_own_veto():
    op = {
        "operation": encode_move(ORIGIN, BEFORE, AFTER, "b"),
        "source_family": "source",
        "source_row": "source row",
    }

    def screen(task=TARGET, guard=None):
        return screen_target(
            op,
            task,
            "stool",
            ORIGIN,
            BEFORE,
            required_checks=["clearance", "use"],
            evaluate_target=guard,
        )

    assert screen()["reason"] == "missing_target_protection"
    assert (
        screen(dict(TARGET, family="source"))["reason"] == "ineligible_source_or_target"
    )
    assert screen(dict(TARGET, split="test"))["reason"] == "ineligible_source_or_target"

    def check(anchor, poses):
        assert poses["b"] == pytest.approx(AFTER["b"])
        return {"use": "pass", "clearance": "pass"}

    assert screen(guard=check)["reason"] == "shadow_pass"
    for veto in (
        {"use": "pass"},
        {"use": "pass", "clearance": "unknown"},
        {"use": "fail", "clearance": "pass"},
    ):
        assert screen(guard=lambda *_, labels=veto: labels)["reason"] == "target_veto"
    assert (
        project_move(op["operation"], ORIGIN, AFTER)["reason"]
        == "unbound_or_no_angular_failure"
    )


@pytest.mark.parametrize(
    "invalid",
    [{"radius_ratio": float("nan")}, {"arc_fraction": -0.1}, {"neighbor_turns": [0.2]}],
)
def test_corrupt_diagnostic_operation_abstains(invalid):
    op = encode_move(ORIGIN, BEFORE, AFTER, "b")
    assert (
        project_move({**op, **invalid}, ORIGIN, BEFORE)["reason"] == "invalid_operation"
    )
