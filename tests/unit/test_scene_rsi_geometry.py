"""Regression cases at the native relation evaluator, including unbound inputs."""

import math

import pytest

from scenesmith.scenebenchmark_critic.intent_schema import INTENT_CONTRACT_SCHEMA_VERSION
from scenesmith.scenebenchmark_critic.metrics.functional_dependency.extensions.intent_contract import (
    evaluate_intent_contract_extensions,
)


def ring_row(points, *, duplicate=False, extra_table=False):
    def obj(key, role, xy):
        return dict(id=key, name=role, category=role, category_norm=role,
                    bbox_world={"center": [*xy, 0.2], "size": [0.2, 0.2, 0.4]})

    rule = dict(constraint_id="dining_ring", relation="surround", stage="furniture",
                strength="hard", source="explicit_prompt", evidence_span="six chairs surround a table",
                subjects=dict(category="chair", count=6, quantifier="exactly"),
                targets=dict(category="table", count=1, quantifier="exactly"))
    objects = [obj("table_0", "table", (0, 0))]
    objects.extend(obj(f"chair_{i}", "chair", xy) for i, xy in enumerate(points))
    if duplicate:
        objects[-1]["id"] = objects[-2]["id"]
    if extra_table:
        objects.append(obj("table_1", "table", (2, 2)))
    rows = evaluate_intent_contract_extensions(dict(
        stage="furniture", scene_geometry={"objects": objects},
        intent_contract=dict(schema_version=INTENT_CONTRACT_SCHEMA_VERSION,
                             prompt=rule["evidence_span"], constraints=[rule])))
    return next(row for row in rows if row["relation_type"] == "surround")


RING = [(math.cos(i * math.pi / 3 + 0.7), math.sin(i * math.pi / 3 + 0.7)) for i in range(6)]


@pytest.mark.parametrize("points,expected", [(RING, "pass"), (RING[::-1], "pass"),
                                            ([(i + 1, 0) for i in range(6)], "fail")])
def test_complete_winding(points, expected):
    row = ring_row(points)
    assert row["label"] == expected
    assert sum(row["diagnostics"]["angular_gaps_deg"]) == pytest.approx(360)


@pytest.mark.parametrize("points,opts", [
    (RING[:-1], {}), (RING[:-1] + [(0, 0)], {}), (RING[:-1] + [(math.nan, 1)], {}),
    (RING, {"duplicate": True}), (RING, {"extra_table": True}),
])
def test_ambiguous_group_has_no_certificate(points, opts):
    assert ring_row(points, **opts)["label"] == "unknown"
