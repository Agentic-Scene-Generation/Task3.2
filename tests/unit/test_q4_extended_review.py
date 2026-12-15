"""Historical names are never production assignments."""

import json
import os
from pathlib import Path

import pytest

from scenesmith.scene_expert.qwen4 import extended_review as aux
from tests.unit.test_q4_protection import history as archive  # noqa: F401
from tests.unit.test_q4_use import save


def test_auxiliary_provenance(archive):  # noqa: F811
    csv_path = Path(
        "tmp/sceneexpert_loop/task_scope_extended100_20261030/text_prompt_annotations.csv"
    )
    if not csv_path.exists() and not os.getenv("Q4_HISTORY_ROOT"):
        pytest.skip("requires frozen annotations")
    report = aux.review(archive, csv_path)
    assert report["campaigns"] == 55
    rows = report["candidates"]
    assert [
        (t["dataset_task_id"], t["family_ids"], t["registrations"]) for t in rows
    ] == [
        ("108", ["108", "117", "126"], 26),
        ("105", ["105"], 26),
        ("146", ["146", "162", "163"], 26),
    ]
    assert not report["assignments"] and all(t["status"] == "HOLD" for t in rows)
    tasks = json.loads((archive / rows[0]["campaign_paths"][0]).read_bytes())["tasks"]
    record = next(t for t in tasks if str(t["dataset_task_id"]) == "108")
    for changes in (
        dict(dataset_namespace="sceneeval500"),
        dict(original_SceneEvalID="108"),
        dict(raw_row_sha256="0" * 64),
        dict(split="validation"),
        dict(task_family="other"),
        dict(prompt="shortened"),
    ):
        with pytest.raises(ValueError, match="auxiliary"):
            aux._match(
                dict(record, **changes),
                rows[0]["original_annotation_fields"],
                rows[0]["family"],
            )
    save("auxiliary.json", report)
