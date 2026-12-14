"""Offline counterexamples. No live evidence, grants or assignment mutations."""

import json
from pathlib import Path
import pytest

from scenesmith.scene_expert.bank_admission import retrieval_counts
from scenesmith.scene_expert.group_census import SOURCE, official_rows
from scenesmith.scene_expert.qwen4 import preview
from scenesmith.scene_expert.slow_memory.repair_index import candidates, first_pair
from scenesmith.scene_expert.slow_memory.success_trajectory import _training_permitted


def test_compound_referents():
    spec = dict(
        constraints={"p": "furniture"},
        semantics=dict(
            p=dict(
                predicate=dict(
                    subjects=dict(category="laundry_hamper"),
                    targets=dict(category="washing_machine"),
                )
            )
        ),
    )

    def item(name, **kw):
        return dict(object_type="furniture", name=name, **kw)

    def match(name, **extra):
        state = dict(objects=dict(s=item(name), t=item("washing-machine"), **extra))
        return candidates(spec, state)

    for sep in ("_", " ", "-"):
        assert first_pair([match(f"Blue laundry{sep}hamper 01")], "p") == ("s", "t")
    for bad in ("hamper", "laundry hamperette", "laundry wooden hamper"):
        assert not match(bad)["p"][0]
    assert match("hamper", u=item("other", verified_category="laundry_hamper"))["p"][
        0
    ] == ["u"]
    assert not match("hamper", u=item("laundry hamper", verified_category="basket"))[
        "p"
    ][0]
    with pytest.raises(ValueError):
        first_pair([match("laundry hamper", u=item("laundry_hamper"))], "p")


def test_preview_excludes_historical_folds_and_ambiguous_purposes():
    config = json.loads(
        Path(preview.__file__).with_name("development_preview.json").read_bytes()
    )
    rows = {
        r["ID"]: r for r in official_rows(Path(__file__).resolve().parents[2] / SOURCE)
    }
    (entry,) = config["entries"]
    cohort = dict(lineage={}, eligible_by_family={})

    def check(folds, entries):
        return preview.union(dict(config, entries=entries), rows, folds, cohort)

    result = check({}, [entry])
    assert not result["authorized"] and not result["train_assignments_added"]
    for split in ("test", "validation", "train"):
        with pytest.raises(ValueError):
            check({entry["case_id"]: {split}}, [entry])
    for mutation in (
        dict(split="train"),
        dict(training=True),
        dict(purpose=""),
        dict(parent_sha256="0" * 64),
        dict(prompt_sha256="0" * 64),
        dict(source_priority="A"),
    ):
        with pytest.raises(ValueError):
            check({}, [dict(entry, **mutation)])
    with pytest.raises(ValueError):
        check({}, [entry, entry])


def test_retrieval_identity_and_usage_veto():
    admission = dict(success=dict(m=dict(content_hash="a" * 64, split="train")))
    selected = dict(memory_type="success", memory_id="m", content_hash="a" * 64)

    def verify(**kw):
        return retrieval_counts(
            [
                dict(
                    stage="furniture",
                    memory_pack=dict(selections=[dict(selected, **kw)]),
                )
            ],
            admission,
        )

    assert verify() == ([dict(stage="furniture", selected=1)], ["train"])
    for change in (
        dict(memory_type="skill"),
        dict(memory_id="other"),
        dict(content_hash="b" * 64),
        dict(split="test"),
    ):
        with pytest.raises(ValueError):
            verify(**change)
    assert _training_permitted(dict(training_authorized=True))
    for veto in (
        dict(purpose="fast_only"),
        dict(teacher_authorized=False),
        dict(training_eligible=False),
        dict(training_authorized=False),
    ):
        assert not _training_permitted(dict(training_authorized=True), veto)
