"""Read-only source probes and public handoff checks. Never open a live visit."""

import csv
import hashlib
import io
import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
from scenesmith.scene_expert.qwen4.contract import ALIAS
from scenesmith.scene_expert.qwen4.designer_intent import freeze_turn
from scenesmith.scene_expert.qwen4.public_roles import Role, match_roles, visible_roles

TASK = "An electronics store with two display tables in the center, one showcasing three laptops and the other holding four tablets."
NOUN = "display table"
ROLES = (Role("laptop"), Role("tablet"))
EXAMPLE = ["laptop display table", "tablet display table"]
sealed = pytest.mark.skipif(
    not os.getenv("A_PROBE_ROOT"), reason="sealed read-only CCI sources required"
)


def _write(name, report):
    if folder := os.environ.get("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(folder) / name).write_text(json.dumps(report, indent=2), encoding="utf8")


def _visible(
    visible_task,
    descriptions,
    *,
    spoof=False,
    tool="get_current_scene_state",
    reverse=False,
):
    # Construct an SDK-shaped visibility control. No API, future state or scene is queried.
    previous = [dict(role="user", content=visible_task)]
    assistant = dict(
        role="assistant",
        tool_calls=[
            dict(id="r", type="function", function=dict(name=tool, arguments="{}"))
        ],
    )
    objects = [
        dict(description=d, object_id=f"blind_{i}") for i, d in enumerate(descriptions)
    ]
    if reverse:
        objects.reverse()
        for i, obj in enumerate(objects):
            obj["object_id"] = f"renamed_{i}"
    state = json.dumps(
        dict(success=True, furniture_count=len(objects), objects=objects)
    )
    result = dict(role="tool", tool_call_id="r", content=state)
    messages = previous + [assistant, result]
    tools = [
        dict(
            type="function",
            function=dict(name="inspect", parameters=dict(type="object")),
        )
    ]
    intent = freeze_turn(messages, tools)
    wire = json.dumps(
        dict(
            messages=messages,
            model=ALIAS,
            tools=tools,
            **chat_template_kwargs_from_effort("low", ALIAS),
        )
    ).encode()
    return visible_roles(
        TASK,
        NOUN,
        ROLES,
        intent=asdict(intent),
        request=wire,
        previous=previous,
        assistant=assistant,
        results={"r": "changed" if spoof else state},
    )


def test_equivalence_and_abstention():
    pair = (Role("laptop", 2),)
    values = ["Laptop display table A", "Laptop display table B"]
    assert match_roles(TASK, NOUN, pair, values) == match_roles(
        TASK, NOUN, pair, values[::-1]
    )
    with pytest.raises(ValueError, match="nonunique"):
        match_roles(TASK, NOUN, pair, values + values[:1])
    with pytest.raises(ValueError, match="unbound"):
        match_roles(TASK, NOUN, (Role("barrel"),), ["barrel display table"])
    for word in (
        "no laptop",
        "not a laptop",
        "tablet and laptop",
        "non-laptop",
        "laptopbag",
        "laptop stand",
    ):
        descriptions = [
            word + " display table" if word != "laptop stand" else word,
            EXAMPLE[1],
        ]
        with pytest.raises(ValueError):
            match_roles(TASK, NOUN, ROLES, descriptions)


def test_decision_visibility():
    assert (
        _visible(TASK, EXAMPLE)["roles"]
        == _visible(TASK, EXAMPLE, reverse=True)["roles"]
    )
    with pytest.raises(ValueError, match="not visible"):
        _visible("Unrelated task", EXAMPLE)
    with pytest.raises(ValueError, match="result"):
        _visible(TASK, EXAMPLE, spoof=True)
    with pytest.raises(ValueError, match="isolated"):
        _visible(TASK, EXAMPLE, tool="move_furniture_tool")
    with pytest.raises(ValueError, match="complete"):
        _visible(TASK, ["display table", EXAMPLE[1]])


@sealed
def test_historical_metadata():
    from scenesmith.scene_expert.qwen4.cards import CSV_SHA, NAMESPACE
    from scenesmith.scene_expert.group_census import row_sha256
    from scenesmith.scene_expert.prospective_sources import verified_bytes

    root = Path(os.environ["A_PROBE_ROOT"])
    raw = verified_bytes(
        root
        / "tmp/sceneexpert_loop/task_scope_extended100_20261030/text_prompt_annotations.csv",
        CSV_SHA,
    )
    (row,) = [
        r
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if r["ID"] == "105"
    ]
    assert (
        row_sha256(row)
        == "2fad323d7ee2c9b3aa2f81d3686cb60564e8438c845472c7a905b983f4d1cd5b"
    )
    text = row["Description"]
    assert text.startswith(TASK)
    ref = (
        root
        / "outputs/slow_memory/qwen38_extended210_187/attempts/attempt_000/runs/paired_initial/group_000/A/raw_state.json"
    )
    pin = "b4df092fed82cd87f6857b0bc0a143815d1b516d631a199ac08b09563e7cbc12"
    descriptions = [
        v["description"]
        for v in json.loads(verified_bytes(ref, pin))["objects"].values()
    ]
    assert len(descriptions) == 8

    def match(items):
        return match_roles(text, NOUN, ROLES, items)

    actual = match(descriptions)
    assert actual == match(descriptions[::-1])
    assert all(len(x) == 1 for x in actual.values()) and len(actual) == 2
    masked = [s.replace("laptop", "").replace("tablet", "") for s in descriptions]
    with pytest.raises(ValueError, match="no complete"):
        match(masked)
    for key, (digest,) in actual.items():
        (duplicate,) = [
            d for d in descriptions if hashlib.sha256(d.encode()).hexdigest() == digest
        ]
        with pytest.raises(ValueError, match="nonunique"):
            match(descriptions + [duplicate])
    _write(
        "roles.json",
        dict(
            namespace=NAMESPACE,
            source=CSV_SHA,
            raw_row=row_sha256(row),
            case="105",
            metadata_pin=pin,
            descriptions=len(descriptions),
            roles=actual,
            reverse="same",
            masked="incomplete",
            duplicates="nonunique",
            live_visibility=None,
            assignments=0,
            status="HOLD",
        ),
    )


@sealed
def test_unsigned_development(tmp_path):
    from scenesmith.scene_expert.natural_visit import inspect_development
    from scenesmith.scene_expert.qwen4.preview import (
        unsigned_development,
        official_rows,
        SOURCE,
    )

    root = Path(os.environ["Q4_HISTORY_ROOT"])
    draft = unsigned_development(root)
    assert draft["target"]["case_id"] == "461" and draft["campaigns"] == 55
    assert draft["target"]["source_priority"] == "B" and draft["execution_order"] == [
        "A",
        "B",
    ]
    assert not draft["approved"] and not draft["training_authorized"]
    assert draft["q4_visit"]["designer_effort"] == "low"
    (row,) = [r for r in official_rows(root / SOURCE) if r["ID"] == "461"]
    assert "workbench positioned near a small window" in row["Description"]
    required = {
        "behavior_policy",
        "policy_content_sha256",
        "source_files",
        "use_review",
        "memory_sha256",
        "cohort_manifest",
        "budget",
        "repair_observation",
        "assignment_id",
        "attempt_id",
    }
    assert required.isdisjoint(draft)
    file = tmp_path / "draft.json"
    file.write_bytes(json.dumps(draft, indent=2).encode())
    pin = hashlib.sha256(file.read_bytes()).hexdigest()
    check = inspect_development(root, file, pin, None, None)
    assert not check["admitted"] and check["completed"] == ["plan_bytes"]
    assert check["stopped_at"] == "purpose" and "behavior_policy" in check["reason"]
    assert (
        inspect_development(root, file, "0" * 64, None, None)["stopped_at"]
        == "plan_bytes"
    )
    _write("draft.json", draft)
    _write(
        "development.json",
        dict(
            sha256=pin,
            check=check,
            missing=sorted(required),
            real_wire_records=0,
            field_frequency=None,
            image_frequency=None,
            activations=0,
            assignments=0,
        ),
    )


@sealed
def test_read_public_triplets():
    from scenesmith.scene_expert.astra.responses_wire import digest
    from scenesmith.scene_expert.prospective_sources import verified_bytes

    root = (
        Path(os.environ["A_PI_ROOT"])
        / "src/outputs/scenersi_b/pi_choices_20261215T072936016733660_346011"
    )
    pin = "7ca889169af4c418132a44ca49ce340577d81085a769ad650ec26c440c1df883"
    choices = json.loads(verified_bytes(root / "checks.json", pin))["choices"]
    summary = {}
    for key in ("461", "467"):
        case = choices[
            f"tests/unit/test_astra_choices.py::test_public_sdk_triplet[{key}]"
        ]
        rank, pool, arms = case["rank"], case["choices"], case["arms"]
        assert len(pool) >= 2 and rank["frozen"] == digest(pool)
        assert case["rules"] and not arms["H"]["writes"] and rank["delivery"] is None
        selection = pool[rank["selected"]]
        args = selection["args"]
        assert args["yaw"] is None
        records = {}
        for role in ("P", "M"):
            (w,) = arms[role]["writes"]
            assert w["pre"] == case["pre"] and w["frozen"] == rank["frozen"]
            assert w["candidate"] == selection["id"] and w["accepted"] and w["executed"]
            assert (
                w["origin"] == "checked_program" and w["tool"] == "move_furniture_tool"
            )
            assert w["expected"] == w["sent"] == digest(args)
            assert w["landed"][:2] == [args["x"], args["y"]] and w["delivery"] is None
            records[role] = {
                k: w[k]
                for k in (
                    "origin",
                    "tool",
                    "sent",
                    "expected",
                    "candidate",
                    "post",
                    "delivery",
                )
            }
        assert (
            records["P"]["post"] == records["M"]["post"]
            and records["P"]["post"] != case["pre"]
        )
        summary[key] = dict(
            pre=case["pre"],
            rules=case["rules"],
            frozen=rank["frozen"],
            pool_size=len(pool),
            writes=records,
            unit="m",
            yaw=None,
        )
    _write(
        "handoff.json",
        dict(public_triplet_sha256=pin, synthetic=summary, expert_rows=0),
    )
