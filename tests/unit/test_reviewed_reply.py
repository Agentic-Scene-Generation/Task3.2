"""No network, live grant, production bank, training or generated research record."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from scenesmith.scene_expert.slow_memory import (
    reviewed_reply as rr,
    receiver_replay as rx,
)
from scenesmith.scene_expert.slow_memory.repair_event import first_exposures
from scenesmith.scene_expert.slow_memory.repair_edits import _digest
from scenesmith.scene_expert.memory.store import FastMemoryStore
from scenesmith.scene_expert.memory.contracts import selection_from_record
from tests.unit import test_repair_boundaries as controls


def _row():
    h = "a" * 64
    origin = rr.Origin(
        source="natural",
        namespace="example",
        case_id="source",
        family="family",
        split="train",
        raw_row_sha256=h,
        prompt_sha256=h,
        parent_sha256=h,
        assignment_id="assign",
        attempt_id="attempt",
        policy_sha256=h,
        base_sha256=h,
        processor_sha256=h,
        bank_sha256=h,
        terminal_sha256=h,
    )
    action = rr.Action(
        decision_id="d",
        request_id="r",
        request_sha256=h,
        response_sha256=h,
        prefix_sha256=h,
        tools_sha256=h,
        images_sha256=h,
        returns_sha256=h,
        replay_sha256=h,
        before_sha256=h,
        after_sha256=h,
    )
    return rr.ReviewedReply(
        origin=origin,
        action=action,
        run="fake",
        event_id=h,
        constraint_id="c",
        pair=("private_subject", "private_door"),
        relation="near",
        anchor_kind="opening",
        anchor_type="door",
        approach="closer",
        protections=(
            "door_clearance",
            "inside_room",
            "navigable_access",
            "no_new_collision",
        ),
        credit_sha256=h,
        review_sha256=h,
        review_version="v",
        signed_by=("one", "two"),
        idempotency_key=h,
        fast="success",
        slow_candidate=True,
        reason="retained_tool_change",
    )


def _receiver():
    return dict(
        purpose="receiver_replay",
        split="train",
        namespace="example",
        case_id="other",
        family="another",
        raw_row_sha256="b" * 64,
        prompt_sha256="c" * 64,
        aliases=[],
        related_families=[],
        geometry_source="fresh_text",
        parent_sha256=None,
        generated_geometry_sha256="d" * 64,
        protected_geometry_sha256=[],
    )


def test_real_control_is_never_a_source(tmp_path, monkeypatch):
    run, pin, d = controls.fixture(tmp_path / "run", monkeypatch, "model")
    with pytest.raises(ValueError, match="natural"):
        rr.recover_reviewed_reply(tmp_path, run, pin, d, "r", {})
    with pytest.raises(ValueError):
        rr.recover_reviewed_reply(tmp_path, run, "f" * 64, d, "r", {})
    with pytest.raises(ValueError):
        rr.approved_reply(tmp_path, dict(path="invalid", sha256="bogus"), "slow")


def test_candidate_is_not_a_grant():
    row = _row()
    assert not row.training_authorized and not row.bank_write
    with pytest.raises(ValidationError):
        row.training_authorized = True
    with pytest.raises(ValidationError):
        rr.ReviewedReply(**row.model_dump(), score=1)
    for outcome in (
        "already_good",
        "controller_only",
        "protection_failed",
        "not_retained",
        "unresolved_group",
    ):
        assert rr.eligibility({"c": dict(status=outcome)}, "c", "success", [], True)[
            :2
        ] == ("diagnostic", False)
    data = dict(
        status="no_tool_gain",
        values={"before": 0, "runner": 0, "final": 0},
        protection_failures=[],
    )
    assert rr.eligibility({"c": data}, "c", "failure", ["returned/goal"], False)[
        :2
    ] == ("failure", False)
    assert rr.eligibility({"c": data}, "c", "unknown", [], False)[0] == "diagnostic"
    data.update(
        status="retained_tool_change", values={"before": 0, "runner": 1, "final": 1}
    )
    assert rr.eligibility({"c": data}, "c", "success", [], True)[:2] == (
        "success",
        True,
    )
    assert rr.eligibility({"c": data}, "c", "success", [], False)[0] == "diagnostic"


def test_rebind_only_distinct_roles():
    row = _row()
    target = _receiver()
    rx.isolate(row, target)
    for bad in (
        dict(namespace="different"),
        dict(case_id="source"),
        dict(family="family"),
        dict(generated_geometry_sha256="a" * 64),
        dict(related_families=["family"]),
        dict(protected_geometry_sha256=["d" * 64]),
        dict(split="validation"),
        dict(aliases=["a" * 64]),
        dict(generated_geometry_sha256=None),
    ):
        with pytest.raises(ValueError):
            rx.isolate(row, dict(target, **bad))
    rule = dict(
        stage="furniture",
        strength="hard",
        source="explicit_prompt",
        relation="near",
        groups=[],
        subjects=dict(category="bench", count=1),
        targets=dict(category="door", count=1),
    )

    def bind(visible, predicate=rule):
        return rx.rebind(
            row,
            predicate,
            [dict(primary=[visible, ["door_new"]])],
            {"move_furniture_tool"},
            set(row.protections),
        )

    assert bind(["bench_new"]) == ("bench_new", "door_new")
    for invalid in [[], ["s", "t"]]:
        with pytest.raises(ValueError):
            bind(invalid)
    with pytest.raises(ValueError):
        bind(["bench"], dict(rule, targets=dict(category="table", count=1)))


def test_offline_records_roundtrip_without_source_pose(tmp_path):
    row = _row()
    for outcome in ("failure", "success"):
        sample = row.model_copy(
            update=dict(fast=outcome, slow_candidate=outcome == "success")
        )
        record = rx._record(sample)
        bank = tmp_path / outcome
        store = FastMemoryStore(str(bank))
        if outcome == "failure":
            assert not record.repair_verified
            assert store.add_failure_case(record)
        else:
            assert store.add_success_case(record)
        for _ in range(2):
            fresh = FastMemoryStore(str(bank), read_only=True)
            (saved,) = fresh.active_success_cases + fresh.active_failure_cases
            assert saved == record.model_copy(update=dict(bank_version=1))
            selected = selection_from_record(saved, rank=1, memory_dir=bank)
            assert selected.memory_id == row.idempotency_key
            hint = saved.to_hint_text()
            assert all(
                s not in hint for s in (*row.pair, row.origin.case_id, "x=", "y=")
            )
    with pytest.raises(ValueError):
        rx._record(row.model_copy(update=dict(fast="diagnostic")))


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_receiver_source_dispatch_and_certification(tmp_path, monkeypatch, outcome):
    """Replace only the approved source at an offline temporary-store boundary."""
    import hashlib
    import json
    from scenesmith.scene_expert.replay_provenance import SOURCE_SCHEMA
    from scenesmith.scene_expert.memory.contracts import record_content_hash

    def pin(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return dict(path=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def prompt_hash(text):
        return hashlib.sha256(text.encode()).hexdigest()

    target = dict(_receiver(), prompt_sha256=prompt_hash("target"))
    candidate = _row()
    origin = candidate.origin.model_copy(
        update=dict(prompt_sha256=prompt_hash("source"))
    )
    candidate = candidate.model_copy(
        update=dict(origin=origin, fast=outcome, slow_candidate=outcome == "success")
    )
    monkeypatch.setattr(rx, "approved_reply", lambda *a: candidate)
    record = rx._record(candidate).model_copy(update=dict(bank_version=1))
    raw = pin("fixture", {})
    roster = pin(
        "roster",
        dict(
            task_source=dict(namespace="example", original_csv=raw),
            tasks=[
                dict(
                    dataset_task_id="source",
                    task_family="family",
                    split="train",
                    raw_row_sha256=origin.raw_row_sha256,
                    prompt="source",
                ),
                dict(
                    dataset_task_id="other",
                    task_family="another",
                    split="train",
                    raw_row_sha256=target["raw_row_sha256"],
                    prompt="target",
                ),
            ],
        ),
    )
    identity = dict(
        namespace="example",
        family=origin.family,
        raw_row_sha256=origin.raw_row_sha256,
        task_id=record.source_task_id,
        run_id=origin.attempt_id,
    )
    auth = pin(
        "auth",
        dict(
            schema_version=SOURCE_SCHEMA,
            reviewer="test",
            sources=[
                dict(
                    identity,
                    source_type="reviewed_reply",
                    case_id="source",
                    split="train",
                    reply_use={},
                    receiver_sha256=_digest(target),
                    annotation_csv=raw,
                )
            ],
            records=[
                dict(
                    key=[outcome, candidate.idempotency_key],
                    sources=[identity],
                    content_hash=record_content_hash(record),
                )
            ],
        ),
    )
    plan = pin(
        "plan",
        dict(
            schema="sceneexpert.receiver_replay.v1",
            publish=True,
            reviewer="fixture",
            target=target,
            roster=roster,
            authorization=auth,
        ),
    )
    path = rx.publish_reviewed_bank(tmp_path, plan)
    assert path == rx.publish_reviewed_bank(tmp_path, plan)
    f = path / (
        "failure_cases.jsonl" if outcome == "failure" else "success_cases.jsonl"
    )
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        rx.publish_reviewed_bank(tmp_path, plan)


def test_staging_is_idempotent(tmp_path):
    built = []

    def build(path):
        path.mkdir()
        built.append(path)
        (path / "payload").write_bytes(b"test")

    def verify(path):
        assert (path / "payload").read_bytes() == b"test"

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(
            pool.map(lambda _: rx._publish(tmp_path, "test", build, verify), range(2))
        )
    assert paths[0] == paths[1] and len(built) == 1
    with pytest.raises(FileNotFoundError):
        rx._publish(tmp_path, "bad", lambda path: path.mkdir(), verify)
    assert not (tmp_path / "bad").exists()


def test_missing_or_duplicate_export_does_not_add_supervision(tmp_path, monkeypatch):
    from scenesmith.scene_expert.slow_memory import reply_export as ex
    import hashlib
    import json

    def pin(name, obj):
        p = tmp_path / name
        p.write_text(json.dumps(obj))
        return dict(path=name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())

    reserved = pin(
        "reserved", dict(families=["heldout"], geometry=[], prompts=[], rows=[])
    )
    plan = pin(
        "scope",
        dict(
            schema="sceneexpert.reply_export_scope.v1",
            reviewer="fixture",
            approved=True,
            purpose="slow",
            base_sha256="a",
            processor_sha256="b",
            policy_sha256="c",
            bank_sha256="d",
            uses=[{}, {}],
            reserved=reserved,
        ),
    )
    empty = ex.export_reviewed_replies(tmp_path, plan)
    assert (
        not empty["replies"]
        and len(empty["outcomes"]) == 2
        and not empty["training_authorized"]
    )
    monkeypatch.setattr(
        ex,
        "_collect",
        lambda *args: dict(
            family="train",
            parent_sha256="p",
            assignment_id="a",
            event_id="e",
            review_key="r",
            behavior=tuple("abcd"),
            call={"tools": []},
        ),
    )
    checked = ex.export_reviewed_replies(tmp_path, plan)
    assert len(checked["replies"]) == checked["parents"] == checked["families"] == 1
    assert (
        checked["outcomes"][1]["accepted"] is False
        and not checked["training_authorized"]
    )


def test_first_delivery_is_not_history():
    item = dict(memory_type="success", memory_id="i", content_hash="h", text="hint")

    def receipt(i, new, copies):
        return dict(
            event="request_design_change" if i else "request_initial_design",
            served=True,
            request_id=str(i),
            items=[
                dict(
                    item, text_sha256=_digest("hint"), copies=copies, current_copies=new
                )
            ],
        )

    def first(*rows):
        return first_exposures(list(rows), [item], [("success", "i", "h")])[0]

    initial = receipt(0, 1, 1)
    history = receipt(1, 0, 1)
    assert first(initial, history)["first"]["request_id"] == "0"
    assert first(initial, history)["later"] == ["1"]
    assert first(receipt(0, 0, 0), receipt(1, 1, 1))["first"]["request_id"] == "1"
    for bad in (
        receipt(0, 1, 2),
        receipt(0, None, 1),
        dict(initial, items=[]),
        history,
    ):
        assert first(bad, receipt(1, 1, 1))["status"] == "unknown"


def test_neutral_branch_request_identity():
    frozen = {
        k: {"pin": 1}
        for k in ("state", "objects", "assets", "geometry", "rng", "budget", "versions")
    }
    frozen.update(
        tools=["move"],
        prior_exposure="none",
        history_complete=True,
        request=dict(messages=[dict(role="user", content="Observe")], tools=["move"]),
    )
    pin = _digest(frozen)
    tokens = lambda x: len(x["messages"][0]["content"])
    branches = rx.neutral_branches(frozen, pin, "hint", "text", tokens)
    assert branches["empty"] == branches["public_program"] == frozen["request"]
    assert branches["experience"]["messages"][0]["content"].endswith("hint")
    branches["experience"]["tools"].append("changed")
    assert _digest(frozen) == pin and branches["empty"]["tools"] == ["move"]
    with pytest.raises(ValueError):
        rx.neutral_branches(frozen, pin, "hint", "different length", tokens)
    frozen["request"]["messages"].insert(0, dict(role="user", content="hint"))
    for sha in (pin, _digest(frozen)):
        with pytest.raises(ValueError):
            rx.neutral_branches(frozen, sha, "hint", "text", tokens)
