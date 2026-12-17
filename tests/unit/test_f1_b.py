"""SR-20261217-F1. Only invented, in-memory observations and temporary stores."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import ValidationError

from scenesmith.scene_expert.astra import initial_v2 as b
from scenesmith.scene_expert.memory.experience_v2 import (
    VERSION,
    Record,
    WitnessPlan,
    compare,
    parse_visible,
    visible,
)


def h(value: bytes | str) -> str:
    return hashlib.sha256(
        value.encode() if isinstance(value, str) else value
    ).hexdigest()


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("joint", "451627dc35dcb95f503b4634f5bbcb0bba474e94f542d71147c4aff6105e78e4"),
        ("access", "423ea75aaf2131f3fdf73512678a52d79bd59e42697afe8aa0b197a042da6948"),
    ],
)
def test_public_bytes(kind: str, expected: str) -> None:
    data = visible(kind)
    assert type(data) is bytes and h(data) == expected and parse_visible(data) == kind
    for bad in (
        data + b"\n",
        b"\xef\xbb\xbf" + data,
        b'{"reobserve":true,' + data[1:],
        data.replace(b"true", b"NaN"),
        json.dumps(json.loads(data), sort_keys=True, separators=(",", ":")).encode(),
    ):
        with pytest.raises(ValueError):
            parse_visible(bad)


def test_public_sets() -> None:
    a = frozenset({"a"})
    ab = a | {"b"}
    assert compare(a, a) == "equal"
    assert compare(ab, a) == "superset"
    assert compare(a, ab) == "subset"
    assert compare(ab, frozenset({"a", "c", "d"})) == "incomparable"
    assert compare(a, frozenset()) == "superset"
    for missing in (None, {"a"}, frozenset({1}), frozenset({""})):
        with pytest.raises(ValueError):
            compare(a, missing)
    with pytest.raises(ValueError):
        visible("Z")


def test_public_witnesses() -> None:
    ids = [h(str(x)) for x in range(6)]
    fields = {
        "generator_sha": h("generator"),
        "tolerance_sha": h("metric"),
        "obligation_sha": h("next"),
    }
    plan = WitnessPlan.from_verified(ids + ids[:2], **fields)
    assert plan.generated == 8 and plan.unique == 6 and plan.truncated == 2
    assert plan.members == tuple(sorted(ids)[:4])
    assert plan == WitnessPlan.from_verified(list(reversed(ids + ids[:2])), **fields)
    assert WitnessPlan.from_verified([], **fields).members == ()
    for bad in (
        {"authorized": True},
        {"generated": "8"},
        {"unique": 3},
        {"members": tuple(ids[:2])},
    ):
        with pytest.raises(ValidationError):
            WitnessPlan.model_validate({**plan.model_dump(), **bad})


def test_public_version_and_record_strictness() -> None:
    assert VERSION == "scenersi.f1.v2"
    plan = WitnessPlan.from_verified(
        [h("a")], generator_sha=h("g"), tolerance_sha=h("t"), obligation_sha=h("o")
    )
    raw = plan.encode()
    assert WitnessPlan.decode(raw) == plan
    for bad in (
        raw + b"\n",
        b'{"unique":1,' + raw[1:],
        raw.replace(b'"generated":1', b'"generated":true'),
        raw.replace(b'"generated":1', b'"generated":NaN'),
        json.dumps(
            dict(reversed(list(json.loads(raw).items()))), separators=(",", ":")
        ).encode(),
    ):
        with pytest.raises(ValueError):
            WitnessPlan.decode(bad)
    with pytest.raises(ValidationError):
        WitnessPlan.from_verified(
            [h("a")] * 5 + ["wrong"],
            generator_sha=h("g"),
            tolerance_sha=h("t"),
            obligation_sha=h("o"),
        )


R = TypeVar("R", bound=Record)


def change(record: R, **overrides: object) -> R:
    """Revalidate mutations, including falsy values, before writing evidence bytes."""
    return type(record).model_validate(
        {**record.model_dump(by_alias=True), **overrides}
    )


def observe() -> b.Observation:
    """Two different asset identifiers deliberately share a name."""
    a = b.Asset(
        asset_id="chair",
        name_sha=h("seat"),
        available=True,
        legal_poses=((2.0, 1.0, 90.0), (3.0, 1.0, 90.0), (4.0, 2.0, 45.0)),
    )
    return b.Observation(
        schema=VERSION,
        role="furniture.designer",
        stage="furniture",
        phase="request_initial_design",
        decision=0,
        observed_version=7,
        scene_version=7,
        prompt_sha=h("synthetic brief"),
        tools_sha=h("ADD ABI"),
        template_sha=h("template"),
        history_sha=h("empty"),
        policy_sha=h("fixed"),
        images=(h("top"), h("side")),
        budget_sha=h("budget"),
        assets=(a, change(a, asset_id="twin", legal_poses=())),
        instances=(
            b.Instance(
                instance_id="desk",
                asset_id="desk",
                pose=(2.0, 4.0, 0.0),
                duty_sha=h("desk"),
            ),
        ),
        candidates=("chair", "twin"),
        duty_sha=h("seat"),
        prior_adds_for_duty=0,
        kind="joint",
        object_obligation_sha=h("reserve"),
        route_obligation_sha=h("path"),
        plan=WitnessPlan.from_verified(
            [h("a"), h("b"), h("c")],
            generator_sha=h("generator"),
            tolerance_sha=h("tol"),
            obligation_sha=h("reserve"),
        ),
    )


def window(
    seed: str = "room", parent: str = b.EMPTY, obs: b.Observation | None = None
) -> b.Window:
    """An all-new observation, one read and one ADD, without any provider calls."""
    obs = obs or observe()
    frames = (obs.encode(),)
    pre = b.lock_first(frames)
    assert pre is not None
    pin = h(pre.encode())
    steps = []
    for i, name in enumerate(["observe", b.ADD]):
        asset = "chair" if i else None
        call = b.Call(
            call_id=f"call{i}",
            name=name,
            asset_id=asset,
            pose=obs.assets[0].legal_poses[0] if i else None,
        )
        receipt = b.Receipt(
            call_id=call.call_id,
            call_sha=h(call.encode()),
            pre_sha=pin,
            index=i,
            before=7,
            after=7 + i,
            success=True,
            instance_id="seat1" if i else None,
            asset_id=asset,
        )
        steps.append(
            b.Step(
                proposal=call.encode(),
                dispatch=call.encode(),
                receipt=receipt.encode(),
                actor="model",
            )
        )
    target = b.Instance(
        instance_id="seat1",
        asset_id="chair",
        duty_sha=obs.duty_sha,
        pose=obs.assets[0].legal_poses[0],
    )
    frame = b.Frame(
        phase="immediate",
        receipt_sha=h(steps[-1].receipt),
        scene_version=8,
        instances=(*obs.instances, target),
        relation=True,
        retained_without_override=True,
        guards=b.Guards(
            collision_free=True,
            supported=True,
            access=True,
            counts=True,
            constraints=True,
        ),
    )
    return b.Window(
        schema=VERSION,
        source=b.Source(
            domain="synthetic",
            namespace="f1_test",
            purpose="D",
            family_sha=h(seed),
            component_sha=h(seed + "component"),
            parent_house_sha=h(seed + "parent"),
            shell_sha=h(seed + "shell"),
        ),
        parent_sha=parent,
        observations=frames,
        pre_sha=pin,
        proposed_ids=("call0", "call1"),
        steps=tuple(steps),
        interrupted=False,
        immediate=frame.encode(),
        delivery=change(frame, phase="delivery", scene_version=12).encode(),
        alternative=None,
    )


def alternative(w: b.Window) -> b.Alternative:
    obs = b.Observation.decode(w.observations[0])
    return b.Alternative(
        pre_sha=w.pre_sha,
        witnesses_sha=h(obs.plan.encode()),
        actual_sha=h(w.steps[-1].proposal),
        immediate_sha=h(w.immediate),
        asset_id="chair",
        alternate_pose=obs.assets[0].legal_poses[1],
        actual=(h("a"), h("b")),
        alternate=(h("a"),),
        legal_now=True,
    )


def review(w: b.Window) -> b.Review:
    event = b.extract(w.encode()).event
    assert event
    readers = tuple(
        b.Reading(
            reviewer_sha=h(name),
            immediate_sha=event.immediate_sha,
            delivery_sha=event.delivery_sha,
            verdict="retain",
        )
        for name in ("one", "two")
    )
    return b.Review(
        schema=VERSION,
        domain="synthetic",
        event_sha=h(event.encode()),
        parent_sha=w.parent_sha,
        face_sha=h(visible(event.pre.kind)),
        issued_ns=1,
        expires_ns=2**63 - 1,
        readings=readers,
    )


def put(bank: b.SyntheticBank, w: b.Window) -> tuple[str, str]:
    raw = review(w).encode()
    return bank.append(w.encode(), raw, approved_review_sha=h(raw))


def test_f01_first_placement(tmp_path: Path) -> None:
    w = window()
    bank = b.SyntheticBank(tmp_path)
    result = b.extract(w.encode())
    assert result.status == "first_placement" and result.event.prevention_sha is None
    assert result.event.batch_index == 1 and result.event.instance_id == "seat1"
    status, version = put(bank, w)
    assert status == "STORED" and version != b.EMPTY
    assert put(bank, w) == ("DUPLICATE", version)
    (card,) = b.SyntheticBank(tmp_path).load(version)
    assert card.credit == "first_placement" and card.prevention_sha is None
    assert card.visible_sha == h(visible("joint"))
    assert bank.load(b.EMPTY) == ()


def test_f02_prevention_not_a_second_success(tmp_path: Path) -> None:
    w = window()
    alt = alternative(w)
    with_proof = change(w, alternative=alt.encode())
    bank = b.SyntheticBank(tmp_path)
    status, version = put(bank, with_proof)
    assert status == "STORED"
    (card,) = bank.load(version)
    assert card.credit == "first_placement" and card.prevention_sha == h(alt.encode())
    assert put(bank, w) == ("DUPLICATE", version)
    assert len(bank.load(version)) == 1


def test_f03_missing_delivery(tmp_path: Path) -> None:
    w = change(window(), delivery=None)
    assert b.extract(w.encode()) == ("UNKNOWN", "missing_frame", None)
    assert b.SyntheticBank(tmp_path).append(
        w.encode(), b"", approved_review_sha=h(b"")
    ) == ("UNKNOWN", b.EMPTY)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "case",
    [
        "no_observation",
        "same_name",
        "extra_write",
        "keep",
        "move",
        "human",
        "controller",
        "replay",
        "interrupted",
        "duplicate_call",
        "swapped",
        "missing",
        "late_receipt",
        "receipt_id",
        "slot_index",
        "intervening",
        "receipt_hash",
        "no_dispatch",
        "modified_action",
        "rollback",
        "other_instance",
        "changed_pose",
        "no_guards",
        "failed_guard",
        "missing_delivery",
        "wrong_phase",
        "duplicate_instance",
        "reused_instance",
        "failed_add",
        "role_fulfilled",
        "prior_add",
        "wrong_tool",
        "version",
        "image_order",
        "no_post",
        "post_too_late",
        "other_duty",
        "overwritten",
        "no_binding",
        "missing_relation",
        "false_relation",
        "read_failed",
        "bad_pre",
        "missing_write",
        "unseen_asset",
        "duplicate_registry",
        "stale_observation",
    ],
)
def test_window_rejection(case: str, tmp_path: Path) -> None:
    w = window()
    original = review(w).encode()
    obs = observe()
    read, write = w.steps
    action = b.Call.decode(write.proposal)
    receipt = b.Receipt.decode(write.receipt)
    immediate = b.Frame.decode(w.immediate)
    final = b.Frame.decode(w.delivery)
    obj = final.instances[-1]
    read_receipt = b.Receipt.decode(read.receipt)
    if case in (
        "wrong_tool",
        "version",
        "image_order",
        "role_fulfilled",
        "prior_add",
        "no_binding",
        "unseen_asset",
        "duplicate_registry",
        "stale_observation",
    ):
        fields = {
            "wrong_tool": {"tools_sha": h("new schema")},
            "version": {"scene_version": 8, "observed_version": 8},
            "image_order": {"images": tuple(reversed(obs.images))},
            "role_fulfilled": {"instances": (obj,)},
            "prior_add": {"prior_adds_for_duty": 1},
            "no_binding": {"object_obligation_sha": None, "route_obligation_sha": None},
            "unseen_asset": {"candidates": ("missing",)},
            "duplicate_registry": {"assets": obs.assets * 2},
            "stale_observation": {"observed_version": 6},
        }[case]
        w = change(w, observations=(change(obs, **fields).encode(),))
    elif case == "no_observation":
        w = change(w, observations=())
    elif case == "extra_write":
        new_call = change(action, call_id="call0").encode()
        w = change(w, steps=(change(read, proposal=new_call, dispatch=new_call), write))
    elif case in ("human", "controller", "replay"):
        w = change(w, steps=(read, change(write, actor=case)))
    elif case in ("move", "keep"):
        name = "keep" if case == "keep" else "move_furniture_tool"
        new_call = change(action, name=name).encode()
        w = change(w, steps=(read, change(write, proposal=new_call, dispatch=new_call)))
    elif case == "interrupted":
        w = change(w, interrupted=True)
    elif case == "duplicate_call":
        w = change(w, proposed_ids=("call1", "call1"))
    elif case == "swapped":
        w = change(w, steps=(write, read))
    elif case == "missing":
        w = change(w, steps=(write,))
    elif case == "missing_write":
        w = change(w, steps=(read,))
    elif case == "late_receipt":
        w = change(w, steps=(read, change(write, receipt=None)))
    elif case == "no_dispatch":
        w = change(w, steps=(read, change(write, dispatch=None)))
    elif case == "modified_action":
        w = change(
            w,
            steps=(
                read,
                change(write, dispatch=change(action, asset_id="twin").encode()),
            ),
        )
    elif case in ("read_failed", "intervening"):
        bad = change(
            read_receipt,
            **({"after": 8} if case == "intervening" else {"success": False}),
        )
        w = change(w, steps=(change(read, receipt=bad.encode()), write))
    elif case in (
        "same_name",
        "receipt_id",
        "slot_index",
        "receipt_hash",
        "failed_add",
        "reused_instance",
        "bad_pre",
    ):
        fields = {
            "same_name": {"asset_id": "twin"},
            "receipt_id": {"call_id": "call0"},
            "slot_index": {"index": 2},
            "receipt_hash": {"call_sha": h("other")},
            "failed_add": {"success": False},
            "reused_instance": {"instance_id": "desk"},
            "bad_pre": {"pre_sha": h("foreign")},
        }[case]
        bad = change(receipt, **fields).encode()
        w = change(
            w,
            steps=(read, change(write, receipt=bad)),
            immediate=change(immediate, receipt_sha=h(bad)).encode(),
            delivery=change(final, receipt_sha=h(bad)).encode(),
        )
    elif case == "missing_delivery":
        w = change(w, delivery=None)
    elif case == "no_post":
        w = change(w, immediate=None)
    elif case == "post_too_late":
        w = change(w, immediate=change(immediate, scene_version=11).encode())
    else:
        fields = {
            "rollback": {"instances": obs.instances},
            "other_instance": {"instances": (change(obj, instance_id="other"),)},
            "other_duty": {"instances": (change(obj, duty_sha=h("wrong")),)},
            "changed_pose": {
                "instances": (change(obj, pose=obs.assets[0].legal_poses[-1]),)
            },
            "overwritten": {"retained_without_override": False},
            "wrong_phase": {"phase": "immediate"},
            "no_guards": {"guards": change(final.guards, access=None)},
            "failed_guard": {"guards": change(final.guards, collision_free=False)},
            "duplicate_instance": {"instances": (obj, obj)},
            "false_relation": {"relation": False},
            "missing_relation": {"relation": None},
        }[case]
        w = change(w, delivery=change(final, **fields).encode())
    if case in ("duplicate_registry", "duplicate_instance"):
        with pytest.raises(ValueError, match="duplicate"):
            b.extract(w.encode())
    else:
        expected = "STOP_HARM" if case == "failed_guard" else "UNKNOWN"
        assert b.extract(w.encode()).status == expected
        assert b.SyntheticBank(tmp_path).append(
            w.encode(), original, approved_review_sha=h(original)
        ) == (expected, b.EMPTY)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "case",
    [
        "other_pre",
        "universe",
        "action",
        "post",
        "same",
        "second_alternative",
        "illegal",
        "unknown",
        "incomparable",
        "equal",
        "outside",
        "lost",
        "duplicate",
    ],
)
def test_prevention_requires_same_evidence(case: str) -> None:
    w = window()
    fields = {
        "other_pre": {"pre_sha": h("another")},
        "universe": {"witnesses_sha": h("other")},
        "action": {"actual_sha": h("other")},
        "post": {"immediate_sha": h("other")},
        "same": {"alternate_pose": observe().assets[0].legal_poses[0]},
        "second_alternative": {"alternate_pose": observe().assets[0].legal_poses[-1]},
        "illegal": {"legal_now": False},
        "unknown": {"alternate": None},
        "incomparable": {"alternate": (h("c"),)},
        "equal": {"alternate": (h("a"), h("b"))},
        "outside": {"actual": (h("a"), h("other"))},
        "lost": {"actual": ()},
        "duplicate": {"actual": (h("a"), h("a"))},
    }[case]
    result = b.extract(
        change(w, alternative=change(alternative(w), **fields).encode()).encode()
    )
    assert result.status == "first_placement" and result.event.prevention_sha is None


def test_first_opportunity_not_selected_by_outcome() -> None:
    obs = observe()
    unread = change(obs, candidates=()).encode()
    next_obs = change(obs, decision=1).encode()
    assert b.lock_first((unread, next_obs)).opportunity == 1
    assert b.lock_first((obs.encode(), b"not a future input")) == b.lock_first(
        (obs.encode(),)
    )
    assert (
        b.extract(
            change(window(), observations=(obs.encode(), next_obs)).encode()
        ).reason
        == "opportunity_mismatch"
    )
    assert b.lock_first((change(obs, prior_adds_for_duty=1).encode(),)) is None
    route = change(
        obs,
        object_obligation_sha=None,
        kind="access",
        plan=change(obs.plan, obligation_sha=h("path")),
    )
    assert b.lock_first((route.encode(),)).kind == "access"
    with pytest.raises(ValueError, match="priority"):
        b.lock_first((change(obs, kind="access").encode(),))
    with pytest.raises(ValueError, match="noncontiguous"):
        b.lock_first((next_obs,))
    with pytest.raises(ValueError):
        b.lock_first((obs.encode()[:-1] + b',"future":"win"}',))


@pytest.mark.parametrize(
    "field", ["family_sha", "component_sha", "parent_house_sha", "shell_sha"]
)
def test_independent_inputs(field: str, tmp_path: Path) -> None:
    w = window()
    bank = b.SyntheticBank(tmp_path)
    _, version = put(bank, w)
    target = change(window("different").source, purpose="C")
    same = change(target, **{field: getattr(w.source, field)})
    assert b.synthetic_arms(w.observations, same, bank, version)[3].status == "FALLBACK"
    arms = b.synthetic_arms(w.observations, target, bank, version)
    assert tuple(x.arm for x in arms) == ("N", "P", "Z", "M")
    n, p, z, m = arms
    assert n.pre == p.pre == z.pre == m.pre and h(n.pre.encode()) == w.pre_sha
    assert n.program == n.slot == p.slot == b""
    assert p.program == z.program == m.program and p.program
    assert z.slot and z.slot != m.slot == visible("joint")
    assert m.status == "MATCH" and z.status == "TOKEN_LENGTH_UNVERIFIED"
    with pytest.raises(ValueError):
        parse_visible(z.slot)
    fallback = b.synthetic_arms(w.observations, target, bank, b.EMPTY)
    assert not fallback[3].slot and fallback[3].status == "FALLBACK"
    redundant = b.synthetic_arms(
        w.observations, target, bank, version, program_kind="joint"
    )
    assert not redundant[3].slot and redundant[3].status == "REDUNDANT"
    # Neither a hidden outcome nor a future frame participates in the trigger or input.
    future = change(w, delivery=None, interrupted=True)
    assert (
        b.synthetic_arms(future.observations + (b"hidden",), target, bank, version)
        == arms
    )
    assert b.synthetic_arms((), target, bank, version) == ()
    paths = change(
        observe(),
        kind="access",
        object_obligation_sha=None,
        plan=change(observe().plan, obligation_sha=h("path")),
    )
    assert (
        b.synthetic_arms((paths.encode(),), target, bank, version)[3].status
        == "FALLBACK"
    )


@pytest.mark.parametrize("domain", ["open", "closed", "development", "hybrid"])
def test_domain_isolation(domain: str, tmp_path: Path) -> None:
    bank = b.SyntheticBank(tmp_path)
    w = window()
    signed = review(w).encode()
    cross = change(w, source=change(w.source, domain=domain))
    with pytest.raises(ValueError, match="ineligible"):
        bank.append(cross.encode(), signed, approved_review_sha=h(signed))
    with pytest.raises(ValueError, match="calibration"):
        b.synthetic_arms(
            w.observations, change(cross.source, purpose="C"), bank, b.EMPTY
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("purpose", ["C", "V", "R"])
def test_no_writeback(purpose: str, tmp_path: Path) -> None:
    w = window()
    with pytest.raises(ValueError, match="ineligible"):
        b.SyntheticBank(tmp_path).append(
            change(w, source=change(w.source, purpose=purpose)).encode(),
            b"",
            approved_review_sha=h(b""),
        )


@pytest.mark.parametrize(
    "bad",
    [
        "reader",
        "post",
        "final",
        "unknown",
        "pin",
        "expired",
        "future",
        "parent",
        "face",
        "event",
    ],
)
def test_blind_bindings(bad: str, tmp_path: Path) -> None:
    w = window()
    r = review(w)
    first, second = r.readings
    if bad in ("reader", "post", "final", "unknown"):
        other = {
            "reader": first,
            "post": change(second, immediate_sha=h("new post")),
            "final": change(second, delivery_sha=h("new end")),
            "unknown": change(second, verdict="unknown"),
        }[bad]
        r = change(r, readings=(first, other))
    elif bad != "pin":
        r = change(
            r,
            **{
                "expired": {"expires_ns": 2},
                "future": {"issued_ns": 2**62},
                "parent": {"parent_sha": h("other")},
                "event": {"event_sha": h("other")},
                "face": {"face_sha": h(visible("access"))},
            }[bad],
        )
    with pytest.raises(ValueError):
        b.SyntheticBank(tmp_path).append(
            w.encode(),
            r.encode(),
            approved_review_sha=h("foreign") if bad == "pin" else h(r.encode()),
        )
    assert not list(tmp_path.iterdir())


def test_same_parent_cas_and_immutable_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    both = Barrier(2)
    link = b.os.link

    def race(src: Path, dst: Path) -> None:
        both.wait(timeout=10)
        return link(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(b.os, "link", race)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(put, b.SyntheticBank(tmp_path), window(seed))
                for seed in ("one", "two")
            ]
            result = [f.result(timeout=20) for f in futures]
    assert sorted(x[0] for x in result) == ["STALE_PARENT", "STORED"]
    (version,) = {v for _, v in result}
    bank = b.SyntheticBank(tmp_path)
    assert len(bank.load(version)) == 1
    assert put(bank, window("stale")) == ("STALE_PARENT", version)
    second = window("second", parent=version)
    status, child = put(
        bank, change(second, source=change(second.source, purpose="R2"))
    )
    assert status == "STORED" and len(bank.load(child)) == 2
    assert len(bank.load(version)) == 1 and not bank.load(b.EMPTY)
    path = bank.path / version
    path.write_bytes(path.read_bytes() + b" ")
    assert len(bank.load(version)) == 1
    with pytest.raises(ValueError):
        bank.load(child)


def test_reject_wrong_credit_schema_or_authority(tmp_path: Path) -> None:
    bank = b.SyntheticBank(tmp_path)
    _, v = put(bank, window())
    (card,) = bank.load(v)
    for tag in ("net_repair", "failure_boundary", "prevention", "Z"):
        with pytest.raises(ValidationError):
            change(card, credit=tag)
    for injection in (
        {"authorized": True},
        {"native_verified": True},
        {"schema": "legacy"},
        {"procedure": "arbitrary"},
        {"promoted": True},
    ):
        with pytest.raises(ValidationError):
            change(card, **injection)
    with pytest.raises(ValueError):
        b.CardEnvelope.decode(card.encode().replace(b'"schema":', b'"schema_id":'))
    with pytest.raises(ValidationError):
        change(
            b.Call.decode(window().steps[-1].proposal), pose=(float("inf"), 0.0, 0.0)
        )
    with pytest.raises(ValueError):
        b.SyntheticBank(tmp_path).load(h("missing version"))


def test_bound_role_and_phase() -> None:
    obs = observe()
    assert (obs.role, obs.stage, obs.phase) == (
        "furniture.designer",
        "furniture",
        "request_initial_design",
    )
    for mutation in (
        {"role": "furniture.planner"},
        {"phase": "request_design_change"},
        {"stage": "floor_plan"},
    ):
        with pytest.raises(ValidationError):
            change(obs, **mutation)


def test_single_add_followed_by_read() -> None:
    w = window()
    read, write = w.steps
    # A trailing read must see the written version. The ADD need not be last.
    args = change(b.Call.decode(read.proposal), call_id="read2").encode()
    receipt = change(
        b.Receipt.decode(read.receipt),
        call_id="read2",
        call_sha=h(args),
        before=8,
        after=8,
        index=2,
    )
    tail = change(read, proposal=args, dispatch=args, receipt=receipt.encode())
    rows = change(w, steps=(read, write, tail), proposed_ids=(*w.proposed_ids, "read2"))
    event = b.extract(rows.encode()).event
    assert (
        event
        and event.call_id == "call1"
        and event.batch_index == 1
        and event.receipt_sha == h(write.receipt)
    )
    stale = change(tail, receipt=change(receipt, before=7, after=7).encode())
    assert b.extract(change(rows, steps=(read, write, stale)).encode()).event is None


def test_known_damage_is_not_masked_by_missing_delivery() -> None:
    w = window()
    post = b.Frame.decode(w.immediate)
    harmed = change(post, guards=change(post.guards, collision_free=False))
    assert (
        b.extract(change(w, immediate=harmed.encode(), delivery=None).encode()).status
        == "STOP_HARM"
    )


def test_event_alias_and_independent_review_pin(tmp_path: Path) -> None:
    w = window()
    signed = review(w).encode()
    later = change(
        w, delivery=change(b.Frame.decode(w.delivery), scene_version=13).encode()
    )
    with pytest.raises(ValueError, match="review scope"):
        b.SyntheticBank(tmp_path).append(
            later.encode(), signed, approved_review_sha=h(signed)
        )
    with pytest.raises(ValueError, match="unexpected provider domain"):
        b.extract(change(w, source=change(w.source, domain="open")).encode())
    event = b.extract(w.encode()).event
    assert b.Event.decode(event.encode()) == event
    assert b.Pre.decode(event.pre.encode()) == event.pre
    with pytest.raises(ValueError):
        b.Event.decode(event.encode().replace(b'"schema":', b'"schema_id":'))


def test_different_public_duty_and_no_double_count(tmp_path: Path) -> None:
    bank = b.SyntheticBank(tmp_path)
    w = window()
    _, version = put(bank, w)
    target = change(window("new").source, purpose="C")
    mismatch = change(observe(), duty_sha=h("different current duty"))
    assert (
        b.synthetic_arms((mismatch.encode(),), target, bank, version)[3].status
        == "FALLBACK"
    )
    relabel = change(w, parent_sha=version, source=change(w.source, purpose="R2"))
    assert put(bank, relabel) == ("DUPLICATE", version)


def test_no_asset_or_heading_substitution() -> None:
    w = window()
    wrong = change(alternative(w), asset_id="twin")
    assert (
        b.extract(change(w, alternative=wrong.encode()).encode()).event.prevention_sha
        is None
    )
    obs = observe()
    actual, alt, _ = obs.assets[0].legal_poses
    rotated = (*actual[:2], actual[2] + 360.0)
    registry = (
        change(obs.assets[0], legal_poses=(actual, rotated, alt)),
        obs.assets[1],
    )
    w = window(obs=change(obs, assets=registry))
    claim = alternative(w)
    assert claim.alternate_pose == rotated
    assert (
        b.extract(change(w, alternative=claim.encode()).encode()).event.prevention_sha
        is None
    )
    valid = change(claim, alternate_pose=alt).encode()
    assert b.extract(change(w, alternative=valid).encode()).event.prevention_sha == h(
        valid
    )


def test_unknown_witness_universe_preserves_first_only() -> None:
    obs = observe()
    empty = change(obs.plan, generated=0, unique=0, members=(), truncated=0)
    w = window(obs=change(obs, plan=empty))
    result = b.extract(change(w, alternative=alternative(w).encode()).encode())
    assert result.status == "first_placement" and result.event.prevention_sha is None


def test_route_card_roundtrip(tmp_path: Path) -> None:
    obs = observe()
    route = change(
        obs,
        object_obligation_sha=None,
        kind="access",
        plan=change(obs.plan, obligation_sha=h("path")),
    )
    bank = b.SyntheticBank(tmp_path)
    status, version = put(bank, window(obs=route))
    assert status == "STORED"
    (card,) = bank.load(version)
    target = change(window("another").source, purpose="C")
    assert card.kind == "access"
    assert b.synthetic_arms((route.encode(),), target, bank, version)[
        3
    ].slot == visible("access")
    assert (
        b.synthetic_arms((obs.encode(),), target, bank, version)[3].status == "FALLBACK"
    )
