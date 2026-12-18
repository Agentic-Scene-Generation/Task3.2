"""SR-20261217-F1. Only invented, in-memory observations and temporary stores."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import ValidationError

from scenesmith.scene_expert.astra import initial_v2 as b
from scenesmith.scene_expert.memory import experience_v2 as public
from scenesmith.scene_expert.memory import retention_geometry as geo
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


def test_f2_confirmed_collision_then_interruption() -> None:
    """Change only batch completion after a bound, observed collision."""
    w = window()
    frame = b.Frame.decode(w.immediate)
    harm = change(frame, guards=change(frame.guards, collision_free=False))
    known = change(w, immediate=harm.encode(), delivery=None)
    assert b.extract(known.encode()).status == "STOP_HARM"
    assert (
        b.extract(change(w, interrupted=True, delivery=None).encode()).status
        == "UNKNOWN"
    )
    result = b.extract(change(known, interrupted=True).encode())
    assert result.status == "STOP_HARM"
    assert result.event is None


def test_f2_duplicate_image_cannot_form_a_view_pair() -> None:
    obs = observe()
    duplicate = (obs.images[0], obs.images[0])
    with pytest.raises(ValueError):
        b.lock_first((change(obs, images=duplicate).encode(),))
    with pytest.raises(ValueError):
        change(b.lock_first((obs.encode(),)), images=duplicate)


def test_f2_wrapped_yaw_preserves_one_instance() -> None:
    obs = observe()
    asset = change(obs.assets[0], legal_poses=((1.0, 2.0, 0.0),))
    w = window(obs=change(obs, assets=(asset, obs.assets[1])))
    frame = b.Frame.decode(w.delivery)
    dest = change(frame.instances[-1], pose=(1.0, 2.0, 360.0))
    after = change(frame, instances=(*frame.instances[:-1], dest))
    assert (
        b.extract(change(w, delivery=after.encode()).encode()).status
        == "first_placement"
    )


def test_f2_stale_observation_with_actual_write() -> None:
    w = window()
    stale = change(observe(), observed_version=6)
    # Substituting a stale observation without rebinding the execution proves nothing.
    changed = change(w, observations=(stale.encode(),))
    assert b.extract(changed.encode()).status == "UNKNOWN"
    read, write = w.steps
    receipt = change(b.Receipt.decode(write.receipt), observation_sha=h(stale.encode()))
    bound = change(
        changed,
        steps=(read, change(write, receipt=receipt.encode())),
        immediate=None,
        delivery=None,
    )
    result = b.extract(bound.encode())
    assert result.status == "STOP_HARM" and result.reason == "blind_write"
    assert result.event is None
    assert b.extract(change(bound, steps=(read,)).encode()).status == "UNKNOWN"


def test_f2_unbound_collision_cannot_prove_harm() -> None:
    w = window()
    f = b.Frame.decode(w.immediate)
    bad = change(
        f, guards=change(f.guards, collision_free=False), receipt_sha=h("other")
    )
    invalid = change(w, interrupted=True, immediate=bad.encode(), delivery=None)
    assert b.extract(invalid.encode()).status == "UNKNOWN"


def test_f2_post_write_tail_never_hides_verified_damage() -> None:
    w = window()
    post = b.Frame.decode(w.immediate)
    harm = change(post, guards=change(post.guards, collision_free=False))
    pending = change(
        w, immediate=harm.encode(), proposed_ids=(*w.proposed_ids, "pending")
    )
    assert b.extract(pending.encode()).status == "STOP_HARM"
    assert b.extract(change(pending, interrupted=True).encode()).status == "STOP_HARM"


def _rule() -> public.Applicability:
    return public.Applicability(
        duty_class_sha=h("reading seat"),
        relation="joint_fit",
        constraint_class_sha=h("footstool"),
        boundary_sha=h("observed shared usable space"),
    )


def _context(obs: b.Observation) -> public.PublicContext:
    state = h(b"[" + b",".join(x.encode() for x in obs.instances) + b"]")
    return public.PublicContext(
        views=tuple(
            public.View(
                view=label,
                scene_version=obs.observed_version,
                state_sha=state,
                image_sha=value,
            )
            for label, value in zip(("top", "side"), obs.images, strict=True)
        ),
        applicability=_rule(),
    )


def _room(key: str) -> b.Observation:
    obs = observe()
    obligation = h(key + "/object")
    local = change(
        obs,
        images=(h(key + "/top"), h(key + "/side")),
        instances=(change(obs.instances[0], instance_id="desk" + key),),
        duty_sha=h(key + "/seat"),
        object_obligation_sha=obligation,
        plan=change(obs.plan, obligation_sha=obligation),
    )
    return change(local, context=_context(local))


def _executed(w: b.Window, pose: public.Pose) -> b.Window:
    """Freeze the measured return and bind both states to that exact write."""
    read, step = w.steps
    receipt = change(
        b.Receipt.decode(step.receipt),
        executed_pose=pose,
        observation_sha=h(w.observations[-1]),
    ).encode()

    def measured(raw: bytes) -> bytes:
        f = b.Frame.decode(raw)
        return change(
            f,
            receipt_sha=h(receipt),
            instances=(*f.instances[:-1], change(f.instances[-1], pose=pose)),
        ).encode()

    return change(
        w,
        steps=(read, change(step, receipt=receipt)),
        immediate=measured(w.immediate),
        delivery=measured(w.delivery),
    )


def _donor(key: str, rule: public.Applicability) -> b.Window:
    obs = _room(key)
    obs = change(obs, context=change(obs.context, applicability=rule))
    return _executed(window(key, obs=obs), (2.004, 1.001, 90.2))


@pytest.mark.parametrize(
    "field", ["duty_class_sha", "constraint_class_sha", "relation", "boundary_sha"]
)
def test_f2_match_needs_all_public_conditions(field: str) -> None:
    rule = _rule()
    different = change(
        rule, **{field: "access" if field == "relation" else h("another class")}
    )
    assert public.matches(rule, rule)
    assert not public.matches(rule, different)
    assert not public.matches(different, rule)
    assert not public.matches(None, rule)
    assert not public.matches(None, None)
    with pytest.raises(ValueError):
        change(rule, instance_id="chair")
    with pytest.raises(ValueError):
        change(rule, outcome=True)


@pytest.mark.parametrize(
    "field",
    [
        "view",
        "scene_version",
        "state_sha",
        "image_sha",
        "swap_images",
        "swap_receipts",
        "swap_both",
        "duplicate",
    ],
)
def test_f2_ordered_views_against_sealed_roles(field: str) -> None:
    obs = _room("c")
    pre = b.lock_first((obs.encode(),))
    views = obs.context.views
    images = obs.images
    if field in ("swap_images", "swap_both"):
        images = images[::-1]
    if field in ("swap_receipts", "swap_both"):
        views = views[::-1]
    if field == "duplicate":
        images = (images[0], images[0])
        views = (views[0], change(views[1], image_sha=images[0]))
    if field in ("view", "scene_version", "state_sha", "image_sha"):
        values = {
            "view": "side",
            "scene_version": 8,
            "state_sha": h("foreign state"),
            "image_sha": h("other view"),
        }
        views = (change(views[0], **{field: values[field]}), views[1])
    with pytest.raises(ValueError):
        public.verify_views(
            images, views, scene_version=pre.scene_version, state_sha=pre.instances_sha
        )
    for item in (obs, pre):
        with pytest.raises(ValueError):
            change(item, images=images, context=change(obs.context, views=views))


def test_f2_evidence_separated_from_instance_ids(tmp_path: Path) -> None:
    bank = b.SyntheticBank(tmp_path)
    donor = _donor("d", _rule())
    status, version = put(bank, donor)
    assert status == "STORED"
    other_bank = b.SyntheticBank(tmp_path / "irrelevant")
    _, other_version = put(
        other_bank, _donor("x", change(_rule(), duty_class_sha=h("waiting seat")))
    )
    recipient = _room("c")
    prefix = (recipient.encode(),)
    target = change(window("c").source, purpose="C")
    empty, matched, unrelated = (
        b.synthetic_arms(prefix, target, store, freeze)
        for store, freeze in (
            (bank, b.EMPTY),
            (bank, version),
            (other_bank, other_version),
        )
    )
    assert empty[:3] == matched[:3] == unrelated[:3]
    assert empty[3].pre == matched[3].pre == unrelated[3].pre
    assert [x[3].status for x in (empty, matched, unrelated)] == [
        "FALLBACK",
        "MATCH",
        "FALLBACK",
    ]
    assert empty[3].slot == unrelated[3].slot == empty[1].slot == b""
    assert matched[3].slot == visible("joint")
    (card,) = bank.load(version)
    assert card.duty_sha != matched[3].pre.duty_sha
    assert card.obligation_sha != matched[3].pre.obligation_sha
    assert public.select_history(matched[3].pre, target, (card,)) == card
    # Two independent synthetic serializers use the same frozen prefix.
    m_input = b"\n".join((prefix[0], matched[3].program, matched[3].slot))
    fixed_by_duty = {h("reading seat"): visible("joint")}
    static = (
        prefix[0]
        + b"\n"
        + empty[1].program
        + b"\n"
        + fixed_by_duty[recipient.context.applicability.duty_class_sha]
    )
    assert public.compare_inputs(m_input, static) == "SAME_INPUT"
    assert public.compare_inputs(m_input, static + b"\n") == "DIFFERENT_INPUT"
    assert public.compare_inputs(None, static) == "UNKNOWN"
    with pytest.raises(ValueError):
        public.compare_inputs(m_input, b"")
    assert (
        b.synthetic_arms(prefix, target, bank, version, program_kind="joint")[3].status
        == "REDUNDANT"
    )
    assert b.synthetic_arms(prefix + (b"future",), target, bank, version) == matched
    assert (
        b.synthetic_arms((observe().encode(),), target, bank, version)[3].status
        == "FALLBACK"
    )


@pytest.mark.parametrize(
    "conflict", ["duty", "constraint", "relation", "boundary", "absent"]
)
def test_f2_fallback_despite_same_local_keys(conflict: str, tmp_path: Path) -> None:
    rule = _rule()
    bank = b.SyntheticBank(tmp_path)
    donor = _donor("source", rule)
    _, version = put(bank, donor)
    target = change(window("another").source, purpose="C")
    obs = b.Observation.decode(donor.observations[0])
    other = {
        "duty": change(rule, duty_class_sha=h("waiting seat")),
        "constraint": change(rule, constraint_class_sha=h("drawer")),
        "boundary": change(rule, boundary_sha=h("exterior")),
        "relation": change(rule, relation="access"),
        "absent": None,
    }[conflict]
    context = change(obs.context, applicability=other)
    if conflict == "relation":
        with pytest.raises(ValueError, match="conflicting relation"):
            b.lock_first((change(obs, context=context).encode(),))
        obs = change(
            obs,
            kind="access",
            object_obligation_sha=None,
            route_obligation_sha=obs.object_obligation_sha,
        )
    obs = change(obs, context=context)
    arms = b.synthetic_arms((obs.encode(),), target, bank, version)
    assert arms[3].status == "FALLBACK"
    assert (arms[3].program, arms[3].slot) == (arms[1].program, arms[1].slot)


@pytest.mark.parametrize("angle", [0.0, -0.0, 360.0, -360.0, 720.0, -1080.0])
def test_f2_circle_equivalence_and_units(angle: float) -> None:
    assert public.same_pose((1, 2, 0), (1, 2, angle))
    assert not public.same_pose((1, 2, 0), (1, 3, angle))
    assert not public.same_pose((1, 2, 0), (1, 2, angle + 1.0))
    assert public.same_pose((1, 2, 359.99), (1, 2, 0.01), yaw_tol_deg=0.021)
    assert not public.same_pose((1, 2, 359.99), (1, 2, 0.01), yaw_tol_deg=0.019)
    assert not public.same_pose((1, 2, 0), (1.00005, 2, angle))
    assert public.same_pose((1, 2, 0), (1.00005, 2, angle), xy_tol_m=0.000051)


@pytest.mark.parametrize("bad", [None, True, "0", float("inf"), float("nan")])
def test_f2_pose_cannot_impute_or_coerce(bad: object) -> None:
    with pytest.raises(ValueError):
        public.same_pose((1, 2, 0), (1, 2, bad))


@pytest.mark.parametrize("phase", ["immediate", "delivery"])
def test_f2_pose_must_follow_actual_return(phase: str) -> None:
    obs = _room("d")
    w = window(obs=obs)
    assert b.extract(w.encode()).event is None
    verified = _executed(w, (2.002, 1.003, 93.0))
    assert b.extract(verified.encode()).event
    frame = b.Frame.decode(getattr(verified, phase))
    seat = frame.instances[-1]
    for pose in (
        obs.assets[0].legal_poses[0],
        (3.002, 1.003, 93.0),
        (2.002, 1.003, 94.0),
    ):
        incorrect = change(
            frame, instances=(*frame.instances[:-1], change(seat, pose=pose))
        )
        assert (
            b.extract(change(verified, **{phase: incorrect.encode()}).encode()).event
            is None
        )


def test_f2_execution_and_alternative_cannot_coincide() -> None:
    w = window(obs=_room("d"))
    chosen = alternative(w).alternate_pose
    measured = _executed(w, (*chosen[:2], chosen[2] + 360.0))
    invalid = change(measured, alternative=alternative(measured).encode())
    result = b.extract(invalid.encode())
    assert result.event and result.event.prevention_sha is None


@pytest.mark.parametrize("phase", ["immediate", "delivery"])
def test_f2_early_stop_keeps_harm_and_missingness(phase: str, tmp_path: Path) -> None:
    w = _donor("d", _rule())
    good = b.Frame.decode(getattr(w, phase))
    collision = change(
        good, guards=change(good.guards, collision_free=False, access=None)
    )
    other = "immediate" if phase == "delivery" else "delivery"
    broken = change(w, interrupted=True, **{phase: collision.encode(), other: None})
    safety = b.audit_protection(broken)
    assert set(safety.gaps) == {
        "interrupted",
        "incomplete_" + phase,
        "missing_" + other,
    }
    assert safety.status == "STOP_HARM"
    assert b.SyntheticBank(tmp_path).append(
        broken.encode(), b"", approved_review_sha=h(b"")
    ) == ("STOP_HARM", b.EMPTY)
    assert not list(tmp_path.iterdir())
    for bad in (
        change(collision, scene_version=6),
        change(collision, phase=other),
        change(collision, receipt_sha=h("unrelated")),
    ):
        assert (
            b.extract(change(broken, **{phase: bad.encode()}).encode()).status
            == "UNKNOWN"
        )
    assert (
        b.extract(change(broken, **{other: b"malformed"}).encode()).status
        == "STOP_HARM"
    )


def test_f2_harm_is_independent_of_actor_and_missing_tail() -> None:
    w = _donor("d", _rule())
    post = b.Frame.decode(w.immediate)
    harm = change(post, guards=change(post.guards, access=False))
    read, write = w.steps
    tail = change(read, receipt=None, dispatch=None)
    interrupted = change(
        w,
        steps=(read, change(write, actor="controller"), tail),
        proposed_ids=(*w.proposed_ids, "tail"),
        immediate=harm.encode(),
        interrupted=True,
    )
    assert b.extract(interrupted.encode()).status == "STOP_HARM"
    assert (
        b.extract(change(interrupted, immediate=w.immediate).encode()).status
        == "UNKNOWN"
    )


def test_f2_no_credit_from_legacy_or_related_sources(tmp_path: Path) -> None:
    bank = b.SyntheticBank(tmp_path)
    _, legacy = put(bank, window())
    target = change(window("c").source, purpose="C")
    pre = b.lock_first((_room("c").encode(),))
    assert public.select_history(pre, target, bank.load(legacy)) is None
    donor = _donor("d", _rule())
    _, version = put(bank, change(donor, parent_sha=legacy))
    cards = bank.load(version)
    assert public.select_history(pre, target, cards) == cards[1]
    for field in (
        "domain",
        "family_sha",
        "component_sha",
        "parent_house_sha",
        "shell_sha",
    ):
        value = "open" if field == "domain" else getattr(donor.source, field)
        assert (
            public.select_history(pre, change(target, **{field: value}), cards) is None
        )


def test_f2_protection_truth_table() -> None:
    import itertools

    for flags in itertools.product((True, False, None), repeat=3):
        for interrupted in (True, False):
            expected = (
                "STOP_HARM"
                if False in flags
                else "UNKNOWN"
                if interrupted or None in flags
                else "PASS"
            )
            assert public.protection_status(flags, incomplete=interrupted) == expected
    assert public.protection_status((), incomplete=False) == "UNKNOWN"
    with pytest.raises(ValueError):
        public.protection_status((0,), incomplete=False)


def test_f2_no_silent_mixing_of_legacy_and_measured_evidence() -> None:
    # Legacy observations have no independently verified views. A measured
    # return cannot be ignored and replaced by the requested position.
    before = window()
    measured = _executed(before, (3.0, 1.0, 90.0))
    copied = change(
        measured,
        immediate=change(
            b.Frame.decode(before.immediate), receipt_sha=h(measured.steps[-1].receipt)
        ).encode(),
        delivery=change(
            b.Frame.decode(before.delivery), receipt_sha=h(measured.steps[-1].receipt)
        ).encode(),
    )
    assert b.extract(copied.encode()).event is None
    assert b.extract(measured.encode()).event is None


def test_f2_one_missing_binding_cannot_mask_bound_damage() -> None:
    w = window(obs=_room("d"))
    # There is no direct observation pin in this return, but it already
    # commits to Pre, which commits to the raw observation. Never grant credit.
    post = b.Frame.decode(w.immediate)
    harm = change(post, guards=change(post.guards, collision_free=False))
    broken = change(w, immediate=harm.encode(), interrupted=True, delivery=None)
    assert b.extract(broken.encode()).status == "STOP_HARM"
    assert b.extract(change(broken, pre_sha=h("unbound")).encode()).status == "UNKNOWN"
    assert b.extract(w.encode()).event is None


def _controller_window(execution_id: str, *, collision: bool = True) -> b.Window:
    """Keep the original proposal. Independently bind the controller's ADD."""
    w = _donor("synthetic", _rule())
    read, add = w.steps
    dispatch = change(b.Call.decode(add.dispatch), call_id=execution_id).encode()
    raw = change(
        b.Receipt.decode(add.receipt), call_id=execution_id, call_sha=h(dispatch)
    ).encode()
    executed = change(add, actor="controller", dispatch=dispatch, receipt=raw)
    post = b.Frame.decode(w.immediate)
    post = change(
        post,
        receipt_sha=h(raw),
        guards=change(post.guards, collision_free=not collision),
    )
    final = change(b.Frame.decode(w.delivery), receipt_sha=h(raw))
    return change(
        w,
        steps=(read, executed),
        immediate=post.encode(),
        interrupted=collision,
        delivery=None if collision else final.encode(),
    )


@pytest.mark.parametrize("execution_id", ["call1", "control-write"])
def test_recheck_controller_collision(execution_id: str, tmp_path: Path) -> None:
    w = _controller_window(execution_id)
    assert w.proposed_ids[-1] == b.Call.decode(w.steps[-1].proposal).call_id == "call1"
    assert b.Call.decode(w.steps[-1].dispatch).call_id == execution_id
    safety = b.audit_protection(w)
    assert safety.status == "STOP_HARM", safety
    assert set(safety.gaps) == {"interrupted", "missing_delivery"}
    assert b.extract(w.encode()) == ("STOP_HARM", "protection_failed", None)
    bank = b.SyntheticBank(tmp_path)
    assert bank.append(w.encode(), b"", approved_review_sha=h(b"")) == (
        "STOP_HARM",
        b.EMPTY,
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("execution_id", ["call1", "control-write"])
def test_recheck_controller_clean_is_not_model_success(execution_id: str) -> None:
    w = _controller_window(execution_id, collision=False)
    assert b.audit_protection(w).status == "PASS"
    assert b.extract(w.encode()) == ("UNKNOWN", "unattributed", None)


@pytest.mark.parametrize("execution_id", ["call1", "control-write"])
@pytest.mark.parametrize(
    "fault",
    [
        "instance",
        "asset",
        "missing",
        "duplicate",
        "pose",
        "anchor",
        "phase",
        "receipt",
        "version",
        "digest",
        "wrong_id",
        "replay",
        "two_writes",
        "pre",
    ],
)
def test_recheck_reject_unbound_harm(execution_id: str, fault: str) -> None:
    w = _controller_window(execution_id)
    read, write = w.steps
    frame = b.Frame.decode(w.immediate)
    anchor, item = frame.instances
    receipt = b.Receipt.decode(write.receipt)
    if fault in {"instance", "asset", "pose"}:
        edits = {
            "instance": {"instance_id": "foreign"},
            "asset": {"asset_id": "twin"},
            "pose": {"pose": (100.0, 2.0, 90.0)},
        }
        frame = change(frame, instances=(anchor, change(item, **edits[fault])))
    elif fault == "anchor":
        frame = change(frame, instances=(change(anchor, instance_id="other"), item))
    elif fault == "missing":
        frame = change(frame, instances=(anchor,))
    elif fault == "duplicate":
        frame = change(frame, instances=(anchor, item, item))
    elif fault == "phase":
        frame = change(frame, phase="delivery")
    elif fault == "receipt":
        frame = change(frame, receipt_sha=h(read.receipt))
    elif fault == "version":
        frame = change(frame, scene_version=receipt.after + 1)
    elif fault in {"wrong_id", "digest", "pre"}:
        field = {"wrong_id": "call_id", "digest": "call_sha", "pre": "pre_sha"}[fault]
        raw = change(receipt, **{field: h("unrelated")}).encode()
        frame = change(frame, receipt_sha=h(raw))
        w = change(w, steps=(read, change(write, receipt=raw)))
    elif fault == "replay":
        w = change(w, steps=(*w.steps, write))
    else:
        dispatch = change(b.Call.decode(write.dispatch), call_id="other").encode()
        raw = change(receipt, call_id="other", call_sha=h(dispatch), index=2).encode()
        extra = change(write, dispatch=dispatch, receipt=raw)
        w = change(w, steps=(*w.steps, extra), proposed_ids=(*w.proposed_ids, "other"))
    w = change(w, immediate=frame.encode())
    assert b.audit_protection(w).status == "UNKNOWN"
    result = b.extract(w.encode())
    assert result.status == "UNKNOWN" and result.event is None


def test_recheck_delivery_and_unrelated_tail() -> None:
    w = _controller_window("control-write", collision=False)
    final = b.Frame.decode(w.delivery)
    collision = change(final, guards=change(final.guards, collision_free=False))
    tail = change(w.steps[0], dispatch=None, receipt=None)
    damaged = change(
        w, steps=(*w.steps, tail), delivery=collision.encode(), interrupted=True
    )
    assert b.extract(damaged.encode()).status == "STOP_HARM"
    assert b.extract(change(damaged, immediate=None).encode()).status == "STOP_HARM"
    foreign = change(
        collision, instances=(change(final.instances[-1], instance_id="another"),)
    )
    assert (
        b.extract(change(damaged, delivery=foreign.encode()).encode()).status
        == "UNKNOWN"
    )


def test_recheck_proposal_cannot_change_safety() -> None:
    w = _controller_window("control-write")
    step = change(w.steps[-1], proposal=b"no recoverable proposal")
    changed = change(w, proposed_ids=(), steps=(w.steps[0], step))
    assert b.extract(changed.encode()).status == "STOP_HARM"
    wrapped = b.Frame.decode(w.immediate)
    anchor, seat = wrapped.instances
    turn = change(seat, pose=(*seat.pose[:2], seat.pose[2] + 360))
    assert (
        b.extract(
            change(
                w, immediate=change(wrapped, instances=(anchor, turn)).encode()
            ).encode()
        ).status
        == "STOP_HARM"
    )


# Public P0-C vectors. These exercise local invariants, never grant qualification.
class _Return(public.Record):
    execution_id: str
    measured: public.Pose
    asset: str = "disc"
    instance: str = "disc-1"
    frame: str = "local-metres"


class _Outcome(public.Record):
    proposal: public.Pose
    receipt: _Return
    immediate: tuple[str, ...]
    delivery: tuple[str, ...]
    protected_now: bool = True
    protected_final: bool = True


class _Contrast(public.Record):
    name: str
    p: _Outcome
    z: _Outcome
    m: _Outcome
    expected: str


# Unit fixture only: same fixed disc obligation and reader in every arm and state.
_WITNESSES = {"a": (1.0, 1.0), "b": (3.0, 1.0)}
_DIAMETER = 0.5


def _retained_slots(pose: public.Pose) -> tuple[str, ...]:
    """Recompute legal centres for two non-overlapping discs of diameter 0.5 m."""
    x, y, _ = pose
    return tuple(
        key
        for key, (wx, wy) in _WITNESSES.items()
        if (x - wx) ** 2 + (y - wy) ** 2 >= _DIAMETER**2
    )


def _public_contrasts() -> tuple[_Contrast, ...]:
    """All coordinates, executions and claims are invented here."""

    # Claims are hand enumerated. The reader recomputes them independently.
    def arm(name: str, pose: public.Pose, slots: tuple[str, ...]) -> _Outcome:
        return _Outcome(
            proposal=pose,
            receipt=_Return(execution_id=name, measured=pose),
            immediate=slots,
            delivery=slots,
        )

    p = arm("p", (3.0, 1.0, 0.0), ("a",))
    z = arm("z", (3.0, 1.0, 0.0), ("a",))
    gain = arm("m", (4.0, 1.0, 0.0), ("a", "b"))
    tied = change(arm("m", p.receipt.measured, ("a",)), proposal=(3.01, 1.0, 0.0))

    def case(name: str, m: _Outcome, expected: str, control: _Outcome = z) -> _Contrast:
        return _Contrast(name=name, p=p, z=control, m=m, expected=expected)

    return (
        case("actual_difference", gain, "STRICT_RETENTION"),
        case("copied_return", change(tied, receipt=p.receipt), "DUPLICATE_RETURN"),
        case("independent_same_result", tied, "TIE"),
        case(
            "same_input_different_set",
            change(tied, immediate=("a", "b"), delivery=("a", "b")),
            "UNKNOWN",
        ),
        case("delivery_conflict", change(tied, delivery=("a", "b")), "UNKNOWN"),
        case("wrap", arm("m", (3.0, 1.0, 360.0), ("a",)), "TIE"),
        case("lost_protection", change(gain, protected_final=False), "STOP_HARM"),
        case("tied_with_z", gain, "TIE", arm("z", gain.receipt.measured, ("a", "b"))),
        case(
            "two_changed_parameters",
            arm("m", (4.0, 2.0, 0.0), ("a", "b")),
            "JOINT_ONLY",
        ),
        case("lost_old_slot", arm("m", (1.0, 1.0, 0.0), ("b",)), "INCOMPARABLE"),
    )


def public_comparison_vectors() -> bytes:
    """Export reproducible synthetic comparisons without model inputs or other data."""
    return json.dumps(
        {
            "reader": "disc.v1",
            "diameter_m": _DIAMETER,
            "obligation": "reserve_one_disc",
            "witnesses_m": _WITNESSES,
            "cases": [v.model_dump() for v in _public_contrasts()],
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _check_contrast(case: _Contrast) -> str:
    """Independent geometry oracle for the public examples, not a teacher gate."""
    arms = (case.p, case.z, case.m)
    checks = tuple(
        flag for item in arms for flag in (item.protected_now, item.protected_final)
    )
    if public.protection_status(checks, incomplete=False) == "STOP_HARM":
        return "STOP_HARM"
    if len({item.receipt.execution_id for item in arms}) != 3:
        return "DUPLICATE_RETURN"
    if len({(r.asset, r.instance, r.frame) for r in (x.receipt for x in arms)}) != 1:
        return "UNKNOWN"
    for item in arms:
        slots = _retained_slots(item.receipt.measured)
        if item.immediate != slots or item.delivery != slots:
            return "UNKNOWN"
    m = case.m
    joint = False
    for control in (case.p, case.z):
        if public.same_pose(m.receipt.measured, control.receipt.measured):
            return "TIE"
        if compare(frozenset(m.delivery), frozenset(control.delivery)) != "superset":
            return "INCOMPARABLE"
        x, y, yaw = m.proposal
        u, v, angle = control.proposal
        joint |= (
            sum((x != u, y != v, not public.same_pose((0, 0, yaw), (0, 0, angle)))) > 1
        )
    return "JOINT_ONLY" if joint else "STRICT_RETENTION"


@pytest.mark.parametrize("case", _public_contrasts(), ids=lambda row: row.name)
def test_recheck_public_contrast(case: _Contrast) -> None:
    assert _check_contrast(case) == case.expected


def test_recheck_public_comparison_export() -> None:
    raw = public_comparison_vectors()
    assert raw == public_comparison_vectors()
    assert len(json.loads(raw)["cases"]) == 10
    variants = {v.name: v for v in _public_contrasts()}
    conflict = variants["same_input_different_set"]
    assert conflict.p.receipt.measured == conflict.m.receipt.measured
    # A raw set comparison would be misleading for identical geometry.
    assert (
        compare(frozenset(conflict.m.delivery), frozenset(conflict.p.delivery))
        == "superset"
    )
    assert _check_contrast(conflict) == "UNKNOWN"
    assert (
        _check_contrast(
            change(conflict, m=change(conflict.m, receipt=conflict.p.receipt))
        )
        == "DUPLICATE_RETURN"
    )


@pytest.mark.parametrize("field", ["dispatch", "receipt"])
def test_recheck_partial_replay_is_ambiguous(field: str) -> None:
    w = _controller_window("control-write")
    duplicate = change(w.steps[-1], **{field: None})
    repeated = change(w, steps=(*w.steps, duplicate))
    assert b.audit_protection(repeated).status == "UNKNOWN"
    assert b.extract(repeated.encode()).event is None


def test_recheck_different_dispatch_cannot_borrow_model_credit() -> None:
    w = _controller_window("control-write", collision=False)
    read, write = w.steps
    # Renaming the actor does not turn a rewritten dispatch into a model call.
    relabeled = change(w, steps=(read, change(write, actor="model")))
    assert b.audit_protection(relabeled).status == "PASS"
    assert b.extract(relabeled.encode()) == ("UNKNOWN", "unattributed", None)


def test_recheck_controller_uses_registry_not_model_shortlist() -> None:
    obs = change(_room("d"), candidates=("chair",))
    w = _executed(window("d", obs=obs), (2.0, 1.0, 90.0))
    read, write = w.steps
    actual = change(
        b.Call.decode(write.dispatch), call_id="real", asset_id="twin"
    ).encode()
    raw = change(
        b.Receipt.decode(write.receipt),
        call_id="real",
        call_sha=h(actual),
        asset_id="twin",
    ).encode()
    frame = b.Frame.decode(w.immediate)
    frame = change(
        frame,
        receipt_sha=h(raw),
        instances=(*frame.instances[:-1], change(frame.instances[-1], asset_id="twin")),
        guards=change(frame.guards, collision_free=False),
    )
    result = change(
        w,
        steps=(read, change(write, dispatch=actual, receipt=raw, actor="controller")),
        immediate=frame.encode(),
        delivery=None,
        interrupted=True,
    )
    assert b.extract(result.encode()) == ("STOP_HARM", "protection_failed", None)


@pytest.mark.parametrize("after_creation", [False, True])
def test_recheck_bank_redirect_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_creation: bool
) -> None:
    bank = b.SyntheticBank(tmp_path)
    resolve = Path.resolve

    def redirect(path: Path, *, strict: bool = False) -> Path:
        if path == bank.path and (not after_creation or path.exists()):
            return tmp_path / "elsewhere"
        return resolve(path, strict=strict)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", redirect)
        with pytest.raises(ValueError, match="bank redirect"):
            put(bank, window())
    assert not bank.path.exists() or not list(bank.path.iterdir())


# F2: public, invented competing groups. No scenario files or provider traffic.
def _rect(key: str, size: geo.Size, pose: public.Pose) -> geo.Box:
    return geo.Box(
        key=key, asset="asset." + key, size=size, pose=pose, z=0, roll=0, pitch=0
    )


def public_layout() -> geo.Layout:
    """Freeze one complete two-piece alternative on each side of an empty bay."""
    groups = tuple(
        (
            _rect("seat", (0.75, 0.75), (x, 2.5, 0)),
            _rect("table", (0.5, 0.5), (x, 3.5, 0)),
        )
        for x in (3.0, 6.75)
    )
    return geo.Layout(
        reader="upright-rect.v1",
        pre_sha=h("invented workshop pre"),
        frame_sha=h("local workshop frame"),
        obligation_sha=h("one seat and matching table in the same bay"),
        room=(8.0, 6.0),
        fixed=(_rect("rack", (1.0, 0.5), (4.0, 0.5, 0)),),
        openings=(_rect("door", (1.25, 2.0), (0.625, 2.5, 0)),),
        passages=(_rect("aisle", (8.0, 1.0), (4.0, 5.0, 0)),),
        target=geo.Part(key="bench", asset="asset.bench", size=(2.0, 0.5)),
        required=tuple(b.part for b in groups[0]),
        candidates=groups,
    )


def _snapshot(layout: geo.Layout, pose: public.Pose) -> geo.Snapshot:
    bench = _rect("bench", (2.0, 0.5), pose)
    return geo.Snapshot(
        layout_sha=layout.pin,
        state_sha=h(layout.encode() + bench.encode()),
        subject_id=bench.key,
        instances=(*layout.fixed, bench),
    )


def _execution(
    layout: geo.Layout,
    arm: geo.Arm,
    pose: public.Pose,
    offset: public.Pose,
    *,
    motion: str = "xy_yaw",
) -> geo.Execution:
    x, y, yaw = pose
    dx, dy, da = offset
    tried = (x + dx, y + dy, yaw + da)
    state = _snapshot(layout, pose if motion.startswith("fallback") else tried)
    safe = geo.Guards(
        collision=True,
        support=True,
        passage=True,
        quantity=True,
        constraints=True,
        target_retained=True,
    )
    return geo.Execution(
        arm=arm,
        receipt_sha=h(arm.encode() + state.encode()),
        proposal=pose,
        yaw_explicit=True,
        attempted=tried,
        motion=motion,
        immediate=state,
        delivery=state,
        now=safe,
        final=safe,
    )


def public_perturbations(layout: geo.Layout) -> dict[str, tuple[geo.Execution, ...]]:
    """Public NPZM vectors. All dimensional quantities are invented here."""

    def quartet(
        p: float = 3.0, z: float = 2.5, m: float = 4.75
    ) -> tuple[geo.Execution, ...]:
        return (
            _execution(layout, "N", (2.875, 2.5, 0), (0.0625, 0, 0)),
            _execution(layout, "P", (p, 2.5, 0), (0.015625, 0.03125, 0.5)),
            _execution(layout, "Z", (z, 2.5, 0), (-0.015625, -0.03125, -0.5)),
            _execution(layout, "M", (m, 2.5, 0), (0.0078125, -0.015625, 1.0)),
        )

    base = quartet()

    def replace_m(
        pose: public.Pose, noise: public.Pose, **kw: str
    ) -> tuple[geo.Execution, ...]:
        return (*base[:3], _execution(layout, "M", pose, noise, **kw))

    turn = tuple(
        _execution(layout, name, (4.25, 2.5, yaw), (0, 0, delta))
        for name, yaw, delta in (
            ("N", 0, -1),
            ("P", 359, 2),
            ("Z", 0, 1),
            ("M", 90, -2),
        )
    )
    return {
        "stable": base,
        "rotation": turn,
        "wall_fallback": replace_m(
            (7.734375, 1.25, 90), (0, 0, -2), motion="fallback_bounds"
        ),
        "opening_fallback": replace_m(
            (2.28125, 2.5, 0), (-0.0625, 0, 0), motion="fallback_opening"
        ),
        "tie": quartet(m=3.5),
        "tie_z": quartet(z=4.875),
        "exchange": quartet(m=6.5),
        "flip": quartet(p=4.34375, m=5.34375),
        "finite_only": (
            _execution(layout, "N", (2.875, 2.5, 0), (0.0234375, 0, 0)),
            _execution(layout, "P", (3.0, 2.5, 0), (0, 0, 4)),
            *quartet(m=5.34375)[2:],
        ),
        "joint": replace_m((4.75, 2.75, 0), (0, 0, 0)),
        "unsafe_trial": quartet(p=2.25, z=2.375),
    }


def _members(layout: geo.Layout) -> tuple[str, str]:
    # Recover west/east identifiers from one-candidate registrations.
    return tuple(
        change(layout, candidates=(group,)).witnesses.members[0]
        for group in layout.candidates
    )


@pytest.mark.parametrize(
    "case,expected",
    [
        ("stable", "STABLE_LOCAL"),
        ("rotation", "STABLE_LOCAL"),
        ("wall_fallback", "FALLBACK"),
        ("opening_fallback", "FALLBACK"),
        ("tie", "NO_GAIN"),
        ("tie_z", "NO_GAIN"),
        ("exchange", "NO_GAIN"),
        ("flip", "UNSTABLE"),
        ("finite_only", "STABLE_LOCAL"),
        ("joint", "JOINT_OR_IMPLICIT"),
        ("unsafe_trial", "UNSTABLE"),
    ],
)
def test_geometry_shadow(case: str, expected: str) -> None:
    layout = public_layout()
    arms = public_perturbations(layout)[case]
    result = geo.shadow(layout, arms)
    assert (result.status, result.decision) == (expected, "NO_UPDATE")
    assert result == geo.Diagnostic.decode(result.encode())
    assert len(result.trials) <= 5
    assert all(r.safe for r in result.observed.rows)
    west, east = _members(layout)
    if case == "finite_only":
        # A joint perturbation unseen in E can remove the entire advantage
        # even inside the coordinate-wise ranges. Keep this outside shadow().
        offset = (0.0234375, 0, 4)
        assert offset not in {r.residual for r in result.trials}
        corner = tuple(_execution(layout, e.arm, e.proposal, offset) for e in arms)
        probe = geo.shadow(layout, corner)
        assert probe.status == "NO_GAIN"
        assert probe.observed.rows[3].slots == {west}
        assert probe.observed.rows[1].slots == {east}
        assert probe.observed.comparisons[0].relation == "incomparable"
    if case in ("stable", "rotation"):
        assert all(t.strict for t in (*result.trials, result.observed))
        assert result.observed.rows[-1].slots == {west, east}
        assert all(
            t.rows[1].slots == t.rows[2].slots == {east}
            for t in (*result.trials, result.observed)
        )
        if case == "stable":
            assert not result.field_sets_equal and len(result.trials) == 5
        else:
            assert result.field_sets_equal
            assert [t.residual[2] for t in result.trials] == [0, -1, 2, 1, -2]
    if case == "flip":
        assert result.observed.strict and result.trials[0].strict
        bad = next(t for t in result.trials if t.residual == (0.0625, 0.0, 0.0))
        assert bad.rows[-1].slots == {west} and bad.rows[1].slots == {west, east}
        assert bad.comparisons[0].relation == "subset"
        assert bad.comparisons[0].lost == (east,)
        assert bad.comparisons[1].relation == "incomparable"
    if case == "exchange":
        assert all(
            (d.gained, d.lost) == ((west,), (east,))
            for d in result.observed.comparisons
        )
    if case.endswith("fallback"):
        assert not result.trials
        kind = "bounds" if case == "wall_fallback" else "opening"
        assert {m.kind for m in result.attempted_checks[-1] if m.metres < 0} == {kind}
    if case == "unsafe_trial":
        assert result.observed.strict
        assert any(t.rows[1].slots is None for t in result.trials)
        assert any(t.comparisons[0].relation == "unknown" for t in result.trials)


def test_geometry_group_requires_second_part_and_known_post_state() -> None:
    layout = public_layout()
    snap = _snapshot(layout, (3.0, 3.5, 0))
    reading = geo.read_geometry(layout, snap)
    assert reading.slots == {_members(layout)[1]}
    assert {m.subject for r in reading.options for m in r.checks if m.metres < 0} == {
        "table"
    }
    extra = _rect("lamp", (0.25, 0.25), (6.75, 2.5, 0))
    more = change(
        snap, instances=(extra, *reversed(snap.instances)), state_sha=h("later")
    )
    with pytest.raises(ValueError, match="delta"):
        geo.read_geometry(layout, more)
    assert geo.read_geometry(layout, more, additions=(extra,)).slots == frozenset()
    assert (
        geo.read_geometry(
            layout, change(snap, instances=tuple(reversed(snap.instances)))
        )
        == reading
    )


@pytest.mark.parametrize(
    "pose,kind",
    [
        ((7.5, 1.25, 0), "bounds"),
        ((2.0, 2.5, 0), "opening"),
        ((4.0, 5.0, 0), "passage"),
        ((4.0, 0.5, 0), "collision"),
    ],
)
def test_geometry_invalid_pose_not_an_empty_control(
    pose: public.Pose, kind: str
) -> None:
    layout = public_layout()
    reading = geo.read_geometry(layout, _snapshot(layout, pose))
    assert reading.slots is None
    assert {m.kind for m in reading.checks if m.metres < 0} == {kind}


def test_geometry_quarter_turn_contact_and_separating_axis() -> None:
    layout = public_layout()
    for yaw in (90, -90, 450):
        assert geo.read_geometry(layout, _snapshot(layout, (7.75, 1.25, yaw))).safe
    # Upper-right AABB corner overlaps the seat. The rotated bench does not.
    read = geo.read_geometry(layout, _snapshot(layout, (4.0, 1.75, 45)))
    assert read.slots == set(layout.witnesses.members)
    assert (
        _members(layout)[0]
        not in geo.read_geometry(layout, _snapshot(layout, (4.0, 1.75, -45))).slots
    )


def test_geometry_frozen_inventory() -> None:
    layout = public_layout()
    assert geo.Layout.decode(layout.encode()) == layout
    west, east = layout.candidates
    wrap = (change(west[0], pose=(3.0, 2.5, 360.0)), west[1])
    many = change(layout, candidates=(west, wrap, east))
    assert (many.witnesses.generated, many.witnesses.unique) == (3, 2)
    assert many.witnesses.members == layout.witnesses.members
    with pytest.raises(ValueError, match="drift"):
        geo.read_geometry(many, _snapshot(layout, (4.0, 2.5, 0)))
    for bad in (
        (),
        (west[:1],),
        ((west[0], east[0]),),
        ((west[0], change(west[1], pose=west[0].pose)),),
    ):
        with pytest.raises(ValueError):
            change(layout, candidates=bad)
    with pytest.raises(ValueError, match="tilt"):
        change(west[1], pitch=0.1)
    with pytest.raises(ValueError, match="plane"):
        change(west[0], z=0.1)


def test_geometry_unbound_instance_rejected() -> None:
    layout = public_layout()
    snap = _snapshot(layout, (4.0, 2.5, 0))
    fixed, placed = snap.instances
    for wrong in (
        (placed,),
        (fixed, placed, placed),
        (fixed, change(placed, asset="other")),
        (fixed, change(placed, size=(0.25, 0.5))),
        (change(fixed, pose=(5.0, 5.0, 0)), placed),
    ):
        with pytest.raises(ValueError):
            geo.read_geometry(layout, change(snap, instances=wrong))


@pytest.mark.parametrize(
    "defect",
    [
        "replay",
        "controller",
        "unknown",
        "unobserved",
        "missing",
        "rebound",
        "inconsistent_state",
        "lie_about_fallback",
        "lie_about_attempt",
        "omitted",
    ],
)
def test_geometry_unsafe_attribution_never_survives(defect: str) -> None:
    layout = public_layout()
    n, p, z, m = public_perturbations(layout)["stable"]
    bad = {
        "replay": change(m, receipt_sha=p.receipt_sha),
        "controller": change(m, motion="controller"),
        "unknown": change(m, motion="unknown"),
        "unobserved": change(m, now=change(m.now, support=None)),
        "missing": change(m, delivery=None, final=None),
        "rebound": change(m, delivery=p.delivery),
        "inconsistent_state": change(
            m, immediate=change(m.immediate, state_sha=n.immediate.state_sha)
        ),
        "lie_about_fallback": change(m, motion="fallback_opening"),
        "lie_about_attempt": change(m, attempted=m.proposal),
        "omitted": change(m, yaw_explicit=False, proposal=(4.75, 2.5, 2)),
    }[defect]
    assert geo.shadow(layout, (n, p, z, bad)).status == "UNKNOWN"
    harmed = change(n, now=change(n.now, quantity=False))
    assert geo.shadow(layout, (harmed, p, z, bad)).status == "STOP_HARM"


def test_geometry_runtime_subject_and_delivery_identity() -> None:
    layout = public_layout()
    n, p, z, m = public_perturbations(layout)["stable"]
    fixed, placed = m.immediate.instances
    new = change(
        m.immediate,
        state_sha=h("runtime"),
        subject_id="new.id",
        instances=(change(placed, key="new.id"), fixed),
    )
    before = geo.read_geometry(layout, m.immediate)
    after = geo.read_geometry(layout, new)
    assert (before.pose, before.slots) == (after.pose, after.slots)
    # The geometry is unchanged, but the evidence must retain the actual ID.
    assert {r.subject for r in after.checks} == {"new.id"}
    assert all(any(row.against == "new.id" for row in o.checks) for o in after.options)
    assert before.encode().replace(b'"bench"', b'"new.id"') == after.encode()
    with pytest.raises(ValueError, match="wrong target"):
        geo.read_geometry(layout, change(new, subject_id="unseen"))
    swapped = geo.shadow(layout, (n, p, z, change(m, delivery=new)))
    assert swapped.status == "UNKNOWN" and "M.instance_changed" in swapped.issues
    renamed = geo.shadow(layout, (n, p, z, change(m, immediate=new, delivery=new)))
    assert renamed.status == "UNKNOWN" and "unmatched_instance" in renamed.issues
    moved = change(m, delivery=_snapshot(layout, (4.75, 5.0, 0)))
    assert geo.shadow(layout, (n, p, z, moved)).status == "STOP_HARM"


def test_geometry_implicit_yaw_unknown_origin_and_protected_harm() -> None:
    layout = public_layout()
    n, p, z, m = public_perturbations(layout)["rotation"]
    assert (
        geo.shadow(layout, (n, p, change(z, yaw_explicit=False), m)).status
        == "JOINT_OR_IMPLICIT"
    )
    assert (
        geo.shadow(
            layout, (n, p, z, change(m, final=change(m.final, passage=False)))
        ).status
        == "STOP_HARM"
    )
    with pytest.raises(ValueError, match="NPZM"):
        geo.shadow(layout, (p, n, z, m))


def test_geometry_recomputed_no_noise_and_zero_slot_case() -> None:
    layout = public_layout()
    rows = public_perturbations(layout)["stable"]
    zero = tuple(_execution(layout, e.arm, e.proposal, (0, 0, 0)) for e in rows)
    result = geo.shadow(layout, zero)
    assert len(result.trials) == 1 and result.field_sets_equal
    assert result.status == "STABLE_LOCAL" and result.decision == "NO_UPDATE"
    narrowed = change(layout, candidates=(layout.candidates[0],))
    assert (
        geo.read_geometry(narrowed, _snapshot(narrowed, (3.0, 2.5, 0))).slots
        == frozenset()
    )


def native_quartet(keep_all: bool) -> tuple[geo.Layout, tuple[geo.Execution, ...]]:
    """Two controls occupy W and E. X fits in all four arms."""
    base = public_layout()
    groups = tuple(
        (
            _rect("seat", (0.75, 0.75), (x, 2.5, 0)),
            _rect("table", (0.5, 0.5), (x, 3.5, 0)),
        )
        for x in (3.0, 4.0, 7.25)
    )
    layout = change(base, candidates=groups)
    arms = tuple(
        _execution(layout, a, (x, 2.5, 0), (0, 0, 0))
        for a, x in zip(
            "NPZM", (5.625, 3.25, 3.75, 5.625 if keep_all else 2.5), strict=True
        )
    )
    return layout, arms


@pytest.mark.parametrize("keep_all", [False, True])
def test_native_quartet(keep_all: bool) -> None:
    layout, arms = native_quartet(keep_all)
    result = geo.shadow(layout, arms)
    w, e, x = (
        change(layout, candidates=(g,)).witnesses.members[0] for g in layout.candidates
    )
    assert [r.slots for r in result.observed.rows] == [
        {w, e, x},
        {x},
        {x},
        {w, e, x} if keep_all else {e, x},
    ]
    assert result.observed.strict is keep_all
    assert result.status == ("STABLE_LOCAL" if keep_all else "TRADEOFF")
    assert result.decision == "NO_UPDATE"
    for reading in (result.observed, *result.trials):
        native, p, z = reading.differences
        assert (native.control, p.control, z.control) == ("N", "P", "Z")
        assert native.gained == () and native.lost == (() if keep_all else (w,))
        assert native.loss == ("none" if keep_all else "partial")
        assert all(
            set(d.gained) == ({w, e} if keep_all else {e}) and not d.lost
            for d in (p, z)
        )
        assert reading.strict is keep_all


def residual_box(
    layout: geo.Layout,
    lower: public.Pose = (-0.09, -0.09, -3.0),
    upper: public.Pose = (0.09, 0.09, 3.0),
) -> geo.ResidualBox:
    """Synthetic bounds for counterexamples only, not a model of the noise tail."""
    return geo.ResidualBox(
        layout_sha=layout.pin, lower=lower, upper=upper, pivot="footprint_center"
    )


def test_native_loss_under_shared_perturbation() -> None:
    layout, (n, p, z, _) = native_quartet(True)
    p = _execution(layout, "P", p.proposal, (-0.1875, 0, 0))
    m = _execution(layout, "M", (5.5, 2.5, 0), (0, 0, 0))
    report = geo.shadow(layout, (n, p, z, m))
    assert report.observed.strict and report.status == "UNSTABLE"
    trial = report.trials[-1]
    assert trial.differences[0].loss == "partial"
    assert all(d.relation == "superset" for d in trial.comparisons)
    assert not trial.strict


def test_native_empty_exchange_and_unknown_are_distinct() -> None:
    layout = public_layout()
    cases = public_perturbations(layout)
    exchange = geo.shadow(layout, cases["exchange"]).observed
    assert all(d.loss == "exchange" for d in exchange.differences)
    east = change(layout, candidates=layout.candidates[1:])
    arms = tuple(
        _execution(east, e.arm, e.proposal, (0, 0, 0)) for e in cases["exchange"]
    )
    last = geo.shadow(east, arms)
    assert last.status == "NO_GAIN" and all(
        d.loss == "last" for d in last.observed.differences
    )
    unsafe = _execution(east, "N", (1.0, 2.5, 0), (0, 0, 0))
    bad = geo.shadow(east, (unsafe, *arms[1:]))
    assert bad.status == "STOP_HARM" and bad.observed.differences[0].loss == "unknown"
    assert not bad.observed.strict


@pytest.mark.parametrize(
    "case,low,high,observed_mm,wide_mm",
    [
        (
            "stable",
            (-0.015625, -0.03125, -0.5),
            (0.0625, 0.03125, 1.0),
            208.839,
            68.756,
        ),
        ("rotation", (0, 0, -2), (0, 0, 2), 89.021, -56.244),
        (
            "finite_only",
            (-0.015625, -0.03125, -0.5),
            (0.0234375, 0, 4.0),
            -45.313,
            -149.994,
        ),
    ],
)
def test_continuous_margin(
    case: str, low: public.Pose, high: public.Pose, observed_mm: float, wide_mm: float
) -> None:
    layout = public_layout()
    arms = public_perturbations(layout)[case]
    for box, mm in [
        (residual_box(layout, low, high), observed_mm),
        (residual_box(layout), wide_mm),
    ]:
        result = geo.check_envelope(layout, arms, box)
        assert result.point.status == "STABLE_LOCAL" and result.decision == "NO_UPDATE"
        assert result.strict is (True if mm > 0 else None)
        assert 1000 * min(a.slack_m for a in result.margins) == pytest.approx(
            mm, abs=0.001
        )
        assert result.roundoff_m > 0
        assert geo.Envelope.decode(result.encode()) == result
        if mm < 0:
            assert any(reason.endswith(".group_margin") for reason in result.issues)
        if case == "finite_only" and mm == wide_mm:
            assert "P.outside_bounds" in result.issues


@pytest.mark.parametrize("keep_all", [True, False])
def test_envelope_distinguishes_certified_tradeoff(keep_all: bool) -> None:
    layout, arms = native_quartet(keep_all)
    prove = geo.check_envelope(
        layout, arms, residual_box(layout, (-0.01, -0.01, -0.1), (0.01, 0.01, 0.1))
    )
    assert prove.strict is keep_all and not prove.issues
    assert prove.decision == "NO_UPDATE"


def test_residual_interval_is_explicit_and_circular() -> None:
    layout = public_layout()
    b = residual_box(layout, (0, 0, 179), (0, 0, 181))
    assert b.covers((0, 0, 359), (0, 0, 178))
    assert b.covers((0, 0, 1), (0, 0, 180))
    assert not b.covers((0, 0, 359), (0, 0, 181))
    assert not b.covers((0, 0, 0), (0, 0, 0))
    assert residual_box(layout).covers((0, 0, 359), (0, 0, 1))
    for lo, hi in [
        ((0.1, 0, 0), (0, 0, 0)),
        ((0, 0, 0), (0, 0, 361)),
        ((0, 0, 0), (0, 0, float("inf"))),
    ]:
        with pytest.raises(ValueError):
            residual_box(layout, lo, hi)


def test_envelope_requires_coverage_and_registration() -> None:
    layout = public_layout()
    arms = public_perturbations(layout)["stable"]
    box = residual_box(layout)
    for value, issue in (
        (None, "missing_bounds"),
        (change(box, layout_sha=h("wrong")), "layout_mismatch"),
        (change(box, pivot=None), "unsupported_pivot"),
        (change(box, pivot="other"), "unsupported_pivot"),
        (change(box, upper=(0.06249, 0.09, 3)), "N.outside_bounds"),
    ):
        r = geo.check_envelope(layout, arms, value)
        assert r.point.observed.strict and r.strict is None and issue in r.issues
        assert r.decision == "NO_UPDATE"
    outside = geo.check_envelope(
        layout, arms, residual_box(layout, (0, 0, 0), (0, 0, 0))
    )
    assert min(a.slack_m for a in outside.margins) > 0 and outside.strict is None


def test_envelope_requires_valid_pair_and_hard_guards() -> None:
    layout = public_layout()
    cases = public_perturbations(layout)
    n, p, z, m = cases["stable"]
    interrupted = change(m, delivery=None)
    harmed = change(n, now=change(n.now, collision=False))
    for arms, status in [
        (cases["opening_fallback"], "FALLBACK"),
        ((n, p, z, interrupted), "UNKNOWN"),
        ((harmed, p, z, interrupted), "STOP_HARM"),
        ((n, p, z, change(m, motion="controller")), "UNKNOWN"),
    ]:
        r = geo.check_envelope(layout, arms, residual_box(layout))
        assert status in r.issues and not r.margins and r.strict is None
    unsafe = geo.check_envelope(layout, cases["unsafe_trial"], residual_box(layout))
    assert "P.hard_margin" in unsafe.issues
    assert unsafe.strict is None and unsafe.point.status == "UNSTABLE"


def test_envelope_contact_never_counts_as_positive_slack() -> None:
    layout = public_layout()
    near = _execution(layout, "N", (2.25, 2.5, 0), (0, 0, 0))
    _, p, z, m = public_perturbations(layout)["stable"]
    arms = (
        near,
        *(_execution(layout, e.arm, e.proposal, (0, 0, 0)) for e in (p, z, m)),
    )
    r = geo.check_envelope(layout, arms, residual_box(layout, (0, 0, 0), (0, 0, 0)))
    assert r.point.observed.rows[0].safe and r.margins[0].hard_m == 0
    assert r.strict is None and "N.hard_margin" in r.issues


def test_envelope_only_the_table_blocks_one_complete_group() -> None:
    layout = public_layout()
    west, east = _members(layout)
    arms = tuple(
        _execution(layout, a, (x, 3.50, 0), (0, 0, 0))
        for a, x in zip("NPZM", (3.0, 3.0, 2.875, 4.75), strict=True)
    )
    proof = geo.check_envelope(layout, arms, residual_box(layout))
    assert proof.strict is True
    assert proof.point.observed.rows[1].slots == {east}
    assert {
        c.subject
        for w in proof.point.observed.rows[1].options
        for c in w.checks
        if c.metres < 0
    } == {"table"}
    assert dict(proof.margins[1].groups_m)[west] < -proof.rho_m
    assert dict(proof.margins[3].groups_m)[west] > proof.rho_m


def test_envelope_does_not_promote_joint_proposals_or_expand_static_contacts() -> None:
    layout = public_layout()
    joint = geo.check_envelope(
        layout, public_perturbations(layout)["joint"], residual_box(layout)
    )
    assert joint.point.status == "JOINT_OR_IMPLICIT" and joint.decision == "NO_UPDATE"
    touching = change(layout, fixed=(_rect("rack", (1.0, 0.5), (4.0, 0.25, 0)),))
    r = geo.check_envelope(
        touching, public_perturbations(touching)["stable"], residual_box(touching)
    )
    assert "static_clearance_unresolved" in r.issues and r.strict is None
    assert r.point.observed.strict


def test_envelope_no_claim_on_one_ulp_contact_or_huge_box() -> None:
    layout = public_layout()
    _, p, z, m = public_perturbations(layout)["stable"]
    n = _execution(layout, "N", (2.2500000000000004, 2.5, 0), (0, 0, 0))
    arms = (n, *(_execution(layout, e.arm, e.proposal, (0, 0, 0)) for e in (p, z, m)))
    result = geo.check_envelope(
        layout, arms, residual_box(layout, (0, 0, 0), (0, 0, 0))
    )
    assert 0 < result.margins[0].hard_m < result.roundoff_m
    assert "N.hard_margin" in result.issues and result.strict is None
    huge = geo.check_envelope(
        layout, arms, residual_box(layout, (-1e200, 0, 0), (1e200, 0, 0))
    )
    assert "numeric_range" in huge.issues and huge.strict is None


# Public fixed-grid examples. Each alternative needs both pieces simultaneously.
def _grid_bay(**changes: object) -> geo.GridLayout:
    groups = tuple(
        (
            _rect("stool", (0.2, 0.2), (x, 0.5, 0)),
            _rect("shelf", (0.2, 0.2), (x, 0.8, 0)),
        )
        for x in (0.5, 1.5)
    )
    values = {
        "reader": "axis-grid.v1",
        "ticks_per_metre": 10000,
        "room": (2.0, 1.0),
        "pre_sha": h("empty bay"),
        "frame_sha": h("bay axes"),
        "obligation_sha": h("stool and shelf together"),
        "fixed": (),
        "openings": (),
        "passages": (),
        "required": tuple(b.part for b in groups[0]),
        "target": _rect("bin", (0.2, 0.2), (1.0, 0.5, 0)).part,
        "candidates": groups,
    }
    return geo.GridLayout.model_validate({**values, **changes})


def _grid_frame(
    layout: geo.GridLayout, x: float, y: float = 0.5, angle: float = 0.0
) -> geo.Snapshot:
    item = _rect("bin", layout.target.size, (x, y, angle))
    return geo.Snapshot(
        layout_sha=layout.pin,
        subject_id=item.key,
        state_sha=h(layout.encode() + item.encode()),
        instances=(*layout.fixed, item),
    )


def test_grid_preserves_contact_at_the_wall_and_both_parts() -> None:
    layout = _grid_bay()
    for x, y in ((0.7, 0.5), (0.7, 0.8), (1.3, 0.5), (1.0, 0.9)):
        r = geo.read_geometry(layout, _grid_frame(layout, x, y))
        assert r.safe and r.slots == set(layout.witnesses.members)
        assert any(
            m.metres == 0
            for checks in (r.checks, *(opt.checks for opt in r.options))
            for m in checks
        )


@pytest.mark.parametrize("y", [0.5, 0.8])
@pytest.mark.parametrize("ticks", [-1, 0, 1])
def test_grid_signed_gap_for_either_required_part(y: float, ticks: int) -> None:
    layout = _grid_bay()
    frame = _grid_frame(layout, (7000 + ticks) / 10000, y)
    r = geo.read_geometry(layout, frame)
    assert r.safe and r.slots is not None
    assert len(r.slots) == (1 if ticks < 0 else 2)
    west = change(layout, candidates=layout.candidates[:1]).witnesses.members[0]
    option = next(row for row in r.options if row.key == west)
    assert min(m.metres for m in option.checks) == ticks / 10000
    assert (west in r.slots) == (ticks >= 0)


@pytest.mark.parametrize("area", ["fixed", "openings", "passages"])
def test_grid_obstacle_and_pre_action_contacts(area: str) -> None:
    gate = _rect("divider", (0.2, 0.2), (0.7, 0.5, 0))
    layout = _grid_bay(**{area: (gate,)})
    r = geo.read_geometry(layout, _grid_frame(layout, 0.9))
    assert r.safe and r.slots == set(layout.witnesses.members)
    assert geo.read_geometry(layout, _grid_frame(layout, 0.8999)).slots is None
    bad = change(gate, pose=(0.6999, 0.5, 0))
    with pytest.raises(ValueError, match="infeasible pre-action"):
        _grid_bay(**{area: (bad,)})


def test_grid_disjoint_and_touching_additions() -> None:
    g = _grid_bay()
    frame = _grid_frame(g, 1.0)
    for x, size in [(0.7, 2), (0.6999, 1)]:
        other = _rect("other", (0.2, 0.2), (x, 0.5, 0))
        later = change(
            frame, instances=(*frame.instances, other), state_sha=h(other.encode())
        )
        with pytest.raises(ValueError, match="delta"):
            geo.read_geometry(g, later)
        result = geo.read_geometry(g, later, additions=(other,))
        assert result.slots is not None and len(result.slots) == size


@pytest.mark.parametrize("yaw", [90, 450, -90])
def test_grid_odd_width_and_quarter_turns(yaw: int) -> None:
    g = _grid_bay()
    layout = change(g, target=change(g.target, size=(0.2001, 0.1)))
    row = geo.read_geometry(layout, _grid_frame(layout, 0.65, angle=yaw))
    assert row.slots == set(layout.witnesses.members)
    r = geo.read_geometry(layout, _grid_frame(layout, 0.7, angle=360))
    assert min(m.metres for o in r.options for m in o.checks) == -0.00005
    assert len(r.slots or ()) == 1


@pytest.mark.parametrize("ticks", [0, -1, True, 1.5, 10**9 + 1])
def test_grid_reject_invalid_scale(ticks: object) -> None:
    with pytest.raises(ValueError):
        _grid_bay(ticks_per_metre=ticks)


def test_grid_reject_ambiguous_registration_and_input() -> None:
    g = _grid_bay()
    assert geo.GridLayout.decode(g.encode()) == g
    precise = change(g, ticks_per_metre=100000)
    assert precise.pin != g.pin
    assert precise.witnesses.tolerance_sha != g.witnesses.tolerance_sha
    assert g.witnesses.members == precise.witnesses.members
    frame = _grid_frame(g, 0.7)
    with pytest.raises(ValueError, match="drift"):
        geo.read_geometry(precise, frame)
    with pytest.raises(ValueError, match="axis-aligned"):
        geo.read_geometry(g, _grid_frame(g, 0.7, angle=89.999999))
    with pytest.raises(ValueError, match="axis-aligned"):
        change(g, fixed=(_rect("tilted", (0.2, 0.2), (1.0, 0.1, 45)),))
    with pytest.raises(ValueError, match="off-grid"):
        geo.read_geometry(g, _grid_frame(g, 0.6999999999999998))
    with pytest.raises(ValueError, match="off-grid"):
        change(g, target=change(g.target, size=(0.20001, 0.1)))
    with pytest.raises(ValueError, match="resolution"):
        change(g, room=(1e15, 1.0))
    with pytest.raises(ValueError):
        geo.Layout.decode(g.encode())
    with pytest.raises(ValueError):
        geo.GridLayout.decode(public_layout().encode())
    with pytest.raises(ValueError):
        geo.shadow(g, ())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "native_x,matched_x,loss,gained,lost,strict",
    [
        (0.5, 0.7, "none", 1, 0, True),
        (0.7, 0.7, "none", 0, 0, True),
        (0.7, 0.5, "partial", 0, 1, False),
        (0.5, 1.5, "exchange", 1, 1, False),
        (0.7, 0.0, "unknown", 0, 0, False),
    ],
)
def test_grid_complete_deltas(
    native_x: float, matched_x: float, loss: str, gained: int, lost: int, strict: bool
) -> None:
    g = _grid_bay()
    row = geo.compare_grid(
        g,
        native=_grid_frame(g, native_x),
        fixed=_grid_frame(g, 0.5),
        unrelated=_grid_frame(g, 1.5),
        matched=_grid_frame(g, matched_x),
    )
    n, p, z = row.differences
    assert (n.control, p.control, z.control) == ("N", "P", "Z")
    assert (n.loss, len(n.gained), len(n.lost)) == (loss, gained, lost)
    assert row.strict is strict
    m = row.rows[-1].slots
    for base, d in zip(row.rows[:3], row.differences, strict=True):
        if m is None:
            assert d.relation == d.loss == "unknown"
        else:
            assert base.slots is not None
            assert set(d.lost) == base.slots - m
            assert set(d.gained) == m - base.slots


def test_grid_empty_and_missing_do_not_collapse() -> None:
    g = _grid_bay()
    one = change(g, candidates=g.candidates[:1])
    full = _grid_frame(one, 0.7)
    none = _grid_frame(one, 0.5)
    row = geo.compare_grid(one, native=full, fixed=full, unrelated=full, matched=none)
    assert row.rows[-1].slots == frozenset()
    assert all(d.loss == "last" for d in row.differences)
    for bad in (
        change(none, state_sha=full.state_sha),
        change(none, state_sha=one.pre_sha),
    ):
        with pytest.raises(ValueError, match="state conflict"):
            geo.compare_grid(one, native=full, fixed=full, unrelated=full, matched=bad)
    renamed = change(
        none, subject_id="other", instances=(change(none.instances[0], key="other"),)
    )
    with pytest.raises(ValueError, match="unmatched grid instance"):
        geo.compare_grid(one, native=full, fixed=full, unrelated=full, matched=renamed)
    with pytest.raises(ValueError, match="wrong target"):
        geo.compare_grid(
            one,
            native=full,
            fixed=full,
            unrelated=full,
            matched=change(none, instances=()),
        )
