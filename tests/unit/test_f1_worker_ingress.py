"""F2 synthetic ingress contracts. No checkpoint, platform or production fixtures."""

from unittest.mock import Mock, patch

import pytest

from scenesmith.scene_expert.qwen4 import bf16_ingress as gate
from scenesmith.scene_expert.qwen4 import bf16_runtime as rt
from scenesmith.scene_expert.qwen4 import native_signal as signal
from scenesmith.scene_expert.qwen4.contract import EFFECTIVE_SHA, TEMPLATE_SHA, sha
from scenesmith.scene_expert.qwen4.native_attribution import Audit
from scenesmith.scene_expert.qwen4.native_replay import Transition


def pin(i: int) -> str:
    return sha(str(i).encode())


def registration() -> gate.Registration:
    """Make a Q8 history record with a separate BF16 receiver."""
    rx = rt.Receiver(
        precision="BF16",
        parent=rt.INDEX_SHA,
        adapter=pin(1),
        policy=pin(2),
        runtime=pin(3),
        processor=rt.PROCESSOR_PIN,
        template=EFFECTIVE_SHA,
        tools=pin(4),
    )
    pre = gate.Target(
        role=rt.DESIGNER,
        stage="furniture",
        phase="request_initial_design",
        policy_sha=rx.policy,
        tools_sha=rx.tools,
        tool_order=tuple(map(str, range(13))),
        template_sha=EFFECTIVE_SHA,
        history_sha=pin(5),
        images=(pin(6), pin(7)),
        scene_version=1,
        instances_sha=pin(8),
    )
    arms = tuple(
        gate.Render(
            arm=arm,
            wire_sha=pin(10 + i),
            layout_sha=pin(20 + i),
            effective_length=length,
        )
        for i, (arm, length) in enumerate(
            zip("NPZM", (100, 130, 159, 159), strict=True)
        )
    )
    return gate.Registration(
        domain=gate.DOMAIN,
        donor_precision="Q8",
        donor_policy=pin(0),
        templates=gate.Templates(file_sha=TEMPLATE_SHA, effective_sha=EFFECTIVE_SHA),
        receiver=rx,
        target=pre,
        renders=arms,
    )


def test_template_order() -> None:
    item = registration()
    raw = item.model_dump_json().encode()
    gate.Registration.from_bytes(raw).check(sha(raw))
    with pytest.raises(ValueError):
        gate.Templates(file_sha=EFFECTIVE_SHA, effective_sha=TEMPLATE_SHA)
    with pytest.raises(ValueError, match="template file"):
        gate.Templates.measure(b"\n")
    with pytest.raises(ValueError, match="noncanonical"):
        gate.Registration.from_bytes(raw + b" ")


@pytest.mark.parametrize(
    ("part", "field", "bad"),
    [
        ("target", "role", "furniture.planner"),
        ("target", "role", "furniture.critic"),
        ("target", "template_sha", TEMPLATE_SHA),
        ("target", "tools_sha", pin(80)),
        ("target", "policy_sha", pin(81)),
        ("target", "scene_version", 2),
        ("target", "instances_sha", pin(82)),
        ("target", "history_sha", pin(83)),
        ("target", "images", (pin(7), pin(6))),
        ("target", "images", (pin(6), pin(9))),
        ("target", "tool_order", tuple(map(str, reversed(range(13))))),
        ("receiver", "precision", "Q8"),
        ("receiver", "template", TEMPLATE_SHA),
        ("receiver", "processor", pin(90)),
        ("receiver", "adapter", pin(91)),
        ("receiver", "runtime", pin(92)),
        ("receiver", "policy", pin(93)),
        ("templates", "file_sha", EFFECTIVE_SHA),
        ("templates", "effective_sha", TEMPLATE_SHA),
    ],
)
def test_edited_registration(part: str, field: str, bad: object) -> None:
    original = registration()
    change = getattr(original, part).model_copy(update={field: bad})
    with pytest.raises(ValueError):
        original.model_copy(update={part: change}).check(
            sha(original.model_dump_json().encode())
        )


def test_arms_and_policy_alias() -> None:
    original = registration()
    n, p, z, m = original.renders
    for change in (
        {"domain": "production"},
        {"donor_policy": original.receiver.policy},
        {"renders": (n, p, m, z)},
        {"renders": (n, p, z, z)},
        {"renders": (n, p, z, m.model_copy(update={"effective_length": 158}))},
        {"renders": (n, p, z, m.model_copy(update={"wire_sha": z.wire_sha}))},
    ):
        with pytest.raises(ValueError):
            original.model_copy(update=change).validate_arms()


def test_stages_are_not_interchangeable() -> None:
    step = Transition(
        call_id=pin(1),
        original="raw",
        dispatched="raw",
        default_yaw=False,
        before=(),
        after=(),
        version=2,
    )
    readers = (pin(2), pin(3))
    snap = gate.Snapshot(
        stage="immediate",
        request=step.call_id,
        version=2,
        instances=(),
        readers=readers,
    )
    snap.verify("immediate", step, readers)
    for change in (
        {"stage": "delivery"},
        {"request": pin(4)},
        {"version": 1},
        {"readers": readers[::-1]},
        {"readers": (pin(2), pin(2))},
    ):
        with pytest.raises(ValueError):
            snap.model_copy(update=change).verify("immediate", step, readers)


def test_replay_alone_has_no_reader_or_delivery() -> None:
    action = signal.Action(None, None, None, None, None)
    clean = Audit(
        unchanged=True, replayed=True, fallback="none", rewrite=False, candidates=(2,)
    )
    with (
        patch.object(signal.attr, "audit", return_value=clean),
        patch.object(signal, "_inputs", side_effect=AssertionError),
        patch.object(signal, "_measure", side_effect=AssertionError),
    ):
        result = signal.check_action(action, domain=signal.DOMAIN)
        assert result["status"] == "ATTRIBUTED" and result["delivery_safe"] is None
        assert result["forwards"] == 0 and result["trainable"] == 0
        assert (
            signal.probe(action, None, None, None, domain=signal.DOMAIN)["status"]
            == "UNKNOWN"
        )


def test_refuse_production_before_opening() -> None:
    load = Mock(side_effect=AssertionError)
    for domain in ("production", "f1_r", signal.DOMAIN, "f1_update", ""):
        with pytest.raises(ValueError, match="synthetic fixtures only"):
            gate.inspect_fixture(
                None,
                None,
                None,
                None,
                None,
                domain=domain,
                load_fake=load,
                deadline=1.0,
            )
    load.assert_not_called()
