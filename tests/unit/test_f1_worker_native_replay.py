"""Native SDK callbacks on self-made rectangular geometry. All tests are offline CPU."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from scenesmith.scene_expert.qwen4 import binding_v2 as b, native_history as nh
from scenesmith.scene_expert.qwen4 import native_attribution as side
from scenesmith.scene_expert.qwen4.contract import digest, sha
from scenesmith.scene_expert.qwen4.native_replay import (
    Asset,
    Journal,
    Replay,
    Settings,
    Transition,
    implementation,
)
from tests.unit.test_f1_worker import processor_root
from tests.unit.test_f1_worker_long_visit import Visit, _save


def settings() -> Settings:
    """A rectangle with an open south passage, three elevated asset origins and real noise."""
    return Settings(
        implementation=implementation(),
        length=22.0,
        width=22.0,
        openings=(("south", (0.0, -11.0, 0.0), 1.4),),
        floor_tolerance=0.03,
        wall_tolerance=0.02,
        xy_std=0.03,
        yaw_std=1.0,
        assets=tuple(
            Asset(name=s, lower=(-0.3, -0.3, -0.4), upper=(0.3, 0.3, 0.4))
            for s in ("desk", "chair", "lamp")
        ),
    )


def _reply(proposal: str) -> bytes:
    fields = "".join(
        f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in json.loads(proposal).items()
    )
    return (
        f"</think>\n<tool_call>\n<function={nh.ADD}>\n"
        + fields
        + "</function>\n</tool_call><|im_end|>"
    ).encode()


def _controls(cap: nh.NativeInput, source: b.FrozenSource) -> dict:
    reasons = {}
    journal = cap.journal
    first, second = journal.writes

    def check(label, expected, sample):
        with pytest.raises(ValueError, match=expected) as error:
            sample.project(source.control, source.card)
        reasons[label] = str(error.value)

    def write(label, expected, **edits):
        j = journal.model_copy(update={"writes": (first.model_copy(update=edits), second)})
        check(label, expected, replace(cap, journal=j))

    def edit_message(label, expected, pos, edit):
        body = json.loads(cap.wire)
        message = body["messages"][pos]
        edit(message)
        events = list(cap.ledger.events)
        i = (pos - 2) // 2
        change = {"turn_sha" if pos % 2 == 0 else "result_sha": digest(message)}
        events[i] = replace(events[i], **change)
        check(
            label,
            expected,
            replace(
                cap,
                wire=json.dumps(body).encode(),
                ledger=replace(cap.ledger, events=tuple(events)),
            ),
        )

    def alter_result(message, field, value):
        result = json.loads(message["content"])
        result.update({field: value})
        message["content"] = json.dumps(result)

    write("skipped version", "native version", version=3)
    write("wrong callback", "native callback", call_id="other")
    write("default mask", "default mask", default_yaw=True)
    write("foreign pre-state", "native pre-state", before=second.after)
    (obj,) = first.after
    write(
        "wrong instance", "native post-state", after=(obj.model_copy(update={"identity": "other"}),)
    )
    write("wrong asset", "native post-state", after=(obj.model_copy(update={"asset": "chair"}),))
    for index in (0, 3, 11):
        matrix = list(obj.matrix)
        matrix[index] += 1e-9
        write(
            "matrix " + str(index),
            "native post-state",
            after=(obj.model_copy(update={"matrix": tuple(matrix)}),),
        )
    check(
        "missing callback",
        "missing native transition",
        replace(cap, journal=journal.model_copy(update={"writes": (first,)})),
    )
    for key, value, reason in (
        ("xy_std", 0.029, "native result"),
        ("yaw_std", 2.0, "native result"),
        ("floor_tolerance", 0.5, "native result"),
        ("implementation", "0" * 64, "implementation drift"),
    ):
        cfg = journal.settings.model_copy(update={key: value})
        check(key, reason, replace(cap, journal=journal.model_copy(update={"settings": cfg})))
    edit_message(
        "changed answer",
        "native callback",
        6,
        lambda m: m["tool_calls"][0]["function"].update(arguments=first.original + " "),
    )
    edit_message(
        "foreign object id", "native result", 7, lambda m: alter_result(m, "object_id", "other")
    )
    edit_message("altered roster", "native catalog", 3, lambda m: alter_result(m, "count", 4))
    pose = json.loads(json.loads(cap.wire)["messages"][7]["content"])["position"]
    edit_message(
        "tiny shift",
        "native result",
        7,
        lambda m: alter_result(m, "position", {**pose, "x": pose["x"] + 1e-10}),
    )
    changed = json.dumps({**json.loads(first.dispatched), "x": 1.251})
    events = list(cap.ledger.events)
    events[2] = replace(events[2], arguments=changed)
    j = journal.model_copy(
        update={"writes": (first.model_copy(update={"dispatched": changed}), second)}
    )
    check(
        "dispatcher rewrite",
        "executor rewrite",
        replace(cap, ledger=replace(cap.ledger, events=tuple(events)), journal=j),
    )
    return reasons


def test_replay(processor_root: Path, tmp_path: Path) -> None:
    """Keep 3/5/7 in one visit, use the third ADD only as a supervision check."""
    cfg = settings()
    runtime = Replay(cfg)
    visit = Visit()
    roster = runtime.tools._list_available_assets_impl()
    visit.messages[3]["content"] = roster
    visit.events[0] = replace(visit.events[0], result_sha=digest(visit.messages[3]))
    moves = (
        '{"asset_id":"desk", "x":1.25, "y":-1.3, "yaw":35.5}',
        '{"asset_id":"lamp", "x":-2.5, "y":0.2}',
        '{"asset_id":"chair", "x":4.5, "y":3.2, "yaw":3}',
    )
    writes = []
    vocab = b.FrozenVocabulary(processor_root)
    report = []
    for turn, raw in zip((3, 5, 7), moves, strict=True):
        d = tmp_path / str(turn)
        d.mkdir()
        cap = replace(
            visit.snapshot(),
            journal=Journal(settings=cfg, catalog=digest(json.loads(roster)), writes=tuple(writes)),
        )
        (d / "sdk.json").write_bytes(cap.wire)
        (d / "journal.json").write_text(cap.journal.model_dump_json())
        _save(d / "ledger.json", asdict(cap.ledger))
        source, history = cap.project(visit.empty.control, visit.empty.card)
        assert len(history) == turn - 1
        arms = {}
        for arm, view in zip(
            "PZM", b.prepare_views(processor_root, source, source.pin()), strict=True
        ):
            spans = nh.receipt_ranges(vocab, view, source)
            assert len(spans) == turn - 1 and sum(x is None for x in view.prompt) == 4608
            arms[arm] = dict(tokens=view.prompt, receipts=spans, pixels=view.layout.pixels_sha)
            (d / (arm + ".txt")).write_bytes(view.wire)
        assert len({x["pixels"] for x in arms.values()}) == 1
        _save(d / "mapping.json", arms)
        if turn == 7:
            _save(tmp_path / "negative.json", _controls(cap, source))
        cid = f"visit-{turn}"
        result, step = runtime.invoke(cid, raw)
        writes.append(step)
        # Independently replay the current transition, including the last sampled state.
        verifier = Replay(cfg)
        for old, event in zip(writes[:-1], visit.messages[7::4], strict=True):
            verifier.verify(
                old, old.call_id, old.original, old.dispatched, event["content"], old.version
            )
        verifier.verify(step, cid, raw, raw, result, step.version)
        reply = _reply(raw)
        pin = sha(reply)
        execution = nh.Execution(pin, raw, result)
        with pytest.raises(
            ValueError, match="missing explicit field" if step.default_yaw else "executed pose"
        ) as err:
            execution.check(pin, reply, tuple(a.name for a in cfg.assets))
        _save(
            d / "action.json",
            dict(
                proposal=raw,
                reply=reply.decode(),
                result=result,
                transition=step.model_dump(),
                reason=str(err.value),
                supervised=[],
            ),
        )
        report.append(
            dict(
                turn=turn,
                reason=str(err.value),
                lengths={k: len(v["tokens"]) for k, v in arms.items()},
            )
        )
        visit.advance(execution)
    _save(tmp_path / "report.json", report)


def _prefix(cfg: Settings) -> nh.NativeInput:
    visit = Visit()
    roster = Replay(cfg).tools._list_available_assets_impl()
    visit.messages[3]["content"] = roster
    visit.events[0] = replace(visit.events[0], result_sha=digest(visit.messages[3]))
    journal = Journal(settings=cfg, catalog=digest(json.loads(roster)), writes=())
    return replace(visit.snapshot(), journal=journal)


def _fixture(request: str, proposal: str) -> side.Sample:
    # A nonempty sentinel distinguishes rejection from vacuous empty-mask success.
    # These are unit vectors, never measured student positions.
    raw = _reply(proposal)
    return side.Sample(request, digest([request, sha(raw)]), raw, ((0, 19, "x", 2),), (0,))


def test_boundary_fallback(tmp_path: Path) -> None:
    """A full bounding box or an open passage can veto a noisy transform."""
    from pydrake.all import RigidTransform

    from scenesmith.agent_utils.placement_noise import apply_placement_noise

    cfg = settings()
    records = []
    for kind in ("wall", "passage"):
        room = Replay(cfg)
        asset = room.tools.asset_manager.get_asset_by_id("desk")
        for j in range(50):
            # Start one millimetre inside the allowed boundary, away from rounding ties.
            x, y = (10.719, j / 20) if kind == "wall" else (j / 100, -9.699)
            base = RigidTransform([x, y, 0.4])
            noisy = apply_placement_noise(base, cfg.xy_std, cfg.yaw_std)
            test = (
                room.tools._check_object_bounds_for_transform
                if kind == "wall"
                else room.tools._check_opening_clearance_for_transform
            )
            if test(asset, base)[0] and not test(asset, noisy)[0]:
                break
        else:
            pytest.fail("no deterministic fallback found")
        args = json.dumps({"asset_id": "desk", "x": x, "y": y, "yaw": 0})
        result, step = room.invoke("boundary", args)
        Replay(cfg).verify(step, "boundary", args, args, result, 2)
        assert step.after[0].matrix == tuple(base.GetAsMatrix4().flat)
        with pytest.raises(ValueError, match="executor correction"):
            nh.Execution("probe", args, result).check("probe", _reply(args), ("desk",))
        cap = _prefix(cfg)
        sample = _fixture("boundary", args)
        data = step.model_dump_json().encode()
        receipt = nh.NativeExecution(sample.draw_pin, args, result, "boundary", sha(data))
        seal = digest(side.binding(cap, sample, receipt, data))
        check = side.audit(cap, sample, receipt, data, seal)
        assert check.unchanged and check.replayed and check.delivery_safe is None
        assert check.fallback == ("wall" if kind == "wall" else "opening")
        assert not check.candidates
        records.append(
            {
                "kind": kind,
                "diagnostic": asdict(check),
                "attempt": j,
                "proposal": args,
                "noisy": noisy.GetAsMatrix4().tolist(),
                "step": step.model_dump(),
                "result": result,
            }
        )
    _save(tmp_path / "boundary.json", records)


def test_attribution(tmp_path: Path) -> None:
    """Challenge a nonempty mask, including changes made before the recorder seals it."""
    cap = _prefix(settings())
    original = json.dumps({"asset_id": "chair", "x": 4, "y": 9.2, "yaw": 5.5})
    sample = _fixture("sampler-id", original)
    result, step = cap.restore().invoke(sample.request, original)
    data = step.model_dump_json().encode()
    receipt = nh.NativeExecution(sample.draw_pin, original, result, sample.request, sha(data))
    seal = digest(side.binding(cap, sample, receipt, data))
    clean = side.audit(cap, sample, receipt, data, seal)
    assert clean.candidates == (0,) and clean.replayed and clean.unchanged
    assert clean.delivery_safe is None and clean.fallback == "none" and clean.lift == (0.4, 0.0)
    assert side.audit(cap, sample, receipt, None, seal) == side.Audit()
    assert side.audit(cap, sample, receipt, data, None) == side.Audit()
    missing = side.record(tmp_path / "absent", cap, sample, receipt)
    assert "unknown" in missing
    reasons = {}

    def reject(label: str, edited: Transition, callback: nh.NativeExecution, error: str) -> None:
        raw = edited.model_dump_json().encode()
        callback = replace(callback, transition_sha=sha(raw))
        # Even if a faulty callback sends a matching checksum, the sampler, ledger,
        # original serialization and exact native replay remain independent.
        try:
            pin = digest(side.binding(cap, sample, callback, raw))
        except ValueError:
            pin = seal
        verdict = side.audit(cap, sample, callback, raw, pin)
        assert not verdict.candidates and not verdict.replayed and verdict.reason == error
        reasons[label] = error

    changed = json.dumps({"asset_id": "chair", "x": 4.5, "y": 9.2, "yaw": 5.5})
    reject(
        "proposal",
        step.model_copy(update={"original": changed}),
        receipt,
        "original proposal",
    )
    reject(
        "dispatch",
        step.model_copy(update={"dispatched": changed}),
        receipt,
        "dispatch bytes",
    )
    shifted = json.loads(result)
    shifted["position"]["x"] += 1e-10
    reject("receipt", step, replace(receipt, result=json.dumps(shifted)), "receipt bytes")
    (obj,) = step.after
    mat = list(obj.matrix)
    mat[3] += 1e-10
    altered = obj.model_copy(update={"matrix": tuple(mat)})
    reject(
        "matrix",
        step.model_copy(update={"after": (altered,)}),
        receipt,
        "snapshot replay",
    )
    reject("version", step.model_copy(update={"version": 3}), receipt, "current version")
    reject(
        "id",
        step.model_copy(update={"call_id": "other"}),
        replace(receipt, call_id="other"),
        "call id",
    )

    # A self-consistent rewrite can replay exactly. It still gets no credit.
    res, rewritten = cap.restore().invoke(sample.request, changed)
    payload = rewritten.model_copy(update={"original": original}).model_dump_json().encode()
    actual = nh.NativeExecution(sample.draw_pin, changed, res, sample.request, sha(payload))
    pin = digest(side.binding(cap, sample, actual, payload))
    check = side.audit(cap, sample, actual, payload, pin)
    assert check.replayed and check.rewrite and not check.unchanged and not check.candidates
    assert side.audit(cap, sample, actual, payload, seal).reason == "recorder seal"
    _save(tmp_path / "audit.json", {"negative": reasons, "rewrite": asdict(check)})
