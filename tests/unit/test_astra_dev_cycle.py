"""B development boundaries. Synthetic witnesses test control flow, never quality."""

from __future__ import annotations

from pathlib import Path

import pytest

from scenesmith.scene_expert.astra import bank, run
from scenesmith.scene_expert.astra import dev_cycle as dc
from scenesmith.scene_expert.astra import dev_memory as dm
from scenesmith.scene_expert.astra.campaign_budget import (
    STOP,
    TARGET_CLOSE,
    Campaign,
    CampaignLedger,
    Window,
)
from scenesmith.scene_expert.astra.dev_replay import Intervention, encode, restore_point
from scenesmith.scene_expert.astra.responses_wire import digest, sha
from tests.unit.test_astra_campaign import NOW, terms


def _lock() -> dict:
    origin = dc.registration_source()
    return {
        "schema": "scenersi.a.blind_lock.v1",
        "owner": "A",
        "approved": False,
        "training": False,
        "order_override": False,
        "blind_until": "A terminal sealed or independent waiver",
        "changes_require_PI_review": True,
        "target": {
            "case_id": "461",
            "purpose": "paired_engineering_only",
            "family": "example",
            "official_test": False,
            "training": False,
            "parent_sha256": None,
            "geometry_source": "fresh_text",
            "namespace": origin["namespace"],
            "prompt_sha256": origin["prompt_sha256"],
            "raw_row_sha256": origin["row_sha256"],
            "excluded": {
                "sceneeval500": [179, 325, 334, 473, 474, 478],
                "extended": [132, 133, 134, 147],
            },
        },
        "csv_sha256": origin["dataset_sha256"],
        "obligations": origin["counts"],
        "source": "test",
        "policy": {
            "base_model": "mock",
            "condition": "base",
            "base_sha256": digest(1),
            "processor_sha256": digest(2),
            "mmproj_sha256": digest(3),
        },
        "policy_sha256": digest(4),
        "template_sha256": digest(5),
        "tools_sha256": digest(6),
        "source_scope_sha256": digest(7),
        "layout": {
            "mode": "fresh_text",
            "seed": 42,
            "hydra": "scene_rsi_community",
            "config_sha256": digest(8),
        },
        "focus": "wooden workbench near small window",
        "budget": {
            "stages": ["mock"],
            "restart": 0,
            "max_scenes": 1,
            "max_wall_seconds": 14400,
        },
        "render": {
            "engine": "EEVEE",
            "resolution": 1536,
            "samples": 4,
            "views": ["top", "side"],
        },
        "memory_sha256": {
            **{
                k + ".jsonl": sha(b"")
                for k in ("failure_cases", "success_cases", "events", "skills")
            },
            "manifest.json": digest(9),
        },
    }


def _order(reg: dict, plan: Campaign) -> dict:
    return {
        "reviewer": "PI",
        "assignment": dc.ASSIGNMENT,
        "prior": "A_then_B",
        "replaces": "461_development_order_only",
        "new": "A_blind_lock_then_B",
        "a_lock": reg["a_lock_sha256"],
        "registration": digest(reg),
        "campaign": digest(plan.model_dump()),
        "expires": plan.grant_end,
        "approved": True,
        "resumed": True,
        "training": False,
        "pins": {k: sha(encode({"mock": k})) for k in dc.EVIDENCE},
    }


def test_original_registration_and_order() -> None:
    raw = encode(_lock())
    reg = dc.registration(raw, sha(raw))
    assert reg["source"]["row_sha256"] != reg["source"]["raw_row_sha256"]
    assert not reg["training"] and reg["max_families"] == 1
    for section, key, value in (
        ("target", "raw_row_sha256", reg["source"]["raw_row_sha256"]),
        ("target", "official_test", True),
        ("target", "case_id", "467"),
        ("target", "case_id", "468"),
        ("memory_sha256", "events.jsonl", digest(["a"])),
        ("render", "samples", 1),
        ("layout", "seed", dc.SEEDS["X"]),
    ):
        lock = _lock()
        lock[section][key] = value
        with pytest.raises(ValueError):
            dc.registration(encode(lock), sha(encode(lock)))
    plan = terms()
    d = _order(reg, plan)
    ok = encode(d)
    dc.check_order(ok, sha(ok), reg, plan, NOW)
    for key, val in (
        ("expires", NOW),
        ("approved", False),
        ("reviewer", "B"),
        ("training", True),
        ("resumed", False),
        ("pins", {}),
        ("a_lock", digest(0)),
        ("new", "A_then_B"),
    ):
        bad = encode(dict(d, **{key: val}))
        with pytest.raises(ValueError):
            dc.check_order(bad, sha(bad), reg, plan, NOW)
    with pytest.raises(ValueError):
        dc.check_order(ok, "", reg, plan, NOW)
    with pytest.raises(ValueError):
        run.development_assignment(
            {
                "split": "development",
                "development": dict(
                    d, phase="development", owner="B", execution_order=["B", "A"]
                ),
            }
        )


def _layout(arm: str, dx: float) -> dc.Layout:
    parts = tuple(
        dc.WorldFeature(
            kind=k,
            corners=((dx, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (dx, 1.0, 0.0)),
        )
        for k in ("wall", "door", "window")
    )
    return dc.Layout(
        arm=arm,
        seed=dc.SEEDS[arm],
        source=digest([arm, 1]),
        parent=digest([arm, 2]),
        family_shell=digest([arm, 3]),
        chain=(digest([arm, 4]),),
        world=parts,
        workspace="root" + arm,
        session="s" + arm,
        cache="c" + arm,
    )


def test_independent_shells() -> None:
    x, y = _layout("X", 0.0), _layout("Y", 0.5)
    dc.independent(x, y, set())
    for field, v in (
        ("world", tuple(reversed(x.world))),
        ("seed", x.seed),
        ("chain", x.chain),
        ("cache", x.session),
        ("parent", x.parent),
        ("family_shell", x.family_shell),
    ):
        with pytest.raises(ValueError):
            dc.independent(x, y.model_copy(update={field: v}), set())
    with pytest.raises(ValueError):
        dc.independent(x, y, {x.chain[0]})


def _obs(**kw: object) -> dm.Observation:
    raw = {
        "subject_unique": True,
        "anchor_unique": True,
        "geometry_complete": True,
        "visible_front": True,
        "safe": True,
        "front_gap": 0.5,
        "lateral_offset": 0.2,
        "min_gap": 0.2,
        "max_gap": 0.6,
        "options": dict(
            orders=["read_first", "use_views"],
            door_observed=True,
            support_observed=True,
            neighbor_observed=True,
            state_already_checked=False,
            tools=[dm.READ, dm.ADD, dm.MOVE],
        ),
    }
    return dm.Observation.model_validate({**raw, **kw})


def _card(initial: bool = False) -> dm.Card:
    return dm.Card(
        kind="first_placement" if initial else "net_repair",
        instruction=dm.PLACE_FIRST if initial else dm.READ_FIRST,
        evidence=digest("e"),
        control_supported=False,
    )


@pytest.mark.parametrize("initial", [False, True])
def test_actual_wire_slot(initial: bool) -> None:
    card = _card(initial)
    point = dm.Opportunity(
        index=0,
        pre=digest("a"),
        event=card.event,
        observation=_obs(),
        already_placed=not initial,
        indivisible_batch=False,
    )
    suffix = point.model_copy(update={"index": 1})
    assert dm.first_opportunity(card, [point, suffix]) == point
    base = {
        "input": [{"role": "user", "content": "a"}],
        "tools": [{"name": "tool"}],
        "store": False,
    }
    original = encode(base)
    with pytest.raises(ValueError):
        Intervention("M", card, [point, suffix], point.pre, original)
    for arm in "MP":
        i = Intervention(arm, card, [point], point.pre, original)
        wrong = "request_initial_design" if not initial else "request_design_change"
        with pytest.raises(ValueError):
            i.decorate("furniture", "designer", wrong, [])
        ident = {
            "arm": arm,
            "stage": "furniture",
            "role": "designer",
            "event": card.event,
        }
        body = dict(
            base, input=i.decorate("furniture", "designer", card.event, base["input"])
        )
        with pytest.raises(ValueError):
            i.check(ident, encode(dict(reversed(list(body.items())))))
        with pytest.raises(ValueError):
            i.check(ident, encode(dict(body, tools=[])))
        i.check(ident, encode(body), check_only=True)
        assert not i.sent and i.check(ident, encode(body)) == digest(i.slot)
        assert i.original == sha(original)
        with pytest.raises(ValueError):
            i.check(ident, encode(body))
        echo = [{"role": "assistant", "content": i.slot}]
        assert i.decorate("furniture", "designer", card.event, echo) == echo
        assert i.check(ident, encode(dict(base, input=echo))) is None
    if initial:
        assert (
            dm.first_opportunity(
                card, [point.model_copy(update={"indivisible_batch": True})]
            )
            is None
        )
    else:
        for obs in (
            _obs(visible_front=None),
            _obs(safe=False),
            _obs(options=None),
            _obs(anchor_unique=False),
            _obs(max_gap=None),
        ):
            assert (
                dm.first_opportunity(
                    card, [point.model_copy(update={"observation": obs})]
                )
                is None
            )
        with pytest.raises(ValueError):
            dm.Card(
                kind="net_repair",
                instruction="Move to 1,2",
                evidence=digest("e"),
                control_supported=False,
            )


def _review(e: dict) -> dm.Review:
    return dm.Review(
        evidence=digest(e),
        readers=tuple(
            dm.Reading(
                reader=digest(r),
                immediate=digest("immediate"),
                delivery=digest("final"),
                immediate_pass=True,
                delivery_pass=True,
                protected=True,
            )
            for r in ("alpha", "beta")
        ),
    )


def _row(seq: int, arm: str = "X") -> dict:
    event = {
        "run": "dry",
        "ledger": digest(arm),
        "arm": arm,
        "split": "development",
        "spec": {},
        "complete": True,
        "scene_passed": True,
        "group": {"seq": seq},
        "guards": list(dc.PROTECTIONS),
        "observed_order": ["anchor", "peer", "subject"],
        "frames": [
            {"phase": k, "pin": digest(v)}
            for k, v in (("runner", "immediate"), ("final", "final"))
        ],
    }
    return {"event": event, "public": _obs().model_dump()}


def test_evidence_priority_and_immutable_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [_row(i) for i in (1, 3, 4)]
    reviews = [_review(r["event"]) for r in rows]
    proof = digest(["X", rows, [r.model_dump() for r in reviews]])

    def decide() -> dm.Version:
        return dm.reviewed_version(
            rows,
            reviews,
            arm="X",
            parent=None,
            parent_pin=bank.EMPTY,
            approved=proof,
            source_spec={},
        )

    # No raw audit => no synthetic evidence accepted.
    assert decide().reason == "no_transfer"

    def fake(e: dict) -> dict:
        seq = e["group"]["seq"]
        return {
            "credit": "first_placement" if seq == 1 else "net_repair",
            "Y": 1,
            "previous": (0.2, 1.0),
            "offset": (0.3 if seq == 3 else 0.1, 0.5),
        }

    monkeypatch.setattr(dm, "assess", fake)
    monkeypatch.setattr(
        dm,
        "_source_order",
        lambda e, k, o: dm.READ_FIRST if k == "net_repair" else dm.PLACE_FIRST,
    )
    v = decide()
    assert v.card.instruction == dm.READ_FIRST and not v.card.control_supported
    root = tmp_path / dc.ASSIGNMENT
    approve = digest([v.model_dump(), {}])
    pin = dm.publish(root, v, approved=approve)
    assert dm.read_version(root, pin) == v
    with pytest.raises(FileExistsError):
        dm.publish(root, v, approved=approve)
    with pytest.raises(ValueError):
        dm.read_version(root, digest("other"))
    with pytest.raises(ValueError):
        dm.publish(tmp_path / "train", v, approved=approve)
    with pytest.raises(ValueError):
        dm.select_card(list(reversed(rows)), reviews, arm="X", approved=proof)
    m = _row(3, "M")
    pair = {k: _review(_row(3, k)["event"]) for k in "MP"}
    stamp = digest(["M", [m], [pair["M"].model_dump()]])
    outcome = dm.reviewed_version(
        [m],
        [pair["M"]],
        arm="M",
        parent=v,
        parent_pin=pin,
        approved=stamp,
        source_spec={},
        paired=pair,
    )
    assert outcome.card is None and outcome.reason == "no_increment"
    proof2 = digest(
        [outcome.model_dump(), {k: r.model_dump() for k, r in pair.items()}]
    )
    dm.publish(root, outcome, approved=proof2, branches=pair)
    assert dm.read_version(root, pin) == v
    rr = pair["M"].readers
    assert dm.Review(evidence=stamp, readers=(rr[0], rr[0])).verdict() is None
    assert (
        dm.Review(
            evidence=stamp,
            readers=(rr[0], rr[1].model_copy(update={"protected": None})),
        ).verdict()
        is None
    )


def test_strict_window_and_rollover(tmp_path: Path) -> None:
    plan = terms()
    clock = TARGET_CLOSE - 24 * 3600 - 300
    window = Window(
        run="dry_X",
        arm="X",
        job="j",
        worker="w",
        allocation=digest("a"),
        started=clock,
        job_end=clock + 1300,
        approval_end=STOP,
    )
    with pytest.raises(ValueError, match="late full start"):
        CampaignLedger(tmp_path, plan, window, clock=lambda: clock)
    with pytest.raises(ValueError):
        restore_point(b"{}", digest("other"), tmp_path / "sub")
    d = plan.model_dump()
    d.update(
        mode="decisions",
        segments={
            k: dict(d["segments"][k], roles={"designer": 1}, seconds=901) for k in "MP"
        },
    )
    with pytest.raises(ValueError, match="short mode"):
        Campaign.model_validate(d)


def test_compatible_audit_only(tmp_path: Path) -> None:
    from scenesmith.scene_expert.astra.dev_handoff import receiver, write_review
    from tests.unit.test_opsd_receive import make

    make(tmp_path)
    raw = (tmp_path / "allocation.json").read_bytes()
    a = receiver.Allocation.model_validate_json(raw).model_copy(
        update={"deployment": dc.MODEL}
    )
    allocation = tmp_path / "synthetic.json"
    allocation.write_bytes(a.wire())
    old = tmp_path / "package"
    rows = tuple(
        e.model_copy(update={"deployment": dc.MODEL})
        for e in receiver.Events.model_validate_json(
            (old / "events.json").read_bytes()
        ).rows
    )
    bill = receiver.Accounting.model_validate_json(
        (old / "accounting.json").read_bytes()
    )
    events = receiver.Events(
        version="astra.events.v1", job=a.job, task=a.task, allocation=a.pin, rows=rows
    )
    dest = tmp_path / "audit"
    opts = {
        "allocation": allocation,
        "allocation_sha": a.pin,
        "rows": rows,
        "accounting": bill,
        "evidence": (),
        "approved_content": digest([a.pin, events.pin, bill.pin, ()]),
        "now": 10,
    }
    for change in (
        {"now": 101},
        {"approved_content": digest("tampered")},
        {"rows": rows[::-1]},
    ):
        with pytest.raises(ValueError):
            write_review(dest, **{**opts, **change})
        assert not dest.exists()
    index = write_review(dest, **opts)
    w = receiver.Replay.model_validate_json(
        (tmp_path / "worker.json").read_bytes()
    ).model_copy(
        update={
            "allocation": a.pin,
            "index": index,
            "verified_events": tuple(e.pin for e in rows),
        }
    )
    ack = receiver.audit(dest, a, w, 10)
    assert ack["imported"] == ack["training_rows"] == 0
    assert [r["route"] for r in ack["rows"]] == ["audit_only", "audit_only"]


@pytest.mark.parametrize("arm", ["legacy", "X", "Y", "M", "P"])
def test_release_derives_scope_from_independent_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    import csv

    from scenesmith.scene_expert.astra import run
    from tests.unit.test_astra_serial import _packet

    monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    ctl = tmp_path / "control"
    (ctl / "evidence").mkdir(parents=True)

    def save(name: str, data: dict) -> str:
        raw = encode(data)
        (ctl / name).write_bytes(raw)
        return sha(raw)

    lock = _lock()
    reg = dc.registration(encode(lock), save("a_blind_lock.json", lock))
    from tests.unit.test_astra_prefix_pair import _plan
    from scenesmith.scene_expert.astra import bank

    a = "X" if arm == "legacy" else arm
    short = a in ("M", "P")
    run_name = "dry_" + a
    kind = "b_decisions" if short else dc.KINDS[a]
    plan = terms() if arm == "legacy" else _plan()
    if arm != "legacy":
        legacy = encode(_order(reg, plan))
        with pytest.raises(ValueError):
            dc.check_order(legacy, sha(legacy), reg, plan, NOW)
        reg = dc.prefix_registration(encode(lock), sha(encode(lock)))
        assert reg["next_writer"] is None and reg["terminal_continuation"] is False
    bindings = {}
    if arm != "legacy":
        bindings = {"ledger_root": "mock"}
        if short:
            bindings.update(
                dict(
                    input_root="mock",
                    packet_sha256=digest("mock"),
                    point_sha256=digest("mock"),
                    version=digest("mock"),
                    review_sha256=digest("mock"),
                )
            )
        else:
            bindings.update(
                dict(
                    parent=bank.EMPTY,
                    seed=dc.SEEDS[a],
                    lineage={},
                    excluded=["mock"],
                    render={},
                )
            )
            if arm == "Y":
                bindings.update(
                    dict(cold_sha256=digest("mock"), review_sha256=digest("mock"))
                )
    approval = _order(reg, plan)
    for k in dc.EVIDENCE:
        save("evidence/" + k + ".json", {"mock": k})
    rev = {"versions": {"openai-agents": "0.6.4", "openai": "2.44.0"}}
    monkeypatch.setattr(dc, "revision", lambda: rev)
    with dc.CSV.open(encoding="utf-8-sig", newline="") as f:
        prompt = next(r["Description"] for r in csv.DictReader(f) if r["ID"] == "461")
    cfg = _packet(tmp_path, rev, prompt, {})["resolved_config"]
    packet = {
        "registration": reg,
        "campaign": plan.model_dump(),
        "kind": kind,
        "arm": a,
        "runtime": rev,
        "resolved_config": cfg,
        "bindings": bindings,
    }
    grant = save("ORDER.json", approval)
    uid = save(
        "ALLOCATION.json",
        {
            "run": run_name,
            "project": "dry",
            "arm": a,
            "owner": "B",
            "job": "j",
            "worker": "w",
            "gpu": 0,
            "restart": 0,
            "started": NOW,
            "job_end": NOW + 1300,
            "status": "Running",
        },
    )
    env = {
        "RUN_ID": run_name,
        "RELEASE_TREE": str(tmp_path),
        "B_PROJECT": "dry",
        "B_APPLICANT": "B",
        "B_JOB_UID": "j",
        "B_WORKER_UID": "w",
        "KIND": kind,
        "PI_PLAN_SHA": save("PLAN.json", packet),
        "PI_ENTRY_SHA": save("entry.sh", {}),
        "PI_SOURCE_SHA": save("source.sha256", {"test": True}),
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "OPENAI_AGENTS_DONT_LOG_MODEL_DATA": "1",
        "OPENAI_AGENTS_DONT_LOG_TOOL_DATA": "1",
    }
    env["PI_APPROVAL_SHA"] = save(
        "APPROVAL.json",
        {
            "owner": "B",
            "reviewer": "PI",
            "decision": grant,
            "allocation": uid,
            "plan": env["PI_PLAN_SHA"],
            "source": env["PI_SOURCE_SHA"],
            "entry": env["PI_ENTRY_SHA"],
            "kind": kind,
            "run": run_name,
            "arm": a,
            "expires": STOP,
            "approved": True,
            "role": "designer" if short else "full",
            "usage": "development_only",
            "training": False,
            "retain": "private_audit",
            "live": True,
        },
    )
    if arm != "legacy":
        with pytest.raises(ValueError):
            dc.check_release(tmp_path, kind, run_name, env, NOW)
        env.update(PI_ORDER_SHA=grant, PI_ALLOCATION_SHA=uid)
        for field in ("PI_ORDER_SHA", "PI_ALLOCATION_SHA"):
            with pytest.raises(ValueError):
                dc.check_release(
                    tmp_path, kind, run_name, dict(env, **{field: digest("stale")}), NOW
                )
    _, w, config, _, out = dc.check_release(tmp_path, kind, run_name, env, NOW)
    assert (
        w.job == "j"
        and not out.exists()
        and config["experiment"]["prompts"] == [prompt]
    )
    for key, val in (
        ("PI_APPROVAL_SHA", digest("stale")),
        ("B_WORKER_UID", "other"),
        ("B_JOB_UID", "other"),
        ("PI_PLAN_SHA", digest("stale")),
        ("KIND", "b_teacher"),
        ("B_APPLICANT", "A"),
    ):
        with pytest.raises(ValueError):
            dc.check_release(tmp_path, kind, run_name, dict(env, **{key: val}), NOW)
    with pytest.raises(ValueError):
        dc.check_release(tmp_path, kind, run_name, env, NOW + 1000)
    for override in ({"prompts": [prompt[:-1]]}, {"scene_retry_attempts": 1}):
        with pytest.raises(ValueError):
            run.validate_config(
                {**cfg, "experiment": {**cfg["experiment"], **override}},
                out,
                reg["source"],
            )
    save("ORDER.json", dict(approval, resumed=False))
    with pytest.raises(ValueError):
        dc.check_release(tmp_path, kind, run_name, env, NOW)
