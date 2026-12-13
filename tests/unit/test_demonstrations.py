"""Independent lattice, eligibility, masking and proposal regressions."""

import json
import math
from copy import deepcopy

import pytest

from scenesmith.scene_expert.slow_memory.demonstration_sources import (
    controls,
    comparison_panel,
    digest,
    validate_sources,
)
from scenesmith.scene_expert.slow_memory.demonstration_solver import (
    solve,
    subtract,
    footprints,
)
from scenesmith.scene_expert.slow_memory.demonstration_fit import (
    admission,
    weighted_turns,
)
from scenesmith.scene_expert.qwen4_proposal import public_action, incremental_coverage


def test_probe_records_are_ordered_and_bound(tmp_path):
    from scenesmith.scene_expert.slow_memory.demonstration_probe import (
        mean_nll,
        select_probe,
        verify_probe,
        deployment,
    )

    ids = list("abcdefgh")
    rows = [dict(decision_id=k, calls=[{}] * (1 + i % 2)) for i, k in enumerate(ids)]
    assert select_probe(rows[::-1], ids) == rows
    with pytest.raises(ValueError):
        select_probe(rows, ids[:-1] + ["a"])
    with pytest.raises(ValueError):
        verify_probe(tmp_path, dict(probe_passed=True), rows)
    turns = [({"example": "a"}, 0.25), ({"example": "b"}, 0.75)]
    records = [dict(turn_sha=digest(t), sum_nll=i) for i, (t, w) in enumerate(turns)]
    assert mean_nll(records, turns) == 0.75
    with pytest.raises(ValueError):
        mean_nll(records[::-1], turns)
    row = dict(decision_id="a", layout_sha="layout", fast_sha="fast")
    grant = dict(
        role=["furniture", "designer", "request_design_change"], mapping_sha="mapping"
    )
    request = dict(messages=["current"], tools=["tool"])
    capture = dict(
        **grant,
        base_sha256="base",
        adapter=None,
        origin="production_before_dispatch",
        units=["absolute_m", "degrees"],
        records={"a": dict(**row, base_response="base answer", requests=[request])},
    )
    row["visible_prefix_sha"] = [digest([request["messages"], request["tools"]])]
    deployment(capture, grant, [row], "base")
    request["messages"] = ["changed"]
    with pytest.raises(ValueError):
        deployment(capture, grant, [row], "base")


def observation(state):
    return dict(
        success=True,
        furniture_count=len(state.objects),
        objects=[
            dict(
                object_id=k,
                description=a.description,
                position_x=a.x / 100,
                position_y=a.y / 100,
                rotation_degrees=a.yaw,
                dimensions=dict(
                    width=a.width / 100, depth=a.depth / 100, height=a.height / 100
                ),
            )
            for k, a in state.objects.items()
        ],
    )


def brute(state):
    c = state.contract
    i = int(c.axis == "y")
    j = 1 - i
    boxes = footprints(observation(state))
    t = boxes.pop("unit_7")
    for u in range(-500, 501):
        pos = [c.track, c.track]
        pos[i] = u
        if any(
            pos[k] - t[k + 2] < c.room[2 * k] or pos[k] + t[k + 2] > c.room[2 * k + 1]
            for k in (0, 1)
        ):
            continue
        if u - t[i + 2] < c.aisle[1] and u + t[i + 2] > c.aisle[0]:
            continue
        if all(
            pos[k] + t[k + 2] > c.door[2 * k] and pos[k] - t[k + 2] < c.door[2 * k + 1]
            for k in (0, 1)
        ):
            continue
        if not any(
            abs(u - boxes[s][i]) <= c.radius
            and (
                not c.opposite
                or abs(u - boxes[c.opposite[n]][i]) <= c.radius
                and boxes[c.opposite[n]][j] < pos[j] < boxes[s][j]
            )
            for n, s in enumerate(c.stations)
        ):
            continue
        if all(
            any(abs(pos[k] - box[k]) >= t[k + 2] + box[k + 2] + c.gap for k in (0, 1))
            for box in boxes.values()
        ):
            yield u


@pytest.mark.parametrize(
    "state", controls(), ids=lambda s: s.family + "_" + s.intervention_id
)
def test_endpoint_grid_and_visible_invariance(state):
    obs = observation(state)
    c = state.contract
    assert solve(c, None)["kind"] == "query"
    proposal = solve(c, obs)
    assert {x for a, b in proposal["intervals"] for x in range(a, b + 1)} == set(
        brute(state)
    )
    assert proposal["kind"] == {"compliant": "keep", "blocked": "no_candidate"}.get(
        state.intervention_id, "move"
    )
    obs["objects"].reverse()
    next(x for x in obs["objects"] if x["object_id"] == "storage_0")[
        "object_id"
    ] = "unrelated"
    assert solve(c, obs) == proposal
    if proposal["kind"] == "move":
        assert (
            solve(c.model_copy(update={"continuous": True}), obs)["kind"]
            == "no_candidate"
        )
    for key in ("unloaded", "centred_upright"):
        assert solve(c.model_copy(update={key: False}), obs)["kind"] == "unobservable"
    obs["objects"][0]["rotation_degrees"] = 45
    assert solve(c, obs)["kind"] == "unobservable"


def test_geometry_and_information():
    a, b = controls()[:2]
    c = a.contract
    assert c.instruction() == b.contract.instruction()
    assert set(brute(a)).isdisjoint(brute(b))
    assert subtract((-10, 10), [(1, 2), (-8, 0), (-7, -4), (10, 15)]) == [
        (-10, -9),
        (3, 9),
    ]
    cut = c.model_copy(update={"door": (-185, -170, -40, 40)})
    assert solve(cut, observation(a))["kind"] == "no_candidate"
    obs = observation(a)
    for o in obs["objects"]:
        o["position_x"] += 0.23
    shifted = c.model_copy(
        update={
            "room": (-477, 523, -400, 400),
            "aisle": (-47, 93),
            "door": (-37, 83, -400, -270),
        }
    )
    assert solve(shifted, obs)["arguments"]["x"] == pytest.approx(-1.57)
    del obs["objects"][0]["dimensions"]
    assert solve(shifted, obs)["kind"] == "unobservable"


def test_no_control_and_cross_fold_admission():
    states = controls()

    def refs():
        return {
            digest(s.model_dump()): dict(
                original=True, approved=True, complex=True, ancestors=["shared"]
            )
            for s in states
        }

    with pytest.raises(ValueError):
        validate_sources(states, refs(), {"excluded"})
    states = [
        s.model_copy(
            update=dict(
                split="dev" if s.observed else "train",
                origin="authored_synthetic",
                namespace="sceneexpert.authored.v1",
            )
        )
        for s in states
    ]
    from scenesmith.scene_expert.slow_memory.demonstration_solver import Transfer

    states = [
        s.model_copy(
            update=dict(
                blocked_reason=(
                    "no_candidate" if s.intervention_id == "blocked" else None
                ),
                contract=s.contract.model_copy(
                    update={
                        "transfer": Transfer(
                            cart="+y",
                            ports=("-y", "-y"),
                            receivers=("+y", "+y") if s.contract.opposite else None,
                            width=20,
                            min_distance=10,
                            max_distance=80,
                            clearance=0,
                            specification="unit fixture",
                        )
                    }
                ),
            )
        )
        for s in states
    ]
    with pytest.raises(ValueError, match="ancestry"):
        validate_sources(states, refs(), {"excluded"})
    with pytest.raises(ValueError, match="ancestry"):
        validate_sources(states, refs(), {states[0].family})
    states = [s.model_copy(update=dict(split="train")) for s in states]
    with pytest.raises(ValueError, match="ancestry"):
        validate_sources(states, refs(), {"excluded"})
    with pytest.raises(ValueError):
        admission(dict(schema="sceneexpert.success_trajectories.v1"))


def test_hierarchy():
    rows = [
        dict(family=f, parent_sha=p, layout_sha=b, calls=list(t))
        for f, p, b, t in [
            ("A", "1", "I", "ab"),
            ("A", "1", "II", "c"),
            ("A", "2", "III", "d"),
            ("B", "3", "IV", "e"),
        ]
    ]
    expected = dict(a=0.0625, b=0.0625, c=0.125, d=0.25, e=0.5)
    assert dict(weighted_turns(rows + [rows[0]])) == expected
    with pytest.raises(ValueError):
        weighted_turns(rows + [dict(rows[0], calls=["different"])])


def test_proposal_drops_teacher_tokens():
    from scenesmith.scene_expert.slow_memory.demonstration_replay import message

    args = dict(object_id="a", x=1, y=2, yaw=0)
    msg = message("move_furniture_tool", args, "id")
    msg.update(reasoning="privileged", token_ids=[1])
    response = dict(
        model="pi-q4-transport", choices=[dict(finish_reason="tool_calls", message=msg)]
    )
    assert public_action(response) == dict(name="move_furniture_tool", arguments=args)
    for bad in [dict(args, x=True), dict(args, yaw=math.inf), dict(args, z=0)]:
        msg["tool_calls"][0]["function"]["arguments"] = json.dumps(bad)
        with pytest.raises(ValueError):
            public_action(response)


def test_state_and_global_parent_coverage():
    ledger = [
        dict(
            parent_sha=str(i),
            family=str(i // 2),
            split="train" if i < 12 else "dev",
            decision_id=f"{i}-{n}",
            intervention_id=k,
            observed=bool(i % 2),
        )
        for i in range(16)
        for n, k in enumerate(["first", "second", "compliant", "blocked"])
    ]
    panel = comparison_panel(ledger)
    chosen = {r["parent"]: r["id"] for r in panel[:12]}
    baseline = {
        f"{i}-{j}": (
            i % 2 == 0 or i in (1, 3) or (i in (5, 7) and chosen[str(i)] != f"{i}-{j}")
        )
        for i in range(12)
        for j in range(2)
    }
    teacher = {r["id"]: r["parent"] in {"5", "7", "9"} for r in panel}
    report = incremental_coverage(panel, ledger, baseline, teacher)
    assert sum(baseline.values()) == 18 and not report["saturated"]
    assert report["extra_parents_on_panel"] == ["5", "7", "9"]
    assert report["extra_parents_global"] == ["9"] and len(report["extra_states"]) == 3
    assert not report["compare_possible"] and not report["expand_supply"]
    costs = dict(
        additional_choices=True,
        new_severe_harm=False,
        extra_gpu_hours=2,
        reference_gpu_hours=2,
    )
    assert incremental_coverage(panel, ledger, baseline, teacher, **costs)[
        "expand_supply"
    ]
    for name in list(baseline):
        if name not in teacher:
            baseline[name] = None
    b = incremental_coverage(panel, ledger, baseline, teacher, **costs)
    assert (
        b["extra_parents_global"] is None
        and b["parent_bounds"] == [0, 3]
        and not b["expand_supply"]
    )
    assert incremental_coverage(panel, ledger, dict.fromkeys(baseline, True))[
        "saturated"
    ]
    one_family = {k: not k.startswith(("0-", "1-")) for k in baseline}
    assert incremental_coverage(panel, ledger, one_family)["saturated"]
    with pytest.raises(ValueError):
        incremental_coverage(panel, ledger, {}, teacher)


def test_pair_requires_information_and_distinct_solutions(tmp_path):
    from scenesmith.scene_expert.slow_memory.demonstration_cli import verify_pairs

    result = dict(ledger=[])
    for i, state in enumerate(controls()[:2]):
        (tmp_path / str(i)).mkdir()
        row = dict(action=solve(state.contract, observation(state)))
        (tmp_path / str(i) / "row.json").write_text(json.dumps(row))
        result["ledger"].append(
            dict(
                parent_sha=state.parent_sha,
                intervention_id=state.intervention_id,
                visible_prefix_sha=["same", str(i)],
                observed=False,
                eligible=True,
                outcome="verified_move",
                branch_sha=digest(row),
            )
        )
    verify_pairs(result, tmp_path)
    second = result["ledger"][1]
    second["visible_prefix_sha"][0] = "private"
    with pytest.raises(ValueError, match="information"):
        verify_pairs(result, tmp_path)
    second["visible_prefix_sha"][0] = "same"
    second["outcome"] = "no_improvement"
    with pytest.raises(ValueError, match="alternative"):
        verify_pairs(result, tmp_path)
    second["outcome"] = "verified_move"
    row["action"]["intervals"].append([-156, -156])
    (tmp_path / "1" / "row.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="changed"):
        verify_pairs(result, tmp_path)
    second["branch_sha"] = digest(row)
    with pytest.raises(ValueError, match="separate"):
        verify_pairs(result, tmp_path)


def test_weighted_shift_gradient():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model
    from scenesmith.scene_expert.slow_memory.demonstration_fit import backward_turn

    torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
    )
    model = get_peft_model(
        LlamaForCausalLM(config),
        LoraConfig(r=2, target_modules=["v_proj"], task_type="CAUSAL_LM"),
    )
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    labels = torch.tensor([[-100, -100, -100, 4, 5]])
    logits = model(ids).logits[0].detach().double()
    manual = (
        sum((torch.logsumexp(logits[k], 0) - logits[k, k + 2]).item() for k in (2, 3))
        * 0.25
    )
    actual = backward_turn(model, dict(input_ids=ids, labels=labels), 0.25)
    assert actual == pytest.approx(manual, abs=1e-6)
    grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
    assert grads and all(
        ".lora_" in k and torch.isfinite(g).all() for k, g in grads.items()
    )
    assert any(torch.count_nonzero(g) for g in grads.values())


def test_warmup_denominator_and_rejection():
    from scenesmith.scene_expert.slow_memory.demonstration_cli import BASE, PROCESSOR
    from scenesmith.scene_expert.slow_memory.demonstration_export import SCHEMA
    from scenesmith.scene_expert.slow_memory.demonstration_replay import message
    from scenesmith.scene_expert.slow_memory.demonstration_solver import QUERY, MOVE

    payload = dict(
        schema=SCHEMA,
        base_sha256=BASE,
        processor_sha256=PROCESSOR,
        behavior_condition="base",
        fast_write=False,
        ledger=[],
        trajectories=[],
    )
    for parent in range(16):
        for i, kind in enumerate(("first", "second", "compliant", "blocked")):
            outcome = ("verified_move", "verified_move", "keep", "no_candidate")[i]
            key = f"{parent}-{i}"
            query = message(QUERY, {}, "observe")
            user = dict(role="user", content=[dict(type="text", text=str(parent))])
            history = [
                user,
                query,
                dict(role="tool", tool_call_id="observe", content=key),
            ]
            calls = [
                dict(prompt=history, tools=[], assistant=message(MOVE, {}, "place"))
            ]
            if parent % 2:
                user["content"].extend([dict(type="image_url")] * 2)
            else:
                calls.insert(0, dict(prompt=[user], tools=[], assistant=query))
            entry = dict(
                family=str(parent // 2),
                parent_sha=str(parent),
                layout_sha=key,
                decision_id=key,
                intervention_id=kind,
                blocked_reason="no_candidate" if kind == "blocked" else None,
                observed=bool(parent % 2),
                relation="dock" if parent < 6 else "bracket",
                split="train" if parent < 12 else "dev",
                namespace="sceneexpert.authored.v1",
                origin="authored_synthetic",
                evidence_level="local_verified",
                shortcut=dict(distinguishes=True),
                eligible=i < 2 and parent < 12,
                outcome=outcome,
                turns_sha=digest(calls),
                tool_schema_sha=digest([]),
                visible_prefix_sha=[digest([t["prompt"], []]) for t in calls],
            )
            payload["ledger"].append(entry)
            if entry["eligible"]:
                payload["trajectories"].append(dict(entry, calls=calls))
    payload["panel"] = comparison_panel(payload["ledger"])
    assert len(admission(payload)) == 24
    for idx in (2, 3, 50, 51):
        bad = deepcopy(payload)
        bad["ledger"][idx]["outcome"] = "verified_move"
        with pytest.raises(ValueError, match="control"):
            admission(bad)
    for label in ("unobservable", "unsafe", "out_of_domain", "unknown"):
        bad = deepcopy(payload)
        bad["ledger"][51]["outcome"] = label
        with pytest.raises(ValueError):
            admission(bad)
    bad = deepcopy(payload)
    for item in bad["ledger"]:
        item["observed"] = bool(int(item["family"]) % 2)
    with pytest.raises(ValueError, match="imbalanced"):
        comparison_panel(bad["ledger"])
    assert len(payload["panel"]) == 16
    assert len({r["parent"] for r in payload["panel"][:12]}) == 12
    assert all(int(r["parent"]) < 12 for r in payload["panel"])
    with pytest.raises(ValueError, match="panel"):
        admission(dict(payload, ledger=payload["ledger"][:48]))
    with pytest.raises(ValueError, match="panel"):
        admission(dict(payload, panel=payload["panel"][::-1]))
    bad = deepcopy(payload)
    bad["ledger"][-1]["eligible"] = True
    with pytest.raises(ValueError):
        admission(bad)
    bad = deepcopy(payload)
    # Even internally consistent hashes cannot authorize supervision of a future read.
    edit = bad["trajectories"][0]
    edit["calls"][-1]["prompt"][2]["tool_call_id"] = "verify"
    for entry in (edit, bad["ledger"][0]):
        entry["turns_sha"] = digest(edit["calls"])
        entry["visible_prefix_sha"] = [digest([t["prompt"], []]) for t in edit["calls"]]
    with pytest.raises(ValueError, match="history"):
        admission(bad)
    for mutation in (
        dict(origin="engineering_control"),
        dict(split="dev"),
        dict(eligible=False),
    ):
        bad = deepcopy(payload)
        bad["ledger"][0].update(mutation)
        with pytest.raises(ValueError):
            admission(bad)
    bad = deepcopy(payload)
    bad["trajectories"][0]["calls"][0]["prompt"] = ["future receipt"]
    with pytest.raises(ValueError):
        admission(bad)
    payload["ledger"][3]["outcome"] = "keep"
    with pytest.raises(ValueError):
        admission(payload)


def test_same_prestate_and_invalid_returns():
    from scenesmith.scene_expert.slow_memory.demonstration_export import (
        assess,
        student_turns,
    )
    from scenesmith.scene_expert.slow_memory.demonstration_solver import MOVE, QUERY

    state = controls()[0]
    initial = observation(state)
    action = solve(state.contract, initial)
    final = deepcopy(initial)
    next(o for o in final["objects"] if o["object_id"] == "unit_7")["position_x"] = (
        action["arguments"]["x"]
    )

    def branch(obs, goal):
        poses = {
            o["object_id"]: [[1, 0, 0, o["position_x"]], [0, 1, 0, o["position_y"]]]
            for o in obs["objects"]
        }
        return dict(poses=poses, safe=True, goal=goal, physics=dict(stable=True))

    decision = digest(state.model_dump())
    receipts = [
        dict(
            decision_id=decision,
            id=cid,
            turn=turn,
            name=name,
            arguments=args,
            output=json.dumps(out),
        )
        for turn, (cid, name, args, out) in enumerate(
            [
                ("observe", QUERY, {}, initial),
                (
                    "place",
                    MOVE,
                    action["arguments"],
                    dict(success=True, object_id="unit_7"),
                ),
                ("verify", QUERY, {}, final),
            ]
        )
    ]
    row = dict(
        decision_id=decision,
        layout_sha=state.layout_sha,
        tool_schema_sha=digest([]),
        tools=[],
        keep=branch(initial, False),
        candidate=branch(final, True),
        receipts=receipts,
        action=action,
        final_sha=digest(final),
    )
    assert assess(state, row) == "verified_move"
    assert len(student_turns(state, row, [])) == 2
    for change in [
        dict(id="observe"),
        dict(turn=0),
        dict(decision_id="other"),
        dict(output='{"success":false}'),
    ]:
        bad = deepcopy(row)
        bad["receipts"][1].update(change)
        with pytest.raises(ValueError):
            student_turns(state, bad, [])
    row["candidate"]["physics"]["stable"] = False
    assert assess(state, row) == "unsafe"
    row["candidate"]["physics"]["stable"] = True
    row["candidate"]["goal"] = False
    assert assess(state, row) == "no_improvement"
