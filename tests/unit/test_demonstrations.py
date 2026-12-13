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


def test_parent_not_state_saturation():
    panel = [dict(id=i, parent=i % 12, family=(i % 12) // 2) for i in range(16)]
    report = incremental_coverage(panel, set(range(10)), {12, 13, 14, 15, 10})
    assert report["saturated"] and report["extra_parents"] == [10]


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
                observed=bool(parent % 2),
                relation="dock" if parent < 6 else "bracket",
                split="train" if parent < 12 else "dev",
                namespace="sceneexpert.authored.v1",
                origin="authored_synthetic",
                evidence_level="local_verified",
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
