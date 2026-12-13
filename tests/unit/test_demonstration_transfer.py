"""Engineering challenges only. Run directly in the native CPU environment for SDK receipts."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from scenesmith.scene_expert.slow_memory.demonstration_solver import (
    Transfer,
    solve,
    MOVE,
)
from scenesmith.scene_expert.slow_memory.demonstration_sources import controls, digest
from scenesmith.scene_expert.slow_memory.demonstration_export import (
    assess,
    media,
    shortcut_audit,
)
from scenesmith.scene_expert.slow_memory.demonstration_replay import (
    replay,
    native_scene,
    render,
)
from scenesmith.scene_expert.slow_memory.demonstration_geometry import endpoint
from scenesmith.scene_expert.slow_memory.demonstration_cli import save


def fixture(i, **changes):
    state = controls()[i]
    dual = bool(state.contract.opposite)
    spec = Transfer(
        cart="-y" if dual else "+y",
        ports=("+y", "+y") if dual else ("-y", "-y"),
        receivers=("-y", "-y") if dual else None,
        min_distance=20,
        max_distance=80,
        width=32,
        clearance=4,
        specification="Test gauge only: 32 cm tray, 4 cm per edge, 20-80 cm telescoping span",
    )
    state.contract = state.contract.model_copy(update={"transfer": spec})
    for k, v in changes.items():
        state.objects[k] = state.objects[k].model_copy(update=v)
    return state


def cases():
    far = fixture(0, station_A=dict(y=-340))
    far.contract = far.contract.model_copy(
        update=dict(
            transfer=far.contract.transfer.model_copy(
                update=dict(cart="-y", ports=("+y", "+y"))
            )
        )
    )
    full = deepcopy(far)
    full.objects["storage_2"] = full.objects["storage_2"].model_copy(
        update=dict(x=-180)
    )
    return {
        "off_track_bad": (fixture(3, unit_7=dict(y=1), packing_1=dict(x=0)), "unsafe"),
        "off_track_fixed": (fixture(3, unit_7=dict(y=1)), "out_of_domain"),
        "original": (fixture(0), "verified_move"),
        "behind": (far, "no_candidate"),
        "full": (full, "no_candidate"),
        "A_left": (fixture(0, bin_2=dict(x=-246)), "verified_move"),
        "A_right": (fixture(0, bin_2=dict(x=-114)), "verified_move"),
        "B_low": (fixture(4, drying_0=dict(y=-229)), "verified_move"),
        "B_high": (fixture(4, drying_0=dict(y=-181)), "verified_move"),
        "already": (fixture(6), "keep"),
        "blocked": (fixture(7), "no_candidate"),
    }


def mock_read(state):
    return dict(
        success=True,
        furniture_count=len(state.objects),
        objects=[
            dict(
                object_id=k,
                description=v.description,
                position_x=v.x / 100,
                position_y=v.y / 100,
                rotation_degrees=v.yaw,
                dimensions=dict(
                    width=v.width / 100, depth=v.depth / 100, height=v.height / 100
                ),
            )
            for k, v in state.objects.items()
        ],
    )


def test_blocked_strip_even_without_distance_filter():
    for key in ("behind", "full"):
        s = cases()[key][0]
        c = s.contract
        s.objects["unit_7"] = s.objects["unit_7"].model_copy(update={"x": -180})
        gauge = c.transfer.model_copy(
            update=dict(min_distance=0, max_distance=1000, width=1, clearance=0)
        )
        decision = solve(c.model_copy(update={"transfer": gauge}), mock_read(s))
        assert (decision["kind"] == "keep") == (key == "behind")


def test_legacy_off_rail_requires_a_verified_noop():
    from scenesmith.scene_expert.slow_memory.demonstration_solver import QUERY

    for key, expected in (
        ("off_track_bad", "unsafe"),
        ("off_track_fixed", "out_of_domain"),
    ):
        s = cases()[key][0]
        s.contract = controls()[3].contract
        read = mock_read(s)
        ref = digest(s.model_dump())
        branch = dict(
            safe=key == "off_track_fixed",
            goal=False,
            physics={"stable": True},
            poses={
                k: [[1, 0, 0, o.x / 100], [0, 1, 0, o.y / 100]]
                for k, o in s.objects.items()
            },
        )
        row = dict(
            decision_id=ref,
            layout_sha=s.layout_sha,
            tools=[],
            tool_schema_sha=digest([]),
            final_sha=digest(read),
            action={"kind": "unobservable"},
            keep=branch,
            candidate=deepcopy(branch),
            receipts=[
                dict(
                    turn=i,
                    decision_id=ref,
                    id=label,
                    name=QUERY,
                    arguments={},
                    output=json.dumps(read),
                )
                for i, label in enumerate(("observe", "verify"))
            ],
        )
        assert assess(s, row) == expected
        row["receipts"][1]["name"] = MOVE
        assert assess(s, row) == "inconsistent"


def test_face_edges_and_reflection():
    for i in (0, 4):
        state = fixture(i)
        c = state.contract
        obs = mock_read(state)

        def check(**change):
            return solve(
                c.model_copy(
                    update=dict(transfer=c.transfer.model_copy(update=change))
                ),
                obs,
            )["kind"]

        assert check(width=52) == "move" and check(width=53) == "no_candidate"
        assert (
            check(min_distance=57) == "move"
            and check(min_distance=58) == "no_candidate"
        )
        limit = 76 if i == 4 else 57
        assert (
            check(max_distance=limit) == "move"
            and check(max_distance=limit - 1) == "no_candidate"
        )
        assert check(cart="+x") == "no_candidate"
        assert (
            solve(c.model_copy(update={"continuous": True}), obs)["kind"]
            == "out_of_domain"
        )
        if i == 4:
            assert check(receivers=("+y", "+y")) == "no_candidate"
        pos = "position_" + c.axis
        action = solve(c, obs)
        for item in obs["objects"]:
            item[pos] *= -1
        assert solve(c, obs)["arguments"][c.axis] == -action["arguments"][c.axis]
    cut = fixture(0)
    c = cut.contract.model_copy(update={"door": (-240, -120, 35, 55)})
    assert solve(c, mock_read(cut))["kind"] == "no_candidate"
    # The two 23 cm openings cannot be added together.
    cut.contract = cut.contract.model_copy(
        update={"door": (-187, -173, 35, 55), "margin": 0}
    )
    cut.objects["unit_7"] = cut.objects["unit_7"].model_copy(update={"x": -180})
    assert solve(cut.contract, mock_read(cut))["kind"] != "keep"


def test_discriminating_pairs():
    table = cases()
    for a, b in [("A_left", "A_right"), ("B_low", "B_high")]:
        spans = []
        for key in (a, b):
            s = table[key][0]
            c = s.contract
            act = solve(c, mock_read(s))
            intervals = act["intervals"]
            spans.append({x for lo, hi in intervals for x in range(lo, hi + 1)})
            assert (
                act["kind"] == "move"
                and getattr(s.objects["station_A"], c.axis) not in spans[-1]
            )
            if c.opposite:
                ab = c.model_copy(
                    update={
                        "opposite": None,
                        "transfer": c.transfer.model_copy(update={"receivers": None}),
                    }
                )
                assert (
                    round(100 * solve(ab, mock_read(s))["arguments"][c.axis])
                    not in spans[-1]
                )
        assert spans[0].isdisjoint(spans[1])
    for k, (s, expected) in table.items():
        got = solve(s.contract, mock_read(s))["kind"]
        assert got == {"unsafe": "out_of_domain", "verified_move": "move"}.get(
            expected, expected
        ), k


async def check_native(root: Path, cfg) -> None:
    """Exercise SDK branches and inspect old coordinates with a separate forced control."""
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools

    trials = cases()
    root.mkdir()
    save(
        root / "allocations.json",
        {k: dict(state=s.model_dump(), expected=e) for k, (s, e) in trials.items()},
    )
    report = {}
    for key, (s, expected) in trials.items():
        assert s.origin == "engineering_control"
        d = root / key
        row = await replay(s, d, cfg)
        save(d / "row.json", row)
        decision = assess(s, row)
        entry = dict(
            outcome=decision,
            action=row["action"],
            eligible=False,
            safe=[row[b]["safe"] for b in ("keep", "candidate")],
            goals=[row[b]["goal"] for b in ("keep", "candidate")],
            stable=[row[b]["physics"]["stable"] for b in ("keep", "candidate")],
            transfer=row["candidate"]["transfer"],
            sha=digest(row),
        )
        report[key] = entry
        if decision == "verified_move":
            entry["shortcut"] = shortcut_audit(s, row)
            assert entry["shortcut"]["distinguishes"] == (key != "original")
        assert decision == expected and all(entry["stable"]), (key, entry)
        if key == "blocked":
            for bad in ("poses", "goal"):
                corrupt = deepcopy(row)
                corrupt["candidate"][bad] = {} if bad == "poses" else True
                assert assess(s, corrupt) in {"inconsistent", "incomplete"}
        if key in ("original", "behind", "full"):
            scene = native_scene(s, d / "forced")
            m = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[MOVE]
            args = dict(object_id="unit_7", x=-1.8, y=0.0, yaw=0)
            response = json.loads(
                await m.on_invoke_tool(
                    SimpleNamespace(context=None, tool_call_id="forced"),
                    json.dumps(args),
                )
            )
            proof = endpoint(s, scene)
            save(
                d / "forced.json", dict(args=args, response=response, measurement=proof)
            )
            side = proof["transfer"][0]["sides"][0]
            entry["forced"] = side
            assert (
                response["success"]
                and proof["safe"]
                and proof["goal"] == (key == "original")
            )
            assert (
                abs(side["clear_cm"] - {"original": 60, "behind": 2, "full": 0}[key])
                < 1e-5
            )
        if key in ("A_left", "B_low"):
            for post in (False, True):
                render(s, row, d, post=post)
                entry["post" if post else "pre"] = media(d, post=post)[0]
    save(root / "checks.json", report)


if __name__ == "__main__":
    import sys
    from hydra import initialize_config_dir, compose

    with initialize_config_dir(
        version_base=None, config_dir=str(Path.cwd() / "configurations")
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    asyncio.run(check_native(Path(sys.argv[1]).resolve(), cfg))
