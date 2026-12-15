"""Read-only A-side consumer for B's paired, offline move receipts."""

import json
import math
from pathlib import Path

from ..astra.responses_wire import digest
from ..prospective_sources import verified_bytes
from .contract import require


def _arm(case: dict, arm: str, decision: dict | None, ordinal: int | None) -> dict:
    pool, rank = case["choices"], case["rank"]
    lane = case["arms"][arm]
    (write,) = lane["writes"]
    entry = pool[rank["program" if arm == "P" else "selected"]]
    args = entry["args"]
    origin = "checked_program" if decision is None else "checked_fixture"
    require(
        write["origin"] == origin
        and write["tool"] == "move_furniture_tool"
        and all(write[k] is True for k in ("accepted", "executed", "unchanged"))
        and write["delivery"] is None
        and write["unit"] == "m"
        and args["yaw"] is None
        and write["pre"] == case["pre"]
        and write["post"]
        and write["post"] != write["pre"]
        and write["constraints"] == case["rules"]
        and write["frozen"] == rank["frozen"]
        and write["candidate"] == entry["id"]
        and write["sent"]
        == write["expected"]
        == digest(args)
        == digest(write["signed_args"])
        == digest(write["sent_args"]),
        "move attribution or execution drift",
    )
    xy = [args["x"], args["y"]]
    landed = write["landed"][:2]
    require(
        len(landed) == 2
        and all(type(v) in (int, float) and math.isfinite(v) for v in xy + landed)
        and math.dist(landed, xy) < 1e-8,
        "move landing drift",
    )
    if decision is not None:
        s = write["selection"]
        z = lane["outcome"]
        require(
            decision["protocol"] == case["protocol"]
            and digest(decision["rank"]) == digest(rank)
            and digest(decision["selections"][arm]) == digest(s)
            and s["arm"] == arm
            and s["selected"] == entry["id"]
            and s["program"] == pool[rank["program"]]["id"]
            and s["serial"] == digest([case["protocol"], ordinal, arm])
            and s["condition"] == rank["mode"]
            and s["mode"] == "isolated_mock_only"
            and s["source_version"] == rank["pool"]
            and s["pre"] == write["pre"]
            and s["constraints"] == write["constraints"]
            and s["frozen"] == write["frozen"]
            and s["args"] == write["sent"]
            and z["actor"] == "script_fixture"
            and z["pre"] == write["post"]
            and z["delivery"] is None,
            "selection, serial or continuation drift",
        )
    return dict(
        origin=origin,
        arm=arm,
        pre=write["pre"],
        rules=case["rules"],
        pool=rank["frozen"],
        candidate=write["candidate"],
        args=write["sent"],
        landed=write["landed"],
        post=write["post"],
        delivery=None,
        expert=False,
    )


def read_pair(
    case: dict, decision: dict | None = None, ordinal: int | None = None
) -> list[dict]:
    """Check two arms against their own locked choices, never infer a win from a split."""
    require(
        (decision is None) == (ordinal is None)
        and not case["arms"]["H"]["writes"]
        and case["rank"]["delivery"] is None
        and digest(case["choices"]) == case["rank"]["frozen"],
        "unfrozen pool or future information",
    )
    for item in case["choices"].values():
        content = {k: v for k, v in item.items() if k != "id"}
        require(
            item["id"] == digest([case["pre"], case["rules"], content]),
            "candidate drift",
        )
    return [_arm(case, arm, decision, ordinal) for arm in "PM"]


def consume_controls(folder: Path, checks_sha256: str, blind_sha256: str) -> dict:
    """Read two pinned public controls and their entire frozen blind ledger. No writes."""
    checks = json.loads(verified_bytes(folder / "checks.json", checks_sha256))[
        "choices"
    ]
    blind = json.loads(verified_bytes(folder / "blind.json", blind_sha256))[
        "test_blind_forks"
    ]
    require(
        digest(blind["pool"]) == blind["source_version"]
        and digest(blind["decisions"]) == blind["frozen"],
        "blind inputs drift",
    )
    rows = []
    splits = []
    for cid in (461, 467):
        pair = read_pair(
            checks[f"tests/unit/test_astra_choices.py::test_public_sdk_triplet[{cid}]"]
        )
        rows.extend(pair)
    for i, (trial, decision) in enumerate(
        zip(blind["trials"], blind["decisions"], strict=True)
    ):
        require(trial["rank"]["pool"] == blind["source_version"], "wrong blind pool")
        p, m = read_pair(trial, decision, i)
        rows.extend([p, m])
        if p["candidate"] != m["candidate"]:
            splits.append([i, trial["rank"]["mode"], p["post"] != m["post"]])
    return dict(
        arms=len(rows),
        rows_sha256=digest(rows),
        splits=splits,
        expert_rows=0,
        offline_only=True,
        training_authorized=False,
        delivery=None,
    )
