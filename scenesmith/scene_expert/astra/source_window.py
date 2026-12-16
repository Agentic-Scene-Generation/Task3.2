"""Private X audit. A contiguous group is the unit of evidence, never one cherry-picked read."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from typing import Any

from .action_effect import PROTOCOL, READS, compare, signal
from .audit import _reply, verify
from .dev_memory import (
    ACCESS,
    ACCESS_FIRST,
    MOVE,
    PROTECTIONS,
    Card,
    Observation,
    Review,
    project,
)
from .dev_replay import encode
from .oriented import assess
from .responses_wire import Ledger, digest, parse, require, sha


def first_move(rows: list[dict], run: str) -> int | None:
    """Select by request order and action shape only, before looking at outcomes."""
    require(
        not any(r["kind"] in {"stop", "binding_unknown"} for r in rows),
        "incomplete journal",
    )
    seq = 0
    for row in rows:
        if row["kind"] != "sent":
            continue
        require(
            row["seq"] == seq + 1 and row["run"] == run and row["arm"] == "X",
            "incomplete X",
        )
        seq += 1
        if (row["stage"], row["role"], row["event"]) != (
            "furniture",
            "designer",
            "request_design_change",
        ):
            continue
        (done,) = [r for r in rows if r.get("seq") == seq and r["kind"] == "settled"]
        if not done["calls"]:
            continue
        _, steps = _reply(rows, seq, run, "X")
        if len(steps) == 1 and steps[0][0]["name"] == MOVE:
            return seq
    return None


def read_window(
    rows: list[dict], run: str, seq: int, backend: Any, values: dict[str, Any]
) -> list[dict]:
    """Rebuild the maximal read suffix since the last write in this SDK decision.

    Reopen the digest-bound runner findings. Optional raw native returns must
    agree with the ledger as well as the finding, even if independently replayed.
    """
    require(seq == first_move(rows, run), "not first repair")
    write, ((action, before, _, _),) = _reply(rows, seq, run, "X")
    frozen = backend(before)
    chain = []
    cursor = seq
    seen = {action["call_id"]}
    while cursor > 1:
        (sent,) = [r for r in rows if r["kind"] == "sent" and r["seq"] == cursor - 1]
        if sent["decision"] != write["decision"]:
            break
        group, steps = _reply(rows, cursor - 1, run, "X")
        names = {step[0]["name"] for step in steps}
        if names.isdisjoint(READS) and names <= {
            MOVE,
            "add_furniture_to_scene_tool",
            "remove_furniture_tool",
            "rescale_furniture_tool",
            "snap_to_object_tool",
        }:
            break
        require(
            names <= READS and group["event"] == write["event"],
            "mixed or unknown group",
        )
        chain.insert(0, (group, steps))
        cursor -= 1
    if not chain:
        return []
    window = [
        r
        for r in rows
        if r.get("seq") in range(cursor, seq + 1) and r["kind"] == "sent"
    ]
    require(
        [r["seq"] for r in window] == list(range(cursor, seq + 1)),
        "discontinuous decision",
    )
    start, end = rows.index(window[0]), rows.index(action)
    require(
        not any(
            r.get("phase") == "rollback"
            or r["kind"] in {"decision_start", "cut"}
            or r.get("seq") not in range(cursor, seq + 1)
            for r in rows[start:end]
        ),
        "crossed boundary",
    )
    evidence = []
    for i, (group, steps) in enumerate(chain):
        following = window[i + 1]
        require(rows.index(steps[-1][-1]) < rows.index(following), "late result")
        expected = [[a["call_id"], done["result"]] for a, _, _, done in steps]
        require(
            [v for v in following["feedback"] if v[0] in group["ids"]] == expected,
            "feedback order or hash",
        )
        for call, pre, post, done in steps:
            cid = call["call_id"]
            require(
                cid not in seen and done["changed"] is False,
                "missing or repeated read",
            )
            seen.add(cid)
            p, q = backend(pre), backend(post)
            require(
                call["name"] == p["name"]
                and call["arguments_sha"] == digest(p["proposal"])
                and done["result"] == q["feedback_sha"]
                and done.get("read_success", True) is True
                and pre["state"] == post["state"] == before["state"]
                and p["assets"] == q["assets"] == frozen["assets"],
                "read drift",
            )
            finding = q.get("read_signal")
            if cid in values:
                require(digest(values[cid]) == done["result"], "changed read")
                verified = signal(call["name"], values[cid])
                require(
                    "read_signal" not in q or finding == verified, "conflicting finding"
                )
                finding = verified
            require(isinstance(finding, dict) and finding, "unverified read")
            evidence.append(
                dict(
                    seq=group["seq"],
                    call_id=cid,
                    tool=call["name"],
                    response=group["response_sha"],
                    result=done["result"],
                    next_request=following["wire_sha"],
                    state=pre["state"],
                    assets=digest(p["assets"]),
                    findings=finding,
                    arguments=call["arguments_sha"],
                )
            )
    return evidence


def _frame(root: Path, room: Path, row: dict) -> dict:
    from ..slow_memory.repair_boundaries import asset_hashes

    pin = row["pin"]
    require(len(pin) == 64 and set(pin) <= set("0123456789abcdef"), "bad frame pin")
    path = root / "private" / pin
    require(path.resolve() == path, "redirected frame")
    raw = path.read_bytes()
    data = parse(raw)
    require(
        sha(raw) == pin
        and data["seq"] == row["seq"]
        and data["call_id"] == row["call_id_ref"]
        and data["phase"] == row["phase"]
        and data["room"] == room.name.removeprefix("room_")
        and digest(data["state"]) == row["state"]
        and asset_hashes(room, data["state"]) == data["assets"],
        "unbound frame",
    )
    return data


async def source_effect(
    event: dict,
    values: dict[str, Any],
    cfg: Any,
    out: Path,
    *,
    ledger_pin: str,
) -> dict:
    """Measure the first write even when no transferable diagnostic can be identified."""
    root, room = Path(event["archive"]), Path(event["room"])
    require(
        event["arm"] == "X" and event["split"] == "development" and root.name == "X",
        "foreign event",
    )
    with closing(
        sqlite3.connect((root / "wire.db").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = Ledger.records(db)
    run, seq = event["run"], event["group"]["seq"]
    require(
        ledger_pin == digest(rows) == event["ledger"] and first_move(rows, run) == seq,
        "changed source",
    )
    verify(event)
    (entry,) = event["calls"]
    _, ((_, before, _, _),) = _reply(rows, seq, run, "X")

    def reopen(row: dict) -> dict:
        return _frame(root, room, row)

    start = reopen(before)
    move = dict(
        call_id=entry["call_id"], name=MOVE, arguments=encode(entry["args"]).decode()
    )
    effect = await compare(
        dict(start, room_id=start["room"]),
        room,
        out,
        cfg,
        move,
        expected_result=entry["result"],
        expected_state=entry["post"],
    )
    record = dict(
        protocol=PROTOCOL,
        evidence=digest(event),
        effect=effect,
        reads=None,
        public_defect_matched=False,
        teacher=False,
        training=False,
    )
    try:
        reads = read_window(rows, run, seq, reopen, values)
        record["reads"] = reads
        accesses = [r for r in reads if r["tool"] == ACCESS]
        if not accesses:
            return record
        sent = next(
            r
            for r in rows
            if r.get("seq") == accesses[0]["seq"] and r["kind"] == "sent"
        )
        path = root / "private" / ("public_" + sent["wire_sha"] + ".json")
        require(
            path.resolve() == path and path.parent == root / "private", "public path"
        )
        obs = Observation.model_validate_json(path.read_bytes())
        require(
            digest(obs.model_dump()) == sent["public_sha"] and sent.get("public_views"),
            "missing public observation or paired views",
        )
        record["public_views"] = sent["public_views"]
        from scenesmith.agent_utils.reachability import (
            ReachabilityResult,
            format_reachability_result,
        )

        pre = effect["before"]
        report = format_reachability_result(
            ReachabilityResult(
                pre["regions"] == 1, pre["regions"], pre["ratio"], pre["blockers"]
            )
        )
        card = Card(
            kind="net_repair",
            instruction=ACCESS_FIRST,
            evidence=digest(event),
            control_supported=False,
        )
        record["public_defect_matched"] = (
            project(card, obs, obs.options) == "eligible"
            and all(r["result"] == digest(report) for r in accesses)
            and entry["args"]["object_id"] in pre["blockers"]
            and not event["rollback"]
            and not event["controller"]
        )
    except (ValueError, TypeError, KeyError, IndexError, OSError):
        record["abstain"] = "unverified_read_window"
    return record


def reviewed_procedure(
    event: dict, result: dict, review: Review, *, independent_pin: str
) -> Card | None:
    """A local effect plus double-reviewed delivery is still not a delivery contrast."""
    require(
        result["protocol"] == PROTOCOL
        and result["evidence"] == review.evidence == digest(event)
        and digest([event, result, review.model_dump()]) == independent_pin,
        "missing independent evidence",
    )
    frames = {f["phase"]: f for f in event["frames"]}
    effect = result["effect"]
    if not (
        result["public_defect_matched"]
        and effect["matched_original"]
        and effect["success"]
        and effect["effect"] == "connectivity_improved"
        and effect["pre"] == effect["hold"]
        and effect["state"] == digest(frames["runner"]["state"])
        and review.verdict() is True
        and review.readers[0].immediate_pass is True
        and review.readers[0].immediate == frames["runner"]["pin"]
        and review.readers[0].delivery == frames["final"]["pin"]
        and set(PROTECTIONS) <= set(event["guards"])
        and (
            not any("facing" in r["findings"] for r in result["reads"])
            or "facing" in event["guards"]
        )
    ):
        return None
    verdict = assess(event)
    if verdict["credit"] != "net_repair" or not verdict["Y"]:
        return None
    return Card(
        kind="net_repair",
        instruction=ACCESS_FIRST,
        evidence=independent_pin,
        control_supported=False,
    )


def sealed_source(plan: dict, journal: Path) -> tuple[list[dict], dict]:
    """Reconcile the read-only cold X seal and both ledgers before opening frames."""
    from .campaign_budget import Campaign, _held
    from .dev_cycle import SEEDS

    campaign = Campaign.model_validate(plan["campaign"])
    require(
        plan["arm"] == "X"
        and plan["kind"] == "b_x"
        and campaign.mode == "prefix_pair"
        and journal.name == campaign.campaign_id
        and journal == journal.resolve()
        and plan["bindings"]["ledger_root"] == str(journal)
        and plan["bindings"]["seed"] == SEEDS["X"],
        "unbound X root",
    )
    root = journal / "X"
    for path in (journal / "campaign.db", root / "wire.db", root / "cold.json"):
        require(path.resolve() == path and path.is_file(), "missing cold archive")
    with closing(
        sqlite3.connect((journal / "campaign.db").as_uri() + "?mode=ro", uri=True)
    ) as db:
        history = [
            parse(r[0]) for r in db.execute("SELECT body FROM entries ORDER BY seq")
        ]
    with closing(
        sqlite3.connect((root / "wire.db").as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = Ledger.records(db)
    raw = (root / "cold.json").read_bytes()
    seal = parse(raw)
    require(
        history[0]["pin"] == digest(plan["campaign"])
        and not _held(history)
        and [r["proof"] for r in history if r["kind"] == "closed" and r["arm"] == "X"]
        == [sha(raw)]
        and [r["local"] for r in history if r.get("arm") == "X" and "local" in r]
        == [digest(r) for r in rows if r["kind"] in ("sent", "settled", "stop")]
        and seal["ledger"] == digest(rows)
        and seal["run"] == campaign.segments["X"].run
        and seal["layout"]["seed"] == SEEDS["X"]
        and seal["review_required"] is True
        and [r["sha256"] for r in rows if r["kind"] == "house"] == [seal["house"]],
        "changed or incomplete cold evidence",
    )
    return rows, seal


async def replay_cold(plan: dict, journal: Path, workspace: Path) -> str:
    """Replay once outside the original archive. A missing opportunity cannot trigger Y."""
    from omegaconf import OmegaConf
    from .audit import collect
    from .prefix_pair import store

    rows, seal = sealed_source(plan, journal)
    seq = first_move(rows, seal["run"])
    require(
        workspace.resolve() == workspace and not workspace.is_relative_to(journal),
        "audit isolation",
    )
    workspace.mkdir(mode=0o700)
    record = dict(
        protocol=PROTOCOL,
        source=seal["ledger"],
        seq=seq,
        executed=False,
        effect=None,
        teacher=False,
        training=False,
        reason="no_first_move",
    )
    if seq is not None:
        root = journal / "X"
        try:
            event = dict(
                collect(root, seq, seal["run"], "X"),
                archive=str(root),
                run=seal["run"],
                arm="X",
                split="development",
            )
            cfg = OmegaConf.create(plan["resolved_config"]["furniture_agent"])
            result = await source_effect(
                event, {}, cfg, workspace, ledger_pin=seal["ledger"]
            )
            record.update(
                executed=True,
                result=result,
                effect=result["effect"]["effect"],
                reason="independent_review_required",
            )
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            OSError,
            RuntimeError,
            sqlite3.Error,
        ) as exc:
            record.update(
                executed=None, reason="unverified_replay", error=type(exc).__name__
            )
    return store(workspace / "source_effect.json", encode(record))
