"""Read-only reconstruction of a single designer reply from private native witnesses."""

from __future__ import annotations

from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from .responses_wire import Ledger, digest, parse, require, sha
from ..slow_memory.repair_boundaries import asset_hashes


@lru_cache(maxsize=1)
def checker() -> str:
    """Pin the geometry adapter, critic and credit code in this review process."""
    base = Path(__file__).resolve().parents[2]
    files = sorted((base / "scenebenchmark_critic").rglob("*.py"))
    files += [
        base / name
        for name in (
            "agent_utils/room.py",
            "scene_expert/memory/evidence.py",
            "scene_expert/astra/oriented.py",
            "scene_expert/astra/audit.py",
        )
    ]
    return digest({p.relative_to(base).as_posix(): sha(p.read_bytes()) for p in files})


def measure(state: dict, room: Path, contract: dict) -> dict:
    """Use native world bounds and semantic yaw, never the supplied diagnostics."""
    import numpy as np
    from scenesmith.agent_utils.room import SceneObject
    from scenesmith.scenebenchmark_critic.adapter import _object_to_geometry
    from scenesmith.scenebenchmark_critic.metrics.functional_dependency.extensions.intent_contract import (
        evaluate_intent_contract_extensions,
    )

    objects = {}
    for key, value in state["objects"].items():
        require(
            value["object_id"] == key and "center_xy" not in value, "non-native object"
        )
        if value["object_type"] == "furniture":
            require(
                value["scale_factor"] > 0 and value["bbox_min"] and value["bbox_max"],
                "unmeasured object",
            )
            objects[key] = SceneObject.from_dict(value, scene_dir=room)
    scene = SimpleNamespace(objects=objects, room_id=room.name.removeprefix("room_"))
    geometry = [
        _object_to_geometry(obj, scene, np.zeros(3)) for obj in objects.values()
    ]
    pack = dict(
        stage="furniture",
        intent_contract=contract,
        scene_geometry=dict(objects=geometry),
    )
    results = evaluate_intent_contract_extensions(pack) if objects else []
    return dict(case_pack=pack, results=results)


def _one(rows: list, kind: str) -> dict:
    (row,) = (r for r in rows if r["kind"] == kind)
    return row


def _reply(rows: list, seq: int, run: str, arm: str) -> tuple:
    group = [r for r in rows if r.get("seq") == seq]
    sent, done, sdk = (_one(group, k) for k in ("sent", "settled", "sdk"))
    if any(r["kind"] == "http_receipt" for r in group):
        # Legacy streams predate transport receipts. A receipt in a new stream
        # must occur exactly once, before settlement, with matching metering.
        receipt = _one(group, "http_receipt")
        require(
            group[:4] == [sent, receipt, done, sdk]
            and receipt["http"] == 200
            and receipt["status"] == "completed"
            and receipt["model"] == done["model"]
            and receipt.get("error") is None
            and receipt.get("incomplete") is None
            and receipt["usage"] == {
                "input_tokens": done["input"],
                "output_tokens": done["output"],
                "total_tokens": done["input"] + done["output"],
            },
            "inconsistent transport receipt",
        )
        group = [sent, done, sdk, *group[4:]]
    require(
        group[:3] == [sent, done, sdk]
        and sdk["response"] == done["response"]
        and (sent["run"], sent["arm"], sent["stage"], sent["role"])
        == (run, arm, "furniture", "designer")
        and sent["decision"]
        and sent["wire_sha"],
        "wrong response",
    )
    ids = done["calls"]
    require(
        ids and len(set(ids)) == len(ids) and len(group) == 3 + 4 * len(ids),
        "incomplete tool group",
    )
    steps = []
    for i, cid in enumerate(ids):
        start, pre, post, end = group[3 + 4 * i : 7 + 4 * i]
        require(
            [r["kind"] for r in (start, pre, post, end)]
            == ["executing", "frame", "frame", "executed"]
            and pre["phase"] == "before"
            and post["phase"] == "runner"
            and start["call_id"]
            == pre["call_id_ref"]
            == post["call_id_ref"]
            == end["call_id"]
            == cid
            and end["result"],
            "unordered execution",
        )
        steps.append((start, pre, post, end))
    first = rows.index(steps[0][0])
    require(rows[first : first + 4 * len(ids)] == group[3:], "overlapping tools")
    return (
        dict(
            seq=seq,
            decision=sent["decision"],
            wire=sent["wire_sha"],
            response=done["response"],
            response_sha=done["response_sha"],
            ids=ids,
            feedback=sent.get("feedback", []),
            event=sent.get("event"),
        ),
        steps,
    )


def collect(root: Path, seq: int, run: str, arm: str) -> dict:
    """Reopen the original DB, every snapshot, current asset bytes and final single room."""
    with closing(
        sqlite3.connect((root / "wire.db").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = Ledger.records(db)
    require(
        not any(r["kind"] in ("stop", "binding_unknown") for r in rows),
        "incomplete ledger",
    )
    group, steps = _reply(rows, seq, run, arm)
    group["returned_feedback"] = [
        pair
        for r in rows
        if r["kind"] == "sent"
        and r["decision"] == group["decision"]
        and r["seq"] == seq + 1
        for pair in r.get("feedback", [])
        if pair[0] in group["ids"]
    ]
    if len(steps) == 1 and steps[0][0]["name"] == "move_furniture_tool":
        starts = [
            r
            for r in rows
            if r["kind"] == "decision_start" and r["decision"] == group["decision"]
        ]
        sent = next(r for r in rows if r["kind"] == "sent" and r["seq"] == seq)
        require(
            len(starts) == 1
            and rows.index(starts[0]) < rows.index(sent)
            and all(
                starts[0][k] == sent[k]
                for k in ("run", "arm", "stage", "role", "event")
            )
            and group["returned_feedback"]
            == [[steps[0][0]["call_id"], steps[0][-1]["result"]]]
            and any(r["kind"] == "sdk" and r["seq"] == seq + 1 for r in rows),
            "missing decision or visible return",
        )
    house = _one(rows, "house")
    path = Path(house["path"]).resolve()
    require(
        path.is_relative_to((root / "scene").resolve())
        and path.parts[-2:] == ("combined_house", "house_state.json"),
        "foreign house",
    )
    raw = path.read_bytes()
    require(sha(raw) == house["sha256"], "changed final house")
    ((room_id, final),) = parse(raw)["rooms"].items()
    room = path.parents[1] / ("room_" + room_id)
    require(room.resolve().parent == path.parents[1] and room.is_dir(), "room mismatch")
    ledger_frames = [r for r in rows if r["kind"] == "frame"]
    (prefix,) = (r for r in ledger_frames if r["phase"] == "prefix")
    (furniture,) = (r for r in ledger_frames if r["phase"] == "furniture")
    require(
        rows.index(prefix)
        < rows.index(steps[0][0])
        < rows.index(steps[-1][-1])
        < rows.index(furniture)
        < rows.index(house),
        "stage order",
    )
    timeline = ledger_frames[ledger_frames.index(prefix) :]
    payloads = []
    for row in timeline:
        pin = row["pin"]
        require(
            len(pin) == 64 and all(c in "0123456789abcdef" for c in pin),
            "invalid witness",
        )
        raw = (root / "private" / pin).read_bytes()
        require(sha(raw) == pin, "changed witness")
        data = parse(raw)
        require(
            data["room"] == room_id
            and data["phase"] == row["phase"]
            and digest(data["state"]) == row["state"]
            and data.get("seq") == row["seq"]
            and data.get("call_id") == row["call_id_ref"]
            and data["assets"] == asset_hashes(room, data["state"]),
            "unbound state or asset",
        )
        payloads.append(data)
    require(payloads[0]["checker"] == checker(), "checker drift")
    contract = payloads[0]["contract"]
    calls = []
    for start, pre, post, end in steps:
        before = payloads[timeline.index(pre)]
        after = payloads[timeline.index(post)]
        require(after["feedback_sha"] == end["result"], "tool feedback mismatch")
        require(
            start["arguments_sha"] == digest(before["proposal"])
            and start["name"] == before["name"],
            "proposal mismatch",
        )
        if calls:
            require(calls[-1]["post"] == pre["state"], "unexplained tool boundary")
        calls.append(
            dict(
                call_id=start["call_id"],
                name=start["name"],
                args=before["proposal"],
                returned=True,
                pre=pre["state"],
                post=post["state"],
                result=end["result"],
                native=after.get("native"),
                room_type=before.get("room_type"),
            )
        )
    begin = timeline.index(steps[0][1])
    last = timeline.index(steps[-1][2])
    phases = [r["phase"] for r in timeline]
    adopted = phases.index("adopted", last + 1)
    returned = phases.index("returned", adopted + 1)
    require(
        returned < phases.index("furniture")
        and "returned" not in phases[last + 1 : adopted],
        "missing adoption",
    )
    # Non-mutating intervening observations are retained. Never credit a later reply's edit.
    next_writer = None
    for row in timeline[last + 1 : adopted + 1]:
        if row["state"] == timeline[last]["state"]:
            continue
        next_writer = "unknown"
        if row["phase"] == "rollback":
            next_writer = "controller"
        elif row["phase"] == "runner" and row["seq"] != seq:
            _, writes = _reply(rows, row["seq"], run, arm)
            if any(
                post == row
                and pre["state"] == timeline[last]["state"]
                and start["name"] == "move_furniture_tool"
                for start, pre, post, end in writes
            ):
                next_writer = "model"
        break
    controller = next_writer == "controller"
    labels = {
        begin: "before",
        last: "runner",
        adopted: "adopted",
        returned: "returned",
        phases.index("furniture"): "furniture",
    }
    frames = []
    for n, data in enumerate(payloads):
        if begin < n < last and phases[n] == "before":
            continue  # equality with the preceding post-state was verified above
        phase = labels.get(
            n, "prior" if n < begin else "step" if n < last else "subsequent"
        )
        frames.append(
            dict(
                phase=phase,
                pin=timeline[n]["pin"],
                state=data["state"],
                assets=data["assets"],
            )
        )
    frames.append(
        dict(
            phase="final",
            pin=house["sha256"],
            state=final,
            assets=asset_hashes(room, final),
        )
    )
    for frame in frames:
        frame["report"] = dict(
            measure(frame["state"], room, contract),
            frame_sha256=frame["pin"],
            checker=checker(),
            assets_sha256=digest(frame["assets"]),
        )
    return dict(
        room=str(room),
        group=group,
        calls=calls,
        frames=frames,
        checker=checker(),
        controller=controller,
        next_writer=next_writer,
        rollback="rollback" in phases[begin:],
        ledger=digest(rows),
    )


def verify(event: dict) -> None:
    """Compare all submitted observations against the original in-place evidence."""
    evidence = collect(
        Path(event["archive"]), event["group"]["seq"], event["run"], event["arm"]
    )
    for key in ("room", "group", "calls", "checker", "ledger", "next_writer"):
        require(digest(evidence[key]) == digest(event[key]), "unbound reply")
    require(not evidence["rollback"] or event["rollback"] is True, "concealed rollback")
    require(
        not evidence["controller"] or event["controller"] is True, "unattributed change"
    )
    identities = {}
    for raw, frame in zip(evidence["frames"], event["frames"], strict=True):
        require(
            digest(raw) == digest({k: frame[k] for k in raw}), "stale frame or report"
        )
        for oid, obj in raw["state"]["objects"].items():
            if obj["object_type"] != "furniture":
                continue
            assets = {
                k: raw["assets"][obj[k]]
                for k in ("geometry_path", "sdf_path")
                if obj.get(k)
            }
            require(assets, "missing asset identity")
            identity = digest(
                [
                    assets,
                    obj["scale_factor"],
                    obj["bbox_min"],
                    obj["bbox_max"],
                    obj["name"],
                ]
            )
            require(
                identities.setdefault(oid, identity) == identity, "asset substitution"
            )


def corroborated(event: dict, review: dict) -> bool:
    """PI pins the independently supplied A replay and all per-frame guard readings."""
    proof = review.get("replay")
    if not isinstance(proof, dict) or proof.get("producer") != "A":
        return False
    calls = event["calls"]
    return (
        _matched_replay(event, proof.get("native_replay"))
        and proof.get("run") == event["run"]
        and proof.get("group") == event["group"]
        and proof.get("checker") == event["checker"]
        and proof.get("ledger") == event["ledger"]
        and proof.get("pre") == calls[0]["pre"]
        and proof.get("steps")
        == [[c["call_id"], c["post"], c["result"]] for c in calls]
        and proof.get("observations")
        == [
            digest(
                [
                    f["pin"],
                    f["assets"],
                    f["report"],
                    f["protected"],
                    f["front"],
                    f["front_visible"],
                ]
            )
            for f in event["frames"]
        ]
        and proof.get("house") == event["frames"][-1]["pin"]
    )


def handoff(event: dict) -> dict:
    """Build A's private replay input from the archived moves. No replay verdict here."""
    from ..slow_memory.repair_group import MOVE, checked_steps
    from ..slow_memory.repair_index import delta

    verify(event)
    group = event["group"]
    did = group["decision"]
    rid = str(group["seq"])
    room = Path(event["room"])

    def cut(frame: dict) -> dict:
        return dict(state=frame["state"], assets=frame["assets"])

    frames = {
        f["phase"]: cut(f)
        for f in event["frames"]
        if f["phase"] in ("before", "runner", "adopted", "returned")
    }
    edits, actions, results = [], [], {}
    prior = frames["before"]
    posts = [cut(f) for f in event["frames"] if f["phase"] in ("step", "runner")]
    for n, (call, post) in enumerate(zip(event["calls"], posts, strict=True)):
        cid, args = call["call_id"], call["args"]
        native = call["native"]
        require(
            call["name"] == MOVE
            and native
            and isinstance(native["raw"], str)
            and digest(native["raw"]) == call["result"]
            and digest(parse(native["raw"])) == digest(native["output"]),
            "missing native move feedback",
        )
        action = dict(
            id=cid, name=MOVE, arguments=args, model_selected_coordinates=True
        )
        actions.append(action)
        results[did, cid] = native["raw"]
        witness = dict(
            decision_id=did,
            call_id=cid,
            name=MOVE,
            arguments=args,
            object_id=args["object_id"],
            observed=True,
            isolated=True,
            before=native["before"],
            after=native["after"],
            scene_changed=call["pre"] != call["post"],
            output=native["raw"],
            step=dict(
                request_id=rid,
                ordinal=n,
                patch=delta(prior, post),
                input_sha256=digest([cid, MOVE, args]),
                result_sha256=digest(native["output"]),
            ),
        )
        edits.append(dict(action=action, status="verified_edit", witness=witness))
        prior = post
    frames["before"] = dict(
        frames["before"],
        room_id=room.name.removeprefix("room_"),
        room_type=event["calls"][0]["room_type"],
    )
    reply = dict(
        decision_id=did,
        request_id=rid,
        request_sha256=group["wire"],
        response_sha256=group["response_sha"],
        actions=actions,
    )
    sample = dict(
        room=room,
        decision_id=did,
        calls=[reply],
        results=results,
        edits=edits,
        completed=group["ids"],
        overlap=False,
        frames=frames,
        hashes={k: digest(v["state"]) for k, v in frames.items()},
    )
    checked_steps(sample, actions, edits)
    return sample


def _keep_digest(sample: dict) -> str:
    from ..slow_memory.repair_fork import restore
    from ..slow_memory.repair_edits import _objects

    return digest(_objects(restore(sample)))


def _matched_replay(event: dict, report: dict) -> bool:
    """Cross-check A's ordered native response under the external PI pin."""
    from ..slow_memory.repair_group import MOVE

    calls = event["calls"]
    if not any(c["name"] == MOVE for c in calls):
        return False  # no independent native replay for first placement yet
    if not report or not all(c["name"] == MOVE for c in calls):
        return False
    try:
        sample = handoff(event)
        reply = sample["calls"][0]
        return (
            all(
                report[k] == reply[k]
                for k in (
                    "decision_id",
                    "request_id",
                    "request_sha256",
                    "response_sha256",
                )
            )
            and report["keep_sha256"] == _keep_digest(sample)
            and report["training_authorized"] is False
            and report["bank_write"] is False
            and report["before_sha256"]
            == sample["edits"][0]["witness"]["step"]["patch"]["start"]
            and all(
                row["call_id"] == action["id"]
                and row["input_sha256"] == step["input_sha256"]
                and row["result_sha256"] == step["result_sha256"]
                and row["frame_sha256"] == step["patch"]["end"]
                for row, action, step in zip(
                    report["steps"],
                    reply["actions"],
                    [e["witness"]["step"] for e in sample["edits"]],
                    strict=True,
                )
            )
        )
    except (KeyError, ValueError, TypeError, OSError):
        return False


def sequence(events: list[tuple[dict, dict]]) -> dict:
    """Count contiguous native steps for offline coverage only. Never synthesize a move."""
    abstain = dict(eligible=False, read_only=True)
    if len(events) < 2:
        return abstain
    try:
        first = events[0][0]
        previous = None
        ordered = []
        for i, (e, proof) in enumerate(events):
            verify(e)
            group = e["group"]
            (call,) = e["calls"]
            cid = call["call_id"]
            if (
                any(
                    e[k] != first[k]
                    for k in ("run", "arm", "ledger", "room", "checker")
                )
                or group["decision"] != first["group"]["decision"]
                or group["event"] != "request_design_change"
                or group["seq"] != first["group"]["seq"] + i
                or e["rollback"]
                or e["controller"]
                or e["next_writer"] != ("model" if i < len(events) - 1 else None)
                or call["native"]["output"].get("success") is not True
                or call["pre"] == call["post"]
                or cid in ordered
                or group["returned_feedback"] != [[cid, call["result"]]]
                or not _matched_replay(e, proof)
                or previous
                and (
                    previous["post"] != call["pre"]
                    or previous["args"]["object_id"] != call["args"]["object_id"]
                    or [previous["call_id"], previous["result"]]
                    not in group["feedback"]
                )
            ):
                return abstain
            previous = call
            ordered.append(cid)
        return dict(eligible=True, read_only=True, ordered=ordered)
    except (KeyError, ValueError, TypeError, OSError):
        return abstain
