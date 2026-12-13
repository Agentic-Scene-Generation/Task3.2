"""Recompute local evidence, keep every allocation, reconstruct only legal student turns."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.native_completion import inspect_final_views
from .demonstration_sources import State, digest, validate_controls
from .demonstration_solver import QUERY, MOVE, solve, footprints
from .demonstration_replay import message

SCHEMA = "sceneexpert.local_demonstrations.v1"


def assess(state: State, row: dict, *, decoded: bool = False) -> str:
    """Validate one query, optional move and independent diagnostic readback."""
    receipts = row["receipts"]
    first, last = receipts[0], receipts[-1]
    before = json.loads(first["output"])
    after = json.loads(last["output"])
    action = solve(state.contract, before)
    if decoded:
        # A legal alternative endpoint counts even if the student did not
        # choose the teacher's maximum-clearance point. Never use this for export.
        if action["kind"] != "move":
            return "inconsistent"
        if row["action"]["kind"] == "move":
            args = row["action"]["arguments"]
            if (
                row["action"].get("name") != MOVE
                or set(args) != {"x", "y", "yaw", "object_id"}
                or args["object_id"] != action["arguments"]["object_id"]
                or args["yaw"] != action["arguments"]["yaw"]
                or any(type(args[k]) not in (float, int) for k in ("x", "y", "yaw"))
            ):
                return "inconsistent"
            action = row["action"]
        elif row["action"] == {"kind": "no_candidate"}:
            action = row["action"]
        else:
            return "inconsistent"
    move = action["kind"] == "move"
    # v1 recorded a measured off-rail no-op as unobservable. Reclassify
    # only this diagnostic after the same two reads, protection and pose checks.
    legacy_off_rail = (
        not decoded
        and state.contract.transfer is None
        and action == {"kind": "out_of_domain"}
        and row["action"] == {"kind": "unobservable"}
    )
    expected = [("observe", QUERY, {})]
    if move:
        expected.append(("place", MOVE, action["arguments"]))
    expected.append(("verify", QUERY, {}))
    if (
        row["decision_id"] != digest(state.model_dump())
        or row["layout_sha"] != state.layout_sha
        or row["tool_schema_sha"] != digest(row["tools"])
        or (row["action"] != action and not legacy_off_rail)
        or len(receipts) != len(expected)
        or digest(after) != row["final_sha"]
    ):
        return "inconsistent"
    for turn, (receipt, (cid, name, args)) in enumerate(zip(receipts, expected)):
        if (
            receipt["turn"] != turn
            or receipt["decision_id"] != row["decision_id"]
            or (receipt["id"], receipt["name"]) != (cid, name)
            or digest(receipt["arguments"]) != digest(args)
        ):
            return "inconsistent"
    keep, candidate = row["keep"], row["candidate"]
    for branch in (keep, candidate):
        if branch["safe"] is not True or branch["physics"]["stable"] is not True:
            return "unsafe"
        if (
            set(branch["poses"]) != set(state.objects)
            or type(branch["goal"]) is not bool
        ):
            return "incomplete"
        if state.contract.transfer:
            measures = branch["transfer"]
            if len(measures) != 2 or (
                branch["goal"] and not any(p["passed"] for p in measures)
            ):
                return "inconsistent"
    if not move and (
        before != after
        or keep["poses"] != candidate["poses"]
        or keep["goal"] != candidate["goal"]
        or keep.get("transfer") != candidate.get("transfer")
    ):
        return "inconsistent"
    for obs in (before, after):
        if (
            obs["success"] is not True
            or len(obs["objects"]) != obs["furniture_count"]
            or {o["object_id"]: o["description"] for o in obs["objects"]}
            != {k: a.description for k, a in state.objects.items()}
            or len(obs["objects"]) != len(state.objects)
        ):
            return "incomplete"
    if action["kind"] == "unobservable":
        return "unobservable" if not keep["goal"] else "inconsistent"
    observed = footprints(before)
    final = footprints(after)
    if set(observed) != set(state.objects) or set(final) != set(observed):
        return "incomplete"
    for branch, boxes in ((keep, observed), (candidate, final)):
        for key, box in boxes.items():
            pose = branch["poses"][key]
            spec = state.objects[key]
            w, d = (spec.depth, spec.width) if spec.yaw else (spec.width, spec.depth)
            if (
                any(abs(pose[i][3] * 100 - box[i]) > 1e-5 for i in (0, 1))
                or (box[2] * 2, box[3] * 2, box[4]) != (w, d, spec.yaw)
                or (branch is keep and box[:2] != (spec.x, spec.y))
            ):
                return "inconsistent"
    if not move:
        if action["kind"] == "keep":
            return "keep" if keep["goal"] is True else "inconsistent"
        if action["kind"] not in {"no_candidate", "out_of_domain"} or keep["goal"]:
            return "inconsistent"
        return action["kind"]
    args = action["arguments"]
    key = args["object_id"]
    result = json.loads(receipts[1]["output"])
    if (
        result.get("success") is not True
        or result.get("object_id") != key
        or result.get("error")
        or result.get("error_type")
    ):
        return "incomplete"
    if (
        {k for k in observed if observed[k] != final[k]} != {key}
        or any(
            abs(final[key][i] / 100 - args[k]) > 1e-6 for i, k in enumerate(("x", "y"))
        )
        or any(keep["poses"][k] != candidate["poses"][k] for k in observed if k != key)
    ):
        return "inconsistent"
    if keep["goal"] is not False or candidate["goal"] is not True:
        return "no_improvement"
    if decoded:
        c = state.contract
        u = args[c.axis] * 100
        if not any(
            a + c.margin <= round(u) <= b - c.margin
            for a, b in solve(c, before)["intervals"]
        ):
            return "no_improvement"
    return "verified_move"


def shortcut_audit(state: State, row: dict) -> dict:
    """Test center copying and removal of the receiver constraint on public data."""
    c = state.contract
    obs = json.loads(row["receipts"][0]["output"])
    boxes = footprints(obs)
    spans = row["action"]["intervals"]

    def legal(x):
        return any(a <= x <= b for a, b in spans)

    centers = [boxes[k][int(c.axis == "y")] for k in c.stations]
    result = dict(center_valid=any(legal(x) for x in centers))
    if c.opposite:
        reduced = c.model_copy(
            update=dict(
                opposite=None,
                transfer=c.transfer.model_copy(update={"receivers": None}),
            )
        )
        other = solve(reduced, obs)
        result["without_receiver"] = other
        result["receiver_required"] = other["kind"] == "move" and not legal(
            round(other["arguments"][c.axis] * 100)
        )
    result["distinguishes"] = not result["center_valid"] and result.get(
        "receiver_required", True
    )
    return result


def student_turns(state: State, row: dict, images: list[bytes]) -> list[dict]:
    """Only an already observed prefix gets images. Audit reads never enter context."""
    if assess(state, row) != "verified_move":
        raise ValueError("unverified edit")
    content = [dict(type="text", text=state.contract.instruction())]
    if state.observed:
        if len(images) != 2:
            raise ValueError("missing observation views")
        for data in images:
            content.append(
                dict(
                    type="image_url",
                    image_url=dict(
                        url="data:image/png;base64," + base64.b64encode(data).decode()
                    ),
                )
            )
    prefix = [dict(role="user", content=content)]
    query = message(QUERY, {}, "observe")

    def pair(prompt: list, answer: dict) -> dict:
        return dict(
            prompt=prompt,
            assistant=answer,
            tools=row["tools"],
            chat_template_kwargs={"enable_thinking": False},
        )

    turns = [] if state.observed else [pair(prefix, query)]
    current = prefix + [
        query,
        dict(role="tool", tool_call_id="observe", content=row["receipts"][0]["output"]),
    ]
    turns.append(pair(current, message(MOVE, row["action"]["arguments"], "place")))
    return turns


def media(directory: Path, *, post: bool = False) -> tuple[dict, list[bytes]]:
    """Verify both cameras against the pre-action blend before embedding bytes."""
    from io import BytesIO
    from PIL import Image

    record = inspect_final_views(
        directory / ("post/candidate/scene.blend" if post else "keep/scene.blend"),
        output=directory,
        project_root=directory,
        side="production_default_corner",
    )
    images = []
    for view in record["final_views"]:
        data = Path(view["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != view["sha256"]:
            raise ValueError("image changed during read")
        with Image.open(BytesIO(data)) as im:
            view["rgb_sha256"] = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        images.append(data)
    return record, images


def audit(
    states: list[State], root: Path, policy: dict, review: dict | None = None
) -> dict:
    """Fail closed on incomplete evidence. Approval binds state, replay, views and policy."""
    ledger = []
    trajectories = []
    for i, state in enumerate(states):
        directory = root / str(i)
        entry = dict(
            origin=state.origin,
            split=state.split,
            family=state.family,
            parent_sha=state.parent_sha,
            relation="bracket" if state.contract.opposite else "dock",
            observed=state.observed,
            namespace=state.namespace,
            intervention_id=state.intervention_id,
            layout_sha=state.layout_sha,
            decision_id=digest(state.model_dump()),
            policy_sha=digest(policy),
            fast_sha=policy["fast_sha256"],
            eligible=False,
            evidence_level="unknown",
            producer=dict(
                proposer=(
                    "transfer_cm_v2" if state.contract.transfer else "interval_cm_v1"
                ),
                rewritten=False,
                verifier="mesh_drake_v2",
            ),
        )
        if state.intervention_id == "blocked":
            entry["blocked_reason"] = (
                state.blocked_reason
                if state.origin == "authored_synthetic"
                else "no_candidate"
            )
        ledger.append(entry)
        try:
            row = json.loads((directory / "row.json").read_bytes())
            views, images = media(directory)
            if digest(row["views"]) != digest(views):
                raise ValueError("view binding changed")
            if state.contract.transfer and digest(row["post_views"]) != digest(
                media(directory, post=True)[0]
            ):
                raise ValueError("post-action evidence changed")
            for idx, key in enumerate(state.objects):
                for branch in ("candidate", "keep"):
                    raw = (directory / branch / f"asset_{idx}.obj").read_bytes()
                    if hashlib.sha256(raw).hexdigest() != row["meshes"][key]:
                        raise ValueError("mesh changed")
            outcome = assess(state, row)
            entry.update(
                outcome=outcome,
                branch_sha=digest(row),
                tool_schema_sha=row["tool_schema_sha"],
                evidence_level=(
                    "software" if state.origin == "engineering_control" else "unknown"
                ),
            )
            if outcome != "verified_move":
                continue
            if state.contract.transfer:
                entry["shortcut"] = shortcut_audit(state, row)
            turns = student_turns(state, row, images)
            entry["visible_prefix_sha"] = [
                digest([t["prompt"], t["tools"]]) for t in turns
            ]
            entry["turns_sha"] = digest(turns)
            entry["review_key"] = digest(entry)
            if (
                state.origin != "authored_synthetic"
                or state.split != "train"
                or not entry.get("shortcut", {}).get("distinguishes")
                or not review
            ):
                continue
            if entry["review_key"] not in review["accepted"]:
                continue
            entry.update(eligible=True, evidence_level="local_verified")
            trajectories.append(dict(**entry, calls=turns))
        except (
            OSError,
            ValueError,
            IndexError,
            KeyError,
            TypeError,
            OverflowError,
        ) as exc:
            entry.update(outcome="incomplete", reason=str(exc))
    result = dict(
        schema=SCHEMA,
        ledger=ledger,
        trajectories=trajectories,
        processor_sha256=policy["processor_sha256"],
        base_sha256=policy["base_sha256"],
        behavior_condition=policy["condition"],
        fast_write=False,
    )
    try:
        validate_controls(ledger)
    except ValueError as exc:
        result["quarantine"] = str(exc)
        result["trajectories"] = []
        for entry in ledger:
            entry["eligible"] = False
    return result
