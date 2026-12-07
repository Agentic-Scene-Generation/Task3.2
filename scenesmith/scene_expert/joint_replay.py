"""Explicit CPU tool transaction for an approved, previously exposed TRAIN decision."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic

from scenesmith.scene_expert.group_census import SOURCE, official_rows, row_sha256
from scenesmith.scene_expert.replay_provenance import bound_file, bound_json
from scenesmith.scene_expert.slow_memory.paired import digest, read_json, write_json
from scenesmith.scene_expert.joint_repair import _labels, transact


def exposed_plan(root: Path) -> dict:
    """Freeze the PI-reviewed 407 engineering input, independent of proposal logic."""
    (row,) = [row for row in official_rows(root / SOURCE) if row["ID"] == "407"]
    attempt = Path(
        "outputs/slow_memory/qwen38_design_pairs_091_count_conservation/attempts/attempt_000"
    )
    group = attempt / "runs/paired_initial/group_002"
    slot = group / "B"
    paths = dict(
        selected=attempt / "selected_tasks.json",
        snapshot=group / "snapshot.json",
        identity=group / "identity.json",
        state=slot / "raw_state.json",
        result=slot / "result.json",
        report=slot / "report.json",
        first_request=slot / "first_request.json",
    )
    refs = {
        key: {
            "path": path.as_posix(),
            "sha256": hashlib.sha256((root / path).read_bytes()).hexdigest(),
        }
        for key, path in paths.items()
    }
    if (
        digest({v["path"]: v["sha256"] for v in refs.values()})
        != "a7c5cb8323fd1ed84ce39975164e039c4405bafb11246fae858e3f6df2608f2e"
    ):
        raise ValueError("exposed source inventory changed since PI review")
    return dict(
        **refs,
        purpose="exposed_cpu_replay",
        task=dict(
            namespace="sceneeval500", id=407, split="train", row_sha256=row_sha256(row)
        ),
        budget=dict(tool_calls=7, seconds=600),
    )


def execute(root: Path, plan: dict, out: Path) -> dict:
    """Publish a choice receipt last. A partial transaction cannot spend another slot."""
    from omegaconf import OmegaConf
    from scenesmith.agent_utils.room import RoomScene
    from scenesmith.scene_expert.slow_memory.paired_restoration import (
        equivalent_restored_state,
    )
    from scenesmith.scene_expert.slow_memory.paired_runtime import json_value
    from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

    task = plan["task"]
    approved = exposed_plan(root)
    if any(plan[key] != value for key, value in approved.items() if key != "budget"):
        raise ValueError("input outside reviewed engineering replay")
    if (
        task["namespace"] != "sceneeval500"
        or task["split"] != "train"
        or plan["purpose"] != "exposed_cpu_replay"
    ):
        raise ValueError(
            "this entry point requires an exposed TRAIN engineering replay"
        )
    (row,) = [r for r in official_rows(root / SOURCE) if r["ID"] == str(task["id"])]
    if (
        int(row["ID"]) <= 100
        or row["Difficulty"] != "hard"
        or row_sha256(row) != task["row_sha256"]
    ):
        raise ValueError("official task identity mismatch")
    selected_path = bound_file(root, plan["selected"], "original TRAIN selection")
    if not any(
        r.get("split") == "train"
        and r.get("sceneeval_id") == int(row["ID"])
        and r.get("prompt") == row["Description"]
        for r in read_json(selected_path)
    ):
        raise ValueError("decision does not belong to selected TRAIN task")
    raw = bound_file(root, plan["state"], "decision state")
    slot = raw.parent
    group = slot.parent
    if raw.name != "raw_state.json" or not group.is_relative_to(
        selected_path.parent / "runs" / "paired_initial"
    ):
        raise ValueError("decision is outside the selected allocation")
    snap = bound_json(root, plan["snapshot"], "decision snapshot")
    result = bound_json(root, plan["result"], "executed candidate")
    state = read_json(raw)
    if (
        bound_file(root, plan["snapshot"], "snapshot") != group / "snapshot.json"
        or bound_file(root, plan["result"], "result") != slot / "result.json"
        or snap["scene_attributes"].get("scene_expert_original_description", "").strip()
        != row["Description"].strip()
        or result.get("status") != "completed"
        or result.get("snapshot_hash") != digest(snap)
        or result["raw_state_hash"] != digest(state)
    ):
        raise ValueError("source snapshots disagree")
    files = result["raw_files"]
    assets = slot / "raw_scene"
    for name, sha in files.items():
        bound_file(assets, {"path": name, "sha256": sha}, "native input")
    rd = (assets / snap["room_relative"]).resolve()
    if not files or not rd.is_relative_to(assets) or not rd.is_dir():
        raise ValueError("unbound room")
    budget = plan["budget"]
    if (
        type(budget["tool_calls"]) is not int
        or not 0 <= budget["tool_calls"] <= approved["budget"]["tool_calls"]
        or type(budget["seconds"]) not in (int, float)
        or not (
            0 < budget["seconds"] <= approved["budget"]["seconds"]
            and math.isfinite(budget["seconds"])
        )
    ):
        raise ValueError("invalid CPU replay budget")
    if not out.resolve().is_relative_to(root / "tmp"):
        raise ValueError("use a new private output under tmp")
    modules = (
        "joint_repair.py",
        "joint_replay.py",
        "joint_memory.py",
        "slow_memory/paired_scoring.py",
    )
    code = {
        key: hashlib.sha256((Path(__file__).parent / key).read_bytes()).hexdigest()
        for key in modules
    }
    identity = digest({"plan": plan, "source": code})
    receipt = out / "choice.json"
    if out.exists():
        if not receipt.is_file():
            raise ValueError(
                "incomplete or active transaction; inspect original allocation"
            )
        old = read_json(receipt)
        if old["decision_id"] != identity:
            raise ValueError("output belongs to another decision")
        if (
            old["selected"] == "translation"
            and digest(read_json(out / "candidate.json")) != old["candidate_sha256"]
        ):
            raise ValueError("committed candidate differs")
        if (
            read_json(out / "plan.json") != plan
            or old.get("baseline_restored") is not True
            or old["selected"] not in {"baseline", "translation"}
        ):
            raise ValueError("incomplete replay evidence")
        return old
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "plan.json", plan)
    cfg = OmegaConf.create(snap["cfg"])
    scene = RoomScene(
        room_geometry=None,
        scene_dir=rd,
        room_id=snap["room_id"],
        room_type=snap["room_id"],
    )
    scene.restore_from_state_dict(state)
    equivalent_restored_state(state, json_value(scene.to_state_dict()))
    started = monotonic()
    before, proof = score_raw_candidate(scene, cfg)
    frozen = bound_json(root, plan["report"], "archived core report")
    if _labels(frozen) != _labels(before):
        raise ValueError("historical core labels do not reproduce")
    from scenesmith.scene_expert.joint_memory import retrieve
    from scenesmith.scene_expert.joint_repair import propose, Abstain

    try:
        legal = [propose(before, state)["operation"]]
    except Abstain:
        legal = []
    recall = retrieve(root, plan.get("recall", {"arm": "off"}), task, legal)
    candidate, choice = transact(
        scene,
        cfg,
        before,
        max_calls=budget["tool_calls"],
        deadline=started + budget["seconds"],
        order=recall["order"],
    )
    if candidate is not None:
        write_json(out / "candidate.json", candidate)
    decision_prefix = {
        k: plan[k]
        for k in ("task", "identity", "first_request", "snapshot", "state", "report")
    }
    choice.update(
        prefix_sha256=digest(decision_prefix),
        visible_inputs=decision_prefix,
        config_sha256=digest(snap["cfg"]),
        evaluation_scope="measured furniture core only",
        memory_selection=recall,
        independent_review=None,
        model_calls=0,
        decision_id=identity,
        source=plan["state"],
        visible_proof=proof,
        elapsed_with_initial_checks_s=monotonic() - started,
        asset_manifest_sha256=digest(files),
        assets=len(files),
        baseline_slot=0,
        source_files=code,
        scope=plan["purpose"],
    )
    temp = out / "choice.pending"
    write_json(temp, choice)
    os.replace(temp, receipt)
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    choice = execute(
        root,
        read_json(args.plan) if args.plan else exposed_plan(root),
        args.output.resolve(),
    )
    print(
        json.dumps(
            {
                k: choice[k]
                for k in ("decision_id", "selected", "reason", "elapsed_seconds")
            }
        )
    )


if __name__ == "__main__":
    main()
