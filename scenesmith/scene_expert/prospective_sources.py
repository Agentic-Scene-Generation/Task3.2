"""Frozen prospective TRAIN sources for SceneRSI; the model sees only the task text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

NAMESPACE = "scenersi_prospective_source_v1"
EVIDENCE = Path("tmp/local_only/pi_evidence/20261209_independent_sources_v1")
ANNOTATIONS = Path("tmp/sceneexpert_loop/task_scope_extended100_20261030/text_prompt_annotations.csv")
REGISTRY = "1ad56e61e8c080975d34a1c2c8d2fdd25a06fee3c488be09628ef11e02fa9f32"
SIX_ROSTER = "8f0eaa52a72be5d2b411d88c1f01f0610fe1dca8aad4ebf9d7773dbf3f099a70"


def verified_bytes(path: Path, expected: str) -> bytes:
    """Read once so the bytes consumed are the bytes authenticated."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"source fingerprint mismatch: {path.name}")
    return data


def fingerprint(record: dict) -> str:
    """Hash a canonical UTF-8 source row."""
    data = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def training_sources(root: Path) -> dict[str, dict]:
    """Join frozen instructions with the complete parent row and separate calibration donor."""
    evidence = root / EVIDENCE
    cards_dir = evidence / "cards"
    if not cards_dir.exists():
        cards_dir = root / "outputs/critic_probe/pi_independent_cpu_20261209_v1_final/cards"
    registry = json.loads(verified_bytes(cards_dir / "registry.json", REGISTRY))
    cards = json.loads(verified_bytes(cards_dir / "train.json", registry["train_hash"]))
    roster = json.loads(verified_bytes(evidence / "six_roster.json", SIX_ROSTER))["roster"]
    original = verified_bytes(root / ANNOTATIONS, registry["source_sha256"])
    rows = {r["ID"]: r for r in csv.DictReader(io.StringIO(original.decode("utf-8-sig")))}
    result = {}
    for card, donor, registered in zip(cards, roster, registry["ids"][:registry["train"]], strict=True):
        origin = card["semantic_origin"]
        row = rows[str(origin["id"])]
        seed = card["geometry_seed"]
        instruction = card["model_visible_instruction"]
        original_prompt = row["Description"]
        if (card["namespace"] != NAMESPACE or card["optimizer_fold"] != "train"
                or origin["split"] != "train" or card["id"] != "T" + row["ID"]
                or fingerprint(row) != origin["sha256"]
                or not instruction.startswith(original_prompt + " ")
                or hashlib.sha256(instruction.encode()).hexdigest() != card["instruction_sha256"]
                or [card["id"], card["family"], seed["row_index_0"]] != registered
                or len(seed["ring_assets"]) != 1 + card["group"]["count"]
                or len(donor["members"]) != 6):
            raise ValueError("prospective source, fold or group binding mismatch")
        task = dict(task_id=card["id"], namespace=NAMESPACE, family=card["family"],
                    parent_sha256=seed["parent_sha256"], raw_row_sha256=fingerprint(card),
                    optimizer_fold="train", split="train", exposure="train", prompt=instruction)
        result[card["id"]] = dict(task=task, original=row, addition=instruction[len(original_prompt)+1:],
                                  card=card, calibration_parent=donor)
    return result


def check_assignment(root: Path, cohort: dict, plan: dict) -> dict:
    """Admit only explicitly allocated TRAIN decision/capture work on these cards."""
    sources = training_sources(root)
    current = plan["task"]
    keys = [task["task_id"] for task in cohort["tasks"]]
    if (cohort.get("source_protocol") != NAMESPACE or len(keys) != len(set(keys))
            or any(task != sources.get(task["task_id"], {}).get("task") for task in cohort["tasks"])
            or current not in cohort["tasks"] or plan.get("purpose") != "reviewed_train_choice"
            or plan["kind"] not in {"checkpoint", "decision"}
            or "repair_target" not in plan["spec"]
            or plan["kind"] == "decision" and (plan["arm_order"] != ["native", "joint_off"]
                                               or plan.get("choice_fork") != "offered_request.v1")
            or cohort["assignments"].get(plan["pair_id"]) != [plan["kind"], current["family"], plan["arm_order"]]
            or plan["pair_id"] not in cohort.get("train_choice_assignments", [])):
        raise ValueError("prospective allocation is outside its frozen TRAIN assignment")
    group = sources[current["task_id"]]["card"]["group"]
    rule = plan["spec"]["constraint"]
    members, anchors = rule["subjects"], rule["targets"]
    if (members.get("quantifier") != "exactly" or members.get("count") != group["count"]
            or members.get("secondary_category") or anchors.get("count") != 1
            or members["category"].replace("_", " ") != group["member"]
            or anchors["category"].replace("_", " ") != group["anchor"]
            or rule.get("evidence_span") != sources[current["task_id"]]["addition"].partition(". ")[0] + "."
            or plan["spec"]["repair_target"].get("subject_category") != "bookshelf"):
        raise ValueError("controlled instruction does not bind the assigned roles or count")
    return cohort


def write_worker_input(root: Path, task: dict, path: Path) -> None:
    """Publish the authenticated task to the native prompt-CSV loader, without assessor fields."""
    row = training_sources(root).get(task["task_id"])
    if row is None or row["task"] != task:
        raise ValueError("unverified prospective Worker input")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "Description", "Difficulty", "SceneScope", "CriticGoal"])
        writer.writerow([task["task_id"], task["prompt"], "hard", "single_room", "Follow the room brief."])


def write_native_original(root: Path, key: str, destination: Path) -> None:
    """Export only the original TRAIN task through SceneSmith's integer scene-index API."""
    source = training_sources(root)[key]["original"]
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scene_index", "prompt"])
        writer.writerow([int(source["ID"]), source["Description"]])


def main() -> None:
    """Print a private preparation record or the single allowed task text."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--instruction-only", action="store_true")
    mode.add_argument("--native-original-csv", type=Path)
    args = parser.parse_args()
    sources = training_sources(Path.cwd())
    if args.task not in sources:
        parser.error("expected a registered TRAIN card")
    if args.native_original_csv:
        write_native_original(Path.cwd(), args.task, args.native_original_csv)
        return
    row = sources[args.task]
    print(row["task"]["prompt"] if args.instruction_only else json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
