"""Recall a source-attributed rigid operation without importing its poses."""

from __future__ import annotations

from copy import deepcopy
from math import isclose
from pathlib import Path

from scenesmith.scene_expert.group_accounting import designer_attribution
from scenesmith.scene_expert.group_evidence import read_experience
from scenesmith.scene_expert.group_guard import verify_post_reader
from scenesmith.scene_expert.joint_repair import (
    _labels,
    propose,
    protection_inventory,
    Abstain,
)
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import read_json
from scenesmith.scene_expert.slow_memory.paired_restoration import (
    equivalent_restored_state,
)


def recognize(before, after, first, last):
    """Recover a pure group translation from an executed before/after pair."""
    proposal = propose(first, before)
    old, new = _labels(first), _labels(last)
    if protection_inventory(first)[0] != protection_inventory(last)[0]:
        raise Abstain("source_protection_inventory_changed")
    if old.keys() != new.keys() or any(v != "pass" for v in new.values()):
        raise Abstain("unprotected_source")
    members = proposal["members"]
    expected = deepcopy(before)

    def position(state, key):
        return state["objects"][key]["transform"]["translation"]

    dx, dy, dz = [
        b - a
        for a, b in zip(
            position(before, members[0]), position(after, members[0]), strict=True
        )
    ]
    if (
        dz
        or not 0 < dx * proposal["delta_xy"][0] + dy * proposal["delta_xy"][1]
        or abs(dx * proposal["delta_xy"][1] - dy * proposal["delta_xy"][0]) > 1e-10
    ):
        raise Abstain("wrong_direction")
    for member in members:
        coords = position(expected, member)
        for i, d in enumerate((dx, dy, 0)):
            measured = position(after, member)[i]
            if not isclose(coords[i] + d, measured, rel_tol=0, abs_tol=1e-10):
                raise Abstain("non_rigid_source")
            coords[i] = measured
    equivalent_restored_state(expected, after)
    return proposal


def retrieve(
    root: Path, specification: dict, task: dict, legal: list[str], *, measured=None
) -> dict:
    """Rank only existing opportunities using independently signed TRAIN originals."""
    arm = specification["arm"]
    if arm not in {"off", "verified", "erased", "generic"} or len(set(legal)) != len(
        legal
    ):
        raise ValueError("invalid recall arm or duplicate opportunity")
    audit = dict(arm=arm, order=list(legal), selected=None, reason="off", text="")
    if arm == "off":
        return audit
    if arm == "generic":
        audit.update(
            reason="generic",
            text="Review the current group and recheck each protected observation.",
        )
        return audit
    bank = bound_json(root, specification["bank"], "frozen joint source index")
    cohort = bound_json(root, bank["cohort"], "frozen source and target families")
    (target,) = [
        r
        for r in cohort["tasks"]
        if r["namespace"] == task["namespace"]
        and str(r["task_id"]) == str(task["id"])
        and r["raw_row_sha256"] == task["row_sha256"]
    ]
    if bank.get("schema_version") != "sceneexpert.joint_experience_index.v1":
        raise ValueError("unsupported joint experience index")
    eligible = set(specification["source_families"])
    if (
        target["family"] in eligible
        or target["split"] != task["split"]
        or not target["family"]
    ):
        raise ValueError("source and recipient families overlap or partition differs")
    audit["reason"] = "no_eligible_experience"
    for entry in sorted(bank["entries"], key=lambda e: e["window"]["sha256"]):
        source = entry["task"]
        if (
            source not in cohort["tasks"]
            or source["split"] != "train"
            or source["family"] not in eligible
        ):
            continue
        op = verified_operation(root, entry, bank["cohort"])
        if op is None or op["operation"] not in legal:
            continue
        if "repair_target" in op and (
            not measured
            or op["repair_target"] != measured["contract"]
            or op["initial_label"] != measured["target"]
            or measured["guard"] != "pass"
        ):
            continue
        ref = entry["window"]
        hint = {
            "keep": "Preserve the verified group and external access.",
            "native_repair": "Use ordinary furniture tools and recheck the external access.",
            "rigid_front_clearance.v1": "Translate the bound group together along the blocked front normal.",
        }[op["operation"]]
        erased = "Review the current group and recheck each protected observation."
        audit.update(
            selected=ref,
            source_family=source["family"],
            review=entry["independent_review"],
            reason=arm,
            text=(hint if arm == "verified" else erased).ljust(
                max(len(hint), len(erased))
            ),
        )
        if arm == "verified":
            audit["order"] = [
                op["operation"],
                *[k for k in legal if k != op["operation"]],
            ]
        break
    return audit


def verified_operation(root: Path, entry: dict, cohort_ref: dict):
    """Reconstruct one independently reviewed operation from native run originals."""
    source = entry["task"]
    ref = entry["window"]
    window = bound_json(root, ref, "source tool window")
    if window.get("schema_version") == "sceneexpert.joint_choice.v1":
        from scenesmith.scene_expert.joint_experience import reviewed

        saved = reviewed(root, entry)
        if saved["cohort"] != cohort_ref or saved["task"]["split"] != "train":
            raise ValueError("choice source outside assigned TRAIN cohort")
        grade = saved["grade"]
        action = saved["unit"]["action_selected"]
        if (
            not grade["retained_quality"]
            or grade["harm"]
            or not (
                grade["rescued"]
                or (action == "keep" and grade["before"]["target"] == "pass")
            )
        ):
            return None
        return dict(
            operation=action,
            repair_target=saved["spec"]["repair_target"],
            initial_label=grade["before"]["target"],
        )
    row = read_experience(
        root, ref, entry["spec"], source, criteria=entry.get("criteria")
    )
    path = (root / ref["path"]).resolve().parent
    plan = read_json(path.parent.parent / "plan.json")
    if plan["cohort"] != cohort_ref:
        raise ValueError("source and receiver use different partitions")
    review = bound_json(
        root, entry["independent_review"], "independent source adjudication"
    )
    verify_post_reader(root, plan, review)
    if (
        review.get("window") != ref
        or review.get("protected_outcome") != "pass"
        or review.get("decision") != "protected_front_clearance_rescue"
    ):
        return None
    requests = [bound_json(root, r, "source request") for r in window["requests"]]
    actions = row["actions"]
    matches = designer_attribution(
        path, requests, actions, plan["backbone"]["base_model_alias"]
    )
    if (
        not actions
        or len(matches) != len(actions)
        or any(a["status"] != "matched" for a in matches)
    ):
        return None
    before, after = [
        bound_json(root, window[side]["state"], side) for side in ("before", "after")
    ]
    reports = [
        bound_json(root, window[side]["report"], side) for side in ("before", "after")
    ]
    try:
        op = recognize(before, after, *reports)
    except (Abstain, ValueError):
        return None
    if (
        any(a["tool"] != "move_furniture_tool" for a in actions)
        or sorted(o for a in actions for o in a["objects"]) != op["members"]
    ):
        return None
    return op


def freeze_index(
    root: Path, source_bank: dict, reviews: dict, destination: Path
) -> None:
    """Publish only reconstructed training windows, retaining every rejection."""
    import json
    from tempfile import NamedTemporaryFile
    import os

    source = bound_json(root, source_bank, "native TRAIN bank")
    if source["schema_version"] not in {
        "sceneexpert.group_bank.v1",
        "sceneexpert.joint_choice_bank.v1",
    }:
        raise ValueError("not a native TRAIN bank")
    cohort = bound_json(root, source["cohort"], "native source cohort")
    entries = []
    rejected = {}
    seen = set()
    for entry in source["entries"]:
        key = entry["window"]["sha256"]
        if (
            key in seen
            or entry["task"] not in cohort["tasks"]
            or entry["task"]["split"] != "train"
        ):
            raise ValueError("duplicate or out-of-cohort TRAIN record")
        seen.add(key)
        if key not in reviews:
            rejected[key] = "independent_review_missing"
            continue
        row = dict(entry, independent_review=reviews[key])
        if verified_operation(root, row, source["cohort"]) is None:
            rejected[key] = "no_verified_rigid_rescue"
            continue
        entries.append(row)
    if set(reviews) - seen:
        raise ValueError("independent review does not belong to this source bank")
    data = json.dumps(
        dict(
            schema_version="sceneexpert.joint_experience_index.v1",
            cohort=source["cohort"],
            source_bank=source_bank,
            entries=entries,
            rejected=rejected,
        ),
        sort_keys=True,
        indent=2,
    ).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(temp, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != data:
                raise ValueError("joint source revision already exists")
    finally:
        temp.unlink()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build an immutable index from a frozen bank reference and independently filed reviews."
    )
    parser.add_argument("--bank-ref", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze_index(
        Path.cwd().resolve(),
        read_json(args.bank_ref),
        read_json(args.reviews),
        args.output,
    )
