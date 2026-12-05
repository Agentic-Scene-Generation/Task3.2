"""Bind a derived review directory to the assigned native run and frozen batch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.replay_provenance import bound_json

NAMES = frozenset(
    {
        "plan.json",
        "batch.json",
        "worker_dry.json",
        "worker_worker.exit",
        "missing_worker_receipts.txt",
        "worker_log_index.json",
        "worker_dry.err",
        "worker_run.out",
        "worker_run.err",
        "blinded_review.json",
        "pair.out",
        "pair.err",
        "pair.exit",
        "batch.out",
        "batch.err",
        "batch.exit",
    }
)


def binding(root: Path, run_id: str, plan_bytes: bytes, batch_bytes: bytes) -> dict:
    from scenesmith.scene_expert.group_trial import BATCH, SCHEMA

    plan = json.loads(plan_bytes)
    batch = json.loads(batch_bytes)
    sha = hashlib.sha256(plan_bytes).hexdigest()
    arms = [a for a in plan["arm_order"] if run_id == plan["pair_id"] + "_" + a]
    if (
        len(arms) != 1
        or plan["schema_version"] != SCHEMA
        or batch["schema_version"] != BATCH
        or plan["kind"] != batch["kind"]
        or batch["cohort"]["sha256"] != plan["cohort"]["sha256"]
    ):
        raise ValueError("wrong review run, arm, kind or cohort")
    cohort = bound_json(root, plan["cohort"], "review cohort")
    scheduled = {k for k, v in cohort["assignments"].items() if v[0] == plan["kind"]}
    observed = set()
    for item in batch["plans"]:
        member = bound_json(root, item, "original batch member")
        key = member["pair_id"]
        if (
            key in observed
            or cohort["assignments"].get(key)
            != [member["kind"], member["task"]["family"], member["arm_order"]]
            or member["cohort"]["sha256"] != plan["cohort"]["sha256"]
            or key == plan["pair_id"]
            and item["sha256"] != sha
        ):
            raise ValueError("review batch member changed")
        observed.add(key)
    if observed != scheduled or plan["pair_id"] not in observed:
        raise ValueError("review batch differs from frozen roster")
    return dict(
        plan_sha256=sha,
        batch_sha256=hashlib.sha256(batch_bytes).hexdigest(),
        arm=arms[0],
        kind=plan["kind"],
        run_id=run_id,
    )


def audit_files(root: Path, audit: Path, original: Path, run_id: str):
    audit = audit.absolute()
    if (
        not audit.is_relative_to(root / "tmp/sceneexpert_loop")
        or audit.resolve() != audit
        or audit.name != "audit"
        or not audit.is_dir()
    ):
        raise ValueError("expected project-local derived audit directory")
    files = {}
    for p in audit.iterdir():
        if p.name in NAMES:
            if not p.is_file() or p.is_symlink() or p.resolve() != p:
                raise ValueError(
                    "audit file must be a regular file inside the review directory"
                )
            files[p.name] = p
    plan_bytes = original.read_bytes()
    if files["plan.json"].read_bytes() != plan_bytes:
        raise ValueError("archived plan differs from the assignment")
    result = binding(root, run_id, plan_bytes, files["batch.json"].read_bytes())
    result["directory"] = audit.relative_to(root).as_posix()
    return result, files
