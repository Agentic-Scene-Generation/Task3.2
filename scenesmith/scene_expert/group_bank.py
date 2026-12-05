"""Publish an immutable, audited group-memory revision from native TRAIN windows."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from scenesmith.scene_expert.group_evidence import read_experience
from scenesmith.scene_expert.group_trial import BATCH, batch
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import read_json


def freeze(root: Path, batch_path: Path, destination: Path) -> dict:
    """Repeated publication of identical bytes is idempotent; existing revisions are immutable."""
    manifest = read_json(batch_path)
    if manifest.get("schema_version") != BATCH or manifest.get("kind") != "source":
        raise ValueError("group bank requires the signed source batch")
    audit = batch(root, batch_path)
    if not audit["ready"]:
        raise ValueError("source inventory is incomplete")
    entries, windows, keys = [], [], set()
    policies = (
        bound_json(root, manifest["use_policies"], "frozen source use policies")
        if "use_policies" in manifest
        else {}
    )
    for ref in manifest["plans"]:
        plan = bound_json(root, ref, "source bank member")
        for window in audit["plans"][plan["pair_id"]]["arms"]["collect"]["windows"]:
            criteria = policies.get(plan["task"]["family"])
            if criteria is not None:
                window = read_experience(
                    root,
                    window["source"],
                    plan["spec"],
                    plan["task"],
                    criteria=criteria,
                )
            windows.append(
                dict(
                    source=window["source"], key=window["key"], status=window["status"]
                )
            )
            if window["key"] in keys:
                continue
            keys.add(window["key"])
            entries.append(
                dict(
                    task=plan["task"],
                    spec=plan["spec"],
                    window=window["source"],
                    criteria=criteria,
                )
            )
    value = dict(
        schema_version="sceneexpert.group_bank.v1",
        cohort=manifest["cohort"],
        entries=entries,
        windows=windows,
        use_policies=manifest.get("use_policies"),
    )
    data = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(temp, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != data:
                raise ValueError(
                    "bank revision already contains different bytes"
                ) from None
    finally:
        temp.unlink()
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            freeze(Path.cwd().resolve(), args.batch, args.output), ensure_ascii=False
        )
    )
