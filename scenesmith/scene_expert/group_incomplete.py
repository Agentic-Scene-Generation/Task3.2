"""Seal the original allocation ledger alongside an immutable incomplete review package."""

import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

from scenesmith.scene_expert.group_accounting import ledger, scheduler_identity
from scenesmith.scene_expert.group_delivery import binding
from scenesmith.scene_expert.group_trial import output_dir, validate_launch
from scenesmith.scene_expert.slow_memory.paired import read_json


def seal(root, plan, batch, approval, allocation, parent, output):
    """Bind exact ledger bytes, explicit omissions, and signed inputs to the original package."""
    inputs = [plan, batch, approval, allocation]
    for p in [*inputs, parent, output]:
        if p.absolute() != p.resolve() or not p.resolve().is_relative_to(root):
            raise ValueError("expected a regular project-local path")
    frozen, auth, alloc = map(read_json, (plan, approval, allocation))
    if (frozen["kind"], frozen["task"]["task_id"], frozen["spec"]["use_mode"]) != (
        "source",
        "477",
        "477_mesh.v1",
    ):
        raise ValueError("expected a 477 collection")
    out = output_dir(root, frozen, "collect")
    assignment = binding(root, out.name, plan.read_bytes(), batch.read_bytes())
    validate_launch(frozen, assignment["plan_sha256"], "collect", auth, alloc)
    with tarfile.open(parent, "r:gz") as archive:
        manifest = json.load(archive.extractfile("PI_package_manifest.json"))
    receipt = manifest["receipt"]
    if (
        manifest["state"] != "incomplete"
        or receipt["external_worker_uid"] != alloc["worker_uid"]
        or receipt["external_job_uid"] != alloc["job_uid"]
    ):
        raise ValueError("incomplete package belongs to a different allocation")
    for p in inputs:
        if (
            manifest["files"][p.resolve().relative_to(root).as_posix()]["sha256"]
            != sha256(p.read_bytes()).hexdigest()
        ):
            raise ValueError("incomplete package has different frozen inputs")
    data, missing = {}, {}
    for name in ("binding.json", "startup_failure.json"):
        path = ledger(out) / name
        key = path.relative_to(root).as_posix()
        if path.resolve() != path:
            raise ValueError("unexpected ledger path")
        if not path.exists():
            missing[key] = "absent from original allocation ledger"
            continue
        if path.stat().st_size > 1024**2:
            raise ValueError("ledger receipt exceeds 1 MiB")
        raw = path.read_bytes()
        value = json.loads(raw)
        if name == "binding.json" and value != dict(
            approval=auth, allocation=scheduler_identity(alloc)
        ):
            raise ValueError("ledger and signed allocation differ")
        if name == "startup_failure.json" and (
            len(data) != 1
            or any(
                k in value and value[k] != alloc[k]
                for k in ("job_uid", "worker_uid", "plan_sha256")
            )
        ):
            raise ValueError("failure receipt lacks the matching scheduler identity")
        data[key] = raw
        if name == "startup_failure.json" and "platform_exit" in value:
            from scenesmith.scene_expert.replay_provenance import inside

            ref = value["platform_exit"]
            original = inside(root, ref["path"])
            key = original.relative_to(root).as_posix()
            if not original.is_file():
                missing[key] = "platform exit original absent; see frozen reference"
            elif original.stat().st_size > 1024**2:
                missing[key] = "platform exit exceeds 1 MiB; retained at source"
            else:
                evidence = original.read_bytes()
                if sha256(evidence).hexdigest() != ref["sha256"] or key in data:
                    raise ValueError("platform exit original differs from ledger")
                data[key] = evidence
    parent_sha = sha256()
    with parent.open("rb") as src:
        for block in iter(lambda: src.read(1024**2), b""):
            parent_sha.update(block)
    meta = dict(
        assignment=assignment,
        job_uid=alloc["job_uid"],
        worker_uid=alloc["worker_uid"],
        parent=dict(
            path=parent.resolve().relative_to(root).as_posix(),
            sha256=parent_sha.hexdigest(),
        ),
        files={
            k: dict(bytes=len(v), sha256=sha256(v).hexdigest()) for k, v in data.items()
        },
        omitted=missing,
        truncations=[],
        max_file_mib=1,
        max_total_mib=3,
    )
    data["PI_477_allocation_manifest.json"] = json.dumps(meta, indent=2).encode()
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        scratch = Path(temp.name)
    try:
        with tarfile.open(scratch, "w:gz") as archive:
            for name, raw in data.items():
                member = tarfile.TarInfo(name)
                member.size = len(raw)
                archive.addfile(member, io.BytesIO(raw))
        with tarfile.open(scratch, "r:gz") as archive:
            if set(archive.getnames()) != set(data) or any(
                archive.extractfile(k).read() != v for k, v in data.items()
            ):
                raise ValueError("allocation package failed readback")
        os.link(scratch, output)
    finally:
        scratch.unlink()
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "plan",
        "batch",
        "approval",
        "allocation",
        "incomplete-package",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            seal(
                Path.cwd().resolve(),
                args.plan,
                args.batch,
                args.approval,
                args.allocation,
                args.incomplete_package,
                args.output,
            )
        )
    )
