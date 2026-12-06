"""Precheck or start the single signed 477 allocation from the project root."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

from scenesmith.scene_expert.group_accounting import ledger, publish_once, register
from scenesmith.scene_expert.group_delivery import binding
from scenesmith.scene_expert.group_trial import check_assignment, dispatch, output_dir
from scenesmith.scene_expert.slow_memory.paired import digest, read_json, write_json


def execute(root: Path, args: argparse.Namespace) -> int:
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    if (plan["kind"], plan["task"]["task_id"], plan["spec"]["use_mode"]) != (
        "source",
        "477",
        "477_mesh.v1",
    ):
        raise ValueError("expected the signed 477 source assignment")
    check_assignment(root, plan)
    sha = sha256(raw).hexdigest()
    out = output_dir(root, plan, "collect")
    args.run = args.mode == "worker"
    args.inspect = False
    args.arm = "collect"

    def provenance():
        return dict(
            **binding(root, out.name, raw, args.batch.read_bytes()),
            stage="preallocation",
            source_fingerprint=digest(
                sorted(plan["source_files"], key=lambda r: r["path"])
            ),
        )

    if args.mode == "precheck":
        identity = provenance()
        args.precheck_dir.mkdir(parents=True, exist_ok=False)
        stdout = io.StringIO()
        with (args.precheck_dir / "dry.err").open("x", encoding="utf8") as err:
            with redirect_stdout(stdout), redirect_stderr(err):
                rc = dispatch(root, args, plan, sha)
        dry = json.loads(stdout.getvalue())
        write_json(
            args.precheck_dir / "dry.json",
            dict(
                dry,
                provenance=identity,
                stderr_sha256=sha256(
                    (args.precheck_dir / "dry.err").read_bytes()
                ).hexdigest(),
            ),
        )
        return rc

    approval = read_json(args.approval)
    allocation = read_json(args.allocation_receipt)
    register(out, plan, sha, args.arm, approval, allocation)
    directory = ledger(out)
    failed = directory / "startup_failure.json"
    if args.mode == "reconcile-startup":
        from scenesmith.scene_expert.replay_provenance import bound_json

        provenance()
        ref = allocation["platform_startup_exit"]
        observed = bound_json(root, ref, "verified platform Worker exit")
        if (
            out.exists()
            or observed.get("phase") != "terminal_before_run"
            or type(observed.get("exit_code")) is not int
            or not 1 <= observed["exit_code"] <= 255
            or any(
                observed.get(k) != allocation[k]
                for k in ("plan_sha256", "arm", "job_uid", "worker_uid")
            )
        ):
            raise ValueError(
                "platform receipt does not establish a pre-run Worker failure"
            )
        if failed.exists():
            previous = read_json(failed)
            if previous.get("platform_exit") == ref:
                return 0
            raise ValueError("existing startup evidence must be preserved")
        publish_once(
            failed,
            dict(
                stage="platform_before_run",
                reason="verified nonzero Worker exit",
                exit_code=observed["exit_code"],
                platform_exit=ref,
                plan_sha256=sha,
                job_uid=allocation["job_uid"],
                worker_uid=allocation["worker_uid"],
            ),
        )
        return 0
    # Exclusive ownership prevents a duplicate delivery from changing the first worker's outcome.
    if failed.exists() or out.exists():
        raise ValueError("allocated worker already attempted")
    (directory / "worker_claim").mkdir()
    rc = 2
    receipts = args.worker_receipts
    created = False
    try:
        receipts.mkdir(parents=True, exist_ok=False)
        created = True
        with (
            (receipts / "run.out").open("x", encoding="utf8") as stdout,
            (receipts / "run.err").open("x", encoding="utf8") as stderr,
        ):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                identity = provenance()
                dry_bytes = (args.precheck_dir / "dry.json").read_bytes()
                dry = json.loads(dry_bytes)
                err_bytes = (args.precheck_dir / "dry.err").read_bytes()
                if (
                    approval.get("precheck_sha256") != sha256(dry_bytes).hexdigest()
                    or dry.get("ready") is not True
                    or dry.get("kind") != "source"
                    or dry.get("arm_order") != ["collect"]
                    or dry.get("plan_sha256") != sha
                    or dry.get("provenance") != identity
                    or dry.get("stderr_sha256") != sha256(err_bytes).hexdigest()
                ):
                    raise ValueError(
                        "preallocation receipt differs from PI-approved assignment"
                    )
                (receipts / "dry.json").write_bytes(dry_bytes)
                (receipts / "dry.err").write_bytes(err_bytes)
                publish_once(
                    directory / "preallocation.json",
                    dict(
                        provenance=identity,
                        dry_sha256=sha256(dry_bytes).hexdigest(),
                        job_uid=allocation["job_uid"],
                        worker_uid=allocation["worker_uid"],
                    ),
                )
                rc = dispatch(root, args, plan, sha)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        if not (out / "launch.json").exists() and not failed.exists():
            publish_once(
                failed,
                dict(
                    stage="worker_startup",
                    reason=str(exc),
                    exit_code=rc,
                    plan_sha256=sha,
                    job_uid=allocation["job_uid"],
                    worker_uid=allocation["worker_uid"],
                ),
            )
        print(str(exc), file=sys.stderr)
        if created:
            with (receipts / "run.err").open("a", encoding="utf8") as stream:
                print(str(exc), file=stream)
    finally:
        if created:
            (receipts / "worker.exit").write_text(f"{rc}\n", encoding="ascii")
    return rc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, names in {
        "precheck": ["precheck-dir"],
        "worker": ["precheck-dir", "approval", "allocation-receipt", "worker-receipts"],
        "reconcile-startup": ["approval", "allocation-receipt"],
    }.items():
        entry = modes.add_parser(mode)
        for name in ["plan", "batch", *names]:
            entry.add_argument("--" + name, required=True, type=Path)
    try:
        return execute(Path.cwd().resolve(), parser.parse_args(argv))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
