"""Isolated command and evidence fixtures. No scheduler or model service is contacted."""

from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

from scenesmith.scene_expert import group_accounting as accounting
from scenesmith.scene_expert import (
    group_source,
    group_trial as trial,
    group_worker as worker,
)
from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.memory.evidence import evidence_hash
from scenesmith.scene_expert.slow_memory.paired import digest, read_json, write_json
from tests.unit.test_scene_rsi_group import (
    ROOT,
    fixture_allocation,
    ready_source,
    write,
)


def check_worker(root, scenario, monkeypatch, capsys):
    from scenesmith.scene_expert import group_calibration, policy_pair
    from scenesmith.scene_expert.group_incomplete import seal

    p, _ = ready_source(root, "477")
    p.update(
        start=dict(
            mode="exact_snapshot",
            state=write(root, "inputs/native.json", {"fixture": True}),
        ),
        executable_start={},
    )
    p["spec"]["use_mode"] = "477_mesh.v1"
    con = p["spec"]["constraint"]
    con["subjects"].update(category="floor_cushion", count=4)
    con["targets"]["category"] = "rug"
    for filename in sorted(trial.COLLECTION_CODE):
        target = root / filename
        target.write_bytes((ROOT / filename).read_bytes())
        p["source_files"].append(reference(root, target))
    out, _, _, pref, _ = fixture_allocation(root, p)
    scheduler = root / "scheduler"
    out.rename(scheduler)
    plan = root / pref["path"]
    batch = (
        root
        / write(
            root,
            "inputs/batch.json",
            dict(
                schema_version=trial.BATCH,
                kind="source",
                cohort=p["cohort"],
                plans=[pref],
            ),
        )["path"]
    )
    auth, alloc = (scheduler / n for n in ("approval.json", "allocation.json"))
    dry = root / "precheck"
    logs = root / "worker"
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        policy_pair, "__file__", str(root / "scenesmith/scene_expert/policy_pair.py")
    )

    def observe(root, plan, *_):
        read_json(root / plan["start"]["state"]["path"])
        return (
            None,
            None,
            dict(
                native_angle="fail", use_distance="pass", physics="pass", protected={}
            ),
            None,
        )

    # Isolate the formal CLI from human review, original mesh restore and paid inference.
    monkeypatch.setattr(group_calibration, "require_coverage", lambda *_: None)
    monkeypatch.setattr(group_source, "observe_start", observe)
    monkeypatch.setattr(trial, "command", lambda *_: [sys.executable, "-c", "pass"])
    common = ["--plan", str(plan), "--batch", str(batch), "--precheck-dir", str(dry)]
    assert worker.main(["precheck", *common]) == 0
    original = (dry / "dry.json").read_bytes()
    approval = dict(read_json(auth), precheck_sha256=sha256(original).hexdigest())
    write_json(auth, approval)
    allocation = read_json(alloc)
    binding = accounting.ledger(out) / "binding.json"
    failure = binding.with_name("startup_failure.json")
    if scenario == "missing_source":
        (root / p["start"]["state"]["path"]).unlink()
    elif scenario == "failed_load":
        load = root / allocation["model_load"]["path"]
        allocation["model_load"] = write(
            root, load, dict(read_json(load), loaded=False)
        )
        write_json(alloc, allocation)
    elif scenario == "copied_dry":
        (dry / "dry.json").write_bytes(original + b" ")
    if scenario == "platform_exit":
        original_exit = dict(
            phase="terminal_before_run",
            exit_code=2,
            **{
                k: allocation[k]
                for k in ("plan_sha256", "arm", "job_uid", "worker_uid")
            },
        )
        reconcile = [
            "reconcile-startup",
            "--plan",
            str(plan),
            "--batch",
            str(batch),
            "--approval",
            str(auth),
            "--allocation-receipt",
            str(alloc),
        ]
        for uid, expected in (
            ("foreign-worker", 2),
            (allocation["worker_uid"], 0),
            (allocation["worker_uid"], 0),
        ):
            allocation["platform_startup_exit"] = write(
                root,
                "inputs/exit_" + uid + ".json",
                dict(original_exit, worker_uid=uid),
            )
            write_json(alloc, allocation)
            assert worker.main(reconcile) == expected
    elif scenario != "scheduled_only":
        rc = worker.main(
            [
                "worker",
                *common,
                "--approval",
                str(auth),
                "--allocation-receipt",
                str(alloc),
                "--worker-receipts",
                str(logs),
            ]
        )
        assert (
            rc
            == int((logs / "worker.exit").read_text())
            == (0 if scenario == "normal" else 2)
        )
        if scenario != "copied_dry":
            assert original == (logs / "dry.json").read_bytes()
    else:
        accounting.register(out, p, pref["sha256"], "collect", approval, allocation)

    def inspect_both():
        capsys.readouterr()
        assert policy_pair.main(["--inspect", "--plan", str(plan)]) == 3
        first = json.loads(capsys.readouterr().out)
        assert policy_pair.main(["--inspect-batch", str(batch)]) == 3
        second = json.loads(capsys.readouterr().out)["plans"][p["pair_id"]]
        assert first == second
        arm = first["arms"]["collect"]
        assert arm["allocation_receipt"] == reference(root, binding)
        assert arm["counts"]["allocated"] == 1
        assert arm["counts"]["startup_failed"] == int(
            scenario in {"copied_dry", "missing_source", "failed_load", "platform_exit"}
        )
        return first, arm

    first, arm = inspect_both()
    if scenario == "scheduled_only":
        assert arm["reason"] == "startup_outcome_unseen"
    if scenario == "normal":
        assert arm["state"] == "completed" and not arm["windows"]
    if failure.is_file():
        assert (
            arm["state"] == "startup_failed" and arm["counts"]["client_attempts"] == 0
        )
    accounting.register(out, p, pref["sha256"], "collect", approval, allocation)
    with pytest.raises(ValueError, match="conflicting"):
        accounting.register(
            out,
            p,
            pref["sha256"],
            "collect",
            approval,
            dict(allocation, worker_uid="other"),
        )
    changed = root / p["source_files"][0]["path"]
    changed.write_bytes(changed.read_bytes() + b" ")
    drift, arm = inspect_both()
    assert drift["source_verification"]["mismatches"] == [
        dict(
            path=p["source_files"][0]["path"],
            expected=p["source_files"][0]["sha256"],
            actual=sha256(changed.read_bytes()).hexdigest(),
        )
    ]
    assert (
        arm["reason"] == "source_mismatch"
        and arm["counts"]["determinate"] == arm["counts"]["safe_repaired"] == 0
    )

    files = [plan, batch, auth, alloc]
    manifest = dict(
        state="incomplete",
        receipt=dict(
            external_worker_uid=allocation["worker_uid"],
            external_job_uid=allocation["job_uid"],
        ),
        files={reference(root, f)["path"]: reference(root, f) for f in files},
    )
    parent = root / "incomplete.tar.gz"
    with tarfile.open(parent, "w:gz") as archive:
        raw = json.dumps(manifest).encode()
        member = tarfile.TarInfo("PI_package_manifest.json")
        member.size = len(raw)
        archive.addfile(member, io.BytesIO(raw))
    package = seal(root, *files, parent, root / "ledger.tar.gz")
    assert package["parent"]["sha256"] == reference(root, parent)["sha256"]
    assert len(package["files"]) == 1 + int(failure.is_file()) + int(
        scenario == "platform_exit"
    )
    if scenario == "scheduled_only":
        binding.unlink()
        empty = seal(root, *files, parent, root / "empty.tar.gz")
        assert len(empty["omitted"]) == 2 and not empty["files"]
    import os

    if receipt_dir := os.getenv("PI_OUTPUT"):
        write_json(
            Path(receipt_dir) / f"formal_worker_{scenario}.json",
            dict(
                scope="CPU CLI fixture; scripted native observation and child, synthetic platform identity",
                precheck=json.loads(original),
                initial=first,
                after_source_drift=drift,
                startup_failure=read_json(failure) if failure.exists() else None,
                package=package,
            ),
        )


def check_attribution(root):
    model = "fixture"
    request = dict(model=model)
    args = '{"object_id":"fixture"}'
    call = dict(
        id="c1",
        type="function",
        function=dict(name="move_furniture_tool", arguments=args),
    )
    body = dict(
        model=model,
        object="chat.completion",
        choices=[
            dict(
                finish_reason="tool_calls",
                message=dict(role="assistant", tool_calls=[call]),
            )
        ],
    )
    response = dict(
        status_code=200, request_sha256=digest(request), body=json.dumps(body)
    )
    write_json(root / "response_0000.json", response)
    journal = root / "tool_calls" / digest("c1")
    req = dict(tool=call["function"]["name"], call_id="c1", arguments=args)
    res = dict(call_id="c1", output='{"success":true}', request_sha256=digest(req))
    write_json(journal / "request.json", req)
    write_json(journal / "result.json", res)
    action = dict(
        call_id="c1",
        tool=req["tool"],
        arguments=evidence_hash(args),
        result=evidence_hash(res["output"]),
    )

    def status(requests):
        return accounting.designer_attribution(root, requests, [action], model)[0][
            "status"
        ]

    assert status([request]) == "matched"
    action["arguments"] = evidence_hash(json.loads(args))
    assert status([request]) == "matched"
    action["arguments"] = evidence_hash({"object_id": "different"})
    assert status([request]) == "unknown"
    action["arguments"] = evidence_hash(json.loads(args))
    write_json(root / "response_0001.json", response)
    assert status([request, request]) == "unknown"
    write_json(journal / "result.json", dict(res, output="different"))
    assert status([request]) == "unknown"
    (root / "response_0000.json").unlink()
    assert status([request]) == "unknown"
