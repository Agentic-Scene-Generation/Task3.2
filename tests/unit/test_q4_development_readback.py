"""Read the real admission chain inside a throwaway development fixture."""

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert import natural_visit as nv
from scenesmith.scene_expert.bank_admission import BANK_FILES, selection_contract
from scenesmith.scene_expert.qwen4 import (
    contract as q,
    launch,
    processor,
    protection,
    use,
    visit,
)
from scenesmith.scene_expert.slow_memory.paired import digest
from scenesmith.scene_expert.slow_memory.repair_index import preregister
from tests.unit.test_q4_protection import history, put, roster as sandbox  # noqa: F401
from tests.unit.test_q4_use import save


def _fixture(roster, monkeypatch):
    if not os.getenv("Q4_PROCESSOR_ROOT") or not os.getenv("Q4_HISTORY_ROOT"):
        pytest.skip("requires sealed processor and campaign history")
    root, plan, obj = roster
    monkeypatch.setattr(launch, "TREE", root)
    base = visit._json(root / protection.BASELINE["path"])
    source = Path(os.environ["Q4_HISTORY_ROOT"])
    for key in [
        "source_roster",
        "source_authorization",
        "memory_dir",
        "memory_sha256",
        "budget",
    ]:
        plan[key] = base[key]
    for name in [
        plan["source_roster"]["path"],
        *(plan["memory_dir"] + "/" + n for n in BANK_FILES),
    ]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, root / name)
    plan.update(
        minimum_free_bytes=launch.FREE, processor_path="q4_processor/tokenizer-compat"
    )
    obj["selection_contract"] = selection_contract(plan)
    plan["cohort_manifest"] = put(root, "roster.json", obj)
    target, case = nv.selected_target(root, plan)
    spec = base["repair_observation"]
    spec.update(template_sha256=q.TEMPLATE_SHA, protections=spec["protections"][:4])
    predicate = spec["semantics"]["primary"]["predicate"]
    predicate["subjects"]["category"] = "workbench"
    predicate["targets"]["category"] = "window"
    plan["repair_observation"] = preregister(
        spec, case.prompt, {"primary": ["workbench positioned near a small window"]}
    )
    stage = processor.stage(
        root, Path(os.environ["Q4_PROCESSOR_ROOT"]) / "q4_processor"
    )
    policy = visit._json(root / "policy.json")
    policy.update(
        fast_sha256=digest(plan["memory_sha256"]), processor_sha256=processor.COMPAT_SHA
    )
    plan["behavior_policy"] = put(root, "policy.json", policy)
    plan["policy_content_sha256"] = nv.row_sha256(policy)
    spec = plan["q4_visit"]
    spec["mapping"].update(stage)
    review = dict(reviewer="fixture_reader", approved=True, fixture_only=True)
    spec["service_acceptance"] = put(
        root,
        "service.json",
        dict(
            review,
            profile=q.profile(),
            scope="q8_service_review",
            dual_view=True,
            long_history=True,
            tools=True,
            repair=True,
        ),
    )
    spec["mapping_review"] = put(
        root,
        "mapping.json",
        dict(review, scope="q4_inference_mapping", mapping=spec["mapping"]),
    )
    plan["source_files"] = []
    for name in sorted(nv.required_sources(plan) | {"main.py", "pyproject.toml"}):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / name, root / name)
        plan["source_files"].append(dict(path=name, sha256=q.file_sha(root / name)))
    spec["source_sha256"] = q.digest(launch.source())
    plan["use_review"] = dict(
        binding=use.binding(plan), reviewer="fixture_reader", approved=True
    )
    pin = put(root, "fixture.json", plan)["sha256"]
    common = dict(
        plan_sha256=pin,
        use_sha256=use.permission(plan)["use_sha256"],
        fixture_only=True,
    )
    put(
        root,
        "fixture_grant.json",
        dict(
            common,
            reviewer="fixture_reader",
            approved=True,
            scope=use.scope(plan),
            q4_scope=visit.VERSION,
            authorized_arms=["base"],
        ),
    )
    put(
        root,
        "fixture_resource.json",
        dict(
            common,
            job_uid="mock",
            worker_uid="mock",
            gpu_count=1,
            replicas=1,
            restarts=0,
            hard_limit_sec=plan["hard_limit_sec"],
            arm="base",
        ),
    )
    args = SimpleNamespace(
        plan=root / "fixture.json",
        approval=root / "fixture_grant.json",
        allocation_receipt=root / "fixture_resource.json",
        arm="base",
        run=True,
        inspect=False,
    )
    return root, plan, args, pin


def test_admission(sandbox, monkeypatch):  # noqa: F811
    attempts = []

    def forbidden(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("process, socket or service activation")

    for key in ("subprocess.Popen", "socket.socket.connect", "socket.socket.bind"):
        monkeypatch.setattr(key, forbidden)
    root, plan, args, pin = _fixture(sandbox, monkeypatch)
    preview = Path(use.__file__).with_name("development_preview.json")
    assert q.file_sha(preview) == use.PROPOSAL
    proposal = nv.inspect_development(root, preview, use.PROPOSAL, None, None)
    assert not proposal["admitted"] and "unsigned preview" in proposal["reason"]
    results = {}

    def audit(label, stage):
        before = sorted(root.rglob("*"))
        r = nv.inspect_development(
            root, args.plan, pin, args.approval, args.allocation_receipt
        )
        assert r["stopped_at"] == stage and not r["admitted"], (
            stage,
            r["stopped_at"],
            r["reason"],
        )
        assert sorted(root.rglob("*")) == before and not attempts
        results[label] = r

    audit("fixture", "check_deployment")

    class StopBeforeProcess(Exception):
        pass

    def stop():
        raise StopBeforeProcess

    monkeypatch.setattr(launch, "check_deployment", stop)
    with pytest.raises(StopBeforeProcess):
        nv.dispatch(root, args, plan, pin)
    baseline = visit._json(root / protection.BASELINE["path"])
    family = visit._json(root / baseline["family_review"]["path"])
    mutations = [
        ("approval", args.approval, None, "approval"),
        ("plan", args.plan, args.plan.read_bytes() + b" ", "plan_bytes"),
        (
            "role",
            args.approval,
            args.approval.read_bytes().replace(b"fixture_reader", b"A"),
            "scoped_grant",
        ),
        ("history", root / family["campaigns"][0]["path"], None, "target_and_history"),
        (
            "nonempty",
            root / plan["memory_dir"] / "success_cases.jsonl",
            b"{}\n",
            "certified_bank",
        ),
        ("service", root / "service.json", None, "service_acceptance"),
        ("mapping", root / "mapping.json", None, "mapping_review"),
        ("allocation", args.allocation_receipt, None, "allocation"),
    ]
    for name, path, changed, expected in mutations:
        raw = path.read_bytes()
        if changed is None:
            path.unlink()
        else:
            path.write_bytes(changed)
        try:
            audit(name, expected)
            with pytest.raises((ValueError, OSError)):
                nv.dispatch(root, args, plan, pin)
        finally:
            path.write_bytes(raw)
    assert not attempts
    save(
        "admission.json",
        dict(
            controls=results,
            proposal=proposal,
            activations=len(attempts),
            fixture_only=True,
        ),
    )
