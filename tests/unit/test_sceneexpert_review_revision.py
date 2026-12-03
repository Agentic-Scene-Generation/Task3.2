"""Synthetic code-path verification for the PI review revision."""

from __future__ import annotations

import hashlib
import json
import random

from pathlib import Path
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert import policy_pair
from scenesmith.scene_expert.experiment_identity import stable_control_signature
from scenesmith.scene_expert.memory.coverage import CoverCandidate, choose_cover
from scenesmith.scene_expert.memory.schemas import (
    MemoryCheckEvidence,
    SpatialRelationMemory,
    SuccessCase,
)
from scenesmith.scene_expert.memory.selection_policy import (
    BudgetedMemoryRetriever,
    MemoryInjectionPolicy,
)
from scenesmith.scene_expert.memory.store import FastMemoryStore
from scenesmith.scene_expert.model_routing import count_wire_routes
from scenesmith.scene_expert.paired_inference import exact_power, summarize_binary
from scenesmith.scene_expert.schemas import (
    MemoryPack,
    SceneTaskSpec,
    StageRelationContext,
)
from scenesmith.scene_expert.slow_memory.pareto import (
    native_pareto_reason,
    obligation_outcomes,
)
from scenesmith.scene_expert.slow_memory.relative import RELATIVE_POLICY
from scenesmith.scene_expert.slow_memory.schemas import (
    PreferenceEvidence,
    TrajectoryOutcome,
)
from scenesmith.utils.tool_response_integrity import (
    ToolResponseIntegrityError,
    validate_tool_response,
)
from tests.unit.test_native_completion import _png
from tests.unit.test_sceneexpert_paired_metrics import _run
from tests.unit.test_sceneexpert_memory_selection_policy import _Delegate, _selection


def test_exact_optimum_matches_bitmask_reference_independent_of_order() -> None:
    rng = random.Random(84)
    weights = {str(i): i + 1 for i in range(7)}
    limits = {"success": 2, "skill": 1, "failure": 1}
    for _ in range(40):
        records = [
            CoverCandidate(
                (rng.choice(list(limits)), str(i)),
                rng.randint(1, 8),
                i,
                frozenset(key for key in weights if rng.randrange(3) == 0),
                str(i % 5),
            )
            for i in range(8)
        ]
        expected = 0
        for mask in range(256):
            subset = [record for i, record in enumerate(records) if mask & (1 << i)]
            if (
                len(subset) > 3
                or sum(record.cost for record in subset) > 9
                or len({record.payload_key for record in subset}) != len(subset)
                or any(
                    sum(record.key[0] == kind for record in subset) > cap
                    for kind, cap in limits.items()
                )
            ):
                continue
            expected = max(
                expected,
                sum(weights[k] for k in weights if any(k in r.covers for r in subset)),
            )
        kwargs = {
            "weights": weights,
            "limits": limits,
            "max_records": 3,
            "max_chars": 9,
        }
        result = choose_cover(records, mode="coverage_exact", **kwargs)
        rng.shuffle(records)
        assert choose_cover(records, mode="coverage_exact", **kwargs) == result
        assert result[1] == expected
        assert choose_cover(records, mode="coverage_greedy", **kwargs)[1] <= expected


def _verified_relation(
    relation: str, subject: str, target: str, key: str
) -> SpatialRelationMemory:
    item = SpatialRelationMemory(
        relation_type=relation,
        subject_role=subject,
        target_role=target,
        verification_status="verified_pass",
        evidence_ref=key,
        verification_evidence=[
            MemoryCheckEvidence(
                constraint_id=key,
                check_id="check-" + key,
                stage="manipuland",
                label="pass",
                evaluation_state="evaluated",
                scoring_tier="core",
                result_hash="result",
                constraint_hash="constraint",
            )
        ],
    )
    return item.model_copy(update={"claim_hash": item.current_claim_hash()})


def test_selector_reads_current_bindings_and_replays_only_frozen_pool(
    tmp_path: Path,
) -> None:
    store = FastMemoryStore(str(tmp_path / "bank"))
    store.add_success_case(
        SuccessCase(
            case_id="memo",
            room_type="kitchen",
            stage="manipuland",
            positive_guidance=[
                "Align the kettle base with the table support before lowering."
            ],
            spatial_relations=[
                _verified_relation("on_top_of", "kettle", "table", "source")
            ],
        )
    )
    pack = MemoryPack(
        success_case_ids=["memo"],
        success_hints=["memory"],
        selections=[_selection("memo", "success", 1, "memory")],
    )
    retriever = BudgetedMemoryRetriever(
        _Delegate(pack),
        store=store,
        policy=MemoryInjectionPolicy(mode="coverage_exact"),
    )
    state = {
        "objects": [
            {"object_id": "k1", "category": "kettle"},
            {
                "object_id": "t1",
                "category": "table",
                "support_surfaces": [{"surface_id": "top"}],
            },
        ]
    }
    ctx = StageRelationContext(
        stage="manipuland",
        hard_constraints=[
            {
                "constraint_id": "target",
                "relation": "on_top_of",
                "source": "explicit_prompt",
                "subjects": {"category": "kettle"},
                "targets": {"category": "table"},
            }
        ],
    )
    task = SceneTaskSpec(room_type="kitchen", style="")
    result = retriever.retrieve(
        task, ctx.stage, relation_context=ctx, scene_state=state
    )
    assert result.success_case_ids == ["memo"]
    file = tmp_path / "selection_policy.json"
    file.write_text(json.dumps(result.selection_policy), encoding="utf-8")
    audit = policy_pair.replay_coverage(file)
    assert (
        audit["coverage_exact"]["objective"]
        == audit["coverage_greedy"]["objective"]
        == 1
    )
    state["objects"].append({"object_id": "t2", "category": "table"})
    assert not retriever.retrieve(
        task, ctx.stage, relation_context=ctx, scene_state=state
    ).selections


def test_control_signature_only_ignores_selection_mode() -> None:
    def cfg(mode: str, budget: int) -> dict:
        return {
            "experiment": {
                "scene_expert": {
                    "memory": {
                        "injection_budget": {
                            "selection_mode": mode,
                            "max_total_records": budget,
                        }
                    }
                }
            }
        }

    def signature(mode: str, budget: int) -> str:
        return stable_control_signature(
            cfg(mode, budget), controlled_dimension="fast_memory_selection"
        )

    assert signature("coverage_greedy", 3) == signature("coverage_exact", 3)
    assert signature("coverage_greedy", 3) != signature("coverage_exact", 2)


def test_model_turn_failure_does_not_dispatch_or_append_partial_tool_batch() -> None:
    def call(index: int, arguments: str) -> dict:
        return {
            "id": f"call-{index}",
            "type": "function",
            "function": {
                "name": "place",
                "arguments": arguments,
            },
        }

    def turn(reason: str, tool_calls: list[dict]) -> dict:
        return {
            "choices": [
                {"finish_reason": reason, "message": {"tool_calls": tool_calls}}
            ]
        }

    already_committed = [call(0, '{"asset":"chair"}')]
    history: list[dict] = []

    def receive(response: dict) -> None:
        validate_tool_response(response)
        history.append(response)
        already_committed.extend(response["choices"][0]["message"]["tool_calls"])

    decoded = [call(i, '{"asset":"table"}') for i in range(1, 15)]
    for reason in ("length", "tool_calls"):
        with pytest.raises(ToolResponseIntegrityError):
            receive(turn(reason, [*decoded, call(15, '{"asset":"broken"')]))
    assert not history
    assert len(already_committed) == 1
    receive(turn("tool_calls", [call(16, '{"asset":"cabinet"}')]))
    assert len(already_committed) == 2 and len(history) == 1


def test_paired_inference_keeps_unknowns_and_reproduces_exact_sizing() -> None:
    assert summarize_binary([(False, True)] * 4)["exact_mcnemar_two_sided_p"] == 0.125
    result = summarize_binary([(None, True), (True, None), (False, False)])
    assert result["exact_mcnemar_two_sided_p"] is None
    assert result["identified_risk_difference_bounds"] == pytest.approx([-1 / 3, 1 / 3])
    assert exact_power(115, 0.35, 0.15) == pytest.approx(0.7483, abs=0.0001)


@pytest.fixture
def frozen_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(
        policy_pair,
        "__file__",
        str(tmp_path / "scenesmith/scene_expert/policy_pair.py"),
    )

    def create(relative: str, text: str) -> dict:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        return {
            "path": relative,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def digest(value: dict) -> str:
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    row = {
        "ID": "370",
        "Description": "A complex synthetic classroom.",
        "Difficulty": "hard",
    }
    source = create(
        "data/original.csv",
        "ID,Description,Difficulty\n370,A complex synthetic classroom.,hard\n",
    )
    registry = create(
        "data/registry.csv",
        "ID,Description,Difficulty,SceneScope\n"
        "369,An earlier classroom.,hard,single_room\n"
        "370,A complex synthetic classroom.,hard,single_room\n",
    )
    runtime = create(
        "runtime.json",
        json.dumps(
            {
                "schema_version": "sceneexpert.policy_runtime.v1",
                "base_model_verified": True,
                "base_model_sha256": "b" * 64,
                "renderer": "private_mesa_eevee_1536_samples4",
                "fixed_seed": 42,
                "base_model_alias": "synthetic-base",
                "base_endpoint": "http://127.0.0.1:8100/v1",
            }
        ),
    )
    files = [
        create(relative, "synthetic file") for relative in policy_pair._REQUIRED_SOURCES
    ]
    plan = {
        "schema_version": policy_pair.SCHEMA,
        "pair_id": "synthetic",
        "contrast": "Bprime-C",
        "arm_order": ["greedy", "exact"],
        "start_mode": "text",
        "hard_limit_sec": 7200,
        "original_csv": source,
        "registry_csv": registry,
        "dataset_namespace": "synthetic",
        "cases": [
            {"id": "370", "raw_row_sha256": digest(row), "family": "frozen-family"}
        ],
        "memory_dir": "data/ablation_4c",
        "runtime_receipt": runtime,
        "source_files": files,
        "memory_sha256": {
            name: create("data/ablation_4c/" + name, "{}\n")["sha256"]
            for name in (
                "manifest.json",
                "success_cases.jsonl",
                "failure_cases.jsonl",
                "skills.jsonl",
                "events.jsonl",
            )
        },
    }
    plan_ref = create("plan.json", json.dumps(plan))
    return tmp_path / plan_ref["path"], plan_ref["sha256"]


def _save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _run_args(root, frozen_pair, arm, *, allocation_overrides=None):
    plan_file, plan_sha = frozen_pair
    approval = _save_json(
        root / "approval.json",
        {
            "scope": "one_policy_pair_arm_per_acp_job",
            "plan_sha256": plan_sha,
            "approved": True,
            "authorized_arms": ["greedy", "exact"],
        },
    )
    allocation = _save_json(
        root / f"allocation_{arm}.json",
        {
            "job_uid": f"fixture-job-{arm}",
            "worker_uid": f"fixture-worker-{arm}",
            "plan_sha256": plan_sha,
            "arm": arm,
            "gpu_count": 1,
            "replicas": 1,
            "restarts": 0,
            "hard_limit_sec": 7200,
            **(allocation_overrides or {}),
        },
    )
    return [
        "--run",
        "--plan",
        str(plan_file),
        "--arm",
        arm,
        "--approval",
        str(approval),
        "--allocation-receipt",
        str(allocation),
    ]


def test_pair_requires_base_model_hash_and_typed_seed(frozen_pair, tmp_path, capsys):
    plan_file = frozen_pair[0]
    plan = json.loads(plan_file.read_bytes())
    runtime_path = tmp_path / "runtime.json"
    runtime = json.loads(runtime_path.read_bytes())
    for invalid in ({"base_model_sha256": None}, {"fixed_seed": 42.0}):
        _save_json(runtime_path, {**runtime, **invalid})
        plan["runtime_receipt"]["sha256"] = hashlib.sha256(
            runtime_path.read_bytes()
        ).hexdigest()
        _save_json(plan_file, plan)
        assert policy_pair.main(["--dry-run", "--plan", str(plan_file)]) == 2
        assert (
            "base model hash, endpoint, renderer, and seed" in capsys.readouterr().err
        )


def test_frozen_pair_cli_prints_arm_diff_and_checks_launch_order(
    frozen_pair, tmp_path, monkeypatch, capsys
):
    plan_file, plan_sha = frozen_pair
    calls = []

    def fail_stub(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr(policy_pair.subprocess, "run", fail_stub)
    monkeypatch.setenv("SCENEEXPERT_INITIAL_PAIRS_DIR", "unrelated-collection")
    monkeypatch.setenv("CRITIC_PROBE_SCRIPT_SNAPSHOT", "true")
    assert policy_pair.main(["--dry-run", "--plan", str(plan_file)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["plan_sha256"] == plan_sha
    assert [
        r["controls"]["SCENEEXPERT_MEMORY_SELECTION_MODE"] for r in result["runs"]
    ] == ["coverage_greedy", "coverage_exact"]
    assert all("--scenes 370" in r["command"] for r in result["runs"])
    assert policy_pair.main(["--run", "--plan", str(plan_file), "--arm", "exact"]) == 2
    assert policy_pair.main(_run_args(tmp_path, frozen_pair, "exact")) == 2
    assert "wait for greedy's native terminal receipt" in capsys.readouterr().err
    assert (
        policy_pair.main(
            _run_args(
                tmp_path,
                frozen_pair,
                "greedy",
                allocation_overrides={"gpu_count": True},
            )
        )
        == 2
    )
    assert not calls and not (tmp_path / "outputs").exists()

    assert policy_pair.main(_run_args(tmp_path, frozen_pair, "greedy")) == 17
    assert (
        policy_pair.main(
            _run_args(
                tmp_path,
                frozen_pair,
                "exact",
                allocation_overrides={"worker_uid": "fixture-worker-greedy"},
            )
        )
        == 2
    )
    assert "distinct job and worker UID" in capsys.readouterr().err
    exact_args = _run_args(tmp_path, frozen_pair, "exact")
    assert policy_pair.main(exact_args) == 17
    assert len(calls) == 2
    env = calls[1][1]["env"]
    assert env["SCENEEXPERT_MEMORY_SELECTION_MODE"] == "coverage_exact"
    assert env["SCENEEXPERT_INITIAL_PAIRS_DIR"] == ""
    assert env["CRITIC_PROBE_SCRIPT_SNAPSHOT"] == "false"
    output = tmp_path / "outputs/critic_probe/synthetic_exact"
    terminal = policy_pair._terminal_receipt(output, plan_sha, "exact")
    assert terminal["process_exit_code"] == 17
    assert terminal["run_metrics_sha256"] is None
    assert policy_pair.main(exact_args) == 2
    assert len(calls) == 2


def _policy_metrics(arm):
    run = _run(
        "warm" if arm == "exact" else "cold", ready=True, time_sec=90, critic=0.8
    )
    shared_base = "sceneexpert.text_start.v1:" + "a" * 64
    run["run_id"] = f"synthetic_{arm}"
    run["process_exit_code"] = 0
    run["evaluation_contract"].update(
        pair_ids=["synthetic"],
        controlled_dimensions=["fast_memory_selection"],
        arms=[arm],
        shared_base_fingerprints=[shared_base],
    )
    row = run["scenes"][0]
    row.update(
        case_id="370",
        scene_index=1,
        scene_id="scene_001",
        batch_id="batch_002",
        prompt="A complex synthetic classroom.",
        evaluation_pair_id="synthetic",
        evaluation_dimension="fast_memory_selection",
        evaluation_arm=arm,
        evaluation_start_mode="text",
        checkpoint_stage="floor_plan",
        shared_base_fingerprint=shared_base,
        memory_selection_mode=f"coverage_{arm}",
    )
    row["component_flags"]["fast_memory_retrieval"] = True
    return run


@pytest.fixture
def run_policy_pair(frozen_pair, tmp_path, monkeypatch):
    def run(replace_metrics=None):
        def native_stub(cmd, **kwargs):
            assert cmd[:2] == ["bash", "scripts/run_parallel_critic_on.sh"]
            output = Path(kwargs["env"]["OUTPUT_ROOT"])
            arm = kwargs["env"]["SCENEEXPERT_EVAL_ARM"]
            metrics = _policy_metrics(arm)
            if replace_metrics is not None:
                replace_metrics(metrics)
            _save_json(output / "metrics/run_metrics.json", metrics)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(policy_pair.subprocess, "run", native_stub)
        for arm in ("greedy", "exact"):
            assert policy_pair.main(_run_args(tmp_path, frozen_pair, arm)) == 0
        return ["--inspect", "--plan", str(frozen_pair[0])]

    return run


def test_check_matches_saved_metrics_and_native_location(
    run_policy_pair, tmp_path, capsys
):
    args = run_policy_pair()
    assert policy_pair.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["outcome_comparison_ready"]
    assert (
        report["native_arm_receipts"]["exact"]["worker_uid"] == "fixture-worker-exact"
    )
    output = tmp_path / "outputs/critic_probe/synthetic_exact"
    metrics = output / "metrics/run_metrics.json"
    metrics.write_bytes(metrics.read_bytes() + b"\n")
    assert policy_pair.main(args) == 2
    assert "metrics differ from the terminal receipt" in capsys.readouterr().err
    (output / "policy_exit.json").unlink()
    assert policy_pair.main(args) == 2
    assert "native terminal receipt is missing" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("section", "key", "value", "error"),
    [
        (
            "evaluation_contract",
            "controlled_dimensions",
            ["fast_memory_retrieval"],
            "different run, planned contrast or exit",
        ),
        ("scenes", "prompt", "A rewritten task.", "frozen case or native location"),
        ("scenes", "scene_index", 0, "frozen case or native location"),
        ("scenes", "evaluation_start_mode", "checkpoint", "evaluation scope differs"),
    ],
)
def test_check_rejects_mismatched_metrics_even_with_matching_hash(
    run_policy_pair, capsys, section, key, value, error
):
    def replace_metrics(metrics):
        target = metrics["scenes"][0] if section == "scenes" else metrics[section]
        target[key] = value

    assert policy_pair.main(run_policy_pair(replace_metrics)) == 2
    assert error in capsys.readouterr().err


def test_blinded_scene_review_binds_case_house_and_both_views(
    run_policy_pair, frozen_pair, tmp_path, capsys
):
    args = run_policy_pair()
    output = tmp_path / "outputs/critic_probe/synthetic_greedy"
    scene = output / "critic_on/batch_002/hydra/scene_001"
    blend = scene / "combined_house/house.blend"
    blend.parent.mkdir(parents=True)
    blend.write_bytes(b"synthetic house")
    views = scene / "critic_final_views"
    views.mkdir()
    top, side = views / "00_top.png", views / "01_side.png"
    png = _png(1536)
    for path in (top, side):
        path.write_bytes(png)
    view_manifest = _save_json(
        views / "render_manifest.json",
        {
            "input": str(blend),
            "renderer": "BlenderRenderer.render_agent_observation_views",
            "engine": "eevee",
            "resolution": 1536,
            "samples": 4,
            "renders": [str(top), str(side)],
        },
    )

    def ref(path):
        return {
            "path": path.relative_to(output).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    entry = {
        "case_id": "370",
        "arm": "greedy",
        "reviewer": "fixture-reviewer",
        "checks": dict.fromkeys(policy_pair._PRIMARY_CHECKS, True),
        "evidence": [ref(path) for path in (blend, view_manifest, top, side)],
    }
    path = tmp_path / "review.json"
    review = {
        "schema_version": "sceneexpert.blinded_scene_review.v1",
        "plan_sha256": frozen_pair[1],
        "cases": [entry],
    }
    args += ["--blinded-review", str(path)]
    _save_json(path, review)
    assert policy_pair.main(args) == 0
    primary = json.loads(capsys.readouterr().out)["reviewed_primary"]
    assert primary["unknown_pairs"] == 1
    assert primary["identified_risk_difference_bounds"] == [-1.0, 0.0]
    assert primary["inference_ready"] is False

    entry["evidence"].pop()
    _save_json(path, review)
    assert policy_pair.main(args) == 2
    assert "must cite both checked views" in capsys.readouterr().err
    wrong_case = _save_json(
        scene.parent / "scene_000/scene_status.json", {"status": "completed"}
    )
    entry["evidence"].append(ref(wrong_case))
    _save_json(path, review)
    assert policy_pair.main(args) == 2
    assert "review evidence is from another case" in capsys.readouterr().err


def test_review_keeps_early_terminal_failures_in_assigned_denominator(
    run_policy_pair, frozen_pair, tmp_path, capsys
):
    def failed_before_hook(metrics):
        metrics["evaluation_contract"] = {}
        row = metrics["scenes"][0]
        row["status"] = "failed"
        for key in (
            "evaluation_pair_id",
            "evaluation_dimension",
            "evaluation_arm",
            "evaluation_start_mode",
            "compiled_input_fingerprint",
            "component_flags",
        ):
            row.pop(key)

    args = run_policy_pair(failed_before_hook)
    entries = []
    for arm in ("greedy", "exact"):
        path = "critic_on/batch_002.log"
        log = tmp_path / f"outputs/critic_probe/synthetic_{arm}" / path
        log.parent.mkdir()
        log.write_text("synthetic startup failure before hook\n", encoding="utf-8")
        checks = dict.fromkeys(policy_pair._PRIMARY_CHECKS)
        checks["five_native_stages"] = False
        entries.append(
            {
                "case_id": "370",
                "arm": arm,
                "reviewer": "fixture-reviewer",
                "checks": checks,
                "evidence": [
                    {
                        "path": path,
                        "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    review = _save_json(
        tmp_path / "review.json",
        {
            "schema_version": "sceneexpert.blinded_scene_review.v1",
            "plan_sha256": frozen_pair[1],
            "cases": entries,
        },
    )
    assert policy_pair.main(args + ["--blinded-review", str(review)]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["assignment_comparison_ready"] is False
    primary = report["reviewed_primary"]
    assert primary["assigned_families"] == primary["both_fail"] == 1
    assert primary["inference_ready"] is False
    assert primary["exact_mcnemar_two_sided_p"] is None
    assert primary["conservative_95pct_risk_difference_interval"] is None


def test_wire_audit_counts_an_adapter_call_outside_furniture_initial() -> None:
    index = {
        "schema_version": "sceneexpert.native_routing_index.v1",
        "case_id": "one",
        "complete": True,
        "requests": [
            {
                "request_id": "request1",
                "request_sha256": "0" * 64,
                "role": "designer",
                "stage": "furniture",
                "event": "request_initial_design",
                "adapter_scale": 1,
            },
            {
                "request_id": "request2",
                "request_sha256": "1" * 64,
                "role": "designer",
                "stage": "furniture",
                "event": "request_design_change",
                "adapter_scale": 1,
            },
        ],
    }
    assert count_wire_routes(index, "one") == {
        "initial_requests": 1,
        "initial_adapter_requests": 1,
        "non_initial_adapter_requests": 1,
    }


def test_preference_abstains_on_obligation_regression_with_native_quality_gain():
    def observation(verdict, obligations, quality):
        violations = 0 if verdict == "accepted" else 1
        return SimpleNamespace(
            outcome=TrajectoryOutcome(
                execution_complete=True,
                tool_call_valid=True,
                causal_link_verified=True,
                hard_violation_count=violations,
            ),
            evidence=PreferenceEvidence(
                evidence_id=verdict,
                kind="deterministic",
                verdict=verdict,
                authoritative=True,
                quality_score=quality,
                details={
                    "native_obligation_outcomes": obligations,
                    "relative_profile": {
                        "schema_version": RELATIVE_POLICY,
                        "report_sha256": verdict,
                        "constraints": ["a", "b"],
                        "hard_failures": violations,
                        "unknown_checks": 0,
                        "quality_score": quality,
                        "collision_count": 0,
                        "max_penetration_m": 0.0,
                        "total_penetration_m": 0.0,
                    },
                },
            ),
        )

    chosen = observation("accepted", {"a": 1, "b": 1}, 0.9)
    rejected = observation("rejected", {"a": 1, "b": 0}, 0.7)
    assert native_pareto_reason(chosen, rejected) == ""
    chosen.evidence.details["native_obligation_outcomes"]["a"] = 0
    assert native_pareto_reason(chosen, rejected) == "pareto_obligation_regression"


def test_native_obligations_use_actual_execution_and_skip_future_stages():
    constraint = {
        "constraint_id": "f",
        "stage": "furniture",
        "source": "explicit_prompt",
        "relation": "next_to",
    }
    report = {
        "stage": "furniture",
        "case_pack": {
            "intent_contract": {
                "constraints": [
                    constraint,
                    {**constraint, "constraint_id": "later", "stage": "manipuland"},
                ],
                "execution": [
                    {"constraint_id": "f", "state": "passed"},
                    {"constraint_id": "later", "state": "pending"},
                ],
            }
        },
        "results": [
            {
                "check_id": "native-check",
                "scoring_tier": "core",
                "label": "pass",
                "evidence": {"intent_constraint": constraint},
            }
        ],
    }
    assert list(obligation_outcomes(report).values()) == [1]
    report["results"][0]["check_id"] = "intent_execution__f"
    assert obligation_outcomes(report) == {}
