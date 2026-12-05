"""Synthetic code-path verification for the PI review revision."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert import policy_pair
from scenesmith.scene_expert.bank_admission import (
    BANK_FILES,
    canonical_budget,
    selection_contract,
    worker_observation,
)
from scenesmith.scene_expert.decision_replay import replay_decision
from scenesmith.scene_expert.experiment_identity import stable_control_signature
from scenesmith.scene_expert.memory.coverage import (
    CoverCandidate,
    coverage_certificates,
    Obligation,
    choose_cover,
    legacy_record_coverage,
    record_coverage,
)
from scenesmith.scene_expert.memory.placement import pair_measurements
from scenesmith.scene_expert.memory.placement_scope import (
    intended_metric,
    source_metric,
)
from scenesmith.scene_expert.memory.schemas import (
    MemoryCheckEvidence,
    PlacementEpisode,
    PlacementExperience,
    PlacementMethodStep,
    PlacementRelationEvidence,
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
    OBLIGATION_AUDIT_SCHEMA,
    native_pareto_reason,
    obligation_audit,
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
from tests.unit.test_native_completion import _final_view_fixture
from tests.unit.test_placement_experience import object_row
from tests.unit.test_sceneexpert_memory_selection_policy import _Delegate, _selection
from tests.unit.test_sceneexpert_paired_metrics import _run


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


def _action_experience(relation, subject, target, stage, instruction):
    left = object_row(f"{subject}_1", subject, 0)
    right = object_row(f"{target}_1", target, 0.6)
    constraint = {
        "constraint_id": "source-constraint",
        "source": "explicit_prompt",
        "relation": relation,
        "subjects": {"category": subject},
        "targets": {"category": target},
    }
    episode = PlacementEpisode(
        episode_id="",
        stage=stage,
        state_fingerprint="observed-original",
        subject=left,
        anchor=right,
        measurements=pair_measurements(left, right),
        evidence_refs=["original/check.json"],
        native_checks=[
            {
                "constraint": constraint,
                "status": "verified_pass",
                "check": {
                    "check_id": "actual",
                    "label": "pass",
                    "scoring_tier": "core",
                    "stage": stage,
                    "observations": {
                        "primary_object": left["object_id"],
                        "related_objects": [right["object_id"]],
                    },
                },
            }
        ],
    )
    episode.episode_id = episode.content_hash()
    metric = intended_metric(instruction)
    step = PlacementMethodStep(
        instruction=instruction,
        episode_ids=[episode.episode_id],
        evidence_kinds=["source_observation"],
        relation_binding_version=1,
        relation_bindings=[
            PlacementRelationEvidence(
                episode_id=episode.episode_id,
                subject_id=left["object_id"],
                anchor_id=right["object_id"],
                metric=metric,
                value=source_metric(episode, metric),
            )
        ],
    )
    return PlacementExperience(
        procedure=[instruction], episodes=[episode], method_steps=[step]
    )


def test_native_cover_requires_the_matching_action_and_observed_anchor():
    def score(relation, instruction, obligations):
        experience = _action_experience(
            relation, "bed", "nightstand", "furniture", instruction
        )
        record = SuccessCase(
            case_id="memo",
            room_type="bedroom",
            stage="furniture",
            placement_experience=experience,
        )
        assert not record_coverage(record, obligations)
        return legacy_record_coverage(record, obligations), {
            row.obligation_id
            for row in coverage_certificates(record, obligations, layout_only=True)
        }

    near = [
        Obligation(
            "near", "near", "nightstand", "bed", "current-nightstand", "current-bed"
        )
    ]
    assert score("near", "Move the bed near the nightstand", near) == (
        {"near"},
        {"near"},
    )
    assert score("near", "Rotate the bed to match the nightstand yaw", near) == (
        {"near"},
        set(),
    )
    assert score("near", "Move the bed on top of the nightstand", near) == (
        {"near"},
        set(),
    )
    for instruction in (
        "Move the bed anywhere except near the nightstand",
        "Move the bed far away from the area near the nightstand",
    ):
        assert score("near", instruction, near) == ({"near"}, set())
    support = Obligation(
        "support",
        "on_top_of",
        "bed",
        "nightstand",
        "current-bed",
        "current-nightstand",
        True,
    )
    assert score("on_top_of", "Place the bed onto the nightstand", [support]) == (
        {"support"},
        {"support"},
    )
    assert score(
        "on_top_of", "Place the bed anywhere except onto the nightstand", [support]
    ) == ({"support"}, set())
    assert score("on_top_of", "Place the nightstand onto the bed", [support]) == (
        {"support"},
        set(),
    )
    assert score(
        "on_top_of",
        "Place the bed onto the nightstand",
        [
            Obligation(
                "support",
                "on_top_of",
                "bed",
                "nightstand",
                "current-bed",
                "create:nightstand",
            ),
        ],
    ) == ({"support"}, set())


def test_joint_train_sources_require_primary_pair_and_verify_merged_witness(tmp_path):
    from scenesmith.scene_expert.memory.contracts import selection_from_record
    from scenesmith.scene_expert.memory.state import state_hash
    from scenesmith.scene_expert.replay_provenance import TrainSources

    experience = _action_experience(
        "near", "bed", "nightstand", "furniture", "Move the bed near the nightstand"
    )
    episode = experience.episodes[0]
    scopes = []
    identities = []
    for case, prompt in (
        ("1", "Bedroom with a bed"),
        ("2", "Guest bedroom with a bed"),
    ):
        annotation = {
            "ID": case,
            "Description": prompt,
            "Difficulty": "hard",
            "SceneScope": "single_room",
        }
        csv_path = tmp_path / f"annotation-{case}.csv"
        csv_path.write_text(
            f"ID,Description,Difficulty,SceneScope\n{case},{prompt},hard,single_room\n",
            encoding="utf-8",
        )
        evidence = {
            "schema_version": "sceneexpert.memory_writer_evidence.v1",
            "prompt": prompt,
            "run_id": f"output-{case}",
            "trace_id": "trace-0",
            "config_hash": "frozen-config",
            "placement_experience_catalog": {
                "episodes": [episode.model_dump()] if case == "2" else []
            },
        }
        run = "|".join(
            evidence[k] for k in ("run_id", "trace_id", "prompt", "config_hash")
        )
        identity = {
            "task_id": "task_" + hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "run_id": "run_" + hashlib.sha256(run.encode()).hexdigest()[:20],
            "namespace": "fixture-train",
            "family": f"train-{case}",
            "raw_row_sha256": hashlib.sha256(
                json.dumps(annotation, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }
        scopes.append(
            {
                **identity,
                "split": "train",
                "case_id": case,
                "trace_id": "trace-0",
                "annotation_csv": _ref(tmp_path, csv_path),
                "writer_original": _ref(
                    tmp_path, _save_json(tmp_path / f"evidence-{case}.json", evidence)
                ),
            }
        )
        identities.append(identity)
    key = ("success", "merged")
    record = SuccessCase(
        case_id=key[1],
        room_type="bedroom",
        stage="furniture",
        source_task_ids=[row["task_id"] for row in identities],
        source_run_ids=[row["run_id"] for row in identities],
        provenance={field: identities[0][field] for field in ("task_id", "run_id")},
        placement_experience=experience,
    )
    selection = selection_from_record(record, rank=1, memory_dir=tmp_path)
    mixed = [
        dict(scopes[0], run_id=identities[1]["run_id"]),
        dict(scopes[1], run_id=identities[0]["run_id"]),
    ]
    with pytest.raises(ValueError, match="unapproved provenance"):
        TrainSources(
            tmp_path,
            {
                "schema_version": "sceneexpert.replay_train_sources.v1",
                "reviewer": "pi",
                "sources": mixed,
            },
            "development",
            None,
        ).check_record(key, record, selection)
    witness = {
        "episode_id": episode.episode_id,
        "native_check_sha256": state_hash(episode.native_checks[0]),
        "source": identities[1],
    }
    authorization = {
        "schema_version": "sceneexpert.replay_train_sources.v2",
        "reviewer": "pi",
        "sources": scopes,
        "records": [
            {
                "key": list(key),
                "content_hash": selection.content_hash,
                "sources": identities,
                "witnesses": [witness],
            }
        ],
    }
    assert TrainSources(tmp_path, authorization, "development", None).check_record(
        key, record, selection
    )["witnesses"]
    witness["source"] = identities[0]
    with pytest.raises(ValueError, match="witness lacks a joint TRAIN original"):
        TrainSources(tmp_path, authorization, "development", None).check_record(
            key, record, selection
        )


def test_selector_reads_current_bindings_and_replays_only_frozen_pool(
    tmp_path: Path,
) -> None:
    store = FastMemoryStore(str(tmp_path / "bank"))
    store.add_success_case(
        SuccessCase(
            case_id="memo",
            room_type="kitchen",
            stage="manipuland",
            positive_guidance=["Place the kettle on top of the table."],
            placement_experience=_action_experience(
                "on_top_of",
                "kettle",
                "table",
                "manipuland",
                "Place the kettle on top of the table.",
            ),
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
    assert result.success_case_ids == []
    [suggestion] = result.selection_policy["coverage"]["pool"]
    assert suggestion["layout_covers"] == ["target"]
    assert suggestion["certificates"] == []
    file = tmp_path / "selection_policy.json"
    file.write_text(json.dumps(result.selection_policy), encoding="utf-8")
    audit = policy_pair.replay_coverage(file)
    assert (
        audit["coverage_exact"]["objective"]
        == audit["coverage_greedy"]["objective"]
        == 0
    )
    assert audit["layout_on_same_pool"]["coverage_exact"]["objective"] == 1
    state["objects"].append({"object_id": "t2", "category": "table"})
    assert not retriever.retrieve(
        task, ctx.stage, relation_context=ctx, scene_state=state
    ).selections


def test_replay_reconstructs_five_policies_and_symmetry_from_bound_inputs(tmp_path):
    bank = tmp_path / "bank"
    store = FastMemoryStore(str(bank))
    store.add_success_case(
        SuccessCase(
            case_id="ordinary",
            room_type="kitchen",
            stage="manipuland",
            positive_guidance=["Rotate the kettle to match the table yaw."],
            placement_experience=_action_experience(
                "near",
                "kettle",
                "table",
                "manipuland",
                "Rotate the kettle to match the table yaw.",
            ),
            source_task_ids=["train-task"],
            source_run_ids=["train-run"],
        )
    )
    store.add_success_case(
        SuccessCase(
            case_id="memo",
            room_type="kitchen",
            stage="manipuland",
            positive_guidance=["Place the kettle near the table."],
            placement_experience=_action_experience(
                "near",
                "kettle",
                "table",
                "manipuland",
                "Place the kettle near the table.",
            ),
            spatial_relations=[
                _verified_relation("near", "kettle", "table", "verified")
            ],
            source_task_ids=["train-task"],
            source_run_ids=["train-run"],
        )
    )
    observation = {
        "objects": [
            {"object_id": "kel", "category": "kettle"},
            {"object_id": "tab", "category": "table"},
        ]
    }
    relation = {
        "relation": "near",
        "source": "explicit_prompt",
        "subjects": {"category": "kettle"},
        "targets": {"category": "table"},
    }
    reverse = {
        **relation,
        "subjects": relation["targets"],
        "targets": relation["subjects"],
    }
    context = {
        "stage": "manipuland",
        "hard_constraints": [
            {**relation, "constraint_id": "a"},
            {**reverse, "constraint_id": "z"},
        ],
    }
    authorization = {
        "schema_version": "sceneexpert.replay_train_sources.v1",
        "reviewer": "fixture-reviewer",
        "sources": [
            {
                "task_id": "train-task",
                "run_id": "train-run",
                "split": "train",
                "family": "train-family",
                "namespace": "fixture",
                "raw_row_sha256": "1" * 64,
            }
        ],
    }
    frozen = {
        "schema_version": "sceneexpert.frozen_decision_replay.v1",
        "review_family": "dev-family",
        "memory_dir": "bank",
        "memory_sha256": {
            file.name: _ref(bank, file)["sha256"]
            for file in bank.iterdir()
            if file.name
            in {
                "manifest.json",
                "events.jsonl",
                "success_cases.jsonl",
                "failure_cases.jsonl",
                "skills.jsonl",
            }
        },
        "budget": {"max_total_records": 1},
        "random_draws": 4,
        "random_seed": 42,
        "match_tolerance_chars": 16,
    }
    sources = {
        "task_spec": SceneTaskSpec(room_type="kitchen", style="").model_dump(),
        "relation_context": context,
        "observation": observation,
        "recall": MemoryPack(success_case_ids=["ordinary", "memo"]).model_dump(),
        "source_authorization": authorization,
    }
    for key, value in sources.items():
        frozen[key] = _ref(tmp_path, _save_json(tmp_path / f"{key}.json", value))
    path = _save_json(tmp_path / "replay.json", frozen)
    first = replay_decision(tmp_path, path)
    assert first == replay_decision(tmp_path, path)
    assert json.loads(json.dumps(first, allow_nan=False))["target"] is None
    assert first["actual_delivery_and_outcome"] == "unobserved"
    assert first["arms"]["priority"]["objective"] == 0
    assert (
        first["arms"]["coverage_exact"]["objective"]
        == first["arms"]["coverage_greedy"]["objective"]
        == 0
    )
    # The legacy writer payload has no independently verified native layout.
    assert first["arms"]["coverage_exact"]["layout_selection"] == {
        "selected": [],
        "objective": 0,
    }
    assert len(first["arms"]["matched_random"]["draws"]) == 4

    context["hard_constraints"] = [
        {**reverse, "constraint_id": "a"},
        {**relation, "constraint_id": "z"},
    ]
    frozen["relation_context"] = _ref(
        tmp_path, _save_json(tmp_path / "relation_context.json", context)
    )
    replayed = replay_decision(tmp_path, _save_json(path, frozen))
    assert (
        replayed["arms"]["coverage_exact"]["records"]
        == first["arms"]["coverage_exact"]["records"]
    )
    assert (
        replayed["arms"]["coverage_exact"]["layout_selection"]
        == first["arms"]["coverage_exact"]["layout_selection"]
    )

    authorization["sources"][0]["family"] = "dev-family"
    frozen["source_authorization"] = _ref(
        tmp_path, _save_json(tmp_path / "source_authorization.json", authorization)
    )
    with pytest.raises(ValueError, match="training or review family"):
        replay_decision(tmp_path, _save_json(path, frozen))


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


def _freeze_contract(root, plan):
    path = root / plan["cohort_manifest"]["path"]
    cohort = json.loads(path.read_bytes())
    runtime = json.loads((root / plan["runtime_receipt"]["path"]).read_bytes())
    cohort["backbone_contract"] = policy_pair.backbone_contract(runtime)
    cohort["selection_contract"] = selection_contract(plan)
    plan["cohort_manifest"] = _ref(root, _save_json(path, cohort))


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

    official = (
        Path(__file__).resolve().parents[2] / policy_pair.SCENEEVAL_SOURCE
    ).read_text(encoding="utf-8")
    source = create(policy_pair.SCENEEVAL_SOURCE, official)
    rows = {row["ID"]: row for row in csv.DictReader(io.StringIO(official))}
    row = rows["370"]
    row_sha = hashlib.sha256(
        json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    derived = io.StringIO(newline="")
    writer = csv.DictWriter(derived, fieldnames=[*row, "SceneScope"])
    writer.writeheader()
    writer.writerows(
        dict(rows[key], SceneScope="single_room")
        for key in ("369", "370", "406", "424", "442")
    )
    registry = create("data/registry.csv", derived.getvalue())
    cohort = create(
        "cohort.json",
        json.dumps(
            {
                "schema_version": "sceneexpert.scientific_cohort.v1",
                "protocol_id": policy_pair.H1_PROTOCOL,
                "dataset_namespace": "sceneeval500",
                "official_source_sha256": policy_pair.SCENEEVAL_SHA256,
                "phase": "development",
                "reviewer": "fixture-pi",
                "cases": [
                    {
                        "id": "370",
                        "raw_row_sha256": row_sha,
                        "family": "frozen-family",
                        "split": "development",
                        "scope": "single_room",
                        "complexity_axes": ["count", "support"],
                        "assets_observable": True,
                        "exposures": ["fixture"],
                    }
                ],
            }
        ),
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
        "dataset_namespace": "sceneeval500",
        "protocol_id": policy_pair.H1_PROTOCOL,
        "cohort_manifest": cohort,
        "cases": [{"id": "370", "raw_row_sha256": row_sha, "family": "frozen-family"}],
        "memory_dir": "data/ablation_4c",
        "runtime_receipt": runtime,
        "source_files": files,
        "source_roster": create(
            "roster.json",
            json.dumps(
                {
                    "task_source": {
                        "namespace": "fixture-train",
                        "original_csv": source,
                    },
                    "tasks": [],
                }
            ),
        ),
        "source_authorization": create(
            "auth.json",
            json.dumps(
                {
                    "schema_version": "sceneexpert.replay_train_sources.v2",
                    "reviewer": "fixture-pi",
                    "sources": [],
                    "records": [],
                }
            ),
        ),
    }
    bank = tmp_path / plan["memory_dir"]
    FastMemoryStore(str(bank))
    plan["memory_sha256"] = {
        name: _ref(tmp_path, bank / name)["sha256"] for name in BANK_FILES
    }
    manifest = json.loads((tmp_path / cohort["path"]).read_bytes())
    for identifier in ("406", "424", "442"):
        raw = json.dumps(
            rows[identifier], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        manifest["cases"].append(
            {
                **manifest["cases"][0],
                "id": identifier,
                "family": f"family-{identifier}",
                "raw_row_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            }
        )
    _save_json(tmp_path / cohort["path"], manifest)
    plan["budget"] = {"max_total_records": 1}
    _freeze_contract(tmp_path, plan)
    plan_ref = create("plan.json", json.dumps(plan))
    return tmp_path / plan_ref["path"], plan_ref["sha256"]


def _save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _ref(root, path):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _run_args(root, frozen_pair, arm, *, allocation_overrides=None):
    plan_file, plan_sha = frozen_pair
    approval = _save_json(
        root / "approval.json",
        {
            "scope": "one_policy_pair_arm_per_acp_job",
            "plan_sha256": plan_sha,
            "approved": True,
            "authorized_arms": json.loads(plan_file.read_bytes())["arm_order"],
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


def test_official_cohort_refuses_spoofed_source_and_exposure(
    frozen_pair, tmp_path, capsys
):
    plan_path = frozen_pair[0]
    plan = json.loads(plan_path.read_bytes())
    cohort_path = tmp_path / plan["cohort_manifest"]["path"]
    official = tmp_path / plan["original_csv"]["path"]
    original_bytes = official.read_bytes()
    changed = original_bytes.replace(b"A bedroom", b"A class room", 1)
    assert original_bytes != changed
    official.write_bytes(changed)
    _save_json(plan_path, {**plan, "original_csv": _ref(tmp_path, official)})
    args = ["--dry-run", "--plan", str(plan_path)]
    assert policy_pair.main(args) == 2
    assert "pinned official" in capsys.readouterr().err
    official.write_bytes(original_bytes)

    cohort = json.loads(cohort_path.read_bytes())
    cohort.update(phase="confirmation")
    cohort["cases"][0]["split"] = "confirmation"
    _save_json(cohort_path, cohort)
    _save_json(plan_path, {**plan, "cohort_manifest": _ref(tmp_path, cohort_path)})
    assert policy_pair.main(args) == 2
    assert "cohort or exposure boundary" in capsys.readouterr().err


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


def _policy_metrics(arm, prompt):
    adapter_pair = arm in {"base", "adapter"}
    dimension = "furniture_initial_adapter" if adapter_pair else "fast_memory_selection"
    run = _run(
        "warm" if arm in {"exact", "adapter"} else "cold",
        ready=True,
        time_sec=90,
        critic=0.85 if arm == "adapter" else 0.8,
    )
    shared_base = "sceneexpert.text_start.v1:" + "a" * 64
    run["experiment_identity"]["models"] = ["synthetic-base"]
    run["run_id"] = f"synthetic_{arm}"
    run["process_exit_code"] = 0
    run["evaluation_contract"].update(
        pair_ids=["synthetic"],
        controlled_dimensions=[dimension],
        arms=[arm],
        shared_base_fingerprints=[shared_base],
    )
    row = run["scenes"][0]
    row.update(
        case_id="370",
        scene_index=1,
        scene_id="scene_001",
        batch_id="batch_002",
        prompt=prompt,
        evaluation_pair_id="synthetic",
        evaluation_dimension=dimension,
        evaluation_arm=arm,
        evaluation_start_mode="text",
        checkpoint_stage="floor_plan",
        shared_base_fingerprint=shared_base,
        memory_selection_mode="coverage_exact" if adapter_pair else f"coverage_{arm}",
        sceneexpert_pass_scene=True,
        memory_snapshot_fingerprint=run["memory_identity"]["snapshot_fingerprints"][0],
        memory_snapshot_revision=run["memory_identity"]["snapshot_revisions"][0],
        memory_read_only=True,
        memory_snapshot_unchanged=True,
    )
    row["component_flags"]["fast_memory_retrieval"] = True
    run["code_provenance"]["source_bundle_hash"] = row["source_bundle_hash"]
    return run


@pytest.fixture
def run_policy_pair(frozen_pair, tmp_path, monkeypatch):
    def run(replace_metrics=None):
        plan = json.loads(frozen_pair[0].read_bytes())
        plan_ref = (
            frozen_pair[0],
            hashlib.sha256(frozen_pair[0].read_bytes()).hexdigest(),
        )
        _, assigned = policy_pair._assigned_cases(plan, tmp_path)
        case = assigned["370"]

        def native_stub(cmd, **kwargs):
            assert cmd[:2] == ["bash", "scripts/run_parallel_critic_on.sh"]
            output = Path(kwargs["env"]["OUTPUT_ROOT"])
            arm = kwargs["env"]["SCENEEXPERT_EVAL_ARM"]
            env = kwargs["env"]
            policy = canonical_budget(plan["budget"])
            case.artifacts(output)["selector"].write_bytes(
                worker_observation(
                    env["SCENEEXPERT_BANK_ADMISSION_SHA256"],
                    case.prompt,
                    arm,
                    env["SCENEEXPERT_MEMORY_SELECTION_MODE"],
                    policy,
                )
            )
            launch = json.loads((output / "policy_run_receipt.json").read_bytes())
            runtime = json.loads((tmp_path / plan["runtime_receipt"]["path"]).read_bytes())
            _save_json(output / "native_model_load.json", {
                **{k: launch[k] for k in ("job_uid", "worker_uid", "plan_sha256", "arm")},
                **policy_pair.backbone_contract(runtime),
                "loaded": True, "schema_version": "sceneexpert.native_model_load.v1",
            })
            metrics = _policy_metrics(arm, case.prompt)
            if replace_metrics is not None:
                replace_metrics(metrics)
            _save_json(output / "metrics/run_metrics.json", metrics)
            row = metrics["scenes"][0]
            artifacts = case.artifacts(output)
            _save_json(
                artifacts["status"],
                {
                    "scene_id": case.scene_index,
                    "prompt": case.prompt,
                    "status": row["status"],
                },
            )
            if arm in {"base", "adapter"} and row["status"] != "failed":
                _record_application_fixture(output)
            if row["status"] != "failed":
                _save_json(
                    artifacts["trace"],
                    {
                        "scene_id": case.scene_id,
                        "prompt": case.prompt,
                        "status": "completed",
                        "final_report": {"generation_status": "complete"},
                        "stages": [
                            {
                                "stage": stage,
                                "execution_evidence": {
                                    "stage_agent_invoked": True,
                                    "stage_outcome": "passed",
                                },
                            }
                            for stage in policy_pair._NATIVE_STAGES
                        ],
                    },
                )
                _final_view_fixture(artifacts["status"].parent, resolution=1536)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(policy_pair.subprocess, "run", native_stub)
        for arm in plan["arm_order"]:
            assert policy_pair.main(_run_args(tmp_path, plan_ref, arm)) == 0
        return ["--inspect", "--plan", str(frozen_pair[0])]

    return run


def test_both_arms_reporting_the_same_wrong_backbone_are_rejected(
    run_policy_pair, capsys
):
    def replace_model(metrics):
        metrics["experiment_identity"]["models"] = ["different-base"]

    inspect_args = run_policy_pair(replace_model)
    assert policy_pair.main(inspect_args) == 2
    assert "observed model differs from frozen service alias" in capsys.readouterr().err


def test_runtime_and_plan_cannot_replace_the_frozen_cohort_backbone(
    frozen_pair, tmp_path, capsys
):
    path, _ = frozen_pair
    plan = json.loads(path.read_bytes())
    runtime_path = tmp_path / plan["runtime_receipt"]["path"]
    runtime = json.loads(runtime_path.read_bytes())
    runtime["base_model_alias"] = "replacement-base"
    _save_json(runtime_path, runtime)
    plan["runtime_receipt"] = _ref(tmp_path, runtime_path)
    _save_json(path, plan)
    assert policy_pair.main(["--dry-run", "--plan", str(path)]) == 2
    assert "frozen cohort backbone differs" in capsys.readouterr().err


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
    assert policy_pair.main(args) == 3
    report = json.loads(capsys.readouterr().out)
    assert "terminal" in report["native_evidence_gaps"]["exact"]
    assert set(report["native_launch_receipts"]) == {"greedy", "exact"}
    assert set(report["native_arm_receipts"]) == {"greedy"}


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
    views = scene / "critic_final_views"
    top, side = views / "00_top.png", views / "01_side.png"
    view_manifest = views / "render_manifest.json"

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
    assert policy_pair.main(args) == 3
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


def test_native_endpoint_refuses_derived_failure_and_keeps_certified_failure(tmp_path):
    case = policy_pair.AssignedCase(0, "Fixture prompt")
    artifacts = case.artifacts(tmp_path)
    row = {"status": "completed", "generation_status": "partial"}
    status = {"scene_id": 0, "prompt": case.prompt, "status": "completed"}
    trace = {
        "scene_id": case.scene_id,
        "prompt": case.prompt,
        "status": "completed",
        "final_report": {"generation_status": "complete"},
        "stages": [
            {
                "stage": stage,
                "execution_evidence": {
                    "stage_agent_invoked": True,
                    "stage_outcome": "passed",
                },
            }
            for stage in policy_pair._NATIVE_STAGES
        ],
    }
    for key, content in [("status", status), ("trace", trace)]:
        _save_json(artifacts[key], content)
    digests = {
        key: _ref(tmp_path, artifacts[key])["sha256"] for key in ("status", "trace")
    }
    conflict = policy_pair._native_case(case, row, tmp_path, digests)
    assert (
        conflict.conflict and conflict.complete is None and len(conflict.evidence) == 2
    )
    missing = policy_pair._native_case(case, {"status": "failed"}, tmp_path, {})
    assert missing.complete is None and not missing.conflict
    _save_json(artifacts["status"], {**status, "status": "failed"})
    failure = policy_pair._native_case(
        case,
        {"status": "failed"},
        tmp_path,
        {
            "status": _ref(tmp_path, artifacts["status"])["sha256"],
        },
    )
    assert failure.complete is False and not failure.conflict


def test_review_keeps_early_terminal_failures_in_assigned_denominator(
    run_policy_pair, frozen_pair, tmp_path, capsys
):
    def failed_before_hook(metrics):
        metrics["evaluation_contract"] = {}
        row = metrics["scenes"][0]
        row["status"] = "failed"
        row["generation_status"] = "failed"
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
        log.parent.mkdir(exist_ok=True)
        log.write_text("synthetic startup failure before hook\n", encoding="utf-8")
        checks = dict.fromkeys(policy_pair._PRIMARY_CHECKS)
        checks["five_native_stages"] = arm == "exact"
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
    assert primary["rescues"] == 0
    assert primary["conflicts"] == [
        {
            "case_id": "370",
            "arm": "exact",
            "reason": "blind_completion_conflicts_with_native_failure",
        }
    ]
    assert primary["inference_ready"] is False
    assert primary["exact_mcnemar_two_sided_p"] is None
    assert primary["conservative_95pct_risk_difference_interval"] is None


def _blind_review(root, plan, outcomes):
    plan_ref = _ref(root, plan)
    anonymous, mapping, cases = [], [], []
    for arm, passed in outcomes.items():
        output = root / f"outputs/critic_probe/synthetic_{arm}"
        scene = output / "critic_on/batch_002/hydra/scene_001"
        evidence = [
            _ref(output, scene / path)
            for path in (
                "combined_house/house.blend",
                "critic_final_views/render_manifest.json",
                "critic_final_views/00_top.png",
                "critic_final_views/01_side.png",
            )
        ]
        blind_id = f"uuid-{len(cases)}"
        checks = {
            **dict.fromkeys(policy_pair._PRIMARY_CHECKS, True),
            "required_inventory": passed,
        }
        assignment = {"blind_id": blind_id, "case_id": "370", "arm": arm}
        mapping.append(assignment)
        anonymous.append(
            {
                "blind_id": blind_id,
                "checks": checks,
                "evidence_sha256": sorted(ref["sha256"] for ref in evidence),
            }
        )
        cases.append(
            {
                **assignment,
                "reviewer": "blind-reviewer",
                "checks": checks,
                "evidence": evidence,
            }
        )
    anonymous_path = _save_json(
        root / "anonymous.json",
        {
            "schema_version": "sceneexpert.anonymous_scene_review.v1",
            "reviewer": "blind-reviewer",
            "cases": anonymous,
        },
    )
    unblind_path = _save_json(
        root / "unblind.json",
        {
            "schema_version": "sceneexpert.scene_review_unblind.v1",
            "reviewer": "separate-unblinder",
            "plan_sha256": plan_ref["sha256"],
            "anonymous_sha256": _ref(root, anonymous_path)["sha256"],
            "cases": mapping,
        },
    )
    return _save_json(
        root / "review.json",
        {
            "schema_version": "sceneexpert.blinded_scene_review.v2",
            "plan_sha256": plan_ref["sha256"],
            "anonymous_review": _ref(root, anonymous_path),
            "unblind_map": _ref(root, unblind_path),
            "cases": cases,
        },
    )


def _record_application_fixture(output):
    from httpx import Request, Response

    from scenesmith.scene_expert.routing_dispatch import _begin, _decision_receipt, _respond

    start = json.loads((output / "policy_run_receipt.json").read_bytes())
    for role, event in (
        ("designer", "request_initial_design"),
        ("critic", "request_critique"),
    ):
        request = Request(
            "POST", "http://example.invalid/v1/chat/completions", json={"event": event}
        )
        decision = {
            "case_id": "370",
            "decision_id": "decision-" + role,
            "stage": "furniture",
            "role": role,
            "event": event,
        }
        _decision_receipt(output, start, decision, "started")
        _begin(output, start, request, decision)
        _respond(output, Response(200, request=request))
        _decision_receipt(output, start, decision, "completed")


def _write_routes(output, *, unexpected_scale=False, erase_witnesses=False):
    terminal = json.loads((output / "policy_exit.json").read_bytes())
    identity = {
        key: terminal[key] for key in ("plan_sha256", "arm", "job_uid", "worker_uid")
    }
    adapter = terminal["arm"] == "adapter"
    app = [
        json.loads(path.read_bytes())
        for path in sorted(
            (output / "application_dispatch/370").glob("*.dispatch.json")
        )
    ]
    original = [
        {
            **row,
            "adapter_scale": int(
                adapter if row["role"] == "designer" else unexpected_scale
            ),
        }
        for row in app
        if not erase_witnesses
    ]
    model = _save_json(
        output / "model_load.json",
        {
            "schema_version": "sceneexpert.native_model_load.v1",
            **identity,
            "loaded": True,
            "base_model_sha256": terminal["base_model_sha256"],
            "adapter_sha256": terminal["adapter_sha256"] if adapter else None,
        },
    )
    index = _save_json(
        output / "wire_index.json",
        {
            "schema_version": "sceneexpert.native_routing_index.v1",
            "case_id": "370",
            "complete": True,
            "requests": original,
        },
    )
    forwarded = [
        {
            **row,
            "sent": True,
            "forwarded_wire_sha256": row["request_sha256"],
            "received_request_sha256": row["request_sha256"],
        }
        for row in original
    ]
    transport = _save_json(
        output / "forwarded.json",
        {
            "schema_version": "sceneexpert.native_forwarded_inventory.v2",
            **identity,
            "case_id": "370",
            "complete": True,
            "forwarded_count": len(forwarded),
            "forwarded": forwarded,
            "received": forwarded,
            "terminal_phase": "pre_dispatch_failure" if not app else "native_execution",
        },
    )
    return _save_json(
        output / "model_routing_review.json",
        {
            "schema_version": "sceneexpert.routing_review.v3",
            **identity,
            "run_metrics_sha256": terminal["run_metrics_sha256"],
            "model_load_receipt": _ref(output, model),
            "cases": [
                {
                    "case_id": "370",
                    "wire_index": _ref(output, index),
                    "transport_receipt": _ref(output, transport),
                }
            ],
        },
    )


def test_c_d_accepts_sealed_zero_dispatch_for_verified_early_failure(tmp_path):
    from scenesmith.scene_expert.model_routing import attach_routing_review
    from scenesmith.scene_expert.routing_dispatch import CAPTURE_SCHEMA

    metrics = _save_json(tmp_path / "metrics.json", {"fixture": True})
    terminal = {
        "plan_sha256": "a" * 64,
        "arm": "base",
        "job_uid": "job-fixture",
        "worker_uid": "worker-fixture",
        "base_model_sha256": "b" * 64,
        "run_metrics_sha256": _ref(tmp_path, metrics)["sha256"],
        "dispatch_capture": {
            "schema_version": CAPTURE_SCHEMA,
            "cases_by_scene": {"scene_001": "370"},
        },
        "application_artifact_sha256": {"370": {}},
    }
    _save_json(tmp_path / "policy_exit.json", terminal)
    _write_routes(tmp_path)
    run = {"scenes": [{"case_id": "370"}]}
    attach_routing_review(
        tmp_path,
        metrics,
        run,
        terminal=terminal,
        native_outcomes={"370": False},
        scene_directories={"370": tmp_path / "scene_001"},
    )
    assert run["scenes"][0]["model_routing"]["initial_requests"] == 0
    assert run["scenes"][0]["model_routing"]["application_inventory_complete"] is True
    with pytest.raises(
        ValueError, match="zero requests lack independent early-failure evidence"
    ):
        attach_routing_review(
            tmp_path,
            metrics,
            {"scenes": [{"case_id": "370"}]},
            terminal=terminal,
            native_outcomes={"370": None},
            scene_directories={"370": tmp_path / "scene_001"},
        )


def test_c_d_reconciles_sdk_retries_and_duplicate_observations(tmp_path, monkeypatch):
    import asyncio

    from httpx import Request, Response

    from scenesmith.scene_expert.model_routing import attach_routing_review
    from scenesmith.scene_expert.routing_dispatch import (
        CAPTURE_SCHEMA,
        async_dispatch_hooks,
        capture_files,
        routed_invocation,
    )

    metrics = _save_json(tmp_path / "metrics.json", {"fixture": True})
    scene = tmp_path / "scene_001"
    terminal = {
        "plan_sha256": "a" * 64,
        "arm": "base",
        "job_uid": "job-fixture",
        "worker_uid": "worker-fixture",
        "base_model_sha256": "b" * 64,
        "run_metrics_sha256": _ref(tmp_path, metrics)["sha256"],
        "dispatch_capture": {
            "schema_version": CAPTURE_SCHEMA,
            "cases_by_scene": {"scene_001": "370"},
        },
    }
    _save_json(tmp_path / "policy_run_receipt.json", terminal)
    monkeypatch.setenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT", str(tmp_path))
    hooks = async_dispatch_hooks()

    async def invoke():
        with routed_invocation(
            scene, stage="furniture", role="designer", event="request_initial_design"
        ) as decision:
            for status in (429, 200):
                request = Request("POST", "https://example.invalid/v1/chat/completions", json={})
                await hooks["request"][0](request)
                await hooks["response"][0](Response(status, request=request))
            return decision

    decision = asyncio.run(invoke())
    for index in range(2):
        _save_json(
            scene / f"scene_expert/audit/llm_payloads/observation_{index}.json",
            {
                "created_at": str(index),
                "decision_id": decision,
                "stage": "furniture",
                "agent_role": "designer",
                "event": "request_initial_design",
                "prompt": "Place a bed.",
                "output": "The bed is placed.",
            },
        )
    terminal["application_artifact_sha256"] = {"370": capture_files(tmp_path, "370", scene)}
    _save_json(tmp_path / "policy_exit.json", terminal)
    _write_routes(tmp_path)
    run = {"scenes": [{"case_id": "370"}]}
    attach_routing_review(
        tmp_path, metrics, run, terminal=terminal, native_outcomes={"370": True},
        scene_directories={"370": scene},
    )
    facts = run["application_dispatch"]["370"]
    assert (facts["attempted"], facts["completed_decisions"], facts["model_responses"]) == (2, 1, 1)


def test_shared_route_and_blind_review_gate_at_promotion_cli(
    run_policy_pair, frozen_pair, tmp_path, monkeypatch, capsys
):
    from scenesmith.scene_expert.slow_memory import evaluation
    from scripts.evaluate_sceneexpert_dpo import main as evaluate

    monkeypatch.setattr(
        evaluation, "__file__", str(tmp_path / "dummy/a/b/evaluation.py")
    )
    plan_path = frozen_pair[0]
    plan = json.loads(plan_path.read_bytes())
    runtime_path = tmp_path / plan["runtime_receipt"]["path"]
    runtime = json.loads(runtime_path.read_bytes())
    runtime["adapter_route"] = {
        "verified_furniture_initial_only": True,
        "adapter_sha256": "d" * 64,
        "endpoint": "http://127.0.0.1:8300/v1",
    }
    _save_json(runtime_path, runtime)
    config = _save_json(
        tmp_path / "threshold.json",
        {
            "quality_gate": {"scene_level": {"minimum_paired_cases": 1}},
        },
    )
    plan.update(
        contrast="C-D",
        arm_order=["base", "adapter"],
        runtime_receipt=_ref(tmp_path, runtime_path),
        promotion_config=_ref(tmp_path, config),
    )
    with pytest.raises(ValueError, match="whole furniture initial designer SDK"):
        policy_pair._pair_arms(
            plan | {"adapter_intervention_scope": "first_provider_turn"}
        )
    _freeze_contract(tmp_path, plan)
    _save_json(plan_path, plan)
    inspect = run_policy_pair()
    review = _blind_review(tmp_path, plan_path, {"base": False, "adapter": True})
    for arm in plan["arm_order"]:
        _write_routes(tmp_path / f"outputs/critic_probe/synthetic_{arm}")
    report = tmp_path / "promotion.json"
    args = ["--plan", str(plan_path), "--blinded-review", str(review)]
    cli = [*args, "--output", str(report), "--config", str(config)]
    assert policy_pair.main([*inspect, "--blinded-review", str(review)]) == 0
    inspected_result = json.loads(capsys.readouterr().out)
    assert inspected_result["reviewed_primary"]["rescues"] == 1
    assert (
        inspected_result["adapter_intervention_scope"]
        == "furniture_initial_designer_sdk_invocation"
    )
    assert evaluate(cli) == 0
    assert (
        json.loads(report.read_bytes())["adapter_intervention_scope"]
        == inspected_result["adapter_intervention_scope"]
    )
    assert (
        json.loads(report.read_bytes())["summary"]["verified_adapter_initial_requests"]
        == 1
    )
    capsys.readouterr()
    base = tmp_path / "outputs/critic_probe/synthetic_base"
    _write_routes(base, erase_witnesses=True)
    assert policy_pair.main([*inspect, "--blinded-review", str(review)]) == 3
    erased = json.loads(capsys.readouterr().out)
    assert erased["application_dispatch"]["base"]["370"]["model_responses"] == 2
    assert erased["application_dispatch"]["base"]["370"]["forwarded"] == 0
    assert evaluate(cli) == 3
    assert json.loads(report.read_bytes())["promotable"] is False
    _write_routes(base)

    adapter = tmp_path / "outputs/critic_probe/synthetic_adapter"
    for missing in (
        adapter / "model_routing_review.json",
        adapter / "forwarded.json",
        tmp_path / "unblind.json",
    ):
        backup = missing.read_bytes()
        missing.unlink()
        assert evaluate(cli) == 3
        assert json.loads(report.read_bytes())["promotable"] is False
        missing.write_bytes(backup)

    model = adapter / "model_load.json"
    route_review = adapter / "model_routing_review.json"
    load = json.loads(model.read_bytes())
    load["adapter_sha256"] = "f" * 64
    _save_json(model, load)
    receipt = json.loads(route_review.read_bytes())
    receipt["model_load_receipt"] = _ref(adapter, model)
    _save_json(route_review, receipt)
    assert evaluate(cli) == 3
    assert any(
        "Loaded model receipt differs" in reason
        for reason in json.loads(report.read_bytes())["failures"]
    )

    _write_routes(adapter, unexpected_scale=True)
    assert evaluate(cli) == 3
    assert (
        json.loads(report.read_bytes())["summary"]["verified_adapter_initial_requests"]
        == 0
    )
    _write_routes(adapter)
    capsys.readouterr()
    from scenesmith.scene_expert.routing_dispatch import _decision_receipt, capture_files

    start = json.loads((base / "policy_run_receipt.json").read_bytes())
    unmatched = {
        "case_id": "370",
        "decision_id": "second-designer-decision",
        "stage": "furniture",
        "role": "designer",
        "event": "request_initial_design",
    }
    _decision_receipt(base, start, unmatched, "started")
    _decision_receipt(base, start, unmatched, "completed")
    terminal_path = base / "policy_exit.json"
    terminal = json.loads(terminal_path.read_bytes())
    _, assigned = policy_pair._assigned_cases(plan, tmp_path)
    terminal["application_artifact_sha256"]["370"] = capture_files(
        base, "370", assigned["370"].artifacts(base)["status"].parent
    )
    _save_json(terminal_path, terminal)
    assert policy_pair.main([*inspect, "--blinded-review", str(review)]) == 3
    report_json = json.loads(capsys.readouterr().out)
    assert "do not reconcile" in report_json["route_errors"]["base"]
    assert evaluate(cli) == 3
    assert json.loads(report.read_bytes())["promotable"] is False


def test_missing_native_arm_preserves_each_assigned_outcome(
    run_policy_pair, frozen_pair, tmp_path, capsys
):
    args = run_policy_pair()
    review = _blind_review(tmp_path, frozen_pair[0], {"greedy": True, "exact": True})
    args += ["--blinded-review", str(review)]
    assert policy_pair.main(args) == 0
    primary = json.loads(capsys.readouterr().out)["reviewed_primary"]
    assert primary["assigned_families"] == primary["both_pass"] == 1
    (tmp_path / "outputs/critic_probe/synthetic_exact/policy_exit.json").unlink()
    assert policy_pair.main(args) == 3
    primary = json.loads(capsys.readouterr().out)["reviewed_primary"]
    assert primary["assigned_families"] == primary["unknown_pairs"] == 1
    assert (
        primary["by_arm"]["greedy"]["passed"]
        == primary["by_arm"]["exact"]["unknown"]
        == 1
    )


@pytest.mark.parametrize("early", [set(), {"greedy"}, {"greedy", "exact"}])
def test_unblinded_inspection_keeps_each_verified_early_failure(
    run_policy_pair, capsys, tmp_path, early
):
    def native_outcome(metrics):
        row = metrics["scenes"][0]
        if row["evaluation_arm"] in early:
            row.update(status="failed", generation_status="failed")

    args = run_policy_pair(native_outcome)
    capsys.readouterr()
    report = policy_pair.inspect_policy_pair(tmp_path, Path(args[-1]), None).report
    primary = report["reviewed_primary"]
    assert set(report["native_arm_receipts"]) == {"greedy", "exact"}
    assert not primary["inference_ready"]
    assert not primary["blind_identity_verified"]
    outcomes = primary["case_outcomes"]["370"]
    assert {arm: row["passed"] for arm, row in outcomes.items()} == {
        arm: False if arm in early else None for arm in ("greedy", "exact")
    }


def test_batch_accounting_keeps_four_families_and_rejects_reused_worker(
    tmp_path, monkeypatch
):
    from scenesmith.scene_expert.policy_batch import inspect_policy_batch

    cases = [
        {"id": str(i), "family": f"family-{i}", "raw_row_sha256": str(i) * 64}
        for i in range(1, 5)
    ]
    cohort = _ref(
        tmp_path,
        _save_json(tmp_path / "cohort.json", {"phase": "development", "cases": cases}),
    )
    assignments = []
    controls = [(True, True), (False, True), (True, False), (None, True)]
    for case in cases:
        case_id = case["id"]
        plan = {
            "pair_id": case_id,
            "cases": [case],
            "cohort_manifest": cohort,
            "contrast": "Bprime-C",
        }
        assignments.append(
            {
                "family": case["family"],
                "plan": _ref(
                    tmp_path, _save_json(tmp_path / f"p-{case_id}.json", plan)
                ),
                "blinded_review": _ref(
                    tmp_path, _save_json(tmp_path / f"b-{case_id}.json", {})
                ),
                "allocations": {
                    arm: {
                        "job_uid": f"j-{case_id}-{arm}",
                        "worker_uid": f"w-{case_id}-{arm}",
                    }
                    for arm in ("greedy", "exact")
                },
            }
        )
    batch = _save_json(
        tmp_path / "batch.json",
        {
            "schema_version": "sceneexpert.policy_pair_batch.v1",
            "contrast": "Bprime-C",
            "cohort_manifest": cohort,
            "pairs": assignments,
        },
    )
    monkeypatch.setattr(
        policy_pair, "_pair_arms", lambda _: ("fixture", "greedy", "exact")
    )
    reuse = False

    def inspect(root, plan, review):
        case_id = json.loads(plan.read_bytes())["pair_id"]
        index = int(case_id) - 1
        allocations = {
            arm: dict(receipt)
            for arm, receipt in assignments[index]["allocations"].items()
        }
        if reuse and index == 1:
            allocations["greedy"] = assignments[0]["allocations"]["greedy"]
        launches = allocations.copy()
        left, right = controls[index]
        if left is None:
            allocations.pop("greedy")
        return SimpleNamespace(
            report={
                "native_launch_receipts": launches,
                "native_arm_receipts": allocations,
                "reviewed_primary": {
                    "case_outcomes": {
                        case_id: {
                            "greedy": {"passed": left},
                            "exact": {"passed": right},
                        }
                    },
                    "conflicts": [],
                    "inference_ready": left is not None,
                },
            }
        )

    monkeypatch.setattr(policy_pair, "inspect_policy_pair", inspect)
    report = inspect_policy_batch(tmp_path, batch)
    assert (
        report["assigned_families"],
        report["both_pass"],
        report["rescues"],
        report["regressions"],
        report["unknown_pairs"],
    ) == (4, 1, 1, 1, 1)
    assert report["exact_mcnemar_two_sided_p"] is None
    reuse = True
    with pytest.raises(ValueError, match="reused or mismatched"):
        inspect_policy_batch(tmp_path, batch)


def test_development_batch_distinguishes_independent_empty_observations_from_aliases(
    tmp_path, monkeypatch
):
    from scenesmith.scene_expert import decision_batch

    cases = [
        {
            "id": str(i),
            "family": f"family-{i}",
            "raw_row_sha256": str(i) * 64,
            "exposures": [],
        }
        for i in range(1, 5)
    ]
    cohort = _save_json(
        tmp_path / "cohort.json", {"phase": "development", "cases": cases}
    )
    plan = _save_json(
        tmp_path / "cohort-plan.json",
        {
            "dataset_namespace": "sceneeval500",
            "cases": cases,
            "source_roster": _ref(tmp_path, cohort),
            "cohort_manifest": _ref(tmp_path, cohort),
        },
    )
    monkeypatch.setattr(
        policy_pair,
        "_assigned_cases",
        lambda *args: (
            cohort,
            {
                case["id"]: policy_pair.AssignedCase(
                    int(case["id"]), f"Distinct prompt {case['id']}"
                )
                for case in cases
            },
        ),
    )
    rows = []
    empty = _ref(tmp_path, _save_json(tmp_path / "observation.json", {}))
    _save_json(
        plan,
        {
            **json.loads(plan.read_bytes()),
            "source_authorization": empty,
            "memory_sha256": {},
        },
    )
    monkeypatch.setattr(
        decision_batch,
        "certified_plan_bytes",
        lambda *args: json.dumps(
            {"records": {}, "selection_contract": {"budget": canonical_budget({})}}
        ).encode(),
    )
    for case in cases:
        identifier = case["id"]
        checkpoint = _ref(
            tmp_path,
            _save_json(
                tmp_path / f"checkpoint-{identifier}.json", {"scene": identifier}
            ),
        )
        frozen = {
            key: empty
            for key in (
                "task_spec",
                "observation",
                "relation_context",
                "recall",
                "source_authorization",
            )
        }
        frozen.update(
            source_roster=_ref(tmp_path, cohort),
            cohort_manifest=_ref(tmp_path, cohort),
            memory_sha256={},
            budget={},
            random_seed=42,
            random_draws=4,
            match_tolerance_chars=32,
        )
        original = {
            "schema_version": "sceneexpert.decision_time_inputs.v1",
            "namespace": "sceneeval500",
            "split": "development",
            "case_id": identifier,
            "raw_row_sha256": case["raw_row_sha256"],
            "family": case["family"],
            "stage": "furniture",
            "prompt": f"Distinct prompt {identifier}",
            "checkpoint_sha256": checkpoint["sha256"],
            "run_uid": f"run-{identifier}",
            "decision_id": f"decision-{identifier}",
            "inputs": {
                key: empty["sha256"]
                for key in ("task_spec", "observation", "relation_context", "recall")
            },
        }
        rows.append(
            {
                "case_id": identifier,
                "checkpoint": checkpoint,
                "replay": _ref(
                    tmp_path,
                    _save_json(tmp_path / f"decision-{identifier}.json", frozen),
                ),
                "decision_original": _ref(
                    tmp_path,
                    _save_json(tmp_path / f"native-{identifier}.json", original),
                ),
            }
        )
    monkeypatch.setattr(
        decision_batch,
        "replay_decision",
        lambda root, path, **kwargs: {
            "manifest_sha256": _ref(root, path)["sha256"],
            "arms": {
                arm: {"records": [], "objective": 0, "covered": []}
                for arm in ("priority", "coverage_exact", "coverage_greedy")
            },
            "coverage": {"pool_exceeds_bound": False},
        },
    )
    batch = {
        "schema_version": "sceneexpert.development_decision_batch.v1",
        "cohort_plan": _ref(tmp_path, plan),
        "targets": rows,
    }
    manifest = _save_json(tmp_path / "dev.json", batch)
    report = decision_batch.replay_development_batch(tmp_path, manifest)
    assert (
        len(report["cases"]) == 4
        and not report["comparisons"]["C>B"]["opportunity_gate_met"]
    )
    for field in ("source_authorization", "source_roster", "memory_sha256"):
        originals = [row["replay"] for row in rows]
        for index, row in enumerate(rows):
            control = json.loads((tmp_path / originals[index]["path"]).read_bytes())
            control[field] = {"path": "other", "sha256": "b" * 64}
            row["replay"] = _ref(
                tmp_path, _save_json(tmp_path / f"altered-{index}.json", control)
            )
        with pytest.raises(ValueError, match=field):
            decision_batch.replay_development_batch(
                tmp_path, _save_json(manifest, batch)
            )
        for row, original in zip(rows, originals, strict=True):
            row["replay"] = original
    rows[1]["decision_original"] = rows[0]["decision_original"]
    with pytest.raises(ValueError, match="conflicts with assigned target"):
        decision_batch.replay_development_batch(tmp_path, _save_json(manifest, batch))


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
                    "native_obligation_audit_schema": OBLIGATION_AUDIT_SCHEMA,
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
    del chosen.evidence.details["native_obligation_audit_schema"]
    assert (
        native_pareto_reason(chosen, rejected)
        == "pareto_native_obligation_reaudit_required"
    )


def test_native_obligations_use_actual_execution_and_skip_future_stages():
    pytest.importorskip("pydrake")
    from copy import deepcopy

    from scenesmith.scenebenchmark_critic.intent_contract import (
        apply_contract_execution_states,
    )

    constraint = {
        "constraint_id": "f",
        "stage": "furniture",
        "source": "explicit_prompt",
        "relation": "next_to",
        "subjects": {"category": "chair", "quantifier": "at_least", "count": 1},
        "targets": {"category": "table"},
    }
    report = {
        "stage": "furniture",
        "case_pack": {
            "stage": "furniture",
            "intent_contract": {
                "constraints": [
                    constraint,
                    {**constraint, "constraint_id": "later", "stage": "manipuland"},
                ],
            },
        },
        "results": [
            {
                "check_id": "native-check",
                "scoring_tier": "core",
                "label": "pass",
                "primary_object": "chair-1",
                "related_objects": ["table-1"],
                "evidence": {"intent_constraint": constraint},
            }
        ],
    }
    second_candidate = {
        **deepcopy(report["results"][0]),
        "check_id": "second-check",
        "primary_object": "chair-2",
        "label": "fail",
    }
    report["results"].append(second_candidate)
    apply_contract_execution_states(report["case_pack"], report["results"])
    assert list(obligation_outcomes(report).values()) == [1]
    report["results"][0]["check_id"] = "intent_execution__f"
    assert obligation_outcomes(report) == {}


def test_count_conflict_abstains_before_using_execution_summary():
    constraint = {
        "constraint_id": "count",
        "stage": "furniture",
        "source": "explicit_prompt",
        "relation": "required_count",
        "subjects": {"category": "chair", "quantifier": "exactly", "count": 2},
    }
    report = {
        "stage": "furniture",
        "case_pack": {
            "intent_contract": {
                "constraints": [constraint],
                "execution": [{"constraint_id": "count", "state": "passed"}],
            }
        },
        "results": [
            {
                "check_id": "count-check",
                "scoring_tier": "core",
                "label": "fail",
                "evidence": {"intent_constraint": constraint},
                "diagnostics": {
                    "observed_count": 1,
                    "observed_ids": ["chair-1"],
                    "required_count": 2,
                },
            }
        ],
    }
    assert obligation_audit(report) == ({}, "pareto_native_execution_conflicts")


@pytest.mark.parametrize("module", ["native_placement.py", "placement_checkpoint.py"])
def test_native_modules_must_be_frozen(frozen_pair, tmp_path, module):
    plan_path = frozen_pair[0]
    plan = json.loads(plan_path.read_bytes())
    ref = next(
        row for row in plan["source_files"] if row["path"].endswith("/" + module)
    )
    args = ["--dry-run", "--plan", str(plan_path)]
    plan["source_files"].remove(ref)
    _save_json(plan_path, plan)
    assert policy_pair.main(args) == 2
    plan["source_files"].append(ref)
    _save_json(plan_path, plan)
    assert policy_pair.main(args) == 0
    source = tmp_path / ref["path"]
    original = source.read_bytes()
    source.write_bytes(original + b"\n")
    assert policy_pair.main(args) == 2
    source.write_bytes(original)
    assert policy_pair.main(args) == 0


def test_online_admission_and_strict_replay_agree(frozen_pair, tmp_path):
    from shutil import copyfile

    from scenesmith.scene_expert.bank_admission import load_admitted_records
    from tests.unit.test_placement_execution_evidence import _prepare_execution_replay

    replay, auth, _, _, _, _, inputs, _ = _prepare_execution_replay(tmp_path)
    path = frozen_pair[0]
    plan = json.loads(path.read_bytes())
    bank = tmp_path / plan["memory_dir"]
    for name in replay["memory_sha256"]:
        copyfile(tmp_path / replay["memory_dir"] / name, bank / name)
    plan.update(
        {
            k: replay[k]
            for k in ("memory_sha256", "source_roster", "source_authorization")
        }
    )
    _, assigned = policy_pair._assigned_cases(plan, tmp_path)
    target = dict(
        family=plan["cases"][0]["family"],
        stage="furniture",
        namespace="sceneeval500",
        case_id="370",
        raw_row_sha256=plan["cases"][0]["raw_row_sha256"],
        prompt_sha256=hashlib.sha256(assigned["370"].prompt.encode()).hexdigest(),
    )
    replay.update(
        schema_version="sceneexpert.frozen_decision_replay.v2",
        target=target,
        review_family=target["family"],
    )
    replay_path = tmp_path / "replay.json"

    def bind(key, value):
        ref = _ref(tmp_path, _save_json(tmp_path / (key + ".json"), value))
        replay[key] = plan[key] = ref
        _freeze_contract(tmp_path, plan)
        _save_json(path, plan)
        _save_json(replay_path, replay)

    store = FastMemoryStore(str(bank), read_only=True)
    task = SceneTaskSpec.model_validate(inputs["task_spec"])
    relations = StageRelationContext.model_validate(inputs["relation_context"])
    delegate = _Delegate(MemoryPack.model_validate(inputs["recall"]))
    roster = inputs["source_roster"]
    dry_args = ["--dry-run", "--plan", str(path)]
    for split, credit in [("train", 1), ("val", None), ("train", 1), ("train", 0)]:
        roster["tasks"][0]["split"] = split
        if credit == 0:
            del auth["records"][0]["witnesses"][0]["source_execution_sha256"]
            bind("source_authorization", auth)
        bind("source_roster", roster)
        if credit is None:
            assert policy_pair.main(dry_args) == 2
            with pytest.raises(ValueError, match="TRAIN roster"):
                replay_decision(tmp_path, replay_path, target=target)
            continue
        assert policy_pair.main(dry_args) == 0
        frozen = policy_pair._read_plan(plan, tmp_path)
        _, env, _ = policy_pair._command(
            tmp_path, frozen, "exact", _ref(tmp_path, path)["sha256"]
        )
        receipt = tmp_path / "worker_receipt.json"
        receipt.write_bytes(frozen["bank_admission"])

        def handoff(prompt):
            return load_admitted_records(
                receipt,
                env["SCENEEXPERT_BANK_ADMISSION_SHA256"],
                bank,
                plan["pair_id"],
                prompt,
            )

        with pytest.raises(ValueError, match="assigned pair or prompt"):
            handoff("different prompt")
        online = BudgetedMemoryRetriever(
            delegate,
            store=store,
            policy=MemoryInjectionPolicy(mode="coverage_exact", **replay["budget"]),
            admitted_records=handoff(assigned["370"].prompt),
        )
        audit = online.retrieve(
            task, "furniture", relations, inputs["observation"]
        ).selection_policy["coverage"]
        offline = replay_decision(tmp_path, replay_path, target=target)["arms"][
            "coverage_exact"
        ]
        assert offline["objective"] == audit["objective"] == credit
        assert audit["pool"][0]["layout_covers"] == ["target"]
        assert len(audit["pool"][0]["certificates"]) == credit

    writable = FastMemoryStore(str(bank))
    original_ids = set(delegate.pack.success_case_ids)
    writable.add_success_case(
        SuccessCase(
            case_id="never-recalled",
            room_type="kitchen",
            stage="furniture",
            required_objects=["island"],
            positive_guidance=["Leave clearance around the kitchen island."],
        )
    )
    [unseen] = {case.case_id for case in writable.active_success_cases} - original_ids
    assert unseen not in original_ids
    plan["memory_sha256"] = {
        name: _ref(tmp_path, bank / name)["sha256"] for name in replay["memory_sha256"]
    }
    _freeze_contract(tmp_path, plan)
    _save_json(path, plan)
    assert policy_pair.main(dry_args) == 2
    with pytest.raises(ValueError, match=unseen):
        policy_pair._read_plan(plan, tmp_path)


@pytest.mark.parametrize("pair_id", ["v6_1", "v6.1"])
def test_assigned_run_identifier_roundtrip(frozen_pair, tmp_path, pair_id, monkeypatch):
    import sys
    from scripts import package_sceneexpert_results as packaging

    path = frozen_pair[0]
    plan = json.loads(path.read_bytes())
    plan["pair_id"] = pair_id
    _save_json(path, plan)
    assert policy_pair.main(["--dry-run", "--plan", str(path)]) == 0
    _, cases = policy_pair._assigned_cases(plan, tmp_path)
    run_id = pair_id + "_exact"
    output = tmp_path / "outputs/critic_probe" / run_id
    scene = cases["370"].artifacts(output)["status"].parent
    scene.mkdir(parents=True)
    _final_view_fixture(scene, 1536)
    archive = tmp_path / (run_id + ".tar.gz")
    common = [
        "pack",
        "--project-root",
        str(tmp_path),
        "--plan",
        str(path),
        "--require-final-views",
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        common
        + [
            "--run-id",
            run_id,
            "--collection-root",
            str(output),
            "--output",
            str(archive),
        ],
    )
    assert packaging.main() == 0
    monkeypatch.setattr(sys, "argv", common + ["--verify", str(archive)])
    assert packaging.main() == 0


@pytest.mark.parametrize("key", ["source_authorization", "source_roster"])
def test_launch_refuses_missing_and_changed_eligibility(frozen_pair, tmp_path, key):
    path = frozen_pair[0]
    plan = json.loads(path.read_bytes())
    ref = plan.pop(key)
    _save_json(path, plan)
    args = ["--dry-run", "--plan", str(path)]
    assert policy_pair.main(args) == 2
    plan[key] = ref
    _save_json(path, plan)
    original = tmp_path / ref["path"]
    original.write_bytes(original.read_bytes() + b"\n")
    assert policy_pair.main(args) == 2
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize(
    "native,action,old,status,strict",
    [
        ("table_2", "translate", False, "verified_pass", 1),
        ("table_2", "missing", False, "verified_pass", 0),
        ("table_1", "translate", False, "unverified", 0),
        ("table_1", "translate", True, "unverified", 0),
    ],
)
def test_planner_uses_native_layout_independently_of_execution(
    frozen_pair, tmp_path, monkeypatch, native, action, old, status, strict
):
    from shutil import copyfile
    from scenesmith.scene_expert.memory import placement
    from scenesmith.scene_expert.global_planner import _format_memory_for_prompt
    from tests.unit.test_placement_execution_evidence import _prepare_execution_replay

    # Recreate an immutable v7 bank that retained the conflicting derived pass.
    with monkeypatch.context() as writer:
        if old:
            writer.setattr(placement, "unverified_check", lambda row: row)
        ctl, _, _, _, episode, _, inputs, _ = _prepare_execution_replay(
            tmp_path, action, report_anchor=native, activity_anchor="table_2"
        )
    assert episode.native_checks[0]["status"] == ("verified_pass" if old else status)
    plan = json.loads(frozen_pair[0].read_bytes())
    plan.update(
        {k: ctl[k] for k in ("memory_sha256", "source_authorization", "source_roster")}
    )
    bank = tmp_path / plan["memory_dir"]
    for name in BANK_FILES:
        copyfile(tmp_path / ctl["memory_dir"] / name, bank / name)
    _freeze_contract(tmp_path, plan)
    approved = json.loads(policy_pair._read_plan(plan, tmp_path)["bank_admission"])[
        "records"
    ]
    task = SceneTaskSpec.model_validate(inputs["task_spec"])
    context = StageRelationContext.model_validate(inputs["relation_context"])
    for mode in ("priority", "coverage_greedy", "coverage_exact"):
        retriever = BudgetedMemoryRetriever(
            _Delegate(MemoryPack.model_validate(inputs["recall"])),
            store=FastMemoryStore(str(bank), read_only=True),
            policy=MemoryInjectionPolicy(mode=mode, **ctl["budget"]),
            admitted_records=approved,
        )
        pack = retriever.retrieve(task, "furniture", context, inputs["observation"])
        if mode != "priority":
            audit = pack.selection_policy["coverage"]
            assert audit["objective"] == strict
            assert bool(audit["pool"][0]["layout_covers"]) == (
                status == "verified_pass"
            )
        if mode == "priority" or strict:
            assert len(pack.selections) == 1
        for payload in (
            json.loads(_format_memory_for_prompt(pack)) if pack.selections else []
        ):
            output = payload["placement_experience"]["episodes"][0]
            assert output["native_checks"][0]["status"] == status
            assert output["measurements"] == episode.measurements
            assert ("near:verified_pass" in payload["advice"]) == (
                status == "verified_pass"
            )
            if status == "unverified":
                assert output["native_checks"][0]["check"] == {}
    assert {name: _ref(tmp_path, bank / name)["sha256"] for name in BANK_FILES} == ctl[
        "memory_sha256"
    ]


def test_inspection_requires_actual_arm_bank_even_with_agreeing_launch_metadata(
    run_policy_pair, frozen_pair, tmp_path, capsys
):
    args = run_policy_pair()
    review = _blind_review(tmp_path, frozen_pair[0], {"greedy": False, "exact": True})
    args += ["--blinded-review", str(review)]
    output = tmp_path / "outputs/critic_probe/synthetic_exact"
    receipt = output / "bank_admission.json"
    original = receipt.read_bytes()
    capsys.readouterr()
    assert policy_pair.main(args) == 0
    assert json.loads(capsys.readouterr().out)["reviewed_primary"]["rescues"] == 1
    receipt.rename(output / "held.json")
    assert policy_pair.main(args) == 3
    report = json.loads(capsys.readouterr().out)
    assert not report["outcome_comparison_ready"]
    assert report["bank_admission"]["gaps"] == {"exact": "bank_admission_missing"}
    primary = report["reviewed_primary"]
    assert primary["unknown_pairs"] == 1 and not primary["inference_ready"]
    assert primary["case_outcomes"]["370"]["exact"]["native_complete"] is True
    forged = json.loads(original)
    forged["records"]["success"] = {"another": {"layouts": [], "executions": []}}
    receipt.write_text(json.dumps(forged), encoding="utf8")
    assert policy_pair.main(args) == 2
    assert "differs from launch" in capsys.readouterr().err
    meta = [output / n for n in ("policy_run_receipt.json", "policy_exit.json")]
    saved = [path.read_bytes() for path in meta]
    for path in meta:
        _save_json(
            path,
            {
                **json.loads(path.read_bytes()),
                "bank_admission_sha256": _ref(tmp_path, receipt)["sha256"],
            },
        )
    assert policy_pair.main(args) == 2
    assert "recomputed TRAIN" in capsys.readouterr().err
    for path, data in zip(meta, saved, strict=True):
        path.write_bytes(data)
    receipt.write_bytes(original)
    assert policy_pair.main(args) == 0
    assert json.loads(capsys.readouterr().out)["reviewed_primary"]["inference_ready"]


def test_mixed_archived_episodes_are_filtered_per_check_in_all_planner_arms(
    frozen_pair, tmp_path, monkeypatch
):
    from copy import deepcopy
    from scenesmith.scene_expert.global_planner import _format_memory_for_prompt
    from scenesmith.scene_expert.memory import placement
    from scenesmith.scene_expert.memory.contracts import record_content_hash
    from scenesmith.scene_expert.memory.native_placement import passing_native_checks
    from scenesmith.scene_expert.memory.state import state_hash
    from tests.unit.test_placement_execution_evidence import (
        _prepare_execution_replay,
        _select_anchor,
    )

    ctl, auth, source, entry, good, _, inputs, ref = _prepare_execution_replay(tmp_path)
    historic = deepcopy(entry)
    derived = historic["verify_report"]["hard_check_report"]["constraint_evidence"][0]
    _select_anchor(derived["observations"], "table_2")
    with monkeypatch.context() as writer:
        writer.setattr(placement, "unverified_check", lambda row: row)
        raw = placement.collect_placement_episodes(
            tmp_path / "scene_000",
            "furniture",
            historic,
            native_passes=passing_native_checks(
                json.loads((tmp_path / ref["path"]).read_bytes())
            ),
        )
    bad = next(item for item in raw["episodes"] if item["native_checks"])
    assert (
        bad["anchor"]["object_id"] == "table_2" and bad.get("source_execution") is None
    )
    assert bad["native_checks"][0]["status"] == "verified_pass"
    activity_ref = auth["sources"][0]["memory_activity"]
    activity_path = tmp_path / activity_ref["path"]
    activity = json.loads(activity_path.read_bytes())
    activity["stages"]["furniture"]["placement_episodes"]["episodes"].append(bad)
    auth["sources"][0]["memory_activity"] = _ref(
        tmp_path, _save_json(activity_path, activity)
    )

    bank_path = tmp_path / ctl["memory_dir"]
    (record,) = FastMemoryStore(str(bank_path), read_only=True).success_cases
    experience = record.placement_experience
    experience.episodes.append(PlacementEpisode.model_validate(bad))
    step = experience.method_steps[0]
    step.episode_ids.append(bad["episode_id"])
    step.relation_bindings.append(
        step.relation_bindings[0].model_copy(
            update={
                "episode_id": bad["episode_id"],
                "anchor_id": "table_2",
            }
        )
    )
    (bank_path / "success_cases.jsonl").write_bytes(
        (record.model_dump_json() + "\n").encode()
    )
    binding = auth["records"][0]
    binding["content_hash"] = record_content_hash(record)
    binding["witnesses"].append(
        {
            "episode_id": bad["episode_id"],
            "native_check_sha256": state_hash(bad["native_checks"][0]),
            "source": source,
        }
    )

    plan = json.loads(frozen_pair[0].read_bytes())
    bank = tmp_path / plan["memory_dir"]
    for name in BANK_FILES:
        (bank / name).write_bytes((bank_path / name).read_bytes())
    plan.update(
        source_roster=ctl["source_roster"],
        source_authorization=_ref(
            tmp_path, _save_json(tmp_path / "mixed_auth.json", auth)
        ),
        memory_sha256={
            name: _ref(tmp_path, bank / name)["sha256"] for name in BANK_FILES
        },
    )
    _freeze_contract(tmp_path, plan)
    admitted = json.loads(policy_pair._read_plan(plan, tmp_path)["bank_admission"])[
        "records"
    ]
    for mode in ("priority", "coverage_greedy", "coverage_exact"):
        retriever = BudgetedMemoryRetriever(
            _Delegate(MemoryPack.model_validate(inputs["recall"])),
            store=FastMemoryStore(str(bank), read_only=True),
            policy=MemoryInjectionPolicy(mode=mode, **ctl["budget"]),
            admitted_records=admitted,
        )
        pack = retriever.retrieve(
            SceneTaskSpec.model_validate(inputs["task_spec"]),
            "furniture",
            StageRelationContext.model_validate(inputs["relation_context"]),
            inputs["observation"],
        )
        (payload,) = json.loads(_format_memory_for_prompt(pack))
        assert payload["content_hash"] == binding["content_hash"]
        assert payload["advice"].count("near:verified_pass") == 1
        first, second = payload["placement_experience"]["episodes"]
        assert (first["episode_id"], first["native_checks"][0]["status"]) == (
            good.episode_id,
            "verified_pass",
        )
        assert (second["episode_id"], second["native_checks"][0]["status"]) == (
            bad["episode_id"],
            "unverified",
        )
        assert second["measurements"] == bad["measurements"]
        if mode != "priority":
            assert pack.selection_policy["coverage"]["objective"] == 1


def test_inspect_batch_keeps_missing_arm_admission_in_four_family_denominator(
    frozen_pair, run_policy_pair, tmp_path, capsys
):
    plan_path, _ = frozen_pair
    plan = json.loads(plan_path.read_bytes())
    cohort_path = tmp_path / plan["cohort_manifest"]["path"]
    cohort = json.loads(cohort_path.read_bytes())
    run_policy_pair()
    review = _blind_review(tmp_path, plan_path, {"greedy": False, "exact": True})
    assignments = []
    for member in cohort["cases"]:
        key = member["id"]
        completed = key == "370"
        member_plan = (
            plan_path
            if completed
            else _save_json(
                tmp_path / f"{key}.json",
                {
                    **plan,
                    "pair_id": f"waiting-{key}",
                    "cases": [
                        {k: member[k] for k in ("id", "family", "raw_row_sha256")}
                    ],
                },
            )
        )
        allocations = (
            {
                arm: {
                    k: json.loads((tmp_path / f"allocation_{arm}.json").read_bytes())[k]
                    for k in ("job_uid", "worker_uid")
                }
                for arm in plan["arm_order"]
            }
            if completed
            else {}
        )
        assignments.append(
            {
                "family": member["family"],
                "plan": _ref(tmp_path, member_plan),
                "blinded_review": _ref(tmp_path, review) if completed else None,
                "allocations": allocations,
            }
        )
    batch = _save_json(
        tmp_path / "batch.json",
        {
            "schema_version": "sceneexpert.policy_pair_batch.v1",
            "cohort_manifest": plan["cohort_manifest"],
            "contrast": plan["contrast"],
            "pairs": assignments,
        },
    )
    args = ["--inspect-batch", str(batch)]
    capsys.readouterr()
    assert policy_pair.main(args) == 3
    known = json.loads(capsys.readouterr().out)
    assert (known["assigned_families"], known["rescues"], known["unknown_pairs"]) == (
        4,
        1,
        3,
    )
    receipt = tmp_path / "outputs/critic_probe/synthetic_exact/bank_admission.json"
    original = receipt.read_bytes()
    receipt.rename(receipt.with_suffix(".held"))
    assert policy_pair.main(args) == 3
    missing = json.loads(capsys.readouterr().out)
    assert (
        missing["assigned_families"],
        missing["rescues"],
        missing["unknown_pairs"],
    ) == (4, 0, 4)
    receipt.write_bytes(original + b" ")
    assert policy_pair.main(args) == 2
    capsys.readouterr()
    receipt.write_bytes(original)
    assert policy_pair.main(args) == 3
    assert json.loads(capsys.readouterr().out) == known


@pytest.mark.parametrize("label", ["pass", "fail"])
def test_paired_legacy_geometry_keeps_measurements_without_verdict(tmp_path, label):
    from scenesmith.scene_expert.global_planner import _format_memory_for_prompt
    from scenesmith.scene_expert.memory.contracts import (
        record_content_hash,
        selection_from_record,
    )

    relation = _verified_relation("near", "chair", "table", "distance")
    relation.clearance_m = {"observed": 0.42}
    relation.verification_status = "verified_" + label
    relation.verification_evidence[0].label = label
    relation.claim_hash = relation.current_claim_hash()
    record = SuccessCase(
        case_id="legacy",
        room_type="study",
        stage="furniture",
        positive_guidance=["Allow space to pull back the chair."],
        spatial_relations=[relation],
    )
    assert relation.has_verified_geometry or relation.has_verified_failure
    before = record.model_dump_json()
    row = selection_from_record(record, rank=1, memory_dir=tmp_path, layouts=set())
    (payload,) = json.loads(_format_memory_for_prompt(MemoryPack(selections=[row])))
    assert payload["spatial_relations"][0]["verification_status"] == "unverified"
    assert payload["spatial_relations"][0]["clearance_m"] == {"observed": 0.42}
    assert not payload["verified_spatial_reference"]
    assert "spatial_evidence_not_verified" in row.evidence_warnings
    assert (
        row.content_hash == record_content_hash(record)
        and record.model_dump_json() == before
    )


def test_single_family_cannot_use_another_held_out_family(
    frozen_pair, tmp_path, monkeypatch
):
    from shutil import copyfile
    from tests.unit import test_placement_execution_evidence as fixtures

    path, _ = frozen_pair
    plan = json.loads(path.read_bytes())
    annotation = tmp_path / plan["original_csv"]["path"]
    with annotation.open(encoding="utf8", newline="") as stream:
        raw = next(row for row in csv.DictReader(stream) if row["ID"] == "442")
    member = json.loads((tmp_path / plan["cohort_manifest"]["path"]).read_bytes())[
        "cases"
    ][-1]
    monkeypatch.setattr(fixtures, "PROMPT", raw["Description"])
    replay, auth, source, *_ = fixtures._prepare_execution_replay(tmp_path)
    source.update(
        namespace="sceneeval500",
        family=member["family"],
        raw_row_sha256=member["raw_row_sha256"],
    )
    auth["sources"][0].update(
        source, case_id="442", annotation_csv=plan["original_csv"]
    )
    auth["records"][0]["sources"] = [source]
    for witness in auth["records"][0]["witnesses"]:
        witness["source"] = source
    roster = {
        "task_source": {
            "namespace": "sceneeval500",
            "original_csv": plan["original_csv"],
        },
        "tasks": [
            {
                "dataset_task_id": "442",
                "raw_row_sha256": member["raw_row_sha256"],
                "task_family": member["family"],
                "split": "train",
                "prompt": raw["Description"],
            }
        ],
    }
    plan.update(
        source_roster=_ref(tmp_path, _save_json(tmp_path / "rows.json", roster)),
        source_authorization=_ref(tmp_path, _save_json(tmp_path / "grants.json", auth)),
        memory_sha256=replay["memory_sha256"],
    )
    for name in BANK_FILES:
        copyfile(
            tmp_path / replay["memory_dir"] / name, tmp_path / plan["memory_dir"] / name
        )
    _freeze_contract(tmp_path, plan)
    assert [row["id"] for row in plan["cases"]] == ["370"]
    with pytest.raises(ValueError, match="overlaps another assigned target"):
        policy_pair._read_plan(plan, tmp_path)


def test_worker_observes_plan_budget_or_refuses(frozen_pair, tmp_path, monkeypatch):
    from scenesmith.scene_expert.bank_admission import BUDGET_ENV, load_admitted_records

    plan = json.loads(frozen_pair[0].read_bytes())
    plan["budget"] = {
        "max_total_chars": 512,
        "max_total_records": 2,
        "object_overlap_threshold": 0.45,
        "require_failure_grounding": False,
    }
    with pytest.raises(ValueError, match="selection contract"):
        policy_pair._read_plan(plan, tmp_path)
    _freeze_contract(tmp_path, plan)
    frozen = policy_pair._read_plan(plan, tmp_path)
    monkeypatch.setenv(BUDGET_ENV["max_total_chars"], "128")
    for arm in plan["arm_order"]:
        _, env, output = policy_pair._command(tmp_path, frozen, arm, "a" * 64)
        output.mkdir(parents=True)
        receipt = output / "bank_admission.json"
        receipt.write_bytes(frozen["bank_admission"])
        controls = {k: json.loads(env[name]) for k, name in BUDGET_ENV.items()}
        assert controls == canonical_budget(plan["budget"])
        args = (
            receipt,
            env["SCENEEXPERT_BANK_ADMISSION_SHA256"],
            tmp_path / plan["memory_dir"],
            plan["pair_id"],
            frozen["assigned"]["370"].prompt,
        )
        for cap in (512, 128, 512):
            effective = MemoryInjectionPolicy(
                **(controls | {"max_total_chars": cap}),
                mode=env["SCENEEXPERT_MEMORY_SELECTION_MODE"],
            )
            if cap == 128:
                with pytest.raises(ValueError, match="effective Worker selector"):
                    load_admitted_records(*args, worker_policy=effective, arm=arm)
            else:
                load_admitted_records(*args, worker_policy=effective, arm=arm)
        (observed,) = output.glob("selector_*.json")
        assert json.loads(observed.read_bytes())["budget"] == controls


def test_worker_receipt_loss_and_conflict_preserve_review(
    frozen_pair, run_policy_pair, tmp_path, capsys
):
    args = run_policy_pair()
    review = _blind_review(tmp_path, frozen_pair[0], {"greedy": False, "exact": True})
    args += ["--blinded-review", str(review)]
    (receipt,) = (tmp_path / "outputs/critic_probe/synthetic_exact").glob(
        "selector_*.json"
    )
    original = receipt.read_bytes()
    receipt.unlink()
    capsys.readouterr()
    assert policy_pair.main(args) == 3
    primary = json.loads(capsys.readouterr().out)["reviewed_primary"]
    assert primary["assigned_families"] == primary["unknown_pairs"] == 1
    receipt.write_bytes(original + b" ")
    assert policy_pair.main(args) == 2
    receipt.write_bytes(original)
    assert policy_pair.main(args) == 0
