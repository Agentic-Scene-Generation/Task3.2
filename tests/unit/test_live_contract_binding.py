"""Exercise the real text -> compiler -> observer boundary. No model requests."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scenesmith.scene_expert.group_census import SOURCE, official_rows
from scenesmith.scene_expert.slow_memory import (
    repair_boundaries as rb,
    repair_index as idx,
)
from scenesmith.scenebenchmark_critic.intent_compiler import (
    IntentCompiler,
    INTENT_COMPILER_SEMANTIC_IR_VERSION,
    _grounding_catalog,
    prompt_catalog,
)
from scenesmith.scenebenchmark_critic.intent_schema import validate_intent_contract
from scenesmith.scenebenchmark_critic.intent_contract import SCHEMA_VERSION


def _spec(prompt, edges):
    sha = hashlib.sha256(prompt.encode()).hexdigest()
    rules = {}
    for subject, relation, target in edges:
        (row,) = validate_intent_contract(
            dict(
                schema_version=SCHEMA_VERSION,
                prompt_sha256=sha,
                constraints=[
                    dict(
                        relation=relation,
                        subjects=dict(category=subject, count=1),
                        targets=dict(category=target, count=1),
                        source="explicit_prompt",
                        evidence_span=prompt.split(". ")[-1],
                    )
                ],
            )
        )["constraints"]
        predicate = {
            k: v
            for k, v in row.items()
            if k
            not in {"constraint_id", "confidence", "evidence_span", "inference_reason"}
        }
        rules[subject] = dict(predicate=predicate)
    return dict(
        schema=rb.SCHEMA,
        protections=["access"],
        template_sha256="0" * 64,
        constraints={s: "opening" if t == "door" else "furniture" for s, _, t in edges},
        semantics=rules,
    )


@pytest.mark.parametrize(
    "case,edges",
    [
        ("434", [("stool", "near", "door")]),
        ("464", [("bench", "near", "door"), ("stool", "next_to", "table")]),
    ],
)
def test_live_contract_binding(case, edges, tmp_path, monkeypatch):
    (row,) = [
        r
        for r in official_rows(Path(__file__).resolve().parents[2] / SOURCE)
        if r["ID"] == case
    ]
    prompt = row["Description"]
    task = dict(
        required_large_objects=list(
            dict.fromkeys(x for s, _, t in edges for x in (s, t) if x != "door")
        )
    )
    catalog, rendered = _grounding_catalog(prompt, task)
    assert list(catalog.values()) == [s + "." for s in prompt.rstrip(".").split(". ")]
    assert rendered == "\n".join(f"- {k}: {json.dumps(s)}" for k, s in catalog.items())
    key = list(catalog)[-1]
    base = _spec(prompt, edges)
    spec = idx.preregister(
        base,
        prompt,
        {s: [s, rel.replace("_", " ") + " the " + t] for s, rel, t in edges},
    )
    rb.check_spec(spec)
    idx.preflight_semantics(spec, prompt)
    assert all(
        rule["grounding"]["source_id"] == key for rule in spec["semantics"].values()
    )
    rows = [
        dict(
            requirement_id=f"other{i}",
            grounding=k,
            kind="unsupported",
            reason="Outside controlled relations",
        )
        for i, k in enumerate(catalog)
        if k != key
    ]
    for s, rel, t in edges:
        rows.append(
            dict(
                requirement_id=s,
                grounding=key,
                kind="relation",
                subject_ref="inventory:" + s,
                target_ref=("anchor:" if t == "door" else "inventory:") + t,
                relation=rel,
            )
        )
    client = Mock()
    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(OpenAI=Mock(return_value=client))
    )
    compiler = IntentCompiler(model="control", api_key="unused")
    ir = json.dumps(
        dict(
            schema_version=INTENT_COMPILER_SEMANTIC_IR_VERSION,
            requirements=[{"target_ref": None, **r} for r in rows],
        )
    )
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=ir), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=64, completion_tokens=32, total_tokens=96),
    )
    contract = compiler.compile(prompt, task_spec=task)
    client.chat.completions.create.assert_called_once()
    bindings = idx.bind(spec, contract)
    assert len(set(bindings.values())) == len(edges) and all(bindings.values()), (
        contract,
        bindings,
    )
    monkeypatch.setenv("SCENEEXPERT_NATURAL_VISIT_ROOT", str(tmp_path))
    launch = dict(
        assignment_id="test",
        attempt_id="a",
        plan_sha256="1" * 64,
        job_uid="j",
        worker_uid="w",
        target=dict(case_id=case),
        repair_observation=spec,
    )
    (tmp_path / "policy_run_receipt.json").write_text(json.dumps(launch))
    rb.seal_contract(prompt, contract)
    rb.seal_contract(prompt, dict(contract, constraints=[]))
    sealed = json.loads(
        (tmp_path / "repair_boundaries" / case / "semantics.json").read_bytes()
    )
    assert sealed["bindings"] == bindings and sealed["contract_sha256"] == idx._digest(
        contract
    )
    alias = edges[0][0]
    (c,) = [x for x in contract["constraints"] if x["constraint_id"] == bindings[alias]]
    for bad in (
        [],
        [c, dict(c, constraint_id="other")],
        [dict(c, source="task_spec")],
        [dict(c, subjects=c["targets"], targets=c["subjects"])],
        [dict(c, evidence_span=catalog["prompt:0"])],
        [dict(c, strength="soft")],
        [dict(c, relation="next_to")],
    ):
        assert idx.bind(spec, dict(contract, constraints=bad))[alias] is None
    assert idx.bind(spec, dict(contract, prompt_sha256="0" * 64))[alias] is None
    if case == "434":
        old = deepcopy(spec)
        old["semantics"][alias]["spans"] = [
            "a folding red stool stands near the door",
            "stool stands near the door",
        ]
        assert idx.bind(old, contract)[alias] is None
        with pytest.raises(ValueError):
            idx.preflight_semantics(old, prompt)
        del old["semantics"][alias]["grounding"]
        with pytest.raises(ValueError):
            idx.preflight_semantics(old, prompt)


def test_source_ambiguity_and_normalization():
    base = _spec("A stool near the door.", [("stool", "near", "door")])
    for text in (
        "A stool. A door.",
        "stool near door. stool near door.",
        "stool stool near door.",
        "no items",
    ):
        with pytest.raises(ValueError):
            idx.preregister(base, text, {"stool": ["stool", "door"]})
    raw = "A  stool\nnear the door.  More."
    spec = idx.preregister(base, raw, {"stool": ["stool", "door"]})
    idx.preflight_semantics(spec, raw)
    assert prompt_catalog(raw)[0] == {
        "prompt:0": "A stool near the door.",
        "prompt:1": "More.",
    }
    with pytest.raises(ValueError):
        idx.preflight_semantics(spec, " ".join(raw.split()))
    spec["semantics"]["stool"]["grounding"]["source_id"] = "prompt:1"
    with pytest.raises(ValueError):
        idx.preflight_semantics(spec, raw)
