"""A detached, provenance-labelled view of a native report. Never mutates old scores."""

from scenesmith.scene_expert.slow_memory.paired import digest

VERSION = "sceneexpert.research_obligations.v11"
SUPPORT = "asset_explicit_target_relation"


def research_view(report: dict, *, obligations=()) -> dict:
    """Keep each observed label, distinguishing task evidence from catalog suggestions.

    Optional preregistered obligations bind verbatim spans and exact object IDs to
    the original task. Missing stage coverage or a missing witness remains visible.
    """
    from scenesmith.scenebenchmark_critic.intent_contract import (
        build_intent_contract,
        bound_ids,
    )

    case = report["case_pack"]
    prompt = case.get("original_task_instruction") or ""
    geometry = case.get("scene_geometry", {}).get("objects", [])
    stage = report.get("stage") or case.get("stage")
    parsed = build_intent_contract(prompt)["constraints"] if prompt else []
    checks = {c["check_id"]: c for c in case["checks"]}
    if len(checks) != len(case["checks"]):
        raise ValueError("duplicate check identity")
    records = []
    for r in report["results"]:
        if r.get("scoring_tier") != "core":
            continue
        key = r["check_id"]
        check = checks.get(key, r)
        ev = r.get("evidence") or check.get("evidence") or {}
        intent = ev.get("intent_constraint") or {}
        span = intent.get("evidence_span")
        source = check.get("check_source") or r.get("check_source")
        subject = check.get("subject_id") or r.get("primary_object")
        targets = sorted(check.get("target_ids") or r.get("related_objects") or [])
        relation = check.get("relation_type") or r.get("relation_type")
        rule = None
        if source == SUPPORT and relation == "object_on_support":
            hits = [
                x
                for x in parsed
                if x["relation"] == "on_top_of"
                and x.get("source") == "explicit_prompt"
                and x.get("evidence_span")
                and x["evidence_span"] in prompt
                and x["stage"] == stage
                and subject in bound_ids(x["subjects"], geometry)
                and targets
                and set(targets) == set(bound_ids(x["targets"], geometry))
            ]
            span = hits[0]["evidence_span"] if hits else None
            kind = "prompt" if hits else "catalog_suggestion"
        elif span and span in prompt and intent.get("source") == "explicit_prompt":
            kind = "prompt"
        elif r.get("metric") in {
            "physics_collision",
            "spatial_accessibility",
            "interaction_clearance",
        }:
            kind, rule = (
                "native_use_or_physics",
                r.get("evaluation_source") or r["metric"],
            )
        else:
            kind = "historical_core"
        records.append(
            dict(
                check_id=key,
                source=kind,
                producer=source,
                subject=subject,
                targets=targets,
                relation=relation,
                stage=stage,
                span=span if kind == "prompt" else None,
                rule_id=rule,
                observer=r.get("evaluation_source") or r.get("metric"),
                observer_version=report.get("schema_version"),
                legacy=r["label"],
                label=r["label"] if kind != "catalog_suggestion" else "diagnostic",
            )
        )
    seen = {r["check_id"] for r in records}
    if len(seen) != len(records):
        raise ValueError("duplicate core outcome")
    for key, check in checks.items():
        if check.get("scoring_tier") == "core" and key not in seen:
            records.append(
                dict(
                    check_id=key,
                    source="missing_measurement",
                    legacy=None,
                    label="unknown",
                )
            )
    if (
        digest(prompt)
        == "9049ef3c2d1037390f198c35c008c5aaf1f41017a50f5f23601c65ce4cb3ca6a"
    ):
        # A generic proximity result supplies neither a left/right reference
        # frame nor a measurement of load bearing. Expose the missing observers.
        clauses = [
            (
                "plant_left_of_screen",
                "left_of",
                "plant",
                "screen",
                "furniture",
                "A bamboo screen stands behind the table, and to its left a tall potted plant provides greenery.",
            ),
            (
                "plant_actual_support",
                "stable_support",
                "plant",
                None,
                "furniture",
                None,
            ),
            (
                "bowl_on_table",
                "object_on_support",
                "bowl",
                "table",
                "manipuland",
                "On the table, a bronze singing bowl is flanked by two white candles.",
            ),
            (
                "two_candles_on_table",
                "object_on_support",
                "candle",
                "table",
                "manipuland",
                "On the table, a bronze singing bowl is flanked by two white candles.",
            ),
        ]
        for key, relation, subj, obj, required_stage, quote in clauses:
            subjects = [v["id"] for v in geometry if v.get("category") == subj]
            targets = (
                [v["id"] for v in geometry if v.get("category") == obj] if obj else []
            )
            records.append(
                dict(
                    check_id=key,
                    relation=relation,
                    subject_ids=subjects,
                    targets=targets,
                    expected_count=2 if key == "two_candles_on_table" else 1,
                    stage=required_stage,
                    source="prompt" if quote else "native_use_or_physics",
                    span=quote,
                    rule_id=None if quote else "stable_load_bearing",
                    observer=None,
                    observer_version=None,
                    legacy=None,
                    label="deferred_stage" if required_stage != stage else "unknown",
                )
            )
    for item in obligations:
        if (
            item["prompt_sha256"] != digest(prompt)
            or not item["span"]
            or item["span"] not in prompt
        ):
            raise ValueError("obligation differs from frozen prompt")
        matched = [
            r
            for r in records
            if r["check_id"] == item.get("check_id")
            and r.get("subject") == item["subject"]
            and r["targets"] == sorted(item["targets"])
            and r["relation"] == item["relation"]
            and r["stage"] == item["stage"]
        ]
        if len(matched) == 1:
            matched[0].update(
                source="prompt", span=item["span"], label=matched[0]["legacy"]
            )
        else:
            records.append(
                dict(
                    **item,
                    label="deferred_stage" if item["stage"] != stage else "unknown",
                    source="prompt",
                    legacy=None,
                    observer_version=VERSION,
                )
            )
    return dict(
        schema_version=VERSION,
        original_report_sha256=digest(report),
        original_summary=report.get("summary"),
        rows=records,
        unknown=[r["check_id"] for r in records if r["label"] == "unknown"],
        catalog_only=[
            r["check_id"] for r in records if r["source"] == "catalog_suggestion"
        ],
        measured_failures=[r["check_id"] for r in records if r["label"] == "fail"],
    )


def preference_blocker(report):
    """Require an independent task binding before spending a catalog support label."""
    if not any(
        c.get("check_source") == SUPPORT
        and c.get("relation_type") == "object_on_support"
        and c.get("scoring_tier", "core") == "core"
        for c in report.get("case_pack", {}).get("checks", [])
    ):
        return ""
    view = research_view(report)
    if view["catalog_only"]:
        return "unbound_catalog_support"
    if view["unknown"]:
        return "unmeasured_core_obligation"
    return ""


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    views = []
    for path in args.reports:
        original = json.loads(path.read_bytes())
        views.append(
            {
                "report": str(path),
                "view": research_view(original),
                "preference_blocker": preference_blocker(original),
            }
        )
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(views, output, sort_keys=True, ensure_ascii=False)
