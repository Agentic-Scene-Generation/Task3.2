"""Read an immutable TRAIN bank and render a transferable group operation."""

from __future__ import annotations

from collections import Counter
import math

from scenesmith.scene_expert.memory.coverage import CoverCandidate, choose_cover
from scenesmith.scene_expert.group_evidence import read_experience


def roles(rule: dict) -> tuple:
    members = rule["subjects"]
    return (
        rule["targets"]["category"],
        members["category"],
        members.get("count"),
        members.get("secondary_category"),
        members.get("secondary_count"),
    )


def describe(row: dict) -> str:
    """Describe the native move relative to the source anchor, without source IDs."""
    rule = row["spec"]["constraint"]
    anchor, member, count, secondary, extra = roles(rule)
    tools = Counter(action["tool"] for action in row["actions"])
    group = f"{count} {member}" + (f" and {extra} {secondary}" if secondary else "")
    operation = ", ".join(f"{n} × {name}" for name, n in sorted(tools.items()))
    gaps = row["before"]["geometry"].get("angular_gaps_deg", [])
    after = row["after"]["geometry"].get("angular_gaps_deg", [])
    changed = sum(
        not math.isclose(value, row["after"]["bearings"].get(k, value), abs_tol=1e-8)
        for k, value in row["before"]["bearings"].items()
    )
    measured = (
        f"The bearings of {changed} members changed and the largest empty sector shrank. "
        if gaps and after and max(after) < max(gaps)
        else ""
    )
    return (
        f"For {group} surrounding one {anchor}, a recorded furniture intervention used {operation}. "
        f"{measured}Inspect the open angular sector relative to the current anchor, redistribute the members "
        "and recheck the full group, collisions and protected constraints after the operation."
    )


def select_hints(root, plan, bank, arm, objects, available_tools) -> dict:
    from scenesmith.scenebenchmark_critic.intent_contract import (
        bound_ids,
        grouped_bound_ids,
    )

    rule = plan["spec"]["constraint"]
    anchors = bound_ids(rule["targets"], objects)
    members = grouped_bound_ids(rule["subjects"], objects)
    audit = dict(
        selected=[], text="", filtered={}, anchor_ids=anchors, member_ids=members
    )
    if arm in {"off", "resample", "collect"} or len(anchors) != 1:
        return dict(audit, reason="no_hint_or_anchor_unbound")
    # A creation slot is an input requirement. Existing ambiguous members cannot bind a move.
    from scenesmith.scenebenchmark_critic.intent_contract import selected_ids

    observed = selected_ids(rule["subjects"], objects)
    if observed and not members:
        return dict(audit, reason="partial_or_ambiguous_binding")
    if len(bank) > 8:
        return dict(audit, reason="pool_overflow", pool_size=len(bank))
    rows, texts, candidates = {}, {}, []
    for rank, entry in enumerate(bank):
        task = entry["task"]
        report = read_experience(root, entry["window"], entry["spec"], task)
        key = report["key"]
        if key in rows:
            raise ValueError("duplicate source experience in frozen recall")
        rows[key] = report
        source_rule = entry["spec"]["constraint"]
        matched = all(
            source_rule[side] == rule[side] for side in ("subjects", "targets")
        )
        if arm == "similarity":
            import re

            def tokens(text):
                return Counter(re.findall(r"[a-z0-9]+", text.lower()))

            source_tokens = tokens(task["prompt"])
            target_tokens = tokens(plan["task"]["prompt"])
            overlap = sum((source_tokens & target_tokens).values())
            size = sum((source_tokens | target_tokens).values())
            if overlap:
                roles_source = roles(source_rule)
                text = f"A prior furniture task requested {roles_source[2]} {roles_source[1]} around one {roles_source[0]}."
                texts[key] = text
                candidates.append(
                    CoverCandidate(
                        ("group", key),
                        len(text),
                        -overlap / size,
                        frozenset({rule["constraint_id"]}),
                        text,
                    )
                )
            continue
        creates = any(
            a["tool"] == "add_furniture_to_scene_tool" for a in report["actions"]
        )
        if (
            report["status"] != "positive"
            or any(a["tool"] not in available_tools for a in report["actions"])
            or not members
            and not creates
            or arm != "unrelated"
            and not matched
            or arm == "unrelated"
            and matched
        ):
            audit["filtered"][key] = "inapplicable"
            continue
        text = describe(report)
        texts[key] = text
        candidates.append(
            CoverCandidate(
                ("group", key),
                len(text),
                rank,
                frozenset({rule["constraint_id"]}),
                text,
            )
        )
    if arm in {"similarity", "unrelated"}:
        fits = [c for c in candidates if c.cost <= plan["budget"]["hint_chars"]]
        chosen = sorted(fits, key=lambda item: (item.rank, item.key))[:1]
        if arm == "unrelated":
            comparator = select_hints(
                root, plan, bank, "verified", objects, available_tools
            )["text"]
            chosen = [
                item
                for item in chosen
                if comparator and len(texts[item.key[1]]) == len(comparator)
            ]
    else:
        chosen, _ = choose_cover(
            candidates,
            {rule["constraint_id"]: 1},
            mode="coverage_exact",
            limits={"group": 1},
            max_records=1,
            max_chars=plan["budget"]["hint_chars"],
        )
    keys = [item.key[1] for item in chosen]
    return dict(
        audit,
        selected=keys,
        text="".join(texts[key] for key in keys),
        reason="selected" if keys else "no_feasible_record",
    )
