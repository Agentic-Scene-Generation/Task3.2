"""Read an immutable TRAIN bank and render a transferable group operation."""

from __future__ import annotations

from collections import Counter

from scenesmith.scene_expert.memory.coverage import CoverCandidate, choose_cover
from scenesmith.scene_expert.group_geometry import use_policy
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
    before, after = row["before"], row["after"]
    instructions = []
    if before["geometry"]["label"] == "fail" and after["geometry"]["label"] == "pass":
        instructions.append(
            "Close the largest empty angular sector around the bound anchor."
        )
    if before["use_distance"] == "fail" and after["use_distance"] == "pass":
        instructions.append(
            "Move distant members radially closer until the measured box gaps meet the use limit."
        )
    return (
        f"For {group} surrounding one {anchor}, the verified window used {operation}. "
        + " ".join(instructions)
        + " Recheck all members, collisions and protected constraints."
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
    if arm in {"generic", "erased"}:
        # Same eligibility and cost ceiling. Only the erased arm binds the selected record.
        verified = select_hints(root, plan, bank, "verified", objects, available_tools)
        if not verified["selected"]:
            return verified
        instruction = (
            (
                "Inspect the spacing and angular coverage of the entire group. "
                "Check collisions and preserve protected constraints."
            )
            if arm == "generic"
            else (
                "A prior intervention was retrieved. Recheck the full group and protected constraints."
            )
        )
        if len(instruction) > plan["budget"]["hint_chars"]:
            return dict(audit, reason="control_exceeds_budget")
        return dict(
            verified,
            text=instruction,
            selected=verified["selected"] if arm == "erased" else [],
            reason=arm,
        )
    rows, texts, candidates = {}, {}, []
    for entry in bank:
        task = entry["task"]
        report = read_experience(
            root, entry["window"], entry["spec"], task, criteria=entry.get("criteria")
        )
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
            or arm != "unrelated"
            and report["policy"] != use_policy(plan["spec"])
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
                0,
                frozenset({rule["constraint_id"]}),
                text,
            )
        )
    candidates.sort(key=lambda item: (item.rank, item.key))
    audit["eligible_count"] = len(candidates)
    candidates = candidates[:8]
    audit["pool_keys"] = [c.key[1] for c in candidates]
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
