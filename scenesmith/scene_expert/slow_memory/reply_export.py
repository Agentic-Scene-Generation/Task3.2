"""Offline supervision ledger for approved replies. Never imports a trainer or writes a bank."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

SCHEMA = "sceneexpert.reviewed_replies.v1"


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def balanced_weights(rows: list[dict]) -> list[float]:
    """Weight complete responses, then parents, then families equally."""
    _require(bool(rows), "no approved replies")
    owners = {}
    counts = Counter()
    for row in rows:
        family, parent = row["family"], row["parent_sha256"]
        _require(
            family and parent and owners.setdefault(parent, family) == family,
            "ambiguous parent owner",
        )
        counts[family, parent] += 1
    parents = Counter(owners.values())
    return [
        1 / (len(parents) * parents[f] * counts[f, p])
        for f, p in ((r["family"], r["parent_sha256"]) for r in rows)
    ]


def _collect(root: Path, ref: dict, excluded: dict) -> dict:
    from scenesmith.scene_expert.replay_provenance import inside
    from .repair_edits import _digest
    from .repair_event import read_event
    from .reviewed_reply import approved_reply

    reply = approved_reply(root, ref, "slow")
    a, o = reply.action, reply.origin
    _require(
        o.family not in excluded["families"]
        and o.parent_sha256 not in excluded["geometry"]
        and o.raw_row_sha256 not in excluded["rows"]
        and o.prompt_sha256 not in excluded["prompts"],
        "reserved lineage",
    )
    # read_event uses reviewed_calls -> read_call with the original Worker order.
    event = read_event(inside(root, reply.run), o.terminal_sha256, a.decision_id)
    (call,) = [c for c in event["calls"] if c["request_id"] == a.request_id]
    _require(
        a.request_sha256 == call["request_sha256"]
        and a.response_sha256 == call["response_sha256"]
        and _digest([call["prompt"], call["chat_template_kwargs"]]) == a.prefix_sha256
        and _digest(call["tools"]) == a.tools_sha256
        and _digest(call["images"]) == a.images_sha256,
        "wire drift after review",
    )
    fields = ("prompt", "tools", "chat_template_kwargs", "assistant", "images")
    return dict(
        family=o.family,
        parent_sha256=o.parent_sha256,
        assignment_id=o.assignment_id,
        request_id=a.request_id,
        event_id=reply.event_id,
        review_key=reply.idempotency_key,
        grant=ref,
        behavior=(o.base_sha256, o.processor_sha256, o.policy_sha256, o.bank_sha256),
        call={k: call[k] for k in fields},
    )


def export_reviewed_replies(root: Path, manifest_ref: dict) -> dict:
    """Rebuild a single frozen TRAIN export, reporting every rejection and zero coverage."""
    from scenesmith.scene_expert.replay_provenance import bound_json
    from .repair_edits import _digest

    root = root.resolve()
    plan = bound_json(root, manifest_ref, "reply export scope")
    _require(
        plan["schema"] == "sceneexpert.reply_export_scope.v1"
        and plan["reviewer"].strip()
        and plan["purpose"] == "slow"
        and plan["approved"] is True,
        "missing review scope",
    )
    excluded = bound_json(root, plan["reserved"], "reserved families and shells")
    _require(
        all(
            isinstance(excluded[k], list)
            for k in ("families", "geometry", "rows", "prompts")
        ),
        "incomplete holdout exclusion",
    )
    rows = []
    outcomes = []
    seen = set()
    events = set()
    parents = {}
    stack = tuple(
        plan[k]
        for k in ("base_sha256", "processor_sha256", "policy_sha256", "bank_sha256")
    )
    for i, ref in enumerate(plan["uses"]):
        try:
            row = _collect(root, ref, excluded)
            _require(row.pop("behavior") == stack, "mixed behavior policies")
            content = _digest(row["call"])
            _require(
                content not in seen and row["event_id"] not in events,
                "duplicate reply or superseded review",
            )
            owner = (row["family"], row["assignment_id"])
            _require(
                parents.setdefault(row["parent_sha256"], owner) == owner,
                "duplicate generated parent",
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OSError,
            RuntimeError,
        ) as exc:
            outcomes.append(
                dict(
                    index=i,
                    accepted=False,
                    reason=(
                        str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                    ),
                )
            )
            continue
        seen.add(content)
        events.add(row["event_id"])
        rows.append(row)
        outcomes.append(dict(index=i, accepted=True, review_key=row["review_key"]))
    return dict(
        schema=SCHEMA,
        scope=manifest_ref,
        behavior_condition="base",
        base_sha256=stack[0],
        processor_sha256=stack[1],
        policy_sha256=stack[2],
        bank_sha256=stack[3],
        outcomes=outcomes,
        replies=rows,
        parents=len(parents),
        families=len({r["family"] for r in rows}),
        training_authorized=False,
    )
