"""Read-only arm views and reviewed, append-only relation memory. No student export."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from scenesmith.scene_expert.memory.schemas import PlacementExperience, SuccessCase
from scenesmith.scene_expert.schemas import MemoryPack, RetrievedMemorySelection
from .audit import corroborated
from .oriented import VERSION, assess, bind, endpoints
from .responses_wire import digest, parse, require

EMPTY = digest({"schema": VERSION, "records": []})
PROGRAM = "Observe the anchor front. Plan for clearance and lateral alignment. Recheck nearby objects, support, access and doors. If the front is unclear, observe again or abstain."
EXTEND = "Correct the lateral offset toward the anchor centerline while increasing front clearance in the same move."
REDUCE = "Move toward the anchor centerline while reducing forward reach and rechecking front clearance."
FIELDS = (
    "state",
    "geometry",
    "assets",
    "tools",
    "visible_history",
    "images",
    "rng",
    "budget",
    "config",
    "revisions",
)
GUIDE = "Use only visible geometry. Recompute distances for current sizes. Preserve support, other relations, boundaries, collisions and access. Observe or abstain if uncertain."


def procedure(event: dict, reading: dict) -> str:
    """Only fixed vocabulary derived from a reviewed action can leave the audit view."""
    if reading["credit"] == "first_placement":
        # Source-specific ordering must have been observed, including another binding.
        order = event.get("observed_order", [])
        if order not in (
            ["anchor", "subject", "dependent"],
            ["anchor", "peer", "subject"],
        ):
            return ""
        return (
            "Place the subject after its anchor and before adding its supported items."
            if order[-1] == "dependent"
            else "Observe both the anchor and its constrained neighbor before placing the subject."
        )
    if reading["credit"] != "net_repair":
        return ""
    x, y = reading["previous"]
    u, v = reading["offset"]
    if abs(v) < abs(y) and u > x:
        return EXTEND
    if abs(v) < abs(y) and u < x:
        return REDUCE
    return ""


def _record(event: dict, reading: dict, step: str, review: str) -> SuccessCase:
    refs = [
        digest(event),
        review,
        reading["execution"],
        reading["proposal"],
        *reading["checks"],
    ]
    return SuccessCase(
        case_id=digest(refs),
        source="deterministic",
        promotion_scope="relation",
        source_scene_passed=event["scene_passed"],
        source_task_id=event["task"],
        source_run_id=event["run"],
        prompt_fingerprint=event["spec"]["prompt_sha256"],
        room_type="indoor",
        stage="furniture",
        evidence_refs=refs,
        task_signature=["in_front_of"],
        spatial_relations=[reading["relation"]],
        placement_experience=PlacementExperience(
            procedure=[step],
            applicability=[event["condition"]],
            method_steps=[
                dict(
                    instruction=step,
                    episode_ids=[event["event_id"]],
                    evidence_kinds=["source_observation"],
                )
            ],
        ),
    )


def _verify(record: dict) -> SuccessCase:
    case = SuccessCase.model_validate(record)
    require(
        case.promotion_scope == "relation"
        and len(case.spatial_relations) == 1
        and case.spatial_relations[0].has_verified_geometry
        and case.case_id == digest(case.evidence_refs),
        "unverified claim",
    )
    return case


def load(root: Path, version: str | None = None) -> tuple[str, list]:
    """Walk immutable parent links. A requested ancestor stays pinned during reads."""
    current = EMPTY
    rows = []
    while current != version and (root / current).exists():
        path = root / current
        require(
            not path.is_symlink() and not (path / "record.json").is_symlink(),
            "bank link",
        )
        entry = parse((path / "record.json").read_bytes())
        require(
            entry["parent"] == current and entry["purpose"] == "fast_only",
            "bank lineage",
        )
        _verify(entry["record"])
        current = digest(entry)
        require((path / "complete").read_text() == current, "bank tamper")
        rows.append(entry)
    require(version is None or current == version, "missing version")
    return current, rows


def publish_directory(stage: Path, target: Path) -> None:
    """Publish one non-empty sibling atomically. Never retry over a competing slot."""
    require(
        stage.parent.samefile(target.parent) and not stage.is_symlink(), "bad stage"
    )
    for delay in (0.025, 0.05, 0.1, 0.2, 0.4, 0):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        try:
            stage.rename(target)
            return
        except PermissionError as exc:
            # Windows can temporarily hold a new manifest open for indexing.
            # Only retry the local rename. Never repeat an RPC or a tool.
            if not delay or getattr(exc, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)


def publish(
    root: Path, parent: str, event: dict, review: dict, *, approved_review_sha: str
) -> tuple[str, str]:
    """Caller provides the independent PI pin. Never called from a generating arm."""
    require(
        event["split"] == "TRAIN"
        and event["arm"] == ("X" if parent == EMPTY else "M")
        and event["frozen_bank"] == parent
        and event["purpose"] == "fast_only",
        "ineligible arm",
    )
    require(
        digest(review) == approved_review_sha
        and review["event_sha"] == digest(event)
        and review["scope"] == "fast_only"
        and review["parent"] == parent,
        "review pin",
    )
    readers = review["readings"]
    require(
        len(readers) >= 2
        and len(
            {r["reviewer"].strip().casefold() for r in readers if r["reviewer"].strip()}
        )
        == len(readers)
        and all(r["blind"] is True and r["states"] == event["review"] for r in readers),
        "blind mismatch",
    )
    reading = assess(event)
    step = procedure(event, reading)
    current, rows = load(root)
    if (
        not step
        or reading["credit"] != "net_repair"
        or not corroborated(event, review)
        or review["novel_over_program"] is not True
        or review["evidence_confirmed"] is not True
    ):
        return "NOOP", current
    require(
        review["step_sha"] == digest(step) and review["credit"] == reading["credit"],
        "unreviewed procedure",
    )
    require(event["condition"] == "misaligned_front", "unknown precondition")
    record = _record(event, reading, step, approved_review_sha)
    row = record.model_dump(mode="json")
    _verify(row)
    key = digest(
        [parent, event["event_id"], record.spatial_relations[0].claim_hash, "fast_only"]
    )
    for existing in rows:
        if existing["event"] == event["event_id"]:
            require(
                existing["key"] == key and existing["record"] == row, "reused event"
            )
            return "NOOP", current
        if existing["record"]["placement_experience"]["procedure"] == [step]:
            return "NOOP", current
    require(current == parent, "stale parent")
    entry = dict(
        parent=parent,
        purpose="fast_only",
        key=key,
        event=event["event_id"],
        family=event["family"],
        geometry=event["geometry"],
        record=row,
    )
    version = digest(entry)
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=root))
    for name, text in (
        ("record.json", json.dumps(entry, allow_nan=False)),
        ("complete", version),
    ):
        with (tmp / name).open("x", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
    require(
        digest(parse((tmp / "record.json").read_bytes())) == version, "write mismatch"
    )
    # One non-empty directory per predecessor. rename cannot replace an occupied slot.
    try:
        publish_directory(tmp, root / parent)
    except OSError:
        require(load(root, version)[0] == version, "concurrent publication")
        return "NOOP", version
    return "published", load(root, version)[0]


def branch_points(points: dict) -> str:
    """All three roots must be cold at the earliest memory consumer."""
    require(set(points) == set("HPM"), "incomplete branches")
    dirs = set()
    sessions = set()
    views = set()
    for arm, point in points.items():
        require(
            point["consumer"] in ("before_global_planner", "before_designer_repair")
            and point["consumer"] == points["H"]["consumer"]
            and point["exposures"] == []
            and point["arm"] == arm,
            "contaminated prefix",
        )
        dirs.add(str(Path(point["directory"]).resolve()))
        sessions.add(point["session"])
        require(all(point.get(k) is not None for k in FIELDS), "incomplete prefix")
        pending = []
        called = set()
        for item in point["visible_history"]:
            if item.get("type") == "function_call":
                cid = item["call_id"]
                require(cid and cid not in called, "duplicate tool")
                called.add(cid)
                pending.append(cid)
            elif item.get("type") == "function_call_output":
                require(
                    pending and item["call_id"] == pending.pop(0), "wrong tool group"
                )
            else:
                require(not pending, "broken tool group")
        require(not pending, "unanswered tool")
        from .joint import ordered_digest

        views.add(ordered_digest({k: point[k] for k in FIELDS}))
    require(
        len(views) == 1 and len(dirs) == len(sessions) == 3,
        "nonidentical or shared arms",
    )
    return views.pop()


def design(
    condition: str,
    order: str,
    slot_bytes: int,
    control: str = "generic",
    binding: str = "",
) -> dict:
    """Pin this common intervention policy before allocating independent branches."""
    require(
        condition in ("misaligned_front", "peer_visible", "support_pending")
        and (
            condition != "misaligned_front"
            or (isinstance(binding, str) and binding.strip())
        )
        and sorted(order) == sorted("HPM")
        and type(slot_bytes) is int
        and slot_bytes >= len((binding + PROGRAM).encode())
        and (
            control == "generic"
            or (
                control == "geometry"
                and condition == "misaligned_front"
                and slot_bytes
                >= max(
                    len((binding + m + " " + GUIDE).encode()) for m in (EXTEND, REDUCE)
                )
            )
        ),
        "invalid allocation",
    )
    return dict(
        condition=condition,
        order=order,
        slot_bytes=slot_bytes,
        control=control,
        binding=binding,
        longest=max(
            len((binding + m + " " + GUIDE).encode()) for m in (EXTEND, REDUCE)
        ),
        program=digest([PROGRAM, EXTEND, REDUCE, GUIDE]),
        schema=VERSION,
        trigger="first_public_observation",
    )


def trigger(plan: dict, pin: str, points: dict, observations: list) -> dict:
    """Use the first eligible public observation only, without access to outcomes."""
    require(
        digest(plan) == pin
        and plan
        == design(
            plan["condition"],
            plan["order"],
            plan["slot_bytes"],
            plan["control"],
            plan["binding"],
        ),
        "changed allocation",
    )
    prefix = branch_points(points)
    condition = plan["condition"]
    public = points["H"]["visible_history"]
    require(
        points["H"]["consumer"]
        == (
            "before_designer_repair"
            if condition == "misaligned_front"
            else "before_global_planner"
        ),
        "wrong trigger site",
    )

    def eligible(row: dict) -> bool:
        if row.get("anchor_front_visible") is not True:
            return False
        if condition == "misaligned_front":
            return (
                row.get("subject_visible") is True
                and row.get("misaligned_front") is True
                and row.get("repaired") is False
            )
        return row.get("subject_visible") is False and row.get(condition) is True

    # Observations are a frozen projection of the shared public history, never critic labels.
    require(
        observations
        == [r["public_observation"] for r in public if "public_observation" in r],
        "unbound observations",
    )
    first = next((i for i, row in enumerate(observations) if eligible(row)), None)
    reached = (
        first is not None
        and first == len(observations) - 1
        and public[-1].get("public_observation") == observations[first]
    )
    return dict(
        prefix=prefix,
        plan=pin,
        first=first,
        reached=reached,
        conditions=[condition] if reached else [],
    )


def geometry_program(observation: dict) -> str:
    """Compare public signed offsets to the receiver's public clearance interval."""
    from math import isfinite

    gap, lateral, lower, upper = (
        observation.get(k)
        for k in ("front_gap", "lateral_offset", "min_gap", "max_gap")
    )
    if (
        not all(
            type(v) in (int, float) and isfinite(v)
            for v in (gap, lateral, lower, upper)
        )
        or not 0 <= lower <= upper
        or lateral == 0
    ):
        return PROGRAM
    if gap < lower:
        return EXTEND + " " + GUIDE
    if gap > upper:
        return REDUCE + " " + GUIDE
    return PROGRAM


def select(
    root: Path, version: str, arm: str, receiver: dict, *, binding: str = ""
) -> tuple[str, list]:
    """Do not copy source prose, coordinates, observation IDs or diagnostics into prompts."""
    require(arm in ("X", "H", "P", "M"), "unknown arm")
    if arm == "X":
        require(version == EMPTY, "warm source")
        return "", []
    require(
        version != EMPTY and receiver["split"] == "TRAIN", "missing reviewed source"
    )
    _, rows = load(root, version)
    rejected = []
    require(
        all(
            not {
                row["family"],
                row["geometry"],
                row["record"]["source_task_id"],
            }.intersection(
                {
                    receiver["family"],
                    receiver["geometry"],
                    receiver["task"],
                    *receiver.get("excluded", []),
                }
            )
            for row in rows
        ),
        "source overlap",
    )
    plan = receiver["plan"]
    observed = trigger(
        plan, receiver["plan_pin"], receiver["points"], receiver["observations"]
    )
    if not observed["reached"]:
        return "", [["trigger", "not reached"]]
    control = (
        geometry_program(receiver["observations"][-1])
        if plan["control"] == "geometry"
        else PROGRAM
    )
    if arm != "M":
        return (control if arm == "P" else ""), []
    for row in reversed(rows):
        case = _verify(row["record"])
        if case.placement_experience.applicability[0] not in observed["conditions"]:
            rejected.append([row["key"], "condition not met"])
            continue
        text = case.placement_experience.procedure[0] + " " + GUIDE
        if plan["condition"] == "misaligned_front" and text != geometry_program(
            receiver["observations"][-1]
        ):
            rejected.append([row["key"], "unsupported by visible geometry"])
            continue
        if len((binding + text).encode()) <= plan["slot_bytes"]:
            return text, rejected
        rejected.append([row["key"], "slot budget"])
    return control, rejected


def repair_fork(root: Path, version: str, receiver: dict) -> dict:
    """Prepare only the first public repair. No publication, planner slot or network."""
    from copy import deepcopy
    import json
    from .joint import ordered_digest

    plan = receiver["plan"]
    require(
        plan["condition"] == "misaligned_front"
        and receiver["task"] == "467"
        and receiver["split"] == "TRAIN"
        and version == receiver["parent"] != EMPTY,
        "wrong receiver",
    )
    from .run import CSV, SOURCES
    from .oriented import source

    require(
        receiver["spec"] == source(CSV, "467", *SOURCES["467"])[0], "receiver mismatch"
    )
    bind(receiver["spec"], receiver["prompt"], receiver["contract"])
    _, sources = load(root, version)
    require(
        len(sources) == 1
        and sources[0]["record"]["source_task_id"] == "461"
        and sources[0]["record"]["prompt_fingerprint"]
        == source(CSV, "461", *SOURCES["461"])[0]["prompt_sha256"],
        "source mismatch",
    )
    subject, anchor = endpoints(receiver["spec"])
    binding = f"Subject {subject}, anchor {anchor}. "
    require(binding == plan["binding"], "unbound control")
    trigger_info = trigger(
        plan, receiver["plan_pin"], receiver["points"], receiver["observations"]
    )
    point = receiver["points"]["H"]
    history = deepcopy(point["visible_history"])
    images = []
    for item in history:
        content = item.get("content", [])
        if not isinstance(content, list):
            content = [{"type": "input_text", "text": content}]
        images.extend(ordered_digest(v) for v in content if v["type"] == "input_image")
        if "public_observation" in item:
            obs = item.pop("public_observation")
            require(
                item.get("role") == "user"
                and any(
                    v["type"] == "input_text"
                    and v["text"] == json.dumps(obs, sort_keys=True, allow_nan=False)
                    for v in content
                ),
                "observation not visible",
            )
    require(images == point["images"], "image order mismatch")
    arms = {}
    if trigger_info["reached"]:
        for arm in plan["order"]:
            slot, rejected = select(root, version, arm, receiver, binding=binding)
            require(
                not slot
                or slot in (PROGRAM, EXTEND + " " + GUIDE, REDUCE + " " + GUIDE),
                "unknown repair",
            )
            if slot:
                slot = binding + slot
                require(
                    len(slot.encode()) <= plan["slot_bytes"], "bound repair too long"
                )
            arms[arm] = dict(
                arm=arm,
                parent=version,
                slot=slot,
                rejections=rejected,
                consumer=point["consumer"],
                history=ordered_digest(history),
                tools=ordered_digest(point["tools"]),
                budget=digest(point["budget"]),
                session=receiver["points"][arm]["session"],
                directory=receiver["points"][arm]["directory"],
            )
    return dict(**trigger_info, arms=arms, read_only=True, allocation=3)


def planner_pack(
    runtime, stage: str, prompt: str, contract: dict, state: dict
) -> MemoryPack:
    """Use one role-bound skill in the normal Planner acceptance workflow."""
    scope = runtime.scope
    pack = MemoryPack(current_scene_state=state)
    if stage != "furniture":
        return pack
    spec = scope["spec"]
    try:
        cid = bind(spec, prompt, contract)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        with runtime.ledger.transaction() as db:
            runtime.ledger.log(
                db,
                "binding_unknown",
                stage=stage,
                arm=runtime.arm,
                run=runtime.run,
                registration=digest(spec),
            )
        raise
    with runtime.ledger.transaction() as db:
        require(
            not any(r["kind"] == "retrieval" for r in runtime.ledger.records(db)),
            "repeat exposure",
        )
        runtime.ledger.log(
            db,
            "retrieval",
            target=digest(cid),
            slot=digest(runtime.slot),
            rejections=scope["rejections"],
        )
    if (
        runtime.slot
        and not hasattr(runtime, "repair")
        and scope.get("consumer") != "before_designer_repair"
    ):
        subject, target = endpoints(spec)
        text = f"Subject {subject}, anchor {target}. " + runtime.slot
        key = digest(text)
        pack.selections = [
            RetrievedMemorySelection(
                memory_id=key,
                memory_type="skill",
                rank=1,
                injected_text=text,
                content_hash=key,
                spatial_relations=[
                    dict(
                        relation_type="in_front_of",
                        subject_role=subject,
                        target_role=target,
                    )
                ],
            )
        ]
        pack.skill_texts = [text]
        pack.skill_names = [key]
    return pack


def accepted(runtime, bundle) -> None:
    """Correlate adaptation with the final filtered wire, keeping zero hits."""
    require(len(bundle.accepted_items) <= 1, "multiple memory items")
    runtime.delivery = bundle.memory_text
    with runtime.ledger.transaction() as db:
        runtime.ledger.log(
            db,
            "adaptation",
            accepted=len(bundle.accepted_items),
            block=digest(runtime.delivery),
            decisions=digest(bundle.adaptation_decisions),
        )


def comparison(arms: dict) -> dict:
    """Intent-to-treat delivery, keeping failed infrastructure and abstentions."""
    require(set(arms) == set("HPM"), "missing arm")
    prefix = branch_points({k: r["prefix"] for k, r in arms.items()})
    y = {}
    for k, r in arms.items():
        y[k] = int(
            r["complete"] is True
            and r["adopted"] is True
            and r["final"] is True
            and r["damage"] is False
        )

    def actions(group: list | None) -> list | None:
        # Compare complete ordered actions, never service-generated call identifiers.
        if group is None:
            return None
        require(isinstance(group, list) and group, "missing tool reply")
        result = []
        for call in group:
            name, args = call["name"], call["arguments"]
            if isinstance(args, str):
                args = parse(args)
            require(
                isinstance(name, str) and name and isinstance(args, dict),
                "invalid action",
            )
            result.append((name, args))
        return result

    def divergence(k: str) -> int | None:
        return next(
            (
                n
                for n, (a, b) in enumerate(
                    zip(arms["M"]["replies"], arms[k]["replies"])
                )
                if a is not None
                and b is not None
                and digest(actions(a)) != digest(actions(b))
            ),
            None,
        )

    return dict(
        prefix=prefix,
        Y=y,
        primary=y["M"] - y["P"],
        program=y["P"] - y["H"],
        allocation=len(arms),
        exposure={
            k: {key: r.get(key) for key in ("reached", "hit", "injected")}
            for k, r in arms.items()
        },
        unknown=[
            k
            for k, r in arms.items()
            if any(
                type(r.get(key)) is not bool for key in ("adopted", "final", "damage")
            )
        ],
        scene_passed={k: r.get("scene_passed") for k, r in arms.items()},
        secondary=y["M"] - y["H"],
        first_difference={k: divergence(k) for k in "PH"},
        infrastructure=[k for k, r in arms.items() if r["complete"] is not True],
        usage={
            k: {field: r.get(field) for field in ("calls", "tokens", "cost", "seconds")}
            for k, r in arms.items()
        },
        freeze=any(
            r["damage"] is True or r.get("scope_violation") is True
            for r in arms.values()
        ),
    )
