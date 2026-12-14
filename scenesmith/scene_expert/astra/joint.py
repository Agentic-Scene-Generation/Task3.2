"""B → isolated A joint importer → B. Deny by default, including all RL and release uses."""

from __future__ import annotations
import base64
from copy import deepcopy
from io import BytesIO
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Literal
from pydantic import BaseModel, ConfigDict, Field

from .responses_wire import (
    MODEL,
    require,
    digest,
    parse,
    sha,
    tools_by_name,
    validate_args,
)

VERSION = "scenersi.joint.v2"
TABLES = ("skills", "decisions", "evidence")
USES = ("joint_inference", "teacher_bc", "derived_rl", "redistribution")
ID = r"[A-Za-z0-9_-]{1,100}"
PIN = r"^[0-9a-f]{64}$"


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Authorization(Strict):
    """Obtained independently by producer and consumer, never deserialized from a bundle."""

    ref: str = Field(min_length=1)
    purpose: Literal["fixture", "joint_inference", "teacher_bc"]
    expires: int
    round: str
    bundle_id: str
    content_sha256: str = Field(pattern=PIN)
    source_sha256: str = Field(pattern=PIN)
    bank_parent: str = Field(pattern=PIN)
    bank_version: str = Field(pattern=PIN)
    returned_model: str = Field(min_length=1)
    allowed: dict[str, bool]
    exclusions: list[str]
    student_policy: str = Field(pattern=PIN)
    template_hash: str = Field(pattern=PIN)


class Skill(Strict):
    memory_id: str = Field(min_length=1)
    version: str
    prior_version: str
    relation: Literal["in_front_of"]
    stage: Literal["furniture"]
    role_selectors: tuple[str, str] | list[str]
    preconditions: list[str] = Field(min_length=1)
    steps: list[str] = Field(min_length=1)
    abstain: list[str] = Field(min_length=1)
    protections: list[str] = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)


class Action(Strict):
    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: str
    normalized: dict


class Media(Strict):
    path: str
    mime: Literal["image/png", "image/jpeg"]
    sha256: str = Field(pattern=PIN)
    size: int = Field(gt=0, le=4194304)


class Decision(Strict):
    event_id: str = Field(min_length=1)
    namespace: str
    case_id: str
    family: str = Field(min_length=1)
    split: Literal["TRAIN"]
    aliases: list[str]
    row_sha256: str = Field(pattern=PIN)
    prompt_sha256: str = Field(pattern=PIN)
    parent_geometry: str = Field(pattern=PIN)
    geometry_lineage: list[str] = Field(min_length=1)
    stage: Literal["furniture"]
    role: Literal["designer"]
    visible_prefix: list[dict] = Field(min_length=1)
    ordered_media: list[Media]
    tools: list[dict] = Field(min_length=1)
    ordered_calls: list[Action] = Field(min_length=1)
    memory_exposure: list[str]
    actor: Literal["synthetic", "astra_expert"]
    policy_digest: str = Field(pattern=PIN)


class Evidence(Strict):
    event_id: str
    call_returns: list[dict]
    pre: str
    runner: str
    adopted: str
    subsequent: list[str]
    delivered: str
    rollback: bool
    native_checks: list[str] = Field(min_length=1)
    blind_review: list[str] = Field(min_length=2)
    credit: Literal["net_repair", "first_placement"]
    failures: list[str]
    usage: dict[Literal["input", "output", "cached", "cost"], int]
    tool_schema_sha256: str = Field(pattern=PIN)


class Feedback(Strict):
    round: str
    source_memory_id: str
    qwen_event_id: str = Field(min_length=1)
    receiving_family: str = Field(min_length=1)
    arm: Literal["H", "P", "M"]
    actual_exposure: bool
    action_changed: bool
    retained: bool
    protections: dict[str, bool] = Field(min_length=1)
    cost: float = Field(ge=0)
    evidence_ref: str = Field(pattern=PIN)
    scope: Literal["joint_TRAIN"]
    actor: Literal["qwen_joint_rollout"]


def authorize(grant: Authorization | None) -> Authorization:
    require(
        isinstance(grant, Authorization) and grant.expires > time.time(),
        "grant absent or expired",
    )
    require(
        set(grant.allowed) == set(USES)
        and all(v == (grant.purpose == k) for k, v in grant.allowed.items()),
        "purpose mismatch",
    )
    require(
        re.fullmatch(ID, grant.round) and re.fullmatch(ID, grant.bundle_id),
        "unsafe identity",
    )
    return grant


def safe_media(name: str) -> bool:
    return bool(re.fullmatch(r"media/[A-Za-z0-9_-]+\.(png|jpg)", name))


def encode(rows: list) -> bytes:
    return b"".join(
        json.dumps(
            r,
            ensure_ascii=False,
            allow_nan=False,
            # Qwen renders nested tool schemas in insertion order.
            sort_keys=False,
            separators=(",", ":"),
        ).encode()
        + b"\n"
        for r in rows
    )


def ordered_digest(value: Any) -> str:
    """Hash the actual JSON key order of a template-sensitive view."""
    return sha(encode([value]))


def prefix_digest(call: dict) -> str:
    """Bind student-visible messages, tools and original image metadata before reply."""
    return ordered_digest({key: call[key] for key in ("prompt", "tools", "images")})


def inventory(files: dict[str, bytes]) -> list:
    return [dict(path=k, sha256=sha(v), size=len(v)) for k, v in sorted(files.items())]


def content(tables: dict, media: dict) -> dict:
    require(
        set(tables) == set(TABLES) and all(safe_media(k) for k in media),
        "invalid file set",
    )
    return {**{k + ".jsonl": encode(tables[k]) for k in TABLES}, **media}


def manifest(grant: Authorization, files: dict) -> dict:
    g = authorize(grant)
    inv = inventory(files)
    require(digest(inv) == g.content_sha256, "grant content mismatch")
    return dict(
        schema_version=VERSION,
        producer="B",
        provider="synthetic" if g.purpose == "fixture" else "azure_responses",
        deployment=MODEL,
        round=g.round,
        bundle_id=g.bundle_id,
        returned_model=g.returned_model,
        purpose=g.purpose,
        grant_ref=g.ref,
        source_sha256=g.source_sha256,
        bank_parent=g.bank_parent,
        bank_version=g.bank_version,
        permissions=g.allowed,
        files=inv,
        counts={t: len(files[t + ".jsonl"].splitlines()) for t in TABLES},
    )


def _action(c: Action, tools: dict) -> dict:
    require(c.name in tools, "unknown tool")
    args = validate_args(c.arguments, tools[c.name])
    require(digest(args) == digest(c.normalized), "argument mismatch")
    return dict(
        type="function", id=c.call_id, function=dict(name=c.name, arguments=args)
    )


def _prefix(d: Decision, files: dict, tools: dict) -> tuple[list, list]:
    from PIL import Image
    from scenesmith.scene_expert.choice_fork import embedded_images

    prompt = []
    media = []
    previous = set()
    for msg in d.visible_prefix:
        role = msg["role"]
        if role == "assistant":
            require(
                set(msg) == {"role", "calls", "returns"} and msg["calls"], "mixed reply"
            )
            calls = [_action(Action.model_validate(a), tools) for a in msg["calls"]]
            require(len(calls) == len(msg["returns"]), "incomplete history")
            prompt.append(dict(role=role, content="", tool_calls=calls))
            for act, r in zip(calls, msg["returns"]):
                require(
                    set(r) == {"call_id", "text"}
                    and act["id"] == r["call_id"]
                    and act["id"] not in previous
                    and isinstance(r["text"], str),
                    "history order",
                )
                previous.add(act["id"])
                prompt.append(
                    dict(role="tool", tool_call_id=act["id"], content=r["text"])
                )
            continue
        require(
            role in ("system", "user")
            and set(msg) == {"role", "content"}
            and isinstance(msg["content"], list),
            "unknown role or privileged field",
        )
        parts = []
        for part in msg["content"]:
            if set(part) == {"text"} and isinstance(part["text"], str):
                parts.append(dict(type="text", text=part["text"]))
                continue
            require(
                set(part) == {"media"} and len(media) < len(d.ordered_media),
                "image inventory",
            )
            m = d.ordered_media[len(media)]
            require(
                part["media"] == m.path and safe_media(m.path) and m.path in files,
                "swapped or missing media",
            )
            raw = files[m.path]
            require(sha(raw) == m.sha256 and len(raw) == m.size, "media hash")
            with Image.open(BytesIO(raw)) as img:
                require(Image.MIME[img.format] == m.mime, "media type")
                img.verify()
            media.append(m.model_dump(exclude={"path"}))
            url = "data:" + m.mime + ";base64," + base64.b64encode(raw).decode()
            parts.append(dict(type="image_url", image_url=dict(url=url)))
        prompt.append(dict(role=role, content=parts))
    require(
        len(media) == len(d.ordered_media)
        and media == [m for _, _, m in embedded_images(prompt)],
        "image order",
    )
    require(
        not previous.intersection(c.call_id for c in d.ordered_calls), "reused call id"
    )
    return prompt, media


def _project(d: Decision, e: Evidence, files: dict, g: Authorization) -> dict:
    require(
        d.actor == ("synthetic" if g.purpose == "fixture" else "astra_expert")
        and g.purpose != "joint_inference",
        "teacher scope",
    )
    lineage = {
        d.namespace + ":" + d.case_id,
        d.family,
        d.parent_geometry,
        *d.geometry_lineage,
        *d.aliases,
    }
    require(
        not lineage.intersection(g.exclusions)
        and d.parent_geometry in d.geometry_lineage
        and not d.memory_exposure,
        "source or memory overlap",
    )
    require(
        not e.rollback
        and not e.failures
        and e.pre == d.parent_geometry
        and len(set(e.blind_review)) >= 2
        and all(
            re.fullmatch(PIN, v)
            for v in [
                e.runner,
                e.adopted,
                e.delivered,
                *e.subsequent,
                *e.native_checks,
                *e.blind_review,
            ]
        ),
        "incomplete or adverse evidence",
    )
    require(e.tool_schema_sha256 == ordered_digest(d.tools), "tool drift")
    tools = tools_by_name(d.tools)
    prompt, media = _prefix(d, files, tools)
    calls = [_action(c, tools) for c in d.ordered_calls]
    ids = [c["id"] for c in calls]
    require(
        ids == [r["call_id"] for r in e.call_returns]
        and len(set(ids)) == len(ids)
        and all(
            set(r) == {"call_id", "result_sha256"}
            and re.fullmatch(PIN, r["result_sha256"])
            for r in e.call_returns
        ),
        "missing, duplicate or reordered tool return",
    )
    converted = [
        dict(type="function", function={k: v for k, v in t.items() if k != "type"})
        for t in d.tools
    ]
    return dict(
        family=d.family,
        parent_sha256=d.parent_geometry,
        event_id=d.event_id,
        call=dict(
            prompt=prompt,
            images=media,
            tools=converted,
            assistant=dict(role="assistant", content="", tool_calls=calls),
        ),
    )


def _validate(files: dict, g: Authorization) -> tuple[list, list]:
    rows = {
        t: [parse(line) for line in files[t + ".jsonl"].splitlines()] for t in TABLES
    }
    skills = [Skill.model_validate(s) for s in rows["skills"]]
    require(len({s.memory_id for s in skills}) == len(skills), "duplicate skill")
    for s in skills:
        require(
            s.version == g.bank_version
            and s.prior_version == g.bank_parent
            and list(s.role_selectors) == ["subject", "anchor"]
            and all(re.fullmatch(PIN, r) for r in s.evidence_refs),
            "skill version",
        )
        require(
            all(
                re.fullmatch(r"[a-z_]+", v)
                for v in s.preconditions + s.steps + s.abstain + s.protections
            ),
            "only procedure codes permitted",
        )
        rebind(s, ("subject", "anchor"))
    decisions = [Decision.model_validate(row) for row in rows["decisions"]]
    evidence = [Evidence.model_validate(row) for row in rows["evidence"]]
    require(
        [d.event_id for d in decisions] == [e.event_id for e in evidence]
        and len({d.event_id for d in decisions}) == len(decisions),
        "orphan or duplicate event",
    )
    require(
        set(files)
        == {t + ".jsonl" for t in TABLES}
        | {m.path for d in decisions for m in d.ordered_media},
        "undeclared media",
    )
    require(
        g.purpose == "fixture"
        or (
            bool(skills) and not decisions
            if g.purpose == "joint_inference"
            else bool(decisions) and not skills
        ),
        "mixed purpose",
    )
    return skills, [_project(d, e, files, g) for d, e in zip(decisions, evidence)]


def rebind(skill: Skill, roles: tuple[str, str]) -> dict:
    """Only this target-local view is eligible for the joint Planner."""
    from .bank import GUIDE

    meanings = {
        "anchor_first": "Observe the anchor before placing its dependent subject.",
        "adjacent_first": "Observe the anchor and constrained neighbor first.",
        "advance_recenter": "Recenter while increasing front clearance.",
        "retreat_recenter": "Recenter while reducing reach and checking clearance.",
    }
    require(
        set(skill.preconditions)
        <= {"support_pending", "peer_visible", "misaligned_front"}
        and skill.abstain == ["front_unknown"]
        and set(skill.protections)
        >= {"door", "collision", "support", "group", "inside", "passage"}
        and set(skill.protections)
        <= {"door", "collision", "support", "group", "inside", "passage"}
        and all(s in meanings for s in skill.steps),
        "unrecognized procedure",
    )
    require(
        len(set(roles)) == 2 and all(re.fullmatch("[a-z_]+", r) for r in roles),
        "invalid receiver",
    )
    return dict(
        subject=roles[0],
        anchor=roles[1],
        steps=[meanings[s] for s in skill.steps],
        preconditions=skill.preconditions,
        checks=GUIDE,
    )


def export(
    root: Path, tables: dict, media: dict, grant: Authorization | None = None
) -> Path:
    """Stage only a separately authorized inventory and claim the bundle once."""
    g = authorize(grant)
    files = content(tables, media)
    meta = manifest(g, files)
    _validate(files, g)
    if g.purpose != "fixture":
        require(
            root.resolve() == Path("outputs/scenersi_joint").resolve(),
            "joint root required",
        )
    parent = root / g.round
    require(
        not root.is_symlink() and not parent.is_symlink(), "redirected joint directory"
    )
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=parent))
    for path, raw in files.items():
        dest = stage / path
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(raw)
    blob = encode([meta])
    (stage / "manifest.json").write_bytes(blob)
    (stage / "COMPLETE").write_text(sha(blob))
    target = parent / g.bundle_id
    require(not target.exists() and not target.is_symlink(), "bundle already exists")
    from .bank import publish_directory

    publish_directory(stage, target)
    return target


def read_bundle(
    path: Path, lookup: Callable[[str, str], Authorization]
) -> tuple[Authorization, list, list]:
    """Look up the recipient grant before reading content. Rebuild the entire manifest."""
    g = authorize(lookup(path.parent.name, path.name))
    require(
        path.name == g.bundle_id
        and path.parent.name == g.round
        and not path.is_symlink()
        and not path.parent.is_symlink(),
        "wrong round or path",
    )
    for p in path.rglob("*"):
        require(
            not p.is_symlink() and (p.is_file() or p == path / "media"), "unsafe path"
        )
    blob = (path / "manifest.json").read_bytes()
    require(sha(blob) == (path / "COMPLETE").read_text(), "incomplete bundle")
    files = {}
    for p in path.rglob("*"):
        if p.is_file() and p not in (path / "manifest.json", path / "COMPLETE"):
            name = p.relative_to(path).as_posix()
            require(
                name in {k + ".jsonl" for k in TABLES} or safe_media(name),
                "unexpected file",
            )
            files[name] = p.read_bytes()
    require(parse(blob) == manifest(g, files), "untrusted manifest")
    return g, *_validate(files, g)


def receive(
    path: Path, lookup: Callable, out: Path, inspect: Callable, seen: set
) -> dict:
    """A supplies independent visible-state and replay evidence. No implicit training."""
    g, skills, views = read_bundle(path, lookup)
    rows = []
    pending = set()
    for kind, item in [("memory_id", s) for s in skills] + [
        ("event_id", v) for v in views
    ]:
        key = item.memory_id if kind == "memory_id" else item["event_id"]
        token = (g.purpose, kind, key)
        row = dict(
            bundle_id=g.bundle_id,
            event_id="",
            memory_id="",
            student_policy=g.student_policy,
            template_hash=g.template_hash,
            observed_prefix_hash="",
            visible_equivalent=False,
            replay_status="unknown",
            permission=g.purpose,
            disposition="rejected",
            reject_reason="unknown",
        )
        row[kind] = key
        if token in seen:
            row["reject_reason"] = "duplicate"
        else:
            try:
                receipt = inspect(kind, deepcopy(item))
                require(
                    receipt["student_policy"] == g.student_policy
                    and receipt["template_hash"] == g.template_hash,
                    "student identity",
                )
                observed = receipt["observed_prefix_hash"]
                require(re.fullmatch(PIN, observed), "prefix missing")
                expected = (
                    prefix_digest(item["call"])
                    if kind == "event_id"
                    else receipt["expected_prefix_hash"]
                )
                passed = (
                    observed == expected
                    and receipt["replay_status"] == "matched"
                    and receipt["visible_equivalent"] is True
                )
                if kind == "event_id":
                    passed = (
                        passed
                        and receipt["decoded_calls_sha256"]
                        == ordered_digest(item["call"]["assistant"]["tool_calls"])
                        and receipt["token_boundary_verified"] is True
                    )
                row.update(
                    observed_prefix_hash=observed,
                    visible_equivalent=observed == expected
                    and receipt["visible_equivalent"] is True,
                    replay_status=receipt["replay_status"],
                    disposition="accepted" if passed else "rejected",
                    reject_reason="" if passed else "isolation",
                )
                if passed:
                    pending.add(token)
            except (KeyError, TypeError, ValueError):
                row["reject_reason"] = "unknown"
        rows.append(row)
    out.mkdir(parents=True, exist_ok=False)
    (out / "receive.jsonl").write_bytes(encode(rows))
    counts = dict(
        total=len(rows),
        accepted=sum(r["disposition"] == "accepted" for r in rows),
        **{
            k: sum(r["reject_reason"] == k for r in rows)
            for k in ("duplicate", "isolation", "unknown")
        },
    )
    (out / "counts.json").write_bytes(encode([counts]))
    seen.update(pending)
    return counts


def feedback(rows: list, grant: Authorization, allowed_ids: set, seen: set) -> dict:
    """Count independent families once. Adverse observations remain in the return."""
    g = authorize(grant)
    require(g.purpose in ("fixture", "joint_inference"), "feedback denied")
    accepted = []
    adverse = set()
    pending = set()
    for raw in rows:
        r = Feedback.model_validate(raw)
        require(
            r.round == g.round
            and r.source_memory_id in allowed_ids
            and r.receiving_family not in g.exclusions,
            "feedback isolation",
        )
        if g.purpose != "fixture":
            from .oriented import PROTECTIONS

            require(PROTECTIONS <= set(r.protections), "missing protection evidence")
        if not all(r.protections.values()):
            adverse.add(r.source_memory_id)
        key = (g.round, r.qwen_event_id)
        if key not in seen and key not in pending:
            accepted.append(r)
            pending.add(key)
    seen.update(pending)
    return dict(
        events=len(accepted),
        duplicates=len(rows) - len(accepted),
        families=len({r.receiving_family for r in accepted}),
        freeze=sorted(adverse),
    )


def validate_decoded(text: str, calls: list) -> None:
    """Validate the full Qwen action group after decoding, including nulls and EOS."""
    stop = "<|im_end|>"
    require(text.endswith(stop) and text.count(stop) == 1, "termination")
    text = text[: -len(stop)].strip()
    for call in calls:
        fn = call["function"]
        tag = "<tool_call>\n<function=" + fn["name"] + ">\n"
        require(text.startswith(tag), "extra text or wrong function")
        text = text[len(tag) :]
        seen = set()
        while text.startswith("<parameter="):
            match = re.match(
                r"<parameter=([a-zA-Z0-9_-]+)>\n(.*?)\n</parameter>\n", text, re.S
            )
            require(match, "parameter boundary")
            name, value = match.groups()
            require(
                name in fn["arguments"] and name not in seen,
                "duplicate or unknown parameter",
            )
            expected = fn["arguments"][name]
            require(
                "<parameter=" not in value
                and "<tool_call>" not in value
                and "<|im_" not in value,
                "nested action",
            )
            actual = value if isinstance(expected, str) else parse(value)
            require(digest(actual) == digest(expected), "decoded parameter drift")
            seen.add(name)
            text = text[match.end() :]
        end = "</function>\n</tool_call>"
        require(
            seen == set(fn["arguments"]) and text.startswith(end), "incomplete call"
        )
        text = text[len(end) :].lstrip()
    require(not text, "unexpected trailing action")


def projection_check(processor: Any, view: dict, student_template: dict) -> dict:
    """Run A's unmodified token boundary and stop checks. No optimizer or sampling."""
    from scripts.train_sceneexpert_repair_sft import encode_response

    call = dict(view["call"], chat_template_kwargs=student_template)
    inputs = encode_response(processor, call)
    labels = inputs["labels"][0]
    selected = labels[labels != -100]
    text = processor.tokenizer.decode(selected, skip_special_tokens=False)
    calls = call["assistant"]["tool_calls"]
    validate_decoded(text, calls)
    return dict(
        sequence=int(labels.numel()),
        supervised=int(selected.numel()),
        decoded_calls_sha256=ordered_digest(calls),
        observed_prefix_hash=prefix_digest(call),
        token_boundary_verified=True,
    )


def skill_from_version(root: Path, version: str, grant: Authorization) -> dict:
    """Extract only the authorized source procedure, preserving audit refs off prompt."""
    from .bank import load
    from .oriented import PROTECTIONS

    g = authorize(grant)
    require(
        g.purpose == "joint_inference" and g.bank_version == version, "skill use denied"
    )
    _, rows = load(root, version)
    row = rows[-1]
    record = row["record"]
    require(
        row["parent"] == g.bank_parent
        and not {row["family"], row["geometry"], record["source_task_id"]}.intersection(
            g.exclusions
        ),
        "source not isolated",
    )
    lesson = record["placement_experience"]
    code = {"support_pending": "anchor_first", "peer_visible": "adjacent_first"}
    (condition,) = lesson["applicability"]
    if condition == "misaligned_front":
        prev = lesson["procedure"][0]
        if "increasing front clearance" in prev:
            step = "advance_recenter"
        elif "reducing forward reach" in prev:
            step = "retreat_recenter"
        else:
            raise ValueError("unknown repair")
    else:
        step = code[condition]
    return Skill(
        memory_id=record["case_id"],
        version=version,
        prior_version=row["parent"],
        stage="furniture",
        relation="in_front_of",
        role_selectors=["subject", "anchor"],
        preconditions=[condition],
        steps=[step],
        abstain=["front_unknown"],
        protections=sorted(PROTECTIONS),
        evidence_refs=record["evidence_refs"],
    ).model_dump(mode="json")
