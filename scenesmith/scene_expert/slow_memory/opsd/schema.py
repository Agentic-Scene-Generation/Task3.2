"""Immutable private records. An external verifier pins bytes, never a package field."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...prospective_sources import verified_bytes
from ...qwen4 import contract
from ..repair_wire import _read_json

V = 248320
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Key = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")]
Nat = Annotated[int, Field(ge=0)]
Token = Annotated[int, Field(ge=0, lt=V)]
Views = tuple[Hash, Hash]
Role = Literal["D", "C", "R", "V", "R2", "V2"]


def check(ok: object, reason: str) -> None:
    """Enforce an invariant even under python -O."""
    if not ok:
        raise ValueError(reason)


def digest(data: bytes) -> str:
    """Digest the actual encoding, without retokenization."""
    return hashlib.sha256(data).hexdigest()


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )

    def wire(self) -> bytes:
        """Canonical v1 field order."""
        return self.model_dump_json().encode()

    @property
    def pin(self) -> str:
        return digest(self.wire())


T = TypeVar("T", bound=Record)


def read(path: Path, pin: str, cls: type[T]) -> T:
    """Only pass a hash from an independent channel or an already verified index."""
    check(path.is_file() and not path.is_symlink(), "missing or linked evidence")
    data = verified_bytes(path, pin)
    _read_json(data)
    return cls.model_validate_json(data)


class Task(Record):
    namespace: Key
    case: Key
    raw_row: Hash
    family: Annotated[str, Field(pattern=r"^[\p{L}\p{N}_. -]{1,128}$")]
    component: Hash
    parent: Key
    shell: Hash


class Job(Record):
    run: Key
    job: Key
    worker: Key


class Policy(Record):
    model: Literal[contract.ALIAS]
    bundle: Literal[contract.BUNDLE_SHA]
    template: Literal[contract.TEMPLATE_SHA]
    mmproj: Hash
    engine: Hash
    tools: Hash
    tokenizer: Hash
    decoding: Hash
    grammar: Hash
    controller: Hash
    projection: Hash
    parent_u: Hash
    bank: Hash
    generation: Nat
    vocab: Literal[248320]


class Assignment(Record):
    task: Task
    role: Role
    split: Literal["train", "development"]
    decisions: tuple[Key, ...]

    @model_validator(mode="after")
    def validate_role(self) -> Assignment:
        train = self.role in ("D", "C", "R", "R2")
        check((self.split == "train") == train, "role/split")
        check(
            self.task.namespace
            in ("sceneeval500", "supplied_text_prompt_annotations210_20261030"),
            "namespace",
        )
        check(
            self.task.case.isdigit()
            and str(int(self.task.case)) == self.task.case
            and int(self.task.case) > 100,
            "case",
        )
        if self.task.namespace == "sceneeval500":
            check(
                int(self.task.case) <= 500
                and self.task.case
                not in "461 467 468 434 447 464 370 179 325 334 473 474 478".split(),
                "protected source",
            )
        else:
            check(self.task.case in ("108", "105", "146"), "unregistered extension")
            check(self.task.parent != "3045", "prior geometry")
        check(
            len(self.decisions) == len(set(self.decisions)) <= 2
            and bool(self.decisions) == (self.role in ("R", "R2")),
            "decision cap",
        )
        return self


class Plan(Record):
    version: Literal["opsd.plan.v1"]
    purpose: Literal["opsd_rollout", "opsd_offline_control"]
    job: Job
    start: Nat
    expiry: Nat
    policy: Policy
    source_audit: Hash
    roster: tuple[Assignment, ...]
    sampling_role: Literal["R", "R2"]
    calibration: Hash
    card: Hash

    @model_validator(mode="after")
    def isolation(self) -> Plan:
        check(self.start < self.expiry, "window")
        roles = [a.role for a in self.roster]
        check(
            roles.count("D") == roles.count("C") == 1 and self.sampling_role in roles,
            "missing D/C/R",
        )
        keys = set()
        decisions = []
        for a in self.roster:
            t = a.task
            for k in (
                (t.namespace, t.case),
                ("row", t.raw_row),
                ("component", t.component),
                ("family", t.family),
                ("parent", t.parent),
                ("shell", t.shell),
            ):
                check(k not in keys, "shared family or geometry")
                keys.add(k)
            decisions.extend(a.decisions)
        check(len(set(decisions)) == len(decisions), "decision reuse")
        return self


class Prompt(Record):
    ids: tuple[Token, ...] = Field(min_length=1, max_length=32768)
    # Effective model positions after visual expansion, in top/side order.
    positions: tuple[tuple[Nat, Nat, Nat], ...]
    views: Views | tuple[()]
    spans: tuple[tuple[Nat, Nat], ...]
    public_state: Hash
    history: Hash
    receipts: Hash

    @model_validator(mode="after")
    def geometry(self) -> Prompt:
        check(
            len(self.positions) == len(self.ids)
            and len(self.views) == len(self.spans) == len(set(self.views)),
            "visual alignment",
        )
        end = 0
        for start, stop in self.spans:
            check(end <= start < stop <= len(self.ids), "visual span")
            end = stop
        return self


class Step(Record):
    prefix: Hash
    segment: Literal[
        "observe",
        "tool",
        "object",
        "parameter",
        "format",
        "reasoning",
        "invalid",
        "unseen",
        "forced",
    ]
    support: Hash
    active: bool
    # Exact alternatives derived before the token. Empty only for closed gates
    # and the separate unrestricted arithmetic control.
    field: Key | None = None
    legal: tuple[Token, ...] = ()

    @model_validator(mode="after")
    def branches(self) -> Step:
        check(
            len(set(self.legal)) == len(self.legal)
            and bool(self.legal) == (self.field is not None)
            and (not self.legal or self.active),
            "invalid legal support",
        )
        return self


class Observation(Record):
    """Pre-reply Worker snapshot. Version numbers come from the scene controller."""

    visible_ids: tuple[Key, ...]
    observed_version: Nat
    current_version: Nat


class Sample(Record):
    version: Literal["opsd.student.v1"]
    job: Job
    plan: Hash
    policy: Hash
    task: Hash
    event: Key
    decision: Key
    sampled: Nat
    role: Literal["furniture.designer"]
    source: Literal["current_q8_native"]
    retrieval: Literal["off"]
    request: Hash
    response: Hash
    controller_trace: Hash
    prompt: Prompt
    observation_current: bool
    observation: Observation | None = None
    generated: tuple[Token, ...] = Field(min_length=1)
    steps: tuple[Step, ...]
    mask: tuple[Nat, ...]
