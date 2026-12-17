"""Public F1 contracts. No provider imports, file I/O, retrieval or authority."""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

VERSION = "scenersi.f1.v2"
Sha = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")]
Count = Annotated[int, Field(ge=0)]
Kind = Literal["joint", "access"]
Domain = Literal["open", "closed", "hybrid", "development", "synthetic"]
Credit = Literal["first_placement", "net_repair", "failure_boundary", "prevention"]

_JOINT = (
    b'{"condition":"competing_space","relation":"joint_fit",'
    b'"procedure":"preserve_future_slots","boundary":"unbound_role","reobserve":true}'
)
_ACCESS = (
    b'{"condition":"access_bottleneck","relation":"access",'
    b'"procedure":"keep_route_clear","boundary":"unverified_path","reobserve":true}'
)


def visible(kind: str) -> bytes:
    """Return precisely the five model-visible fields, never the envelope."""
    if type(kind) is str:
        if kind == "joint":
            return _JOINT
        if kind == "access":
            return _ACCESS
    raise ValueError("unrecognized F1 card")


def parse_visible(data: bytes) -> Kind:
    """Require exact bytes, including order, uniqueness and boolean encoding."""
    if type(data) is bytes:
        if data == _JOINT:
            return "joint"
        if data == _ACCESS:
            return "access"
    raise ValueError("noncanonical F1 card")


def compare(left: frozenset[str], right: frozenset[str]) -> str:
    """Compare known survivors within one bound universe. Unknown is not empty."""
    for group in (left, right):
        if type(group) is not frozenset or any(
            type(key) is not str or not key.strip() for key in group
        ):
            raise ValueError("expected a known set of witness identifiers")
    if left == right:
        return "equal"
    if left > right:
        return "superset"
    if left < right:
        return "subset"
    return "incomparable"


def digest(data: bytes) -> str:
    """Hash original bytes. Do not reconstruct provider traffic from parsed fields."""
    if type(data) is not bytes:
        raise ValueError("original bytes required")
    return hashlib.sha256(data).hexdigest()


class Record(BaseModel):
    """Frozen value objects for new F1 records, never legacy wire payloads."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        # Nested instance revalidation uses field names. decode still enforces aliases.
        populate_by_name=True,
        revalidate_instances="always",
    )

    def encode(self) -> bytes:
        """Encode an internal record in declared field order, without padding."""
        return self.model_dump_json(by_alias=True).encode("utf-8")

    @classmethod
    def decode(cls, raw: bytes) -> Self:
        """Reject duplicate keys, altered spelling/order, extra fields and coercion."""
        if type(raw) is not bytes:
            raise ValueError("original record bytes required")
        value = cls.model_validate_json(raw, strict=True)
        if value.encode() != raw:
            raise ValueError("noncanonical F1 record")
        return value


class WitnessPlan(Record):
    """The geometry provider supplies verified equivalence keys under one tolerance."""

    generator_sha: Sha
    tolerance_sha: Sha
    obligation_sha: Sha
    generated: Count
    unique: Count
    truncated: Count
    members: Annotated[tuple[Sha, ...], Field(max_length=4)]

    @model_validator(mode="after")
    def _inventory(self) -> Self:
        if (
            self.generated < self.unique
            or bool(self.generated) != bool(self.unique)
            or len(self.members) != min(4, self.unique)
            or self.truncated != self.unique - len(self.members)
            or tuple(sorted(set(self.members))) != self.members
        ):
            raise ValueError("inconsistent witness inventory")
        return self

    @classmethod
    def from_verified(
        cls,
        keys: list[str],
        *,
        generator_sha: str,
        tolerance_sha: str,
        obligation_sha: str,
    ) -> Self:
        """Deduplicate before truncation. No survivors may be scored without witnesses."""
        from pydantic import TypeAdapter

        checked = TypeAdapter(list[Sha]).validate_python(keys, strict=True)
        unique = sorted(set(checked))
        return cls(
            generator_sha=generator_sha,
            tolerance_sha=tolerance_sha,
            obligation_sha=obligation_sha,
            generated=len(checked),
            unique=len(unique),
            truncated=max(0, len(unique) - 4),
            members=tuple(unique[:4]),
        )


class Pre(Record):
    """Public pre-action commitments only. Image slots are top then side."""

    schema_id: Literal["scenersi.f1.v2"] = Field(alias="schema")
    role: Literal["furniture.designer"]
    stage: Literal["furniture"]
    phase: Literal["request_initial_design"]
    prompt_sha: Sha
    tools_sha: Sha
    template_sha: Sha
    policy_sha: Sha
    observation_sha: Sha
    history_sha: Sha
    images: tuple[Sha, Sha]
    scene_version: Count
    assets_sha: Sha
    instances_sha: Sha
    candidates_sha: Sha
    budget_sha: Sha
    opportunity: Count
    duty_sha: Sha
    obligation_sha: Sha
    witnesses_sha: Sha
    kind: Kind


class Source(Record):
    """Provenance stays in the envelope and is excluded from visible()."""

    domain: Domain
    namespace: Identifier
    purpose: Literal["D", "C", "R", "V", "R2"]
    family_sha: Sha
    component_sha: Sha
    parent_house_sha: Sha
    shell_sha: Sha


class Event(Record):
    """Bind a placement to distinct proposal, dispatch, receipt and state evidence."""

    schema_id: Literal["scenersi.f1.v2"] = Field(alias="schema")
    source: Source
    pre: Pre
    decision: Count
    batch_index: Count
    call_id: Identifier
    asset_id: Identifier
    instance_id: Identifier
    window_sha: Sha
    proposal_sha: Sha
    dispatch_sha: Sha
    receipt_sha: Sha
    immediate_sha: Sha
    delivery_sha: Sha
    immediate_guards_sha: Sha
    delivery_guards_sha: Sha
    prevention_sha: Sha | None


class CardEnvelope(Record):
    """A reviewed positive. Prevention can only qualify the existing event."""

    schema_id: Literal["scenersi.f1.v2"] = Field(alias="schema")
    source: Source
    event_sha: Sha
    credit: Literal["first_placement"]
    kind: Kind
    visible_sha: Sha
    duty_sha: Sha
    obligation_sha: Sha
    evidence_sha: Sha
    prevention_sha: Sha | None
    blind_reads: tuple[Sha, Sha]
    parent_sha: Sha
    published_at_ns: Annotated[int, Field(gt=0)]
    approval_sha: Sha

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.source.purpose not in ("D", "R2"):
            raise ValueError("read-only source")
        if self.visible_sha != digest(visible(self.kind)):
            raise ValueError("visible bytes mismatch")
        if len(set(self.blind_reads)) != 2:
            raise ValueError("two distinct readings required")
        return self
