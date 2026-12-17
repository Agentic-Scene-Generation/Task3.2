"""Public F1 contracts. No provider imports, file I/O, retrieval or authority."""

from __future__ import annotations

import hashlib
import math
from typing import Annotated, ClassVar, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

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


class ExtendedRecord(Record):
    """Omit absent extensions without changing any F1 nulls on Pydantic v2."""

    extension_fields: ClassVar[tuple[str, ...]]

    @model_serializer(mode="wrap")
    def _wire_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        values = handler(self)
        for key in self.extension_fields:
            if values.get(key) is None:
                values.pop(key, None)
        return values


Pose = tuple[float, float, float]


def same_pose(
    left: Pose,
    right: Pose,
    *,
    xy_tol_m: float = 0.0,
    yaw_tol_deg: float = 0.0,
) -> bool:
    """Compare two measured poses in one coordinate system, never infer a yaw."""
    if any(type(p) is not tuple or len(p) != 3 for p in (left, right)):
        raise ValueError("expected two (x, y, yaw) tuples")
    if (
        any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (*left, *right, xy_tol_m, yaw_tol_deg)
        )
        or xy_tol_m < 0
        or not 0 <= yaw_tol_deg < 180
    ):
        raise ValueError("invalid pose or tolerance")
    delta = right[2] - left[2]
    if not math.isfinite(delta):
        raise ValueError("yaw difference out of range")
    return (
        abs(left[0] - right[0]) <= xy_tol_m
        and abs(left[1] - right[1]) <= xy_tol_m
        and abs(math.remainder(delta, 360.0)) <= yaw_tol_deg
    )


def protection_status(
    checks: tuple[bool | None, ...], *, incomplete: bool
) -> Literal["STOP_HARM", "UNKNOWN", "PASS"]:
    """Take bound guard readings only. Missing evidence cannot erase harm."""
    if (
        type(incomplete) is not bool
        or type(checks) is not tuple
        or any(c is not None and type(c) is not bool for c in checks)
    ):
        raise ValueError("invalid protection readings")
    if False in checks:
        return "STOP_HARM"
    if incomplete or not checks or None in checks:
        return "UNKNOWN"
    return "PASS"


class View(Record):
    """A rendering receipt sealed independently of the ordered input bytes."""

    view: Literal["top", "side"]
    scene_version: Count
    state_sha: Sha
    image_sha: Sha


def verify_views(
    images: tuple[str, str],
    views: tuple[View, View],
    *,
    scene_version: int,
    state_sha: str,
) -> None:
    """Check actual ordered image digests against two independent view receipts."""
    if (
        type(images) is not tuple
        or len(images) != 2
        or any(type(x) is not str for x in images)
        or images[0] == images[1]
        or type(views) is not tuple
        or len(views) != 2
        or type(scene_version) is not int
        or type(state_sha) is not str
    ):
        raise ValueError("expected distinct top and side images")
    for digest_value, item, identity in zip(
        images, views, ("top", "side"), strict=True
    ):
        view = View.model_validate(item)
        if (
            view.view != identity
            or view.image_sha != digest_value
            or view.scene_version != scene_version
            or view.state_sha != state_sha
        ):
            raise ValueError("view identity, order or state mismatch")


class Applicability(Record):
    """Public category keys from one frozen taxonomy. Never local instance keys."""

    duty_class_sha: Sha
    relation: Literal["joint_fit", "access"]
    constraint_class_sha: Sha
    boundary_sha: Sha

    @property
    def kind(self) -> Kind:
        """Return the only face compatible with this relation."""
        return "joint" if self.relation == "joint_fit" else "access"


def matches(left: Applicability | None, right: Applicability | None) -> bool:
    """Require known compatible public conditions independent of instance IDs."""
    if left is None or right is None:
        return False
    return Applicability.model_validate(left) == Applicability.model_validate(right)


def compare_inputs(
    matched: bytes | None, fixed: bytes | None
) -> Literal["SAME_INPUT", "DIFFERENT_INPUT", "UNKNOWN"]:
    """Audit complete original bytes independently of the historical hit decision."""
    for item in (matched, fixed):
        if item is not None and (type(item) is not bytes or not item):
            raise ValueError("complete nonempty input bytes required")
    if matched is None or fixed is None:
        return "UNKNOWN"
    return "SAME_INPUT" if matched == fixed else "DIFFERENT_INPUT"


class PublicContext(Record):
    """Optional on legacy F1 records. Mandatory for evidence-based F2 matching."""

    views: tuple[View, View]
    applicability: Applicability | None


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


class Pre(ExtendedRecord):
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
    extension_fields = ("context",)
    context: PublicContext | None = None

    @model_validator(mode="after")
    def _view_binding(self) -> Self:
        if self.images[0] == self.images[1]:
            raise ValueError("duplicate image")
        if self.context is not None:
            verify_views(
                self.images,
                self.context.views,
                scene_version=self.scene_version,
                state_sha=self.instances_sha,
            )
            rule = self.context.applicability
            if rule is not None and rule.kind != self.kind:
                raise ValueError("conflicting relation")
        return self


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


class CardEnvelope(ExtendedRecord):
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
    extension_fields = ("applicability",)
    applicability: Applicability | None = None

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.applicability is not None and self.applicability.kind != self.kind:
            raise ValueError("conflicting relation")
        if self.source.purpose not in ("D", "R2"):
            raise ValueError("read-only source")
        if self.visible_sha != digest(visible(self.kind)):
            raise ValueError("visible bytes mismatch")
        if len(set(self.blind_reads)) != 2:
            raise ValueError("two distinct readings required")
        return self


def select_history(
    pre: Pre, target: Source, cards: tuple[CardEnvelope, ...]
) -> CardEnvelope | None:
    """Select at most one independently vetted F2 card from a frozen prefix.

    The caller supplies a verified bank and source allocation. This function
    does not grant permission to use a source, execute an arm or train.
    """
    pre = Pre.model_validate(pre)
    target = Source.model_validate(target)
    if type(cards) is not tuple:
        raise ValueError("frozen card tuple required")
    if pre.context is None or pre.context.applicability is None:
        return None
    candidates = []
    for item in cards:
        card = CardEnvelope.model_validate(item)
        origin = card.source
        if (
            origin.domain == target.domain
            and origin.family_sha != target.family_sha
            and origin.component_sha != target.component_sha
            and origin.parent_house_sha != target.parent_house_sha
            and origin.shell_sha != target.shell_sha
            and matches(card.applicability, pre.context.applicability)
        ):
            candidates.append(card)
    return min(
        candidates, default=None, key=lambda c: (c.prevention_sha is None, c.event_sha)
    )
