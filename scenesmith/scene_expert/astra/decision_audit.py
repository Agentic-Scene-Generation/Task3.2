"""Read-only decision evidence for independent replay. Never a teacher record."""

from __future__ import annotations

from typing import Literal

from pydantic import NonNegativeInt, PositiveInt, model_validator

from .campaign_budget import Frozen, Name, Pin, Prices
from .responses_wire import digest, require


class Choice(Frozen):
    """Do not release argument text or scene identifiers in a cross-line receipt."""

    tool: Name
    call_id: Name
    arguments_sha256: Pin


class ArmAudit(Frozen):
    """One settled reply. Execution and delivery are independent outcomes."""

    arm: Literal["M", "P"]
    run_id: Name
    job_id: Name | None
    worker_id: Name | None
    point_sha256: Pin
    baseline_sha256: Pin
    pre_sha256: Pin
    card_sha256: Pin
    wire_sha256: Pin
    response_sha256: Pin
    calls: list[Choice]
    executed: bool
    post_sha256: Pin | None
    receipt_sha256: Pin | None
    terminal: None
    missing_reason: Literal[
        "decision_only",
        "no_call",
        "unverified_tool",
        "indivisible_group",
        "unsafe_arguments",
    ]
    retention: Literal["private_audit"]
    input_tokens: NonNegativeInt
    cached_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    cost_units: NonNegativeInt

    @model_validator(mode="after")
    def consistent(self) -> ArmAudit:
        """Keep abstention and non-execution in the denominator."""
        n = len(self.calls)
        require(
            self.cached_tokens <= self.input_tokens
            and len({c.call_id for c in self.calls}) == n
            and self.executed == (self.missing_reason == "decision_only")
            and self.executed == (self.post_sha256 is not None)
            and self.executed == (self.receipt_sha256 is not None)
            and (n == 0) == (self.missing_reason == "no_call")
            and (n > 1) == (self.missing_reason == "indivisible_group")
            and (not self.executed or self.calls[0].tool == "move_furniture_tool"),
            "inconsistent decision evidence",
        )
        return self


class DecisionAudit(Frozen):
    """Two individual choices against one shared, immutable receiver."""

    schema_version: Literal["scenersi.b.decision_audit.v1"]
    purpose: Literal["development_only"]
    training: Literal[False]
    official_test: Literal[False]
    synthetic: bool
    campaign_sha256: Pin
    currency: Name
    units_per_currency: PositiveInt
    arms: dict[Literal["M", "P"], ArmAudit]

    @model_validator(mode="after")
    def paired(self) -> DecisionAudit:
        """Reject partial pairs, relabelled evidence and invented worker IDs."""
        require(set(self.arms) == {"M", "P"}, "missing arm")
        for label, row in self.arms.items():
            require(
                row.arm == label
                and (row.job_id is None) == self.synthetic
                and (row.worker_id is None) == self.synthetic,
                "arm identity",
            )
        m, p = self.arms["M"], self.arms["P"]
        for field in ("point_sha256", "baseline_sha256", "pre_sha256", "card_sha256"):
            require(getattr(m, field) == getattr(p, field), "different " + field)
        require(
            m.run_id != p.run_id
            and m.wire_sha256 != p.wire_sha256
            and m.response_sha256 != p.response_sha256,
            "duplicate branch",
        )
        return self


def export_audit(arms: dict, *, synthetic: bool, campaign: str, prices: Prices) -> dict:
    """Recompute per-reply charges and validate the pair before exporting."""
    report = DecisionAudit.model_validate(
        dict(
            schema_version="scenersi.b.decision_audit.v1",
            purpose="development_only",
            training=False,
            official_test=False,
            synthetic=synthetic,
            campaign_sha256=campaign,
            currency=prices.currency,
            units_per_currency=prices.units_per_currency,
            arms=arms,
        )
    )
    for a in report.arms.values():
        require(
            prices.charge(a.input_tokens, a.output_tokens, a.cached_tokens)
            == a.cost_units,
            "cost mismatch",
        )
    return report.model_dump(mode="json")


def synthetic_audit() -> dict:
    """Anonymous schema stimulus only. No worker, model, task or scene evidence."""
    prices = Prices(
        currency="test",
        units_per_currency=100,
        block=10,
        input_price=2,
        cached_price=1,
        output_price=4,
        extras=0,
        all_charges_covered=True,
    )
    arms = {}
    for arm in "MP":
        arms[arm] = dict(
            arm=arm,
            run_id="mock_" + arm,
            job_id=None,
            worker_id=None,
            point_sha256=digest("fixture"),
            baseline_sha256=digest("baseline"),
            pre_sha256=digest("before"),
            card_sha256=digest("procedure"),
            wire_sha256=digest(["wire", arm]),
            response_sha256=digest(["reply", arm]),
            calls=[
                dict(
                    tool="remove_furniture_tool",
                    call_id="mock_" + arm,
                    arguments_sha256=digest({"object_id": "fixture"}),
                )
            ],
            executed=False,
            post_sha256=None,
            receipt_sha256=None,
            terminal=None,
            missing_reason="unverified_tool",
            retention="private_audit",
            input_tokens=20,
            cached_tokens=2,
            output_tokens=5,
            cost_units=prices.charge(20, 5, 2),
        )
    return export_audit(arms, synthetic=True, campaign=digest("mock"), prices=prices)
