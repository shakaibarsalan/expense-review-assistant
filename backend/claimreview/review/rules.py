"""Deterministic checks. Pure functions: same input, same flags, no I/O.

These cover what code can decide with certainty (limits, receipts, duplicates,
dates). Judgment calls about the purpose of a claim go to the model instead,
see judge.py.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from ..schemas import ClaimIn, Flag
from .policy import PolicyConfig


@dataclass(frozen=True)
class PriorClaim:
    """An earlier claim by the same employee, as the duplicate check needs it."""

    id: str
    merchant: str
    expense_date: date
    amount_pkr: Decimal
    receipt_id: str | None = None


@dataclass(frozen=True)
class RuleContext:
    claim: ClaimIn
    amount_pkr: Decimal
    submitted_on: date
    prior_claims: Sequence[PriorClaim] = field(default_factory=tuple)
    receipt_owner: str | None = None  # id of a claim that already used this receipt number


def _fmt(amount: Decimal) -> str:
    return f"PKR {amount:,.0f}"


def normalize_merchant(name: str) -> str:
    name = re.sub(r"[^a-z0-9 ]+", " ", name.casefold())
    name = re.sub(r"\b(pvt|ltd|limited|llc|inc|co)\b", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def check_over_limit(ctx: RuleContext, policy: PolicyConfig) -> Flag | None:
    limit = policy.limits.get(ctx.claim.category)
    if limit is None:
        return None
    if limit.per == "person":
        units = ctx.claim.attendees or 1
        unit_word = "person"
    elif limit.per == "night":
        units = ctx.claim.nights or 1
        unit_word = "night"
    else:
        units = 1
        unit_word = "claim"
    allowed = limit.amount_pkr * units
    if ctx.amount_pkr <= allowed:
        return None
    severity = "high" if ctx.amount_pkr > allowed * policy.high_severity_ratio else "medium"
    if units > 1:
        plural = {"person": "people", "night": "nights"}[unit_word]
        detail = f"{_fmt(ctx.amount_pkr)} for {units} {plural} is over the {_fmt(limit.amount_pkr)} per {unit_word} limit ({_fmt(allowed)} in total)"
    else:
        detail = f"{_fmt(ctx.amount_pkr)} is over the {_fmt(limit.amount_pkr)} per {unit_word} limit"
    return Flag(code="over_limit", source="rule", severity=severity, reason=f"{detail} for {ctx.claim.category}.")


def check_missing_receipt(ctx: RuleContext, policy: PolicyConfig) -> Flag | None:
    if ctx.claim.receipt_id or ctx.amount_pkr <= policy.receipt_required_above_pkr:
        return None
    return Flag(
        code="missing_receipt",
        source="rule",
        severity="medium",
        reason=f"No receipt number, and receipts are required above {_fmt(policy.receipt_required_above_pkr)}.",
    )


def check_duplicate(ctx: RuleContext) -> Flag | None:
    if ctx.claim.receipt_id and ctx.receipt_owner:
        return Flag(
            code="duplicate_receipt",
            source="rule",
            severity="high",
            reason=f"Receipt {ctx.claim.receipt_id} was already claimed on {ctx.receipt_owner}.",
        )
    merchant = normalize_merchant(ctx.claim.merchant)
    for prior in ctx.prior_claims:
        if (
            prior.expense_date == ctx.claim.expense_date
            and prior.amount_pkr == ctx.amount_pkr
            and normalize_merchant(prior.merchant) == merchant
        ):
            return Flag(
                code="duplicate_receipt",
                source="rule",
                severity="high",
                reason=f"Same merchant, date and amount as {prior.id}.",
            )
    return None


def check_late(ctx: RuleContext, policy: PolicyConfig) -> Flag | None:
    age = (ctx.submitted_on - ctx.claim.expense_date).days
    if age <= policy.late_after_days:
        return None
    return Flag(
        code="late_submission",
        source="rule",
        severity="low",
        reason=f"Submitted {age} days after the expense; the policy allows {policy.late_after_days}.",
    )


def run_rules(ctx: RuleContext, policy: PolicyConfig) -> list[Flag]:
    checks = (
        check_over_limit(ctx, policy),
        check_missing_receipt(ctx, policy),
        check_duplicate(ctx),
        check_late(ctx, policy),
    )
    return [f for f in checks if f is not None]
