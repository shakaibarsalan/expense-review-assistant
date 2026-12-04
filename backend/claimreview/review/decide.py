"""Combine rule flags and the model's judgment into one advisory decision.

decide() is pure. It never approves or rejects anything by itself: the result
is a recommendation and a queue priority for a person to act on.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from ..schemas import AI_FLAGS, Assessment, Decision, Flag

# Flags that need a reviewer's judgment.
REVIEW_FLAGS = frozenset(
    {"over_limit", "duplicate_receipt", "late_submission", "personal_expense", "category_mismatch"}
)
# Flags the employee can fix by adding information.
INFO_FLAGS = frozenset({"missing_receipt", "vague_purpose"})

AI_SEVERITY = {"personal_expense": "high", "category_mismatch": "medium", "vague_purpose": "low"}


@dataclass(frozen=True)
class Thresholds:
    """Likelihood at or above which an AI flag is raised."""

    values: Mapping[str, float] = field(
        default_factory=lambda: {"personal_expense": 0.5, "category_mismatch": 0.5, "vague_purpose": 0.5}
    )

    def __getitem__(self, code: str) -> float:
        return self.values[code]


def ai_flags(assessment: Assessment, thresholds: Thresholds) -> list[Flag]:
    out = []
    for code in AI_FLAGS:
        judgment = getattr(assessment, code)
        if judgment.likelihood >= thresholds[code]:
            reason = judgment.reason
            if code == "category_mismatch" and assessment.suggested_category:
                reason = f"{reason} Suggested category: {assessment.suggested_category}."
            out.append(
                Flag(
                    code=code,
                    source="ai",
                    severity=AI_SEVERITY[code],
                    reason=reason,
                    score=round(judgment.likelihood, 3),
                    policy_refs=list(assessment.policy_refs),
                )
            )
    return out


def recommend(codes: Iterable[str]) -> str:
    codes = set(codes)
    if codes & REVIEW_FLAGS:
        return "review"
    if codes & INFO_FLAGS:
        return "request_info"
    return "approve"


def decide(
    rule_flags: list[Flag],
    assessment: Assessment | None,
    thresholds: Thresholds | None = None,
    *,
    ai_status: str = "ok",
) -> Decision:
    thresholds = thresholds or Thresholds()
    flags = list(rule_flags)
    if assessment is not None:
        flags.extend(ai_flags(assessment, thresholds))
    else:
        ai_status = "disabled" if ai_status == "ok" else ai_status
    severities = {f.severity for f in flags}
    priority = 1 if "high" in severities else 2 if "medium" in severities else 3
    return Decision(
        recommendation=recommend(f.code for f in flags),
        flags=flags,
        priority=priority,
        ai_status=ai_status,
    )
