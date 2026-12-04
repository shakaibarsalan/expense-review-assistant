"""Storage interface. DynamoDB in production, a dict for tests and the eval."""

from __future__ import annotations

from datetime import date, datetime
from typing import Protocol

from pydantic import BaseModel

from ..review.rules import PriorClaim
from ..schemas import ClaimRecord, FlagCode, HumanDecision


class AiSettings(BaseModel):
    ai_enabled: bool = True
    shadow_mode: bool = True
    updated_by: str | None = None
    updated_at: datetime | None = None


class ConflictError(Exception):
    """The claim was already decided."""


class Repository(Protocol):
    def ping(self) -> None: ...

    def put_claim(self, record: ClaimRecord) -> None: ...

    def get_claim(self, claim_id: str) -> ClaimRecord | None: ...

    def receipt_owner(self, receipt_id: str) -> str | None: ...

    def claim_receipt(self, receipt_id: str, claim_id: str) -> bool:
        """Remember who used a receipt number first. False if someone already had."""
        ...

    def employee_claims_on(self, employee_id: str, day: date) -> list[PriorClaim]: ...

    def list_queue(self, limit: int = 50) -> list[ClaimRecord]:
        """Pending claims, most urgent first, then oldest first."""
        ...

    def list_for_employee(self, employee_id: str, limit: int = 50) -> list[ClaimRecord]: ...

    def record_decision(
        self,
        claim_id: str,
        *,
        decision: HumanDecision,
        flags: list[FlagCode],
        reviewer_id: str,
        note: str | None,
        decided_at: datetime,
    ) -> ClaimRecord:
        """Mark a pending claim decided. Raises ConflictError if it was not pending."""
        ...

    def get_ai_settings(self) -> AiSettings | None: ...

    def put_ai_settings(self, settings: AiSettings) -> None: ...

    def add_shadow_counts(self, stats_key: str, counts: dict[str, int]) -> None: ...

    def get_shadow_counts(self, stats_key: str) -> dict[str, int]: ...

    def list_stats_keys(self) -> list[str]: ...
