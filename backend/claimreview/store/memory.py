from __future__ import annotations

import threading
from collections import defaultdict
from datetime import date, datetime

from ..review.rules import PriorClaim
from ..schemas import ClaimRecord, FlagCode, HumanDecision
from .base import AiSettings, ConflictError


class MemoryRepository:
    def __init__(self) -> None:
        self._claims: dict[str, ClaimRecord] = {}
        self._receipts: dict[str, str] = {}
        self._settings: AiSettings | None = None
        self._stats: dict[str, dict[str, int]] = defaultdict(dict)
        self._lock = threading.Lock()

    def ping(self) -> None:
        return None

    def put_claim(self, record: ClaimRecord) -> None:
        with self._lock:
            self._claims[record.id] = record.model_copy(deep=True)

    def get_claim(self, claim_id: str) -> ClaimRecord | None:
        rec = self._claims.get(claim_id)
        return rec.model_copy(deep=True) if rec else None

    def receipt_owner(self, receipt_id: str) -> str | None:
        return self._receipts.get(receipt_id.upper())

    def claim_receipt(self, receipt_id: str, claim_id: str) -> bool:
        with self._lock:
            key = receipt_id.upper()
            if key in self._receipts:
                return False
            self._receipts[key] = claim_id
            return True

    def employee_claims_on(self, employee_id: str, day: date) -> list[PriorClaim]:
        return [
            PriorClaim(r.id, r.claim.merchant, r.claim.expense_date, r.amount_pkr, r.claim.receipt_id)
            for r in self._claims.values()
            if r.employee_id == employee_id and r.claim.expense_date == day
        ]

    def list_queue(self, limit: int = 50) -> list[ClaimRecord]:
        pending = [r for r in self._claims.values() if r.status == "pending"]
        pending.sort(key=lambda r: (r.decision.priority, r.submitted_at, r.id))
        return [r.model_copy(deep=True) for r in pending[:limit]]

    def list_for_employee(self, employee_id: str, limit: int = 50) -> list[ClaimRecord]:
        mine = [r for r in self._claims.values() if r.employee_id == employee_id]
        mine.sort(key=lambda r: r.submitted_at, reverse=True)
        return [r.model_copy(deep=True) for r in mine[:limit]]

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
        with self._lock:
            rec = self._claims.get(claim_id)
            if rec is None or rec.status != "pending":
                raise ConflictError(claim_id)
            rec.status = "decided"
            rec.human_decision = decision
            rec.human_flags = list(flags)
            rec.reviewer_id = reviewer_id
            rec.reviewer_note = note
            rec.decided_at = decided_at
            return rec.model_copy(deep=True)

    def get_ai_settings(self) -> AiSettings | None:
        return self._settings.model_copy() if self._settings else None

    def put_ai_settings(self, settings: AiSettings) -> None:
        self._settings = settings.model_copy()

    def add_shadow_counts(self, stats_key: str, counts: dict[str, int]) -> None:
        with self._lock:
            bucket = self._stats[stats_key]
            for k, v in counts.items():
                bucket[k] = bucket.get(k, 0) + v

    def get_shadow_counts(self, stats_key: str) -> dict[str, int]:
        return dict(self._stats.get(stats_key, {}))

    def list_stats_keys(self) -> list[str]:
        return sorted(self._stats)
