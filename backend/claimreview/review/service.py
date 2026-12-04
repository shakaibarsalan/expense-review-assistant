"""Submitting and reviewing claims: rules, model, decide(), storage, shadow mode.

Shadow mode: the model's verdict is computed and stored with the claim, but
reviewers don't see it, so it can't anchor their decision. When they decide,
the two are compared and counted. The counts are what you look at before
switching shadow mode off and showing the flags as advice.

Kill switch: with AI disabled the model is never called; claims get rule flags
only. A model error has the same effect for that one claim. Either way the
claim is accepted and goes to a person, so an outage never blocks employees.
"""

from __future__ import annotations

import logging
import secrets
import time
from datetime import UTC, datetime
from typing import Any

from ..llm.structured import StructuredOutputError
from ..llm.types import LLMError
from ..schemas import (
    AI_FLAGS,
    ALL_FLAGS,
    ClaimIn,
    ClaimRecord,
    Decision,
    ReviewDecisionIn,
)
from ..store.base import AiSettings, ConflictError, Repository
from .decide import Thresholds, decide
from .judge import PROMPT_VERSION, Judge
from .policy import PolicyConfig
from .rules import RuleContext, run_rules

log = logging.getLogger(__name__)


class NotFound(Exception):
    pass


class Forbidden(Exception):
    pass


def new_claim_id(now: datetime) -> str:
    return f"clm_{int(now.timestamp() * 1000):x}{secrets.token_hex(3)}"


def stats_key(model: str | None, prompt_version: str | None) -> str:
    return f"{model or 'none'}|{prompt_version or 'none'}"


def shadow_counts(record: ClaimRecord, human: ReviewDecisionIn) -> dict[str, int]:
    """Counters to add for one decided claim: per-flag agreement and the outcome matrix."""
    ai_codes = {f.code for f in record.decision.flags}
    human_codes = set(human.confirmed_flags)
    counts = {"decided": 1, f"outcome_{record.decision.recommendation}_{human.decision}": 1}
    for code in ALL_FLAGS:
        a, h = code in ai_codes, code in human_codes
        cell = "tp" if a and h else "fp" if a else "fn" if h else "tn"
        counts[f"flag_{code}_{cell}"] = 1
    return counts


class ReviewService:
    def __init__(
        self,
        repo: Repository,
        policy: PolicyConfig,
        judge: Judge | None,
        *,
        thresholds: Thresholds | None = None,
        defaults: AiSettings | None = None,
        settings_ttl: float = 5.0,
    ):
        self.repo = repo
        self.policy = policy
        self.judge = judge
        self.thresholds = thresholds or Thresholds()
        self.defaults = defaults or AiSettings()
        self.settings_ttl = settings_ttl
        self._settings_cache: tuple[float, AiSettings] | None = None

    # AI settings (kill switch, shadow mode), shared by all tasks through the store.

    def ai_settings(self) -> AiSettings:
        now = time.monotonic()
        if self._settings_cache and now - self._settings_cache[0] < self.settings_ttl:
            return self._settings_cache[1]
        current = self.repo.get_ai_settings() or self.defaults
        self._settings_cache = (now, current)
        return current

    def update_ai_settings(self, *, ai_enabled: bool | None, shadow_mode: bool | None, actor: str) -> AiSettings:
        current = self.repo.get_ai_settings() or self.defaults
        updated = current.model_copy(
            update={
                "ai_enabled": current.ai_enabled if ai_enabled is None else ai_enabled,
                "shadow_mode": current.shadow_mode if shadow_mode is None else shadow_mode,
                "updated_by": actor,
                "updated_at": datetime.now(UTC),
            }
        )
        self.repo.put_ai_settings(updated)
        self._settings_cache = None
        log.info("ai settings changed by %s: enabled=%s shadow=%s", actor, updated.ai_enabled, updated.shadow_mode)
        return updated

    # Submitting.

    def evaluate(self, claim: ClaimIn, employee_id: str, now: datetime) -> tuple[Decision, Any]:
        amount_pkr = self.policy.to_pkr(claim.amount, claim.currency)
        ctx = RuleContext(
            claim=claim,
            amount_pkr=amount_pkr,
            submitted_on=now.date(),
            prior_claims=self.repo.employee_claims_on(employee_id, claim.expense_date),
            receipt_owner=self.repo.receipt_owner(claim.receipt_id) if claim.receipt_id else None,
        )
        rule_flags = run_rules(ctx, self.policy)
        settings = self.ai_settings()
        judged = None
        ai_status = "disabled"
        if settings.ai_enabled and self.judge is not None:
            try:
                judged = self.judge.assess(claim, amount_pkr)
                ai_status = "ok"
            except (LLMError, StructuredOutputError) as exc:
                log.warning("model unavailable for this claim, rules only: %s", exc)
                ai_status = "error"
        decision = decide(rule_flags, judged.assessment if judged else None, self.thresholds, ai_status=ai_status)
        return decision, judged

    def submit(
        self,
        claim: ClaimIn,
        *,
        employee_id: str,
        employee_name: str = "",
        now: datetime | None = None,
        claim_id: str | None = None,
    ) -> ClaimRecord:
        now = now or datetime.now(UTC)
        decision, judged = self.evaluate(claim, employee_id, now)
        return self.store(claim, decision, judged, employee_id=employee_id, employee_name=employee_name, now=now, claim_id=claim_id)

    def store(
        self,
        claim: ClaimIn,
        decision: Decision,
        judged: Any,
        *,
        employee_id: str,
        employee_name: str = "",
        now: datetime,
        claim_id: str | None = None,
    ) -> ClaimRecord:
        shadow = self.ai_settings().shadow_mode
        rule_flags = [f for f in decision.flags if f.source == "rule"]
        queue_priority = decide(rule_flags, None).priority if shadow else decision.priority
        record = ClaimRecord(
            id=claim_id or new_claim_id(now),
            employee_id=employee_id,
            employee_name=employee_name,
            submitted_at=now,
            claim=claim,
            amount_pkr=self.policy.to_pkr(claim.amount, claim.currency),
            decision=decision,
            shadow=shadow,
            queue_priority=queue_priority,
            ai_model=self.judge.provider.model if judged else None,
            prompt_version=PROMPT_VERSION if judged else None,
        )
        self.repo.put_claim(record)
        if claim.receipt_id:
            self.repo.claim_receipt(claim.receipt_id, record.id)
        return record

    # Reviewing.

    def view(self, record: ClaimRecord, *, for_reviewer: bool) -> dict[str, Any]:
        """What the API returns. In shadow mode reviewers see rule flags only."""
        data = record.model_dump(mode="json")
        hide_ai = for_reviewer and self.ai_settings().shadow_mode and record.status == "pending"
        if hide_ai:
            rule_flags = [f for f in record.decision.flags if f.source == "rule"]
            rules_only = decide(rule_flags, None, ai_status="disabled")
            data["decision"] = rules_only.model_dump(mode="json")
            data["ai_hidden"] = True
        else:
            data["ai_hidden"] = False
        if not for_reviewer:
            # Employees see where their claim stands, not the scoring.
            data.pop("decision")
            data.pop("ai_model")
            data.pop("prompt_version")
        return data

    def decide_claim(self, claim_id: str, body: ReviewDecisionIn, *, reviewer_id: str) -> ClaimRecord:
        record = self.repo.get_claim(claim_id)
        if record is None:
            raise NotFound(claim_id)
        if record.employee_id == reviewer_id:
            raise Forbidden("reviewers can't decide their own claims")
        updated = self.repo.record_decision(
            claim_id,
            decision=body.decision,
            flags=body.confirmed_flags,
            reviewer_id=reviewer_id,
            note=body.note,
            decided_at=datetime.now(UTC),
        )
        if record.decision.ai_status == "ok":
            self.repo.add_shadow_counts(stats_key(record.ai_model, record.prompt_version), shadow_counts(record, body))
        return updated

    def shadow_stats(self) -> list[dict[str, Any]]:
        out = []
        for key in self.repo.list_stats_keys():
            counts = self.repo.get_shadow_counts(key)
            model, _, prompt = key.partition("|")
            flags = {}
            for code in ALL_FLAGS:
                tp, fp, fn, tn = (counts.get(f"flag_{code}_{c}", 0) for c in ("tp", "fp", "fn", "tn"))
                flags[code] = {
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                    "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                    "agreement": round((tp + tn) / (tp + fp + fn + tn), 3) if tp + fp + fn + tn else None,
                    "source": "ai" if code in AI_FLAGS else "rule",
                }
            outcomes = {k.removeprefix("outcome_"): v for k, v in counts.items() if k.startswith("outcome_")}
            out.append({"model": model, "prompt_version": prompt, "decided": counts.get("decided", 0), "flags": flags, "outcomes": outcomes})
        return out


__all__ = ["ReviewService", "NotFound", "Forbidden", "ConflictError", "shadow_counts", "stats_key"]
