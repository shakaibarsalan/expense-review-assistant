"""The same contract tests against the in-memory store and DynamoDB (moto)."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import boto3
import pytest
from moto import mock_aws

from claimreview.schemas import ClaimIn, ClaimRecord, Decision, Flag
from claimreview.store.base import AiSettings, ConflictError
from claimreview.store.dynamo import DynamoRepository, create_table
from claimreview.store.memory import MemoryRepository

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


@pytest.fixture(params=["memory", "dynamodb"])
def repo(request, monkeypatch):
    if request.param == "memory":
        yield MemoryRepository()
        return
    for k, v in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_DEFAULT_REGION": "us-east-1"}.items():
        monkeypatch.setenv(k, v)
    with mock_aws():
        create_table(boto3.client("dynamodb", region_name="us-east-1"), "expense-review")
        yield DynamoRepository("expense-review", region="us-east-1")


def record(cid: str, *, employee="emp-1", priority=3, minutes=0, merchant="Hotel One", day="2026-11-20", amount="20000") -> ClaimRecord:
    claim = ClaimIn.model_validate(
        {"category": "lodging", "amount": amount, "expense_date": day, "merchant": merchant, "nights": 1,
         "description": "Hotel for the Karachi client workshop", "receipt_id": f"RCPT-{cid}"},
        context={"today": date(2026, 12, 1)},
    )
    flags = [Flag(code="personal_expense", source="ai", severity="high", reason="r", score=0.93)] if priority == 1 else []
    return ClaimRecord(
        id=cid, employee_id=employee, submitted_at=T0 + timedelta(minutes=minutes), claim=claim,
        amount_pkr=Decimal(amount), queue_priority=priority, decision=Decision(recommendation="review" if flags else "approve", flags=flags, priority=priority, ai_status="ok"),
    )


def test_round_trip_keeps_decimals_and_floats(repo):
    repo.put_claim(record("c1", priority=1))
    got = repo.get_claim("c1")
    assert got.amount_pkr == Decimal("20000")
    assert got.decision.flags[0].score == 0.93
    assert got.claim.expense_date == date(2026, 11, 20)
    assert repo.get_claim("missing") is None


def test_queue_order_is_priority_then_age(repo):
    repo.put_claim(record("old-low", priority=3, minutes=0))
    repo.put_claim(record("new-high", priority=1, minutes=10))
    repo.put_claim(record("old-high", priority=1, minutes=5))
    assert [r.id for r in repo.list_queue()] == ["old-high", "new-high", "old-low"]


def test_deciding_removes_from_queue_and_is_conditional(repo):
    repo.put_claim(record("c1"))
    repo.put_claim(record("c2", minutes=1))
    done = repo.record_decision("c1", decision="approve", flags=[], reviewer_id="rev", note="ok", decided_at=T0)
    assert done.status == "decided" and done.human_decision == "approve"
    assert [r.id for r in repo.list_queue()] == ["c2"]
    with pytest.raises(ConflictError):
        repo.record_decision("c1", decision="reject", flags=[], reviewer_id="rev", note=None, decided_at=T0)
    with pytest.raises(ConflictError):
        repo.record_decision("nope", decision="reject", flags=[], reviewer_id="rev", note=None, decided_at=T0)


def test_receipt_marker_is_first_writer_wins(repo):
    assert repo.claim_receipt("inv-77", "c1") is True
    assert repo.claim_receipt("INV-77", "c2") is False
    assert repo.receipt_owner("Inv-77") == "c1"
    assert repo.receipt_owner("inv-78") is None


def test_employee_claims_on_a_day(repo):
    repo.put_claim(record("a", day="2026-11-20"))
    repo.put_claim(record("b", day="2026-11-21", minutes=1))
    repo.put_claim(record("c", day="2026-11-20", employee="emp-2"))
    found = repo.employee_claims_on("emp-1", date(2026, 11, 20))
    assert [p.id for p in found] == ["a"]
    assert found[0].amount_pkr == Decimal("20000")
    assert [r.id for r in repo.list_for_employee("emp-1")] == ["b", "a"]


def test_settings_and_counters(repo):
    assert repo.get_ai_settings() is None
    repo.put_ai_settings(AiSettings(ai_enabled=False, shadow_mode=True, updated_by="admin", updated_at=T0))
    assert repo.get_ai_settings().ai_enabled is False
    repo.add_shadow_counts("m|v1", {"decided": 1, "flag_over_limit_tp": 1})
    repo.add_shadow_counts("m|v1", {"decided": 1, "flag_over_limit_fp": 1})
    assert repo.get_shadow_counts("m|v1") == {"decided": 2, "flag_over_limit_tp": 1, "flag_over_limit_fp": 1}
    assert repo.list_stats_keys() == ["m|v1"]
