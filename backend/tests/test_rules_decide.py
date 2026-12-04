from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from claimreview.review.decide import Thresholds, decide
from claimreview.review.policy import PolicyConfig
from claimreview.review.rules import PriorClaim, RuleContext, normalize_merchant, run_rules
from claimreview.schemas import Assessment, ClaimIn, FlagJudgment

POLICY = PolicyConfig.load()
TODAY = date(2026, 12, 1)


def claim(**kw) -> ClaimIn:
    base = dict(
        category="office_supplies",
        amount="1200",
        currency="PKR",
        expense_date="2026-11-20",
        merchant="Stationers Hub",
        description="Printer paper and toner for the Lahore office",
        receipt_id="INV-1001",
    )
    base.update(kw)
    return ClaimIn.model_validate(base, context={"today": TODAY})


def ctx(c: ClaimIn, **kw) -> RuleContext:
    return RuleContext(claim=c, amount_pkr=POLICY.to_pkr(c.amount, c.currency), submitted_on=TODAY, **kw)


def codes(flags):
    return sorted(f.code for f in flags)


def test_clean_claim_has_no_rule_flags():
    assert run_rules(ctx(claim()), POLICY) == []


def test_meal_limit_is_per_person():
    ok = claim(category="meals", amount="10000", attendees=3, description="Team lunch during the Karachi client visit")
    over = claim(category="meals", amount="10600", attendees=3, description="Team lunch during the Karachi client visit")
    assert run_rules(ctx(ok), POLICY) == []
    flags = run_rules(ctx(over), POLICY)
    assert codes(flags) == ["over_limit"]
    assert flags[0].severity == "medium"
    assert "for 3 people is over the PKR 3,500 per person limit (PKR 10,500 in total)" in flags[0].reason


def test_foreign_currency_is_converted_before_the_limit():
    # USD 120 = PKR 33,600, over the PKR 30,000 software limit.
    c = claim(category="software", amount="120", currency="USD", description="Annual licence for the diagram tool the design team uses")
    assert codes(run_rules(ctx(c), POLICY)) == ["over_limit"]


def test_lodging_limit_is_per_night_and_high_when_far_over():
    c = claim(category="lodging", amount="120000", nights=2, description="Hotel in Islamabad for the two-day partner workshop")
    flags = run_rules(ctx(c), POLICY)
    assert codes(flags) == ["over_limit"]
    assert flags[0].severity == "high"


def test_amount_exactly_at_limit_is_fine():
    c = claim(category="other", amount="5000", description="Courier charges for sending signed contracts to Karachi")
    assert run_rules(ctx(c), POLICY) == []


def test_missing_receipt_only_above_threshold():
    assert run_rules(ctx(claim(amount="2500", receipt_id=None)), POLICY) == []
    assert codes(run_rules(ctx(claim(amount="2501", receipt_id=None)), POLICY)) == ["missing_receipt"]


def test_reused_receipt_number_is_a_duplicate():
    flags = run_rules(ctx(claim(), receipt_owner="clm_abc"), POLICY)
    assert codes(flags) == ["duplicate_receipt"]
    assert "clm_abc" in flags[0].reason


def test_near_duplicate_same_merchant_date_amount():
    prior = PriorClaim(id="clm_old", merchant="STATIONERS HUB (Pvt) Ltd.", expense_date=date(2026, 11, 20), amount_pkr=Decimal("1200.00"))
    flags = run_rules(ctx(claim(receipt_id="INV-2002"), prior_claims=[prior]), POLICY)
    assert codes(flags) == ["duplicate_receipt"]


def test_different_amount_is_not_a_duplicate():
    prior = PriorClaim(id="clm_old", merchant="Stationers Hub", expense_date=date(2026, 11, 20), amount_pkr=Decimal("1250.00"))
    assert run_rules(ctx(claim(), prior_claims=[prior]), POLICY) == []


def test_late_submission():
    assert codes(run_rules(ctx(claim(expense_date="2026-09-01")), POLICY)) == ["late_submission"]
    assert run_rules(ctx(claim(expense_date="2026-10-02")), POLICY) == []  # exactly 60 days


def test_normalize_merchant():
    assert normalize_merchant("Daewoo Express (Pvt.) Ltd") == normalize_merchant("daewoo express")


def test_future_date_is_rejected():
    with pytest.raises(ValidationError, match="future"):
        claim(expense_date="2026-12-02")


def test_meals_need_attendees():
    with pytest.raises(ValidationError, match="attendees"):
        claim(category="meals", description="Dinner with the vendor team in Lahore")


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        claim(approved=True)


def _assessment(personal=0.0, mismatch=0.0, vague=0.0, suggested=None):
    j = lambda p: FlagJudgment(likelihood=p, reason="because of the description")  # noqa: E731
    return Assessment(
        personal_expense=j(personal),
        category_mismatch=j(mismatch),
        vague_purpose=j(vague),
        suggested_category=suggested,
        policy_refs=["meals-1"],
    )


def test_decide_approves_when_nothing_is_flagged():
    d = decide([], _assessment())
    assert d.recommendation == "approve"
    assert d.priority == 3
    assert d.flags == []


def test_decide_thresholds_ai_flags():
    d = decide([], _assessment(personal=0.7))
    assert d.recommendation == "review"
    assert d.flags[0].code == "personal_expense"
    assert d.flags[0].source == "ai"
    strict = decide([], _assessment(personal=0.7), Thresholds({"personal_expense": 0.8, "category_mismatch": 0.5, "vague_purpose": 0.5}))
    assert strict.flags == []


def test_info_flags_ask_the_employee():
    d = decide(run_rules(ctx(claim(amount="3000", receipt_id=None)), POLICY), _assessment(vague=0.9))
    assert d.recommendation == "request_info"
    assert sorted(f.code for f in d.flags) == ["missing_receipt", "vague_purpose"]


def test_review_flags_win_over_info_flags():
    d = decide(run_rules(ctx(claim(amount="30000", receipt_id=None)), POLICY), None)
    assert d.recommendation == "review"
    assert d.ai_status == "disabled"
    assert d.priority == 1


def test_mismatch_reason_carries_suggested_category():
    d = decide([], _assessment(mismatch=0.9, suggested="travel_ground"))
    assert "travel_ground" in d.flags[0].reason
