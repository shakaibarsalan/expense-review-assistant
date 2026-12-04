from datetime import UTC, datetime

import pytest

from claimreview.config import DATA_DIR
from claimreview.llm.types import ConverseResponse, LLMError
from claimreview.rag.index import PolicyIndex
from claimreview.review.assistant import PolicyAssistant
from claimreview.review.judge import FIXED_CHUNKS, SYSTEM_PROMPT, Judge
from claimreview.review.policy import PolicyConfig
from claimreview.review.service import Forbidden, ReviewService
from claimreview.schemas import ClaimIn, ReviewDecisionIn
from claimreview.store.base import AiSettings, ConflictError
from claimreview.store.memory import MemoryRepository

from .fakes import ScriptedProvider, assessment_payload, tool_use_response

INDEX = PolicyIndex.from_markdown(DATA_DIR / "policy" / "handbook.md")
POLICY = PolicyConfig.load()
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def claim(**kw):
    base = dict(category="meals", amount="6000", expense_date="2026-11-28", merchant="Cafe Aylanto",
                description="Dinner with my wife for our anniversary", attendees=2, receipt_id="R-5531")
    base.update(kw)
    return ClaimIn.model_validate(base, context={"today": NOW.date()})


def service(responses, **kw):
    provider = ScriptedProvider(responses)
    svc = ReviewService(MemoryRepository(), POLICY, Judge(provider, INDEX), settings_ttl=0, **kw)
    return svc, provider


def test_submit_combines_rules_and_model():
    svc, provider = service([tool_use_response("record_assessment", assessment_payload(personal=0.95))])
    rec = svc.submit(claim(amount="12000", receipt_id=None), employee_id="emp-1", now=NOW)
    codes = sorted(f.code for f in rec.decision.flags)
    assert codes == ["missing_receipt", "over_limit", "personal_expense"]
    assert rec.decision.recommendation == "review"
    assert rec.prompt_version == "judge-v1"
    req = provider.requests[0]
    assert req.system.startswith(SYSTEM_PROMPT)
    text = req.messages[0]["content"][0]["text"]
    assert "<claim>" in text and "anniversary" in text
    for cid in FIXED_CHUNKS:
        assert f"[{cid}]" in text


def test_model_citations_are_limited_to_excerpts_shown():
    svc, _ = service([tool_use_response("record_assessment", assessment_payload(refs=("meals-2", "made-up-9")))])
    rec = svc.submit(claim(), employee_id="emp-1", now=NOW)
    refs = rec.decision.flags[0].policy_refs if rec.decision.flags else []
    assert "made-up-9" not in refs


def test_kill_switch_skips_the_model():
    svc, provider = service([])
    svc.update_ai_settings(ai_enabled=False, shadow_mode=None, actor="admin-1")
    rec = svc.submit(claim(), employee_id="emp-1", now=NOW)
    assert provider.requests == []
    assert rec.decision.ai_status == "disabled"
    assert rec.ai_model is None


class Broken:
    name = "broken"
    model = "broken"
    supports_forced_tool_choice = True

    def converse(self, request):
        raise LLMError("throttled", retryable=True)


def test_model_error_falls_back_to_rules_and_still_accepts_the_claim():
    svc = ReviewService(MemoryRepository(), POLICY, Judge(Broken(), INDEX), settings_ttl=0)
    rec = svc.submit(claim(amount="1000", receipt_id=None), employee_id="emp-1", now=NOW)
    assert rec.decision.ai_status == "error"
    assert rec.decision.recommendation == "approve"
    assert svc.repo.get_claim(rec.id) is not None


def test_duplicate_receipt_across_employees():
    svc, _ = service([tool_use_response("record_assessment", assessment_payload())] * 2)
    first = svc.submit(claim(description="Team dinner after the release", attendees=2, amount="5000"), employee_id="emp-1", now=NOW)
    second = svc.submit(claim(description="Team dinner after the release", attendees=2, amount="5000"), employee_id="emp-2", now=NOW)
    assert [f.code for f in second.decision.flags] == ["duplicate_receipt"]
    assert first.id in second.decision.flags[0].reason


def test_shadow_mode_hides_ai_flags_from_reviewers_until_decided():
    svc, _ = service([tool_use_response("record_assessment", assessment_payload(personal=0.95))])
    rec = svc.submit(claim(), employee_id="emp-1", now=NOW)
    shown = svc.view(rec, for_reviewer=True)
    assert shown["ai_hidden"] is True
    assert all(f["source"] == "rule" for f in shown["decision"]["flags"])
    svc.update_ai_settings(ai_enabled=None, shadow_mode=False, actor="admin-1")
    shown = svc.view(rec, for_reviewer=True)
    assert shown["ai_hidden"] is False
    assert shown["decision"]["flags"][0]["code"] == "personal_expense"


def test_employee_view_has_no_scoring():
    svc, _ = service([tool_use_response("record_assessment", assessment_payload())])
    rec = svc.submit(claim(), employee_id="emp-1", now=NOW)
    assert "decision" not in svc.view(rec, for_reviewer=False)


def test_reviewer_cannot_decide_own_claim_and_cannot_decide_twice():
    svc, _ = service([tool_use_response("record_assessment", assessment_payload(personal=0.95))])
    rec = svc.submit(claim(), employee_id="rev-1", now=NOW)
    with pytest.raises(Forbidden):
        svc.decide_claim(rec.id, ReviewDecisionIn(decision="reject"), reviewer_id="rev-1")
    svc.decide_claim(rec.id, ReviewDecisionIn(decision="reject", confirmed_flags=["personal_expense"]), reviewer_id="rev-2")
    with pytest.raises(ConflictError):
        svc.decide_claim(rec.id, ReviewDecisionIn(decision="approve"), reviewer_id="rev-2")


def test_shadow_stats_count_agreement():
    svc, _ = service([
        tool_use_response("record_assessment", assessment_payload(personal=0.95)),
        tool_use_response("record_assessment", assessment_payload(personal=0.9)),
        tool_use_response("record_assessment", assessment_payload()),
    ])
    a = svc.submit(claim(receipt_id="R-0001"), employee_id="emp-1", now=NOW)
    b = svc.submit(claim(receipt_id="R-0002", amount="5000", description="Lunch with the Acme team about the rollout plan"), employee_id="emp-1", now=NOW)
    c = svc.submit(claim(receipt_id="R-0003", amount="4000", description="Gym membership for December"), employee_id="emp-1", now=NOW)
    svc.decide_claim(a.id, ReviewDecisionIn(decision="reject", confirmed_flags=["personal_expense"]), reviewer_id="rev")
    svc.decide_claim(b.id, ReviewDecisionIn(decision="approve"), reviewer_id="rev")
    svc.decide_claim(c.id, ReviewDecisionIn(decision="reject", confirmed_flags=["personal_expense"]), reviewer_id="rev")
    [stats] = svc.shadow_stats()
    pe = stats["flags"]["personal_expense"]
    assert (pe["tp"], pe["fp"], pe["fn"], pe["tn"]) == (1, 1, 1, 0)
    assert pe["precision"] == 0.5 and pe["recall"] == 0.5
    assert stats["decided"] == 3
    assert stats["outcomes"]["review_reject"] == 1 and stats["outcomes"]["approve_reject"] == 1


def test_settings_persist_in_the_store():
    svc, _ = service([])
    svc.update_ai_settings(ai_enabled=False, shadow_mode=False, actor="admin-1")
    other = ReviewService(svc.repo, POLICY, None, settings_ttl=0, defaults=AiSettings())
    assert other.ai_settings().ai_enabled is False


def test_policy_assistant_tool_loop_and_citation_check():
    provider = ScriptedProvider([
        tool_use_response("search_policy", {"query": "gym membership"}, "t1"),
        ConverseResponse(stop_reason="end_turn", content=[{"text": "No, gym memberships are never reimbursed [never-reimbursed-1]. See also [meals-9]."}]),
    ])
    answer = PolicyAssistant(provider, INDEX, POLICY).ask("Can I claim my gym?")
    assert [c.id for c in answer.citations] == ["never-reimbursed-1"]
    assert answer.unverified == ["meals-9"]
    assert answer.turns == 2
    tr = provider.requests[1].messages[2]["content"][0]["toolResult"]
    assert tr["toolUseId"] == "t1"
    assert tr["content"][0]["json"]["results"][0]["id"]


def test_shadow_mode_queue_order_ignores_ai_flags():
    svc, _ = service([
        tool_use_response("record_assessment", assessment_payload(personal=0.95)),
        tool_use_response("record_assessment", assessment_payload(personal=0.95)),
    ])
    shadow = svc.submit(claim(amount="1000", receipt_id="R-0101"), employee_id="emp-1", now=NOW)
    assert shadow.decision.priority == 1 and shadow.queue_priority == 3
    svc.update_ai_settings(ai_enabled=None, shadow_mode=False, actor="admin-1")
    advisory = svc.submit(claim(amount="1100", receipt_id="R-0102"), employee_id="emp-1", now=NOW)
    assert advisory.queue_priority == 1


def test_citation_parsing_handles_grouped_ids():
    from claimreview.review.assistant import cited_ids

    text = "No [never-reimbursed-1, meals-2]. Limits differ [lodging-1][meals-2]. Not a cite: [see below]."
    assert cited_ids(text) == ["never-reimbursed-1", "meals-2", "lodging-1"]
