import json

from claimreview.llm.cassette import RecordingProvider
from claimreview.llm.openai_compat import from_openai_response, to_openai_messages
from claimreview.llm.types import ConverseRequest, ConverseResponse
from evals import run_eval
from evals.run_eval import check_baseline, load_claims, make_baseline, prf, run, summarize

from .fakes import assessment_payload, tool_use_response


class KeywordJudge:
    """A stand-in model: flags personal words. Enough to exercise the pipeline end to end."""

    name = "keywords"
    model = "keywords"
    supports_forced_tool_choice = True

    def converse(self, request: ConverseRequest) -> ConverseResponse:
        text = request.messages[0]["content"][0]["text"].split("<claim>")[1].lower()
        personal = 0.9 if any(w in text for w in ("wife", "family", "gym", "netflix", "groceries")) else 0.05
        vague = 0.9 if "misc" in text else 0.05
        return tool_use_response("record_assessment", assessment_payload(personal=personal, vague=vague, refs=()))


def test_prf_counts():
    results = [
        {"labels": {"personal_expense": True}, "ai_scores": {"personal_expense": 0.9}, "rule_flags": []},
        {"labels": {"personal_expense": True}, "ai_scores": {"personal_expense": 0.2}, "rule_flags": []},
        {"labels": {"personal_expense": False}, "ai_scores": {"personal_expense": 0.6}, "rule_flags": []},
        {"labels": {"personal_expense": False}, "ai_scores": {"personal_expense": 0.1}, "rule_flags": []},
    ]
    m = prf(results, "personal_expense", 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert prf(results, "personal_expense", 0.7)["fp"] == 0


def test_pipeline_eval_runs_and_rule_flags_match_labels():
    rows = load_claims()
    results = run(KeywordJudge(), rows)
    summary = summarize(results, run_eval.Thresholds())
    assert summary["claims"] == len(rows) > 150
    for code in ("over_limit", "missing_receipt", "duplicate_receipt", "late_submission"):
        assert summary["flags"][code]["precision"] == 1.0, code
        assert summary["flags"][code]["recall"] == 1.0, code
    assert summary["ai_errors"] == 0


def test_baseline_gate_catches_a_drop():
    rows = load_claims()[:40]
    summary = summarize(run(KeywordJudge(), rows), run_eval.Thresholds())
    baseline = make_baseline(summary)
    assert check_baseline(summary, baseline) == []
    worse = json.loads(json.dumps(summary))
    worse["flags"]["personal_expense"]["recall"] -= 0.2
    worse["recommendation"]["accuracy"] -= 0.1
    failures = check_baseline(worse, baseline)
    assert any("personal_expense recall" in f for f in failures)
    assert any("recommendation accuracy" in f for f in failures)


def test_stale_cassette_fails_the_eval(tmp_path):
    cassette = tmp_path / "c.jsonl"
    rec = RecordingProvider(KeywordJudge(), cassette)
    run(rec, load_claims()[:3])
    assert run_eval.main(["--cassette", str(cassette), "--limit", "3", "--json-out", str(tmp_path / "r.json")]) == 0
    # A fourth claim was never recorded: replay must fail loudly, not fall back to rules.
    assert run_eval.main(["--cassette", str(cassette), "--limit", "4", "--json-out", str(tmp_path / "r.json")]) == 1


def test_gemini_thought_signature_round_trips():
    data = {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "search_policy", "arguments": "{\"query\": \"x\"}"},
         "extra_content": {"google": {"thought_signature": "sig=="}}}]}}]}
    resp = from_openai_response(data, "gemini")
    back = to_openai_messages("", [resp.as_message()])
    assert back[0]["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig=="}}
