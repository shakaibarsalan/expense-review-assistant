"""Grounding check for the policy assistant (tool-use loop with citations).

    python -m evals.assistant_eval                       # replay the committed cassette
    python -m evals.assistant_eval --provider live --record

For each labelled question in data/rag/questions.jsonl the assistant answers
with tools. Counted: answers that cite at least one excerpt, answers that
cite a relevant excerpt, and citations of IDs the tools never returned
(those are stripped in the API and would be a grounding failure).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from claimreview.config import DATA_DIR, REPO_ROOT
from claimreview.llm.cassette import CassetteMiss, RecordingProvider, ReplayProvider
from claimreview.rag.index import PolicyIndex
from claimreview.review.assistant import PolicyAssistant
from claimreview.review.policy import PolicyConfig

DEFAULT_CASSETTE = DATA_DIR / "cassettes" / "assistant-v1__gemini-3.5-flash-lite.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["recorded", "live"], default="recorded")
    ap.add_argument("--cassette", type=Path, default=DEFAULT_CASSETTE)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check-baseline", type=Path)
    ap.add_argument("--write-baseline", type=Path)
    ap.add_argument("--show", action="store_true", help="print every answer")
    args = ap.parse_args(argv)

    questions = [json.loads(x) for x in (DATA_DIR / "rag" / "questions.jsonl").read_text().splitlines() if x.strip()][: args.limit]
    if args.provider == "recorded":
        provider = ReplayProvider(args.cassette)
    else:
        from claimreview.llm.openai_compat import OpenAICompatProvider

        live = OpenAICompatProvider(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1"),
            model=os.environ.get("OPENAI_MODEL", "openai/gpt-oss-120b"),
            api_key=os.environ.get("OPENAI_API_KEY"),
            reasoning_effort=os.environ.get("OPENAI_REASONING_EFFORT", "low") or None,
        )
        provider = RecordingProvider(live, args.cassette, note="policy assistant, synthetic handbook") if args.record else live

    assistant = PolicyAssistant(provider, PolicyIndex.from_markdown(DATA_DIR / "policy" / "handbook.md"), PolicyConfig.load())
    n = len(questions)
    cited = relevant = unverified = turns = searched = 0
    for q in questions:
        try:
            ans = assistant.ask(q["q"])
        except CassetteMiss as exc:
            print(f"EVAL FAILED: {exc}")
            return 1
        ids = {c.id for c in ans.citations}
        cited += bool(ids)
        relevant += bool(ids & set(q["relevant"]))
        unverified += len(ans.unverified)
        turns += ans.turns
        searched += any(c.name == "search_policy" for c in ans.tool_calls)
        if args.show:
            print(f"Q: {q['q']}\nA: {ans.answer}\n   cited {sorted(ids)} relevant {q['relevant']} unverified {ans.unverified}\n")

    summary = {
        "questions": n,
        "searched_first": round(searched / n, 3),
        "cited_any": round(cited / n, 3),
        "cited_relevant": round(relevant / n, 3),
        "unverified_citations": unverified,
        "avg_turns": round(turns / n, 2),
    }
    print(f"Policy assistant on {n} labelled questions (synthetic handbook), model {provider.model}")
    for k, v in summary.items():
        print(f"  {k:<22} {v}")
    out = REPO_ROOT / "evals" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "assistant.json").write_text(json.dumps(summary, indent=2))

    if args.write_baseline:
        keep = {k: summary[k] for k in ("cited_any", "cited_relevant")} | {"max_unverified_citations": unverified}
        args.write_baseline.write_text(json.dumps(keep, indent=2) + "\n")
    if args.check_baseline:
        base = json.loads(args.check_baseline.read_text())
        failures = [f"{k} {summary[k]} < baseline {base[k]}" for k in ("cited_any", "cited_relevant") if summary[k] < base[k]]
        if unverified > base["max_unverified_citations"]:
            failures.append(f"{unverified} unverified citations > baseline {base['max_unverified_citations']}")
        if failures:
            print("REGRESSION:\n  " + "\n  ".join(failures))
            return 1
        print("baseline: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
