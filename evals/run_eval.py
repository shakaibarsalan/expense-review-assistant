"""Evaluate the whole review pipeline on the labelled synthetic claims.

    python -m evals.run_eval                                  # replay the committed cassette
    python -m evals.run_eval --check-baseline evals/baseline.json
    python -m evals.run_eval --provider live --record         # needs OPENAI_API_KEY (free tier)

Runs every claim, in submission order, through the same ReviewService the API
uses (rules, judge, decide(), an in-memory store for duplicate checks) and
prints precision, recall and F1 per flag, a confusion matrix for the final
recommendation, and a threshold sweep for the three AI flags.

With --check-baseline it exits 1 if any metric falls below the committed
baseline, or if a claim has no recorded answer (the prompt or retrieval
changed and nobody re-recorded). That is the CI gate for prompt, rule and
model changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from claimreview.config import DATA_DIR, REPO_ROOT
from claimreview.llm.cassette import CassetteMiss, RecordingProvider, ReplayProvider
from claimreview.llm.types import LLMProvider
from claimreview.rag.index import PolicyIndex
from claimreview.review.decide import Thresholds, recommend
from claimreview.review.judge import PROMPT_VERSION, Judge
from claimreview.review.policy import PolicyConfig
from claimreview.review.service import ReviewService
from claimreview.schemas import AI_FLAGS, ALL_FLAGS, ClaimIn
from claimreview.store.base import AiSettings
from claimreview.store.memory import MemoryRepository

CLAIMS = DATA_DIR / "claims" / "labelled.jsonl"
DEFAULT_CASSETTE = DATA_DIR / "cassettes" / f"{PROMPT_VERSION}__gemini-3.5-flash-lite.jsonl"
RECS = ("approve", "request_info", "review")
SWEEP = [round(0.1 * i, 1) for i in range(1, 10)]


def load_claims(path: Path = CLAIMS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(provider: LLMProvider, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One result per claim: rule flags, raw AI likelihoods, and what decide() recommended."""
    index = PolicyIndex.from_markdown(DATA_DIR / "policy" / "handbook.md")
    service = ReviewService(
        MemoryRepository(),
        PolicyConfig.load(),
        Judge(provider, index),
        defaults=AiSettings(ai_enabled=True, shadow_mode=True),
        settings_ttl=1e9,
    )
    results = []
    for row in rows:
        now = datetime.fromisoformat(row["submitted_at"])
        claim = ClaimIn.model_validate(row["claim"], context={"today": now.date()})
        decision, judged = service.evaluate(claim, row["employee_id"], now)
        service.store(claim, decision, judged, employee_id=row["employee_id"], now=now, claim_id=row["id"])
        scores = {}
        if judged is not None:
            scores = {code: getattr(judged.assessment, code).likelihood for code in AI_FLAGS}
        results.append(
            {
                "id": row["id"],
                "labels": row["labels"],
                "rule_flags": sorted(f.code for f in decision.flags if f.source == "rule"),
                "ai_scores": scores,
                "ai_status": decision.ai_status,
                "attempts": judged.attempts if judged else 0,
                "usage": judged.usage if judged else {},
                "recommendation": decision.recommendation,
                "expected": recommend(k for k, v in row["labels"].items() if v),
                "suggested_category": judged.assessment.suggested_category if judged else None,
            }
        )
    return results


def predicted(result: dict[str, Any], code: str, threshold: float) -> bool:
    if code in AI_FLAGS:
        score = result["ai_scores"].get(code)
        return score is not None and score >= threshold
    return code in result["rule_flags"]


def prf(results: list[dict[str, Any]], code: str, threshold: float = 0.5) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for r in results:
        p, y = predicted(r, code, threshold), r["labels"][code]
        tp += p and y
        fp += p and not y
        fn += y and not p
        tn += not p and not y
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def summarize(results: list[dict[str, Any]], thresholds: Thresholds) -> dict[str, Any]:
    flags = {code: prf(results, code, thresholds[code] if code in AI_FLAGS else 0.5) for code in ALL_FLAGS}
    matrix = Counter((r["expected"], r["recommendation"]) for r in results)
    accuracy = sum(matrix[(c, c)] for c in RECS) / len(results)
    sweep = {code: {str(t): prf(results, code, t) for t in SWEEP} for code in AI_FLAGS}
    usage = Counter()
    for r in results:
        usage.update(r["usage"])
    return {
        "claims": len(results),
        "flags": flags,
        "recommendation": {
            "accuracy": round(accuracy, 3),
            "matrix": {e: {p: matrix[(e, p)] for p in RECS} for e in RECS},
        },
        "sweep": sweep,
        "ai_errors": sum(r["ai_status"] != "ok" for r in results),
        "retries": sum(r["attempts"] > 1 for r in results),
        "tokens": dict(usage),
    }


def print_summary(s: dict[str, Any], source: str) -> None:
    print(f"Synthetic labelled set: {s['claims']} claims. Model answers: {source}\n")
    print(f"{'flag':<19}{'source':<7}{'support':>8}{'TP':>5}{'FP':>5}{'FN':>5}{'precision':>11}{'recall':>8}{'F1':>7}")
    for code, m in s["flags"].items():
        src = "ai" if code in AI_FLAGS else "rule"
        print(f"{code:<19}{src:<7}{m['support']:>8}{m['tp']:>5}{m['fp']:>5}{m['fn']:>5}{m['precision']:>11.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}")
    print("\nRecommendation (rows: expected from labels, columns: predicted)")
    print(f"{'':<14}" + "".join(f"{p:>14}" for p in RECS))
    for e in RECS:
        print(f"{e:<14}" + "".join(f"{s['recommendation']['matrix'][e][p]:>14}" for p in RECS))
    print(f"accuracy {s['recommendation']['accuracy']:.3f}")
    print("\nThreshold sweep for AI flags (precision / recall)")
    print(f"{'threshold':<19}" + "".join(f"{t:>12}" for t in SWEEP))
    for code in AI_FLAGS:
        cells = "".join(f"{s['sweep'][code][str(t)]['precision']:.2f}/{s['sweep'][code][str(t)]['recall']:.2f}".rjust(12) for t in SWEEP)
        print(f"{code:<19}{cells}")
    tok = s["tokens"]
    print(f"\nmodel errors {s['ai_errors']}, structured-output retries {s['retries']}, "
          f"tokens in/out {tok.get('inputTokens', 0):,}/{tok.get('outputTokens', 0):,}")


def check_baseline(s: dict[str, Any], baseline: dict[str, Any], tolerance: float = 0.0) -> list[str]:
    failures = []
    for code, floors in baseline["flags"].items():
        for metric, floor in floors.items():
            got = s["flags"][code][metric]
            if got + tolerance < floor:
                failures.append(f"{code} {metric} {got:.3f} < baseline {floor:.3f}")
    if s["recommendation"]["accuracy"] + tolerance < baseline["recommendation_accuracy"]:
        failures.append(f"recommendation accuracy {s['recommendation']['accuracy']:.3f} < baseline {baseline['recommendation_accuracy']:.3f}")
    if s["ai_errors"] > baseline.get("max_ai_errors", 0):
        failures.append(f"{s['ai_errors']} claims got no model answer (baseline allows {baseline.get('max_ai_errors', 0)})")
    return failures


def make_baseline(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "flags": {code: {"precision": m["precision"], "recall": m["recall"]} for code, m in s["flags"].items()},
        "recommendation_accuracy": s["recommendation"]["accuracy"],
        "max_ai_errors": s["ai_errors"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["recorded", "live"], default="recorded")
    ap.add_argument("--cassette", type=Path, default=DEFAULT_CASSETTE)
    ap.add_argument("--record", action="store_true", help="with --provider live: save answers to --cassette")
    ap.add_argument("--claims", type=Path, default=CLAIMS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check-baseline", type=Path)
    ap.add_argument("--write-baseline", type=Path)
    ap.add_argument("--json-out", type=Path, default=REPO_ROOT / "evals" / "reports" / "latest.json")
    args = ap.parse_args(argv)

    rows = load_claims(args.claims)[: args.limit]
    if args.provider == "recorded":
        provider: LLMProvider = ReplayProvider(args.cassette)
        shown = args.cassette.relative_to(REPO_ROOT) if args.cassette.is_relative_to(REPO_ROOT) else args.cassette
        source = f"replayed from {shown} ({provider.meta.get('model')}, recorded {provider.meta.get('recorded_at')})"
    else:
        from claimreview.llm.openai_compat import OpenAICompatProvider

        live = OpenAICompatProvider(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1"),
            model=os.environ.get("OPENAI_MODEL", "openai/gpt-oss-120b"),
            api_key=os.environ.get("OPENAI_API_KEY"),
            reasoning_effort=os.environ.get("OPENAI_REASONING_EFFORT", "low") or None,
        )
        provider = RecordingProvider(live, args.cassette, note="synthetic eval set") if args.record else live
        source = f"live {live.model}"

    try:
        results = run(provider, rows)
    except CassetteMiss as exc:
        print(f"EVAL FAILED: {exc}")
        return 1
    misses = getattr(provider, "misses", [])
    if misses:
        print(f"EVAL FAILED: {len(misses)} requests have no recorded answer in {args.cassette}. The prompt, "
              "tool schema or retrieved excerpts changed since recording; re-record with --provider live --record.")
        return 1
    summary = summarize(results, Thresholds())
    print_summary(summary, source)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({"summary": summary, "results": results}, indent=1, default=str))
    if args.write_baseline:
        args.write_baseline.write_text(json.dumps(make_baseline(summary), indent=2) + "\n")
        print(f"\nwrote {args.write_baseline}")
    if args.check_baseline:
        failures = check_baseline(summary, json.loads(args.check_baseline.read_text()))
        if failures:
            print("\nREGRESSION against the committed baseline:\n  " + "\n  ".join(failures))
            return 1
        print("\nbaseline: ok (no metric below the committed baseline)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
