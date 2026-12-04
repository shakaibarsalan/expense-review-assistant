"""Retrieval eval for the policy index: recall@k and MRR for BM25, vector and hybrid.

    python -m evals.rag_eval
    python -m evals.rag_eval --check-baseline evals/rag_baseline.json

recall@k here is the share of questions where at least one relevant chunk is
in the top k ("hit rate"), plus the stricter share of all relevant chunks found.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from claimreview.config import DATA_DIR
from claimreview.rag.index import PolicyIndex

KS = (1, 3, 5)
MODES = ("bm25", "vector", "hybrid")


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(index: PolicyIndex, questions: list[dict]) -> dict:
    report: dict = {}
    for mode in MODES:
        hit = dict.fromkeys(KS, 0)
        full = dict.fromkeys(KS, 0.0)
        rr = 0.0
        for q in questions:
            ids = [h.chunk.id for h in index.search(q["q"], k=max(KS), mode=mode)]
            relevant = set(q["relevant"])
            for k in KS:
                top = set(ids[:k])
                hit[k] += bool(top & relevant)
                full[k] += len(top & relevant) / len(relevant)
            for rank, cid in enumerate(ids, start=1):
                if cid in relevant:
                    rr += 1 / rank
                    break
        n = len(questions)
        report[mode] = {
            **{f"hit@{k}": round(hit[k] / n, 3) for k in KS},
            **{f"recall@{k}": round(full[k] / n, 3) for k in KS},
            "mrr": round(rr / n, 3),
        }
    return report


def print_report(report: dict, n: int, embedder: str) -> None:
    cols = [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS] + ["mrr"]
    print(f"Policy retrieval, {n} labelled questions (synthetic handbook), vectors: {embedder}\n")
    print(f"{'mode':<8}" + "".join(f"{c:>10}" for c in cols))
    for mode, row in report.items():
        print(f"{mode:<8}" + "".join(f"{row[c]:>10.3f}" for c in cols))


def check_baseline(report: dict, baseline: dict, tolerance: float) -> list[str]:
    failures = []
    for mode, metrics in baseline.items():
        for metric, floor in metrics.items():
            got = report[mode][metric]
            if got + tolerance < floor:
                failures.append(f"{mode} {metric}: {got:.3f} < baseline {floor:.3f}")
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=DATA_DIR / "rag" / "questions.jsonl")
    ap.add_argument("--policy", type=Path, default=DATA_DIR / "policy" / "handbook.md")
    ap.add_argument("--embedder", choices=["lsa", "bge-small"], default="lsa")
    ap.add_argument("--check-baseline", type=Path)
    ap.add_argument("--write-baseline", type=Path)
    ap.add_argument("--tolerance", type=float, default=0.0)
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)
    embedder = None
    if args.embedder == "bge-small":
        from claimreview.rag.embed import FastEmbedEmbedder

        embedder = FastEmbedEmbedder()
    index = PolicyIndex.from_markdown(args.policy, embedder=embedder)
    report = evaluate(index, questions)
    print_report(report, len(questions), index.embedder.name)

    if args.write_baseline:
        keep = {"hybrid": {k: report["hybrid"][k] for k in ("hit@3", "recall@5", "mrr")}}
        args.write_baseline.write_text(json.dumps(keep, indent=2) + "\n")
        print(f"\nwrote {args.write_baseline}")
    if args.check_baseline:
        failures = check_baseline(report, json.loads(args.check_baseline.read_text()), args.tolerance)
        if failures:
            print("\nRETRIEVAL REGRESSION:\n  " + "\n  ".join(failures))
            return 1
        print("\nretrieval baseline: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
