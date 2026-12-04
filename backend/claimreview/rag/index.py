"""Hybrid search over the policy handbook: BM25 and vectors, fused with RRF.

Reciprocal rank fusion only looks at ranks, so the two scorers don't need
comparable scores. Each chunk gets sum(1 / (k + rank)) over both lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25, tokenize
from .chunker import Chunk, chunk_markdown
from .embed import Embedder, LsaEmbedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None


def _ranks(scores: np.ndarray) -> list[int]:
    """Indices sorted best first; ties keep document order so results are stable.

    Scores are rounded first so the ranking is the same on every platform:
    BLAS builds differ in the last bits of an SVD, and a flipped near-tie would
    change the prompt and miss the recorded cassette.
    """
    rounded = np.round(scores, 6)
    return sorted(range(len(rounded)), key=lambda i: (-rounded[i], i))


class PolicyIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, rrf_k: int = 60):
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.rrf_k = rrf_k
        texts = [c.indexed_text for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.embedder = embedder or LsaEmbedder()
        self.embedder.fit(texts)
        self.vectors = self.embedder.embed(texts)

    @classmethod
    def from_markdown(cls, path: Path, embedder: Embedder | None = None) -> PolicyIndex:
        return cls(chunk_markdown(Path(path).read_text()), embedder=embedder)

    def _bm25_order(self, query: str) -> list[int]:
        scores = self.bm25.scores(tokenize(query))
        order = _ranks(scores)
        return [i for i in order if scores[i] > 0]

    def _vector_order(self, query: str) -> list[int]:
        q = self.embedder.embed_query(query)
        return _ranks(self.vectors @ q)

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        bm25_order = self._bm25_order(query) if mode in ("hybrid", "bm25") else []
        vector_order = self._vector_order(query) if mode in ("hybrid", "vector") else []
        bm25_rank = {i: r for r, i in enumerate(bm25_order, start=1)}
        vec_rank = {i: r for r, i in enumerate(vector_order, start=1)}
        fused: dict[int, float] = {}
        for ranks in (bm25_rank, vec_rank):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r)
        order = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [Hit(self.chunks[i], round(fused[i], 6), bm25_rank.get(i), vec_rank.get(i)) for i in order]

    def get(self, chunk_id: str) -> Chunk | None:
        return self.by_id.get(chunk_id)


def format_excerpts(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.id}] ({h.chunk.section}) {h.chunk.text}" for h in hits)
