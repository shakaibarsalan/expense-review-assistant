"""Embedders for the vector half of hybrid search.

- LsaEmbedder: TF-IDF plus a truncated SVD fitted on the handbook. Runs
  offline with numpy only, so tests and CI need no model download or account.
  It is the default and the one the recall numbers in the README use.
- FastEmbedEmbedder: BAAI/bge-small-en-v1.5 through fastembed (ONNX, CPU).
  Optional (`pip install fastembed`); downloads about 70 MB on first use.
- BedrockTitanEmbedder: Amazon Titan Text Embeddings v2 through Bedrock
  InvokeModel. Tested with botocore's Stubber, not against a live account.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any, Protocol

import numpy as np

from .bm25 import tokenize


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class LsaEmbedder:
    name = "lsa"

    def __init__(self, dims: int = 48):
        self.dims = dims
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.components: np.ndarray | None = None

    def _tfidf(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), len(self.vocab)))
        for i, text in enumerate(texts):
            for term, count in Counter(tokenize(text)).items():
                j = self.vocab.get(term)
                if j is not None:
                    m[i, j] = 1 + math.log(count)
        return m * self.idf

    def fit(self, texts: list[str]) -> None:
        docs = [tokenize(t) for t in texts]
        terms = sorted({t for d in docs for t in d})
        self.vocab = {t: i for i, t in enumerate(terms)}
        df = np.zeros(len(terms))
        for d in docs:
            for t in set(d):
                df[self.vocab[t]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1
        m = _normalize(self._tfidf(texts))
        _, _, vt = np.linalg.svd(m, full_matrices=False)
        k = min(self.dims, vt.shape[0])
        self.components = vt[:k].T  # (vocab, k)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.components is None:
            raise RuntimeError("LsaEmbedder.fit() must run first")
        return _normalize(_normalize(self._tfidf(texts)) @ self.components)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class FastEmbedEmbedder:
    name = "bge-small"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name)

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self.model.embed(texts)), dtype=float))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models expect an instruction prefix on queries; query_embed adds it.
        return _normalize(np.array(list(self.model.query_embed([text])), dtype=float))[0]


class BedrockTitanEmbedder:
    name = "titan-v2"

    def __init__(self, client: Any = None, region: str | None = None, model_id: str = "amazon.titan-embed-text-v2:0", dims: int = 256):
        if client is None:
            import boto3

            client = boto3.client("bedrock-runtime", region_name=region)
        self.client = client
        self.model_id = model_id
        self.dims = dims

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            resp = self.client.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({"inputText": text, "dimensions": self.dims, "normalize": True}),
            )
            vectors.append(json.loads(resp["body"].read())["embedding"])
        return _normalize(np.array(vectors, dtype=float))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
