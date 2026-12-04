import io
import json
import re

import boto3
import numpy as np
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

from claimreview.config import DATA_DIR
from claimreview.rag.bm25 import BM25, tokenize
from claimreview.rag.chunker import chunk_markdown
from claimreview.rag.embed import BedrockTitanEmbedder, LsaEmbedder
from claimreview.rag.index import PolicyIndex, format_excerpts

HANDBOOK = (DATA_DIR / "policy" / "handbook.md").read_text()


def test_chunks_have_stable_unique_ids():
    chunks = chunk_markdown(HANDBOOK)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert "meals-1" in ids and "never-reimbursed-1" in ids
    # The "never reimbursed" list stays with its intro sentence.
    never = next(c for c in chunks if c.id == "never-reimbursed-1")
    assert "never pays for" in never.text and "gym" in never.text


def test_every_limit_number_is_in_the_handbook():
    """limits.json drives the rules; the handbook is what people and the model read. They must agree."""
    limits = json.loads((DATA_DIR / "policy" / "limits.json").read_text())
    text = HANDBOOK.replace(",", "")
    numbers = [limits["receipt_required_above_pkr"], limits["late_after_days"], limits["high_severity_ratio"]]
    numbers += list(limits["fx_to_pkr"].values())[1:]
    numbers += [v["amount"] for v in limits["limits_pkr"].values()]
    for n in numbers:
        assert re.search(rf"\b{n}\b", text), f"{n} from limits.json is not in handbook.md"


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The receipts are required") == ["receipt", "requir"]
    assert tokenize("receipt requires") == tokenize("receipts required")
    assert tokenize("PKR 2,500") == ["pkr", "2500"]


def test_bm25_prefers_the_matching_doc():
    bm = BM25([tokenize("hotel night limit"), tokenize("flight economy class")])
    s = bm.scores(tokenize("hotel limit"))
    assert s[0] > s[1] == 0


def test_hybrid_search_finds_the_right_section():
    index = PolicyIndex.from_markdown(DATA_DIR / "policy" / "handbook.md")
    hits = index.search("Can I claim my gym membership?", k=3)
    assert "never-reimbursed-1" in [h.chunk.id for h in hits]
    top = index.search("hotel cost per night", k=1)[0]
    assert top.chunk.id == "lodging-1"
    assert top.bm25_rank is not None and top.vector_rank is not None


def test_rrf_score_is_sum_of_reciprocal_ranks():
    index = PolicyIndex.from_markdown(DATA_DIR / "policy" / "handbook.md")
    hit = index.search("nightly hotel limit", k=1)[0]
    expected = sum(1 / (60 + r) for r in (hit.bm25_rank, hit.vector_rank) if r)
    assert abs(hit.score - expected) < 1e-6


def test_format_excerpts_includes_ids():
    index = PolicyIndex.from_markdown(DATA_DIR / "policy" / "handbook.md")
    text = format_excerpts(index.search("meal limit per person", k=2))
    assert text.startswith("[meals-1]")


def test_lsa_vectors_are_unit_length():
    e = LsaEmbedder(dims=4)
    e.fit(["hotel night", "flight seat", "meal lunch dinner", "taxi bus train"])
    v = e.embed(["hotel"])
    assert np.isclose(np.linalg.norm(v[0]), 1.0)


def test_titan_embedder_with_stubber():
    client = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
    payload = json.dumps({"embedding": [0.6, 0.8, 0.0], "inputTextTokenCount": 3}).encode()
    with Stubber(client) as stub:
        stub.add_response(
            "invoke_model",
            {"body": StreamingBody(io.BytesIO(payload), len(payload)), "contentType": "application/json"},
            {"modelId": "amazon.titan-embed-text-v2:0", "contentType": "application/json", "accept": "application/json", "body": ANY},
        )
        vec = BedrockTitanEmbedder(client=client).embed(["hotel limit"])
    assert vec.shape == (1, 3)
    assert np.isclose(vec[0, 1], 0.8)
