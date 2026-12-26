import json
from pathlib import Path

import pytest

from price_agent.retrieval import retrieve

GOLDEN = Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl"
SOURCES = {
    "rag-01": "price_tiers", "rag-02": "price_tiers", "rag-03": "returns", "rag-04": "returns",
    "rag-05": "warranty", "rag-06": "warranty", "rag-07": "trade_in", "rag-08": "review_policy",
    "rag-09": "model_card", "rag-10": "privacy", "rag-11": "returns_ar", "rag-12": "warranty_ar",
    "rag-13": "price_tiers_ar", "rag-14": "trade_in_ar", "rag-15": "warranty_ar",
}
QUESTIONS = {r["id"]: r["question"] for r in map(json.loads, GOLDEN.read_text(encoding="utf-8").splitlines())}


@pytest.mark.parametrize("row_id", SOURCES)
def test_the_right_document_comes_first(row_id):
    assert SOURCES[row_id] in retrieve(QUESTIONS[row_id], 1)[0].source
