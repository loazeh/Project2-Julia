"""Retrieval over the bilingual knowledge base in knowledge/*.md.

TF-IDF on character n-grams: it handles Arabic prefixes and suffixes without a language tool, runs in about a
millisecond, and needs no embedding model next to the LLM.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .guardrails import normalise

KNOWLEDGE = Path(__file__).parent / "knowledge"


@dataclass
class Hit:
    source: str
    text: str
    score: float


class Index:
    def __init__(self, folder: Path = KNOWLEDGE):
        files = sorted(folder.glob("*.md"))
        self.sources = [f.name for f in files]
        self.texts = [f.read_text(encoding="utf-8").strip() for f in files]
        self.vectorizer = TfidfVectorizer(
            preprocessor=lambda t: normalise(t).lower(), analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, question: str, k: int) -> list:
        scores = (self.matrix @ self.vectorizer.transform([question]).T).toarray().ravel()
        return [Hit(self.sources[i], self.texts[i], float(scores[i])) for i in scores.argsort()[::-1][:k]]


@lru_cache(maxsize=1)
def index() -> Index:
    return Index()


def retrieve(question: str, k: int) -> list:
    return index().search(question, k) if k > 0 else []
