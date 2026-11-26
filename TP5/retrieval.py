"""Index des extraits et figures des manuels fictifs."""

import json
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent / "data"


@lru_cache(maxsize=1)
def index():
    records = json.loads((DATA / "manuals.json").read_text(encoding="utf-8"))
    vectorizer = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(f"{r['product']} {r['text']}" for r in records)
    return records, vectorizer, matrix


def retrieve(question: str, limit: int = 3) -> list[dict]:
    records, vectorizer, matrix = index()
    scores = (matrix @ vectorizer.transform([question]).T).toarray().ravel()
    products = {r["product"] for r in records if r["product"].casefold() in question.casefold()}
    candidates = [i for i, record in enumerate(records) if not products or record["product"] in products]
    ranked = sorted(candidates, key=lambda i: -scores[i])
    cutoff = max(0.12, 0.72 * scores[ranked[0]])
    return [
        records[i] for i in ranked
        if scores[i] >= cutoff
    ][:limit]


def cite(records: list[dict]) -> str:
    if not records:
        return "Je ne trouve pas de passage pertinent. Précisez l’appareil et le symptôme."
    return "\n".join(f"- {r['text']} [{r['source']}]" for r in records)
