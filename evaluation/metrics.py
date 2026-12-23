"""Retrieval and answer-quality metrics. Relevance is judged at document level: a retrieved chunk is
relevant when it comes from one of the question's relevant documents."""
from __future__ import annotations

import math
from collections.abc import Sequence


def precision_at_k(retrieved_docs: Sequence[str], relevant: set[str], k: int) -> float:
    top = list(retrieved_docs)[:k]
    return sum(1 for d in top if d in relevant) / k if k else 0.0


def recall_at_k(retrieved_docs: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(list(retrieved_docs)[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved_docs: Sequence[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(retrieved_docs: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(list(retrieved_docs)[:k]) & relevant else 0.0


def mean(values: Sequence[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def percentile(values: Sequence[float], pct: float) -> float | None:
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    index = max(0, math.ceil(pct / 100 * len(data)) - 1)
    return round(data[index], 2)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def contains_all(answer: str, facts: Sequence[str]) -> bool:
    lowered = answer.lower()
    return all(f.lower() in lowered for f in facts)
