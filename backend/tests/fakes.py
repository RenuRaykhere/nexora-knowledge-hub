"""Deterministic stand-ins for model-backed components, so tests run offline and fast."""
from __future__ import annotations

import hashlib
import math

from backend.app.core.exceptions import LLMUnavailableError
from backend.app.services.bm25_service import bm25_tokens


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts sharing words get high cosine similarity."""

    model_name = "fake-embedder"
    is_loaded = True
    dimension = 256

    def __init__(self) -> None:
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for token in bm25_tokens(text):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeReranker:
    """Scores by query-term overlap; returns logits in roughly the ms-marco range."""

    is_loaded = True
    load_error = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(bm25_tokens(query))
        scores = []
        for passage in passages:
            p = set(bm25_tokens(passage))
            overlap = len(q & p) / len(q) if q else 0.0
            scores.append(round(overlap * 16 - 8, 4))
        return scores

    def rerank(self, query, candidates, top_n=None):
        for c, s in zip(candidates, self.score(query, [c.text for c in candidates])):
            c.rerank_score = s
        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)
        return ranked[:top_n] if top_n else ranked


class FakeLLM:
    """Returns a scripted answer. `responses` can be a string, a callable(system, user) or an exception."""

    def __init__(self, response="Employees receive 18 days of annual paid leave per calendar year [1].",
                 rewrite: str | None = None, enabled: bool = True) -> None:
        self.response = response
        self.rewrite = rewrite
        self.enabled = enabled
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str, **_) -> str:
        self.prompts.append((system_prompt, user_prompt))
        if "standalone" in system_prompt.lower():
            if self.rewrite is None:
                raise LLMUnavailableError("no rewrite scripted")
            return self.rewrite
        if isinstance(self.response, Exception):
            raise self.response
        if callable(self.response):
            return self.response(system_prompt, user_prompt)
        return self.response

    def health(self) -> dict:
        return {"provider": "fake", "model": "fake", "status": "ok"}
