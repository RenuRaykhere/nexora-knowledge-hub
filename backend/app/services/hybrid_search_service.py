from __future__ import annotations

import logging
from dataclasses import dataclass

from backend.app.core.config import RetrievalStrategy
from backend.app.models.domain import RetrievedChunk
from backend.app.services.bm25_service import BM25Service
from backend.app.services.vector_store_service import SearchFilters, VectorStore

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(result_lists: list[list[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """RRF(d) = sum over lists of 1 / (k + rank_i(d)). Original per-retriever scores are preserved."""
    merged: dict[str, RetrievedChunk] = {}
    for results in result_lists:
        for rank, hit in enumerate(results, start=1):
            current = merged.get(hit.chunk_id)
            if current is None:
                current = RetrievedChunk(chunk_id=hit.chunk_id, text=hit.text, metadata=hit.metadata, fusion_score=0.0)
                merged[hit.chunk_id] = current
            current.fusion_score = (current.fusion_score or 0.0) + 1.0 / (k + rank)
            if hit.semantic_score is not None:
                current.semantic_score, current.semantic_rank = hit.semantic_score, hit.semantic_rank
            if hit.bm25_score is not None:
                current.bm25_score, current.bm25_rank = hit.bm25_score, hit.bm25_rank
    fused = sorted(merged.values(), key=lambda c: c.fusion_score or 0.0, reverse=True)
    for hit in fused:
        hit.fusion_score = round(hit.fusion_score or 0.0, 6)
    return fused


@dataclass(slots=True)
class HybridSearchResult:
    candidates: list[RetrievedChunk]
    semantic_hits: list[RetrievedChunk]
    bm25_hits: list[RetrievedChunk]


class HybridSearchService:
    def __init__(
        self,
        embedder,
        vector_store: VectorStore,
        bm25: BM25Service,
        semantic_top_k: int,
        bm25_top_k: int,
        rrf_k: int,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25 = bm25
        self.semantic_top_k = semantic_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k

    def semantic_search(self, query: str, top_k: int, filters: SearchFilters | None = None) -> list[RetrievedChunk]:
        embedding = self.embedder.embed_query(query)
        return self.vector_store.search(embedding, top_k, filters)

    def keyword_search(self, query: str, top_k: int, filters: SearchFilters | None = None) -> list[RetrievedChunk]:
        return self.bm25.search(query, top_k, filters)

    def search(
        self,
        query: str,
        strategy: RetrievalStrategy,
        filters: SearchFilters | None = None,
        candidate_limit: int | None = None,
    ) -> HybridSearchResult:
        semantic_hits: list[RetrievedChunk] = []
        bm25_hits: list[RetrievedChunk] = []
        semantic_k = max(self.semantic_top_k, candidate_limit or 0)
        bm25_k = max(self.bm25_top_k, candidate_limit or 0)

        if strategy in (RetrievalStrategy.SEMANTIC, RetrievalStrategy.HYBRID):
            semantic_hits = self.semantic_search(query, semantic_k, filters)
        if strategy in (RetrievalStrategy.BM25, RetrievalStrategy.HYBRID):
            bm25_hits = self.keyword_search(query, bm25_k, filters)

        if strategy is RetrievalStrategy.HYBRID:
            candidates = reciprocal_rank_fusion([semantic_hits, bm25_hits], k=self.rrf_k)
        elif strategy is RetrievalStrategy.SEMANTIC:
            candidates = list(semantic_hits)
        else:
            candidates = list(bm25_hits)

        if candidate_limit:
            candidates = candidates[:candidate_limit]
        return HybridSearchResult(candidates=candidates, semantic_hits=semantic_hits, bm25_hits=bm25_hits)
