from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

from backend.app.core.config import RetrievalStrategy, Settings
from backend.app.core.exceptions import LLMUnavailableError, ModelLoadError
from backend.app.models.domain import (
    AnswerStatus,
    AssembledContext,
    RAGAnswer,
    RetrievalDiagnostics,
    RetrievedChunk,
)
from backend.app.services.citation_service import CitationService
from backend.app.services.context_service import ContextBuilder
from backend.app.services.generation_service import INSUFFICIENT_INFORMATION_MESSAGE, GenerationService
from backend.app.services.hybrid_search_service import HybridSearchService
from backend.app.services.memory_service import ConversationMemory
from backend.app.services.query_rewriter import QueryRewriter
from backend.app.services.reranking_service import CrossEncoderReranker
from backend.app.services.vector_store_service import SearchFilters
from backend.app.utils.text import truncate
from backend.app.utils.timing import timed

logger = logging.getLogger(__name__)

DIAGNOSTIC_CANDIDATES = 10


@dataclass(slots=True)
class RetrievalOptions:
    strategy: RetrievalStrategy
    use_reranker: bool
    filters: SearchFilters = field(default_factory=SearchFilters)
    final_chunks: int | None = None


@dataclass(slots=True)
class RetrievalOutcome:
    ranked: list[RetrievedChunk]
    relevant: list[RetrievedChunk]
    context: AssembledContext
    diagnostics: RetrievalDiagnostics


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        search: HybridSearchService,
        reranker: CrossEncoderReranker | None,
        context_builder: ContextBuilder,
        rewriter: QueryRewriter,
        generator: GenerationService,
        citations: CitationService,
    ) -> None:
        self.settings = settings
        self.search = search
        self.reranker = reranker
        self.context_builder = context_builder
        self.rewriter = rewriter
        self.generator = generator
        self.citations = citations

    def default_options(self) -> RetrievalOptions:
        return RetrievalOptions(
            strategy=self.settings.retrieval_strategy,
            use_reranker=self.settings.reranker_enabled,
        )

    def retrieve(self, query: str, options: RetrievalOptions, memory: ConversationMemory | None = None) -> RetrievalOutcome:
        timings: dict[str, float] = {}
        memory = memory or ConversationMemory(turns=[], last_retrieval_query=None)

        with timed(timings, "rewrite"):
            rewrite = self.rewriter.rewrite(query, memory)
        retrieval_query = rewrite.query

        diagnostics = RetrievalDiagnostics(
            strategy=options.strategy.value,
            original_query=query,
            retrieval_query=retrieval_query,
            query_rewritten=rewrite.rewritten,
            rewrite_method=rewrite.method,
            filters=options.filters.as_dict(),
        )

        candidate_limit = self.settings.rerank_candidates if options.use_reranker else None
        with timed(timings, "retrieval"):
            result = self.search.search(retrieval_query, options.strategy, options.filters, candidate_limit)
        diagnostics.semantic_candidates = len(result.semantic_hits)
        diagnostics.bm25_candidates = len(result.bm25_hits)
        diagnostics.fused_candidates = len(result.candidates)
        if result.semantic_hits:
            diagnostics.top_semantic_score = result.semantic_hits[0].semantic_score

        ranked = result.candidates
        if options.use_reranker and self.reranker is not None and ranked:
            try:
                with timed(timings, "rerank"):
                    ranked = self.reranker.rerank(retrieval_query, ranked)
                diagnostics.reranked = True
                diagnostics.top_rerank_score = ranked[0].rerank_score
            except ModelLoadError as exc:
                logger.warning("Reranker unavailable; continuing with fused ranking", extra={"error": str(exc)})

        relevant = [c for c in ranked if self._passes_relevance(c, diagnostics.reranked)]
        context_builder = self.context_builder
        if options.final_chunks:
            context_builder = ContextBuilder(options.final_chunks, context_builder.max_tokens, context_builder.dedup_threshold)
        context = context_builder.build(relevant)
        diagnostics.context_chunks = len(context.blocks)
        diagnostics.timings_ms = timings
        diagnostics.candidates = [self._candidate_view(c, context) for c in ranked[:DIAGNOSTIC_CANDIDATES]]
        return RetrievalOutcome(ranked=ranked, relevant=relevant, context=context, diagnostics=diagnostics)

    def answer(self, query: str, options: RetrievalOptions, memory: ConversationMemory | None = None) -> RAGAnswer:
        started = time.perf_counter()
        outcome = self.retrieve(query, options, memory)
        diagnostics = outcome.diagnostics
        context = outcome.context

        if not context.blocks:
            diagnostics.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 2)
            return RAGAnswer(
                answer=INSUFFICIENT_INFORMATION_MESSAGE,
                status=AnswerStatus.INSUFFICIENT_CONTEXT,
                sources=[],
                diagnostics=diagnostics,
                grounding=None,
                confidence=None,
            )

        try:
            with timed(diagnostics.timings_ms, "generation"):
                raw_answer = self.generator.generate(query, diagnostics.retrieval_query, context)
        except LLMUnavailableError as exc:
            diagnostics.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 2)
            return self._excerpt_answer(context, diagnostics, str(exc))

        result = self.citations.process(raw_answer, context)
        status = AnswerStatus.ANSWERED if result.citations else AnswerStatus.INSUFFICIENT_CONTEXT
        diagnostics.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 2)
        return RAGAnswer(
            answer=result.answer,
            status=status,
            sources=result.citations,
            diagnostics=diagnostics,
            grounding=result.grounding,
            confidence=self._confidence(outcome) if result.citations else None,
        )

    def _passes_relevance(self, chunk: RetrievedChunk, reranked: bool) -> bool:
        if reranked:
            return chunk.rerank_score is not None and chunk.rerank_score >= self.settings.min_rerank_score
        if chunk.semantic_score is not None:
            return chunk.semantic_score >= self.settings.min_semantic_similarity
        # BM25-only hits have no calibrated scale; any positive keyword score is accepted.
        return (chunk.bm25_score or 0) > 0

    def _confidence(self, outcome: RetrievalOutcome) -> float | None:
        """Retrieval relevance indicator in [0, 1]. Not a measure of answer correctness."""
        top = outcome.relevant[0] if outcome.relevant else None
        if top is None:
            return None
        if top.rerank_score is not None:
            return round(1 / (1 + math.exp(-top.rerank_score)), 3)
        if top.semantic_score is not None:
            return round(max(0.0, min(1.0, top.semantic_score)), 3)
        return None

    @staticmethod
    def _candidate_view(chunk: RetrievedChunk, context: AssembledContext) -> dict:
        in_context = any(b.chunk_id == chunk.chunk_id for b in context.blocks)
        return {
            "chunk_id": chunk.chunk_id,
            "document_name": chunk.document_name,
            "page_number": chunk.page_number,
            "semantic_score": chunk.semantic_score,
            "semantic_rank": chunk.semantic_rank,
            "bm25_score": chunk.bm25_score,
            "bm25_rank": chunk.bm25_rank,
            "fusion_score": chunk.fusion_score,
            "rerank_score": chunk.rerank_score,
            "in_context": in_context,
            "preview": truncate(chunk.text, 160),
        }

    @staticmethod
    def _excerpt_answer(context: AssembledContext, diagnostics: RetrievalDiagnostics, reason: str) -> RAGAnswer:
        lines = [
            "The language model is currently unavailable, so no generated answer could be produced. "
            "These are the most relevant passages from company documents (verbatim excerpts, not a summary):",
            "",
        ]
        for block in context.blocks[:3]:
            page = f", page {block.page_number}" if block.page_number else ""
            lines.append(f"[{block.index}] {block.document_name}{page}: \"{truncate(block.text, 400)}\"")
        citations = [CitationService._to_citation(b) for b in context.blocks[:3]]
        logger.warning("Answered with excerpts because the LLM is unavailable", extra={"reason": reason[:200]})
        return RAGAnswer(
            answer="\n".join(lines),
            status=AnswerStatus.LLM_UNAVAILABLE,
            sources=citations,
            diagnostics=diagnostics,
            grounding=None,
            confidence=None,
        )
