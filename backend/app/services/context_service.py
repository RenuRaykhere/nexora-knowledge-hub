from __future__ import annotations

from backend.app.models.domain import AssembledContext, ContextBlock, RetrievedChunk
from backend.app.utils.text import estimate_tokens, jaccard_similarity

PROMPT_OVERHEAD_TOKENS = 30  # delimiter tags and source attribute per block


class ContextBuilder:
    """Selects ranked chunks into a bounded, de-duplicated, clearly delimited context."""

    def __init__(self, max_chunks: int, max_tokens: int, dedup_threshold: float) -> None:
        self.max_chunks = max_chunks
        self.max_tokens = max_tokens
        self.dedup_threshold = dedup_threshold

    def build(self, ranked: list[RetrievedChunk]) -> AssembledContext:
        selected: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        duplicates = 0
        over_budget = 0
        tokens_used = 0

        for chunk in ranked:
            if len(selected) >= self.max_chunks:
                break
            if chunk.chunk_id in seen_ids:
                duplicates += 1
                continue
            if any(jaccard_similarity(chunk.text, kept.text) >= self.dedup_threshold for kept in selected):
                duplicates += 1
                continue
            cost = estimate_tokens(chunk.text) + PROMPT_OVERHEAD_TOKENS
            if tokens_used + cost > self.max_tokens:
                over_budget += 1
                continue
            selected.append(chunk)
            seen_ids.add(chunk.chunk_id)
            tokens_used += cost

        blocks = [
            ContextBlock(
                index=i,
                chunk_id=c.chunk_id,
                document_id=str(c.metadata.get("document_id", "")),
                document_name=c.document_name,
                page_number=c.page_number,
                text=c.text,
                retrieval_score=c.retrieval_score,
                rerank_score=c.rerank_score,
                department=c.metadata.get("department") or None,
                category=c.metadata.get("category") or None,
            )
            for i, c in enumerate(selected, start=1)
        ]
        return AssembledContext(
            blocks=blocks, estimated_tokens=tokens_used, dropped_duplicates=duplicates, dropped_for_budget=over_budget
        )
