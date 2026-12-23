from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    EMPLOYEE = "employee"
    ADMIN = "admin"


class DocumentStatus(str, Enum):
    INDEXED = "indexed"
    FAILED = "failed"
    EMPTY = "empty"
    DUPLICATE = "duplicate"


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    LLM_UNAVAILABLE = "llm_unavailable"


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    semantic_score: float | None = None
    semantic_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None

    @property
    def document_name(self) -> str:
        return str(self.metadata.get("document_name", "unknown"))

    @property
    def page_number(self) -> int | None:
        page = self.metadata.get("page_number")
        return int(page) if isinstance(page, (int, float)) and page > 0 else None

    @property
    def retrieval_score(self) -> float | None:
        if self.fusion_score is not None:
            return self.fusion_score
        if self.semantic_score is not None:
            return self.semantic_score
        return self.bm25_score


@dataclass(slots=True)
class ContextBlock:
    index: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    text: str
    retrieval_score: float | None
    rerank_score: float | None
    department: str | None = None
    category: str | None = None


@dataclass(slots=True)
class AssembledContext:
    blocks: list[ContextBlock]
    estimated_tokens: int
    dropped_duplicates: int = 0
    dropped_for_budget: int = 0

    def render(self) -> str:
        parts = []
        for block in self.blocks:
            page = f", page {block.page_number}" if block.page_number else ""
            parts.append(
                f'<document index="{block.index}" source="{block.document_name}{page}">\n'
                f"{block.text}\n"
                f"</document>"
            )
        return "\n\n".join(parts)


@dataclass(slots=True)
class Citation:
    index: int
    document_id: str
    document_name: str
    page_number: int | None
    chunk_id: str
    snippet: str
    rerank_score: float | None


@dataclass(slots=True)
class ConversationTurn:
    role: str
    content: str


@dataclass(slots=True)
class RetrievalDiagnostics:
    strategy: str
    original_query: str
    retrieval_query: str
    query_rewritten: bool
    rewrite_method: str
    semantic_candidates: int = 0
    bm25_candidates: int = 0
    fused_candidates: int = 0
    reranked: bool = False
    context_chunks: int = 0
    top_rerank_score: float | None = None
    top_semantic_score: float | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GroundingReport:
    citation_markers_found: int
    invalid_citation_markers: list[int]
    unsupported_numbers: list[str]
    sentence_support_ratio: float
    passed: bool


@dataclass(slots=True)
class RAGAnswer:
    answer: str
    status: AnswerStatus
    sources: list[Citation]
    diagnostics: RetrievalDiagnostics
    grounding: GroundingReport | None
    confidence: float | None
