from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.app.core.config import RetrievalStrategy


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    username: str
    role: str


class UserInfo(BaseModel):
    user_id: int
    username: str
    role: str


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=64)
    strategy: RetrievalStrategy | None = None
    use_reranker: bool | None = None
    departments: list[str] = Field(default_factory=list, max_length=20)
    categories: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("query")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be blank")
        return value


class SourceSchema(BaseModel):
    index: int
    document_id: str
    document_name: str
    page_number: int | None
    chunk_id: str
    snippet: str
    rerank_score: float | None


class GroundingSchema(BaseModel):
    citation_markers_found: int
    invalid_citation_markers: list[int]
    unsupported_numbers: list[str]
    sentence_support_ratio: float
    passed: bool


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: int
    answer: str
    status: str
    sources: list[SourceSchema]
    retrieval_metadata: dict[str, Any]
    grounding: GroundingSchema | None
    confidence: float | None = Field(
        description="Retrieval relevance indicator (0-1) from the top reranked passage. Not a guarantee of correctness."
    )


class MessageSchema(BaseModel):
    id: int
    role: str
    content: str
    status: str | None = None
    retrieval_query: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: dict[str, Any] | None = None
    confidence: float | None = None
    created_at: str


class ConversationSchema(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int | None = None


class ConversationDetail(ConversationSchema):
    messages: list[MessageSchema]


class FeedbackRequest(BaseModel):
    rating: int = Field(description="1 for helpful, -1 for not helpful")
    comment: str | None = Field(default=None, max_length=1000)

    @field_validator("rating")
    @classmethod
    def _rating(cls, value: int) -> int:
        if value not in (-1, 1):
            raise ValueError("rating must be 1 or -1")
        return value


class DocumentSchema(BaseModel):
    document_id: str
    document_name: str
    source_path: str
    file_type: str
    size_bytes: int
    department: str | None
    category: str | None
    access_level: str
    status: str
    chunk_count: int
    page_count: int | None
    error: str | None
    duplicate_of: str | None
    indexed_at: str | None
    updated_at: str


class IngestionOutcomeSchema(BaseModel):
    document_name: str
    source_path: str
    action: str
    chunks: int
    detail: str | None


class IngestionSummarySchema(BaseModel):
    discovered: int
    processed: int
    skipped: int
    failed: int
    removed: int
    chunks_generated: int
    duration_ms: float
    documents: list[IngestionOutcomeSchema]


class UploadResponse(BaseModel):
    document_name: str
    stored_as: str
    replaced_existing: bool
    ingestion: IngestionSummarySchema


class RetrievalTestRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    strategy: RetrievalStrategy | None = None
    use_reranker: bool | None = None


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str
