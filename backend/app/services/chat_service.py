from __future__ import annotations

import logging
from dataclasses import asdict

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError, PermissionDeniedError
from backend.app.core.logging import request_id_var
from backend.app.core.security import TokenPayload
from backend.app.models.domain import RAGAnswer, Role
from backend.app.repositories.conversation_repository import ConversationRepository
from backend.app.repositories.metrics_repository import MetricsRepository
from backend.app.services.memory_service import MemoryService
from backend.app.services.rag_pipeline import RAGPipeline, RetrievalOptions
from backend.app.utils.text import truncate

logger = logging.getLogger(__name__)


def access_levels_for(role: Role) -> list[str]:
    return ["employee", "admin"] if role is Role.ADMIN else ["employee"]


class ChatService:
    """Conversation-aware question answering: persists turns, applies access filters, records metrics."""

    def __init__(
        self,
        settings: Settings,
        pipeline: RAGPipeline,
        memory: MemoryService,
        conversations: ConversationRepository,
        metrics: MetricsRepository,
    ) -> None:
        self.settings = settings
        self.pipeline = pipeline
        self.memory = memory
        self.conversations = conversations
        self.metrics = metrics

    def owned_conversation(self, conversation_id: str, user: TokenPayload) -> dict:
        conversation = self.conversations.get(conversation_id)
        if conversation is None:
            raise NotFoundError("Conversation not found")
        if conversation["user_id"] != user.user_id:
            raise PermissionDeniedError("This conversation belongs to another user")
        return conversation

    def ask(
        self, user: TokenPayload, query: str, conversation_id: str | None, options: RetrievalOptions
    ) -> tuple[str, int, RAGAnswer]:
        if conversation_id:
            self.owned_conversation(conversation_id, user)
        else:
            conversation_id = self.conversations.create(user.user_id, truncate(query, 60))

        options.filters.access_levels = access_levels_for(user.role)
        memory = self.memory.load(conversation_id)
        result = self.pipeline.answer(query, options, memory)

        self.conversations.add_message(
            conversation_id, "user", query, retrieval_query=result.diagnostics.retrieval_query
        )
        message_id = self.conversations.add_message(
            conversation_id,
            "assistant",
            result.answer,
            status=result.status.value,
            sources=[asdict(s) for s in result.sources],
            diagnostics=asdict(result.diagnostics),
            confidence=result.confidence,
        )

        timings = result.diagnostics.timings_ms
        self.metrics.record_query(
            request_id=request_id_var.get(),
            strategy=result.diagnostics.strategy,
            reranked=result.diagnostics.reranked,
            status=result.status.value,
            context_chunks=result.diagnostics.context_chunks,
            timings_ms=timings,
        )
        log_extra = {
            "status": result.status.value,
            "strategy": result.diagnostics.strategy,
            "retrieved_chunks": result.diagnostics.fused_candidates,
            "context_chunks": result.diagnostics.context_chunks,
            "query_rewritten": result.diagnostics.query_rewritten,
            **{f"{k}_ms": v for k, v in timings.items()},
        }
        if self.settings.log_queries:
            log_extra["query"] = query
        logger.info("Chat answered", extra=log_extra)
        return conversation_id, message_id, result
