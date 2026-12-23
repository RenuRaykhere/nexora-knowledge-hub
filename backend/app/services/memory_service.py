from __future__ import annotations

from dataclasses import dataclass

from backend.app.models.domain import ConversationTurn
from backend.app.repositories.conversation_repository import ConversationRepository
from backend.app.utils.text import truncate

ASSISTANT_SNIPPET_CHARS = 400


@dataclass(slots=True)
class ConversationMemory:
    turns: list[ConversationTurn]
    last_retrieval_query: str | None

    @property
    def is_empty(self) -> bool:
        return not self.turns


class MemoryService:
    """Provides a bounded window of recent turns for query interpretation.

    Only the last `max_turns` user/assistant exchanges are returned, and assistant messages are truncated.
    Memory is used to resolve follow-up references; it is never passed to the generator as evidence.
    """

    def __init__(self, conversations: ConversationRepository, max_turns: int) -> None:
        self.conversations = conversations
        self.max_turns = max_turns

    def load(self, conversation_id: str) -> ConversationMemory:
        if self.max_turns == 0:
            return ConversationMemory(turns=[], last_retrieval_query=None)
        messages = self.conversations.messages(conversation_id, limit=self.max_turns * 2)
        turns = []
        last_query = None
        for message in messages:
            content = message["content"]
            if message["role"] == "assistant":
                content = truncate(content, ASSISTANT_SNIPPET_CHARS)
            else:
                last_query = message.get("retrieval_query") or content
            turns.append(ConversationTurn(role=message["role"], content=content))
        return ConversationMemory(turns=turns, last_retrieval_query=last_query)
