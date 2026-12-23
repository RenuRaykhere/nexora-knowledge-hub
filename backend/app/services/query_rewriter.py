from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from backend.app.core.exceptions import LLMUnavailableError
from backend.app.services.memory_service import ConversationMemory
from backend.app.utils.text import tokenize

logger = logging.getLogger(__name__)

REWRITE_SYSTEM_PROMPT = """You rewrite follow-up questions into standalone search queries for a company policy search engine.

Rules:
- Use the conversation only to resolve references such as "it", "that", "the same", "what about".
- Keep the user's intent. Do not answer the question. Do not add facts, numbers or policy details.
- If the latest question is already standalone, return it unchanged.
- Output only the rewritten query on a single line, with no explanation or quotes."""

_FOLLOW_UP_OPENERS = re.compile(r"^\s*(and|also|what about|how about|what if|then|so|but)\b", re.IGNORECASE)
# Case-sensitive so the acronym "IT" (as in IT Security) is not mistaken for the pronoun "it".
_REFERENCES = re.compile(r"\b([Ii]ts?|[Tt]hat|[Tt]his|[Tt]hose|[Tt]hese|[Tt]hey|[Tt]hem|same|above|mentioned|previous)\b")
# Questions with this few content words rarely stand alone ("What is the maximum limit?").
_MIN_STANDALONE_CONTENT_TOKENS = 3


@dataclass(slots=True)
class RewriteResult:
    query: str
    rewritten: bool
    method: str  # none | llm | heuristic


class QueryRewriter:
    def __init__(self, llm, enabled: bool = True) -> None:
        self.llm = llm
        self.enabled = enabled

    @staticmethod
    def looks_like_follow_up(query: str) -> bool:
        content_tokens = tokenize(query)
        return bool(_FOLLOW_UP_OPENERS.search(query) or _REFERENCES.search(query)) or len(content_tokens) < _MIN_STANDALONE_CONTENT_TOKENS

    def rewrite(self, query: str, memory: ConversationMemory) -> RewriteResult:
        if not self.enabled or memory.is_empty:
            return RewriteResult(query=query, rewritten=False, method="none")

        if self.llm is not None and self.llm.enabled:
            try:
                rewritten = self._rewrite_with_llm(query, memory)
                if rewritten:
                    changed = rewritten.strip().lower() != query.strip().lower()
                    return RewriteResult(query=rewritten, rewritten=changed, method="llm")
            except LLMUnavailableError:
                logger.info("LLM unavailable for query rewriting; using heuristic")

        return self._heuristic(query, memory)

    def _rewrite_with_llm(self, query: str, memory: ConversationMemory) -> str | None:
        history = "\n".join(f"{t.role.title()}: {t.content}" for t in memory.turns)
        prompt = f"Conversation so far:\n{history}\n\nLatest question: {query}\n\nStandalone query:"
        output = self.llm.complete(REWRITE_SYSTEM_PROMPT, prompt, temperature=0.0, max_tokens=80)
        line = output.strip().splitlines()[0].strip().strip('"').strip() if output.strip() else ""
        if not line or len(line) > 300:
            return None
        return line

    def _heuristic(self, query: str, memory: ConversationMemory) -> RewriteResult:
        """Fallback: if the question looks like a follow-up, anchor it to the previous retrieval query."""
        previous = memory.last_retrieval_query
        if not previous or not self.looks_like_follow_up(query):
            return RewriteResult(query=query, rewritten=False, method="heuristic")
        combined = f"{query.rstrip('?')} - regarding: {previous}"
        return RewriteResult(query=combined, rewritten=True, method="heuristic")
