from __future__ import annotations

import logging
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from backend.app.core.config import LLMProvider, Settings
from backend.app.core.exceptions import LLMUnavailableError

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin wrapper over LangChain chat models so business logic never depends on a specific provider."""

    def __init__(self, settings: Settings) -> None:
        self.provider = settings.llm_provider
        self.model = settings.groq_model if self.provider is LLMProvider.GROQ else settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.timeout = settings.llm_timeout_seconds
        self.ollama_base_url = settings.ollama_base_url.rstrip("/")
        # Groq exposes an OpenAI-compatible API, so both share the ChatOpenAI integration.
        if self.provider is LLMProvider.GROQ:
            self.openai_base_url = settings.groq_base_url.rstrip("/")
            self._openai_api_key = settings.groq_api_key
            self._key_name = "GROQ_API_KEY"
        else:
            self.openai_base_url = settings.openai_base_url.rstrip("/")
            self._openai_api_key = settings.openai_api_key
            self._key_name = "OPENAI_API_KEY"
        self._chat_model = None

    @property
    def enabled(self) -> bool:
        return self.provider is not LLMProvider.NONE

    def _build(self, temperature: float | None, max_tokens: int | None):
        temp = self.temperature if temperature is None else temperature
        limit = self.max_tokens if max_tokens is None else max_tokens
        if self.provider is LLMProvider.OLLAMA:
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=self.model,
                base_url=self.ollama_base_url,
                temperature=temp,
                num_predict=limit,
                client_kwargs={"timeout": self.timeout},
            )
        if self.provider in (LLMProvider.OPENAI, LLMProvider.GROQ):
            from langchain_openai import ChatOpenAI

            if self._openai_api_key is None or not self._openai_api_key.get_secret_value():
                raise LLMUnavailableError(f"{self._key_name} is not configured")
            return ChatOpenAI(
                model=self.model,
                base_url=self.openai_base_url,
                api_key=self._openai_api_key,
                temperature=temp,
                max_tokens=limit,
                timeout=self.timeout,
                max_retries=1,
            )
        raise LLMUnavailableError("No LLM provider configured (LLM_PROVIDER=none)")

    def complete(self, system_prompt: str, user_prompt: str, *, temperature: float | None = None,
                 max_tokens: int | None = None) -> str:
        model = self._build(temperature, max_tokens)
        try:
            response = model.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        except LLMUnavailableError:
            raise
        except Exception as exc:
            logger.warning("LLM call failed", extra={"provider": self.provider.value, "error": exc.__class__.__name__})
            raise LLMUnavailableError(f"{self.provider.value} model '{self.model}' is unavailable: {exc}") from exc
        content = response.content if isinstance(response.content, str) else str(response.content)
        return content.strip()

    def health(self) -> dict[str, Any]:
        info: dict[str, Any] = {"provider": self.provider.value, "model": self.model}
        if self.provider is LLMProvider.NONE:
            return {**info, "status": "disabled"}
        try:
            if self.provider is LLMProvider.OLLAMA:
                response = httpx.get(f"{self.ollama_base_url}/api/tags", timeout=3)
                response.raise_for_status()
                names = {m.get("name") for m in response.json().get("models", [])}
                available = self.model in names or f"{self.model}:latest" in names
                return {**info, "status": "ok" if available else "model_missing",
                        "detail": None if available else f"Run: ollama pull {self.model}"}
            key = self._openai_api_key.get_secret_value() if self._openai_api_key else ""
            if not key:
                return {**info, "status": "not_configured", "detail": f"{self._key_name} is empty"}
            response = httpx.get(f"{self.openai_base_url}/models", headers={"Authorization": f"Bearer {key}"}, timeout=5)
            return {**info, "status": "ok" if response.status_code == 200 else f"http_{response.status_code}"}
        except httpx.HTTPError as exc:
            return {**info, "status": "unreachable", "detail": exc.__class__.__name__}
