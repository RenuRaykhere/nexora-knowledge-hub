import pytest

from backend.app.core.config import LLMProvider, Settings
from backend.app.core.exceptions import LLMUnavailableError
from backend.app.services.llm_service import LLMClient


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_groq_uses_groq_endpoint_model_and_key():
    client = LLMClient(_settings(llm_provider="groq", groq_api_key="gsk_test", groq_model="llama-3.1-8b-instant"))
    assert client.provider is LLMProvider.GROQ
    assert client.model == "llama-3.1-8b-instant"
    assert client.openai_base_url == "https://api.groq.com/openai/v1"
    model = client._build(None, None)
    assert model.model_name == "llama-3.1-8b-instant"
    assert str(model.openai_api_base).startswith("https://api.groq.com")


def test_groq_without_key_is_reported_not_faked():
    client = LLMClient(_settings(llm_provider="groq"))
    assert client.health()["status"] == "not_configured"
    assert "GROQ_API_KEY" in client.health()["detail"]
    with pytest.raises(LLMUnavailableError, match="GROQ_API_KEY"):
        client.complete("system", "user")


def test_disabled_provider_raises_and_reports_disabled():
    client = LLMClient(_settings(llm_provider="none"))
    assert not client.enabled
    assert client.health()["status"] == "disabled"
    with pytest.raises(LLMUnavailableError):
        client.complete("system", "user")


def test_ollama_model_comes_from_llm_model():
    client = LLMClient(_settings(llm_provider="ollama", llm_model="llama3.2:3b"))
    assert client.model == "llama3.2:3b"
