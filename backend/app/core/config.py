from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class RetrievalStrategy(str, Enum):
    SEMANTIC = "semantic"
    BM25 = "bm25"
    HYBRID = "hybrid"


class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    OPENAI = "openai"
    GROQ = "groq"
    NONE = "none"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Nexora Knowledge Hub"
    environment: str = "development"
    log_level: str = "INFO"
    log_queries: bool = False

    # Storage
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    vector_store_dir: Path = PROJECT_ROOT / "data" / "vector_store"
    index_dir: Path = PROJECT_ROOT / "data" / "indexes"
    database_path: Path = PROJECT_ROOT / "data" / "database" / "nexora.db"
    metadata_mapping_path: Path = PROJECT_ROOT / "config" / "metadata_mapping.json"
    chroma_collection: str = "nexora_knowledge"

    # Ingestion
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=200, ge=0, le=2000)
    auto_ingest_on_startup: bool = True
    max_upload_size_mb: int = Field(default=20, ge=1, le=200)
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")

    # Models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_enabled: bool = True
    rerank_window_chars: int = Field(default=400, ge=0)
    model_device: str = "cpu"

    # Retrieval
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    semantic_top_k: int = Field(default=10, ge=1, le=100)
    bm25_top_k: int = Field(default=10, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=20, ge=1, le=100)
    final_context_chunks: int = Field(default=5, ge=1, le=20)
    min_rerank_score: float = -5.0
    min_semantic_similarity: float = 0.45
    context_max_tokens: int = Field(default=2500, ge=200)
    context_dedup_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    # LLM
    llm_provider: LLMProvider = LLMProvider.OLLAMA
    llm_model: str = "qwen2.5:3b"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=600, ge=32)
    llm_timeout_seconds: float = 120.0
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: SecretStr | None = None
    groq_model: str = "llama-3.1-8b-instant"
    query_rewrite_enabled: bool = True

    # Conversation
    history_max_turns: int = Field(default=6, ge=0, le=50)

    # Security. With AUTH_ENABLED=false there is no login: every request runs as one local
    # user with full rights. Set it to true for multi-user mode with employee/admin roles.
    auth_enabled: bool = True
    jwt_secret_key: SecretStr = SecretStr("")
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 480
    bootstrap_admin_username: str | None = None
    bootstrap_admin_password: SecretStr | None = None
    bootstrap_employee_username: str | None = None
    bootstrap_employee_password: SecretStr | None = None
    cors_origins: list[str] = ["http://localhost:8501"]

    # Frontend
    api_base_url: str = "http://localhost:8000"

    @field_validator("documents_dir", "vector_store_dir", "index_dir", "database_path", "metadata_mapping_path")
    @classmethod
    def _resolve_relative(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        for path in (self.documents_dir, self.vector_store_dir, self.index_dir, self.database_path.parent):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
