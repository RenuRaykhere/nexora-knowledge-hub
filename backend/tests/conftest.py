from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.container import build_container  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.tests.fakes import FakeEmbedder, FakeLLM, FakeReranker  # noqa: E402
from scripts.create_sample_documents import generate  # noqa: E402

ADMIN = ("test-admin", "admin-password-123")
EMPLOYEE = ("test-employee", "employee-password-123")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        documents_dir=tmp_path / "documents",
        vector_store_dir=tmp_path / "vector_store",
        index_dir=tmp_path / "indexes",
        database_path=tmp_path / "db" / "test.db",
        metadata_mapping_path=PROJECT_ROOT / "config" / "metadata_mapping.json",
        embedding_model="fake-embedder",
        jwt_secret_key="test-secret-key-that-is-long-enough-123456",
        bootstrap_admin_username=ADMIN[0],
        bootstrap_admin_password=ADMIN[1],
        bootstrap_employee_username=EMPLOYEE[0],
        bootstrap_employee_password=EMPLOYEE[1],
        min_rerank_score=0.0,
        llm_provider="none",
        auto_ingest_on_startup=False,
        auth_enabled=True,
    )


@pytest.fixture
def sample_docs(settings: Settings) -> Path:
    generate(settings.documents_dir, overwrite=True)
    return settings.documents_dir


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def container(settings: Settings, fake_llm: FakeLLM):
    return build_container(settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=fake_llm)


@pytest.fixture
def indexed_container(container, sample_docs):
    summary = container.ingestion.run(trigger="test")
    assert summary.failed == 0, summary.documents
    return container
