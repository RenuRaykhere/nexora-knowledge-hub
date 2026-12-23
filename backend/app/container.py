from __future__ import annotations

import logging
from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.core.security import TokenService
from backend.app.models.domain import Role
from backend.app.repositories.conversation_repository import ConversationRepository
from backend.app.repositories.database import Database
from backend.app.repositories.document_repository import DocumentRepository, IngestionRunRepository
from backend.app.repositories.metrics_repository import MetricsRepository
from backend.app.repositories.user_repository import UserRepository
from backend.app.services.auth_service import AuthService
from backend.app.services.bm25_service import BM25Service
from backend.app.services.chat_service import ChatService
from backend.app.services.chunking_service import ChunkingService
from backend.app.services.citation_service import CitationService
from backend.app.services.context_service import ContextBuilder
from backend.app.services.document_loader import DocumentLoader
from backend.app.services.document_service import DocumentService
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.generation_service import GenerationService
from backend.app.services.hybrid_search_service import HybridSearchService
from backend.app.services.ingestion_service import IngestionService
from backend.app.services.llm_service import LLMClient
from backend.app.services.memory_service import MemoryService
from backend.app.services.metadata_service import MetadataResolver
from backend.app.services.query_rewriter import QueryRewriter
from backend.app.services.rag_pipeline import RAGPipeline
from backend.app.services.reranking_service import CrossEncoderReranker
from backend.app.services.vector_store_service import ChromaVectorStore, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    db: Database
    users: UserRepository
    documents: DocumentRepository
    runs: IngestionRunRepository
    conversations: ConversationRepository
    metrics: MetricsRepository
    embedder: EmbeddingService
    reranker: CrossEncoderReranker | None
    llm: LLMClient
    vector_store: VectorStore
    bm25: BM25Service
    metadata_resolver: MetadataResolver
    ingestion: IngestionService
    document_service: DocumentService
    pipeline: RAGPipeline
    chat: ChatService
    auth: AuthService
    local_user_id: int | None = None


def build_container(
    settings: Settings,
    *,
    embedder=None,
    reranker=None,
    llm=None,
    vector_store: VectorStore | None = None,
) -> Container:
    """Wire services from settings. Model-backed components can be injected (tests use fakes)."""
    settings.ensure_directories()
    db = Database(settings.database_path)
    users = UserRepository(db)
    documents = DocumentRepository(db)
    runs = IngestionRunRepository(db)
    conversations = ConversationRepository(db)
    metrics = MetricsRepository(db)

    embedder = embedder or EmbeddingService(
        settings.embedding_model,
        device=settings.model_device,
        batch_size=settings.embedding_batch_size,
        query_instruction=settings.embedding_query_instruction,
    )
    if reranker is None and settings.reranker_enabled:
        reranker = CrossEncoderReranker(
            settings.reranker_model, device=settings.model_device, window_chars=settings.rerank_window_chars
        )
    llm = llm or LLMClient(settings)
    vector_store = vector_store or ChromaVectorStore(
        settings.vector_store_dir, settings.chroma_collection, settings.embedding_model
    )
    bm25 = BM25Service(settings.index_dir)
    bm25_source = bm25.load_or_rebuild(vector_store)
    logger.info("BM25 index ready", extra={"source": bm25_source, "chunks": bm25.size})

    metadata_resolver = MetadataResolver(settings.metadata_mapping_path)
    ingestion = IngestionService(
        documents_dir=settings.documents_dir,
        loader=DocumentLoader(),
        chunker=ChunkingService(settings.chunk_size, settings.chunk_overlap),
        embedder=embedder,
        vector_store=vector_store,
        bm25=bm25,
        metadata_resolver=metadata_resolver,
        documents=documents,
        runs=runs,
    )
    search = HybridSearchService(
        embedder, vector_store, bm25, settings.semantic_top_k, settings.bm25_top_k, settings.rrf_k
    )
    pipeline = RAGPipeline(
        settings=settings,
        search=search,
        reranker=reranker,
        context_builder=ContextBuilder(
            settings.final_context_chunks, settings.context_max_tokens, settings.context_dedup_threshold
        ),
        rewriter=QueryRewriter(llm, enabled=settings.query_rewrite_enabled),
        generator=GenerationService(llm),
        citations=CitationService(),
    )
    memory = MemoryService(conversations, settings.history_max_turns)
    chat = ChatService(settings, pipeline, memory, conversations, metrics)
    tokens = TokenService(
        settings.jwt_secret_key.get_secret_value(), settings.jwt_algorithm, settings.access_token_expire_minutes
    )
    auth = AuthService(users, tokens)
    auth.ensure_user(
        settings.bootstrap_admin_username,
        settings.bootstrap_admin_password.get_secret_value() if settings.bootstrap_admin_password else None,
        Role.ADMIN,
    )
    auth.ensure_user(
        settings.bootstrap_employee_username,
        settings.bootstrap_employee_password.get_secret_value() if settings.bootstrap_employee_password else None,
        Role.EMPLOYEE,
    )
    local_user_id = auth.ensure_local_user() if not settings.auth_enabled else None
    return Container(
        settings=settings, db=db, users=users, documents=documents, runs=runs, conversations=conversations,
        metrics=metrics, embedder=embedder, reranker=reranker, llm=llm, vector_store=vector_store, bm25=bm25,
        metadata_resolver=metadata_resolver, ingestion=ingestion,
        document_service=DocumentService(settings, ingestion, metadata_resolver),
        pipeline=pipeline, chat=chat, auth=auth, local_user_id=local_user_id,
    )
