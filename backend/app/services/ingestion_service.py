from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.app.core.exceptions import (
    DocumentLoadError,
    EmptyDocumentError,
    IngestionInProgressError,
    KnowledgeAssistantError,
    NotFoundError,
)
from backend.app.models.domain import DocumentStatus
from backend.app.repositories.document_repository import DocumentRecord, DocumentRepository, IngestionRunRepository
from backend.app.services.bm25_service import BM25Service
from backend.app.services.chunking_service import ChunkingService
from backend.app.services.document_loader import SUPPORTED_TYPES, DocumentLoader, file_type_for
from backend.app.services.metadata_service import MetadataResolver
from backend.app.services.vector_store_service import VectorStore
from backend.app.utils.clock import utc_now_iso
from backend.app.utils.hashing import document_id_for, sha256_file

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FileOutcome:
    document_name: str
    source_path: str
    action: str  # processed | skipped | duplicate | failed | removed
    chunks: int = 0
    detail: str | None = None


@dataclass(slots=True)
class IngestionSummary:
    discovered: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    removed: int = 0
    chunks_generated: int = 0
    duration_ms: float = 0.0
    documents: list[FileOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IngestionService:
    def __init__(
        self,
        documents_dir: Path,
        loader: DocumentLoader,
        chunker: ChunkingService,
        embedder,
        vector_store: VectorStore,
        bm25: BM25Service,
        metadata_resolver: MetadataResolver,
        documents: DocumentRepository,
        runs: IngestionRunRepository,
    ) -> None:
        self.documents_dir = documents_dir
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25 = bm25
        self.metadata_resolver = metadata_resolver
        self.documents = documents
        self.runs = runs
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._lock.locked()

    def discover(self) -> list[Path]:
        if not self.documents_dir.exists():
            return []
        files = []
        for path in sorted(self.documents_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_TYPES:
                continue
            if path.name.startswith((".", "~$")):
                continue
            files.append(path)
        return files

    def run(self, trigger: str = "manual", force: bool = False) -> IngestionSummary:
        if not self._lock.acquire(blocking=False):
            raise IngestionInProgressError("An ingestion run is already in progress")
        started = time.perf_counter()
        run_id = self.runs.start(trigger)
        summary = IngestionSummary()
        try:
            files = self.discover()
            summary.discovered = len(files)
            seen_ids: set[str] = set()
            for path in files:
                outcome = self._ingest_file(path, force=force)
                seen_ids.add(document_id_for(self._relative(path)))
                summary.documents.append(outcome)
                if outcome.action == "processed":
                    summary.processed += 1
                    summary.chunks_generated += outcome.chunks
                elif outcome.action == "failed":
                    summary.failed += 1
                else:
                    summary.skipped += 1

            for record in self.documents.list():
                if record.document_id not in seen_ids:
                    self.vector_store.delete_document(record.document_id)
                    self.documents.delete(record.document_id)
                    summary.removed += 1
                    summary.documents.append(
                        FileOutcome(record.document_name, record.source_path, "removed", detail="file no longer present")
                    )

            if summary.processed or summary.removed or summary.failed or not self.bm25.is_ready:
                self.bm25.rebuild_from(self.vector_store)
        finally:
            summary.duration_ms = round((time.perf_counter() - started) * 1000, 1)
            self.runs.finish(run_id, summary.to_dict())
            self._lock.release()

        logger.info(
            "Ingestion finished",
            extra={k: v for k, v in summary.to_dict().items() if k != "documents"},
        )
        return summary

    def delete_document(self, document_id: str) -> DocumentRecord:
        record = self.documents.get(document_id)
        if record is None:
            raise NotFoundError(f"Document {document_id} not found")
        with self._lock:
            path = (self.documents_dir / record.source_path).resolve()
            if path.is_relative_to(self.documents_dir.resolve()) and path.exists():
                path.unlink()
            self.vector_store.delete_document(document_id)
            self.documents.delete(document_id)
            self.bm25.rebuild_from(self.vector_store)
        logger.info("Document deleted", extra={"document_id": document_id})
        return record

    def _relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.documents_dir.resolve()).as_posix()

    def _ingest_file(self, path: Path, force: bool) -> FileOutcome:
        relative = self._relative(path)
        document_id = document_id_for(relative)
        name = path.name
        try:
            content_hash = sha256_file(path)
        except OSError as exc:
            return FileOutcome(name, relative, "failed", detail=f"unreadable: {exc}")

        existing = self.documents.get(document_id)
        if existing and existing.content_sha256 == content_hash and not force:
            still_duplicate = (
                existing.status == DocumentStatus.DUPLICATE.value
                and self.documents.find_indexed_by_hash(content_hash, document_id) is not None
            )
            if existing.status in (DocumentStatus.INDEXED.value, DocumentStatus.EMPTY.value) or still_duplicate:
                return FileOutcome(name, relative, "skipped", existing.chunk_count, "unchanged")

        resolved = self.metadata_resolver.resolve(relative)
        record = DocumentRecord(
            document_id=document_id,
            document_name=name,
            source_path=relative,
            file_type=file_type_for(path),
            content_sha256=content_hash,
            size_bytes=path.stat().st_size,
            department=resolved.department,
            category=resolved.category,
            access_level=resolved.access_level,
            status=DocumentStatus.INDEXED.value,
        )

        original = self.documents.find_indexed_by_hash(content_hash, document_id)
        if original is not None:
            self.vector_store.delete_document(document_id)
            record.status = DocumentStatus.DUPLICATE.value
            record.duplicate_of = original.document_id
            self.documents.upsert(record)
            return FileOutcome(name, relative, "duplicate", detail=f"same content as {original.document_name}")

        try:
            pages = self.loader.load(path)
            ingested_at = utc_now_iso()
            base_metadata = {
                "document_id": document_id,
                "document_name": name,
                "file_type": record.file_type,
                "department": resolved.department or "",
                "category": resolved.category or "",
                "access_level": resolved.access_level,
                "source_path": relative,
                "content_sha256": content_hash,
                "ingestion_timestamp": ingested_at,
            }
            chunks = self.chunker.split(pages, base_metadata)
            embeddings = self.embedder.embed_documents([c.text for c in chunks])
            self.vector_store.delete_document(document_id)
            self.vector_store.upsert(chunks, embeddings)
        except EmptyDocumentError as exc:
            self.vector_store.delete_document(document_id)
            record.status, record.error, record.chunk_count = DocumentStatus.EMPTY.value, str(exc), 0
            self.documents.upsert(record)
            return FileOutcome(name, relative, "failed", detail=str(exc))
        except (DocumentLoadError, KnowledgeAssistantError) as exc:
            self.vector_store.delete_document(document_id)
            record.status, record.error, record.chunk_count = DocumentStatus.FAILED.value, str(exc), 0
            self.documents.upsert(record)
            logger.warning("Document failed to ingest", extra={"document": relative, "error": str(exc)})
            return FileOutcome(name, relative, "failed", detail=str(exc))

        record.chunk_count = len(chunks)
        record.page_count = len({p.metadata.get("page_number") for p in pages if p.metadata.get("page_number")}) or None
        record.indexed_at = ingested_at
        record.error = None
        self.documents.upsert(record)
        action_detail = "updated" if existing else "new"
        return FileOutcome(name, relative, "processed", len(chunks), action_detail)
