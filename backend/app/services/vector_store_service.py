from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.core.exceptions import VectorStoreError
from backend.app.models.domain import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SearchFilters:
    departments: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    access_levels: list[str] = field(default_factory=list)
    document_ids: list[str] = field(default_factory=list)

    def matches(self, metadata: dict[str, Any]) -> bool:
        checks = (
            ("department", self.departments),
            ("category", self.categories),
            ("access_level", self.access_levels),
            ("document_id", self.document_ids),
        )
        return all(not allowed or metadata.get(key) in allowed for key, allowed in checks)

    def as_dict(self) -> dict[str, list[str]]:
        return {k: v for k, v in {
            "departments": self.departments,
            "categories": self.categories,
            "access_levels": self.access_levels,
            "document_ids": self.document_ids,
        }.items() if v}


class VectorStore(ABC):
    """Storage-agnostic interface so Chroma can be swapped for FAISS, pgvector, etc."""

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    @abstractmethod
    def delete_document(self, document_id: str) -> int: ...

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int, filters: SearchFilters | None = None) -> list[RetrievedChunk]: ...

    @abstractmethod
    def all_chunks(self) -> list[Chunk]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def info(self) -> dict[str, Any]: ...


def _chroma_where(filters: SearchFilters | None) -> dict[str, Any] | None:
    if filters is None:
        return None
    clauses = []
    for key, values in (
        ("department", filters.departments),
        ("category", filters.categories),
        ("access_level", filters.access_levels),
        ("document_id", filters.document_ids),
    ):
        if values:
            clauses.append({key: {"$in": list(values)}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChromaVectorStore(VectorStore):
    def __init__(self, persist_dir: Path, collection_name: str, embedding_model: str) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        persist_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._client = chromadb.PersistentClient(
                path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True)
            )
            self._collection = self._open_collection()
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Could not open vector store at {persist_dir}: {exc}") from exc

    def _open_collection(self):
        collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.embedding_model},
            embedding_function=None,
        )
        stored_model = (collection.metadata or {}).get("embedding_model")
        if stored_model and stored_model != self.embedding_model:
            raise VectorStoreError(
                f"Vector index was built with '{stored_model}' but EMBEDDING_MODEL is '{self.embedding_model}'. "
                "Run `python scripts/rebuild_index.py` to re-embed the corpus."
            )
        return collection

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk and embedding counts differ")
        batch = 500
        for start in range(0, len(chunks), batch):
            part = chunks[start:start + batch]
            self._collection.upsert(
                ids=[c.chunk_id for c in part],
                documents=[c.text for c in part],
                metadatas=[c.metadata for c in part],
                embeddings=embeddings[start:start + batch],
            )

    def delete_document(self, document_id: str) -> int:
        existing = self._collection.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def search(self, query_embedding: list[float], top_k: int, filters: SearchFilters | None = None) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0:
            return []
        try:
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, total),
                where=_chroma_where(filters),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        hits: list[RetrievedChunk] = []
        for rank, (chunk_id, text, metadata, distance) in enumerate(
            zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]), start=1
        ):
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=dict(metadata or {}),
                    semantic_score=round(1.0 - float(distance), 4),  # cosine similarity
                    semantic_rank=rank,
                )
            )
        return hits

    def all_chunks(self) -> list[Chunk]:
        data = self._collection.get(include=["documents", "metadatas"])
        return [
            Chunk(chunk_id=cid, text=text, metadata=dict(meta or {}))
            for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._open_collection()

    def info(self) -> dict[str, Any]:
        return {
            "backend": "chromadb",
            "collection": self.collection_name,
            "chunks": self.count(),
            "embedding_model": (self._collection.metadata or {}).get("embedding_model"),
            "distance": "cosine",
        }
