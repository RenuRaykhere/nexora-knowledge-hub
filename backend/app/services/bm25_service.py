from __future__ import annotations

import json
import math
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from backend.app.models.domain import Chunk, RetrievedChunk
from backend.app.services.vector_store_service import SearchFilters, VectorStore
from backend.app.utils.clock import utc_now_iso
from backend.app.utils.text import tokenize

logger = logging.getLogger(__name__)


def _light_stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def bm25_tokens(text: str) -> list[str]:
    return [_light_stem(t) for t in tokenize(text)]


class LuceneIdfBM25(BM25Okapi):
    """BM25 with Lucene's IDF, log(1 + (N - n + 0.5) / (n + 0.5)).

    rank_bm25's Okapi IDF is zero for a term found in exactly half the chunks and negative above that,
    which silently drops matches in small or filtered corpora. The Lucene form is always positive.
    """

    def _calc_idf(self, nd):
        self.idf = {
            word: math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5)) for word, freq in nd.items()
        }


class BM25Service:
    """Keyword retrieval over the active chunk corpus.

    The vector store is the source of truth for which chunks are active. The BM25 index is rebuilt from it
    after every ingestion change, and a JSON snapshot is written so the index can be inspected and reloaded
    without re-reading Chroma when the corpus has not changed.
    """

    SNAPSHOT_NAME = "bm25_corpus.json"

    def __init__(self, index_dir: Path, k1: float = 1.5, b: float = 0.75) -> None:
        self.snapshot_path = index_dir / self.SNAPSHOT_NAME
        self.k1 = k1
        self.b = b
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._bm25: LuceneIdfBM25 | None = None
        self.built_at: str | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def is_ready(self) -> bool:
        return self._bm25 is not None

    def build(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self._chunks = list(chunks)
            corpus = [bm25_tokens(c.text) for c in self._chunks]
            self._bm25 = LuceneIdfBM25(corpus, k1=self.k1, b=self.b) if corpus else None
            self.built_at = utc_now_iso()
            self._write_snapshot()
        logger.info("BM25 index built", extra={"chunks": len(chunks)})

    def rebuild_from(self, vector_store: VectorStore) -> None:
        self.build(vector_store.all_chunks())

    def load_or_rebuild(self, vector_store: VectorStore) -> str:
        expected = vector_store.count()
        if self.snapshot_path.exists():
            try:
                data = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
                if len(data.get("chunks", [])) == expected:
                    chunks = [Chunk(**c) for c in data["chunks"]]
                    with self._lock:
                        self._chunks = chunks
                        corpus = [bm25_tokens(c.text) for c in chunks]
                        self._bm25 = LuceneIdfBM25(corpus, k1=self.k1, b=self.b) if corpus else None
                        self.built_at = data.get("built_at")
                    return "snapshot"
            except (json.JSONDecodeError, TypeError, KeyError):
                logger.warning("BM25 snapshot unreadable; rebuilding")
        self.rebuild_from(vector_store)
        return "rebuilt"

    def search(self, query: str, top_k: int, filters: SearchFilters | None = None) -> list[RetrievedChunk]:
        tokens = bm25_tokens(query)
        with self._lock:
            if not tokens or self._bm25 is None:
                return []
            scores = self._bm25.get_scores(tokens)
            chunks = self._chunks

        order = np.argsort(scores)[::-1]
        hits: list[RetrievedChunk] = []
        for idx in order:
            score = float(scores[idx])
            if score <= 0:
                break
            chunk = chunks[idx]
            if filters and not filters.matches(chunk.metadata):
                continue
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=dict(chunk.metadata),
                    bm25_score=round(score, 4),
                    bm25_rank=len(hits) + 1,
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def info(self) -> dict[str, Any]:
        return {"ready": self.is_ready, "chunks": self.size, "built_at": self.built_at, "k1": self.k1, "b": self.b}

    def _write_snapshot(self) -> None:
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "built_at": self.built_at,
            "chunks": [{"chunk_id": c.chunk_id, "text": c.text, "metadata": c.metadata} for c in self._chunks],
        }
        tmp = self.snapshot_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self.snapshot_path)
