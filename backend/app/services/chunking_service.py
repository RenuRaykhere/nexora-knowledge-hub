from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.models.domain import Chunk

MIN_CHUNK_CHARS = 20


class ChunkingService:
    """Splits page-level documents into overlapping chunks that keep page traceability.

    Splitting happens per page so a chunk never spans two pages and its page_number is exact.
    Separators are ordered so paragraph breaks are preferred over sentence and word breaks.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
            keep_separator="end",
            strip_whitespace=True,
        )

    def split(self, pages: list[Document], base_metadata: dict[str, Any]) -> list[Chunk]:
        document_id = base_metadata["document_id"]
        chunks: list[Chunk] = []
        for page in pages:
            page_number = page.metadata.get("page_number")
            pieces = self._splitter.split_text(page.page_content)
            for piece in pieces:
                piece = piece.strip()
                if len(piece) < MIN_CHUNK_CHARS and len(pieces) > 1:
                    continue
                if not piece:
                    continue
                index = len(chunks)
                chunk_id = f"{document_id}:{page_number or 0}:{index}"
                metadata = {
                    **base_metadata,
                    "page_number": page_number or 0,
                    "chunk_id": chunk_id,
                    "chunk_index": index,
                }
                chunks.append(Chunk(chunk_id=chunk_id, text=piece, metadata=metadata))
        return chunks
