from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from backend.app.core.exceptions import DocumentLoadError, EmptyDocumentError, UnsupportedFileError
from backend.app.utils.text import normalize_text

logger = logging.getLogger(__name__)

SUPPORTED_TYPES = {".pdf": "pdf", ".docx": "docx", ".txt": "txt", ".md": "markdown"}


def file_type_for(path: Path) -> str:
    try:
        return SUPPORTED_TYPES[path.suffix.lower()]
    except KeyError as exc:
        raise UnsupportedFileError(f"Unsupported file type: {path.suffix}") from exc


class DocumentLoader:
    """Extracts normalized text per page (PDF) or per file (DOCX/TXT/MD)."""

    def load(self, path: Path) -> list[Document]:
        file_type = file_type_for(path)
        try:
            raw_documents = self._loader_for(path, file_type).load()
        except Exception as exc:
            raise DocumentLoadError(f"Could not read {path.name}: {exc.__class__.__name__}: {exc}") from exc

        pages: list[Document] = []
        for raw in raw_documents:
            text = normalize_text(raw.page_content or "")
            if not text:
                continue
            page_number = None
            if file_type == "pdf" and "page" in raw.metadata:
                page_number = int(raw.metadata["page"]) + 1  # PyPDF pages are 0-based
            pages.append(Document(page_content=text, metadata={"page_number": page_number}))

        if not pages:
            raise EmptyDocumentError(f"No extractable text in {path.name}")
        return pages

    @staticmethod
    def _loader_for(path: Path, file_type: str):
        if file_type == "pdf":
            return PyPDFLoader(str(path))
        if file_type == "docx":
            return Docx2txtLoader(str(path))
        return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
