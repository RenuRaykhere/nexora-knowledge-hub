from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.core.exceptions import UnsupportedFileError
from backend.app.core.security import resolve_within, safe_filename, validate_upload
from backend.app.services.ingestion_service import IngestionService, IngestionSummary
from backend.app.services.metadata_service import MetadataResolver

logger = logging.getLogger(__name__)

UPLOAD_FOLDER = "Uploads"


class DocumentService:
    """Stores validated uploads inside the documents directory and triggers incremental ingestion."""

    def __init__(self, settings: Settings, ingestion: IngestionService, metadata_resolver: MetadataResolver) -> None:
        self.settings = settings
        self.ingestion = ingestion
        self.metadata_resolver = metadata_resolver

    def target_path(self, filename: str, department: str | None) -> Path:
        folder = UPLOAD_FOLDER
        if department:
            folder = self.metadata_resolver.folder_for_department(department) or ""
            if not folder:
                raise UnsupportedFileError(f"Unknown department '{department}'")
        name = safe_filename(filename)
        existing = self._find_existing(name)
        if existing is not None and not department:
            return existing  # replacing an existing document keeps its folder (and its document_id)
        return resolve_within(self.settings.documents_dir, folder, name)

    def save_upload(self, filename: str, content: bytes, department: str | None) -> tuple[Path, bool]:
        validate_upload(filename, content, self.settings.allowed_extensions, self.settings.max_upload_bytes)
        target = self.target_path(filename, department)
        replaced = target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".upload_", suffix=target.suffix)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        logger.info("Document uploaded", extra={"file": target.name, "bytes": len(content), "replaced": replaced})
        return target, replaced

    def upload_and_ingest(self, filename: str, content: bytes, department: str | None) -> tuple[Path, bool, IngestionSummary]:
        target, replaced = self.save_upload(filename, content, department)
        summary = self.ingestion.run(trigger="upload")
        return target, replaced, summary

    def _find_existing(self, name: str) -> Path | None:
        matches = [p for p in self.settings.documents_dir.rglob(name) if p.is_file() and p.name == name]
        return matches[0] if len(matches) == 1 else None
