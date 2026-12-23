from __future__ import annotations

import hashlib
from pathlib import Path

_READ_BLOCK = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_READ_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def document_id_for(relative_path: str) -> str:
    """Stable id derived from the path inside the documents directory, so edits keep the same id."""
    normalized = relative_path.replace("\\", "/").strip("/").lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
