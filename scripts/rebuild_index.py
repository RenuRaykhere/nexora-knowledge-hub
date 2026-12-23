"""Drop the vector collection and BM25 snapshot, then re-embed every document.

Use after changing EMBEDDING_MODEL, CHUNK_SIZE or CHUNK_OVERLAP.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.core.logging import configure_logging  # noqa: E402


def main() -> int:
    settings = get_settings()
    configure_logging("WARNING")
    # Remove the stored index entirely so a different embedding model can create a fresh collection.
    shutil.rmtree(settings.vector_store_dir, ignore_errors=True)
    (settings.index_dir / "bm25_corpus.json").unlink(missing_ok=True)

    from backend.app.container import build_container

    container = build_container(settings)
    with container.db.connect() as conn:
        conn.execute("DELETE FROM documents")
    summary = container.ingestion.run(trigger="rebuild", force=True)
    print(f"Rebuilt index: {summary.processed} documents, {summary.chunks_generated} chunks, "
          f"{summary.failed} failed, {summary.duration_ms / 1000:.1f}s")
    return 1 if summary.failed else 0


if __name__ == "__main__":
    sys.exit(main())
