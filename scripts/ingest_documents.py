"""Run incremental ingestion over DOCUMENTS_DIR and print a summary."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.container import build_container  # noqa: E402
from backend.app.core.config import get_settings  # noqa: E402
from backend.app.core.logging import configure_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Reprocess files even if unchanged")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    container = build_container(settings)
    summary = container.ingestion.run(trigger="cli", force=args.force)

    print(f"\nIngestion summary ({settings.documents_dir})")
    print(f"  Discovered : {summary.discovered}")
    print(f"  Processed  : {summary.processed}")
    print(f"  Skipped    : {summary.skipped}")
    print(f"  Failed     : {summary.failed}")
    print(f"  Removed    : {summary.removed}")
    print(f"  Chunks     : {summary.chunks_generated}")
    print(f"  Duration   : {summary.duration_ms / 1000:.1f}s")
    print(f"  Index size : {container.vector_store.count()} chunks\n")
    for doc in summary.documents:
        detail = f" ({doc.detail})" if doc.detail else ""
        print(f"  [{doc.action:9}] {doc.source_path}  chunks={doc.chunks}{detail}")
    return 1 if summary.failed else 0


if __name__ == "__main__":
    sys.exit(main())
