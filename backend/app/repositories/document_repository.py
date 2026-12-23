from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from backend.app.repositories.database import Database
from backend.app.utils.clock import utc_now_iso


@dataclass(slots=True)
class DocumentRecord:
    document_id: str
    document_name: str
    source_path: str
    file_type: str
    content_sha256: str
    size_bytes: int
    department: str | None
    category: str | None
    access_level: str
    status: str
    chunk_count: int = 0
    page_count: int | None = None
    error: str | None = None
    duplicate_of: str | None = None
    indexed_at: str | None = None
    updated_at: str = ""


class DocumentRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert(self, record: DocumentRecord) -> None:
        record.updated_at = utc_now_iso()
        data = asdict(record)
        columns = ", ".join(data)
        placeholders = ", ".join(f":{k}" for k in data)
        updates = ", ".join(f"{k}=excluded.{k}" for k in data if k != "document_id")
        with self.db.connect() as conn:
            conn.execute(
                f"INSERT INTO documents ({columns}) VALUES ({placeholders}) "
                f"ON CONFLICT(document_id) DO UPDATE SET {updates}",
                data,
            )

    def get(self, document_id: str) -> DocumentRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def find_indexed_by_hash(self, content_sha256: str, exclude_document_id: str) -> DocumentRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_sha256 = ? AND document_id != ? AND status = 'indexed' "
                "ORDER BY indexed_at LIMIT 1",
                (content_sha256, exclude_document_id),
            ).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def list(self, access_levels: list[str] | None = None) -> list[DocumentRecord]:
        query = "SELECT * FROM documents"
        params: list[Any] = []
        if access_levels:
            query += f" WHERE access_level IN ({','.join('?' * len(access_levels))})"
            params.extend(access_levels)
        query += " ORDER BY department, document_name"
        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [DocumentRecord(**dict(r)) for r in rows]

    def delete(self, document_id: str) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def stats(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS n, SUM(chunk_count) AS chunks FROM documents GROUP BY status")
            by_status = {r["status"]: {"documents": r["n"], "chunks": r["chunks"] or 0} for r in rows}
        return by_status


class IngestionRunRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def start(self, trigger: str) -> int:
        with self.db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO ingestion_runs (started_at, trigger) VALUES (?, ?)", (utc_now_iso(), trigger)
            )
            return int(cursor.lastrowid)

    def finish(self, run_id: int, summary: dict[str, Any]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE ingestion_runs SET finished_at=?, discovered=?, processed=?, skipped=?, failed=?, removed=?, "
                "chunks_generated=?, duration_ms=?, details=? WHERE id=?",
                (
                    utc_now_iso(),
                    summary["discovered"],
                    summary["processed"],
                    summary["skipped"],
                    summary["failed"],
                    summary["removed"],
                    summary["chunks_generated"],
                    summary["duration_ms"],
                    json.dumps(summary.get("documents", [])),
                    run_id,
                ),
            )

    def latest(self) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_runs WHERE finished_at IS NOT NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["details"] = json.loads(data["details"] or "[]")
        return data
