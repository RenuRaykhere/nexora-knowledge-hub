from __future__ import annotations

from typing import Any

from backend.app.repositories.database import Database
from backend.app.utils.clock import utc_now_iso


class MetricsRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def record_query(
        self,
        *,
        request_id: str,
        strategy: str,
        reranked: bool,
        status: str,
        context_chunks: int,
        timings_ms: dict[str, float],
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO query_metrics (request_id, strategy, reranked, status, context_chunks, retrieval_ms, "
                "rerank_ms, generation_ms, total_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    strategy,
                    int(reranked),
                    status,
                    context_chunks,
                    timings_ms.get("retrieval"),
                    timings_ms.get("rerank"),
                    timings_ms.get("generation"),
                    timings_ms.get("total"),
                    utc_now_iso(),
                ),
            )

    def query_summary(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total, AVG(retrieval_ms) AS avg_retrieval_ms, AVG(rerank_ms) AS avg_rerank_ms, "
                "AVG(generation_ms) AS avg_generation_ms, AVG(total_ms) AS avg_total_ms, "
                "AVG(context_chunks) AS avg_context_chunks FROM query_metrics"
            ).fetchone()
            statuses = conn.execute("SELECT status, COUNT(*) AS n FROM query_metrics GROUP BY status").fetchall()
        summary = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in dict(row).items()}
        summary["by_status"] = {r["status"]: r["n"] for r in statuses}
        return summary
