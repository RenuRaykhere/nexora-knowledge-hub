from __future__ import annotations

import json
import uuid
from typing import Any

from backend.app.repositories.database import Database
from backend.app.utils.clock import utc_now_iso


class ConversationRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, user_id: int, title: str) -> str:
        conversation_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, user_id, title, now, now),
            )
        return conversation_id

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        return dict(row) if row else None

    def list_for_user(self, user_id: int, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
                "FROM conversations c WHERE c.user_id = ? ORDER BY c.updated_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        status: str | None = None,
        retrieval_query: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        diagnostics: dict[str, Any] | None = None,
        confidence: float | None = None,
    ) -> int:
        now = utc_now_iso()
        with self.db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (conversation_id, role, content, status, retrieval_query, sources, diagnostics, "
                "confidence, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    conversation_id,
                    role,
                    content,
                    status,
                    retrieval_query,
                    json.dumps(sources) if sources is not None else None,
                    json.dumps(diagnostics) if diagnostics is not None else None,
                    confidence,
                    now,
                ),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            return int(cursor.lastrowid)

    def messages(self, conversation_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            if limit is None:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM (SELECT * FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?) "
                    "ORDER BY id",
                    (conversation_id, limit),
                ).fetchall()
        result = []
        for row in rows:
            data = dict(row)
            data["sources"] = json.loads(data["sources"]) if data["sources"] else []
            data["diagnostics"] = json.loads(data["diagnostics"]) if data["diagnostics"] else None
            result.append(data)
        return result

    def get_message(self, message_id: int) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT m.*, c.user_id FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE m.id = ?",
                (message_id,),
            ).fetchone()
        return dict(row) if row else None

    def clear_messages(self, conversation_id: str) -> int:
        with self.db.connect() as conn:
            cursor = conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (utc_now_iso(), conversation_id))
            return cursor.rowcount

    def delete(self, conversation_id: str) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def save_feedback(self, message_id: int, user_id: int, rating: int, comment: str | None) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO feedback (message_id, user_id, rating, comment, created_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(message_id, user_id) DO UPDATE SET rating=excluded.rating, comment=excluded.comment, "
                "created_at=excluded.created_at",
                (message_id, user_id, rating, comment, utc_now_iso()),
            )

    def feedback_summary(self) -> dict[str, int]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT SUM(rating = 1) AS positive, SUM(rating = -1) AS negative FROM feedback"
            ).fetchone()
        return {"positive": row["positive"] or 0, "negative": row["negative"] or 0}
