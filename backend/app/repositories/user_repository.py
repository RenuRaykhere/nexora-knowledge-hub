from __future__ import annotations

from dataclasses import dataclass

from backend.app.models.domain import Role
from backend.app.repositories.database import Database
from backend.app.utils.clock import utc_now_iso


@dataclass(slots=True)
class UserRecord:
    id: int
    username: str
    password_hash: str
    role: Role
    is_active: bool


class UserRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get_by_username(self, username: str) -> UserRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username.lower(),)).fetchone()
        return self._to_record(row) if row else None

    def get(self, user_id: int) -> UserRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._to_record(row) if row else None

    def create(self, username: str, password_hash: str, role: Role) -> int:
        with self.db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                (username.lower(), password_hash, role.value, utc_now_iso()),
            )
            return int(cursor.lastrowid)

    def update_password(self, user_id: int, password_hash: str) -> None:
        with self.db.connect() as conn:
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))

    def count(self) -> int:
        with self.db.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    @staticmethod
    def _to_record(row) -> UserRecord:
        return UserRecord(
            id=row["id"],
            username=row["username"],
            password_hash=row["password_hash"],
            role=Role(row["role"]),
            is_active=bool(row["is_active"]),
        )
