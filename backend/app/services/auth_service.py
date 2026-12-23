from __future__ import annotations

import logging
import secrets
from datetime import datetime

from backend.app.core.exceptions import AuthenticationError
from backend.app.core.security import TokenService, hash_password, verify_password
from backend.app.models.domain import Role
from backend.app.repositories.user_repository import UserRecord, UserRepository

logger = logging.getLogger(__name__)
MIN_PASSWORD_LENGTH = 8
LOCAL_USERNAME = "local"


class AuthService:
    def __init__(self, users: UserRepository, tokens: TokenService) -> None:
        self.users = users
        self.tokens = tokens

    def login(self, username: str, password: str) -> tuple[str, datetime, UserRecord]:
        user = self.users.get_by_username(username)
        if user is None or not user.is_active or not verify_password(password, user.password_hash):
            logger.info("Failed login attempt")
            raise AuthenticationError("Invalid username or password")
        token, expires = self.tokens.create(user.id, user.username, user.role)
        return token, expires, user

    def create_user(self, username: str, password: str, role: Role) -> int:
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters")
        return self.users.create(username, hash_password(password), role)

    def ensure_user(self, username: str | None, password: str | None, role: Role) -> None:
        """Create a bootstrap user from configuration if it does not already exist."""
        if not username or not password:
            return
        if self.users.get_by_username(username) is None:
            self.create_user(username, password, role)
            logger.info("Bootstrap user created", extra={"username": username, "role": role.value})

    def ensure_local_user(self) -> int:
        """Single-user mode (AUTH_ENABLED=false): one admin account that owns all conversations.

        It gets a random, unknown password, so it can't be used to log in if auth is turned on later.
        """
        user = self.users.get_by_username(LOCAL_USERNAME)
        if user is not None:
            return user.id
        return self.users.create(LOCAL_USERNAME, hash_password(secrets.token_urlsafe(32)), Role.ADMIN)
