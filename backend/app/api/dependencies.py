from __future__ import annotations

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.container import Container
from backend.app.core.exceptions import AuthenticationError, PermissionDeniedError
from backend.app.core.security import TokenPayload
from backend.app.models.domain import Role

_bearer = HTTPBearer(auto_error=False)


def get_container(request: Request) -> Container:
    return request.app.state.container


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    container: Container = Depends(get_container),
) -> TokenPayload:
    if not container.settings.auth_enabled:
        return TokenPayload(user_id=container.local_user_id, username="local", role=Role.ADMIN)
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Missing bearer token")
    payload = container.auth.tokens.decode(credentials.credentials)
    user = container.users.get(payload.user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User no longer active")
    return payload


def require_admin(user: TokenPayload = Depends(current_user)) -> TokenPayload:
    if user.role is not Role.ADMIN:
        raise PermissionDeniedError("Administrator role required")
    return user
