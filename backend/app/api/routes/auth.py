from fastapi import APIRouter, Depends

from backend.app.api.dependencies import current_user, get_container
from backend.app.container import Container
from backend.app.core.security import TokenPayload
from backend.app.schemas.api import LoginRequest, TokenResponse, UserInfo

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, container: Container = Depends(get_container)) -> TokenResponse:
    token, expires, user = container.auth.login(body.username, body.password)
    return TokenResponse(access_token=token, expires_at=expires, username=user.username, role=user.role.value)


@router.get("/me", response_model=UserInfo)
def me(user: TokenPayload = Depends(current_user)) -> UserInfo:
    return UserInfo(user_id=user.user_id, username=user.username, role=user.role.value)
