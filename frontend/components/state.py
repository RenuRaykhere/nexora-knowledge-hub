from __future__ import annotations

import os

import streamlit as st

from frontend.services.api_client import ApiClient, ApiError

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

DEFAULTS = {
    "token": None,
    "user": None,
    "conversation_id": None,
    "messages": [],
    "pending_prompt": None,
    "strategy": None,
    "use_reranker": None,
    "departments": [],
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, list) else value


def auth_required() -> bool:
    """Whether the backend asks for a login (AUTH_ENABLED). Defaults to False if it can't be reached yet."""
    try:
        return bool(cached_options(None).get("auth_enabled", False))
    except ApiError:
        return False


def ensure_local_session() -> None:
    """Single-user mode: no login, full access."""
    if st.session_state.user is None:
        st.session_state.user = {"username": "you", "role": "admin", "local": True}


def api() -> ApiClient:
    return ApiClient(API_BASE_URL, st.session_state.get("token"))


def is_admin() -> bool:
    user = st.session_state.get("user") or {}
    return user.get("role") == "admin"


def start_new_conversation() -> None:
    st.session_state.conversation_id = None
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def open_conversation(conversation_id: str) -> None:
    try:
        detail = api().conversation(conversation_id)
    except ApiError as exc:
        st.toast(f"Could not open conversation: {exc}")
        return
    st.session_state.conversation_id = conversation_id
    st.session_state.messages = detail["messages"]
    st.session_state.pending_prompt = None


def sign_out() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()


def handle_auth_error(exc: ApiError) -> bool:
    """Return True (and reset the session) when the token is no longer valid."""
    if exc.status_code == 401:
        sign_out()
        st.rerun()
    return False


@st.cache_data(ttl=20, show_spinner=False)
def cached_health(_token: str | None) -> dict | None:
    try:
        return ApiClient(API_BASE_URL).health()
    except ApiError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def cached_options(token: str | None) -> dict:
    return ApiClient(API_BASE_URL, token).options()
