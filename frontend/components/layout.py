from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from frontend.components.state import (
    api,
    cached_health,
    cached_options,
    is_admin,
    open_conversation,
    sign_out,
    start_new_conversation,
)
from frontend.services.api_client import ApiError

CSS_PATH = Path(__file__).resolve().parents[1] / "styles" / "theme.css"
STRATEGY_LABELS = {"hybrid": "Hybrid (BM25 + semantic)", "semantic": "Semantic only", "bm25": "Keyword (BM25) only"}
LLM_STATUS_TEXT = {
    "ok": ("ok", "Language model ready"),
    "model_missing": ("warn", "LLM model not pulled"),
    "unreachable": ("err", "LLM offline - excerpts only"),
    "disabled": ("warn", "LLM disabled - excerpts only"),
    "not_configured": ("warn", "LLM not configured"),
}


def inject_css() -> None:
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def brand(sub: str = "Knowledge Hub") -> str:
    return (
        '<div class="nx-brand"><div class="nx-brand-mark">N</div>'
        f'<div><div class="nx-brand-name">Nexora</div><div class="nx-brand-sub">{escape(sub)}</div></div></div>'
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<p class="nx-page-title">{escape(title)}</p><p class="nx-page-sub">{escape(subtitle)}</p>',
                unsafe_allow_html=True)


def metric_card(column, label: str, value, hint: str = "") -> None:
    column.markdown(
        f'<div class="nx-card"><div class="label">{escape(label)}</div><div class="value">{escape(str(value))}</div>'
        f'<div class="hint">{escape(hint)}</div></div>',
        unsafe_allow_html=True,
    )


def _status_line(level: str, text: str) -> str:
    return f'<div class="nx-status"><span class="nx-dot {level}"></span>{escape(text)}</div>'


def render_sidebar(pages: dict) -> None:
    with st.sidebar:
        st.markdown(brand(), unsafe_allow_html=True)
        if st.button("New chat", icon=":material/edit_square:", type="primary", width="stretch"):
            start_new_conversation()
            st.switch_page(pages["chat"])

        st.markdown('<div class="nx-section-label">Workspace</div>', unsafe_allow_html=True)
        st.page_link(pages["chat"], label="Assistant", icon=":material/forum:")
        st.page_link(pages["documents"], label="Document Library", icon=":material/folder_open:")
        if is_admin():
            st.page_link(pages["diagnostics"], label="System Health", icon=":material/monitor_heart:")
            st.page_link(pages["evaluation"], label="Evaluation", icon=":material/analytics:")

        _render_history(pages)
        _render_settings()
        _render_status()

        user = st.session_state.user or {}
        if user.get("local"):
            return
        st.divider()
        name = user.get("username", "")
        st.markdown(
            f'<div class="nx-user"><div class="nx-avatar">{escape(name[:1].upper())}</div><div>'
            f'<div class="nx-user-name">{escape(name)}</div>'
            f'<div class="nx-user-role">{escape(user.get("role", "").title())}</div></div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Sign out", icon=":material/logout:", width="stretch"):
            sign_out()
            st.rerun()


def _render_history(pages: dict) -> None:
    st.markdown('<div class="nx-section-label">Recent conversations</div>', unsafe_allow_html=True)
    try:
        conversations = api().conversations()
    except ApiError:
        st.caption("History unavailable")
        return
    if not conversations:
        st.caption("No conversations yet")
        return
    for conv in conversations[:15]:
        active = conv["id"] == st.session_state.conversation_id
        if st.button(conv["title"], key=f"conv_{conv['id']}", type="tertiary" if active else "secondary",
                     width="stretch", help=conv["updated_at"][:16].replace("T", " ")):
            open_conversation(conv["id"])
            st.switch_page(pages["chat"])


def _render_settings() -> None:
    try:
        options = cached_options(st.session_state.token)
    except ApiError:
        return
    if st.session_state.strategy is None:
        st.session_state.strategy = options["default_strategy"]
    if st.session_state.use_reranker is None:
        st.session_state.use_reranker = options["reranker_enabled"]

    st.markdown('<div class="nx-section-label">Retrieval settings</div>', unsafe_allow_html=True)
    with st.expander("Search configuration", icon=":material/tune:"):
        st.selectbox("Strategy", options["strategies"], key="strategy", format_func=lambda s: STRATEGY_LABELS.get(s, s))
        st.toggle("Cross-encoder reranking", key="use_reranker",
                  help="Re-scores the top candidates with a cross-encoder before building context.")
        st.multiselect("Limit to departments", options["departments"], key="departments",
                       placeholder="All departments")


def _render_status() -> None:
    st.markdown('<div class="nx-section-label">Knowledge base</div>', unsafe_allow_html=True)
    health = cached_health(st.session_state.token)
    if health is None:
        st.markdown(_status_line("err", "Backend unreachable"), unsafe_allow_html=True)
        return
    chunks = health.get("indexed_chunks") or 0
    level = "ok" if health.get("status") == "ok" and chunks else "warn"
    st.markdown(_status_line(level, f"{chunks} passages indexed"), unsafe_allow_html=True)
    llm_level, llm_text = LLM_STATUS_TEXT.get(health.get("llm", ""), ("warn", "LLM status unknown"))
    st.markdown(_status_line(llm_level, llm_text), unsafe_allow_html=True)
    if health.get("ingestion_running"):
        st.markdown(_status_line("warn", "Indexing in progress"), unsafe_allow_html=True)
