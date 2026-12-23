from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from frontend.components.state import api
from frontend.services.api_client import ApiError

ASSISTANT_AVATAR = ":material/auto_awesome:"
USER_AVATAR = ":material/person:"

TYPING_HTML = (
    '<div class="nx-typing"><i></i><i></i><i></i><em>Searching company documents…</em></div>'
)


def _md_safe(text: str) -> str:
    return text.replace("$", r"\$")


def source_label(source: dict) -> str:
    page = f" · p.{source['page_number']}" if source.get("page_number") else ""
    return f"{source['document_name']}{page}"


def render_source_chips(sources: list[dict]) -> None:
    chips = "".join(
        f'<span class="nx-chip"><b>{s["index"]}</b>{escape(s["document_name"])}'
        f'{"<span>· p." + str(s["page_number"]) + "</span>" if s.get("page_number") else ""}</span>'
        for s in sources
    )
    st.markdown(f'<div class="nx-sources">{chips}</div>', unsafe_allow_html=True)


def _status_badge(status: str | None) -> None:
    if status == "llm_unavailable":
        st.markdown('<span class="nx-badge warn">Language model offline · showing document excerpts</span>',
                    unsafe_allow_html=True)
    elif status == "upload":
        st.markdown('<span class="nx-badge info">Knowledge base updated</span>', unsafe_allow_html=True)
    elif status == "insufficient_context":
        st.markdown('<span class="nx-badge muted">No supporting company documents found</span>',
                    unsafe_allow_html=True)


def _grounding_note(message: dict) -> None:
    diagnostics = message.get("diagnostics") or {}
    grounding = message.get("grounding")
    if grounding and not grounding.get("passed"):
        detail = []
        if grounding.get("unsupported_numbers"):
            detail.append("figures not found in sources: " + ", ".join(grounding["unsupported_numbers"]))
        if grounding.get("invalid_citation_markers"):
            detail.append("removed invalid citations")
        st.caption(":material/warning: Some statements could not be verified against the cited passages"
                   + (f" ({'; '.join(detail)})" if detail else "") + ". Please check the sources.")
    if diagnostics.get("query_rewritten"):
        st.caption(f":material/manage_search: Searched for: _{diagnostics.get('retrieval_query')}_")


def _render_sources_tab(message: dict) -> None:
    for source in message.get("sources", []):
        with st.container(border=True):
            left, right = st.columns([5, 1.3])
            score = source.get("rerank_score")
            left.markdown(f"**[{source['index']}] {escape(source_label(source))}**"
                          + (f"  \n<span class='nx-meta'>rerank score {score:.2f}</span>" if score is not None else ""),
                          unsafe_allow_html=True)
            key = f"dl_{message.get('id')}_{source['index']}"
            if st.session_state.get(key) is not None:
                right.download_button("Save", st.session_state[key], file_name=source["document_name"],
                                      key=f"{key}_btn", icon=":material/download:", width="stretch")
            elif right.button("Open", key=f"{key}_get", icon=":material/description:", width="stretch"):
                try:
                    st.session_state[key] = api().download(source["document_id"])
                    st.rerun()
                except ApiError as exc:
                    st.error(str(exc))
            st.markdown(f"<div class='nx-meta'>{escape(source.get('snippet', ''))}</div>", unsafe_allow_html=True)


def _render_retrieval_tab(diagnostics: dict, confidence: float | None) -> None:
    cols = st.columns(4)
    cols[0].metric("Strategy", diagnostics.get("strategy", "-"))
    cols[1].metric("Candidates", diagnostics.get("fused_candidates", 0))
    cols[2].metric("Context chunks", diagnostics.get("context_chunks", 0))
    cols[3].metric("Relevance", f"{confidence:.2f}" if confidence is not None else "-",
                   help="Top cross-encoder relevance (sigmoid). An indicator of retrieval quality, not proof the answer is correct.")
    timings = diagnostics.get("timings_ms") or {}
    if timings:
        st.caption("Timings: " + " · ".join(f"{k} {v:.0f} ms" for k, v in timings.items()))
    st.caption(
        f"Rewrite: {diagnostics.get('rewrite_method')} · semantic hits {diagnostics.get('semantic_candidates')} · "
        f"BM25 hits {diagnostics.get('bm25_candidates')} · reranked {'yes' if diagnostics.get('reranked') else 'no'}"
    )
    candidates = diagnostics.get("candidates") or []
    if candidates:
        frame = pd.DataFrame(candidates)[
            ["in_context", "document_name", "page_number", "semantic_rank", "bm25_rank", "fusion_score", "rerank_score"]
        ]
        frame.columns = ["In context", "Document", "Page", "Semantic rank", "BM25 rank", "RRF score", "Rerank score"]
        st.dataframe(frame, hide_index=True, width="stretch")


def _send_feedback(message_id: int) -> None:
    value = st.session_state.get(f"fb_{message_id}")
    if value is None:
        return
    try:
        api().feedback(message_id, 1 if value == 1 else -1)
        st.toast("Thanks for the feedback")
    except ApiError as exc:
        st.toast(f"Feedback not saved: {exc}")


def render_message(message: dict) -> None:
    if message["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(_md_safe(message["content"]))
        return

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        _status_badge(message.get("status"))
        st.markdown(_md_safe(message["content"]))
        sources = message.get("sources") or []
        if sources:
            render_source_chips(sources)
        _grounding_note(message)

        diagnostics = message.get("diagnostics") or {}
        if sources or diagnostics:
            with st.expander("Sources and retrieval details", icon=":material/library_books:"):
                tab_sources, tab_retrieval = st.tabs(["Sources", "Retrieval"])
                with tab_sources:
                    if sources:
                        _render_sources_tab(message)
                    else:
                        st.caption("No sources were cited.")
                with tab_retrieval:
                    _render_retrieval_tab(diagnostics, message.get("confidence"))

        if message.get("id"):
            st.feedback("thumbs", key=f"fb_{message['id']}", on_change=_send_feedback, args=(message["id"],))
