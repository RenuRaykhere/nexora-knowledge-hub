from html import escape

import streamlit as st

from frontend.components.chat import TYPING_HTML, render_message
from frontend.components.state import api, cached_health, handle_auth_error, is_admin, start_new_conversation
from frontend.services.api_client import ApiError

SUGGESTIONS = [
    ("What is the annual leave policy?", ":material/beach_access:"),
    ("How many days can be carried forward?", ":material/event_repeat:"),
    ("What is the travel reimbursement process?", ":material/flight_takeoff:"),
    ("What are the work-from-home guidelines?", ":material/home_work:"),
    ("How do I report an IT security incident?", ":material/shield_lock:"),
    ("What is the LTA eligibility?", ":material/card_travel:"),
]


def _queue(prompt: str) -> None:
    st.session_state.pending_prompt = prompt


def render_welcome() -> None:
    name = (st.session_state.user or {}).get("username", "there")
    st.markdown(
        f'<div class="nx-hero"><h1>Hello, {escape(name.title())}</h1>'
        "<h2>How can I help you today?</h2>"
        "<p>Employee Knowledge Assistant · Find accurate answers from your organization's internal knowledge base. "
        "Attach a PDF, Word, text or Markdown file with the clip button to add it to the knowledge base.</p></div>",
        unsafe_allow_html=True,
    )
    rows = [SUGGESTIONS[i:i + 3] for i in range(0, len(SUGGESTIONS), 3)]
    with st.container(key="suggestions"):
        for row_index, row in enumerate(rows):
            for col_index, (column, (text, icon)) in enumerate(zip(st.columns(3), row)):
                column.button(text, key=f"suggest_{row_index}_{col_index}", icon=icon, on_click=_queue, args=(text,),
                              width="stretch")
    st.markdown('<p class="nx-disclaimer" style="margin-top:1.2rem">Answers come only from internal documents '
                "and always cite their sources. Check the cited passages for important decisions.</p>",
                unsafe_allow_html=True)


def render_conversation_menu() -> None:
    if not st.session_state.conversation_id:
        return
    _, menu = st.columns([8, 1])
    with menu.popover("", icon=":material/more_horiz:", width="stretch"):
        if st.button("Clear messages", icon=":material/mop:", width="stretch"):
            try:
                api().clear_conversation(st.session_state.conversation_id)
                st.session_state.messages = []
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))
        if st.button("Delete conversation", icon=":material/delete:", width="stretch"):
            try:
                api().delete_conversation(st.session_state.conversation_id)
                start_new_conversation()
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))


def upload_attachments(files) -> None:
    """Index files attached in the composer, then show what happened as an assistant notice."""
    lines, ok = [], 0
    attached = {"role": "user", "content": "Attached: " + ", ".join(f.name for f in files)}
    render_message(attached)
    st.session_state.messages.append(attached)
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        with st.status(f"Adding {len(files)} document(s) to the knowledge base…", expanded=True) as status:
            for uploaded in files:
                st.write(f"Indexing **{uploaded.name}**…")
                try:
                    result = api().upload(uploaded.name, uploaded.getvalue(), None)
                except ApiError as exc:
                    lines.append(f"- **{uploaded.name}**: not added: {exc}")
                    continue
                summary = result["ingestion"]
                outcome = next((d for d in summary["documents"] if d["source_path"] == result["stored_as"]), None)
                if outcome and outcome["action"] == "processed":
                    ok += 1
                    verb = "updated" if result["replaced_existing"] else "added"
                    lines.append(f"- **{result['document_name']}**: {verb}, {outcome['chunks']} passages indexed")
                elif outcome and outcome["action"] == "skipped":
                    ok += 1
                    lines.append(f"- **{result['document_name']}**: already indexed (no changes)")
                else:
                    detail = (outcome or {}).get("detail") or "see Document Library"
                    lines.append(f"- **{result['document_name']}**: {(outcome or {}).get('action', 'not indexed')} - {detail}")
            status.update(label=f"{ok} of {len(files)} document(s) ready", state="complete" if ok else "error",
                          expanded=False)
    cached_health.clear()
    st.session_state.messages.append({
        "role": "assistant", "status": "upload",
        "content": "\n".join(lines) + ("\n\nYou can now ask questions about it." if ok else ""),
    })


def answer(prompt: str) -> None:
    render_message({"role": "user", "content": prompt})
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        placeholder = st.empty()
        placeholder.markdown(TYPING_HTML, unsafe_allow_html=True)
        try:
            response = api().chat(
                prompt,
                st.session_state.conversation_id,
                st.session_state.strategy,
                st.session_state.use_reranker,
                st.session_state.departments,
            )
        except ApiError as exc:
            placeholder.empty()
            handle_auth_error(exc)
            st.error(f"{exc}" + (f" (request {exc.request_id})" if exc.request_id else ""))
            return
        placeholder.empty()

    st.session_state.conversation_id = response["conversation_id"]
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({
        "id": response["message_id"],
        "role": "assistant",
        "content": response["answer"],
        "status": response["status"],
        "sources": response["sources"],
        "diagnostics": response["retrieval_metadata"],
        "grounding": response["grounding"],
        "confidence": response["confidence"],
    })
    st.rerun()


render_conversation_menu()

pending = st.session_state.pending_prompt
if not st.session_state.messages and not pending:
    render_welcome()

for message in st.session_state.messages:
    render_message(message)

submission = st.chat_input(
    "Ask a question, or attach a document…",
    max_chars=2000,
    accept_file="multiple" if is_admin() else False,
    file_type=["pdf", "docx", "txt", "md"],
)

if pending:
    st.session_state.pending_prompt = None
    answer(pending)
elif submission:
    text = submission if isinstance(submission, str) else (submission.text or "")
    files = [] if isinstance(submission, str) else list(submission.files or [])
    if files:
        upload_attachments(files)
    if text.strip():
        answer(text.strip())
    elif files:
        st.rerun()
