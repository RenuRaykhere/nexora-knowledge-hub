import pandas as pd
import streamlit as st

from frontend.components.layout import metric_card, page_header
from frontend.components.state import api, cached_options, handle_auth_error, is_admin
from frontend.services.api_client import ApiError

STATUS_ICONS = {"indexed": "✅ indexed", "failed": "❌ failed", "empty": "⚠️ empty", "duplicate": "⧉ duplicate"}

page_header("Document Library", "Company documents available to the assistant, and their indexing status.")

try:
    documents = api().documents()
    options = cached_options(st.session_state.token)
except ApiError as exc:
    handle_auth_error(exc)
    st.error(str(exc))
    st.stop()

indexed = [d for d in documents if d["status"] == "indexed"]
cols = st.columns(4)
metric_card(cols[0], "Documents", len(documents), "in the library")
metric_card(cols[1], "Indexed", len(indexed), "searchable")
metric_card(cols[2], "Passages", sum(d["chunk_count"] for d in indexed), "chunks in the index")
metric_card(cols[3], "Issues", len(documents) - len(indexed), "failed / empty / duplicate")
st.write("")


def render_upload() -> None:
    with st.expander("Upload or replace a document", icon=":material/upload_file:", expanded=not documents):
        st.caption(f"Accepted: {', '.join(options['allowed_extensions'])} · max {options['max_upload_size_mb']} MB. "
                   "Uploading a file with the same name as an existing document replaces it and re-indexes it.")
        with st.form("upload", clear_on_submit=True, border=False):
            files = st.file_uploader("Files", type=[e.lstrip(".") for e in options["allowed_extensions"]],
                                     accept_multiple_files=True)
            department = st.selectbox("Department", ["(keep existing folder / Uploads)"] + options["departments"])
            submitted = st.form_submit_button("Upload and index", type="primary", icon=":material/cloud_upload:")
        if submitted and files:
            dept = None if department.startswith("(") else department
            for uploaded in files:
                with st.spinner(f"Indexing {uploaded.name}…"):
                    try:
                        result = api().upload(uploaded.name, uploaded.getvalue(), dept)
                    except ApiError as exc:
                        st.error(f"{uploaded.name}: {exc}")
                        continue
                summary = result["ingestion"]
                verb = "Replaced" if result["replaced_existing"] else "Added"
                st.success(f"{verb} **{result['stored_as']}** · processed {summary['processed']}, "
                           f"{summary['chunks_generated']} chunks, failed {summary['failed']}")


def render_admin_actions() -> None:
    left, right, _ = st.columns([1.3, 1.6, 3])
    if left.button("Sync library", icon=":material/sync:", help="Index new/changed files and remove deleted ones"):
        run_ingestion(force=False)
    if right.button("Rebuild all embeddings", icon=":material/restart_alt:", help="Reprocess every document"):
        run_ingestion(force=True)


def run_ingestion(force: bool) -> None:
    with st.spinner("Running ingestion…"):
        try:
            summary = api().run_ingestion(force=force)
        except ApiError as exc:
            st.error(str(exc))
            return
    st.success(
        f"Discovered {summary['discovered']} · processed {summary['processed']} · skipped {summary['skipped']} · "
        f"failed {summary['failed']} · removed {summary['removed']} · {summary['chunks_generated']} chunks · "
        f"{summary['duration_ms'] / 1000:.1f}s"
    )
    problems = [d for d in summary["documents"] if d["action"] in ("failed", "duplicate")]
    for item in problems:
        st.warning(f"{item['source_path']}: {item['action']} - {item.get('detail') or ''}")


if is_admin():
    render_upload()
    render_admin_actions()

if not documents:
    st.info("No documents yet. " + ("Upload files above or run `python scripts/create_sample_documents.py`."
                                     if is_admin() else "Ask an administrator to add documents."))
    st.stop()

frame = pd.DataFrame(documents)
frame["status"] = frame["status"].map(lambda s: STATUS_ICONS.get(s, s))
frame["indexed_at"] = frame["indexed_at"].fillna("").str.replace("T", " ").str[:16]
frame["size_kb"] = (frame["size_bytes"] / 1024).round(1)
# DOCX/Markdown have no pages and uploads may have no department: show a dash, not "None".
frame[["department", "category"]] = frame[["department", "category"]].fillna("—")
frame["page_count"] = frame["page_count"].map(lambda v: str(int(v)) if pd.notna(v) else "—")
search = st.text_input("Filter", placeholder="Search by name, department or category", label_visibility="collapsed")
if search:
    mask = frame[["document_name", "department", "category"]].fillna("").apply(
        lambda col: col.str.contains(search, case=False)).any(axis=1)
    frame = frame[mask]

st.dataframe(
    frame[["document_name", "file_type", "department", "category", "status", "chunk_count", "page_count",
           "size_kb", "indexed_at", "access_level"]],
    hide_index=True,
    width="stretch",
    column_config={
        "document_name": "Document", "file_type": "Type", "department": "Department", "category": "Category",
        "status": "Status", "chunk_count": "Chunks", "page_count": "Pages", "size_kb": "Size (KB)",
        "indexed_at": "Last indexed (UTC)", "access_level": "Access",
    },
)

st.markdown("#### Open or manage a document")
by_label = {f"{d['document_name']}  ·  {d['source_path']}": d for d in documents}
choice = st.selectbox("Document", list(by_label), label_visibility="collapsed")
selected = by_label[choice]
if selected.get("error"):
    st.warning(selected["error"])
col_a, col_b, _ = st.columns([1.2, 1.2, 3])
dl_key = f"doc_bytes_{selected['document_id']}"
if st.session_state.get(dl_key) is not None:
    col_a.download_button("Save file", st.session_state[dl_key], file_name=selected["document_name"],
                          icon=":material/download:", width="stretch")
elif col_a.button("Download", icon=":material/description:", width="stretch"):
    try:
        st.session_state[dl_key] = api().download(selected["document_id"])
        st.rerun()
    except ApiError as exc:
        st.error(str(exc))

if is_admin():
    with col_b.popover("Delete", icon=":material/delete:", width="stretch"):
        st.write(f"Delete **{selected['document_name']}** from disk and the index?")
        if st.button("Yes, delete", type="primary", key="confirm_delete"):
            try:
                api().delete_document(selected["document_id"])
                st.toast(f"Deleted {selected['document_name']}")
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))
