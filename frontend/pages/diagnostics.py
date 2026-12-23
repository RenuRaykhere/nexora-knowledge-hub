import pandas as pd
import streamlit as st

from frontend.components.layout import metric_card, page_header
from frontend.components.state import api, handle_auth_error
from frontend.services.api_client import ApiError

page_header("System Health", "Index, model and pipeline status. Secrets and API keys are never shown here.")

try:
    diag = api().diagnostics()
    metrics = api().metrics()
except ApiError as exc:
    handle_auth_error(exc)
    st.error(str(exc))
    st.stop()


def yes_no(flag) -> str:
    return "Loaded" if flag else "Not loaded yet"


llm = diag["llm"]
cols = st.columns(4)
metric_card(cols[0], "Vector store", diag["vector_store"]["chunks"], f"{diag['vector_store']['backend']} · cosine")
metric_card(cols[1], "BM25 index", diag["bm25"]["chunks"], "ready" if diag["bm25"]["ready"] else "not built")
docs = diag["documents"].get("indexed", {}).get("documents", 0)
metric_card(cols[2], "Indexed documents", docs, f"{sum(v['documents'] for v in diag['documents'].values())} total")
metric_card(cols[3], "LLM", llm["status"], f"{llm['provider']} · {llm['model']}")
st.write("")

left, right = st.columns(2)
with left:
    st.markdown("##### Models")
    st.dataframe(pd.DataFrame([
        {"Component": "Embedding", "Model": diag["embedding"]["model"], "State": yes_no(diag["embedding"]["loaded"])},
        {"Component": "Reranker", "Model": diag["reranker"]["model"] or "disabled",
         "State": diag["reranker"]["load_error"] or yes_no(diag["reranker"]["loaded"])},
        {"Component": "LLM", "Model": f"{llm['provider']} / {llm['model']}",
         "State": llm["status"] + (f" - {llm['detail']}" if llm.get("detail") else "")},
    ]), hide_index=True, width="stretch")
    st.markdown("##### Retrieval configuration")
    st.json({**diag["retrieval"], **diag["chunking"]}, expanded=False)

with right:
    st.markdown("##### Last ingestion")
    run = diag["last_ingestion"]
    if run:
        st.dataframe(pd.DataFrame([{
            "Finished (UTC)": (run["finished_at"] or "")[:19].replace("T", " "),
            "Trigger": run["trigger"], "Discovered": run["discovered"], "Processed": run["processed"],
            "Skipped": run["skipped"], "Failed": run["failed"], "Removed": run["removed"],
            "Chunks": run["chunks_generated"], "Seconds": round((run["duration_ms"] or 0) / 1000, 1),
        }]).T.rename(columns={0: "Value"}).astype(str), width="stretch")
    else:
        st.caption("No ingestion run recorded yet.")
    st.markdown("##### Query statistics")
    q = metrics["queries"]
    st.dataframe(pd.DataFrame([{
        "Questions": q.get("total"), "Avg retrieval ms": q.get("avg_retrieval_ms"),
        "Avg rerank ms": q.get("avg_rerank_ms"), "Avg generation ms": q.get("avg_generation_ms"),
        "Avg total ms": q.get("avg_total_ms"), "Helpful": metrics["feedback"]["positive"],
        "Not helpful": metrics["feedback"]["negative"],
    }]).T.rename(columns={0: "Value"}).astype(str), width="stretch")

st.divider()
st.markdown("##### Retrieval inspector")
st.caption("Runs retrieval only (no LLM) and shows each stage's rank and score, so you can see RRF fusion and "
           "cross-encoder reordering for any question.")
with st.form("inspect"):
    query = st.text_input("Question", value="What is the LTA policy?")
    c1, c2 = st.columns(2)
    strategy = c1.selectbox("Strategy", ["hybrid", "semantic", "bm25"])
    rerank = c2.toggle("Cross-encoder reranking", value=True)
    submitted = st.form_submit_button("Inspect retrieval", type="primary")
if submitted and query.strip():
    with st.spinner("Retrieving…"):
        try:
            result = api().retrieval_test(query, strategy, rerank)
        except ApiError as exc:
            st.error(str(exc))
            st.stop()
    d = result["diagnostics"]
    st.caption(" · ".join(f"{k} {v:.0f} ms" for k, v in d["timings_ms"].items())
               + f" · semantic {d['semantic_candidates']} · BM25 {d['bm25_candidates']} · fused {d['fused_candidates']}")
    frame = pd.DataFrame(d["candidates"])
    if frame.empty:
        st.info("No candidates retrieved.")
    else:
        frame.insert(0, "final_rank", range(1, len(frame) + 1))
        st.dataframe(frame[["final_rank", "in_context", "document_name", "page_number", "semantic_rank", "semantic_score",
                            "bm25_rank", "bm25_score", "fusion_score", "rerank_score", "preview"]],
                     hide_index=True, width="stretch")
