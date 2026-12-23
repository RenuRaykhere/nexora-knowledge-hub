import pandas as pd
import streamlit as st

from frontend.components.layout import metric_card, page_header
from frontend.components.state import api, handle_auth_error
from frontend.services.api_client import ApiError

page_header("Evaluation", "Retrieval benchmark across search strategies, computed from the evaluation dataset.")

try:
    results = api().evaluation_results()
except ApiError as exc:
    handle_auth_error(exc)
    st.error(str(exc))
    st.stop()

if not results.get("available"):
    st.info("No evaluation results yet. Run `python -m evaluation.evaluate` from the project root, then refresh.")
    st.stop()

k = results["k"]
st.caption(f"Generated {results['generated_at'].replace('T', ' ')} UTC · {results['questions']} questions · k={k} · "
           f"embedding {results['settings']['embedding_model']} · reranker {results['settings']['reranker_model']}")

summary = pd.DataFrame(results["retrieval"])
best = summary.sort_values("mrr", ascending=False).iloc[0]
cols = st.columns(4)
metric_card(cols[0], "Best MRR", f"{best['mrr']:.3f}", best["configuration"])
metric_card(cols[1], f"Hit rate@{k}", f"{best[f'hit_rate@{k}']:.2f}", best["configuration"])
metric_card(cols[2], f"Recall@{k}", f"{best[f'recall@{k}']:.2f}", best["configuration"])
metric_card(cols[3], "Mean latency", f"{best['mean_latency_ms']:.0f} ms", best["configuration"])
st.write("")

st.markdown("##### Retrieval comparison")
table = summary.drop(columns=["by_type"]).set_index("configuration")
st.dataframe(table, width="stretch")
st.caption("Relevance is judged per document. 'unanswerable_passed_gate' is the share of unanswerable questions "
           "where some context still passed the relevance threshold (lower is better).")

chart_left, chart_right = st.columns(2)
with chart_left:
    st.markdown("**Quality**")
    st.bar_chart(table[[f"precision@{k}", f"recall@{k}", "mrr", f"hit_rate@{k}"]], stack=False, height=280)
with chart_right:
    st.markdown("**Latency (ms)**")
    st.bar_chart(table[["mean_latency_ms", "p95_latency_ms"]], stack=False, height=280)

st.markdown("##### Hit rate and MRR by question type")
by_type = []
for row in results["retrieval"]:
    for qtype, values in row["by_type"].items():
        by_type.append({"configuration": row["configuration"], "type": qtype, **values})
st.dataframe(pd.DataFrame(by_type).pivot(index="type", columns="configuration", values="mrr"),
             width="stretch")

st.markdown("##### Answer quality (hybrid + rerank)")
answers = results["answers"]
if answers["status"] != "completed":
    st.warning(f"Answer evaluation was not run: {answers['reason']}. Retrieval metrics above do not depend on the LLM.")
else:
    s = answers["summary"]
    cols = st.columns(4)
    metric_card(cols[0], "Answer correctness", f"{s['answer_correctness']:.2f}", "expected facts present")
    metric_card(cols[1], "Faithfulness", f"{s['faithfulness']:.2f}", "passed grounding checks")
    metric_card(cols[2], "Citation correctness", f"{s['citation_correctness']:.2f}", "cited docs that are relevant")
    metric_card(cols[3], "Unsupported answers", f"{s['unsupported_answer_rate']:.2f}", "on unanswerable questions")
    st.write("")
    st.dataframe(pd.DataFrame(answers["questions"])[
        ["id", "type", "status", "facts_present", "grounding_passed", "citation_precision", "answer_relevance",
         "cited_documents", "latency_ms", "answer"]], hide_index=True, width="stretch")

with st.expander("Per-question retrieval details"):
    st.dataframe(pd.DataFrame(results["retrieval_details"]), hide_index=True, width="stretch")
