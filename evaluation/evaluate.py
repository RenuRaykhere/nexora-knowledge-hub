"""Benchmark retrieval configurations and (when an LLM is reachable) answer quality.

Usage:
    python -m evaluation.evaluate                 # retrieval comparison + answers if the LLM is up
    python -m evaluation.evaluate --no-answers    # retrieval only
    python -m evaluation.evaluate --k 3
Results are written to evaluation/results/latest.json and shown on the Evaluation page.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.container import Container, build_container  # noqa: E402
from backend.app.core.config import RetrievalStrategy, get_settings  # noqa: E402
from backend.app.core.logging import configure_logging  # noqa: E402
from backend.app.models.domain import AnswerStatus, ConversationTurn  # noqa: E402
from backend.app.services.memory_service import ConversationMemory  # noqa: E402
from backend.app.services.rag_pipeline import RetrievalOptions  # noqa: E402
from backend.app.utils.clock import utc_now_iso  # noqa: E402
from evaluation import metrics as m  # noqa: E402

DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "eval_questions.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

CONFIGURATIONS = [
    ("Vector only", RetrievalStrategy.SEMANTIC, False),
    ("BM25 only", RetrievalStrategy.BM25, False),
    ("Hybrid (RRF)", RetrievalStrategy.HYBRID, False),
    ("Hybrid + rerank", RetrievalStrategy.HYBRID, True),
]


def memory_for(item: dict) -> ConversationMemory:
    history = item.get("history") or []
    turns = [ConversationTurn("user", h) for h in history]
    return ConversationMemory(turns=turns, last_retrieval_query=history[-1] if history else None)


def evaluate_retrieval(container: Container, questions: list[dict], k: int) -> tuple[list[dict], list[dict]]:
    summaries, details = [], []
    for name, strategy, rerank in CONFIGURATIONS:
        rows = []
        for item in questions:
            options = RetrievalOptions(strategy=strategy, use_reranker=rerank)
            started = time.perf_counter()
            outcome = container.pipeline.retrieve(item["question"], options, memory_for(item))
            latency = (time.perf_counter() - started) * 1000
            docs = [c.document_name for c in outcome.ranked]
            relevant = set(item["relevant_documents"])
            row = {
                "configuration": name, "id": item["id"], "type": item["type"],
                "retrieval_query": outcome.diagnostics.retrieval_query,
                "rewrite_method": outcome.diagnostics.rewrite_method,
                "latency_ms": round(latency, 1), "top_documents": docs[:k],
                "context_chunks": len(outcome.context.blocks),
            }
            if relevant:
                row.update({
                    "precision": m.precision_at_k(docs, relevant, k),
                    "recall": m.recall_at_k(docs, relevant, k),
                    "reciprocal_rank": m.reciprocal_rank(docs, relevant),
                    "hit": m.hit_at_k(docs, relevant, k),
                })
            rows.append(row)
        answerable = [r for r in rows if "precision" in r]
        unanswerable = [r for r in rows if "precision" not in r]
        summaries.append({
            "configuration": name,
            f"precision@{k}": m.mean([r["precision"] for r in answerable]),
            f"recall@{k}": m.mean([r["recall"] for r in answerable]),
            "mrr": m.mean([r["reciprocal_rank"] for r in answerable]),
            f"hit_rate@{k}": m.mean([r["hit"] for r in answerable]),
            "unanswerable_passed_gate": m.mean([1.0 if r["context_chunks"] else 0.0 for r in unanswerable]),
            "mean_latency_ms": m.mean([r["latency_ms"] for r in rows]),
            "p95_latency_ms": m.percentile([r["latency_ms"] for r in rows], 95),
            "by_type": {
                qtype: {f"hit_rate@{k}": m.mean([r["hit"] for r in answerable if r["type"] == qtype]),
                        "mrr": m.mean([r["reciprocal_rank"] for r in answerable if r["type"] == qtype])}
                for qtype in sorted({r["type"] for r in answerable})
            },
        })
        details.extend(rows)
    return summaries, details


def evaluate_answers(container: Container, questions: list[dict]) -> dict:
    rows = []
    for item in questions:
        options = container.pipeline.default_options()
        started = time.perf_counter()
        result = container.pipeline.answer(item["question"], options, memory_for(item))
        latency = (time.perf_counter() - started) * 1000
        if result.status is AnswerStatus.LLM_UNAVAILABLE:
            return {"status": "not_run", "reason": "LLM became unavailable during evaluation"}
        answerable = bool(item["relevant_documents"])
        abstained = result.status is AnswerStatus.INSUFFICIENT_CONTEXT
        cited = {s.document_name for s in result.sources}
        relevance = m.cosine(container.embedder.embed_query(item["question"]),
                             container.embedder.embed_documents([result.answer])[0])
        rows.append({
            "id": item["id"], "type": item["type"], "answer": result.answer, "status": result.status.value,
            "abstained": abstained,
            "facts_present": m.contains_all(result.answer, item["expected_facts"]) if answerable and not abstained else None,
            "grounding_passed": result.grounding.passed if result.grounding else None,
            "support_ratio": result.grounding.sentence_support_ratio if result.grounding else None,
            "citation_precision": (len(cited & set(item["relevant_documents"])) / len(cited)) if cited and answerable else None,
            "answer_relevance": round(relevance, 4),
            "cited_documents": sorted(cited),
            "latency_ms": round(latency, 1),
        })
    answerable_rows = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable_rows = [r for r in rows if r["type"] == "unanswerable"]
    answered = [r for r in answerable_rows if not r["abstained"]]
    return {
        "status": "completed",
        "summary": {
            "answer_correctness": m.mean([1.0 if r["facts_present"] else 0.0 for r in answered]),
            "faithfulness": m.mean([1.0 if r["grounding_passed"] else 0.0 for r in answered]),
            "mean_sentence_support": m.mean([r["support_ratio"] for r in answered]),
            "citation_correctness": m.mean([r["citation_precision"] for r in answered]),
            "answer_relevance": m.mean([r["answer_relevance"] for r in answered]),
            "unsupported_answer_rate": m.mean([0.0 if r["abstained"] else 1.0 for r in unanswerable_rows]),
            "false_abstention_rate": m.mean([1.0 if r["abstained"] else 0.0 for r in answerable_rows]),
            "mean_latency_ms": m.mean([r["latency_ms"] for r in rows]),
        },
        "questions": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-answers", action="store_true", help="Skip LLM answer evaluation")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    container = build_container(settings)
    if container.vector_store.count() == 0:
        print("The index is empty. Run `python scripts/ingest_documents.py` first.")
        return 1
    questions = json.loads(DATASET.read_text(encoding="utf-8"))["questions"]

    print(f"Evaluating {len(questions)} questions, k={args.k} ...")
    container.embedder.embed_query("warm up")
    if container.reranker:
        container.reranker.score("warm up", ["warm up"])
    summaries, details = evaluate_retrieval(container, questions, args.k)

    llm_health = container.llm.health()
    if args.no_answers:
        answers = {"status": "not_run", "reason": "skipped with --no-answers"}
    elif llm_health.get("status") != "ok":
        answers = {"status": "not_run",
                   "reason": f"LLM {llm_health.get('provider')}/{llm_health.get('model')} status: {llm_health.get('status')}"}
    else:
        print("Evaluating generated answers ...")
        answers = evaluate_answers(container, questions)

    results = {
        "generated_at": utc_now_iso(), "k": args.k, "questions": len(questions),
        "settings": {"embedding_model": settings.embedding_model, "reranker_model": settings.reranker_model,
                     "llm": f"{llm_health.get('provider')}/{llm_health.get('model')}", "rrf_k": settings.rrf_k,
                     "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
                     "min_rerank_score": settings.min_rerank_score},
        "retrieval": summaries, "retrieval_details": details, "answers": answers,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "latest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    k = args.k
    print(f"\n{'Configuration':<18}{'P@'+str(k):>8}{'R@'+str(k):>8}{'MRR':>8}{'Hit@'+str(k):>8}"
          f"{'Unans. ctx':>12}{'Mean ms':>10}{'p95 ms':>9}")
    for s in summaries:
        print(f"{s['configuration']:<18}{s[f'precision@{k}']:>8.3f}{s[f'recall@{k}']:>8.3f}{s['mrr']:>8.3f}"
              f"{s[f'hit_rate@{k}']:>8.3f}{s['unanswerable_passed_gate']:>12.2f}{s['mean_latency_ms']:>10.1f}"
              f"{s['p95_latency_ms']:>9.1f}")
    if answers["status"] == "completed":
        print("\nAnswer quality (hybrid + rerank):")
        for key, value in answers["summary"].items():
            print(f"  {key:<26} {value}")
    else:
        print(f"\nAnswer quality: not run ({answers['reason']})")
    print(f"\nSaved to {RESULTS_DIR / 'latest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
