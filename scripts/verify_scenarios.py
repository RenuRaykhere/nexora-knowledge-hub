"""Check the Definition-of-Done scenarios against a running API (python run.py must be up).

Uses the real embedding model, reranker, index and configured LLM. Credentials are read from .env.
Scenario 9 uploads a modified copy of Company_FAQ.md and then restores the original.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.core.config import get_settings  # noqa: E402

API = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/") + "/api/v1"
results: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str) -> None:
    results.append((name, passed, detail))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)


def login(username: str, password: str) -> dict:
    response = requests.post(f"{API}/auth/login", json={"username": username, "password": password}, timeout=30)
    response.raise_for_status()
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def ask(headers: dict, query: str, conversation_id: str | None = None, **extra) -> dict:
    response = requests.post(f"{API}/chat", json={"query": query, "conversation_id": conversation_id, **extra},
                             headers=headers, timeout=600)
    response.raise_for_status()
    return response.json()


def docs_of(answer: dict) -> list[str]:
    return [s["document_name"] for s in answer["sources"]]


def main() -> int:
    settings = get_settings()
    admin = login(settings.bootstrap_admin_username, settings.bootstrap_admin_password.get_secret_value())
    employee = login(settings.bootstrap_employee_username, settings.bootstrap_employee_password.get_secret_value())

    a = ask(employee, "What is the annual leave entitlement?")
    check("1 Basic retrieval", a["status"] == "answered" and "18" in a["answer"] and "Leave_Policy.pdf" in docs_of(a),
          f"status={a['status']} sources={docs_of(a)} answer={a['answer'][:120]!r}")

    first = ask(employee, "What is our leave policy?")
    follow = ask(employee, "What about carry-forward?", first["conversation_id"])
    meta = follow["retrieval_metadata"]
    check("2 Contextual memory", meta["query_rewritten"] and "5" in follow["answer"] and "Leave_Policy.pdf" in docs_of(follow),
          f"rewritten={meta['retrieval_query']!r} ({meta['rewrite_method']}) answer={follow['answer'][:120]!r}")

    bm25 = ask(employee, "What is the LTA policy?", strategy="bm25", use_reranker=False)
    top_bm25 = bm25["retrieval_metadata"]["candidates"][0]
    check("3 Keyword search (BM25)", top_bm25["document_name"] == "Employee_Benefits.pdf" and top_bm25["bm25_rank"] == 1,
          f"BM25 rank-1 = {top_bm25['document_name']} (score {top_bm25['bm25_score']})")

    sem = ask(employee, "How much time off can employees take every year?", strategy="semantic", use_reranker=False)
    top_sem = sem["retrieval_metadata"]["candidates"][0]["document_name"]
    check("4 Semantic search", top_sem in ("Leave_Policy.pdf", "HR_Handbook.pdf"),
          f"semantic rank-1 = {top_sem}; answer={sem['answer'][:100]!r}")

    hyb = ask(employee, "What is the LTA eligibility?", use_reranker=False)
    cands = hyb["retrieval_metadata"]["candidates"]
    both = [c for c in cands if c["semantic_rank"] and c["bm25_rank"]]
    rrf_ok = all(abs(c["fusion_score"] - (1 / (60 + c["semantic_rank"]) + 1 / (60 + c["bm25_rank"]))) < 1e-4 for c in both)
    check("5 Hybrid RRF", bool(both) and rrf_ok,
          f"{len(both)} candidates found by both retrievers; fusion scores match 1/(60+r_sem)+1/(60+r_bm25)")

    rr = requests.post(f"{API}/retrieval/test", headers=admin, timeout=300,
                       json={"query": "What should I do if my work computer gets stolen?", "strategy": "hybrid", "use_reranker": True}).json()
    order_rrf = sorted(rr["diagnostics"]["candidates"], key=lambda c: -c["fusion_score"])
    order_rerank = rr["diagnostics"]["candidates"]
    changed = [c["chunk_id"] for c in order_rrf] != [c["chunk_id"] for c in order_rerank]
    check("6 Reranking changes order", rr["diagnostics"]["reranked"] and changed,
          f"RRF #1 {order_rrf[0]['document_name']} -> reranked #1 {order_rerank[0]['document_name']} "
          f"(rerank {order_rerank[0]['rerank_score']})")

    in_context = {c["chunk_id"] for c in a["retrieval_metadata"]["candidates"] if c["in_context"]}
    check("7 Citations come from context", all(s["chunk_id"] in in_context for s in a["sources"]),
          f"{len(a['sources'])} sources, all in the {len(in_context)} context chunks")

    un = ask(employee, "Does the company provide free international vacations?")
    check("8 Unsupported question", un["status"] == "insufficient_context" and not un["sources"],
          f"status={un['status']} answer={un['answer'][:90]!r}")

    faq = settings.documents_dir / "General" / "Company_FAQ.md"
    original = faq.read_bytes()
    before = {d["document_name"]: d for d in requests.get(f"{API}/documents", headers=admin, timeout=30).json()}
    try:
        modified = original.replace(b"INR 50,000", b"INR 75,000")
        up = requests.post(f"{API}/documents/upload", headers=admin, timeout=600,
                           files={"file": ("Company_FAQ.md", modified, "text/markdown")}).json()
        after = {d["document_name"]: d for d in requests.get(f"{API}/documents", headers=admin, timeout=30).json()}
        bonus = ask(employee, "What is the referral bonus amount?")
        check("9 Document update", up["replaced_existing"] and up["ingestion"]["processed"] == 1
              and after["Company_FAQ.md"]["chunk_count"] == before["Company_FAQ.md"]["chunk_count"]
              and len(after) == len(before) and "75,000" in bonus["answer"],
              f"replaced={up['replaced_existing']} chunks {before['Company_FAQ.md']['chunk_count']}->"
              f"{after['Company_FAQ.md']['chunk_count']} docs {len(before)}->{len(after)} answer={bonus['answer'][:80]!r}")
    finally:
        requests.post(f"{API}/documents/upload", headers=admin, timeout=600,
                      files={"file": ("Company_FAQ.md", original, "text/markdown")})

    history = requests.get(f"{API}/conversations/{first['conversation_id']}", headers=employee, timeout=30).json()
    check("10 Persistence (records exist)", len(history["messages"]) == 4,
          f"conversation {first['conversation_id'][:8]} has {len(history['messages'])} stored messages "
          "(restart the app and re-run to confirm they survive)")

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} scenarios passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
