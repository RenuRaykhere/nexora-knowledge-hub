# Verification record

What was run, on what, and what it showed. All numbers come from actual runs on the development machine:
Windows 11, Python 3.13, CPU only, `bge-small-en-v1.5`, `ms-marco-MiniLM-L6-v2`, and `qwen2.5:3b` on Ollama 0.40.
Nothing here is estimated.

## Automated tests

`python run.py test`: **68 passed**. These cover chunking, normalization, RRF, BM25 (including snapshot reload and
access filters), context de-duplication and budget, citation validation and marker repair, grounding checks, query
rewriting (LLM and heuristic), MaxP windows, password hashing, JWT, upload validation, path traversal, metadata
mapping, incremental ingestion (new, unchanged, modified, deleted, duplicate, corrupted and empty files),
persistence across container rebuilds, every API endpoint, role enforcement, and single-user (no-login) mode.
Model-backed parts are faked in these tests. Chroma, BM25, SQLite, the loaders and FastAPI run for real.

## Definition-of-Done scenarios (live system, real models, Ollama)

`python scripts/verify_scenarios.py` against `python run.py` (auth mode on at the time): **10/10 passed**.

| # | Scenario | Observed |
|---|---|---|
| 1 | Basic retrieval | "Eligible full-time employees receive 18 days of annual paid leave per calendar year [1]", cited Leave_Policy.pdf |
| 2 | Contextual memory | "What about carry-forward?" was rewritten by the LLM to "What is the carry-forward policy?"; the answer gave 5 days from Leave_Policy.pdf |
| 3 | Keyword search | BM25-only rank 1 for "What is the LTA policy?" = Employee_Benefits.pdf |
| 4 | Semantic search | "How much time off can employees take every year?": semantic rank 1 = Leave_Policy.pdf (the query never uses the word "leave") |
| 5 | Hybrid RRF | Reported fusion scores equal `1/(60+r_sem) + 1/(60+r_bm25)` |
| 6 | Reranking | Cross-encoder order differs from RRF order for "What should I do if my work computer gets stolen?" |
| 7 | Citations | Every returned source's `chunk_id` is one of the context chunks |
| 8 | Unsupported question | "Does the company provide free international vacations?" → `insufficient_context`, no sources, no LLM call |
| 9 | Document update | Re-uploading a modified Company_FAQ.md replaced it (chunks 2→2, documents 9→9) and the answer reflected the new value. The original was restored afterwards |
| 10 | Persistence | After stopping and restarting both servers: same conversation (4 messages), 32 chunks, 9 documents; startup ingestion skipped all 9 files (nothing re-embedded) |
| 11 | Evaluation | See below |
| 12 | UI usability | Driven headlessly with Streamlit `AppTest` against the live API: wrong password rejected (auth mode), welcome screen, suggestion click → cited answer with source chips, Document Library / System Health / Evaluation pages render with 0 exceptions. In single-user mode: no login screen, file attach enabled, typed question answered with citations. Upload→ask→delete of a new DOCX was verified through the same API calls the attach button uses |

Not verified automatically: how the page looks in a real browser (layout and CSS), and uploading through the browser's
file picker itself. Please check these by hand.

## Retrieval benchmark (`python run.py eval`, 25 questions, k = 5)

| Configuration | P@5 | R@5 | MRR | Hit@5 | Unanswerable w/ context | Mean ms | p95 ms |
|---|---|---|---|---|---|---|---|
| Vector only | 0.619 | 0.889 | 0.976 | 1.000 | 1.00 | 1182 | 5382 |
| BM25 only | 0.495 | 0.936 | 0.857 | 0.952 | 0.75 | 626 | 5347 |
| Hybrid (RRF) | 0.562 | 0.913 | 0.968 | 1.000 | 1.00 | 662 | 5008 |
| Hybrid + rerank | 0.591 | **0.976** | **1.000** | **1.000** | **0.00** | 1974 | 6530 |

What the table shows:
- BM25 alone is weakest on paraphrased (semantic) questions: MRR 0.53 vs 1.00 for vector search.
  Vector alone is weakest on conflict questions (MRR 0.83). RRF fixes both, and reranking brings every question type to MRR 1.0.
- Only the reranker can tell irrelevant from relevant. Without it, 75–100% of unanswerable questions still produce
  "relevant" context. With the calibrated reranker gate, none do.
- P@5 stays near 0.6 because most questions have only one relevant document, while five chunks are returned.
- p95 latency includes first-call model warm-up and LLM-based query rewriting for follow-ups.

## Answer quality (hybrid + rerank, qwen2.5:3b)

| Metric | Value | Meaning |
|---|---|---|
| Answer correctness | 1.00 | expected facts present, among answered answerable questions |
| Faithfulness | 0.95 | answers passing the grounding checks |
| Citation correctness | 0.89 | share of cited documents that are actually relevant |
| Answer relevance | 0.79 | embedding cosine between question and answer |
| Unsupported-answer rate | **0.00** | answers given to the 4 unanswerable questions |
| False-abstention rate | 0.095 | 2 of 21 answerable questions refused (Q08 mileage: the LLM refused; Q12 vendor gift: below the gate) |
| Mean latency | 25 s | CPU-only generation |

Observed weaknesses of the 3B model: on Q20 it gave the correct 2-day WFH figure but didn't mention that the
FAQ says 3. On Q16 it added an unrelated per-diem figure. On Q15 it wrote `[L1]` instead of `[1]`. The citation parser
now accepts that form (`[L1]`, `[Doc 1]`); the run above predates that fix. Larger Ollama models, or Groq's
`llama-3.3-70b-versatile`, should improve these with no code changes. That has not been measured here.

## Relevance-gate calibration

Top cross-encoder score per question, with MaxP windows of 400 characters (`RERANK_WINDOW_CHARS`):

- answerable questions: −5.99 (Q12) to 10.20; all others ≥ −2.34
- unanswerable questions: −11.06 to −6.11 (Q22)

`MIN_RERANK_SCORE = -5.0` sits between those ranges. Before MaxP, whole-chunk scoring put the answerable mileage
question at −11.13, below every unanswerable question, so no single threshold worked. That's why windowed scoring
was added. Caveat: the threshold was chosen on the evaluation set itself, so these gate results are optimistic for
unseen questions and corpora. Re-calibrate when the document set changes.

## Environment notes

- Model weights were fetched from Hugging Face over a slow, stalling link. `run.py` sets `HF_HUB_DISABLE_XET=1`
  and switches to `HF_HUB_OFFLINE=1` once both models are cached.
- Groq support (`LLM_PROVIDER=groq`) is covered by unit tests for endpoint, model and key handling. It was **not
  called live**, because no Groq API key was available.
