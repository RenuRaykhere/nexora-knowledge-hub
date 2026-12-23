# Architecture

Nexora Knowledge Hub is a retrieval-augmented question-answering service over internal documents. It has three
runtime parts: a FastAPI backend that owns all logic and storage, a Streamlit frontend that talks to it only over
HTTP, and an optional local LLM served by Ollama.

```
 data/documents/  ──►  Ingestion ──►  Chroma (vectors + metadata)  ◄──┐
   (PDF/DOCX/MD/TXT)        │                                          │ rebuilt after every change
                            └──────►  SQLite (documents, runs)         │
                                       BM25 index (in memory + JSON) ──┘

 Question ─► Query rewriter ─► Semantic search ─┐
            (conversation)     BM25 search ─────┴► RRF fusion ─► Cross-encoder ─► Relevance gate
                                                                                      │
                     Citations + grounding checks ◄─ LLM (grounded prompt) ◄─ Context builder
```

## Layers

| Layer | Location | Responsibility |
|---|---|---|
| API | `backend/app/api/` | Routes, auth dependencies, request/response schemas. No business logic. |
| Services | `backend/app/services/` | One class per pipeline stage, composed by `RAGPipeline` and `ChatService`. |
| Repositories | `backend/app/repositories/` | SQLite access (`sqlite3`, no ORM). |
| Core | `backend/app/core/` | Settings, JSON logging with request IDs, security helpers, error types. |
| Container | `backend/app/container.py` | Builds every service from `Settings`; tests inject fakes for model-backed parts. |
| Frontend | `frontend/` | Streamlit UI; `services/api_client.py` is its only way to reach the backend. |

## Ingestion

1. **Discovery**: recursive scan of `DOCUMENTS_DIR` for `.pdf .docx .txt .md`. Hidden and Office lock files are ignored.
2. **Identity**: `document_id = sha256(relative path)[:16]`. It is stable across edits, so a modified file replaces its own chunks.
   `content_sha256` of the bytes decides whether a file is unchanged (skip), modified (re-process) or a byte-identical
   copy of another indexed file (recorded as `duplicate`, not embedded).
3. **Loading**: LangChain `PyPDFLoader` (per page, converted to 1-based page numbers), `Docx2txtLoader` and `TextLoader`.
   Text is NFKC-normalized, hyphenated line breaks are joined, and paragraph breaks are kept.
4. **Metadata**: department and access level come from the first folder that matches `config/metadata_mapping.json`.
   Category comes from filename keywords. Anything that can't be established is left empty, not guessed.
5. **Chunking**: `RecursiveCharacterTextSplitter`, 1000 characters with 200 overlap, splitting **per page**
   so each chunk has one exact page number. Separators prefer paragraph, then line, then sentence boundaries.
   `chunk_id = {document_id}:{page}:{index}`.
6. **Indexing**: old chunks for the document are deleted, then new ones are upserted with explicit embeddings.
   Files that disappeared from disk are removed from Chroma and SQLite. BM25 is rebuilt from Chroma whenever anything changed.

Each run is recorded in `ingestion_runs` with discovered, processed, skipped, failed and removed counts, chunk totals and duration.

### Why 1000 / 200

The sample policies are written in short sections of 2–4 paragraphs (≈400–900 characters). A 1000-character chunk
usually holds one whole section, so a rule and its exception stay together (for example carry-forward and its 3-day exception).
That is ~250 tokens: well within bge-small's 512-token limit, and five chunks still fit comfortably in a small
local model's context. The 200-character overlap keeps sentences that straddle a split retrievable from both sides.
Both values are configurable. Run `scripts/rebuild_index.py` after changing them.

## Retrieval

- **Semantic**: `BAAI/bge-small-en-v1.5` via Sentence Transformers, L2-normalized, on Chroma with cosine distance.
  Queries get BGE's retrieval instruction prefix; passages don't (as the model card recommends).
  The collection stores the embedding model name, and the app refuses to query an index built with a different model.
- **Keyword**: `rank_bm25` with Lucene-style IDF `log(1 + (N−n+0.5)/(n+0.5))`. The library's default Okapi IDF
  goes to zero or below for terms in half the corpus or more, which drops matches in small or filtered corpora.
  Tokens are lower-cased, stop-word filtered and lightly de-pluralized, so acronyms such as `LTA` match exactly.
- **Fusion**: Reciprocal Rank Fusion, `score(d) = Σ 1/(k + rank_i(d))` with `k = RRF_K = 60`. Results are de-duplicated by
  `chunk_id`, and each retriever's own score and rank are kept for diagnostics.
- **Strategy**: `semantic`, `bm25` or `hybrid`, set globally (`RETRIEVAL_STRATEGY`) or per request.
- **Filters**: department, category and access level are applied inside Chroma (`where`) and to BM25 hits, so
  restricted documents never reach the reranker or the prompt.

## Reranking and context

The top `RERANK_CANDIDATES` (20) fused candidates are scored with `cross-encoder/ms-marco-MiniLM-L6-v2`, which reads
the query and passage together. Cross-encoder scores are logits, on a different scale from cosine similarity.
If the reranker can't load, the pipeline logs a warning and continues with RRF order.

**Windowed scoring (MaxP).** MS MARCO cross-encoders are trained on short passages. A 1000-character chunk that
covers several sub-topics gets a diluted score. On this corpus, the chunk containing the mileage rate scored −11.3,
while the answering sentence alone scored +4.3. Each chunk is therefore split into overlapping sentence windows of
about `RERANK_WINDOW_CHARS` (400) characters and scored as the maximum over its windows (Dai & Callan, 2019).
Chunking for retrieval and context is unchanged.

**Relevance gate**: candidates scoring below `MIN_RERANK_SCORE` are dropped. With reranking off, the threshold is
`MIN_SEMANTIC_SIMILARITY` on cosine similarity. If nothing passes, the API returns the standard
"couldn't find sufficient information" answer **without calling the LLM**.

The context builder walks the ranked list and skips exact repeats and near-duplicates (token Jaccard ≥ 0.85).
It stops at `FINAL_CONTEXT_CHUNKS` (5) or the `CONTEXT_MAX_TOKENS` budget. Each block is wrapped in
`<document index="n" source="file, page p">` tags.

## Conversation

Every turn is stored in SQLite. For a follow-up, the last `HISTORY_MAX_TURNS` exchanges (with assistant text
truncated) are given to the **query rewriter**, which produces a standalone search query.

- With an LLM, the rewriter prompt forbids answering or adding facts.
- Without one, a heuristic anchors short or referential questions ("what about…", "it", "that") to the previous
  retrieval query.

The generator gets the original question, the rewritten query and the retrieved documents. **It never sees earlier
assistant answers**, so earlier replies can't become a source of policy.

## Generation and validation

The system prompt is the one given in the specification, plus a citation format: `[n]` after each factual sentence.
`CitationService` then:

- removes markers that point to indexes not in the context (they are never shown as sources),
- builds `sources` only from the context blocks that were cited,
- turns abstentions into the standard message with no sources,
- runs lexical grounding checks: every number in the answer must appear in the cited passages, and each sentence must
  share at least 50% of its content words with them.

If a check fails, the UI shows a warning next to the answer. These checks catch made-up figures and drift. They are
not a proof of correctness. Likewise, `confidence` is the sigmoid of the top reranker score: a retrieval relevance
indicator, not the model's certainty.

If the LLM is unreachable, the answer has status `llm_unavailable` and shows the top passages verbatim, clearly labelled.

## Security model (POC)

`AUTH_ENABLED` selects the mode:

- `false`: single-user, no login. Requests run as one local account with the admin role. The account has a
  random, unknown password, so it can't be signed into if auth is later turned on. Both servers bind to 127.0.0.1.
- `true` (default): login required; the controls below apply.

- Users live in SQLite with scrypt password hashes (N=2^14, r=8, p=1, 16-byte salt). Bootstrap accounts come from `.env`.
- JWT (HS256) bearer tokens expire after `ACCESS_TOKEN_EXPIRE_MINUTES`. There is no refresh, revocation or SSO.
- Roles: **employee** can chat, see their own conversations and see/download `employee` documents.
  **admin** can also upload, delete, run ingestion and view diagnostics and evaluation.
- Uploads are checked for extension, size and file signature (`%PDF-`, a DOCX zip containing `word/document.xml`,
  UTF-8 without NUL bytes for text). Names are reduced to `[A-Za-z0-9._-]`, and the resolved path must stay inside
  `DOCUMENTS_DIR`. Files are written atomically and never executed.
- Logs are JSON lines with a request ID and stage timings. Question text is logged only if `LOG_QUERIES=true`,
  and document text is never logged.

Limitations: no rate limiting, no account lockout, no TLS (run behind a reverse proxy), and no per-document ACLs beyond
the two access levels. It's a demonstration of the controls, not a production identity system.

## Replacing components

- Vector store: implement `VectorStore` (`services/vector_store_service.py`) and build it in `container.py`.
- LLM: `LLM_PROVIDER=groq` uses Groq's free-tier OpenAI-compatible API through the same `ChatOpenAI` integration
  (passages leave the machine in this mode). `LLM_PROVIDER=openai` with `OPENAI_BASE_URL` to use any OpenAI-compatible server. Free local options
  include LM Studio, llama.cpp server and vLLM.
- Embedding model: change `EMBEDDING_MODEL` and run `python scripts/rebuild_index.py`.
