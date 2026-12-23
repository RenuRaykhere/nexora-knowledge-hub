# Demo video script (about 6 minutes)

A ready-made captioned recording is in [demo_video.mp4](demo_video.mp4). This file is a shot list for recording
your own narrated version. Each step says what to do on screen and what to say.
Record at 1440×900 or larger. Free recorders: the Windows Snipping Tool (screen recording) or OBS Studio.

## Before recording

1. Start Ollama: open the Ollama app, or run `ollama serve`.
2. Run `python run.py` and wait for the `Ready:` line.
3. Ask one throwaway question so the models are warm, then click **New chat**.
4. Keep the admin and employee passwords from `.env` (`BOOTSTRAP_*_PASSWORD`) at hand.

CPU-only answers take 20–60 seconds. Cut the waiting in editing, or say so on camera.

---

## 1. Introduction (0:00–0:30)

**Show:** the README title, then the login page.

**Say:** "This is Nexora Knowledge Hub, a retrieval-augmented assistant that answers employee questions from company
documents and cites the exact page. It runs entirely on free, local components: FastAPI, Streamlit, ChromaDB, BM25,
a cross-encoder reranker, and an Ollama model. It needs no cloud service and no API key. All documents are fictional."

## 2. One-command start and login (0:30–1:00)

**Show:** the terminal running `python run.py`, then sign in as `admin`.

**Say:** "One command creates the virtual environment, installs the pinned requirements, writes `.env` from
`.env.example` with generated secrets, creates the sample documents, indexes them, and starts the API and the UI.
Sign-in uses JWT, with two roles: admin and employee."

## 3. Basic retrieval with citations (1:00–1:45). DoD scenario 1

**Type:** `What is the annual leave entitlement?`

**Show:** the answer (18 days) with the `[1]` marker, then the source chip: `Leave_Policy.pdf`, page number.
Open **Sources and retrieval details**, **Sources** tab.

**Say:** "The answer is grounded in the retrieved passages. Every citation is checked against the passages the model
was actually given. Invalid citation markers are removed."

## 4. Conversational memory (1:45–2:15). Scenario 2

**Type:** `What about carry-forward?`

**Show:** the answer (5 days), then the **Retrieval** tab with the rewritten query.

**Say:** "The follow-up is rewritten into a standalone question using the conversation history, so retrieval still
finds the right section."

## 5. Hybrid retrieval and reranking (2:15–3:15). Scenarios 3–6

**Show:** the **Retrieval** tab: semantic rank, BM25 rank, RRF score and rerank score for each chunk.
Then go to **System Health → Retrieval inspector** and inspect `What is the LTA policy?`.

**Say:** "Two retrievers run in parallel. Dense search with bge-small catches paraphrases. BM25 catches exact terms
and acronyms such as LTA. Reciprocal Rank Fusion merges the two lists. A cross-encoder then rescores the top 20
candidates and keeps the best five."

## 6. Hallucination guard (3:15–3:50). Scenario 8

**Click:** **New chat**. **Type:** `Does the company provide free international vacations?`

**Show:** the "I could not find sufficient information" response. It has no sources.

**Say:** "When no passage passes the reranker's relevance threshold, the model is never called, so it cannot invent
an answer. In evaluation, all four unanswerable questions were refused."

## 7. Document upload and update (3:50–4:40). Scenario 9

**Show:** the clip button in the chat box. Attach a PDF or DOCX, wait for *1 of 1 document(s) ready*, then ask about its content.
Then open the **Document Library**: department, access level, chunk count and status. Delete the test file.

**Say:** "Uploads are validated by extension, size and file signature, then chunked, embedded and indexed
incrementally. A changed file replaces its old chunks. Unchanged files are skipped by content hash."

## 8. Roles (4:40–5:05)

**Show:** sign out and sign in as `employee`. The sidebar has no System Health or Evaluation pages, and restricted
documents are filtered out of retrieval.

## 9. Evaluation (5:05–5:45). Scenario 11

**Show:** the **Evaluation** page: the retrieval comparison table and the answer-quality metrics.

**Say:** "25 labelled questions, four retrieval configurations. Hybrid search with reranking reaches recall@5 0.976
and MRR 1.0, and it is the only configuration that returns no context for unanswerable questions. The answer
metrics: correctness 1.0, faithfulness 0.95, and an unsupported-answer rate of zero. These are real runs on a CPU,
recorded in `docs/VERIFICATION.md`."

## 10. Close (5:45–6:00)

**Say:** "Run it with one command, `python run.py`, locally, for free. The tests, the architecture notes and the
verification record are in the repository."
