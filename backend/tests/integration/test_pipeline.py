from backend.app.core.config import RetrievalStrategy
from backend.app.core.exceptions import LLMUnavailableError
from backend.app.models.domain import AnswerStatus
from backend.app.services.memory_service import ConversationMemory
from backend.app.services.rag_pipeline import RetrievalOptions
from backend.app.services.vector_store_service import SearchFilters


def _options(strategy=RetrievalStrategy.HYBRID, rerank=True, **filters):
    return RetrievalOptions(strategy=strategy, use_reranker=rerank, filters=SearchFilters(**filters))


def test_hybrid_retrieval_fuses_both_retrievers(indexed_container):
    outcome = indexed_container.pipeline.retrieve("annual leave entitlement days", _options(rerank=False))
    d = outcome.diagnostics
    assert d.semantic_candidates > 0 and d.bm25_candidates > 0
    assert any(c["semantic_rank"] and c["bm25_rank"] for c in d.candidates)
    assert all(c["fusion_score"] is not None for c in d.candidates)
    assert outcome.context.blocks[0].document_name in {"Leave_Policy.pdf", "HR_Handbook.pdf"}


def test_strategy_switch_controls_retrievers(indexed_container):
    bm25 = indexed_container.pipeline.retrieve("LTA eligibility", _options(RetrievalStrategy.BM25, rerank=False))
    assert bm25.diagnostics.semantic_candidates == 0 and bm25.diagnostics.bm25_candidates > 0
    assert bm25.context.blocks[0].document_name == "Employee_Benefits.pdf"
    semantic = indexed_container.pipeline.retrieve("LTA eligibility", _options(RetrievalStrategy.SEMANTIC, rerank=False))
    assert semantic.diagnostics.bm25_candidates == 0 and semantic.diagnostics.semantic_candidates > 0


def test_reranker_reorders_candidates(indexed_container):
    outcome = indexed_container.pipeline.retrieve("How do I report a security incident?", _options())
    assert outcome.diagnostics.reranked
    scores = [c["rerank_score"] for c in outcome.diagnostics.candidates]
    assert scores == sorted(scores, reverse=True)


def test_answer_has_citations_from_context(indexed_container):
    result = indexed_container.pipeline.answer("What is the annual leave entitlement?", _options())
    assert result.status is AnswerStatus.ANSWERED
    context_ids = {c["chunk_id"] for c in result.diagnostics.candidates if c["in_context"]}
    assert result.sources and all(s.chunk_id in context_ids for s in result.sources)
    assert result.confidence is not None and 0 <= result.confidence <= 1


def test_no_relevant_context_returns_insufficient_without_calling_llm(indexed_container, fake_llm):
    result = indexed_container.pipeline.answer("zebra quantum xylophone", _options())
    assert result.status is AnswerStatus.INSUFFICIENT_CONTEXT
    assert result.sources == []
    assert fake_llm.prompts == []


def test_llm_abstention_yields_no_sources(indexed_container, fake_llm):
    fake_llm.response = "I couldn't find sufficient information about this in the available company documents."
    result = indexed_container.pipeline.answer("Does the company provide free international vacations?", _options())
    assert result.status is AnswerStatus.INSUFFICIENT_CONTEXT and result.sources == []


def test_llm_outage_returns_labelled_excerpts(indexed_container, fake_llm):
    fake_llm.response = LLMUnavailableError("connection refused")
    result = indexed_container.pipeline.answer("What is the annual leave entitlement?", _options())
    assert result.status is AnswerStatus.LLM_UNAVAILABLE
    assert "language model is currently unavailable" in result.answer
    assert result.sources


def test_follow_up_uses_rewritten_query(indexed_container, fake_llm):
    fake_llm.rewrite = "What is the carry-forward policy for unused annual leave?"
    memory = ConversationMemory(
        turns=[], last_retrieval_query="What is our leave policy?"
    )
    memory.turns.append(type("T", (), {"role": "user", "content": "What is our leave policy?"})())
    outcome = indexed_container.pipeline.retrieve("What about carry-forward?", _options(), memory)
    assert outcome.diagnostics.query_rewritten and outcome.diagnostics.rewrite_method == "llm"
    assert any("carry forward" in b.text.lower() for b in outcome.context.blocks)


def test_metadata_filters_limit_results(indexed_container):
    outcome = indexed_container.pipeline.retrieve(
        "security policy", _options(departments=["Information Technology"])
    )
    assert outcome.context.blocks
    assert {b.document_name for b in outcome.context.blocks} == {"IT_Security_Policy.pdf"}
