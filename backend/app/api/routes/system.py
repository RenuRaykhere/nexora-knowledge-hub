import json
from dataclasses import asdict

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_container, require_admin
from backend.app.container import Container
from backend.app.core.config import PROJECT_ROOT
from backend.app.core.security import TokenPayload
from backend.app.schemas.api import IngestionSummarySchema, RetrievalTestRequest
from backend.app.services.rag_pipeline import RetrievalOptions

router = APIRouter(tags=["system"])

EVALUATION_RESULTS = PROJECT_ROOT / "evaluation" / "results" / "latest.json"


@router.get("/health")
def health(container: Container = Depends(get_container)) -> dict:
    """Liveness plus a cheap readiness view. Does not load models; the LLM check is a 3-second ping."""
    try:
        chunks = container.vector_store.count()
        vector_status = "ok"
    except Exception as exc:  # reported, not raised: health must always answer
        chunks, vector_status = None, f"error: {exc.__class__.__name__}"
    return {
        "status": "ok" if vector_status == "ok" else "degraded",
        "vector_store": vector_status,
        "indexed_chunks": chunks,
        "bm25_ready": container.bm25.is_ready,
        "ingestion_running": container.ingestion.is_running,
        "llm": container.llm.health().get("status"),
    }


@router.get("/settings/options")
def options(container: Container = Depends(get_container)) -> dict:
    s = container.settings
    return {
        "auth_enabled": s.auth_enabled,
        "strategies": ["semantic", "bm25", "hybrid"],
        "default_strategy": s.retrieval_strategy.value,
        "reranker_enabled": s.reranker_enabled,
        "departments": container.metadata_resolver.known_departments(),
        "categories": container.metadata_resolver.known_categories(),
        "allowed_extensions": list(s.allowed_extensions),
        "max_upload_size_mb": s.max_upload_size_mb,
    }


@router.get("/metrics")
def metrics(container: Container = Depends(get_container)) -> dict:
    return {
        "documents": container.documents.stats(),
        "indexed_chunks": container.vector_store.count(),
        "last_ingestion": _summarize_run(container.runs.latest()),
        "queries": container.metrics.query_summary(),
        "feedback": container.conversations.feedback_summary(),
    }


@router.get("/diagnostics")
def diagnostics(_: TokenPayload = Depends(require_admin), container: Container = Depends(get_container)) -> dict:
    s = container.settings
    reranker = container.reranker
    return {
        "vector_store": container.vector_store.info(),
        "bm25": container.bm25.info(),
        "embedding": {"model": s.embedding_model, "loaded": getattr(container.embedder, "is_loaded", None),
                      "device": s.model_device},
        "reranker": {
            "enabled": s.reranker_enabled,
            "model": s.reranker_model if s.reranker_enabled else None,
            "loaded": reranker.is_loaded if reranker else False,
            "load_error": reranker.load_error if reranker else None,
        },
        "llm": container.llm.health(),
        "retrieval": {
            "strategy": s.retrieval_strategy.value,
            "semantic_top_k": s.semantic_top_k,
            "bm25_top_k": s.bm25_top_k,
            "rrf_k": s.rrf_k,
            "rerank_candidates": s.rerank_candidates,
            "final_context_chunks": s.final_context_chunks,
            "min_rerank_score": s.min_rerank_score,
            "min_semantic_similarity": s.min_semantic_similarity,
        },
        "chunking": {"chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap},
        "documents": container.documents.stats(),
        "last_ingestion": _summarize_run(container.runs.latest()),
    }


@router.post("/ingestion/run", response_model=IngestionSummarySchema)
def run_ingestion(
    force: bool = False, _: TokenPayload = Depends(require_admin), container: Container = Depends(get_container)
) -> IngestionSummarySchema:
    summary = container.ingestion.run(trigger="api", force=force)
    return IngestionSummarySchema(**summary.to_dict())


@router.post("/retrieval/test")
def retrieval_test(
    body: RetrievalTestRequest, _: TokenPayload = Depends(require_admin), container: Container = Depends(get_container)
) -> dict:
    """Run retrieval only (no LLM) and return ranked candidates with every stage's scores."""
    defaults = container.pipeline.default_options()
    opts = RetrievalOptions(
        strategy=body.strategy or defaults.strategy,
        use_reranker=defaults.use_reranker if body.use_reranker is None else body.use_reranker,
    )
    outcome = container.pipeline.retrieve(body.query, opts)
    return {"diagnostics": asdict(outcome.diagnostics), "context": [asdict(b) for b in outcome.context.blocks]}


@router.get("/evaluation/results")
def evaluation_results(_: TokenPayload = Depends(require_admin)) -> dict:
    if not EVALUATION_RESULTS.exists():
        return {"available": False}
    return {"available": True, **json.loads(EVALUATION_RESULTS.read_text(encoding="utf-8"))}


def _summarize_run(run: dict | None) -> dict | None:
    if run is None:
        return None
    return {k: v for k, v in run.items() if k != "details"}
