from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import auth, chat, documents, system
from backend.app.container import Container, build_container
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import KnowledgeAssistantError
from backend.app.core.logging import configure_logging, request_id_var

logger = logging.getLogger(__name__)
API_PREFIX = "/api/v1"


def _startup_tasks(container: Container, warm_models: bool) -> None:
    """Sync the index with the documents folder and load local models, off the request path."""
    if container.settings.auto_ingest_on_startup:
        try:
            summary = container.ingestion.run(trigger="startup")
            logger.info("Startup ingestion complete", extra={"processed": summary.processed, "failed": summary.failed})
        except Exception as exc:
            logger.error("Startup ingestion failed", extra={"error": str(exc)})
    if not warm_models:
        return
    try:
        container.embedder.embed_query("warm up")
        if container.reranker is not None:
            container.reranker.score("warm up", ["warm up"])
        logger.info("Models warmed up")
    except Exception as exc:
        logger.warning("Model warm-up failed", extra={"error": str(exc)})


def create_app(settings: Settings | None = None, container: Container | None = None, warm_models: bool = True) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "container", None) is None:
            app.state.container = build_container(settings)
        threading.Thread(target=_startup_tasks, args=(app.state.container, warm_models), daemon=True).start()
        logger.info("API started", extra={"environment": settings.environment})
        yield

    app = FastAPI(
        title="Nexora Knowledge Hub API",
        version="1.0.0",
        description="Employee knowledge assistant backed by hybrid retrieval, reranking and grounded generation.",
        lifespan=lifespan,
    )
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id[:64])
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration = round((time.perf_counter() - started) * 1000, 1)
        response.headers["X-Request-ID"] = request_id_var.get()
        logger.info(
            "Request completed",
            extra={"method": request.method, "path": request.url.path, "status": response.status_code,
                   "duration_ms": duration},
        )
        request_id_var.reset(token)
        return response

    @app.exception_handler(KnowledgeAssistantError)
    async def handle_app_error(_: Request, exc: KnowledgeAssistantError) -> JSONResponse:
        level = logging.WARNING if exc.status_code < 500 else logging.ERROR
        logger.log(level, "Request failed", extra={"error_code": exc.error_code, "detail": str(exc)})
        headers = {"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "detail": str(exc), "request_id": request_id_var.get()},
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": errors, "request_id": request_id_var.get()},
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=400, content={"error": "bad_request", "detail": str(exc), "request_id": request_id_var.get()}
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "detail": "An unexpected error occurred.",
                     "request_id": request_id_var.get()},
        )

    for router in (auth.router, chat.router, documents.router, system.router):
        app.include_router(router, prefix=API_PREFIX)
    return app


app = create_app()
