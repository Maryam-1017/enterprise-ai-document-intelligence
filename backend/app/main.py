"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api import auth, chat, documents, system
from app.config import get_settings
from app.database.session import init_db

settings = get_settings()

logging.basicConfig(
    level=logging.INFO if settings.environment != "test" else logging.WARNING,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()

    # Report the active AI stack at boot. Running on the lexical fallback
    # without noticing is the single easiest way to misread a demo.
    from app.embeddings.registry import get_embedder
    from app.llm.registry import get_llm

    embedder = get_embedder()
    llm = get_llm()
    logger.info(
        "Ready: embeddings=%s(%s, dim=%d) llm=%s(%s) db=%s",
        embedder.name,
        embedder.model_id,
        embedder.dimension,
        llm.name,
        llm.model,
        "postgresql" if settings.is_postgres else "sqlite",
    )
    if not embedder.semantic:
        logger.warning("Lexical fallback embeddings in use - see /api/v1/health/capabilities.")

    from app.jobs.queue import requeue_stale_jobs, shutdown_queue

    requeue_stale_jobs()
    try:
        yield
    finally:
        shutdown_queue()


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Retrieval-augmented question answering over an organization's documents, "
        "with answers grounded in verifiable citations."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log the detail, return a generic message.

    Stack traces and exception text can carry file paths and query fragments;
    they belong in the log, not in an HTTP response.
    """
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check the server logs for details."},
    )


for router in (auth.router, documents.router, chat.router, system.router):
    app.include_router(router, prefix=settings.api_prefix)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "name": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "health": f"{settings.api_prefix}/health",
        "capabilities": f"{settings.api_prefix}/health/capabilities",
    }
