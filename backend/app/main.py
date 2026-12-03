"""FastAPI application entry point."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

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


def _api_descriptor() -> dict:
    return {
        "name": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "health": f"{settings.api_prefix}/health",
        "capabilities": f"{settings.api_prefix}/health/capabilities",
    }


# ------------------------------------------------------------------ frontend
#
# In a container the built SPA is copied next to the backend and served from
# this same origin. That is what makes the frontend's relative `/api/v1`
# calls resolve with no proxy and no CORS: one origin, two concerns.
#
# Absent in local development, where Vite serves the frontend on its own port
# and the API answers with a JSON descriptor at `/` instead.

FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", "/app/static"))
_INDEX = FRONTEND_DIR / "index.html"

if _INDEX.is_file():
    _ASSETS = FRONTEND_DIR / "assets"
    if _ASSETS.is_dir():
        app.mount("/assets", StaticFiles(directory=_ASSETS), name="assets")

    logger.info("Serving the built frontend from %s", FRONTEND_DIR)

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        """Serve a built file, else index.html.

        Registered after the routers, so every real API route matches first.
        Two things it must not do:

        - Answer for an unmatched API path. Falling through to index.html
          would hand a client HTML where it asked for JSON, and turn a 404
          into a silent 200.
        - Serve anything outside the build directory. `path` is caller
          supplied, so it is resolved and confined before any file is read.
        """
        if path == "docs" or path.startswith(settings.api_prefix.strip("/")):
            raise HTTPException(status_code=404, detail="Not found.")

        if path:
            try:
                candidate = (FRONTEND_DIR / path).resolve()
                candidate.relative_to(FRONTEND_DIR.resolve())
            except (ValueError, OSError):
                raise HTTPException(status_code=404, detail="Not found.") from None
            if candidate.is_file():
                return FileResponse(candidate)

        return FileResponse(_INDEX)

else:

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return _api_descriptor()
