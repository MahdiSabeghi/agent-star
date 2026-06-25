"""
FastAPI application entry point — Intelligent Programming Tutor Assistant.

Startup sequence
────────────────
1. load_dotenv()  (via app/core/config.py import)
2. lifespan: pre-warm the LangGraph agent graph so the first request
             doesn't pay the compilation + LLM-client init cost.
3. CORS middleware (all origins in development, restricted in production).
4. Request-ID middleware (injects X-Request-ID for distributed tracing).
5. Global exception handlers (validation errors → 422, anything else → 500).
6. Routers:
     /api/chat           ← primary streaming endpoint  (stream_chat.py)
     /api/v1/chat        ← synchronous endpoint        (chat.py)
     /api/v1/chat/stream ← SSE alias under v1 prefix   (chat.py)
     /api/v1/health      ← liveness probe              (health.py)

Running locally
───────────────
  uv run tutor-api          (uses pyproject.toml [project.scripts])
  uv run uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import chat, health, stream_chat
from app.core.config import get_settings
from app.core.llm import get_model_display_name

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("tutor.main")


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Pre-warm the LangGraph agent graph on startup.

    Lazy initialisation defers graph compilation and LLM-client construction
    to the first request.  Calling get_tutor_graph() here pays that cost once
    at startup so all subsequent requests see < 1 ms overhead.
    """
    from app.agent.agent import ModelConfig, get_tutor_graph
    from app.agent.tools import TUTOR_TOOLS

    settings = get_settings()
    display_model = get_model_display_name()

    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("  Tutor Backend  v%s", __version__)
    logger.info("  Model    : %s", display_model)
    logger.info("  Tools    : %d registered", len(TUTOR_TOOLS))
    logger.info("  LangSmith: %s", "enabled" if settings.langchain_tracing_v2 else "disabled")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    graph = get_tutor_graph()
    nodes = [n for n in graph.nodes if not n.startswith("__")]
    logger.info("Agent graph pre-warmed  nodes=%s", nodes)

    yield  # ← application runs here

    logger.info("Tutor Backend shutting down.")


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Intelligent Programming Tutor Assistant",
        description=(
            "LangGraph-powered Farsi programming tutor API.\n\n"
            "**Primary endpoint:** `POST /api/chat` — SSE token stream.\n\n"
            "Set `thread_id` to the same value across turns to resume a session."
        ),
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ── Middleware ─────────────────────────────────────────────────────────────

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Content-Type"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        """Attach a unique X-Request-ID to every request for tracing."""
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Log method, path, status, and elapsed time for every request."""
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "%s %s  →  %d  (%.0f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    # ── Global exception handlers ──────────────────────────────────────────────

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """Return validation errors with Farsi-friendly context."""
        errors = exc.errors()
        farsi_message = "خطا در اعتبارسنجی درخواست. لطفاً فیلدهای ارسالی را بررسی کنید."
        logger.warning("Validation error on %s: %s", request.url.path, errors)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": farsi_message,
                "detail": errors,
            },
        )

    @app.exception_handler(Exception)
    async def global_error_handler(request: Request, exc: Exception):
        """Catch-all handler — returns 500 with Farsi error message."""
        logger.exception("Unhandled error on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "خطای داخلی سرور. لطفاً دوباره تلاش کنید.",
                "detail": f"{type(exc).__name__}: {exc}",
            },
        )

    # ── Routers ────────────────────────────────────────────────────────────────

    # Primary streaming endpoint — no version prefix for direct client access
    app.include_router(stream_chat.router, prefix="/api")

    # Versioned REST endpoints — backward compat and synchronous access
    app.include_router(chat.router,   prefix="/api/v1")
    app.include_router(health.router, prefix="/api/v1")

    # ── Root redirect to docs ──────────────────────────────────────────────────

    @app.get("/", include_in_schema=False)
    async def root():
        return JSONResponse(
            content={
                "service": "Intelligent Programming Tutor Assistant",
                "version": __version__,
                "docs": "/docs",
                "primary_endpoint": "POST /api/chat",
            }
        )

    return app


# ── Module-level app instance (used by uvicorn) ───────────────────────────────

app = create_app()


# ── CLI entry point ───────────────────────────────────────────────────────────

def run() -> None:
    """
    Programmatic entry point registered in pyproject.toml:
        [project.scripts]
        tutor-api = "app.main:run"

    Equivalent CLI:
        uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
    """
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        # Use UTF-8 log format so Persian in log lines renders correctly
        log_config={
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "()": "uvicorn.logging.DefaultFormatter",
                    "fmt": "%(asctime)s  %(levelprefix)s  %(message)s",
                    "use_colors": True,
                },
            },
            "handlers": {
                "default": {
                    "formatter": "default",
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stdout",
                },
            },
            "loggers": {
                "uvicorn": {"handlers": ["default"], "level": "INFO"},
                "uvicorn.error": {"level": "INFO"},
                "uvicorn.access": {"handlers": ["default"], "level": "INFO", "propagate": False},
            },
        },
    )


if __name__ == "__main__":
    run()
