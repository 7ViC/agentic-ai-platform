"""
Agentic AI Enterprise Operations Platform — Main Application.
Uses Google Gemini for LLM and BigQuery for data storage.
"""

import time
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app import __version__
from app.api.routes.approvals import router as approvals_router
from app.api.routes.knowledge import router as knowledge_router
from app.api.routes.tasks import router as tasks_router
from app.api.routes.tickets import router as tickets_router
from app.api.websocket import router as ws_router
from app.config import get_settings
from app.core.memory import get_memory_store
from app.core.tools import get_tool_registry
from app.models.database import get_store

settings = get_settings()
logger = structlog.get_logger(__name__)

_start_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _start_time
    _start_time = time.time()

    logger.info("starting_up", env=settings.app_env, version=__version__)

    # Initialize BigQuery store
    store = get_store()
    await store.init()
    logger.info("data_store_initialized")

    # Initialize tool registry
    registry = get_tool_registry()
    logger.info("tools_registered", count=len(registry._tools))

    # Initialize memory store
    get_memory_store()
    logger.info("memory_store_initialized")

    yield

    logger.info("shutting_down")
    await store.close()


app = FastAPI(
    title=settings.app_name,
    description=(
        "An Agentic AI platform using Google Gemini-based autonomous agents "
        "to automate enterprise workflows, with BigQuery for persistent storage."
    ),
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = (time.monotonic() - start) * 1000
    logger.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=round(duration_ms, 2),
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


app.include_router(tasks_router, prefix="/api/v1")
app.include_router(tickets_router, prefix="/api/v1")
app.include_router(approvals_router, prefix="/api/v1")
app.include_router(knowledge_router, prefix="/api/v1")
app.include_router(ws_router)


@app.get("/", tags=["Health"])
async def root():
    return {
        "name": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "status": "operational",
        "llm": "Google Gemini",
        "database": "BigQuery",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    memory = get_memory_store()
    registry = get_tool_registry()

    return {
        "status": "healthy",
        "version": __version__,
        "environment": settings.app_env,
        "llm_provider": "Google Gemini",
        "llm_model": settings.gemini_model,
        "data_store": "BigQuery" if get_store()._use_bigquery else "in-memory",
        "agents_available": 4,
        "tools_registered": len(registry._tools),
        "memory_stats": memory.stats(),
        "uptime_seconds": round(time.time() - _start_time, 2),
    }


@app.get("/api/v1/tools", tags=["Tools"])
async def list_tools():
    registry = get_tool_registry()
    return {"tools": registry.list_tools(), "total": len(registry._tools)}


@app.get("/dashboard", tags=["Dashboard"])
async def dashboard():
    """Serve the web dashboard UI."""
    html_path = Path(__file__).parent / "static" / "dashboard.html"
    return FileResponse(html_path, media_type="text/html")
