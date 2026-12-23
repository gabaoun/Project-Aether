import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config.settings import settings
from src.pipeline.retrieval import RetrievalWorkflow
from src.services.llm import is_rate_limit
from src.services.local_index import LocalIndex
from src.utils.logger import logger
from src.utils.timing import stage_timer

# Global variables for the search index and workflow
index = None
retrieval_wf = None
langchain_chain = None

# Single-instance, in-memory fixed-window rate limiter (Render free-tier runs
# one uvicorn process, so no need for a shared limiter store). Keyed
# by client IP (X-Forwarded-For first hop, falling back to the raw peer
# address) + bucket name, one bucket per endpoint group.
_RATE_LIMIT_BUCKETS: dict[str, tuple[float, int]] = {}
_RATE_LIMIT_MAX_TRACKED = 5000


def _client_key(request: Request) -> str:
    # The client controls the leftmost X-Forwarded-For entries; the rightmost one is
    # appended by the trusted reverse proxy (Render), so it is the only one to rely on.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, bucket: str, limit: int, window_seconds: float = 60.0) -> None:
    # Bound memory under a spoofed-IP flood rather than let the dict grow forever.
    if len(_RATE_LIMIT_BUCKETS) > _RATE_LIMIT_MAX_TRACKED:
        # Drop only the oldest windows instead of resetting everyone's limit at once.
        oldest = sorted(_RATE_LIMIT_BUCKETS, key=lambda k: _RATE_LIMIT_BUCKETS[k][0])
        for stale in oldest[: len(oldest) // 2]:
            del _RATE_LIMIT_BUCKETS[stale]

    key = f"{bucket}:{_client_key(request)}"
    now = time.monotonic()
    window_start, count = _RATE_LIMIT_BUCKETS.get(key, (now, 0))
    if now - window_start >= window_seconds:
        window_start, count = now, 0
    count += 1
    _RATE_LIMIT_BUCKETS[key] = (window_start, count)
    if count > limit:
        raise HTTPException(status_code=429, detail="Too many requests - slow down and try again shortly.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global index, retrieval_wf, langchain_chain

    try:
        # Initialize search infrastructure on startup
        index = LocalIndex()
        retrieval_wf = RetrievalWorkflow(index=index)

        # langchain-core alone adds ~230-290MB RSS on import (measured
        # 2026-08-14) - same OOM risk on Render's 512MB free tier as the
        # reranker below, so it gets the same opt-in treatment: off by
        # default, and the import itself (not just the instantiation)
        # stays inside this branch so it never touches memory unless asked.
        if settings.enable_langchain_engine:
            from src.pipeline.langchain_chain import LangChainRAGChain

            langchain_chain = LangChainRAGChain(index=index)
            logger.info("LangChain engine enabled.")
        else:
            logger.info("LangChain engine disabled via settings.enable_langchain_engine (default) - skipping import to save memory on constrained hosts.")

        logger.info("API Startup: portfolio retrieval ready.")
    except Exception as e:  # noqa: BLE001 - boundary catch, must degrade gracefully rather than crash the pipeline
        logger.error(f"Startup failed: {e}")
        logger.warning("API starting in degraded mode due to infrastructure error.")
    
    yield

app = FastAPI(title="Project Aether RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_STATIC_DIR = Path(__file__).parent / "static"
app.mount("/ui", StaticFiles(directory=_STATIC_DIR, html=True), name="ui")

class QueryRequest(BaseModel):
    # Bounds the token cost (and $ cost) a single request can push through
    # the LLM - a recruiter question is never anywhere near 1000 chars.
    query: str = Field(..., min_length=1, max_length=1000)

class QueryResponse(BaseModel):
    answer: str
    from_cache: bool
    source_nodes: list[str] = []

@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Project Aether API is running", "docs": "/docs", "ui": "/ui"}

@app.get("/health")
async def health():
    return {"status": "ok", "retrieval_ready": retrieval_wf is not None}

@app.post("/query", response_model=QueryResponse)
async def query_docs(request: Request, body: QueryRequest):
    if not retrieval_wf:
        raise HTTPException(status_code=503, detail="Search index is not initialized.")
    _enforce_rate_limit(request, "query", limit=20, window_seconds=60)

    try:
        # RetrievalWorkflow's final step always returns StopEvent(result={...}) -
        # a dict - but Workflow.run()'s generic RunResultT is unbound in the stub.
        with stage_timer("query_total", endpoint="/query") as fields:
            result = cast(dict[str, Any], await retrieval_wf.run(query=body.query))
            fields["from_cache"] = bool(result.get("from_cache", False))
        source_nodes = result.get("source_nodes", [])
        sources = []
        for n in source_nodes:
            meta = getattr(n, "metadata", {}) or {}
            fname = meta.get("file_name") or meta.get("file_path") or meta.get("filename") or meta.get("source")
            if fname:
                name = os.path.basename(str(fname))
                if name and name.lower() != "unknown" and name not in sources:
                    sources.append(name)

        return QueryResponse(
            answer=result["answer"],
            from_cache=result.get("from_cache", False),
            source_nodes=sources
        )
    except Exception as e:  # noqa: BLE001 - boundary catch, must degrade gracefully rather than crash the pipeline
        # Log the length, not the text: queries can contain personal data.
        logger.error(f"Query failed (query length {len(body.query)}): {e}")
        if is_rate_limit(e):
            raise HTTPException(
                status_code=429,
                detail="The free model quota is used up for now. Please try again in a minute.",
                headers={"Retry-After": "60"},
            )
        detail = str(e) if settings.debug else "An error occurred during query processing."
        raise HTTPException(status_code=500, detail=detail)

@app.post("/query/langchain", response_model=QueryResponse)
async def query_docs_langchain(request: Request, body: QueryRequest):
    """
    Same query surface as /query, but orchestrated through a LangChain LCEL
    chain instead of the LlamaIndex Workflow - both read the same portfolio
    Cloud index, so results are directly comparable between engines.
    """
    if not langchain_chain:
        raise HTTPException(status_code=503, detail="Search index is not initialized.")
    _enforce_rate_limit(request, "query", limit=20, window_seconds=60)

    try:
        result = await langchain_chain.aquery(body.query)
        source_nodes = []
        for meta in result.get("source_nodes", []):
            fname = meta.get("file_name") or meta.get("file_path") or meta.get("filename") or meta.get("source")
            if fname:
                name = os.path.basename(str(fname))
                if name and name.lower() != "unknown" and name not in source_nodes:
                    source_nodes.append(name)

        return QueryResponse(
            answer=result["answer"],
            from_cache=result.get("from_cache", False),
            source_nodes=source_nodes
        )
    except Exception as e:  # noqa: BLE001 - boundary catch, must degrade gracefully rather than crash the pipeline
        logger.error(f"LangChain query failed: {body.query} - Error: {e}")
        detail = str(e) if settings.debug else "An error occurred during query processing."
        raise HTTPException(status_code=500, detail=detail)
