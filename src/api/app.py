import math
import os
import time
from collections.abc import Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from llama_index.core.workflow import WorkflowTimeoutError
from pydantic import BaseModel, Field, StringConstraints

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
# by client IP (last X-Forwarded-For hop, falling back to the raw peer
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
        raise HTTPException(
            status_code=429,
            detail="Too many requests - slow down and try again shortly.",
            headers={"Retry-After": str(max(1, math.ceil(window_start + window_seconds - now)))},
        )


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

app = FastAPI(
    title="Project Aether RAG API",
    description=(
        "Answers questions from the Markdown documents in `portfolio/` and names the documents it used. "
        "[Demo page](/ui/) · [Source code](https://github.com/gabaoun/Project-Aether)"
    ),
    lifespan=lifespan,
)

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
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)] = Field(
        ..., description="The question, in plain text.", examples=["What did Gabriel build at ZWIM?"]
    )

class QueryResponse(BaseModel):
    answer: str = Field(..., description="The answer, in simple Markdown (bold, inline code, lists).")
    from_cache: bool = Field(..., description="True when the same question was answered in the last hour.")
    source_nodes: list[str] = Field([], description="File names of the documents sent to the model.")

_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    429: {"description": "More than 10 questions a minute from one client, or the model quota is used up."},
    500: {"description": "The question could not be answered."},
    503: {"description": "Search or the requested engine is not available on this server."},
}


def _source_names(metadatas: Iterable[dict[str, Any]]) -> list[str]:
    """File names behind an answer, without repeats and in the order the model read them."""
    names: list[str] = []
    for meta in metadatas:
        fname = meta.get("file_name") or meta.get("file_path") or meta.get("filename") or meta.get("source")
        name = os.path.basename(str(fname)) if fname else ""
        if name and name.lower() != "unknown" and name not in names:
            names.append(name)
    return names


def _query_error(error: Exception, body: QueryRequest, endpoint: str) -> HTTPException:
    # Log the length, not the text: queries can contain personal data.
    logger.error(f"{endpoint} failed (query length {len(body.query)}): {type(error).__name__}: {error}")
    if is_rate_limit(error):
        return HTTPException(
            status_code=429,
            detail="The free model quota is used up for now. Please try again in a minute.",
            headers={"Retry-After": "60"},
        )
    if isinstance(error, WorkflowTimeoutError):
        return HTTPException(status_code=504, detail="The models took too long to answer. Please try again.")
    detail = str(error) if settings.debug else "An error occurred during query processing."
    return HTTPException(status_code=500, detail=detail)


@app.get("/", summary="Links to the demo and the API docs")
async def root() -> dict[str, str]:
    return {"message": "Project Aether API is running", "docs": "/docs", "ui": "/ui"}

@app.get("/health", summary="Liveness and search readiness")
async def health() -> dict[str, str | bool]:
    return {"status": "ok", "retrieval_ready": retrieval_wf is not None}

@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question",
    responses={**_ERROR_RESPONSES, 504: {"description": "The models took too long to answer."}},
)
async def query_docs(request: Request, body: QueryRequest):
    """Answers from the documents in `portfolio/`, through the LlamaIndex workflow."""
    if not retrieval_wf:
        raise HTTPException(status_code=503, detail="Search index is not initialized.")
    _enforce_rate_limit(request, "query", limit=10, window_seconds=60)

    try:
        # RetrievalWorkflow's final step always returns StopEvent(result={...}) -
        # a dict - but Workflow.run()'s generic RunResultT is unbound in the stub.
        with stage_timer("query_total", endpoint="/query") as fields:
            result = cast(dict[str, Any], await retrieval_wf.run(query=body.query))
            fields["from_cache"] = bool(result.get("from_cache", False))
        return QueryResponse(
            answer=result["answer"],
            from_cache=result.get("from_cache", False),
            source_nodes=_source_names(getattr(n, "metadata", None) or {} for n in result.get("source_nodes", [])),
        )
    except Exception as e:  # noqa: BLE001 - boundary catch, must degrade gracefully rather than crash the pipeline
        raise _query_error(e, body, "/query")

@app.post(
    "/query/langchain",
    response_model=QueryResponse,
    summary="Ask a question through LangChain (off by default)",
    responses=_ERROR_RESPONSES,
)
async def query_docs_langchain(request: Request, body: QueryRequest):
    """
    Same request and response as `/query`, but through a LangChain LCEL chain
    instead of the LlamaIndex workflow. Both search the same documents; this
    chain has no query rewriting, relevance check or cache. It answers 503
    unless the server sets `ENABLE_LANGCHAIN_ENGINE=true`, as the public demo
    does not.
    """
    if not langchain_chain:
        raise HTTPException(status_code=503, detail="The LangChain engine is not enabled on this server.")
    _enforce_rate_limit(request, "query", limit=10, window_seconds=60)

    try:
        with stage_timer("query_total", endpoint="/query/langchain"):
            result = await langchain_chain.aquery(body.query)
        return QueryResponse(
            answer=result["answer"],
            from_cache=result["from_cache"],
            source_nodes=_source_names(result["source_nodes"]),
        )
    except Exception as e:  # noqa: BLE001 - boundary catch, must degrade gracefully rather than crash the pipeline
        raise _query_error(e, body, "/query/langchain")
