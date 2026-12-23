from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.chroma import ChromaService
from src.services.llm import FallbackLLM, LLMRateLimitError, is_rate_limit


@pytest.mark.asyncio
async def test_fallback_is_used_when_primary_fails():
    primary = MagicMock(model="gemini")
    primary.acomplete = AsyncMock(side_effect=RuntimeError("boom"))
    fallback = MagicMock()
    fallback.acomplete = AsyncMock(return_value="ok")

    assert await FallbackLLM(primary, fallback).acomplete("hi") == "ok"


def test_rate_limit_is_found_through_wrapped_exceptions():
    try:
        try:
            raise LLMRateLimitError("quota")
        except LLMRateLimitError as e:
            raise RuntimeError("workflow step failed") from e
    except RuntimeError as wrapped:
        assert is_rate_limit(wrapped)
    assert not is_rate_limit(RuntimeError("other"))


@pytest.mark.asyncio
async def test_search_caps_chunks_per_document():
    collection = MagicMock()
    collection.query.return_value = {
        "ids": [["a0", "a1", "a2", "b0"]],
        "documents": [["1", "2", "3", "4"]],
        "metadatas": [[{"source_doc_id": d} for d in "aaab"]],
        "distances": [[0.1, 0.2, 0.3, 0.4]],
    }
    service = ChromaService.__new__(ChromaService)
    service.get_collection = lambda: collection

    results = await service.hybrid_search("q", n_results=3)

    assert [r["id"] for r in results] == ["a0", "a1", "b0"]
