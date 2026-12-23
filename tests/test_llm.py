from unittest.mock import AsyncMock, MagicMock

import pytest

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
