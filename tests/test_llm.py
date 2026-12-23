import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.llm import (
    FallbackLLM,
    GeminiLLM,
    GroqLLM,
    LLMRateLimitError,
    build_llm,
    is_rate_limit,
)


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


@pytest.mark.parametrize("gemini, groq, expected", [
    ("g", "q", FallbackLLM),
    ("g", None, GeminiLLM),
    (None, "q", GroqLLM),
])
def test_one_provider_key_is_enough(mocker, gemini, groq, expected):
    mocker.patch("src.services.llm.settings.gemini_api_key", gemini)
    mocker.patch("src.services.llm.settings.groq_api_key", groq)
    mocker.patch.dict("os.environ")
    os.environ.pop("GROQ_API_KEY", None)  # the Groq SDK also reads it by itself

    assert isinstance(build_llm("model"), expected)
