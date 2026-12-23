"""
LLM clients for the query path: Gemini as primary when GEMINI_API_KEY is set,
with Groq as the fallback. One key is enough: with only one, that provider answers
alone. Each exposes
`.acomplete(prompt) -> object with .text`.

Neither client waits silently on a rate limit: a 429 surfaces as
LLMRateLimitError so the API can answer "try again" instead of timing out.
"""

import httpx
from groq import RateLimitError

from src.config.settings import settings
from src.services.groq_client import LightweightGroqLLM, _CompletionResult
from src.utils.logger import logger

_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


class LLMRateLimitError(Exception):
    """The provider refused the call because a quota was exhausted."""


class GroqLLM:
    def __init__(self, model: str, api_key: str | None) -> None:
        self.model = model
        self._llm = LightweightGroqLLM(model=model, api_key=api_key)

    async def acomplete(self, prompt: str) -> _CompletionResult:
        try:
            return await self._llm.acomplete(prompt)
        except RateLimitError as e:
            raise LLMRateLimitError(f"Groq rate limit on {self.model}") from e


class GeminiLLM:
    def __init__(self, model: str, api_key: str, timeout: float = 20.0) -> None:
        self.model = model
        self._api_key = api_key
        self._timeout = timeout

    async def acomplete(self, prompt: str) -> _CompletionResult:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                _GEMINI_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self.model, "messages": [{"role": "user", "content": prompt}]},
            )
        if response.status_code == 429:
            raise LLMRateLimitError(f"Gemini rate limit on {self.model}")
        response.raise_for_status()
        text = response.json()["choices"][0]["message"].get("content") or ""
        return _CompletionResult(text=text)


class FallbackLLM:
    def __init__(self, primary: GeminiLLM, fallback: GroqLLM) -> None:
        self.primary = primary
        self.fallback = fallback

    async def acomplete(self, prompt: str) -> _CompletionResult:
        try:
            return await self.primary.acomplete(prompt)
        except Exception as e:  # noqa: BLE001 - any primary failure goes to the fallback
            # Type only: an HTTP error message can carry request details.
            logger.warning(f"Primary LLM {self.primary.model} failed ({type(e).__name__}); using Groq.")
            return await self.fallback.acomplete(prompt)


def build_llm(groq_model: str) -> GroqLLM | GeminiLLM | FallbackLLM:
    if not settings.gemini_api_key:
        return GroqLLM(model=groq_model, api_key=settings.groq_api_key)
    gemini = GeminiLLM(settings.gemini_model, settings.gemini_api_key)
    if not settings.groq_api_key:
        return gemini
    return FallbackLLM(gemini, GroqLLM(model=groq_model, api_key=settings.groq_api_key))


def is_rate_limit(error: BaseException | None) -> bool:
    """True if a rate limit is anywhere in the exception chain (the workflow wraps step errors)."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, LLMRateLimitError):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False
