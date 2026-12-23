from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from groq import RateLimitError
from langchain_core.runnables import RunnableLambda

from src.models.exceptions import RetrievalException
from src.pipeline.langchain_chain import _QA_PROMPT, LangChainRAGChain
from src.services.llm import LLMRateLimitError


@pytest.fixture
def mock_index():
    mock = MagicMock()
    mock.search = AsyncMock(return_value=[
        {"id": "doc1", "content": "Aether is a RAG engine.", "metadata": {"file_name": "readme.md"}, "score": 0.1}
    ])
    return mock


@pytest.mark.asyncio
async def test_aquery_returns_answer_and_sources(mocker, mock_index):
    chain = LangChainRAGChain(index=mock_index)
    mocker.patch.object(chain, "_invoke_with_retry", AsyncMock(return_value="Aether is a RAG engine."))

    result = await chain.aquery("What is Aether?")

    assert result["answer"] == "Aether is a RAG engine."
    assert result["from_cache"] is False
    assert result["source_nodes"] == [{"file_name": "readme.md"}]
    mock_index.search.assert_awaited()


@pytest.mark.asyncio
async def test_aquery_rejects_empty_query(mock_index):
    chain = LangChainRAGChain(index=mock_index)

    with pytest.raises(RetrievalException):
        await chain.aquery("")


@pytest.mark.asyncio
async def test_aquery_wraps_retrieval_failure(mocker, mock_index):
    mock_index.search = AsyncMock(side_effect=RuntimeError("index unreachable"))
    chain = LangChainRAGChain(index=mock_index)

    with pytest.raises(RetrievalException):
        await chain.aquery("What is Aether?")


@pytest.mark.asyncio
async def test_aquery_searches_once_and_sends_the_context(mocker, mock_index):
    chain = LangChainRAGChain(index=mock_index)
    invoke = mocker.patch.object(chain, "_invoke_with_retry", AsyncMock(return_value="ok"))

    await chain.aquery("What is Aether?")
    mock_index.search.assert_awaited_once()
    invoke.assert_awaited_once_with("Aether is a RAG engine.", "What is Aether?")

    mock_index.search = AsyncMock(return_value=[])
    await chain.aquery("Unanswerable question")
    assert invoke.await_args.args[0] == "No relevant context found."


@pytest.mark.asyncio
async def test_rate_limit_is_not_retried_and_stays_detectable(mocker, mock_index):
    chain = LangChainRAGChain(index=mock_index)
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    chain._chain = MagicMock()
    chain._chain.ainvoke = AsyncMock(side_effect=RateLimitError("quota", response=response, body=None))

    with pytest.raises(LLMRateLimitError):
        await chain.aquery("What is Aether?")

    chain._chain.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_prompt_reaches_the_model_with_context_and_question(mock_index):
    chain = LangChainRAGChain(index=mock_index)
    prompts = []
    chain._chain = _QA_PROMPT | RunnableLambda(lambda p: prompts.append(p.to_string()) or "answer")

    assert (await chain.aquery("What is Aether?"))["answer"] == "answer"
    assert "Aether is a RAG engine." in prompts[0] and "What is Aether?" in prompts[0]
