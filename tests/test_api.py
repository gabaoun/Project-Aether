from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from llama_index.core.workflow import WorkflowTimeoutError

import src.api.app as api_app
from src.api.app import app
from src.services.llm import LLMRateLimitError

client = TestClient(app)


@pytest.fixture(autouse=True)
def fresh_rate_limits():
    api_app._RATE_LIMIT_BUCKETS.clear()


@pytest.fixture
def mock_retrieval_wf(mocker):
    mock_wf = MagicMock()
    # Mock the run method of the workflow
    mock_wf.run = AsyncMock(return_value={
        "answer": "Test Answer",
        "from_cache": False,
        "source_nodes": []
    })
    return mock_wf

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_query_endpoint_uninitialized():
    api_app.retrieval_wf = None
    
    response = client.post("/query", json={"query": "test"})
    assert response.status_code == 503
    assert "not initialized" in response.json()["detail"]

def test_query_endpoint_success(mock_retrieval_wf, mocker):
    # Set the global retrieval_wf in the app module
    mocker.patch("src.api.app.retrieval_wf", mock_retrieval_wf)
    
    response = client.post("/query", json={"query": "What is Aether?"})
    
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Test Answer"
    assert data["from_cache"] is False
    
    mock_retrieval_wf.run.assert_called_once_with(query="What is Aether?")

def test_query_endpoint_error(mock_retrieval_wf, mocker):
    # Mock an error during retrieval
    mock_retrieval_wf.run = AsyncMock(side_effect=Exception("Retrieval failed"))
    mocker.patch("src.api.app.retrieval_wf", mock_retrieval_wf)
    mocker.patch("src.api.app.settings.debug", True)
    
    response = client.post("/query", json={"query": "fail me"})
    
    assert response.status_code == 500
    assert "Retrieval failed" in response.json()["detail"]

def test_rate_limit_key_uses_rightmost_forwarded_hop():
    from starlette.requests import Request

    from src.api.app import _client_key
    scope = {"type": "http", "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.9")], "client": ("10.0.0.1", 1)}
    assert _client_key(Request(scope)) == "203.0.113.9"


def test_blank_question_is_rejected_before_the_workflow(mock_retrieval_wf, mocker):
    mocker.patch("src.api.app.retrieval_wf", mock_retrieval_wf)

    assert client.post("/query", json={"query": "   "}).status_code == 422
    mock_retrieval_wf.run.assert_not_called()


def test_sources_are_unique_file_names(mock_retrieval_wf, mocker):
    nodes = [MagicMock(metadata=m) for m in ({"file_name": "a.md"}, {"file_path": "/x/a.md"}, {}, {"file_name": "b.md"})]
    mock_retrieval_wf.run.return_value["source_nodes"] = nodes
    mocker.patch("src.api.app.retrieval_wf", mock_retrieval_wf)

    assert client.post("/query", json={"query": "q"}).json()["source_nodes"] == ["a.md", "b.md"]


def test_workflow_timeout_is_a_504(mock_retrieval_wf, mocker):
    mock_retrieval_wf.run = AsyncMock(side_effect=WorkflowTimeoutError("75 seconds"))
    mocker.patch("src.api.app.retrieval_wf", mock_retrieval_wf)

    assert client.post("/query", json={"query": "q"}).status_code == 504


def test_too_many_questions_get_429_with_retry_after(mock_retrieval_wf, mocker):
    mocker.patch("src.api.app.retrieval_wf", mock_retrieval_wf)
    headers = {"x-forwarded-for": "203.0.113.50"}

    responses = [client.post("/query", json={"query": "q"}, headers=headers) for _ in range(21)]

    assert [r.status_code for r in responses] == [200] * 20 + [429]
    assert 1 <= int(responses[-1].headers["retry-after"]) <= 60


def test_langchain_endpoint_says_when_it_is_off(mocker):
    mocker.patch("src.api.app.langchain_chain", None)

    response = client.post("/query/langchain", json={"query": "q"})

    assert response.status_code == 503
    assert "not enabled" in response.json()["detail"]


@pytest.mark.parametrize("error, status", [(LLMRateLimitError("quota"), 429), (RuntimeError("boom"), 500)])
def test_langchain_errors_do_not_log_the_question(mocker, error, status):
    chain = MagicMock()
    chain.aquery = AsyncMock(side_effect=error)
    mocker.patch("src.api.app.langchain_chain", chain)
    log = mocker.patch("src.api.app.logger")

    response = client.post("/query/langchain", json={"query": "call me at 555-0100"})

    assert response.status_code == status
    assert "555-0100" not in str(log.mock_calls)
