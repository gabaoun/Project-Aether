"""Reingestion must never lose, duplicate, leak or keep serving the wrong chunks."""
import importlib
import sys
from unittest.mock import MagicMock

import pytest
from llama_index.core import Document
from llama_index.core.workflow import StartEvent

from src.models.exceptions import IngestionException
from src.pipeline.ingestion import IngestionWorkflow
from src.pipeline.retrieval import RetrievalWorkflow
from src.services import chroma
from src.services.chroma import ChromaService
from src.services.redis import SemanticCache


class FakeCollection:
    """In-memory Chroma collection. `fail_on` makes the nth upsert call raise."""

    def __init__(self, rows=None, fail_on=None):
        self.rows = dict(rows or {})
        self.fail_on = fail_on
        self.upserts = 0
        self.events = []

    def get(self, include, limit, offset):
        ids = list(self.rows)[offset:offset + limit]
        metadatas = [self.rows[i] for i in ids] if "metadatas" in include else None
        return {"ids": ids, "metadatas": metadatas}

    def upsert(self, ids, metadatas, documents):
        self.upserts += 1
        self.events.append("upsert")
        if self.upserts == self.fail_on:
            raise RuntimeError("quota")
        self.rows.update(zip(ids, metadatas))

    def delete(self, ids):
        self.events.append("delete")
        for i in ids:
            self.rows.pop(i, None)


def make_service(collection):
    service = ChromaService.__new__(ChromaService)
    service.collection_name = "test"
    service.get_collection = lambda: collection
    service.get_or_create_collection = lambda: collection
    return service


def legacy(node_id, file_name):
    """A row as indexed before source_doc_id was fixed."""
    return {f"{node_id}_chunk_0": {"source_doc_id": node_id, "file_name": file_name}}


def doc(node_id, file_name):
    return {"id": node_id, "text": "text", "metadata": {"file_name": file_name}}


class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self.store[key] = value


def make_cache():
    cache = SemanticCache.__new__(SemanticCache)
    cache.redis_client = FakeRedis()
    cache.enabled = True
    return cache


@pytest.fixture(autouse=True)
def no_redis_connection(mocker):
    mocker.patch("src.services.redis.redis.Redis")


@pytest.fixture
def services(mocker):
    """Patches every service the ingestion workflow builds."""
    return {
        name: mocker.patch(f"src.pipeline.ingestion.{name}")
        for name in ("ChromaService", "Neo4jService", "SemanticCache")
    }


# --- 1. no LLM call per chunk -------------------------------------------------

@pytest.mark.asyncio
async def test_ingestion_runs_end_to_end_without_any_llm(mocker, services, tmp_path):
    llm = mocker.patch("src.services.groq_client.LightweightGroqLLM.acomplete", side_effect=RuntimeError("429"))
    (tmp_path / "cv.md").write_text("Python developer", encoding="utf-8")
    collection = FakeCollection(legacy("old", "cv.md"))
    services["ChromaService"].return_value = make_service(collection)
    services["Neo4jService"].return_value.is_enabled.return_value = False

    await IngestionWorkflow().run(input_dir=str(tmp_path))

    llm.assert_not_called()
    [metadata] = collection.rows.values()
    assert metadata["source_doc_id"] == "cv.md"
    assert "enrichment" not in metadata
    services["SemanticCache"].return_value.invalidate_cache.assert_called_once()


# --- 2. cap per real source document ------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("reindexed", [False, True])
async def test_search_caps_chunks_by_file(reindexed):
    files = ["cv.md", "cv.md", "cv.md", "project.md"]
    collection = MagicMock()
    collection.query.return_value = {
        "ids": [[f"n{i}_chunk_0" for i in range(4)]],
        "documents": [["1", "2", "3", "4"]],
        "metadatas": [[
            {"source_doc_id": f if reindexed else f"n{i}", "file_name": f} for i, f in enumerate(files)
        ]],
        "distances": [[0.1, 0.2, 0.3, 0.4]],
    }

    results = await make_service(collection).hybrid_search("q", n_results=4)

    assert [r["content"] for r in results] == ["1", "2", "4"]


# --- 3. upsert first, delete after --------------------------------------------

@pytest.mark.asyncio
async def test_replace_writes_new_chunks_before_deleting_old_ones(mocker):
    mocker.patch.object(chroma, "_BATCH_SIZE", 2)
    old = {}
    for i in range(5):
        old |= legacy(f"old{i}", "cv.md")
    collection = FakeCollection(old)

    await make_service(collection).replace_documents([doc(f"new{i}", "cv.md") for i in range(3)])

    assert set(collection.rows) == {"new0_chunk_0", "new1_chunk_0", "new2_chunk_0"}
    assert collection.events == ["upsert"] * 2 + ["delete"] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on", [1, 2])
async def test_failed_upsert_keeps_the_old_index(mocker, fail_on):
    mocker.patch.object(chroma, "_BATCH_SIZE", 1)
    old = legacy("old", "cv.md")
    collection = FakeCollection(old, fail_on=fail_on)

    with pytest.raises(RuntimeError, match="quota"):
        await make_service(collection).replace_documents([doc("a", "cv.md"), doc("b", "cv.md")])

    assert collection.rows == old


@pytest.mark.asyncio
async def test_empty_ingestion_keeps_the_old_index():
    collection = FakeCollection(legacy("old", "cv.md"))
    with pytest.raises(ValueError):
        await make_service(collection).replace_documents([])
    assert collection.rows


# --- S3 Lambda: one uploaded file replaces only its own chunks ----------------

@pytest.mark.asyncio
async def test_source_id_replaces_only_that_source():
    collection = FakeCollection(
        legacy("old", "cv.md")
        | legacy("keep", "project.md")
        | {"x_chunk_0": {"source_doc_id": "other/cv.md", "file_name": "cv.md"}}
    )

    await make_service(collection).replace_documents([doc("new", "cv.md")], source_id="cv.md")

    assert set(collection.rows) == {"new_chunk_0", "keep_chunk_0", "x_chunk_0"}


@pytest.mark.parametrize("module, event", [
    ("lambda_handler", {"Records": [{"s3": {"bucket": {"name": "b"}, "object": {"key": "docs/my+cv.md"}}}]}),
    ("api_trigger_handler", {"body": '{"bucket": "b", "key": "docs/my cv.md"}'}),
])
def test_lambdas_ingest_only_the_uploaded_file(mocker, monkeypatch, services, module, event):
    monkeypatch.setitem(sys.modules, "boto3", MagicMock())
    monkeypatch.delitem(sys.modules, f"src.infra.aws.{module}", raising=False)
    handler = importlib.import_module(f"src.infra.aws.{module}")
    monkeypatch.delitem(sys.modules, f"src.infra.aws.{module}")

    def download(bucket, key, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("Python developer")

    handler.s3_client.download_file.side_effect = download
    collection = FakeCollection(legacy("keep", "project.md"))
    services["ChromaService"].return_value = make_service(collection)
    services["Neo4jService"].return_value.is_enabled.return_value = False

    # Twice, as in a warm container: the second upload replaces the first.
    for _ in range(2):
        assert handler.handler(event, None)["statusCode"] == 200

    sources = sorted(m["source_doc_id"] for m in collection.rows.values())
    assert sources == ["docs/my cv.md", "keep"]


# --- 4. versioned cache -------------------------------------------------------

def make_retrieval(collection):
    wf = RetrievalWorkflow(chroma_service=make_service(collection), neo4j_service=MagicMock(), reranker=None)
    wf.cache = make_cache()
    return wf


def test_reingestion_from_another_machine_changes_the_cache_version(mocker):
    clock = mocker.patch("src.services.chroma.time").monotonic
    clock.return_value = 1000.0
    collection = FakeCollection(legacy("old", "cv.md"))
    get = mocker.spy(collection, "get")
    wf = make_retrieval(collection)

    before = wf._cache_version()
    wf.cache.set_cache("q", "old answer", before)
    reads = get.call_count
    assert wf._cache_version() == before
    assert get.call_count == reads  # within the TTL Chroma is not read again

    collection.rows = legacy("new", "cv.md")
    clock.return_value += chroma._VERSION_TTL_SECONDS
    after = wf._cache_version()

    assert wf.cache.get_cache("q", before) == "old answer"
    assert wf.cache.get_cache("q", after) is None


def test_prompt_mode_changes_the_cache_version(mocker):
    wf = make_retrieval(FakeCollection(legacy("old", "cv.md")))
    mocker.patch("src.pipeline.retrieval.settings.portfolio_mode", False)
    before = wf._cache_version()
    mocker.patch("src.pipeline.retrieval.settings.portfolio_mode", True)
    assert wf._cache_version() != before


def test_chroma_failure_keeps_the_last_version_or_skips_the_cache(mocker):
    clock = mocker.patch("src.services.chroma.time").monotonic
    clock.return_value = 1000.0
    collection = FakeCollection(legacy("old", "cv.md"))
    wf = make_retrieval(collection)
    version = wf._cache_version()

    collection.get = MagicMock(side_effect=RuntimeError("down"))
    clock.return_value += chroma._VERSION_TTL_SECONDS
    assert wf._cache_version() == version

    cold = make_retrieval(collection)
    assert cold._cache_version() is None
    cold.cache.set_cache("q", "answer", None)
    assert cold.cache.get_cache("q", None) is None
    assert cold.cache.redis_client.store == {}


def test_disabled_redis_does_not_read_chroma():
    collection = MagicMock()
    wf = make_retrieval(collection)
    wf.cache.enabled = False
    assert wf._cache_version() is None
    collection.get.assert_not_called()


@pytest.mark.asyncio
async def test_answer_is_cached_under_the_version_read_before_retrieval(mocker):
    wf = make_retrieval(FakeCollection())
    wf.neo4j_service.is_enabled.return_value = False
    mocker.patch.object(wf, "_cache_version", side_effect=["v1", "v2"])
    mocker.patch.object(wf.chroma_service, "hybrid_search", create=True, side_effect=[
        [{"id": "a", "content": "c", "metadata": {}, "score": 0.1}],
        [{"id": "a", "content": "c", "metadata": {}, "score": 0.1}],
    ])
    # NO on the judgment takes the refine loop too, which must carry the version.
    mocker.patch.object(wf, "_call_llm_with_retry", return_value=MagicMock(text="NO"))

    await wf.run(query="q")

    assert list(wf.cache.redis_client.store) == ["cache:v1:q"]


# --- 5. private blocks and dry run --------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "public <!-- PRIVATE:START --> secret",
    "public <!-- PRIVATE --> secret",
    "public <!-- PRIVATE:START --> a <!-- PRIVATE:END --> b <!--private:start--> secret",
    "secret <!-- PRIVATE:END --> public",
])
async def test_unbalanced_private_block_fails_ingestion(mocker, services, text):
    reader = MagicMock()
    reader.load_data.return_value = [Document(text=text, metadata={"file_name": "notes.md"})]
    mocker.patch("llama_index.core.SimpleDirectoryReader", return_value=reader)

    with pytest.raises(IngestionException, match="notes.md"):
        await IngestionWorkflow().load_documents(StartEvent(input_dir="x"))


@pytest.mark.asyncio
async def test_dry_run_prints_masked_chunks_and_touches_no_service(mocker, services, tmp_path, capsys):
    from scripts import ingest_portfolio

    portfolio = tmp_path / "portfolio"
    portfolio.mkdir()
    (portfolio / "cv.md").write_text(
        "Call (84) 91234-5678\n<!-- PRIVATE:START -->\nsecret\n<!-- PRIVATE:END -->\nPython", encoding="utf-8"
    )
    mocker.patch.object(ingest_portfolio.settings, "data_dir", str(tmp_path))

    await ingest_portfolio.main(dry_run=True)

    out = capsys.readouterr().out
    assert "cv.md" in out and "Call [PHONE]" in out and "Python" in out
    assert "secret" not in out and "91234" not in out
    for service in services.values():
        service.assert_not_called()


# --- 6. deploy config ---------------------------------------------------------

def test_render_enables_portfolio_mode():
    import yaml

    with open("render.yaml", encoding="utf-8") as f:
        env = yaml.safe_load(f)["services"][0]["envVars"]
    assert {"key": "PORTFOLIO_MODE", "value": "true"} in env
