import hashlib
import time
import uuid
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions.chroma_cloud_qwen_embedding_function import (
    ChromaCloudQwenEmbeddingFunction,
    ChromaCloudQwenEmbeddingModel,
)

from src.config.settings import settings
from src.utils.logger import logger

# Records per read or write request, kept small for hosted request limits.
_BATCH_SIZE = 300
_VERSION_TTL_SECONDS = 60.0


def _source_of(chunk_id: str, metadata: dict[str, Any]) -> str:
    """
    The source document a chunk came from. Chunks indexed before source_doc_id
    was fixed carry their own node id there (the chunk id is
    "<source_doc_id>_chunk_<n>"), so for those the file name is used instead.
    """
    source = metadata.get("source_doc_id")
    if source and not chunk_id.startswith(f"{source}_chunk_"):
        return str(source)
    return str(metadata.get("file_name") or metadata.get("file_path") or source or chunk_id)


class ChromaService:
    _version: str | None = None
    _version_read_at: float | None = None

    def __init__(self):
        # Chroma Cloud requires CloudClient specifically - it handles the
        # real auth scheme (x-chroma-token) and HTTPS routing internally.
        # A generic HttpClient with a hand-rolled Bearer header and no
        # scheme/port (as this used to be) cannot reach the Cloud API at
        # all ("Server disconnected without sending a response").
        self.client = chromadb.CloudClient(
            tenant=settings.chroma_tenant,
            database=settings.chroma_database,
            api_key=settings.chroma_api_key,
        )
        self.collection_name = settings.chroma_collection
        # Chroma Cloud's own embedding API (server-side, just an httpx POST -
        # no local model, no torch/onnxruntime). This is what actually needs
        # to be passed as embedding_function; a plain metadata dict does
        # nothing - without it, chromadb silently falls back to its bundled
        # local ONNX MiniLM, which OOM-killed the 512MB Render instance the
        # moment onnxruntime tried to load it.
        self.embedding_function = ChromaCloudQwenEmbeddingFunction(
            model=ChromaCloudQwenEmbeddingModel.QWEN3_EMBEDDING_0p6B,
            task=None,
        )

    def get_or_create_collection(self) -> Collection:
        """
        Creates or retrieves a collection using Chroma Cloud's server-side Qwen embedding.
        Ingestion-only: requires a write-capable API key, since the "create"
        branch needs write access even when the collection already exists.
        """
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_function,
        )

    def get_collection(self) -> Collection:
        """
        Retrieves the existing collection without attempting to create it,
        so the query path doesn't need create rights on the collection.

        This alone does NOT make a read-only Chroma Cloud API key usable for
        the deployed query service. chromadb.CloudClient's constructor
        (chromadb.api.client.Client.__init__) unconditionally calls an
        admin-scoped _validate_tenant_database() -> get_tenant()/
        get_database() before any query happens - a key scoped read-only to
        a single database doesn't have rights for that tenant-level call, so
        it fails at ChromaService() construction, not at query time.
        Confirmed 2026-08-18 against a real Chroma Cloud read-only key:
        chromadb.errors.ChromaError: Permission denied., raised from
        Client._validate_tenant_database's self._admin_client.get_tenant().
        Until Chroma Cloud's client/API changes this, CHROMA_API_KEY must be
        a key with tenant-read scope (in practice: the same read-write key
        used for ingestion) even for a query-only deployment.
        """
        return self.client.get_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
        )

    def chunk_text(self, text: str, max_bytes: int = 16000) -> list[str]:
        """
        Line-based chunking strategy for documents > 16 KiB.
        """
        if len(text.encode('utf-8')) <= max_bytes:
            return [text]
            
        chunks = []
        lines = text.splitlines(keepends=True)
        current_chunk = ""
        current_size = 0
        
        for line in lines:
            line_size = len(line.encode('utf-8'))
            if current_size + line_size > max_bytes:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = line
                current_size = line_size
                # If a single line is too big, we must split it (rare but possible)
                while current_size > max_bytes:
                    part = current_chunk.encode('utf-8')[:max_bytes].decode('utf-8', 'ignore')
                    chunks.append(part)
                    current_chunk = current_chunk[len(part):]
                    current_size = len(current_chunk.encode('utf-8'))
            else:
                current_chunk += line
                current_size += line_size
        
        if current_chunk:
            chunks.append(current_chunk)
            
        return chunks

    def _list_chunks(self, collection: Collection, with_metadata: bool = False) -> dict[str, dict[str, Any]]:
        """Every chunk id in the collection, read page by page, with its metadata if asked."""
        chunks: dict[str, dict[str, Any]] = {}
        offset = 0
        while True:
            page = collection.get(
                include=["metadatas"] if with_metadata else [], limit=_BATCH_SIZE, offset=offset
            )
            ids = page["ids"]
            if not ids:
                return chunks
            metadatas = page.get("metadatas") or [{}] * len(ids)
            chunks.update((i, dict(m or {})) for i, m in zip(ids, metadatas))
            offset += len(ids)

    def index_version(self) -> str | None:
        """
        Fingerprint of the indexed chunk ids. Node ids are random per ingestion
        run, so this changes on every reingestion, whichever machine ran it.
        Read at most once per _VERSION_TTL_SECONDS. If Chroma fails, returns the
        last known value (None if there is none).
        """
        now = time.monotonic()
        if self._version_read_at is None or now - self._version_read_at >= _VERSION_TTL_SECONDS:
            self._version_read_at = now
            try:
                ids = sorted(self._list_chunks(self.get_collection()))
                self._version = hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]
            except Exception as e:  # noqa: BLE001 - the cache is optional, a failure here must not fail the query
                logger.warning(f"Could not read the index version: {e}")
        return self._version

    def _build_chunks(
        self, documents: list[dict[str, Any]]
    ) -> tuple[list[str], list[dict[str, Any]], list[str]]:
        ids = []
        metadatas = []
        documents_content = []

        for doc in documents:
            doc_id = doc.get('id', str(uuid.uuid4()))
            base_metadata = doc.get('metadata', {})

            for i, chunk in enumerate(self.chunk_text(doc['text'])):
                ids.append(f"{doc_id}_chunk_{i}")
                documents_content.append(chunk)

                chunk_metadata = base_metadata.copy()
                chunk_metadata['source_doc_id'] = (
                    base_metadata.get('source_doc_id') or base_metadata.get('file_name') or doc_id
                )
                chunk_metadata['chunk_index'] = i
                metadatas.append(chunk_metadata)

        return ids, metadatas, documents_content

    async def upsert_documents(self, documents: list[dict[str, Any]]):
        """
        Upserts documents into Chroma Cloud.
        Each document should have 'id', 'text', and 'metadata'.
        """
        collection = self.get_or_create_collection()
        ids, metadatas, documents_content = self._build_chunks(documents)

        for i in range(0, len(ids), _BATCH_SIZE):
            batch = slice(i, i + _BATCH_SIZE)
            collection.upsert(
                ids=ids[batch],
                metadatas=metadatas[batch],  # type: ignore[arg-type]
                documents=documents_content[batch],
            )
        logger.info(f"Upserted {len(ids)} chunks to Chroma collection '{self.collection_name}'.")

    async def replace_documents(self, documents: list[dict[str, Any]], source_id: str | None = None) -> None:
        """
        Replaces the whole index with `documents` or, with source_id, only the
        chunks of that source document.

        Node ids are random per run, so an upsert never overwrites old chunks.
        The new chunks go in first and the old ids are deleted only after that,
        so a failed upsert leaves the previous index as it was.
        """
        if not documents:
            raise ValueError("No chunks to index; keeping the current index.")
        if source_id:
            documents = [
                {**doc, "metadata": {**doc.get("metadata", {}), "source_doc_id": source_id}}
                for doc in documents
            ]

        collection = self.get_or_create_collection()
        existing = self._list_chunks(collection, with_metadata=source_id is not None)
        new_ids = self._build_chunks(documents)[0]
        old_ids = [
            chunk_id for chunk_id, metadata in existing.items()
            if source_id is None or _source_of(chunk_id, metadata) == source_id
        ]
        old_ids = sorted(set(old_ids) - set(new_ids))

        try:
            await self.upsert_documents(documents)
        except Exception:
            # Earlier batches may have landed: remove them, best effort.
            try:
                self._delete(collection, sorted(set(new_ids) - set(existing)))
            except Exception as e:  # noqa: BLE001 - the upsert error is the one to report
                logger.error(f"Could not remove partially upserted chunks: {e}")
            raise

        self._delete(collection, old_ids)
        logger.info(f"Deleted {len(old_ids)} old chunks from Chroma collection '{self.collection_name}'.")

    def _delete(self, collection: Collection, ids: list[str]) -> None:
        for i in range(0, len(ids), _BATCH_SIZE):
            collection.delete(ids=ids[i:i + _BATCH_SIZE])

    async def hybrid_search(
        self, query: str, n_results: int = 5, max_per_doc: int = 2
    ) -> list[dict[str, Any]]:
        """
        Dense vector search (Chroma Cloud Qwen embeddings), capped per source
        document so one long file cannot fill the whole context.

        Despite the name (kept for callers) this is not hybrid: the collection
        has no sparse index, so there is no sparse ranking or rank fusion.
        """
        collection = self.get_collection()
        results = collection.query(
            query_texts=[query],
            n_results=n_results * 3,
            include=["documents", "metadatas", "distances"],
        )
        assert results['ids'] is not None and results['documents'] is not None
        assert results['metadatas'] is not None and results['distances'] is not None

        per_doc: dict[Any, int] = {}
        processed_results: list[dict[str, Any]] = []
        for i, chunk_id in enumerate(results['ids'][0]):
            metadata = results['metadatas'][0][i] or {}
            source = _source_of(chunk_id, dict(metadata))
            if per_doc.get(source, 0) >= max_per_doc:
                continue
            per_doc[source] = per_doc.get(source, 0) + 1
            processed_results.append({
                "id": chunk_id,
                "content": results['documents'][0][i],
                "metadata": metadata,
                "score": results['distances'][0][i],
            })
            if len(processed_results) == n_results:
                break
        return processed_results
