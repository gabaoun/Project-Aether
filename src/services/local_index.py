"""
In-process search over the Markdown files in portfolio/.

The corpus is a handful of short documents, so their vectors live in memory and
no database is needed. Embeddings come from Gemini. Without a key, or when the
embedding call fails, search returns every chunk and the answer model reads the
whole portfolio.
"""

import hashlib
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from llama_index.core.node_parser import SentenceSplitter

from src.config.settings import settings
from src.core.pii import PIIMasker
from src.utils.logger import logger

_EMBEDDINGS_URL = "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"


class LocalIndex:
    def __init__(self, portfolio_dir: str | None = None) -> None:
        directory = Path(portfolio_dir or settings.portfolio_dir)
        masker = PIIMasker()
        splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=20)

        self.chunks: list[dict[str, Any]] = []
        for path in sorted(directory.glob("*.md")):
            text = masker.mask_text(path.read_text(encoding="utf-8"))
            for i, chunk in enumerate(splitter.split_text(text)):
                self.chunks.append(
                    {"id": f"{path.name}_chunk_{i}", "content": chunk, "metadata": {"file_name": path.name}}
                )
        if not self.chunks:
            raise ValueError(f"No Markdown documents found in {directory}")
        self._vectors: np.ndarray | None = None
        logger.info(f"Loaded {len(self.chunks)} portfolio chunks from {directory}.")

    def index_version(self) -> str:
        """Changes whenever a document or the embedding model changes."""
        parts = [settings.embedding_model] + [c["id"] + c["content"] for c in self.chunks]
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]

    async def _embed(self, texts: list[str]) -> np.ndarray:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                _EMBEDDINGS_URL,
                headers={"Authorization": f"Bearer {settings.gemini_api_key}"},
                json={"model": settings.embedding_model, "input": texts},
            )
        response.raise_for_status()
        vectors = np.array([item["embedding"] for item in response.json()["data"]], dtype=float)
        if len(vectors) != len(texts):
            raise ValueError("Embedding count does not match the input")
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    async def search(self, query: str, n_results: int = 5, max_per_doc: int = 2) -> list[dict[str, Any]]:
        """Chunks closest to the query by cosine similarity, capped per document. Score: higher is closer."""
        if not settings.gemini_api_key:
            return self._everything()
        try:
            if self._vectors is None:
                self._vectors = await self._embed([c["content"] for c in self.chunks])
            query_vector = (await self._embed([query]))[0]
        except Exception as e:  # noqa: BLE001 - search must degrade to the whole corpus, not fail the question
            # Type only: an HTTP error message can carry request details.
            logger.warning(f"Embedding failed ({type(e).__name__}); sending the whole portfolio.")
            return self._everything()

        scores = self._vectors @ query_vector
        per_doc: dict[str, int] = {}
        results: list[dict[str, Any]] = []
        for i in np.argsort(-scores):
            chunk = self.chunks[int(i)]
            source = chunk["metadata"]["file_name"]
            if per_doc.get(source, 0) >= max_per_doc:
                continue
            per_doc[source] = per_doc.get(source, 0) + 1
            results.append({**chunk, "score": float(scores[i])})
            if len(results) == n_results:
                break
        return results

    def _everything(self) -> list[dict[str, Any]]:
        return [{**chunk, "score": 0.0} for chunk in self.chunks]
