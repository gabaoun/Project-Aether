
import re
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)

from src.config.settings import settings
from src.core.pii import PIIMasker
from src.models.exceptions import IngestionException
from src.services.chroma import ChromaService
from src.services.neo4j import Neo4jService
from src.services.redis import SemanticCache
from src.utils.logger import logger

# Source docs can wrap internal/strategy notes (not meant for the public
# recruiter-facing bot) in <!-- PRIVATE:START --> ... <!-- PRIVATE:END -->
# comments; those spans are dropped before chunking/embedding so they never
# reach the retrievable corpus, while staying intact for other tooling that
# reads the raw file directly.
_PRIVATE_BLOCK_RE = re.compile(
    r'<!--\s*PRIVATE:START\s*-->.*?<!--\s*PRIVATE:END\s*-->',
    re.IGNORECASE | re.DOTALL,
)
# Any PRIVATE marker still present after the spans are removed means a block
# was not closed (or was mistyped), so its content would be published.
_PRIVATE_MARKER_RE = re.compile(r'<!--[\s/]*(?:END[\s:_-]*)?PRIVATE\b', re.IGNORECASE)


def _strip_private(doc: Document) -> str:
    text = _PRIVATE_BLOCK_RE.sub("", doc.text)
    if _PRIVATE_MARKER_RE.search(text):
        name = doc.metadata.get("file_name", "unknown file")
        raise IngestionException(
            f"Unbalanced PRIVATE marker in {name}: use <!-- PRIVATE:START --> ... <!-- PRIVATE:END -->",
            status_code=400,
        )
    return text


class DocumentsLoadedEvent(Event):
    documents: list[Document]

class NodesCreatedEvent(Event):
    nodes: list[BaseNode]

class IngestionWorkflow(Workflow):
    """
    Workflow for ingesting, chunking, and indexing documents using Chroma Cloud.

    By default input_dir is the whole corpus and replaces everything indexed.
    With source_id, it holds that single document and replaces only its chunks.
    With dry_run, no service is contacted and the masked nodes are the result.
    """
    def __init__(self, *, source_id: str | None = None, dry_run: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.source_id = source_id
        self.dry_run = dry_run
        if not dry_run:
            self.chroma_service = ChromaService()
            self.neo4j_service = Neo4jService()
            self.cache = SemanticCache()
        self.node_parser = SentenceSplitter(
            chunk_size=1024,
            chunk_overlap=20
        )
        self.pii_masker = PIIMasker()

    @step
    async def load_documents(self, ev: StartEvent) -> DocumentsLoadedEvent:
        from llama_index.core import SimpleDirectoryReader
        input_dir = ev.get("input_dir")
        if not input_dir:
            raise IngestionException("input_dir must be provided in StartEvent", status_code=400)
            
        reader = SimpleDirectoryReader(input_dir=input_dir, raise_on_error=True)
        documents = reader.load_data()
        
        # Strip PRIVATE-marked spans, then PII-mask what's left
        stripped_texts = [_strip_private(doc) for doc in documents]
        masked_texts = await self.pii_masker.mask_documents_async(stripped_texts)
        
        masked_documents = []
        for doc, masked_text in zip(documents, masked_texts):
            new_doc = Document(
                text=masked_text,
                metadata=doc.metadata,
                id_=doc.id_
            )
            masked_documents.append(new_doc)
            
        logger.info(f"[INGESTION] Loaded and masked {len(masked_documents)} documents.")
        return DocumentsLoadedEvent(documents=masked_documents)

    @step
    async def chunk_documents(self, ev: DocumentsLoadedEvent) -> NodesCreatedEvent:
        nodes = await self.node_parser.aget_nodes_from_documents(ev.documents)
        logger.info(f"[INGESTION] Created {len(nodes)} semantic nodes.")
        return NodesCreatedEvent(nodes=nodes)

    @step
    async def persist_to_chroma(self, ev: NodesCreatedEvent) -> StopEvent:
        if self.dry_run:
            return StopEvent(result=ev.nodes)

        try:
            docs_to_upsert = []
            for node in ev.nodes:
                docs_to_upsert.append({
                    "id": node.node_id,
                    "text": node.get_content(),
                    "metadata": node.metadata
                })
            
            await self.chroma_service.replace_documents(docs_to_upsert, source_id=self.source_id)
            logger.info(f"[INGESTION] Indexed {len(ev.nodes)} nodes in Chroma Cloud.")

            if self.neo4j_service.is_enabled():
                try:
                    from llama_index.llms.groq import Groq
                    llm = Groq(model="openai/gpt-oss-20b", api_key=settings.groq_api_key)
                    await self.neo4j_service.extract_and_index_nodes(ev.nodes, llm=llm)
                except Exception as e:  # noqa: BLE001
                    logger.error(f"[INGESTION] Neo4j graph indexing failed: {e}")

            self.cache.invalidate_cache()
            return StopEvent(result=self.chroma_service)
        except Exception as e:  # noqa: BLE001 - boundary catch, must degrade gracefully rather than crash the pipeline
            logger.error(f"[INGESTION] Failed to index nodes in Chroma: {e}")
            raise IngestionException(f"Failed to persist nodes: {e}")

