# ADR 004: In-Memory Search and Cache

## Status
Accepted (December 2026). Supersedes [ADR 001](001-Simplified-Semantic-Caching.md) and
[ADR 003](003-Semantic-Chunking-Strategy.md).

## Context
Chroma Cloud, which stored the vectors, shut down in December 2026, and the free Redis
database behind the answer cache expired. The demo searches six short Markdown documents
and runs as a single process on a host with 512 MB of memory.

## Decision
- Load `portfolio/*.md` at startup, mask personal data and split the text with LlamaIndex's
  `SentenceSplitter`. Today each document fits in one chunk.
- Embed the chunks with Gemini on the first question, keep the vectors in a NumPy array and
  rank them by cosine similarity.
- Without a Gemini key, or when the embedding call fails, send every chunk to the model.
- Keep answers in a dictionary for one hour, keyed by the exact question and a version of the
  documents, models and prompts.
- Remove the Chroma ingestion pipeline, the RQ worker and the job endpoints.

## Consequences
- **Positive:** no external service to keep alive, and no index to rebuild when a document
  changes.
- **Positive:** a change to the documents or prompts invalidates old answers by itself.
- **Negative:** vectors and cached answers are lost on every restart, and several instances
  would not share them.
- **Negative:** it suits a small corpus. Many documents would need a vector store again.
