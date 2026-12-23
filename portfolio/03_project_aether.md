# Project Aether: the RAG engine behind this demo

Repository: https://github.com/gabaoun/Project-Aether

- **Stack:** Python, FastAPI, LlamaIndex Workflows, React frontend.
- **Models:** Gemini is the primary model, with Groq (gpt-oss) as fallback.
- **Search:** vector search over these portfolio documents, using Gemini embeddings kept in memory and cosine similarity. It is not hybrid search and it uses no external vector database. If embeddings are unavailable, all documents are sent to the model.
- **History:** the demo used Chroma Cloud until that service shut down in December 2026, then moved to the in-memory search. It also used Redis for the cache until December 2026.
- **Cache:** in-memory response cache with exact matching. A hit requires the exact same question text, under the same documents and model version. It does not compare the meaning of questions.
- **Pipeline:** query transformation, retrieval, a relevance check that can rewrite the query once, and answer generation.
- **Documents:** Markdown files in the repository, with personal data masking and chunking applied when the app loads them. The public demo only answers questions.
- **Memory fix:** Gabriel found with `python -X importtime` that one library import pulled in transformers and torch. He replaced it with a small wrapper around the Groq SDK, cutting the app's import memory from 554 MB to 169 MB so it fits the 512 MB free hosting limit.
- **Optional parts, off by default:** cross-encoder reranking, a second LangChain engine and a Neo4j graph.
- **Evaluation:** a small set of 12 test questions covering facts, hallucination traps and prompt injection.
