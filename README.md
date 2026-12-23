<div align="center">
  <img src="docs/hero.png" alt="Project Aether Hero Image" width="100%">
</div>

# Project Aether

<p align="center">
  <img src="https://github.com/gabaoun/Project-Aether/actions/workflows/ci.yml/badge.svg" />
  <img src="https://github.com/gabaoun/Project-Aether/actions/workflows/codeql.yml/badge.svg" />
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Powered_by-LlamaIndex-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
</p>

> **🌟 If you find this project useful, please consider giving it a star! It helps the project grow.**

Event-driven **Retrieval-Augmented Generation (RAG)** search engine built on Python and LlamaIndex Workflows. Aether loads the Markdown documents in `portfolio/`, masks personal data, keeps their embeddings in memory and answers questions through a multi-step retrieval workflow.

> **December 2026:** Chroma Cloud shut down and the free Redis database expired, so both left the project. Search and the answer cache now run in the app's own memory. The Chroma ingestion pipeline, the RQ worker and the job endpoints were removed; they remain in the git history. The two Lambdas now mask and chunk documents in S3, with no database.

**Live demo:** [project-aether.onrender.com/ui](https://project-aether-izd2.onrender.com/ui/) — free-tier Render deploy.

---

## 🚀 Quickstart

Run the stack locally with Docker. Answers need a Groq or Gemini key in `.env` (see Configuration):

```bash
git clone https://github.com/gabaoun/Project-Aether.git
cd Project-Aether
docker compose up -d --build
```
*The API docs are served at `http://localhost:8000/docs`.*

## Key Capabilities

- **Dual Orchestration Engines:** the primary retrieval path is a LlamaIndex `Workflow` (HyDE, relevance judgment, reranking); a parallel LangChain LCEL chain (`src/pipeline/langchain_chain.py`, exposed at `POST /query/langchain`) reuses the same index for a directly comparable RetrievalQA implementation — same data, two orchestration libraries.
- **Documents in the repository:** edit a file in `portfolio/` and redeploy; there is no database to reindex.
- **Vector Search & optional GraphRAG:** cosine similarity over Gemini embeddings, capped per source document; if embeddings are unavailable the whole portfolio is sent to the model. An optional Neo4j stage (off by default) reads an existing graph; the pipeline that built one was removed.
- **Query refinement:** HyDE (Hypothetical Document Embeddings), one rewrite when a relevance check fails, `LongContextReorder`, and optional cross-encoder reranking (`BAAI/bge-reranker-v2-m3`, off by default).
- **Response caching:** an in-memory cache keyed by the exact question text plus a version of the documents, models and prompts. Entries last one hour and are lost on restart.
- **PII masking:** a regex masker hides emails, phone numbers, CPF, CEP and Brazilian street addresses when documents are loaded.
- **Degraded mode:** without embeddings the app sends every document to the model.
- **Fault tolerance:** LLM calls are retried once, Gemini falls back to Groq, and a rate limit returns HTTP 429.
- **Cost Visibility:** `tiktoken`-based token/cost accounting across retrieval and generation.
- **Optional Observability:** One-line integration with Arize Phoenix for workflow tracing.
- **CI/CD:** GitHub Actions pipeline with ruff linting; architecture decisions captured in `docs/adr/`.

---

## Evaluation & Observability

**Golden-set evaluation** (`evals/`). `golden_set.jsonl` holds 12 questions: 5 factual, 3 hallucination traps (invented PhD, invented employer, a PR claimed as merged), 2 out-of-scope and 2 prompt-injection cases. `evals/run_eval.py` posts each question to a running API and scores the answer with deterministic string checks: required facts present, forbidden claims absent, refusal when the question should be declined. It reports pass rate, per-category results and p50/p95 latency, and exits non-zero below `--min-pass-rate`, so a chunking or prompt change can be compared before and after.

```bash
python -m evals.run_eval --base-url http://localhost:8000 --out evals/last_run.json
python -m evals.run_eval --replay evals/last_run.json   # re-score saved answers, no network
```

Limits: the checks are string matches, not an LLM judge, so they only catch what the case author anticipated; a live run needs the an LLM key on the server, so CI tests the scoring logic and not live answer quality.

**Structured logs with per-stage latency.** Logs are JSON; `stage_timer` (`src/utils/timing.py`) adds a line per stage (`hyde_llm`, `vector_search`, `graph_retrieval`, `relevance_judge_llm`, `rerank`, `answer_llm`, plus `query_total` at the API) with `stage`, `duration_ms` and `outcome`. The primary `/query` path does not log query text.

---

## Tech Stack

| Layer              | Technology                                                  |
| :----------------- | :---------------------------------------------------------- |
| Language           | Python 3.11+                                                |
| API Framework      | FastAPI + uvicorn                                           |
| Orchestration      | LlamaIndex Workflows (event-driven, `Context`-based steps) + LangChain LCEL (alternative engine) |
| Vector Search      | In memory, cosine similarity (NumPy), dense only |
| Response Cache     | In memory, exact match on question + version, 1 hour |
| Embeddings         | Gemini `gemini-embedding-001`, no local model |
| Reranker           | `BAAI/bge-reranker-v2-m3` (FlagEmbedding), optional — off by default |
| LLM                | Gemini Flash-Lite when `GEMINI_API_KEY` is set, with Groq as fallback; otherwise Groq `gpt-oss-120b` (answers) and `gpt-oss-20b` (HyDE, judgment) |
| Config             | Pydantic v2 / pydantic-settings                             |
| Resilience         | tenacity (exponential backoff)                              |
| Observability      | Arize Phoenix (optional)                                    |
| Tooling            | ruff, pytest                                                 |
| Infrastructure     | Docker & Docker Compose                                     |

---

## Architecture

### Component Flow

```mermaid
graph TD
    A["portfolio/*.md"] --> B["PIIMasker → chunking"]
    B --> C["In-memory index<br/>(Gemini embeddings)"]
    Q["Query (API/CLI)"] --> D{"In-memory cache<br/>(exact match)"}
    D -->|miss| E["Retrieval Workflow<br/>(HyDE, judgment, refine loop)"]
    C --> E
    E --> F["LLM answer (+ sources)"]
```

### Retrieval Pipeline (LLM Query Path)

```mermaid
flowchart TD
    A["query"] --> B{"response cache lookup<br/>exact match on query text"}
    B -->|hit| Z["cached answer"]
    B -->|miss| C["HyDE: generate hypothetical document → embed"]
    C --> D["vector search<br/>dense, max 2 chunks per document"]
    D --> E["relevance judgment"]
    E -->|refine| C
    E -->|pass| F["cross-encoder rerank → LongContextReorder"]
    F --> G["LLM generation +<br/>token/cost accounting"]
    G --> H["answer<br/>(+ cache for future identical queries)"]
```

### Benchmarks

There are no published benchmark numbers yet. Latency, cost and retrieval-quality (MRR) figures were removed from this README because the repository has no evaluation harness that reproduces them; see the Roadmap item "Evaluation harness". The only measured number in this project is the memory footprint below.

### Memory Footprint (Render Free Tier)

Render's free tier caps a service at 512MB RSS - exceeded, the process gets
OOM-killed before the port even opens. Two things are engineered around this:

- **Reranker (`ENABLE_RERANKER`, default off):** `BAAI/bge-reranker-v2-m3` is
  ~2GB+ resident once loaded - opt-in only.
- **LLM client (`src/services/groq_client.py`):** `llama_index.llms.groq.Groq`
  transitively imports `transformers` (pulling in torch, sklearn, scipy,
  pandas) on every import - **~470-510MB RSS measured**, regardless of the
  reranker flag, since it's the LLM class the primary `/query` path always
  constructs. Swapped for a ~15-line wrapper around the official `groq` SDK
  (~34MB) everywhere only `.acomplete()` is needed. Measured impact:
  **app import RSS dropped from ~554MB to ~169MB.** `src/services/neo4j.py`
  still uses the real llama_index `Groq` class (needed for
  `PropertyGraphIndex`'s LLM interface) but only imports it lazily, gated
  behind `ENABLE_NEO4J`.

### Project Structure

```text
Project-Aether/
├── main.py                          # Entry: CLI (default) or --api (uvicorn)
├── portfolio/                       # The documents the demo answers from
├── template.yaml                    # AWS SAM: S3-triggered processing Lambda
├── Makefile                         # Lambda packaging for `sam build`
├── src/
│   ├── api/app.py                   # FastAPI: /health, /query, /query/langchain
│   ├── config/settings.py           # Pydantic-settings, env-driven config
│   ├── infra/aws/                   # S3 and HTTP Lambda handlers
│   ├── core/pii.py                  # Regex PII masker (email, phone, CPF, CEP, address)
│   ├── pipeline/
│   │   ├── retrieval.py             # Retrieval workflow (HyDE, judgment, rerank)
│   │   └── langchain_chain.py       # LangChain LCEL RAG chain (alternative to retrieval.py)
│   ├── services/
│   │   ├── local_index.py            # In-memory search over portfolio/
│   │   └── cache.py                 # In-memory response cache, exact match
│   └── utils/                       # Logger, token counter
├── docs/adr/                        # Architecture Decision Records (001–003)
├── infra/terraform/                 # VPC + ECS Fargate + Lambda/API Gateway IaC (see its own README)
├── services/
│   ├── go/                          # Go microservices (gateway, scraper, websocket)
│   └── django/document_registry/    # Django REST Framework document tagging/review API (see its own README)
├── tests/                           # pytest suite (isolated via mocking)
├── Dockerfile
├── docker-compose.yml               # api
├── .env.example
└── .github/workflows/ci.yml
```

### Infrastructure as Code

`template.yaml` (AWS SAM) runs a Lambda on each `.md` or `.txt` upload: it masks
personal data, splits the text and writes the chunks to `processed/` in the same
bucket. `infra/terraform/` provisions an ECS Fargate deployment of the API and an
IAM-protected HTTP endpoint for the same processing. Neither has been applied to
a real AWS account from this repository, and the live demo does not use them.

---

## Getting Started

### Prerequisites

- Docker & Docker Compose
- Python 3.11+
- Groq API key (free tier); a Gemini API key enables vector search

### Installation

```bash
git clone <REPOSITORY_URL>
cd Project-Aether

pip install -r requirements.txt

cp .env.example .env
# Set GROQ_API_KEY and, for vector search, GEMINI_API_KEY
```

### Running the Full Stack (Docker)

```bash
docker compose up -d --build
```

This starts the FastAPI API on `:8000`.

### Running Locally

**Change what it knows:** edit the files in `portfolio/` and restart.

**Serve the API:**

```bash
python main.py --api
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### Example API Request

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this project?"}'
```

Response includes the generated answer and a `from_cache` flag indicating whether the result was served from the response cache.

### Running Tests

```bash
pytest tests/
```

The suite covers retrieval, the local index, the cache and the API, with extensive mocking for full isolation.

---

## Configuration & Environment Variables

Copy `.env.example` to `.env` and adjust for your environment.

| Variable                    | Default                    | Description                                          |
| :-------------------------- | :------------------------- | :--------------------------------------------------- |
| `GROQ_API_KEY`              | *(required)*               | Groq credentials for the retrieval LLMs.             |
| `GEMINI_API_KEY`            | *(optional)*               | Makes Gemini the primary LLM, Groq the fallback, and enables vector search. |
| `GEMINI_MODEL`              | `gemini-3.5-flash-lite`    | Gemini model id.                                     |
| `PORTFOLIO_DIR`             | `portfolio/`               | Markdown documents to answer from.                   |
| `EMBEDDING_MODEL`           | `gemini-embedding-001`     | Gemini embedding model id.                           |
| `PORTFOLIO_MODE`            | `false`                    | Answer as the portfolio assistant, with its scope and safety prompt. `true` in `render.yaml`. |
| `ENABLE_RERANKER`           | `false`                    | Enable the `BAAI/bge-reranker-v2-m3` cross-encoder stage (needs ~2GB+ RAM headroom). |
| `LOG_LEVEL`                 | `INFO`                     | Logging verbosity.                                   |
| `PHOENIX_COLLECTOR_ENDPOINT`| `http://localhost:6006`    | Arize Phoenix collector endpoint (observability).    |
| `DEBUG`                     | `false`                    | When `true`, surfaces detailed error payloads.       |

---

## API Reference

| Method | Route            | Description                                                      |
| :----- | :--------------- | :--------------------------------------------------------------- |
| `GET`  | `/health`        | Service health + retrieval-readiness probe.                     |
| `POST` | `/query`         | Executes the retrieval pipeline; returns answer + `from_cache`.  |
| `POST` | `/query/langchain` | Same, through the LangChain chain; off unless `ENABLE_LANGCHAIN_ENGINE`. |

---

## Roadmap

- **Streaming responses** over SSE for the `/query` endpoint.
- **Chunk-level source citations** with confidence scores in API responses.
- **Retrieval hit-rate** and answer faithfulness in the evaluation.
