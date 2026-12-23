# Project Aether

[![CI](https://github.com/gabaoun/Project-Aether/actions/workflows/ci.yml/badge.svg)](https://github.com/gabaoun/Project-Aether/actions/workflows/ci.yml)
[![CodeQL](https://github.com/gabaoun/Project-Aether/actions/workflows/codeql.yml/badge.svg)](https://github.com/gabaoun/Project-Aether/actions/workflows/codeql.yml)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)

A retrieval-augmented generation (RAG) API in Python that answers questions about Gabriel Penha's work. It searches six Markdown documents, writes an answer from what it finds and names the documents it used. Questions in Portuguese get answers in Portuguese; the others get English.

**[Open the live demo](https://project-aether-izd2.onrender.com/ui/)** · [API docs](https://project-aether-izd2.onrender.com/docs) · [The documents](portfolio/)

The demo runs on free hosting that sleeps when idle, so the first question can take about a minute.

[![The demo page: a question box, example questions and the list of documents](docs/demo.png)](https://project-aether-izd2.onrender.com/ui/)

**Stack:** Python, FastAPI, LlamaIndex Workflows, Gemini and Groq models, NumPy, React.

## How it works

```mermaid
flowchart TD
    Q["Question"] --> A{"Same question answered<br/>in the last hour?"}
    A -->|yes| Z["Saved answer + sources"]
    A -->|no| B["HyDE: draft a possible answer<br/>to search with"]
    B --> C["Vector search over portfolio/<br/>up to 5 chunks, 2 per document"]
    C --> D{"Enough to answer?"}
    D -->|"no, once"| E["Rewrite the search"]
    E --> C
    D -->|yes| F["Write the answer from the chunks"]
    F --> G["Answer + sources"]
```

- **Workflow:** each step is an event handler in a LlamaIndex `Workflow` ([`src/pipeline/retrieval.py`](src/pipeline/retrieval.py)).
- **Search:** Gemini embeddings and cosine similarity, in memory. There is no database. If embeddings fail, all six documents go to the model.
- **Models:** Gemini answers and Groq takes over if it fails. Either key works alone, but vector search needs the Gemini one.
- **Cache:** in memory, for one hour. It matches the exact question text, and a change to a document, model or prompt makes old answers unusable.
- **Personal data:** emails, phone numbers, CPF, CEP and Brazilian street addresses are masked when the documents load. Question text is kept out of the app's logs.
- **Safeguards:** 10 questions a minute per client, links removed from an answer unless they appear in the documents, and prompts that treat the question as untrusted data.
- **Failures:** an exhausted quota returns 429, and a workflow that runs past 75 seconds returns 504.

### Fitting in 512 MB

The free host stops a process that uses more than 512 MB. Importing LlamaIndex's Groq class also loaded `transformers` and PyTorch, and the app took about 554 MB just to import. Replacing that class with a [small wrapper around the Groq SDK](src/services/groq_client.py) brought it to about 169 MB. The stages that need the heavy libraries are off by default and load only when enabled.

## Run it

You need Python 3.11 or newer and a [Gemini](https://aistudio.google.com/apikey) or [Groq](https://console.groq.com/keys) API key.

```bash
git clone https://github.com/gabaoun/Project-Aether.git
cd Project-Aether
cp .env.example .env   # set GEMINI_API_KEY, GROQ_API_KEY or both
```

With Docker:

```bash
docker compose up --build
```

Or without it:

```bash
pip install -r requirements.txt
python main.py --api   # leave out --api to ask questions in the terminal
```

Open `http://localhost:8000/ui/`, or call the API:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Project Aether search its documents?"}'
```

The response has the `answer`, a `from_cache` flag and `source_nodes`, the file names of the documents sent to the model.

To answer from other documents, change the Markdown files in `portfolio/` and restart.

### API

| Route | What it does |
| :--- | :--- |
| `POST /query` | Answers a question of up to 1,000 characters. |
| `POST /query/langchain` | Same request and response through a simpler LangChain chain. Off by default. |
| `GET /health` | Says whether the service is up and search is ready. |
| `GET /ui/`, `GET /docs` | Demo page and OpenAPI docs. |

### Settings

Set these in `.env` or as environment variables.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | | Enables vector search and makes Gemini the main model. |
| `GROQ_API_KEY` | | Groq models: the fallback, or the only provider without a Gemini key. |
| `PORTFOLIO_MODE` | `false` | Answers as the portfolio assistant and declines other topics. The demo uses `true`. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model for every step that calls a model. |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini model for the embeddings. |
| `PORTFOLIO_DIR` | `portfolio/` | Folder with the Markdown documents. |
| `CONTEXT_CHUNKS` | `5` | Chunks sent to the model. |
| `CORS_ORIGINS` | portfolio site, localhost | Comma-separated origins that may call the API from a browser. |
| `LOG_LEVEL` | `INFO` | Level of the JSON logs. |
| `DEBUG` | `false` | Puts error details in API responses. |

### Optional stages

All are off by default, and the demo does not use them.

| Setting | Stage |
| :--- | :--- |
| `ENABLE_LANGCHAIN_ENGINE=true` | The LangChain chain behind `/query/langchain`. Needs a Groq key. |
| `ENABLE_RERANKER=true` | Cross-encoder reranking with `BAAI/bge-reranker-v2-m3`. Needs more than 2 GB of memory. |
| `ENABLE_NEO4J=true` | Adds context from an existing Neo4j graph (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`). Nothing here fills that graph. |
| `PHOENIX_COLLECTOR_ENDPOINT` | Arize Phoenix tracing under `python main.py`, once `llama-index-callbacks-arize-phoenix` is installed. |

## Tests and evaluation

```bash
pytest
ruff check .
mypy src/ main.py
```

CI runs all three on pushes to `main` and on pull requests. The unit tests mock the models.

Answer quality is checked separately, with 12 questions in [`evals/`](evals/): 5 factual, 3 with false premises (such as an invented PhD), 2 out of scope and 2 prompt injections. The script posts them to a running server and checks each answer for required and forbidden text.

```bash
python -m evals.run_eval --base-url http://localhost:8000 --out evals/last_run.json
python -m evals.run_eval --replay evals/last_run.json   # score saved answers again, offline
```

These are string checks, so they catch only what the question's author anticipated. CI tests the scoring code, not live answers.

Each stage of a question logs its duration as JSON (`hyde_llm`, `vector_search`, `relevance_judge_llm`, `answer_llm` and so on).

## Limits

- A model writes the answers and can be wrong. The sources are there to check.
- Six short documents, one chunk each, would fit in a single prompt. The search shows the technique; this corpus does not need it.
- Vectors, cached answers and rate limits live in one process. A restart clears them, and several instances would not share them.
- The project used Chroma Cloud and Redis until December 2026. [ADR 004](docs/adr/004-In-Memory-Search-and-Cache.md) explains the change.
- The AWS code has not been applied to a real account from this repository, and the demo does not use it.

## What is in the repository

| Path | Contents |
| :--- | :--- |
| `src/api/` | FastAPI app and the built demo page. |
| `src/pipeline/` | The LlamaIndex workflow and the LangChain chain. |
| `src/services/` | Search index, cache, model clients and Neo4j. |
| `src/core/pii.py` | Personal data masking. |
| `src/retrieval/`, `scripts/` | A LoRA reranker class and its training script. No trained adapter is included, and the API does not use them. |
| `src/infra/aws/`, `template.yaml` | Lambda that masks and chunks each text file uploaded to S3 (AWS SAM). |
| `infra/terraform/` | ECS Fargate for the API, and an HTTP endpoint for the same Lambda code. [README](infra/terraform/README.md) |
| `frontend/` | React source of the demo page. It includes the text of `portfolio/`, so rebuild when either changes: `npm run build`, then replace `src/api/static/` with `dist/`. |
| `services/django/` | Separate Django REST API to tag and review documents. [README](services/django/document_registry/README.md) |
| `services/go/` | Three Go prototypes: gateway, scraper and WebSocket. [README](services/go/README.md) |
| `docs/adr/` | Architecture decision records. |

## License

[Apache 2.0](LICENSE)
