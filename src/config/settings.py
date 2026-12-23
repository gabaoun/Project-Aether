
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Configuration settings for Project Aether.
    """
    groq_api_key: str | None = None
    # Optional. When set, Gemini answers and Groq becomes the fallback.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Chunks sent to the answer LLM. Groq's free tier allows 8K tokens/minute
    # per model, so context size decides how many questions fit in a minute.
    context_chunks: int = 5
    # Search: Markdown documents embedded in memory (src/services/local_index.py).
    portfolio_dir: str = str(Path(__file__).resolve().parents[2] / "portfolio")
    embedding_model: str = "gemini-embedding-001"

    phoenix_collector_endpoint: str = "http://localhost:6006"
    log_level: str = "INFO"

    # BAAI/bge-reranker-v2-m3 is ~600M params (~2GB+ resident) - loading it
    # eagerly at startup OOM-kills a 512MB free-tier host before the port
    # ever opens. Off by default; enable on a host with enough headroom.
    enable_reranker: bool = False

    # langchain-core alone costs ~230-290MB RSS just to import (measured
    # 2026-08-14, python -c "from langchain_core... import ...") - close
    # to the entire 512MB budget on Render's free tier by itself, before
    # the rest of the app (llama-index-core, fastapi) is even
    # loaded. Off by default for the same reason as enable_reranker above;
    # src/api/app.py keeps the import itself inside the flag, not just the
    # instantiation, so disabling this actually avoids paying the cost.
    enable_langchain_engine: bool = False

    enable_neo4j: bool = False
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"

    debug: bool = False

    portfolio_mode: bool = False

    # Origins allowed to call the API from a browser (CORS). Comma-separated
    # via env var CORS_ORIGINS. Defaults cover the portfolio site + local dev.
    cors_origins: str = "https://gabaoun.github.io,http://localhost:3000,http://localhost:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
