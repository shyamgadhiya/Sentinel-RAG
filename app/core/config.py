from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "rag-platform"
    env: str = "local"
    api_prefix: str = "/api/v1"
    data_dir: str = "./data"
    sqlite_path: str = "./data/rag.db"
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Vector DB (Milvus Lite locally or Milvus server URI)
    vector_store_backend: Literal["auto", "milvus", "sqlite"] = "auto"
    milvus_uri: str = Field(
        default="./data/milvus.db",
        validation_alias=AliasChoices("VECTOR_DB_URI", "MILVUS_URI"),
    )
    milvus_collection: str = "rag_chunks"

    # HuggingFace self-hosted embeddings & cross-encoder reranker
    embedding_provider: Literal["huggingface", "mock"] = "huggingface"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32

    reranker_provider: Literal["huggingface", "mock"] = "huggingface"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_n: int = 8
    preload_models: bool = True

    # Custom LLM Router (no LiteLLM)
    llm_provider: Literal["auto", "gemini", "groq", "openai_compat", "mock"] = "auto"
    gemini_api_key: str = ""
    primary_fast_model: str = "gemini-3.1-flash-lite"
    primary_strong_model: str = "gemini-3.1-flash-lite"
    fallback_model: str = "gemini-3.1-flash-lite"
    llm_timeout_seconds: float = 45.0

    # Groq fallback (e.g. qwen/qwen3.8-27b when Gemini hits rate limits / high demand)
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_fallback_model: str = "qwen/qwen3.8-27b"

    llm_fallback_openai_base_url: str = ""
    llm_fallback_openai_api_key: str = ""
    llm_fallback_openai_model: str = ""

    # Retrieval & chunking defaults (seeded into versioned admin config)
    chunk_size: int = 700
    chunk_overlap: int = 100
    vector_top_k: int = 20
    keyword_top_k: int = 20
    rerank_top_n: int = 8
    rrf_k: int = 60
    min_rerank_score: float = 0.15
    min_vector_score: float = 0.64

    # Auth & Security (OIDC-ready)
    auth_dev_mode: bool = True
    jwt_secret: str = "local-dev-secret-change-in-production"
    jwt_algorithm: str = "HS256"
    oidc_jwks_url: str = ""
    oidc_issuer: str = ""
    oidc_audience: str = ""
    rate_limit_per_minute: int = 60

    # Guardrails
    guardrails_enabled: bool = True
    pii_mode: Literal["redact", "block", "off"] = "redact"

    # Observability
    otel_export_console: bool = False
    otel_exporter_otlp_endpoint: str = ""

    @model_validator(mode="after")
    def _align_milvus_path_with_data_dir(self) -> "Settings":
        if self.data_dir != "./data" and self.milvus_uri == "./data/milvus.db":
            self.milvus_uri = str(Path(self.data_dir) / "milvus.db")
        return self

    def ensure_dirs(self) -> None:
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        if not self.milvus_uri.startswith(("http://", "https://", "tcp://")):
            Path(self.milvus_uri).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
