from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.schemas import (
    AnalyticsOut,
    AuditLogOut,
    CollectionCreate,
    CollectionOut,
    ConfigVersionOut,
    DocumentOut,
    FeedbackOut,
    IngestionJobOut,
    Principal,
    RuntimeConfigData,
)


@dataclass(slots=True)
class ChunkInput:
    id: str
    chunk_index: int
    page_number: int
    section_heading: str
    content: str
    content_hash: str
    token_count: int
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchHit:
    chunk_id: str
    document_id: str
    collection_id: str
    document_title: str
    source_uri: str
    page_number: int
    section_heading: str
    content: str
    metadata: dict[str, Any]
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class RAGStore(Protocol):
    """Swappable persistence and hybrid-search interface (SQLite locally -> Postgres/pgvector in prod)."""

    def ensure_default_collection(self) -> None: ...
    def create_collection(self, req: CollectionCreate) -> CollectionOut: ...
    def list_collections(self) -> list[CollectionOut]: ...
    def get_collection(self, collection_id: str) -> CollectionOut | None: ...

    def get_document_by_source(self, collection_id: str, source_uri: str) -> DocumentOut | None: ...
    def get_document(self, document_id: str) -> DocumentOut | None: ...
    def list_documents(self, principal: Principal, collection_id: str | None = None) -> list[DocumentOut]: ...
    def upsert_document_with_chunks(
        self,
        *,
        doc_id: str,
        collection_id: str,
        source_uri: str,
        title: str,
        file_ext: str,
        content_hash: str,
        acl_allow: list[str],
        acl_deny: list[str],
        metadata: dict[str, Any],
        chunks: list[ChunkInput],
    ) -> DocumentOut: ...
    def delete_document(self, document_id: str) -> bool: ...

    def search_vector(
        self,
        query_embedding: list[float],
        principal: Principal,
        top_k: int,
        collection_ids: list[str] | None = None,
    ) -> list[SearchHit]: ...

    def search_keyword(
        self,
        query: str,
        principal: Principal,
        top_k: int,
        collection_ids: list[str] | None = None,
    ) -> list[SearchHit]: ...

    def create_job(self, collection_id: str, source_uri: str) -> str: ...
    def finish_job(self, job_id: str, status: str, documents_processed: int, chunks_created: int, error: str | None = None) -> None: ...
    def list_jobs(self, limit: int = 50) -> list[IngestionJobOut]: ...

    def seed_config_if_empty(self, config: RuntimeConfigData, created_by: str = "system") -> ConfigVersionOut: ...
    def get_active_config(self) -> ConfigVersionOut: ...
    def save_config_version(self, config: RuntimeConfigData, note: str, created_by: str) -> ConfigVersionOut: ...
    def rollback_config(self, version: int, created_by: str) -> ConfigVersionOut | None: ...
    def list_config_versions(self) -> list[ConfigVersionOut]: ...

    def add_feedback(self, trace_id: str, conversation_id: str | None, user_id: str, rating: str, comment: str) -> FeedbackOut: ...
    def record_query_metric(
        self,
        *,
        trace_id: str,
        user_id: str,
        query_text: str,
        rewritten_query: str | None,
        route_used: str,
        fallback_used: bool,
        refused: bool,
        ttft_ms: float,
        total_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
        guardrail_flags: list[str],
    ) -> None: ...
    def get_analytics(self) -> AnalyticsOut: ...

    def record_audit_log(
        self,
        *,
        event_type: str,
        user_id: str,
        principals: list[str],
        resource_type: str,
        resource_id: str,
        details: dict[str, Any],
        allowed: bool,
    ) -> None: ...
    def list_audit_logs(self, limit: int = 100) -> list[AuditLogOut]: ...
    def close(self) -> None: ...
