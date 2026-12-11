from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Principal(BaseModel):
    """Authenticated caller identity and effective ACL principals."""

    user_id: str
    email: str | None = None
    roles: list[str] = Field(default_factory=list)
    groups: list[str] = Field(default_factory=list)
    auth_mode: str = "dev"

    def acl_tokens(self) -> list[str]:
        tokens = ["public", f"user:{self.user_id}"]
        if self.email and self.email != self.user_id:
            tokens.append(f"user:{self.email}")
        tokens.extend(f"role:{r}" for r in self.roles if r)
        tokens.extend(f"group:{g}" for g in self.groups if g)
        # Preserve order while deduplicating
        return list(dict.fromkeys(tokens))

    def is_admin(self) -> bool:
        return "admin" in self.roles or "platform_engineer" in self.roles

    def is_knowledge_manager(self) -> bool:
        return self.is_admin() or "knowledge_manager" in self.roles


class CollectionCreate(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    default_acl_allow: list[str] = Field(default_factory=lambda: ["public"])


class CollectionOut(BaseModel):
    id: str
    name: str
    description: str
    default_acl_allow: list[str]
    created_at: datetime


class DocumentOut(BaseModel):
    id: str
    collection_id: str
    source_uri: str
    title: str
    file_ext: str
    content_hash: str
    acl_allow: list[str]
    acl_deny: list[str]
    status: str
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class SyncDirectoryRequest(BaseModel):
    collection_id: str = "default"
    directory_path: str
    acl_allow: list[str] = Field(default_factory=lambda: ["public"])
    acl_deny: list[str] = Field(default_factory=list)
    delete_missing: bool = True


class SyncResult(BaseModel):
    job_id: str
    collection_id: str
    indexed: int = 0
    updated: int = 0
    skipped: int = 0
    deleted: int = 0
    failed: int = 0
    errors: list[str] = Field(default_factory=list)


class IngestionJobOut(BaseModel):
    id: str
    collection_id: str
    source_uri: str
    status: str
    documents_processed: int
    chunks_created: int
    error: str | None = None
    started_at: datetime
    finished_at: datetime | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    history: list[ChatTurn] = Field(default_factory=list)
    collection_ids: list[str] | None = None
    stream: bool = False


class Citation(BaseModel):
    source_id: str
    document_id: str
    document_title: str
    source_uri: str
    page_number: int
    chunk_id: str
    snippet: str
    score: float


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    rewritten_query: str | None = None
    route_used: str = ""
    fallback_used: bool = False
    trace_id: str = ""
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    guardrail_flags: list[str] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    trace_id: str
    conversation_id: str | None = None
    rating: Literal["up", "down"]
    comment: str = ""


class FeedbackOut(BaseModel):
    id: str
    trace_id: str
    rating: Literal["up", "down"]
    created_at: datetime


class RuntimeConfigData(BaseModel):
    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    vector_top_k: int = Field(default=20, ge=1, le=100)
    keyword_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_n: int = Field(default=8, ge=1, le=30)
    rrf_k: int = Field(default=60, ge=1, le=200)
    min_rerank_score: float = Field(default=0.15, ge=-10.0, le=10.0)
    min_vector_score: float = Field(default=0.64, ge=0.0, le=1.0)
    fast_model: str = "gemini-3.1-flash-lite"
    strong_model: str = "gemini-3.1-flash-lite"
    fallback_model: str = "gemini-3.1-flash-lite"
    groq_fallback_model: str = "qwen/qwen3.8-27b"
    pii_mode: Literal["redact", "block", "off"] = "redact"


class ConfigVersionCreate(BaseModel):
    config: RuntimeConfigData
    note: str = ""


class ConfigVersionOut(BaseModel):
    version: int
    is_active: bool
    config: RuntimeConfigData
    note: str
    created_by: str
    created_at: datetime


class AnalyticsOut(BaseModel):
    total_queries: int
    refusal_rate: float
    fallback_rate: float
    p95_ttft_ms: float
    p95_total_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_estimated_cost_usd: float
    feedback_up: int
    feedback_down: int
    total_documents: int
    total_chunks: int


class AuditLogOut(BaseModel):
    id: str
    event_type: str
    user_id: str
    principals: list[str]
    resource_type: str
    resource_id: str
    details: dict[str, Any]
    allowed: bool
    created_at: datetime
