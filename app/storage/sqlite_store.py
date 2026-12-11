import json
import math
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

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
from app.storage.interfaces import ChunkInput, SearchHit


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_FTS_RESERVED = {"AND", "OR", "NOT", "NEAR"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(val: str | None) -> datetime:
    if not val:
        return datetime.now(timezone.utc)
    return datetime.fromisoformat(val)


def sanitize_fts_query(query: str) -> str:
    """Convert raw user text into safe FTS5 OR terms to avoid syntax errors."""
    tokens = [
        t for t in _TOKEN_RE.findall(query)
        if len(t) >= 1 and t.upper() not in _FTS_RESERVED
    ]
    if not tokens:
        return ""
    unique = list(dict.fromkeys(tokens))[:32]
    return " OR ".join(f'"{tok}"' for tok in unique)


def _normalize_vector(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


class SQLiteRAGStore:
    """Zero-Docker local RAG store using SQLite, FTS5 BM25, NumPy vector cosine, and SQL ACL filtering."""

    def __init__(self, db_path: str, vector_store: Any | None = None):
        self.db_path = db_path
        self.vector_store = vector_store
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA foreign_keys = ON;
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;

                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    default_acl_allow_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                    source_uri TEXT NOT NULL,
                    title TEXT NOT NULL,
                    file_ext TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    acl_allow_json TEXT NOT NULL,
                    acl_deny_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(collection_id, source_uri)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    collection_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER NOT NULL DEFAULT 1,
                    section_heading TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    token_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection_id);

                CREATE TABLE IF NOT EXISTS chunk_acls (
                    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    principal TEXT NOT NULL,
                    is_deny INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (chunk_id, principal, is_deny)
                );

                CREATE INDEX IF NOT EXISTS idx_chunk_acls_lookup
                    ON chunk_acls(principal, is_deny, chunk_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    title,
                    content,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    status TEXT NOT NULL,
                    documents_processed INTEGER NOT NULL DEFAULT 0,
                    chunks_created INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS config_versions (
                    version INTEGER PRIMARY KEY AUTOINCREMENT,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    conversation_id TEXT,
                    user_id TEXT NOT NULL,
                    rating TEXT NOT NULL,
                    comment TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_metrics (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    rewritten_query TEXT,
                    route_used TEXT NOT NULL,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    refused INTEGER NOT NULL DEFAULT 0,
                    ttft_ms REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    guardrail_flags_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    principals_json TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    allowed INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                "UPDATE ingestion_jobs SET status = 'interrupted', finished_at = ? WHERE status IN ('running', 'queued')",
                (_utc_now(),),
            )
            self._conn.commit()
        self.ensure_default_collection()

    def close(self) -> None:
        with self._lock:
            if self.vector_store is not None:
                self.vector_store.close()
            self._conn.close()

    def ensure_default_collection(self) -> None:
        with self._lock:
            row = self._conn.execute("SELECT id FROM collections WHERE id = 'default'").fetchone()
            if not row:
                self._conn.execute(
                    """
                    INSERT INTO collections (id, name, description, default_acl_allow_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    ("default", "Default Knowledge Base", "Default document collection", '["public"]', _utc_now()),
                )
                self._conn.commit()

    def create_collection(self, req: CollectionCreate) -> CollectionOut:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO collections (id, name, description, default_acl_allow_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (req.id, req.name, req.description, json.dumps(req.default_acl_allow), now),
            )
            self._conn.commit()
        return CollectionOut(
            id=req.id,
            name=req.name,
            description=req.description,
            default_acl_allow=req.default_acl_allow,
            created_at=_parse_dt(now),
        )

    def get_collection(self, collection_id: str) -> CollectionOut | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM collections WHERE id = ?", (collection_id,)).fetchone()
        if not row:
            return None
        return self._row_to_collection(row)

    def list_collections(self) -> list[CollectionOut]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM collections ORDER BY created_at ASC").fetchall()
        return [self._row_to_collection(r) for r in rows]

    @staticmethod
    def _row_to_collection(row: sqlite3.Row) -> CollectionOut:
        return CollectionOut(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            default_acl_allow=json.loads(row["default_acl_allow_json"]),
            created_at=_parse_dt(row["created_at"]),
        )

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentOut:
        return DocumentOut(
            id=row["id"],
            collection_id=row["collection_id"],
            source_uri=row["source_uri"],
            title=row["title"],
            file_ext=row["file_ext"],
            content_hash=row["content_hash"],
            acl_allow=json.loads(row["acl_allow_json"]),
            acl_deny=json.loads(row["acl_deny_json"]),
            status=row["status"],
            chunk_count=row["chunk_count"],
            metadata=json.loads(row["metadata_json"]),
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def get_document_by_source(self, collection_id: str, source_uri: str) -> DocumentOut | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE collection_id = ? AND source_uri = ?",
                (collection_id, source_uri),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document(self, document_id: str) -> DocumentOut | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self, principal: Principal, collection_id: str | None = None) -> list[DocumentOut]:
        with self._lock:
            if collection_id:
                rows = self._conn.execute(
                    "SELECT * FROM documents WHERE collection_id = ? ORDER BY updated_at DESC",
                    (collection_id,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM documents ORDER BY updated_at DESC").fetchall()
        docs = [self._row_to_document(r) for r in rows]
        if principal.is_admin():
            return docs
        caller_tokens = set(principal.acl_tokens())
        return [
            d for d in docs
            if (set(d.acl_allow) & caller_tokens) and not (set(d.acl_deny) & caller_tokens)
        ]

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
    ) -> DocumentOut:
        now = _utc_now()
        allow_clean = list(dict.fromkeys(acl_allow))
        deny_clean = list(dict.fromkeys(acl_deny))

        with self._lock:
            existing = self._conn.execute(
                "SELECT id, created_at FROM documents WHERE collection_id = ? AND source_uri = ?",
                (collection_id, source_uri),
            ).fetchone()
            target_doc_id = existing["id"] if existing else doc_id
            created_at = existing["created_at"] if existing else now

            if existing:
                old_chunk_ids = [
                    r["id"]
                    for r in self._conn.execute("SELECT id FROM chunks WHERE document_id = ?", (target_doc_id,)).fetchall()
                ]
                for cid in old_chunk_ids:
                    self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
                self._conn.execute("DELETE FROM chunks WHERE document_id = ?", (target_doc_id,))
                self._conn.execute(
                    """
                    UPDATE documents
                    SET title = ?, file_ext = ?, content_hash = ?, acl_allow_json = ?, acl_deny_json = ?,
                        status = 'indexed', chunk_count = ?, metadata_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        title,
                        file_ext,
                        content_hash,
                        json.dumps(allow_clean),
                        json.dumps(deny_clean),
                        len(chunks),
                        json.dumps(metadata),
                        now,
                        target_doc_id,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO documents (
                        id, collection_id, source_uri, title, file_ext, content_hash,
                        acl_allow_json, acl_deny_json, status, chunk_count, metadata_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'indexed', ?, ?, ?, ?)
                    """,
                    (
                        target_doc_id,
                        collection_id,
                        source_uri,
                        title,
                        file_ext,
                        content_hash,
                        json.dumps(allow_clean),
                        json.dumps(deny_clean),
                        len(chunks),
                        json.dumps(metadata),
                        created_at,
                        now,
                    ),
                )

            for ch in chunks:
                vec_bytes = _normalize_vector(ch.embedding).tobytes()
                self._conn.execute(
                    """
                    INSERT INTO chunks (
                        id, document_id, collection_id, chunk_index, page_number,
                        section_heading, content, content_hash, token_count, metadata_json, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch.id,
                        target_doc_id,
                        collection_id,
                        ch.chunk_index,
                        ch.page_number,
                        ch.section_heading,
                        ch.content,
                        ch.content_hash,
                        ch.token_count,
                        json.dumps(ch.metadata),
                        vec_bytes,
                    ),
                )
                self._conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, title, content) VALUES (?, ?, ?)",
                    (ch.id, title, ch.content),
                )
                for principal_tok in allow_clean:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO chunk_acls (chunk_id, principal, is_deny) VALUES (?, ?, 0)",
                        (ch.id, principal_tok),
                    )
                for deny_tok in deny_clean:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO chunk_acls (chunk_id, principal, is_deny) VALUES (?, ?, 1)",
                        (ch.id, deny_tok),
                    )

            if self.vector_store is not None:
                self.vector_store.upsert_document_chunks(
                    document_id=target_doc_id,
                    collection_id=collection_id,
                    document_title=title,
                    source_uri=source_uri,
                    acl_allow=allow_clean,
                    acl_deny=deny_clean,
                    chunks=chunks,
                )

            self._conn.commit()
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (target_doc_id,)).fetchone()
        return self._row_to_document(row)

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            chunk_rows = self._conn.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,)).fetchall()
            if not chunk_rows:
                exists = self._conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
                if not exists:
                    return False
            for r in chunk_rows:
                self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (r["id"],))
            cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            if self.vector_store is not None:
                self.vector_store.delete_document(document_id)
            self._conn.commit()
            return cur.rowcount > 0

    def _acl_sql_clause(
        self,
        principal: Principal,
        collection_ids: list[str] | None,
        chunk_alias: str = "c",
    ) -> tuple[str, list[Any]]:
        tokens = principal.acl_tokens()
        placeholders = ",".join("?" for _ in tokens)
        # Permission filter is enforced directly in SQL before scoring/ranking.
        clauses = [
            f"""
            EXISTS (
                SELECT 1 FROM chunk_acls ca_allow
                WHERE ca_allow.chunk_id = {chunk_alias}.id
                  AND ca_allow.is_deny = 0
                  AND ca_allow.principal IN ({placeholders})
            )
            """,
            f"""
            NOT EXISTS (
                SELECT 1 FROM chunk_acls ca_deny
                WHERE ca_deny.chunk_id = {chunk_alias}.id
                  AND ca_deny.is_deny = 1
                  AND ca_deny.principal IN ({placeholders})
            )
            """,
        ]
        params: list[Any] = [*tokens, *tokens]
        if collection_ids:
            col_ph = ",".join("?" for _ in collection_ids)
            clauses.append(f"{chunk_alias}.collection_id IN ({col_ph})")
            params.extend(collection_ids)
        return " AND ".join(clauses), params

    def backfill_vector_store(self) -> int:
        """Sync existing SQLite chunks into Milvus if Milvus collection is currently empty."""
        if self.vector_store is None or self.vector_store.count() > 0:
            return 0
        with self._lock:
            docs = self._conn.execute("SELECT * FROM documents").fetchall()
            migrated = 0
            for d in docs:
                chunk_rows = self._conn.execute(
                    "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC",
                    (d["id"],),
                ).fetchall()
                if not chunk_rows:
                    continue
                chunk_inputs = [
                    ChunkInput(
                        id=r["id"],
                        chunk_index=r["chunk_index"],
                        page_number=r["page_number"],
                        section_heading=r["section_heading"],
                        content=r["content"],
                        content_hash=r["content_hash"],
                        token_count=r["token_count"],
                        embedding=np.frombuffer(r["embedding"], dtype=np.float32).tolist(),
                        metadata=json.loads(r["metadata_json"]),
                    )
                    for r in chunk_rows
                ]
                self.vector_store.upsert_document_chunks(
                    document_id=d["id"],
                    collection_id=d["collection_id"],
                    document_title=d["title"],
                    source_uri=d["source_uri"],
                    acl_allow=json.loads(d["acl_allow_json"]),
                    acl_deny=json.loads(d["acl_deny_json"]),
                    chunks=chunk_inputs,
                )
                migrated += len(chunk_inputs)
            return migrated

    def search_vector(
        self,
        query_embedding: list[float],
        principal: Principal,
        top_k: int,
        collection_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        if self.vector_store is not None:
            return self.vector_store.search_vector(
                query_embedding=query_embedding,
                principal=principal,
                top_k=top_k,
                collection_ids=collection_ids,
            )
        if top_k <= 0:
            return []
        q_vec = _normalize_vector(query_embedding)
        acl_sql, params = self._acl_sql_clause(principal, collection_ids, chunk_alias="c")
        sql = f"""
            SELECT c.id, c.document_id, c.collection_id, d.title AS document_title,
                   d.source_uri, c.page_number, c.section_heading, c.content,
                   c.metadata_json, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {acl_sql}
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        valid_rows: list[sqlite3.Row] = []
        vectors: list[np.ndarray] = []
        dim = q_vec.shape[0]
        for row in rows:
            arr = np.frombuffer(row["embedding"], dtype=np.float32)
            if arr.shape[0] == dim:
                valid_rows.append(row)
                vectors.append(arr)
        if not valid_rows:
            return []

        mat = np.vstack(vectors)
        scores = mat @ q_vec
        k = min(top_k, len(valid_rows))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        hits: list[SearchHit] = []
        for idx in top_idx:
            r = valid_rows[int(idx)]
            hits.append(
                SearchHit(
                    chunk_id=r["id"],
                    document_id=r["document_id"],
                    collection_id=r["collection_id"],
                    document_title=r["document_title"],
                    source_uri=r["source_uri"],
                    page_number=r["page_number"],
                    section_heading=r["section_heading"],
                    content=r["content"],
                    metadata=json.loads(r["metadata_json"]),
                    vector_score=float(scores[int(idx)]),
                )
            )
        return hits

    def search_keyword(
        self,
        query: str,
        principal: Principal,
        top_k: int,
        collection_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0:
            return []
        fts_query = sanitize_fts_query(query)
        if not fts_query:
            return []
        acl_sql, acl_params = self._acl_sql_clause(principal, collection_ids, chunk_alias="c")
        sql = f"""
            SELECT c.id, c.document_id, c.collection_id, d.title AS document_title,
                   d.source_uri, c.page_number, c.section_heading, c.content,
                   c.metadata_json, bm25(chunks_fts) AS raw_bm25
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE chunks_fts MATCH ?
              AND {acl_sql}
            ORDER BY raw_bm25 ASC
            LIMIT ?
        """
        params = [fts_query, *acl_params, top_k]
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        hits: list[SearchHit] = []
        for r in rows:
            # SQLite FTS5 bm25() returns negative values where more negative = better match.
            raw = float(r["raw_bm25"])
            bm25_positive = max(0.0, -raw)
            hits.append(
                SearchHit(
                    chunk_id=r["id"],
                    document_id=r["document_id"],
                    collection_id=r["collection_id"],
                    document_title=r["document_title"],
                    source_uri=r["source_uri"],
                    page_number=r["page_number"],
                    section_heading=r["section_heading"],
                    content=r["content"],
                    metadata=json.loads(r["metadata_json"]),
                    bm25_score=bm25_positive,
                )
            )
        return hits

    def create_job(self, collection_id: str, source_uri: str) -> str:
        job_id = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingestion_jobs (id, collection_id, source_uri, status, started_at)
                VALUES (?, ?, ?, 'running', ?)
                """,
                (job_id, collection_id, source_uri, _utc_now()),
            )
            self._conn.commit()
        return job_id

    def finish_job(
        self,
        job_id: str,
        status: str,
        documents_processed: int,
        chunks_created: int,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = ?, documents_processed = ?, chunks_created = ?, error = ?, finished_at = ?
                WHERE id = ?
                """,
                (status, documents_processed, chunks_created, error, _utc_now(), job_id),
            )
            self._conn.commit()

    def list_jobs(self, limit: int = 50) -> list[IngestionJobOut]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ingestion_jobs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            IngestionJobOut(
                id=r["id"],
                collection_id=r["collection_id"],
                source_uri=r["source_uri"],
                status=r["status"],
                documents_processed=r["documents_processed"],
                chunks_created=r["chunks_created"],
                error=r["error"],
                started_at=_parse_dt(r["started_at"]),
                finished_at=_parse_dt(r["finished_at"]) if r["finished_at"] else None,
            )
            for r in rows
        ]

    def seed_config_if_empty(self, config: RuntimeConfigData, created_by: str = "system") -> ConfigVersionOut:
        with self._lock:
            row = self._conn.execute("SELECT * FROM config_versions WHERE is_active = 1").fetchone()
            if row:
                return self._row_to_config(row)
        return self.save_config_version(config, note="Initial runtime configuration", created_by=created_by)

    def get_active_config(self) -> ConfigVersionOut:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM config_versions WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
        if not row:
            return self.save_config_version(RuntimeConfigData(), note="Default fallback", created_by="system")
        return self._row_to_config(row)

    def save_config_version(self, config: RuntimeConfigData, note: str, created_by: str) -> ConfigVersionOut:
        now = _utc_now()
        with self._lock:
            self._conn.execute("UPDATE config_versions SET is_active = 0 WHERE is_active = 1")
            cur = self._conn.execute(
                """
                INSERT INTO config_versions (is_active, config_json, note, created_by, created_at)
                VALUES (1, ?, ?, ?, ?)
                """,
                (config.model_dump_json(), note, created_by, now),
            )
            version = cur.lastrowid
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM config_versions WHERE version = ?", (version,)).fetchone()
        return self._row_to_config(row)

    def rollback_config(self, version: int, created_by: str) -> ConfigVersionOut | None:
        with self._lock:
            target = self._conn.execute("SELECT * FROM config_versions WHERE version = ?", (version,)).fetchone()
        if not target:
            return None
        cfg = RuntimeConfigData.model_validate_json(target["config_json"])
        return self.save_config_version(cfg, note=f"Rollback to v{version}", created_by=created_by)

    def list_config_versions(self) -> list[ConfigVersionOut]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM config_versions ORDER BY version DESC").fetchall()
        return [self._row_to_config(r) for r in rows]

    @staticmethod
    def _row_to_config(row: sqlite3.Row) -> ConfigVersionOut:
        return ConfigVersionOut(
            version=row["version"],
            is_active=bool(row["is_active"]),
            config=RuntimeConfigData.model_validate_json(row["config_json"]),
            note=row["note"],
            created_by=row["created_by"],
            created_at=_parse_dt(row["created_at"]),
        )

    def add_feedback(
        self,
        trace_id: str,
        conversation_id: str | None,
        user_id: str,
        rating: str,
        comment: str,
    ) -> FeedbackOut:
        fb_id = str(uuid.uuid4())
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feedback (id, trace_id, conversation_id, user_id, rating, comment, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (fb_id, trace_id, conversation_id, user_id, rating, comment, now),
            )
            self._conn.commit()
        return FeedbackOut(id=fb_id, trace_id=trace_id, rating=rating, created_at=_parse_dt(now))  # type: ignore[arg-type]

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
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO query_metrics (
                    id, trace_id, user_id, query_text, rewritten_query, route_used,
                    fallback_used, refused, ttft_ms, total_ms, prompt_tokens,
                    completion_tokens, estimated_cost_usd, guardrail_flags_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    trace_id,
                    user_id,
                    query_text,
                    rewritten_query,
                    route_used,
                    int(fallback_used),
                    int(refused),
                    ttft_ms,
                    total_ms,
                    prompt_tokens,
                    completion_tokens,
                    estimated_cost_usd,
                    json.dumps(guardrail_flags),
                    _utc_now(),
                ),
            )
            self._conn.commit()

    def get_analytics(self) -> AnalyticsOut:
        with self._lock:
            rows = self._conn.execute(
                "SELECT fallback_used, refused, ttft_ms, total_ms, prompt_tokens, completion_tokens, estimated_cost_usd FROM query_metrics"
            ).fetchall()
            fb_up = self._conn.execute("SELECT COUNT(*) FROM feedback WHERE rating = 'up'").fetchone()[0]
            fb_down = self._conn.execute("SELECT COUNT(*) FROM feedback WHERE rating = 'down'").fetchone()[0]
            doc_cnt = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_cnt = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        n = len(rows)
        if n == 0:
            return AnalyticsOut(
                total_queries=0,
                refusal_rate=0.0,
                fallback_rate=0.0,
                p95_ttft_ms=0.0,
                p95_total_ms=0.0,
                total_prompt_tokens=0,
                total_completion_tokens=0,
                total_estimated_cost_usd=0.0,
                feedback_up=fb_up,
                feedback_down=fb_down,
                total_documents=doc_cnt,
                total_chunks=chunk_cnt,
            )

        ttfts = sorted(float(r["ttft_ms"]) for r in rows)
        totals = sorted(float(r["total_ms"]) for r in rows)
        p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
        return AnalyticsOut(
            total_queries=n,
            refusal_rate=sum(r["refused"] for r in rows) / n,
            fallback_rate=sum(r["fallback_used"] for r in rows) / n,
            p95_ttft_ms=round(ttfts[p95_idx], 2),
            p95_total_ms=round(totals[p95_idx], 2),
            total_prompt_tokens=sum(r["prompt_tokens"] for r in rows),
            total_completion_tokens=sum(r["completion_tokens"] for r in rows),
            total_estimated_cost_usd=round(sum(float(r["estimated_cost_usd"]) for r in rows), 6),
            feedback_up=fb_up,
            feedback_down=fb_down,
            total_documents=doc_cnt,
            total_chunks=chunk_cnt,
        )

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
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_logs (
                    id, event_type, user_id, principals_json, resource_type,
                    resource_id, details_json, allowed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    event_type,
                    user_id,
                    json.dumps(principals),
                    resource_type,
                    resource_id,
                    json.dumps(details),
                    int(allowed),
                    _utc_now(),
                ),
            )
            self._conn.commit()

    def list_audit_logs(self, limit: int = 100) -> list[AuditLogOut]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            AuditLogOut(
                id=r["id"],
                event_type=r["event_type"],
                user_id=r["user_id"],
                principals=json.loads(r["principals_json"]),
                resource_type=r["resource_type"],
                resource_id=r["resource_id"],
                details=json.loads(r["details_json"]),
                allowed=bool(r["allowed"]),
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]
