import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from app.core.schemas import Principal
from app.storage.interfaces import ChunkInput, SearchHit


def _normalize_list(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


def _import_milvus_client():
    """Import MilvusClient safely even if .env defines MILVUS_URI=./data/milvus.db."""
    had_env = "MILVUS_URI" in os.environ
    orig_env = os.environ.get("MILVUS_URI")
    # pymilvus calls dotenv.load_dotenv() at import time and fails if MILVUS_URI is a local file path.
    if not orig_env or not orig_env.startswith(("http://", "https://")):
        os.environ["MILVUS_URI"] = ""
    try:
        from pymilvus import MilvusClient

        return MilvusClient
    finally:
        if had_env and orig_env is not None:
            os.environ["MILVUS_URI"] = orig_env
        elif not had_env:
            os.environ.pop("MILVUS_URI", None)


class MilvusVectorStore:
    """Milvus Lite / Milvus Server vector store with scalar ACL filtering enforced inside search."""

    def __init__(self, uri: str, collection_name: str = "rag_chunks"):
        MilvusClient = _import_milvus_client()

        if not uri.startswith(("http://", "https://", "tcp://")):
            Path(uri).parent.mkdir(parents=True, exist_ok=True)
        self.uri = uri
        self.collection_name = collection_name
        self._lock = threading.RLock()
        self._client = self._connect_with_retry(MilvusClient, uri)
        self._loaded = False
        self._dim: int | None = self._detect_existing_dim()

    @staticmethod
    def _connect_with_retry(client_cls, uri: str, attempts: int = 12, delay: float = 0.25):
        # Disable aggressive idle keepalive pings so milvus-lite never sends GOAWAY too_many_pings.
        grpc_opts = {
            "grpc.keepalive_time_ms": 600_000,
            "grpc.keepalive_timeout_ms": 20_000,
            "grpc.keepalive_permit_without_calls": False,
        }
        last_exc: Exception | None = None
        for idx in range(attempts):
            try:
                return client_cls(uri=uri, grpc_options=grpc_opts)
            except Exception as exc:
                last_exc = exc
                if idx < attempts - 1:
                    time.sleep(delay)
        raise last_exc  # type: ignore[misc]

    def _detect_existing_dim(self) -> int | None:
        if not self._client.has_collection(self.collection_name):
            return None
        self._client.load_collection(self.collection_name)
        self._loaded = True
        desc = self._client.describe_collection(self.collection_name)
        for fld in desc.get("fields", []):
            if fld.get("name") == "embedding":
                params = fld.get("params", {})
                dim = params.get("dim")
                if dim:
                    return int(dim)
        return None

    def _ensure_collection(self, dim: int) -> None:
        from pymilvus import DataType

        with self._lock:
            if self._client.has_collection(self.collection_name):
                if self._dim is None:
                    self._dim = dim
                elif self._dim != dim:
                    raise ValueError(
                        f"Embedding dimension mismatch for Milvus collection '{self.collection_name}': "
                        f"existing dim={self._dim}, new dim={dim}. Recreate collection or match embedding model."
                    )
                return

            schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=160)
            schema.add_field("document_id", DataType.VARCHAR, max_length=128)
            schema.add_field("collection_id", DataType.VARCHAR, max_length=64)
            schema.add_field("document_title", DataType.VARCHAR, max_length=512)
            schema.add_field("source_uri", DataType.VARCHAR, max_length=1024)
            schema.add_field("page_number", DataType.INT64)
            schema.add_field("section_heading", DataType.VARCHAR, max_length=512)
            schema.add_field("content", DataType.VARCHAR, max_length=65535)
            schema.add_field("metadata_json", DataType.VARCHAR, max_length=4096)
            schema.add_field(
                "acl_allow",
                DataType.ARRAY,
                element_type=DataType.VARCHAR,
                max_capacity=128,
                max_length=256,
            )
            schema.add_field(
                "acl_deny",
                DataType.ARRAY,
                element_type=DataType.VARCHAR,
                max_capacity=128,
                max_length=256,
            )
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)

            idx = self._client.prepare_index_params()
            idx.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type="COSINE")
            self._client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=idx,
            )
            self._client.load_collection(self.collection_name)
            self._loaded = True
            self._dim = dim

    def count(self) -> int:
        with self._lock:
            if not self._client.has_collection(self.collection_name):
                return 0
            stats = self._client.get_collection_stats(self.collection_name)
            return int(stats.get("row_count", 0))

    def upsert_document_chunks(
        self,
        *,
        document_id: str,
        collection_id: str,
        document_title: str,
        source_uri: str,
        acl_allow: list[str],
        acl_deny: list[str],
        chunks: list[ChunkInput],
    ) -> None:
        if not chunks:
            return
        dim = len(chunks[0].embedding)
        self._ensure_collection(dim)

        allow_arr = list(dict.fromkeys(acl_allow)) or ["__none__"]
        deny_arr = list(dict.fromkeys(acl_deny)) or ["__none__"]

        rows: list[dict[str, Any]] = []
        for ch in chunks:
            rows.append(
                {
                    "id": ch.id[:160],
                    "document_id": document_id[:128],
                    "collection_id": collection_id[:64],
                    "document_title": document_title[:512],
                    "source_uri": source_uri[:1024],
                    "page_number": int(ch.page_number),
                    "section_heading": (ch.section_heading or "")[:512],
                    "content": ch.content[:65530],
                    "metadata_json": json.dumps(ch.metadata)[:4096],
                    "acl_allow": allow_arr[:128],
                    "acl_deny": deny_arr[:128],
                    "embedding": _normalize_list(ch.embedding),
                }
            )

        with self._lock:
            # Remove prior chunks of this document before inserting updated chunks.
            self._client.delete(
                collection_name=self.collection_name,
                filter=f"document_id == {json.dumps(document_id)}",
            )
            self._client.upsert(collection_name=self.collection_name, data=rows)

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            if not self._client.has_collection(self.collection_name):
                return
            self._client.delete(
                collection_name=self.collection_name,
                filter=f"document_id == {json.dumps(document_id)}",
            )

    def search_vector(
        self,
        query_embedding: list[float],
        principal: Principal,
        top_k: int,
        collection_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0:
            return []
        with self._lock:
            if not self._client.has_collection(self.collection_name):
                return []
            if not self._loaded:
                self._client.load_collection(self.collection_name)
                self._loaded = True
            tokens = principal.acl_tokens()
            tokens_json = json.dumps(tokens)
            expr = (
                f"ARRAY_CONTAINS_ANY(acl_allow, {tokens_json}) "
                f"and not ARRAY_CONTAINS_ANY(acl_deny, {tokens_json})"
            )
            if collection_ids:
                expr += f" and collection_id in {json.dumps(collection_ids)}"

            res = self._client.search(
                collection_name=self.collection_name,
                data=[_normalize_list(query_embedding)],
                anns_field="embedding",
                search_params={"metric_type": "COSINE"},
                limit=top_k,
                filter=expr,
                output_fields=[
                    "id",
                    "document_id",
                    "collection_id",
                    "document_title",
                    "source_uri",
                    "page_number",
                    "section_heading",
                    "content",
                    "metadata_json",
                ],
            )

        hits: list[SearchHit] = []
        batch = res[0] if res else []
        for item in batch:
            ent = item.get("entity", {})
            hits.append(
                SearchHit(
                    chunk_id=ent["id"],
                    document_id=ent["document_id"],
                    collection_id=ent["collection_id"],
                    document_title=ent["document_title"],
                    source_uri=ent["source_uri"],
                    page_number=int(ent["page_number"]),
                    section_heading=ent.get("section_heading", ""),
                    content=ent["content"],
                    metadata=json.loads(ent.get("metadata_json") or "{}"),
                    vector_score=float(item.get("distance", 0.0)),
                )
            )
        return hits

    def close(self) -> None:
        with self._lock:
            self._client.close()
