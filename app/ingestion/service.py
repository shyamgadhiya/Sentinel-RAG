import hashlib
from pathlib import Path
import uuid

from app.core.schemas import DocumentOut, Principal, SyncResult
from app.core.telemetry import traced_span
from app.ingestion.chunker import LlamaIndexChunker
from app.ingestion.parser import DoclingParser, DocumentParser, SUPPORTED_EXTENSIONS
from app.retrieval.embeddings import Embedder
from app.storage.interfaces import ChunkInput, RAGStore


class IngestionService:
    """Handles parsing, chunking, embedding, ACL binding, incremental sync, and deletions."""

    def __init__(
        self,
        store: RAGStore,
        embedder: Embedder,
        parser: DocumentParser | None = None,
        chunker: LlamaIndexChunker | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.parser = parser or DoclingParser()
        self.chunker = chunker or LlamaIndexChunker()

    @staticmethod
    def _compute_signature(raw_bytes: bytes, acl_allow: list[str], acl_deny: list[str]) -> str:
        payload = hashlib.sha256(raw_bytes).hexdigest()
        acl_sig = "|".join(sorted(set(acl_allow))) + "::" + "|".join(sorted(set(acl_deny)))
        return hashlib.sha256(f"{payload}::{acl_sig}".encode("utf-8")).hexdigest()

    def ingest_bytes(
        self,
        *,
        content: bytes,
        filename: str,
        collection_id: str,
        source_uri: str,
        acl_allow: list[str],
        acl_deny: list[str] | None = None,
        title_override: str | None = None,
        actor: Principal | None = None,
    ) -> tuple[DocumentOut, str]:
        """Ingest or delta-update a document; returns (DocumentOut, 'indexed'|'updated'|'skipped')."""
        acl_deny = acl_deny or []
        if not self.store.get_collection(collection_id):
            raise ValueError(f"Collection '{collection_id}' does not exist")

        sig = self._compute_signature(content, acl_allow, acl_deny)
        existing = self.store.get_document_by_source(collection_id, source_uri)
        if existing and existing.content_hash == sig:
            return existing, "skipped"

        cfg = self.store.get_active_config().config
        with traced_span("ingest.document", {"collection_id": collection_id, "source_uri": source_uri}):
            parsed = self.parser.parse_bytes(content, filename)
            drafts = self.chunker.chunk_document(
                parsed,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
            if not drafts:
                raise ValueError(f"No extractable text found in '{filename}'")

            embeddings = self.embedder.embed_documents([d.content for d in drafts])
            doc_id = existing.id if existing else str(uuid.uuid4())
            chunk_inputs = [
                ChunkInput(
                    id=f"{doc_id}::c{d.chunk_index}",
                    chunk_index=d.chunk_index,
                    page_number=d.page_number,
                    section_heading=d.section_heading,
                    content=d.content,
                    content_hash=d.content_hash,
                    token_count=d.token_count,
                    embedding=vec,
                    metadata=d.metadata,
                )
                for d, vec in zip(drafts, embeddings, strict=True)
            ]
            doc_out = self.store.upsert_document_with_chunks(
                doc_id=doc_id,
                collection_id=collection_id,
                source_uri=source_uri,
                title=title_override or parsed.title,
                file_ext=parsed.file_ext,
                content_hash=sig,
                acl_allow=acl_allow,
                acl_deny=acl_deny,
                metadata=parsed.metadata,
                chunks=chunk_inputs,
            )
            status = "updated" if existing else "indexed"
            if actor:
                self.store.record_audit_log(
                    event_type=f"document.{status}",
                    user_id=actor.user_id,
                    principals=actor.acl_tokens(),
                    resource_type="document",
                    resource_id=doc_out.id,
                    details={"source_uri": source_uri, "collection_id": collection_id, "chunks": len(chunk_inputs)},
                    allowed=True,
                )
            return doc_out, status

    def sync_directory(
        self,
        *,
        collection_id: str,
        directory_path: str,
        acl_allow: list[str],
        acl_deny: list[str] | None = None,
        delete_missing: bool = True,
        actor: Principal | None = None,
    ) -> SyncResult:
        """Incremental delta sync of a local folder connector (with deletion propagation)."""
        root = Path(directory_path).resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"Directory does not exist: {directory_path}")

        job_id = self.store.create_job(collection_id=collection_id, source_uri=str(root))
        res = SyncResult(job_id=job_id, collection_id=collection_id)
        seen_uris: set[str] = set()
        total_chunks = 0

        try:
            for file_path in sorted(root.rglob("*")):
                if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                rel_uri = f"file://{file_path.as_posix()}"
                seen_uris.add(rel_uri)
                try:
                    doc_out, op = self.ingest_bytes(
                        content=file_path.read_bytes(),
                        filename=file_path.name,
                        collection_id=collection_id,
                        source_uri=rel_uri,
                        acl_allow=acl_allow,
                        acl_deny=acl_deny,
                        actor=actor,
                    )
                    if op == "indexed":
                        res.indexed += 1
                        total_chunks += doc_out.chunk_count
                    elif op == "updated":
                        res.updated += 1
                        total_chunks += doc_out.chunk_count
                    else:
                        res.skipped += 1
                except Exception as exc:
                    res.failed += 1
                    res.errors.append(f"{file_path.name}: {exc}")

            if delete_missing:
                prefix = f"file://{root.as_posix()}"
                admin_view = actor or Principal(user_id="system", roles=["admin"])
                for doc in self.store.list_documents(Principal(user_id="system", roles=["admin"]), collection_id=collection_id):
                    if doc.source_uri.startswith(prefix) and doc.source_uri not in seen_uris:
                        if self.store.delete_document(doc.id):
                            res.deleted += 1
                            if actor:
                                self.store.record_audit_log(
                                    event_type="document.deleted_by_sync",
                                    user_id=admin_view.user_id,
                                    principals=admin_view.acl_tokens(),
                                    resource_type="document",
                                    resource_id=doc.id,
                                    details={"source_uri": doc.source_uri},
                                    allowed=True,
                                )

            status = "completed_with_errors" if res.failed else "completed"
            self.store.finish_job(
                job_id,
                status=status,
                documents_processed=res.indexed + res.updated + res.skipped,
                chunks_created=total_chunks,
                error="; ".join(res.errors) if res.errors else None,
            )
        except Exception as exc:
            self.store.finish_job(job_id, status="failed", documents_processed=0, chunks_created=0, error=str(exc))
            raise

        return res

    def delete_document(self, document_id: str, actor: Principal) -> bool:
        deleted = self.store.delete_document(document_id)
        self.store.record_audit_log(
            event_type="document.delete",
            user_id=actor.user_id,
            principals=actor.acl_tokens(),
            resource_type="document",
            resource_id=document_id,
            details={"deleted": deleted},
            allowed=True,
        )
        return deleted
