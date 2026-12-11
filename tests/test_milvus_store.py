from app.core.schemas import Principal
from app.retrieval.embeddings import MockEmbedder
from app.storage.interfaces import ChunkInput
from app.storage.milvus_store import MilvusVectorStore
from app.storage.sqlite_store import SQLiteRAGStore


def test_milvus_vector_store_acl_delete_and_backfill(tmp_path):
    embedder = MockEmbedder()
    milvus = MilvusVectorStore(uri=str(tmp_path / "milvus.db"), collection_name="test_chunks")
    store = SQLiteRAGStore(str(tmp_path / "rag.db"), vector_store=milvus)
    try:
        pub_text = "Privilege leave entitlement is 22 days per year."
        hr_text = "Executive compensation bonus target is 35 percent."
        eng_text = "Kafka cluster runs on internal subnet 10.0.4.0/24."

        for doc_id, uri, title, text, allow, deny in [
            ("doc-pub", "mem://pub.md", "Leave Policy", pub_text, ["public"], []),
            ("doc-hr", "mem://hr.md", "HR Comp", hr_text, ["group:hr"], []),
            ("doc-eng", "mem://eng.md", "Infra", eng_text, ["group:eng"], ["user:bob"]),
        ]:
            vec = embedder.embed_documents([text])[0]
            store.upsert_document_with_chunks(
                doc_id=doc_id,
                collection_id="default",
                source_uri=uri,
                title=title,
                file_ext=".md",
                content_hash=doc_id,
                acl_allow=allow,
                acl_deny=deny,
                metadata={},
                chunks=[
                    ChunkInput(
                        id=f"{doc_id}::c0",
                        chunk_index=0,
                        page_number=2,
                        section_heading="Policy",
                        content=text,
                        content_hash=doc_id,
                        token_count=len(text.split()),
                        embedding=vec,
                    )
                ],
            )

        assert milvus.count() == 3

        bob = Principal(user_id="bob", groups=["eng"])
        alice_hr = Principal(user_id="alice", groups=["hr"])

        # Bob has group:eng, but user:bob deny MUST exclude doc-eng inside Milvus search
        bob_hits = store.search_vector(embedder.embed_query(eng_text), bob, top_k=5)
        assert all(h.document_id != "doc-eng" for h in bob_hits)
        assert all(h.document_id != "doc-hr" for h in bob_hits)

        # Alice in group:hr CAN retrieve doc-hr from Milvus
        hr_hits = store.search_vector(embedder.embed_query(hr_text), alice_hr, top_k=5)
        assert any(h.document_id == "doc-hr" and h.page_number == 2 for h in hr_hits)

        # Delete removes from both SQLite and Milvus
        assert store.delete_document("doc-hr") is True
        hr_after = store.search_vector(embedder.embed_query(hr_text), alice_hr, top_k=5)
        assert all(h.document_id != "doc-hr" for h in hr_after)
    finally:
        store.close()


def test_backfill_migrates_existing_sqlite_chunks_to_milvus(tmp_path):
    embedder = MockEmbedder()
    db_path = str(tmp_path / "rag.db")

    # Seed pure SQLite first (simulating existing pre-Milvus DB)
    sqlite_only = SQLiteRAGStore(db_path)
    text = "Casual leave entitlement is 12 days per annum."
    sqlite_only.upsert_document_with_chunks(
        doc_id="doc-1",
        collection_id="default",
        source_uri="mem://leave.md",
        title="Leave",
        file_ext=".md",
        content_hash="h1",
        acl_allow=["public"],
        acl_deny=[],
        metadata={},
        chunks=[
            ChunkInput(
                id="doc-1::c0",
                chunk_index=0,
                page_number=1,
                section_heading="",
                content=text,
                content_hash="ch1",
                token_count=8,
                embedding=embedder.embed_documents([text])[0],
            )
        ],
    )
    sqlite_only.close()

    # Attach fresh Milvus and backfill
    milvus = MilvusVectorStore(uri=str(tmp_path / "milvus.db"), collection_name="backfill_chunks")
    migrated_store = SQLiteRAGStore(db_path, vector_store=milvus)
    try:
        migrated = migrated_store.backfill_vector_store()
        assert migrated == 1
        assert milvus.count() == 1
        hits = migrated_store.search_vector(
            embedder.embed_query("casual leave days"),
            Principal(user_id="emp1"),
            top_k=5,
        )
        assert len(hits) == 1
        assert hits[0].document_id == "doc-1"
    finally:
        migrated_store.close()

    # Re-open existing Milvus collection after restart and search immediately
    reopened = SQLiteRAGStore(
        db_path,
        vector_store=MilvusVectorStore(uri=str(tmp_path / "milvus.db"), collection_name="backfill_chunks"),
    )
    try:
        reopened_hits = reopened.search_vector(
            embedder.embed_query("casual leave days"),
            Principal(user_id="emp1"),
            top_k=5,
        )
        assert len(reopened_hits) == 1
        assert reopened_hits[0].document_id == "doc-1"
    finally:
        reopened.close()


def test_milvus_import_tolerates_local_milvus_uri_in_dotenv(tmp_path):
    import subprocess
    import sys

    (tmp_path / ".env").write_text("MILVUS_URI=./data/milvus.db\n", encoding="utf-8")
    code = (
        "import os; "
        "from app.core.config import Settings; "
        "from app.storage.milvus_store import MilvusVectorStore; "
        "s = Settings(); "
        "assert s.milvus_uri == './data/milvus.db', s.milvus_uri; "
        "m = MilvusVectorStore(uri=s.milvus_uri, collection_name='env_test'); "
        "m.close(); "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env={**__import__("os").environ, "PYTHONPATH": str(__import__("pathlib").Path.cwd())},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "OK" in proc.stdout
