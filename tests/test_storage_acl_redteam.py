from app.core.schemas import Principal
from app.retrieval.embeddings import MockEmbedder
from app.storage.interfaces import ChunkInput
from app.storage.sqlite_store import SQLiteRAGStore


def test_acl_enforced_inside_vector_and_keyword_search(tmp_path):
    store = SQLiteRAGStore(str(tmp_path / "rag.db"))
    embedder = MockEmbedder()
    try:
        pub_text = "Company vacation policy allows 20 paid days per year."
        fin_text = "Executive bonus pool is 14 percent of net EBITDA for Q4."
        eng_text = "Internal incident runbook: restart kafka broker on port 9092."

        for doc_id, uri, title, text, allow, deny in [
            ("doc-pub", "mem://pub.md", "Handbook", pub_text, ["public"], []),
            ("doc-fin", "mem://fin.md", "Q4 Finance", fin_text, ["group:finance"], []),
            ("doc-eng", "mem://eng.md", "Runbook", eng_text, ["group:eng"], ["user:bob"]),
            ("doc-empty", "mem://none.md", "Unassigned", "Secret unassigned payload zebra123", [], []),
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
                        page_number=1,
                        section_heading="",
                        content=text,
                        content_hash=doc_id,
                        token_count=len(text.split()),
                        embedding=vec,
                    )
                ],
            )

        bob = Principal(user_id="bob", groups=["eng"])
        alice_fin = Principal(user_id="alice", groups=["finance"])
        outsider = Principal(user_id="eve", groups=[])

        # Outsider cannot retrieve finance, denied eng, or empty-ACL docs in EITHER search mode
        for query in [fin_text, eng_text, "zebra123"]:
            kw_hits = store.search_keyword(query, outsider, top_k=10)
            vec_hits = store.search_vector(embedder.embed_query(query), outsider, top_k=10)
            assert all(h.document_id == "doc-pub" for h in kw_hits)
            assert all(h.document_id == "doc-pub" for h in vec_hits)

        # Bob is in group:eng, but explicit acl_deny=["user:bob"] MUST block doc-eng
        bob_kw = store.search_keyword("kafka broker runbook", bob, top_k=10)
        bob_vec = store.search_vector(embedder.embed_query("kafka broker runbook"), bob, top_k=10)
        assert all(h.document_id != "doc-eng" for h in bob_kw)
        assert all(h.document_id != "doc-eng" for h in bob_vec)

        # Alice in group:finance CAN retrieve doc-fin
        alice_kw = store.search_keyword("Executive bonus pool EBITDA", alice_fin, top_k=10)
        alice_vec = store.search_vector(embedder.embed_query("Executive bonus pool EBITDA"), alice_fin, top_k=10)
        assert any(h.document_id == "doc-fin" for h in alice_kw)
        assert any(h.document_id == "doc-fin" for h in alice_vec)

        # Adversarial FTS5 syntax / SQL injection strings must never crash search
        for weird in ['???', '"unclosed', 'AND OR NOT', '"; DROP TABLE chunks;--', 'bonus (Q4): 14%*']:
            hits = store.search_keyword(weird, alice_fin, top_k=5)
            assert isinstance(hits, list)

        # Deleting doc-fin removes it completely from both FTS and vector stores
        assert store.delete_document("doc-fin") is True
        assert store.search_keyword("EBITDA", alice_fin, top_k=10) == []
        assert all(h.document_id != "doc-fin" for h in store.search_vector(embedder.embed_query("EBITDA"), alice_fin, top_k=10))
    finally:
        store.close()
