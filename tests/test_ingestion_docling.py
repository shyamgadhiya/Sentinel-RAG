from docx import Document as DocxDocument

from app.core.schemas import Principal
from app.ingestion.parser import DoclingParser, compact_markdown_table
from app.ingestion.service import IngestionService
from app.retrieval.embeddings import MockEmbedder
from app.storage.sqlite_store import SQLiteRAGStore


def test_compact_markdown_table_removes_excess_padding():
    padded = (
        "| Description                                              | Entitlement          |\n"
        "|----------------------------------------------------------|----------------------|\n"
        "| Privilege Leave                                          | 22 Days per annum    |"
    )
    compact = compact_markdown_table(padded)
    assert "   " not in compact
    assert "|---|---|" in compact
    assert "| Privilege Leave | 22 Days per annum |" in compact


def test_docling_parses_html_tables_and_docx(tmp_path):
    parser = DoclingParser()

    html_bytes = b"""
    <html>
      <body>
        <h1>SLA Policy</h1>
        <p>Support hours cover Monday through Friday.</p>
        <table>
          <tr><th>Tier</th><th>Response SLA</th></tr>
          <tr><td>Gold</td><td>15 minutes</td></tr>
        </table>
      </body>
    </html>
    """
    parsed_html = parser.parse_bytes(html_bytes, "sla.html")
    combined_html = "\n".join(s.text for s in parsed_html.segments)
    assert "Monday through Friday" in combined_html
    assert "Gold" in combined_html and "15 minutes" in combined_html
    assert any(s.is_table for s in parsed_html.segments)

    docx_path = tmp_path / "policy.docx"
    doc = DocxDocument()
    doc.add_heading("Onboarding Checklist", level=1)
    doc.add_paragraph("Every engineer receives hardware on day one.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Owner"
    table.cell(1, 0).text = "Laptop"
    table.cell(1, 1).text = "IT Ops"
    doc.save(str(docx_path))

    parsed_docx = parser.parse_file(docx_path)
    combined_docx = "\n".join(s.text for s in parsed_docx.segments)
    assert "hardware on day one" in combined_docx
    assert "Laptop" in combined_docx and "IT Ops" in combined_docx


def test_incremental_sync_skip_update_and_delete(tmp_path):
    store = SQLiteRAGStore(str(tmp_path / "rag.db"))
    embedder = MockEmbedder()
    svc = IngestionService(store=store, embedder=embedder)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    actor = Principal(user_id="km1", roles=["knowledge_manager"])

    try:
        f1 = docs_dir / "guide.md"
        f2 = docs_dir / "faq.txt"
        f1.write_text("# Guide\nDeploy using Blue-Green rollout.", encoding="utf-8")
        f2.write_text("Support email is help@acme.internal.", encoding="utf-8")

        res1 = svc.sync_directory(collection_id="default", directory_path=str(docs_dir), acl_allow=["public"], actor=actor)
        assert (res1.indexed, res1.updated, res1.skipped, res1.deleted) == (2, 0, 0, 0)

        # Second sync without changes skips both
        res2 = svc.sync_directory(collection_id="default", directory_path=str(docs_dir), acl_allow=["public"], actor=actor)
        assert (res2.indexed, res2.updated, res2.skipped, res2.deleted) == (0, 0, 2, 0)

        # Modify f1 and delete f2 -> 1 updated, 1 skipped? Wait: f2 missing so 1 deleted, 1 updated
        f1.write_text("# Guide\nDeploy using Canary rollout.", encoding="utf-8")
        f2.unlink()
        res3 = svc.sync_directory(
            collection_id="default",
            directory_path=str(docs_dir),
            acl_allow=["public"],
            delete_missing=True,
            actor=actor,
        )
        assert (res3.indexed, res3.updated, res3.skipped, res3.deleted) == (0, 1, 0, 1)

        assert store.search_keyword("Canary rollout", actor, top_k=5)
        assert store.search_keyword("help@acme.internal", actor, top_k=5) == []
    finally:
        store.close()
