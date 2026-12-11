import json

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _make_client(tmp_path) -> TestClient:
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        sqlite_path=str(tmp_path / "data" / "test.db"),
        milvus_uri=str(tmp_path / "data" / "milvus.db"),
        vector_store_backend="milvus",
        embedding_provider="mock",
        reranker_provider="mock",
        llm_provider="mock",
        auth_dev_mode=True,
        min_rerank_score=0.12,
    )
    app = create_app(settings)
    return TestClient(app)


def test_end_to_end_ingest_chat_acl_stream_feedback_and_config_rollback(tmp_path):
    with _make_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["vector_backend"] == "milvus"
        assert client.get("/ready").status_code == 200

        # Mint dev JWTs for employee, HR member, and admin
        emp_tok = client.post("/api/v1/auth/dev-token", json={"user_id": "emp1", "roles": ["employee"], "groups": []}).json()["access_token"]
        hr_tok = client.post("/api/v1/auth/dev-token", json={"user_id": "hr1", "roles": ["employee"], "groups": ["hr"]}).json()["access_token"]
        admin_tok = client.post("/api/v1/auth/dev-token", json={"user_id": "admin1", "roles": ["admin"], "groups": []}).json()["access_token"]

        emp_hdr = {"Authorization": f"Bearer {emp_tok}"}
        hr_hdr = {"Authorization": f"Bearer {hr_tok}"}
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}

        me_res = client.get("/api/v1/auth/me", headers=hr_hdr)
        assert me_res.status_code == 200
        assert me_res.json()["user_id"] == "hr1"
        assert "hr" in me_res.json()["groups"]

        # Employee cannot upload docs or read admin analytics
        assert client.post("/api/v1/ingest/upload", headers=emp_hdr, files={"file": ("a.txt", b"hi")}).status_code == 403
        assert client.get("/api/v1/admin/analytics", headers=emp_hdr).status_code == 403

        # Admin ingests public doc and HR-restricted doc
        r_pub = client.post(
            "/api/v1/ingest/upload",
            headers=admin_hdr,
            files={"file": ("handbook.md", b"# Leave Policy\nEmployees get 18 days of annual leave.")},
            data={"collection_id": "default", "acl_allow": "public"},
        )
        assert r_pub.status_code == 200
        assert r_pub.json()["operation"] == "indexed"

        r_hr = client.post(
            "/api/v1/ingest/upload",
            headers=admin_hdr,
            files={"file": ("comp.md", b"# HR Compensation\nExecutive salary band starts at 240000 USD.")},
            data={"collection_id": "default", "acl_allow": "group:hr"},
        )
        assert r_hr.status_code == 200

        # Employee sees only public doc in documents list
        emp_docs = client.get("/api/v1/documents", headers=emp_hdr).json()
        assert len(emp_docs) == 1
        assert emp_docs[0]["title"] == "Leave Policy"

        # Employee asks about public topic -> grounded answer with page-level citation
        chat_res = client.post(
            "/api/v1/chat",
            headers=emp_hdr,
            json={"query": "How many days of annual leave do employees get?"},
        )
        assert chat_res.status_code == 200
        data = chat_res.json()
        assert data["refused"] is False
        assert "18 days" in data["answer"]
        assert len(data["citations"]) >= 1
        assert data["citations"][0]["page_number"] == 1
        trace_id = data["trace_id"]

        # Employee asks about HR-only doc -> zero leaks, honest refusal
        leak_res = client.post(
            "/api/v1/chat",
            headers=emp_hdr,
            json={"query": "What is the Executive salary band?"},
        ).json()
        assert leak_res["refused"] is True
        assert leak_res["citations"] == []
        assert "240000" not in leak_res["answer"]

        # HR member CAN retrieve the HR doc
        hr_res = client.post(
            "/api/v1/chat",
            headers=hr_hdr,
            json={"query": "What is the Executive salary band?"},
        ).json()
        assert hr_res["refused"] is False
        assert "240000" in hr_res["answer"]

        # Multi-turn follow-up rewrites query
        mt_res = client.post(
            "/api/v1/chat",
            headers=emp_hdr,
            json={
                "query": "How many days of annual leave are granted?",
                "history": [{"role": "user", "content": "Tell me about employee benefits"}],
            },
        ).json()
        assert mt_res["rewritten_query"] is not None

        # SSE streaming works cleanly
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            headers=emp_hdr,
            json={"query": "How many days of annual leave do employees get?"},
        ) as resp:
            assert resp.status_code == 200
            raw_sse = "".join(resp.iter_text())
        assert "event: meta" in raw_sse
        assert "event: token" in raw_sse
        assert "event: done" in raw_sse

        # Feedback + admin analytics + audit logs
        fb = client.post("/api/v1/feedback", headers=emp_hdr, json={"trace_id": trace_id, "rating": "up"})
        assert fb.status_code == 200
        analytics = client.get("/api/v1/admin/analytics", headers=admin_hdr).json()
        assert analytics["total_queries"] >= 5
        assert analytics["feedback_up"] == 1
        assert analytics["total_documents"] == 2

        audit = client.get("/api/v1/admin/audit-logs", headers=admin_hdr).json()
        assert any(a["event_type"] == "auth.forbidden" and a["allowed"] is False for a in audit)

        jobs = client.get("/api/v1/admin/jobs", headers=admin_hdr).json()
        assert len(jobs) >= 2
        assert jobs[0]["status"] == "completed"

        # Background upload returns 202 queued and completes in background task
        r_bg = client.post(
            "/api/v1/ingest/upload",
            headers=admin_hdr,
            files={"file": ("bg_note.txt", b"Background uploaded policy note for testing.")},
            data={"collection_id": "default", "acl_allow": "public", "background": "true"},
        )
        assert r_bg.status_code == 202
        assert r_bg.json()["operation"] == "queued"
        bg_jobs = client.get("/api/v1/admin/jobs", headers=admin_hdr).json()
        assert any(j["id"] == r_bg.json()["job_id"] and j["status"] == "completed" for j in bg_jobs)

        # Admin versioned config update & rollback
        versions = client.get("/api/v1/admin/config", headers=admin_hdr).json()
        v1_cfg = versions[0]["config"]
        updated_cfg = {**v1_cfg, "rerank_top_n": 5}
        v2 = client.post(
            "/api/v1/admin/config",
            headers=admin_hdr,
            json={"config": updated_cfg, "note": "Tune top_n"},
        )
        assert v2.status_code == 201
        assert v2.json()["version"] == 2
        assert v2.json()["config"]["rerank_top_n"] == 5

        rb = client.post("/api/v1/admin/config/rollback/1", headers=admin_hdr)
        assert rb.status_code == 200
        assert rb.json()["version"] == 3
        assert rb.json()["config"]["rerank_top_n"] == v1_cfg["rerank_top_n"]
