# Production-Ready RAG System (Phase 1: Local Backend)

Zero-Docker local FastAPI RAG backend aligned with the Project Brief stack:
- **API & Auth**: FastAPI + Pydantic v2 (`/api/v1`), OIDC-ready Bearer JWT + local dev mode, per-user rate limiting, audit logging.
- **Ingestion**: Docling layout/table/OCR parser (PDF, DOCX, PPTX, XLSX, HTML, images, MD/TXT) + LlamaIndex `SentenceSplitter` + SHA-256 delta sync & deletion cleanup.
- **Storage & ACL Hybrid Search**: Milvus Lite (`pymilvus` + `milvus-lite`) vector DB + SQLite FTS5 BM25 behind a swappable `RAGStore` interface, with allow/deny ACL filtering enforced inside both vector and keyword searches.
- **Embeddings & Reranker**: Self-hosted HuggingFace models (`sentence-transformers`) for embeddings and cross-encoder reranking.
- **Custom LLM Router (no LiteLLM)**: Direct Google GenAI SDK (`gemini-3.1-flash-lite`) with automatic fallback to Groq (`qwen/qwen3.8-27b`) and OpenAI-compatible endpoints, cooldown circuit-breaker, and SSE streaming.
- **Guardrails & Tracing**: Microsoft Presidio PII redaction/blocking, prompt-injection blocking & retrieved-chunk sanitization, OpenTelemetry spans, versioned admin config + rollback, and automated eval/red-team gate.

## Quick Start

1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `GROQ_API_KEY` (for `qwen/qwen3.8-27b` fallback):
   ```powershell
   Copy-Item .env.example .env
   ```
   *(Optional)* Download a spaCy NER model if you want person/org NER beyond Presidio's pattern recognizers:
   ```powershell
   .\venv\Scripts\python.exe -m spacy download en_core_web_sm
   ```
2. Run the local API server:
   ```powershell
   .\venv\Scripts\uvicorn.exe app.main:app --reload
   ```
3. Run the Next.js UI (in a second terminal):
   ```powershell
   cd frontend
   Copy-Item .env.local.example .env.local
   npm run dev
   ```
   Open `http://localhost:3000`.
4. Run the test suite and evaluation CI gate:
   ```powershell
   .\venv\Scripts\python.exe -m pytest -v
   .\venv\Scripts\python.exe -m evals.run_eval
   ```
