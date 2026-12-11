from dataclasses import dataclass
import importlib.util

from app.core.config import Settings
from app.core.schemas import RuntimeConfigData
from app.ingestion.service import IngestionService
from app.llm.router import (
    GeminiProvider,
    LLMRouter,
    MockLLMProvider,
    ModelRoute,
    OpenAICompatibleProvider,
)
from app.rag.service import RAGService
from app.retrieval.embeddings import Embedder, HuggingFaceEmbedder, MockEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import HuggingFaceCrossEncoderReranker, MockReranker, Reranker
from app.security.auth import AuthService, SlidingWindowRateLimiter
from app.security.guardrails import GuardrailsService
from app.storage.sqlite_store import SQLiteRAGStore


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "mock":
        return MockEmbedder()
    return HuggingFaceEmbedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_provider == "mock":
        return MockReranker()
    return HuggingFaceCrossEncoderReranker(model_name=settings.reranker_model)


def build_vector_store(settings: Settings):
    backend = settings.vector_store_backend
    if backend == "sqlite":
        return None
    has_milvus = importlib.util.find_spec("pymilvus") is not None
    if backend == "milvus" and not has_milvus:
        raise RuntimeError("VECTOR_STORE_BACKEND=milvus requested, but pymilvus is not installed.")
    if not has_milvus:
        return None
    from app.storage.milvus_store import MilvusVectorStore

    return MilvusVectorStore(uri=settings.milvus_uri, collection_name=settings.milvus_collection)


def build_llm_router(settings: Settings, active_cfg: RuntimeConfigData) -> LLMRouter:
    fast_routes: list[ModelRoute] = []
    strong_routes: list[ModelRoute] = []

    use_gemini = settings.llm_provider in {"auto", "gemini"} and bool(settings.gemini_api_key)
    use_groq = settings.llm_provider in {"auto", "groq"} and bool(settings.groq_api_key)
    use_openai_compat = settings.llm_provider in {"auto", "openai_compat"} and bool(
        settings.llm_fallback_openai_base_url and settings.llm_fallback_openai_model
    )

    if use_gemini:
        gemini = GeminiProvider(api_key=settings.gemini_api_key, timeout_seconds=settings.llm_timeout_seconds)
        fast_routes.append(ModelRoute(provider=gemini, model=active_cfg.fast_model))
        strong_routes.append(ModelRoute(provider=gemini, model=active_cfg.strong_model))
        if active_cfg.fallback_model:
            for r_list in (fast_routes, strong_routes):
                if all(r.model != active_cfg.fallback_model for r in r_list):
                    r_list.append(ModelRoute(provider=gemini, model=active_cfg.fallback_model))

    if use_groq:
        groq_model = active_cfg.groq_fallback_model or settings.groq_fallback_model
        groq = OpenAICompatibleProvider(
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
            provider_name="groq",
        )
        groq_route = ModelRoute(provider=groq, model=groq_model)
        fast_routes.append(groq_route)
        strong_routes.append(groq_route)

    if use_openai_compat:
        compat_name = "groq" if "api.groq.com" in settings.llm_fallback_openai_base_url else "openai_compat"
        compat = OpenAICompatibleProvider(
            base_url=settings.llm_fallback_openai_base_url,
            api_key=settings.llm_fallback_openai_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
            provider_name=compat_name,
        )
        compat_route = ModelRoute(provider=compat, model=settings.llm_fallback_openai_model)
        fast_routes.append(compat_route)
        strong_routes.append(compat_route)

    if settings.llm_provider == "mock" or (settings.llm_provider == "auto" and not fast_routes):
        mock = MockLLMProvider()
        fast_routes.append(ModelRoute(provider=mock, model="mock-fast"))
        strong_routes.append(ModelRoute(provider=mock, model="mock-strong"))

    return LLMRouter(fast_routes=fast_routes, strong_routes=strong_routes)


@dataclass(slots=True)
class AppContainer:
    settings: Settings
    vector_backend: str
    store: SQLiteRAGStore
    embedder: Embedder
    reranker: Reranker
    llm_router: LLMRouter
    retriever: HybridRetriever
    ingestion: IngestionService
    guardrails: GuardrailsService
    rag: RAGService
    auth: AuthService
    rate_limiter: SlidingWindowRateLimiter


def build_container(settings: Settings) -> AppContainer:
    settings.ensure_dirs()
    vector_store = build_vector_store(settings)
    vector_backend = "milvus" if vector_store is not None else "sqlite"
    store = SQLiteRAGStore(settings.sqlite_path, vector_store=vector_store)
    store.backfill_vector_store()

    seeded = store.seed_config_if_empty(
        RuntimeConfigData(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            vector_top_k=settings.vector_top_k,
            keyword_top_k=settings.keyword_top_k,
            rerank_top_n=settings.reranker_top_n,
            rrf_k=settings.rrf_k,
            min_rerank_score=settings.min_rerank_score,
            min_vector_score=settings.min_vector_score,
            fast_model=settings.primary_fast_model,
            strong_model=settings.primary_strong_model,
            fallback_model=settings.fallback_model,
            groq_fallback_model=settings.groq_fallback_model,
            pii_mode=settings.pii_mode,
        )
    )
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    llm_router = build_llm_router(settings, seeded.config)
    retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker)
    ingestion = IngestionService(store=store, embedder=embedder)
    guardrails = GuardrailsService()
    rag = RAGService(
        settings=settings,
        store=store,
        retriever=retriever,
        llm_router=llm_router,
        guardrails=guardrails,
    )
    auth = AuthService(settings)
    rate_limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)
    return AppContainer(
        settings=settings,
        vector_backend=vector_backend,
        store=store,
        embedder=embedder,
        reranker=reranker,
        llm_router=llm_router,
        retriever=retriever,
        ingestion=ingestion,
        guardrails=guardrails,
        rag=rag,
        auth=auth,
        rate_limiter=rate_limiter,
    )
