from contextlib import asynccontextmanager
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.routes import router as v1_router
from app.container import AppContainer, build_container
from app.core.config import Settings, get_settings
from app.core.telemetry import init_telemetry


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    init_telemetry(cfg.app_name, export_console=cfg.otel_export_console)
    init_lock = threading.Lock()

    def ensure_container(app_instance: FastAPI) -> AppContainer:
        container = getattr(app_instance.state, "container", None)
        if container is None:
            with init_lock:
                container = getattr(app_instance.state, "container", None)
                if container is None:
                    container = build_container(cfg)
                    app_instance.state.container = container
        return container

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        container = ensure_container(app_instance)
        if cfg.preload_models:
            preload_emb = getattr(container.embedder, "preload", None)
            preload_rr = getattr(container.reranker, "preload", None)
            if callable(preload_emb):
                preload_emb()
            if callable(preload_rr):
                preload_rr()
        yield
        current = getattr(app_instance.state, "container", None)
        if current is not None:
            current.store.close()
            app_instance.state.container = None

    app = FastAPI(
        title="Production-Ready RAG Platform",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.container = None
    app.state.ensure_container = lambda: ensure_container(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        container = ensure_container(app)
        return {
            "status": "ok",
            "env": cfg.env,
            "vector_backend": container.vector_backend,
        }

    @app.get("/ready")
    def ready() -> dict[str, str]:
        container = ensure_container(app)
        _ = container.store.get_active_config()
        return {"status": "ready", "vector_backend": container.vector_backend}

    app.include_router(v1_router, prefix=cfg.api_prefix)
    return app


app = create_app()
