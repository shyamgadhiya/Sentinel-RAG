import json
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.container import AppContainer, build_llm_router
from app.core.schemas import (
    AnalyticsOut,
    AuditLogOut,
    ChatRequest,
    ChatResponse,
    CollectionCreate,
    CollectionOut,
    ConfigVersionCreate,
    ConfigVersionOut,
    DocumentOut,
    FeedbackOut,
    FeedbackRequest,
    IngestionJobOut,
    Principal,
    SyncDirectoryRequest,
    SyncResult,
)


router = APIRouter()


def get_container(request: Request) -> AppContainer:
    return request.app.state.ensure_container()


def get_principal(
    request: Request,
    container: Annotated[AppContainer, Depends(get_container)],
) -> Principal:
    principal = container.auth.authenticate_request(request)
    container.rate_limiter.check(principal.user_id)
    return principal


def require_knowledge_manager(
    principal: Annotated[Principal, Depends(get_principal)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> Principal:
    if not principal.is_knowledge_manager():
        container.store.record_audit_log(
            event_type="auth.forbidden",
            user_id=principal.user_id,
            principals=principal.acl_tokens(),
            resource_type="admin_ingest",
            resource_id="*",
            details={"required": "knowledge_manager|admin"},
            allowed=False,
        )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Knowledge manager or admin role required")
    return principal


def require_admin(
    principal: Annotated[Principal, Depends(get_principal)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> Principal:
    if not principal.is_admin():
        container.store.record_audit_log(
            event_type="auth.forbidden",
            user_id=principal.user_id,
            principals=principal.acl_tokens(),
            resource_type="admin",
            resource_id="*",
            details={"required": "admin"},
            allowed=False,
        )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required")
    return principal


class DevTokenRequest(BaseModel):
    user_id: str = Field(min_length=1)
    email: str | None = None
    roles: list[str] = Field(default_factory=lambda: ["employee"])
    groups: list[str] = Field(default_factory=list)


@router.post("/auth/dev-token")
def create_dev_token(
    body: DevTokenRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> dict[str, str]:
    token = container.auth.mint_dev_token(
        user_id=body.user_id,
        email=body.email,
        roles=body.roles,
        groups=body.groups,
    )
    return {"access_token": token, "token_type": "bearer"}


@router.get("/auth/me", response_model=Principal)
def get_me(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
    return principal


def _sse_generator(container: AppContainer, body: ChatRequest, principal: Principal):
    for event_name, payload in container.rag.stream_answer(body, principal):
        yield f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    principal: Annotated[Principal, Depends(get_principal)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    if body.stream:
        return StreamingResponse(
            _sse_generator(container, body, principal),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return container.rag.answer(body, principal)


@router.post("/chat/stream")
def chat_stream(
    body: ChatRequest,
    principal: Annotated[Principal, Depends(get_principal)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    return StreamingResponse(
        _sse_generator(container, body, principal),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/feedback", response_model=FeedbackOut)
def submit_feedback(
    body: FeedbackRequest,
    principal: Annotated[Principal, Depends(get_principal)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    return container.store.add_feedback(
        trace_id=body.trace_id,
        conversation_id=body.conversation_id,
        user_id=principal.user_id,
        rating=body.rating,
        comment=body.comment,
    )


def _run_upload_job(
    *,
    container: AppContainer,
    job_id: str,
    raw: bytes,
    filename: str,
    collection_id: str,
    uri: str,
    allow_list: list[str],
    deny_list: list[str],
    title_override: str | None,
    principal: Principal,
) -> tuple[DocumentOut, str]:
    try:
        doc_out, op = container.ingestion.ingest_bytes(
            content=raw,
            filename=filename,
            collection_id=collection_id,
            source_uri=uri,
            acl_allow=allow_list,
            acl_deny=deny_list,
            title_override=title_override,
            actor=principal,
        )
        container.store.finish_job(
            job_id,
            status="completed",
            documents_processed=1,
            chunks_created=doc_out.chunk_count,
        )
        return doc_out, op
    except Exception as exc:
        container.store.finish_job(
            job_id,
            status="failed",
            documents_processed=0,
            chunks_created=0,
            error=str(exc),
        )
        raise


@router.post("/ingest/upload")
def ingest_upload(
    background_tasks: BackgroundTasks,
    response: Response,
    principal: Annotated[Principal, Depends(require_knowledge_manager)],
    container: Annotated[AppContainer, Depends(get_container)],
    file: UploadFile = File(...),
    collection_id: str = Form("default"),
    acl_allow: str = Form("public"),
    acl_deny: str = Form(""),
    source_uri: str = Form(""),
    title: str = Form(""),
    background: bool = Form(False),
):
    raw = file.file.read()
    filename = file.filename or "upload.txt"
    allow_list = [p.strip() for p in acl_allow.split(",") if p.strip()] or ["public"]
    deny_list = [p.strip() for p in acl_deny.split(",") if p.strip()]
    uri = source_uri.strip() or f"upload://{collection_id}/{filename}"
    title_override = title.strip() or None
    job_id = container.store.create_job(collection_id=collection_id, source_uri=uri)

    if background:
        background_tasks.add_task(
            _run_upload_job,
            container=container,
            job_id=job_id,
            raw=raw,
            filename=filename,
            collection_id=collection_id,
            uri=uri,
            allow_list=allow_list,
            deny_list=deny_list,
            title_override=title_override,
            principal=principal,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return {"operation": "queued", "job_id": job_id, "document": None}

    try:
        doc_out, op = _run_upload_job(
            container=container,
            job_id=job_id,
            raw=raw,
            filename=filename,
            collection_id=collection_id,
            uri=uri,
            allow_list=allow_list,
            deny_list=deny_list,
            title_override=title_override,
            principal=principal,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"operation": op, "job_id": job_id, "document": doc_out}


@router.post("/ingest/sync", response_model=SyncResult)
def ingest_sync_directory(
    body: SyncDirectoryRequest,
    principal: Annotated[Principal, Depends(require_knowledge_manager)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    try:
        return container.ingestion.sync_directory(
            collection_id=body.collection_id,
            directory_path=body.directory_path,
            acl_allow=body.acl_allow,
            acl_deny=body.acl_deny,
            delete_missing=body.delete_missing,
            actor=principal,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(
    principal: Annotated[Principal, Depends(get_principal)],
    container: Annotated[AppContainer, Depends(get_container)],
    collection_id: str | None = None,
):
    return container.store.list_documents(principal, collection_id=collection_id)


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    principal: Annotated[Principal, Depends(require_knowledge_manager)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    deleted = container.ingestion.delete_document(document_id, actor=principal)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return {"deleted": True, "document_id": document_id}


@router.get("/admin/collections", response_model=list[CollectionOut])
def list_collections(
    _principal: Annotated[Principal, Depends(get_principal)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    return container.store.list_collections()


@router.post("/admin/collections", response_model=CollectionOut, status_code=status.HTTP_201_CREATED)
def create_collection(
    body: CollectionCreate,
    principal: Annotated[Principal, Depends(require_knowledge_manager)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    if container.store.get_collection(body.id):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Collection already exists")
    col = container.store.create_collection(body)
    container.store.record_audit_log(
        event_type="collection.created",
        user_id=principal.user_id,
        principals=principal.acl_tokens(),
        resource_type="collection",
        resource_id=col.id,
        details={"name": col.name},
        allowed=True,
    )
    return col


@router.get("/admin/jobs", response_model=list[IngestionJobOut])
def list_jobs(
    _principal: Annotated[Principal, Depends(require_knowledge_manager)],
    container: Annotated[AppContainer, Depends(get_container)],
    limit: int = 50,
):
    return container.store.list_jobs(limit=limit)


@router.get("/admin/analytics", response_model=AnalyticsOut)
def get_analytics(
    _principal: Annotated[Principal, Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    return container.store.get_analytics()


@router.get("/admin/audit-logs", response_model=list[AuditLogOut])
def list_audit_logs(
    _principal: Annotated[Principal, Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
    limit: int = 100,
):
    return container.store.list_audit_logs(limit=limit)


@router.get("/admin/config", response_model=list[ConfigVersionOut])
def list_config_versions(
    _principal: Annotated[Principal, Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    return container.store.list_config_versions()


@router.post("/admin/config", response_model=ConfigVersionOut, status_code=status.HTTP_201_CREATED)
def save_config_version(
    body: ConfigVersionCreate,
    principal: Annotated[Principal, Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    ver = container.store.save_config_version(body.config, note=body.note, created_by=principal.user_id)
    new_router = build_llm_router(container.settings, ver.config)
    container.llm_router = new_router
    container.rag.llm_router = new_router
    container.store.record_audit_log(
        event_type="config.updated",
        user_id=principal.user_id,
        principals=principal.acl_tokens(),
        resource_type="config",
        resource_id=f"v{ver.version}",
        details={"note": body.note},
        allowed=True,
    )
    return ver


@router.post("/admin/config/rollback/{version}", response_model=ConfigVersionOut)
def rollback_config(
    version: int,
    principal: Annotated[Principal, Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
):
    ver = container.store.rollback_config(version, created_by=principal.user_id)
    if not ver:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Config version {version} not found")
    new_router = build_llm_router(container.settings, ver.config)
    container.llm_router = new_router
    container.rag.llm_router = new_router
    container.store.record_audit_log(
        event_type="config.rollback",
        user_id=principal.user_id,
        principals=principal.acl_tokens(),
        resource_type="config",
        resource_id=f"v{ver.version}",
        details={"rolled_back_to": version},
        allowed=True,
    )
    return ver
