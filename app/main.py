import time
from datetime import datetime
from fastapi import Depends, FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import create_access_token, get_current_user
from app.db.models import QueryAuditLog, RoleEnum
from app.db.session import get_db
from app.providers.factory import get_embedding_provider, get_llm_provider
from app.services.audit import log_query_audit
from app.services.generation import GenerationService
from app.services.retrieval import RetrievalService

app = FastAPI(title="EHS Compliance RAG Assistant", version="1.0.0")

embedder = get_embedding_provider()
llm = get_llm_provider()

retrieval_service = RetrievalService(embedder=embedder)
generation_service = GenerationService(llm=llm)


class TokenRequest(BaseModel):
    user_id: int = Field(..., ge=1)
    role: RoleEnum


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: RoleEnum


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: int | None = None


class CitationOut(BaseModel):
    tag: str
    chunk_id: int
    document_id: int
    title: str
    classification: str
    page_start: int
    page_end: int


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    abstained: bool
    role_used: RoleEnum
    latency_ms: int
    audit_log_id: int


class AuditLogOut(BaseModel):
    id: int
    query_hash: str
    role_at_time: RoleEnum
    retrieved_chunk_ids: list[int]
    latency_ms: int
    user_id: int | None = None
    session_id: int | None = None
    created_at: datetime | None = None


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/auth/token", response_model=TokenResponse)
async def issue_demo_token(payload: TokenRequest):
    """Demo token issuer for local testing/Swagger. In production, verify password/SSO first."""
    token = create_access_token(user_id=payload.user_id, role=payload.role)
    return TokenResponse(access_token=token, role=payload.role)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    current_user: tuple[int, RoleEnum] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    _user_id, role = current_user
    t0 = time.perf_counter()

    chunks = await retrieval_service.retrieve(
        session=db, query=payload.query, role=role
    )
    gen_result = await generation_service.generate_answer(
        query=payload.query, chunks=chunks
    )

    latency_ms = int((time.perf_counter() - t0) * 1000)
    audit = await log_query_audit(
        session=db,
        query=payload.query,
        role=role,
        retrieved_chunk_ids=[c.chunk_id for c in chunks],
        latency_ms=latency_ms,
        user_id=None,     # Switch back to _user_id once users are seeded in DB
        session_id=None,  # Switch back to payload.session_id once chat_sessions are seeded
    )

    return ChatResponse(
        answer=gen_result.answer,
        citations=[
            CitationOut(
                tag=c.tag,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                title=c.title,
                classification=c.classification,
                page_start=c.page_start,
                page_end=c.page_end,
            )
            for c in gen_result.citations
        ],
        abstained=gen_result.abstained,
        role_used=role,
        latency_ms=latency_ms,
        audit_log_id=audit.id,
    )


@app.get("/api/audit-logs", response_model=list[AuditLogOut])
async def get_audit_logs(
    limit: int = Query(default=20, ge=1, le=200),
    role: RoleEnum | None = None,
    current_user: tuple[int, RoleEnum] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    _user_id, caller_role = current_user
    if caller_role != RoleEnum.EHS_MANAGER:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only ehs_manager can access audit logs",
        )

    stmt = select(QueryAuditLog).order_by(QueryAuditLog.id.desc()).limit(limit)
    if role is not None:
        stmt = stmt.where(QueryAuditLog.role_at_time == role)

    rows = (await db.execute(stmt)).scalars().all()
    return [
        AuditLogOut(
            id=r.id,
            query_hash=r.query_hash,
            role_at_time=r.role_at_time,
            retrieved_chunk_ids=r.retrieved_chunk_ids,
            latency_ms=r.latency_ms,
            user_id=r.user_id,
            session_id=r.session_id,
            created_at=getattr(r, "created_at", None),
        )
        for r in rows
    ]