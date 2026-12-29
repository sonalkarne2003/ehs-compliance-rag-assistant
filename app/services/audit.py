import hashlib
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import QueryAuditLog, RoleEnum


def hash_query(query: str) -> str:
    return hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()


async def log_query_audit(
    session: AsyncSession,
    query: str,
    role: RoleEnum,
    retrieved_chunk_ids: list[int],
    latency_ms: int,
    user_id: int | None = None,
    session_id: int | None = None,
) -> QueryAuditLog:
    entry = QueryAuditLog(
        user_id=user_id,
        session_id=session_id,
        query_hash=hash_query(query),
        retrieved_chunk_ids=retrieved_chunk_ids,
        role_at_time=role,
        latency_ms=latency_ms,
    )
    session.add(entry)
    await session.commit()
    await session.refresh(entry)
    return entry