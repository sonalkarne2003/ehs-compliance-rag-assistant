from dataclasses import dataclass
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ClassificationEnum, Document, DocumentChunk


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    title: str
    classification: ClassificationEnum
    page_start: int
    page_end: int
    text: str
    score: float


async def vector_search(
    session: AsyncSession,
    query_embedding: list[float],
    permitted_classifications: list[ClassificationEnum],
    limit: int = 15,
) -> list[RetrievedChunk]:
    """SQL pre-filtered semantic search using pgvector cosine distance."""
    if not permitted_classifications:
        return []  # Fail closed

    distance = DocumentChunk.embedding.cosine_distance(query_embedding).label("distance")
    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title,
            Document.classification,
            DocumentChunk.page_start,
            DocumentChunk.page_end,
            DocumentChunk.text,
            distance,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.classification.in_(permitted_classifications))
        .order_by(distance.asc())
        .limit(limit)
    )

    rows = (await session.execute(stmt)).all()
    return [
        RetrievedChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            title=r.title,
            classification=r.classification,
            page_start=r.page_start,
            page_end=r.page_end,
            text=r.text,
            score=float(1.0 - r.distance),
        )
        for r in rows
    ]


async def keyword_search(
    session: AsyncSession,
    query_text: str,
    permitted_classifications: list[ClassificationEnum],
    limit: int = 15,
) -> list[RetrievedChunk]:
    """SQL pre-filtered full-text keyword search using Postgres tsvector/ts_rank."""
    if not permitted_classifications:
        return []  # Fail closed

    ts_query = func.plainto_tsquery("english", query_text)
    rank = func.ts_rank(DocumentChunk.search_vector, ts_query).label("rank")

    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title,
            Document.classification,
            DocumentChunk.page_start,
            DocumentChunk.page_end,
            DocumentChunk.text,
            rank,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.classification.in_(permitted_classifications))
        .where(DocumentChunk.search_vector.op("@@")(ts_query))
        .order_by(rank.desc())
        .limit(limit)
    )

    rows = (await session.execute(stmt)).all()
    return [
        RetrievedChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            title=r.title,
            classification=r.classification,
            page_start=r.page_start,
            page_end=r.page_end,
            text=r.text,
            score=float(r.rank),
        )
        for r in rows
    ]