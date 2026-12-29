from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.security import get_permitted_classifications
from app.db.models import RoleEnum
from app.providers.base import EmbeddingProvider
from app.repositories.retrieval_repo import RetrievedChunk, keyword_search, vector_search


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = settings.rrf_k,
) -> list[RetrievedChunk]:
    """Fuses multiple ranked chunk lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[int, float] = {}
    chunks_by_id: dict[int, RetrievedChunk] = {}

    for results in ranked_lists:
        for rank_idx, chunk in enumerate(results, start=1):
            chunks_by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k + rank_idx))

    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    fused: list[RetrievedChunk] = []
    for cid in sorted_ids:
        c = chunks_by_id[cid]
        c.score = scores[cid]
        fused.append(c)
    return fused


class RetrievalService:
    def __init__(self, embedder: EmbeddingProvider):
        self.embedder = embedder

    async def retrieve(
        self,
        session: AsyncSession,
        query: str,
        role: RoleEnum,
        top_k: int = settings.rerank_top_k,
    ) -> list[RetrievedChunk]:
        permitted = get_permitted_classifications(role)
        if not permitted:
            return []

        query_embedding = (await self.embedder.embed([query]))[0]

        vec_results = await vector_search(
            session, query_embedding, permitted, limit=settings.retrieval_limit_per_arm
        )
        kw_results = await keyword_search(
            session, query, permitted, limit=settings.retrieval_limit_per_arm
        )

        fused = reciprocal_rank_fusion([vec_results, kw_results], k=settings.rrf_k)
        return fused[:top_k]