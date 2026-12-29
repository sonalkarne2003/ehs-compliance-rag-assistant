import asyncio
import os

from app.db.models import RoleEnum
from app.db.session import AsyncSessionLocal, engine
from app.providers.factory import get_embedding_provider, get_llm_provider
from app.services.generation import GenerationService
from app.services.retrieval import RetrievalService


async def main():
    mode = os.getenv("PROVIDER_MODE", "gemini")
    print(f"Testing end-to-end RAG with PROVIDER_MODE={mode}")

    embedder = get_embedding_provider()
    llm = get_llm_provider()
    retrieval = RetrievalService(embedder=embedder)
    generation = GenerationService(llm=llm)

    try:
        async with AsyncSessionLocal() as session:
            chunks = await retrieval.retrieve(
                session=session,
                query="What PPE is needed for a small chemical spill under 5 liters?",
                role=RoleEnum.EHS_STAFF,
            )
            result = await generation.generate_answer(
                query="What PPE is needed for a small chemical spill under 5 liters?",
                chunks=chunks,
            )
            print("\nAnswer:\n", result.answer)
            print("\nCitations:", [c.title for c in result.citations])
            print("Abstained:", result.abstained)
            print("Invalid citations:", result.invalid_citations)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())