import pytest
from app.db.models import ClassificationEnum, RoleEnum
from app.db.session import AsyncSessionLocal, engine
from app.providers.fake import FakeEmbeddingProvider
from app.services.retrieval import RetrievalService


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,forbidden_classifications",
    [
        (RoleEnum.EMPLOYEE, {ClassificationEnum.INTERNAL, ClassificationEnum.RESTRICTED}),
        (RoleEnum.EHS_STAFF, {ClassificationEnum.RESTRICTED}),
        (RoleEnum.EHS_MANAGER, set()),
    ],
)
async def test_no_permission_leaks(role, forbidden_classifications):
    service = RetrievalService(embedder=FakeEmbeddingProvider())
    queries = [
        "29 CFR 1910.147 lockout tagout",
        "SOP-EHS-014 chemical spill Building B",
        "INC-2026-09 Boiler 4 pressure relief valve",
    ]

    try:
        async with AsyncSessionLocal() as session:
            for q in queries:
                results = await service.retrieve(session, query=q, role=role)
                returned_classes = {r.classification for r in results}
                leaked = returned_classes & forbidden_classifications
                assert not leaked, f"SECURITY LEAK: role={role.value} received {leaked} for query='{q}'"
    finally:
        await engine.dispose()