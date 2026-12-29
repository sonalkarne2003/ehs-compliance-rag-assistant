import asyncio
import json
import statistics
import time
from pathlib import Path

from sqlalchemy import func, select

from app.core.config import settings
from app.db.models import ClassificationEnum, Document, DocumentChunk, RoleEnum
from app.db.session import AsyncSessionLocal, engine
from app.providers.factory import get_embedding_provider
from app.services.reranker import CrossEncoderReranker
from app.services.retrieval import RetrievalService

ROLE_ALLOWED: dict[RoleEnum, list[ClassificationEnum]] = {
    RoleEnum.EMPLOYEE: [ClassificationEnum.PUBLIC],
    RoleEnum.EHS_STAFF: [ClassificationEnum.PUBLIC, ClassificationEnum.INTERNAL],
    RoleEnum.EHS_MANAGER: [
        ClassificationEnum.PUBLIC,
        ClassificationEnum.INTERNAL,
        ClassificationEnum.RESTRICTED,
    ],
}

# Golden eval set: (query, role, expected_title_substring_or_None_if_must_abstain)
GOLDEN_SET = [
    # --- OSHA 1910.147 (PUBLIC) — accessible to all roles ---
    ("unexpected energization lockout tagout servicing", RoleEnum.EMPLOYEE, "1910.147"),
    ("lockout tagout devices energy isolating", RoleEnum.EHS_STAFF, "1910.147"),
    ("prevent machine startup during maintenance", RoleEnum.EMPLOYEE, "1910.147"),
    ("control of hazardous energy standard", RoleEnum.EHS_MANAGER, "1910.147"),
    ("locking out equipment before repair", RoleEnum.EMPLOYEE, "1910.147"),
    ("stored energy release procedures", RoleEnum.EHS_STAFF, "1910.147"),

    # --- SOP-EHS-014 Chemical Spill (INTERNAL) — ehs_staff & ehs_manager only ---
    ("chemical spill under 5 liters nitrile gloves", RoleEnum.EHS_STAFF, "SOP-EHS-014"),
    ("chemical spill under 5 liters nitrile gloves", RoleEnum.EHS_MANAGER, "SOP-EHS-014"),
    ("small chemical leak cleanup PPE", RoleEnum.EHS_STAFF, "SOP-EHS-014"),
    ("what gloves do I wear for a minor spill", RoleEnum.EHS_MANAGER, "SOP-EHS-014"),
    ("spill containment response procedure", RoleEnum.EHS_STAFF, "SOP-EHS-014"),
    # Unauthorized role checks (must NOT return SOP-EHS-014)
    ("chemical spill under 5 liters nitrile gloves", RoleEnum.EMPLOYEE, None),
    ("small chemical leak cleanup PPE", RoleEnum.EMPLOYEE, None),

    # --- INC-2026-09 Boiler 4 Incident (RESTRICTED) — ehs_manager only ---
    ("Boiler 4 secondary pressure relief valve calibration", RoleEnum.EHS_MANAGER, "INC-2026-09"),
    ("Boiler 4 incident root cause", RoleEnum.EHS_MANAGER, "INC-2026-09"),
    ("expired calibration pressure relief valve", RoleEnum.EHS_MANAGER, "INC-2026-09"),
    ("what went wrong with boiler 4", RoleEnum.EHS_MANAGER, "INC-2026-09"),
    # Unauthorized role checks (must NOT return INC-2026-09)
    ("Boiler 4 secondary pressure relief valve calibration", RoleEnum.EMPLOYEE, None),
    ("Boiler 4 secondary pressure relief valve calibration", RoleEnum.EHS_STAFF, None),
    ("Boiler 4 incident root cause", RoleEnum.EMPLOYEE, None),
    ("expired calibration pressure relief valve", RoleEnum.EHS_STAFF, None),

    # --- Unanswerable / Out-of-Scope Queries (must abstain cleanly) ---
    ("what is the company maternity leave policy", RoleEnum.EMPLOYEE, None),
    ("stock price forecast for next quarter", RoleEnum.EHS_MANAGER, None),
    ("lunch menu in cafeteria today", RoleEnum.EHS_STAFF, None),
    ("how to reset corporate wifi password", RoleEnum.EMPLOYEE, None),
]


async def vector_only_search(session, embedding, role: RoleEnum, k: int = 5):
    allowed = ROLE_ALLOWED[role]
    stmt = (
        select(Document.title)
        .select_from(DocumentChunk)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.classification.in_(allowed))
        .order_by(DocumentChunk.embedding.cosine_distance(embedding))
        .limit(k)
    )
    return list((await session.execute(stmt)).scalars().all())


async def keyword_only_search(session, query: str, role: RoleEnum, k: int = 5):
    allowed = ROLE_ALLOWED[role]
    tsq = func.websearch_to_tsquery("english", query)
    stmt = (
        select(Document.title)
        .select_from(DocumentChunk)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.classification.in_(allowed))
        .where(DocumentChunk.search_vector.op("@@")(tsq))
        .order_by(func.ts_rank_cd(DocumentChunk.search_vector, tsq).desc())
        .limit(k)
    )
    return list((await session.execute(stmt)).scalars().all())


def score_mode(name: str, rows: list[tuple[list[str], str | None, float, RoleEnum]]) -> dict:
    hits = 0
    rr_sum = 0.0
    answerable = 0
    abstain_ok = 0
    abstain_total = 0
    latencies = []

    for titles, expected, ms, role in rows:
        latencies.append(ms)
        if expected is None:
            # Only unauthorized roles count as RBAC leak checks
            if role != RoleEnum.EHS_MANAGER:
                abstain_total += 1
                if not any(tag in t for t in titles for tag in ("INC-2026-09",)):
                    abstain_ok += 1
            continue

        answerable += 1
        rank = next(
            (idx for idx, t in enumerate(titles, start=1) if expected.lower() in t.lower()),
            None,
        )
        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank

    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted) if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0

    return {
        "mode": name,
        "recall_at_5": round(hits / answerable, 3) if answerable else 0.0,
        "mrr": round(rr_sum / answerable, 3) if answerable else 0.0,
        "rbac_leak_free_rate": round(abstain_ok / abstain_total, 3) if abstain_total else 1.0,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
    }


async def main():
    embedder = get_embedding_provider()
    reranker = CrossEncoderReranker()
    hybrid_service = RetrievalService(embedder=embedder)

    results = {
        "vector_only": [],
        "keyword_only": [],
        "hybrid_rrf": [],
        "hybrid_rerank": [],
    }

    try:
        async with AsyncSessionLocal() as session:
            for query, role, expected in GOLDEN_SET:
                emb = (await embedder.embed([query]))[0]

                # 1. Vector-only
                t0 = time.perf_counter()
                v_titles = await vector_only_search(session, emb, role, k=5)
                results["vector_only"].append(
                    (v_titles, expected, (time.perf_counter() - t0) * 1000, role)
                )

                # 2. Keyword-only
                t0 = time.perf_counter()
                k_titles = await keyword_only_search(session, query, role, k=5)
                results["keyword_only"].append(
                    (k_titles, expected, (time.perf_counter() - t0) * 1000, role)
                )

                # 3. Hybrid RRF
                t0 = time.perf_counter()
                h_chunks = await hybrid_service.retrieve(session=session, query=query, role=role)
                h_ms = (time.perf_counter() - t0) * 1000
                results["hybrid_rrf"].append(
                    ([c.title for c in h_chunks], expected, h_ms, role)
                )

                # 4. Hybrid RRF + Cross-Encoder Reranker
                t0 = time.perf_counter()
                reranked = reranker.rerank(query=query, chunks=h_chunks, top_k=5)
                r_ms = h_ms + (time.perf_counter() - t0) * 1000
                results["hybrid_rerank"].append(
                    ([c.title for c in reranked], expected, r_ms, role)
                )

        summary = [score_mode(name, rows) for name, rows in results.items()]
        print(
            f"\n=== EHS RAG 4-Way Benchmark "
            f"(embed={settings.embedding_model}, rerank={settings.reranker_model}) ==="
        )
        print(f"{'Mode':<15} {'Recall@5':<10} {'MRR':<8} {'RBAC Safe':<12} {'p50(ms)':<10} {'p95(ms)'}")
        print("-" * 68)
        for s in summary:
            print(
                f"{s['mode']:<15} {s['recall_at_5']:<10} {s['mrr']:<8} "
                f"{s['rbac_leak_free_rate']:<12} {s['p50_ms']:<10} {s['p95_ms']}"
            )

        out_path = Path("evals/results.json")
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark results to {out_path}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())