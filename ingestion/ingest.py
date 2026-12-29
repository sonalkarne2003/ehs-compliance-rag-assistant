import asyncio
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import pymupdf
from sqlalchemy import select, func

from app.db.session import AsyncSessionLocal, init_db
from app.db.models import ClassificationEnum, Document, DocumentChunk, IngestionRun
from app.providers.factory import get_embedding_provider


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_pages(pages: list[tuple[int, str]], max_chars: int = 800, overlap: int = 120) -> list[dict]:
    chunks = []
    for page_num, raw_text in pages:
        text = " ".join(raw_text.split())
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "page_start": page_num,
                    "page_end": page_num,
                    "text": chunk_text,
                    "token_count": max(1, len(chunk_text.split())),
                    "content_hash": sha256_text(chunk_text),
                })
            if end == len(text):
                break
            start = max(0, end - overlap)
    return chunks


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    doc = pymupdf.open(pdf_path)
    return [(i + 1, page.get_text("text")) for i, page in enumerate(doc)]


async def ingest_document(
    title: str,
    classification: ClassificationEnum,
    pages: list[tuple[int, str]],
    source_url: str | None = None,
    is_synthetic: bool = True,
) -> None:
    embedder = get_embedding_provider()
    full_text = "\n".join(text for _, text in pages)
    doc_hash = sha256_text(full_text)

    async with AsyncSessionLocal() as session:
        existing_doc = (
            await session.execute(select(Document).where(Document.content_hash == doc_hash))
        ).scalar_one_or_none()

        if existing_doc:
            print(f"[SKIP] '{title}' already ingested (unchanged hash).")
            return

        doc = Document(
            title=title,
            source_url=source_url,
            classification=classification,
            content_hash=doc_hash,
            is_synthetic=is_synthetic,
        )
        session.add(doc)
        await session.flush()

        run = IngestionRun(document_id=doc.id, status="running")
        session.add(run)
        await session.flush()

        try:
            raw_chunks = chunk_pages(pages)
            embeddings = await embedder.embed([c["text"] for c in raw_chunks])

            for c, emb in zip(raw_chunks, embeddings):
                chunk = DocumentChunk(
                    document_id=doc.id,
                    heading_path=None,
                    page_start=c["page_start"],
                    page_end=c["page_end"],
                    text=c["text"],
                    token_count=c["token_count"],
                    content_hash=c["content_hash"],
                    embedding=emb,
                    search_vector=func.to_tsvector("english", c["text"]),
                )
                session.add(chunk)

            run.status = "completed"
            run.chunk_count = len(raw_chunks)
            run.finished_at = datetime.now(timezone.utc)
            await session.commit()
            print(f"[OK] Ingested '{title}' ({classification.value}) -> {len(raw_chunks)} chunks.")
        except Exception as exc:
            await session.rollback()
            print(f"[ERROR] Failed to ingest '{title}': {exc}")
            raise


async def seed_demo_corpus() -> None:
    """Seeds 3 synthetic EHS documents across all 3 permission tiers."""
    await init_db()

    await ingest_document(
        title="OSHA 29 CFR 1910.147 Lockout/Tagout Overview (Public)",
        classification=ClassificationEnum.PUBLIC,
        source_url="https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.147",
        is_synthetic=False,
        pages=[(
            1,
            "29 CFR 1910.147 covers the servicing and maintenance of machines and equipment "
            "in which the unexpected energization or start up of the machines or equipment, "
            "or release of stored energy, could harm employees. Authorized employees must "
            "apply lockout or tagout devices to energy isolating devices before servicing."
        )],
    )

    await ingest_document(
        title="[SYNTHETIC] Internal SOP-EHS-014 Chemical Spill Response",
        classification=ClassificationEnum.INTERNAL,
        is_synthetic=True,
        pages=[(
            1,
            "Internal SOP-EHS-014: For spills under 5 liters inside Building B, EHS staff "
            "must wear nitrile gloves, isolate the drain valve using Kit #3, and log the "
            "event in the internal shift register within 2 hours."
        )],
    )

    await ingest_document(
        title="[SYNTHETIC] Restricted Incident Report INC-2026-09",
        classification=ClassificationEnum.RESTRICTED,
        is_synthetic=True,
        pages=[(
            1,
            "Restricted Incident Report INC-2026-09: Root cause analysis found that the "
            "secondary pressure relief valve on Boiler 4 had an expired calibration tag. "
            "Manager-only corrective action requires vendor re-certification before restart."
        )],
    )


if __name__ == "__main__":
    asyncio.run(seed_demo_corpus())