import re
from dataclasses import dataclass

from app.providers.base import LLMProvider
from app.repositories.retrieval_repo import RetrievedChunk

SYSTEM_PROMPT = (
    "You are an EHS Compliance Assistant. Answer strictly using ONLY the provided "
    "authorized sources. Cite every factual claim using bracketed source tags like "
    "[S1], [S2]. If the sources do not contain the answer, respond: "
    "'I cannot find support for this in the documents you are authorized to access.'"
)

ABSTAIN_MESSAGE = (
    "I cannot find support for this in the documents you are authorized to access."
)


@dataclass
class Citation:
    tag: str
    chunk_id: int
    document_id: int
    title: str
    classification: str
    page_start: int
    page_end: int


@dataclass
class GenerationResult:
    answer: str
    citations: list[Citation]
    abstained: bool
    invalid_citations: list[str]


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> tuple[str, dict[str, RetrievedChunk]]:
    source_map: dict[str, RetrievedChunk] = {}
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        tag = f"S{idx}"
        source_map[tag] = chunk
        lines.append(f"[{tag}] {chunk.text}")

    context_block = "\n\n".join(lines)
    user_prompt = f"Question: {query}\n\nAuthorized Sources:\n{context_block}"
    return user_prompt, source_map


def validate_citations(
    answer: str, source_map: dict[str, RetrievedChunk]
) -> tuple[list[Citation], list[str]]:
    found_tags = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
    valid: list[Citation] = []
    invalid: list[str] = []

    for tag in found_tags:
        chunk = source_map.get(tag)
        if chunk:
            valid.append(
                Citation(
                    tag=tag,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    title=chunk.title,
                    classification=chunk.classification.value,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                )
            )
        else:
            invalid.append(tag)

    return valid, invalid


class GenerationService:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    async def generate_answer(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer=ABSTAIN_MESSAGE,
                citations=[],
                abstained=True,
                invalid_citations=[],
            )

        user_prompt, source_map = build_user_prompt(query, chunks)
        raw_answer = await self.llm.generate(SYSTEM_PROMPT, user_prompt)
        valid_citations, invalid_citations = validate_citations(raw_answer, source_map)

        # Fail closed on hallucinated citations
        if invalid_citations:
            return GenerationResult(
                answer=ABSTAIN_MESSAGE,
                citations=[],
                abstained=True,
                invalid_citations=invalid_citations,
            )

        abstained = ABSTAIN_MESSAGE.lower() in raw_answer.lower()
        return GenerationResult(
            answer=raw_answer,
            citations=valid_citations,
            abstained=abstained,
            invalid_citations=[],
        )