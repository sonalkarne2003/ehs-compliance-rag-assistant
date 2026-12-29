from typing import Protocol


class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class LLMProvider(Protocol):
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...