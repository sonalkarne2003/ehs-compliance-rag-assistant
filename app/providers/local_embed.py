import asyncio
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class LocalEmbeddingProvider:
    """Runs embeddings 100% locally so restricted documents never leave the trust boundary."""

    def __init__(self, model_name: str = settings.embedding_model):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode_sync, texts)