import hashlib
import math
import re
from app.core.config import settings


class FakeEmbeddingProvider:
    def __init__(self, dim: int = settings.embedding_dim):
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


class FakeLLMProvider:
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        matches = re.findall(r"\[(S\d+)\]\s*(.+)", user_prompt)
        if not matches:
            return "I cannot find support for this in the documents you are authorized to access."
        first_id, first_text = matches[0]
        snippet = first_text[:180].strip()
        return f"Based on the authorized records: {snippet} [{first_id}]."