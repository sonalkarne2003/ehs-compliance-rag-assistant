from sentence_transformers import CrossEncoder
from app.core.config import settings


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.reranker_model
        self.model = CrossEncoder(self.model_name, max_length=512)

    def rerank(self, query: str, chunks: list, top_k: int | None = None) -> list:
        if not chunks:
            return []

        k = top_k or settings.rerank_top_k
        pairs = [(query, c.text) for c in chunks]
        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(chunks, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [chunk for chunk, _score in ranked[:k]]