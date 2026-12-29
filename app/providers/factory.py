from app.core.config import settings
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from app.providers.gemini import GeminiLLMProvider
from app.providers.local_embed import LocalEmbeddingProvider
from app.providers.ollama import OllamaLLMProvider


def get_embedding_provider() -> EmbeddingProvider:
    mode = settings.embedding_mode.lower()
    if mode == "local":
        return LocalEmbeddingProvider()
    if mode == "fake":
        return FakeEmbeddingProvider()
    raise ValueError(f"Unsupported embedding_mode: {mode}")


def get_llm_provider() -> LLMProvider:
    mode = settings.provider_mode.lower()
    if mode == "gemini":
        return GeminiLLMProvider()
    if mode == "ollama":
        return OllamaLLMProvider()
    if mode == "fake":
        return FakeLLMProvider()
    raise ValueError(f"Unsupported provider_mode: {mode}")