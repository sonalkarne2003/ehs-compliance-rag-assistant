from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://ehs_user:ehs_dev_password@localhost:5432/ehs_rag"
    embedding_dim: int = 384

    # Embedding switch: "fake" | "local"
    embedding_mode: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # LLM switch: "fake" | "gemini" | "ollama"
    provider_mode: str = "fake"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b"

    rrf_k: int = 60
    retrieval_limit_per_arm: int = 15
    rerank_top_k: int = 5
    enable_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # JWT Authentication
    jwt_secret_key: str = "change-me-in-production-use-env-var"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60


settings = Settings()