"""Application settings, loaded from environment variables (prefix ``LL_``)."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["fake", "openai", "google"]
ChatProvider = Literal["fake", "anthropic", "openai", "google"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LL_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8000

    database_url: str = "postgresql://legacy:legacy@localhost:5432/legacy_lens"

    embedding_provider: EmbeddingProvider = "fake"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    chat_provider: ChatProvider = "fake"
    chat_model: str = "claude-sonnet-5-5"

    max_file_bytes: int = 200_000
    max_chunk_lines: int = 120
    top_k: int = 6

    # Ingesting arbitrary server-side paths is only safe for local development.
    allow_local_paths: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
