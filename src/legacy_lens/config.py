"""Application settings, loaded from environment variables (prefix ``LL_``)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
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

    # Documentation pipeline (LangGraph). Model specs are "provider:model", e.g.
    # "anthropic:claude-haiku-5-5"; unset means chat_provider/chat_model.
    analyzer_model: str | None = None
    synthesizer_model: str | None = None
    # USD per million tokens, by model name: {"claude-haiku-5-5": [1.0, 5.0]}
    prices: dict[str, tuple[float, float]] = Field(default_factory=dict)
    max_tokens_per_run: int = 300_000
    max_concurrency: int = 4
    max_modules: int = 60
    module_max_files: int = 40
    module_context_chars: int = 24_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
