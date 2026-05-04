"""Global configuration loaded from environment / .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Runtime settings for promptdiff.

    All values can be overridden via environment variables (prefixed PD_)
    or a .env file in the working directory.

    Example .env::

        PD_OPENAI_API_KEY=sk-...
        PD_CACHE_DB=~/.promptdiff/cache.db
        PD_CONCURRENCY=10
    """

    model_config = SettingsConfigDict(
        env_prefix="PD_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Provider keys ──────────────────────────────────────────────────────────
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    ollama_base_url: str = "http://localhost:11434"

    # ── Cache ──────────────────────────────────────────────────────────────────
    cache_db: Path = Field(default=Path(".promptdiff_cache.db"))
    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=86_400 * 7, ge=0)  # 7 days

    # ── Runner ─────────────────────────────────────────────────────────────────
    concurrency: int = Field(default=5, ge=1, le=50)
    default_timeout: float = Field(default=30.0, ge=1.0)
    default_retry: int = Field(default=2, ge=0, le=5)

    # ── Baselines ─────────────────────────────────────────────────────────────
    baseline_dir: Path = Field(default=Path(".promptdiff_baselines"))

    # ── Reporters ─────────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    color: bool = True  # rich terminal color output

    @field_validator("cache_db", "baseline_dir", mode="before")
    @classmethod
    def expand_path(cls, v: str | Path) -> Path:
        return Path(v).expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton settings instance (cached after first call)."""
    return Settings()
