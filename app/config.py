"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
XAI_OPENAI_BASE_URL = "https://api.x.ai/v1"  # Grok (xAI)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_GROK_MODEL = "grok-3-mini"


class Settings(BaseSettings):
    """Runtime settings for the ATS classifier API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 60.0

    openai_api_key: str | None = None
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    # xAI Grok (often confused with Groq)
    grok_api_key: str | None = None
    xai_api_key: str | None = None

    max_upload_size_mb: int = 10
    app_name: str = "ATS CV Classifier"
    app_version: str = "1.0.0"

    @model_validator(mode="after")
    def _resolve_api_key_and_base_url(self) -> "Settings":
        grok_key = self.grok_api_key or self.xai_api_key
        model_l = (self.llm_model or "").lower()

        # If a provider-specific key is present, prefer that provider over a stale base URL.
        if self.groq_api_key and not self.llm_api_key:
            self.llm_api_key = self.groq_api_key
            self.llm_base_url = GROQ_OPENAI_BASE_URL
            if (
                not model_l
                or model_l.startswith(("gpt-", "gemini", "grok-", "claude"))
                or "gemini" in model_l
            ):
                self.llm_model = DEFAULT_GROQ_MODEL
            return self

        if grok_key and not self.llm_api_key:
            self.llm_api_key = grok_key
            self.llm_base_url = XAI_OPENAI_BASE_URL
            if not model_l or model_l.startswith(("gpt-", "gemini", "llama", "claude")):
                self.llm_model = DEFAULT_GROK_MODEL
            return self

        if not self.llm_api_key:
            if self.openai_api_key:
                self.llm_api_key = self.openai_api_key
            elif self.gemini_api_key:
                self.llm_api_key = self.gemini_api_key
                if not self.llm_base_url:
                    self.llm_base_url = GEMINI_OPENAI_BASE_URL
                if self.llm_model in {"gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", ""}:
                    self.llm_model = DEFAULT_GEMINI_MODEL

        # Align base URL when model name implies a provider
        if self.llm_api_key:
            if model_l.startswith("grok") or "xai" in (self.llm_base_url or ""):
                if grok_key:
                    self.llm_api_key = grok_key
                if not self.llm_base_url or "generativelanguage" in (self.llm_base_url or ""):
                    self.llm_base_url = XAI_OPENAI_BASE_URL
            elif model_l.startswith("gemini"):
                if self.gemini_api_key:
                    self.llm_api_key = self.gemini_api_key
                if not self.llm_base_url or "groq.com" in (self.llm_base_url or ""):
                    self.llm_base_url = GEMINI_OPENAI_BASE_URL

        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (useful after .env changes in long-running processes)."""
    get_settings.cache_clear()
