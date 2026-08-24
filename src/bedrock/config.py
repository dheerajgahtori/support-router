"""Reads its own environment — deliberately not shared with any calling
service's config. Mirrors how a real AWS SDK reads ambient credentials
independently in every process, rather than the calling application
handing it credentials."""

from __future__ import annotations

import os
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    llm_provider: Optional[Literal["anthropic", "openai", "google"]] = None
    llm_model: Optional[str] = None

    langsmith_api_key: Optional[str] = None
    langsmith_project: str = "support-router"

    @property
    def provider(self) -> Literal["anthropic", "openai", "google"]:
        if self.llm_provider:
            return self.llm_provider
        if self.anthropic_api_key:
            return "anthropic"
        if self.openai_api_key:
            return "openai"
        if self.google_api_key:
            return "google"
        raise RuntimeError(
            "No LLM provider configured. Set ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY in .env."
        )

    @property
    def model(self) -> str:
        if self.llm_model:
            return self.llm_model
        return {"anthropic": "claude-sonnet-5", "openai": "gpt-4o", "google": "gemini-flash-lite-latest"}[self.provider]


settings = Settings()

# LangChain/LangGraph's tracing integration reads these directly from
# os.environ at call time — pydantic-settings only populates `settings`'s
# own attributes, it doesn't touch the process environment. This is the
# one place that forwards them, so every LLM call and every graph run
# gets traced automatically (gateway.py, graph.py, etc. need no changes)
# the moment LANGSMITH_API_KEY is set in .env — and stays off otherwise.
#
# Var names verified against the installed langchain-core/langsmith
# versions directly (langchain_core/callbacks/manager.py,
# langchain_core/utils/_gateway.py) rather than assumed from docs — this
# version reads LANGCHAIN_TRACING_V2 / LANGCHAIN_PROJECT specifically, not
# the newer LANGSMITH_* names. LANGSMITH_API_KEY is set too since
# langsmith's own client falls back to it.
if settings.langsmith_api_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
