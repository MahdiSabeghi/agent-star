"""Shared LLM configuration helpers — reads TUTOR_MODEL* from environment."""

from __future__ import annotations

import os
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def get_tutor_model_name() -> str:
    """Active model id (default: gpt-4o-mini via Metis)."""
    return os.getenv("TUTOR_MODEL", "gpt-4o-mini")


def get_tutor_model_provider() -> str:
    """LangChain provider slug (default: openai — Metis is OpenAI-compatible)."""
    return os.getenv("TUTOR_MODEL_PROVIDER", "openai")


def get_openai_base_url() -> str | None:
    """
    Custom OpenAI-compatible API base URL.

    Metis: https://api.metisai.ir/openai/v1
    Accepts OPENAI_API_BASE or OPENAI_BASE_URL.
    """
    return os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL") or None


def get_summary_model_name() -> str:
    """Model for conversation summarisation (falls back to tutor model)."""
    return os.getenv("SUMMARY_MODEL", get_tutor_model_name())


def get_model_display_name() -> str:
    """Human-readable provider/model for health checks and SSE done events."""
    model = get_tutor_model_name()
    base = (get_openai_base_url() or "").lower()
    if "metisai" in base:
        return f"metis/{model}"
    return f"{get_tutor_model_provider()}/{model}"


def create_chat_llm(
    *,
    temperature: float,
    model: str | None = None,
    streaming: bool = False,
    **extra: Any,
) -> BaseChatModel:
    """
    Factory for all tutor LLM instances.

    When OPENAI_API_BASE is set (e.g. Metis at https://api.metisai.ir/openai/v1),
    routes requests through that OpenAI-compatible endpoint using OPENAI_API_KEY.
    """
    kwargs: dict[str, Any] = {
        "model": model or get_tutor_model_name(),
        "model_provider": get_tutor_model_provider(),
        "temperature": temperature,
        **extra,
    }
    if streaming:
        kwargs["streaming"] = True

    base_url = get_openai_base_url()
    if base_url:
        kwargs["base_url"] = base_url

    return init_chat_model(**kwargs)
