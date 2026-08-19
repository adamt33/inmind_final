"""Central provider selection for the optional Exam Generator capability."""

from __future__ import annotations

from typing import Callable

from app.core.config import Settings
from app.exam_generation import GeminiStructuredExamGenerator
from app.exam_openai import (
    OpenAIExamConfigurationError,
    OpenAIExamRuntimeConfig,
    OpenAIProviderFailure,
    OpenAIStructuredExamGenerator,
)


class ExamProviderConfigurationError(RuntimeError):
    """Sanitized optional-capability configuration error."""


def build_exam_structured_generator(
    settings: Settings,
    *,
    gemini_factory: Callable[..., object] = GeminiStructuredExamGenerator,
    openai_factory: Callable[..., object] = OpenAIStructuredExamGenerator,
) -> object | None:
    """Build exactly one selected provider, and nothing while disabled."""

    if not settings.exam_generator_enabled:
        return None
    provider = settings.exam_generator_provider
    if provider == "gemini":
        return gemini_factory(settings=settings)
    if provider == "openai":
        if settings.openai_api_key is None:
            raise ExamProviderConfigurationError(
                "The optional Exam Generator provider is unavailable."
            )
        config = OpenAIExamRuntimeConfig(
            api_key=settings.openai_api_key,
            model=settings.openai_exam_model,
            reasoning_effort=settings.openai_exam_reasoning_effort,
            timeout_seconds=settings.openai_exam_timeout_seconds,
            max_technical_retries=settings.openai_exam_max_retries,
        )
        try:
            return openai_factory(config=config)
        except (OpenAIExamConfigurationError, OpenAIProviderFailure):
            raise ExamProviderConfigurationError(
                "The optional Exam Generator provider is unavailable."
            ) from None
    raise ExamProviderConfigurationError(
        "The optional Exam Generator provider is unavailable."
    )
