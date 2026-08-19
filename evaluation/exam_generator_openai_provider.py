"""Evaluation compatibility wrapper over the shared application OpenAI adapter."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import openai
from dotenv import dotenv_values
from openai import OpenAI
from pydantic import SecretStr

from app.exam_openai import (
    OPENAI_EXAM_MODEL,
    OPENAI_INPUT_USD_PER_MILLION,
    OPENAI_MAX_TECHNICAL_RETRIES,
    OPENAI_OUTPUT_USD_PER_MILLION,
    OPENAI_REASONING_EFFORT,
    OPENAI_TIMEOUT_SECONDS,
    OpenAIExamProvider,
    OpenAIExamRuntimeConfig,
    OpenAIProviderFailure,
    OpenAIProviderResult,
)
from app.exam_parts_contracts import BlueprintQuestionSpecificationV2
from app.exam_parts_wire import GeneratedQuestionPartsBundle
from evaluation.exam_provider_comparison import (
    ComparisonError,
    ProviderResult,
    ProviderUsage,
)


@dataclass(frozen=True)
class OpenAIExamEvaluationConfig:
    """Strict evaluation configuration; the API key is never serialized."""

    api_key: SecretStr
    model: str = OPENAI_EXAM_MODEL
    reasoning_effort: str = OPENAI_REASONING_EFFORT
    timeout_seconds: float = OPENAI_TIMEOUT_SECONDS
    max_technical_retries: int = OPENAI_MAX_TECHNICAL_RETRIES

    @classmethod
    def from_environment(
        cls, env_path: Path = Path(".env")
    ) -> "OpenAIExamEvaluationConfig":
        file_values = dotenv_values(env_path) if env_path.exists() else {}

        def selected(name: str) -> str:
            value = os.environ.get(name)
            if value is None:
                value = file_values.get(name)
            return str(value or "").strip()

        api_key = selected("OPENAI_API_KEY")
        model = selected("OPENAI_EXAM_MODEL")
        effort = selected("OPENAI_EXAM_REASONING_EFFORT")
        timeout = selected("OPENAI_EXAM_TIMEOUT_SECONDS")
        retries = selected("OPENAI_EXAM_MAX_RETRIES")
        if not api_key:
            raise ComparisonError("openai_api_key_missing")
        if model != OPENAI_EXAM_MODEL:
            raise ComparisonError("openai_exam_model_mismatch")
        if effort != OPENAI_REASONING_EFFORT:
            raise ComparisonError("openai_reasoning_effort_mismatch")
        try:
            timeout_value = float(timeout)
            retries_value = int(retries)
        except ValueError:
            raise ComparisonError("openai_exam_configuration_invalid") from None
        if timeout_value != OPENAI_TIMEOUT_SECONDS or retries_value != 1:
            raise ComparisonError("openai_exam_configuration_mismatch")
        return cls(
            api_key=SecretStr(api_key),
            model=model,
            reasoning_effort=effort,
            timeout_seconds=timeout_value,
            max_technical_retries=retries_value,
        )


class OpenAIExamComparisonProvider:
    """Preserve the evaluation API while sharing the production transport core."""

    name = "openai"

    def __init__(
        self,
        config: OpenAIExamEvaluationConfig,
        *,
        client_factory: Callable[..., Any] = OpenAI,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.model = config.model
        try:
            self._provider = OpenAIExamProvider(
                OpenAIExamRuntimeConfig(
                    api_key=config.api_key,
                    model=config.model,
                    reasoning_effort=config.reasoning_effort,
                    timeout_seconds=config.timeout_seconds,
                    max_technical_retries=config.max_technical_retries,
                ),
                client_factory=client_factory,
                sleeper=sleeper,
            )
        except OpenAIProviderFailure as error:
            raise _as_comparison_error(error) from None
        self.client = self._provider.client

    def close(self) -> None:
        self._provider.close()

    def generate(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        instruction: str,
        previous: GeneratedQuestionPartsBundle | None = None,
    ) -> ProviderResult:
        try:
            result = self._provider.generate(
                context, specification, instruction, previous=previous
            )
        except OpenAIProviderFailure as error:
            raise _as_comparison_error(error) from None
        return _as_provider_result(result)

    def repair(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        previous: GeneratedQuestionPartsBundle,
        *,
        part_key: str,
        validation_code: str,
        validation_field: str | None,
    ) -> ProviderResult:
        try:
            result = self._provider.repair(
                context,
                specification,
                previous,
                part_key=part_key,
                validation_code=validation_code,
                validation_field=validation_field,
            )
        except OpenAIProviderFailure as error:
            raise _as_comparison_error(error) from None
        return _as_provider_result(result)


def _as_provider_result(result: OpenAIProviderResult) -> ProviderResult:
    return ProviderResult(
        bundle=result.bundle,
        latency_ms=result.latency_ms,
        usage=ProviderUsage(
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.total_tokens,
        ),
        calls=result.calls,
        technical_retries=result.technical_retries,
    )


def _as_comparison_error(error: OpenAIProviderFailure) -> ComparisonError:
    validation_codes = {
        item.error_code for item in error.diagnostic.validation_errors
    }
    if "semantic_repair_limit_exceeded" in validation_codes:
        category = "semantic_repair_limit_exceeded"
    else:
        category = error.diagnostic.failure_category.value
        if category == "local_request_construction_failure":
            category = "provider_local_construction_failure"
    return ComparisonError(
        category,
        retryable=error.diagnostic.retryable,
        calls=error.calls,
        technical_retries=error.technical_retries,
        usage=ProviderUsage(
            error.usage.prompt_tokens,
            error.usage.completion_tokens,
            error.usage.total_tokens,
        ),
        latency_ms=error.latency_ms,
        diagnostic=error.diagnostic.model_dump(mode="json", exclude_none=True),
    )


def estimated_openai_cost_usd(usage: ProviderUsage) -> float:
    """Estimate standard-tier short-context cost from billed token counts."""

    return round(
        (
            usage.prompt_tokens * OPENAI_INPUT_USD_PER_MILLION
            + usage.completion_tokens * OPENAI_OUTPUT_USD_PER_MILLION
        )
        / 1_000_000,
        6,
    )


def _safe_usage(response: Any) -> ProviderUsage:
    usage = getattr(response, "usage", None)
    return ProviderUsage(
        prompt_tokens=_safe_int(getattr(usage, "input_tokens", 0)),
        completion_tokens=_safe_int(getattr(usage, "output_tokens", 0)),
        total_tokens=_safe_int(getattr(usage, "total_tokens", 0)),
    )


def _comparison_error(
    error: Exception,
    *,
    calls: int,
    retries: int,
    latency_ms: float,
    attempt_count: int,
    request_sent: bool,
) -> ComparisonError:
    """Compatibility helper for the versioned one-request health runner."""

    status = _safe_status(error)
    if isinstance(error, (openai.APITimeoutError, openai.APIConnectionError)):
        category, retryable = "provider_transport_failure", True
    elif isinstance(error, openai.RateLimitError) or status == 429:
        category, retryable = "provider_rate_limit", True
    elif isinstance(error, openai.AuthenticationError) or status == 401:
        category, retryable = "provider_auth_failure", False
    elif isinstance(error, openai.PermissionDeniedError) or status == 403:
        category, retryable = "provider_authorization_failure", False
    elif status is not None and status >= 500:
        category, retryable = "provider_server_failure", True
    elif isinstance(error, openai.BadRequestError) or (
        status is not None and 400 <= status < 500
    ):
        category, retryable = "provider_request_rejected", False
    else:
        category, retryable = "provider_local_construction_failure", False
    return ComparisonError(
        category,
        retryable=retryable,
        calls=calls,
        technical_retries=retries,
        latency_ms=latency_ms,
        diagnostic={
            "failure_category": category,
            "exception_class": type(error).__name__,
            "http_status": status,
            "request_stage": (
                "provider_request" if request_sent else "request_construction"
            ),
            "request_sent": request_sent,
            "retryable": retryable,
            "attempt_count": attempt_count,
        },
    )


def _safe_status(error: Exception) -> int | None:
    value = getattr(error, "status_code", None)
    return value if isinstance(value, int) else None


def _safe_int(value: Any) -> int:
    return int(value) if isinstance(value, int) and value >= 0 else 0


def _safe_text(value: Any) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= 100 else None
