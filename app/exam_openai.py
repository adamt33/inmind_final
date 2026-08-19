"""OpenAI Responses adapter for the production Exam Generator boundary.

This module owns provider transport only.  CoursePilot's immutable blueprints,
normalization, canonical validation, similarity checks, rendering, and persistence
remain in the existing Exam Generator application service.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Callable

import openai
from openai import OpenAI
from pydantic import SecretStr, ValidationError

from app.exam_generation import (
    ExamQuestionPartsGenerationAttempt,
    ExamStructuredOutputError,
    ProviderFailureCategory,
    ProviderFailureDiagnostic,
    ProviderValidationIssue,
    _part_repair_provider_prompt,
    _question_parts_provider_prompt,
)
from app.exam_parts_contracts import BlueprintQuestionSpecificationV2
from app.exam_parts_wire import (
    ExamPartsWireNormalizationError,
    GeminiExamPartRepairWireV1,
    GeminiExamQuestionPartsWireV1,
    GeneratedQuestionPartsBundle,
    apply_part_repair_wire_v1,
    normalize_question_parts_wire_v1,
)


OPENAI_EXAM_MODEL = "gpt-5.6-sol"
OPENAI_REASONING_EFFORT = "high"
OPENAI_TIMEOUT_SECONDS = 60.0
OPENAI_MAX_TECHNICAL_RETRIES = 1
OPENAI_INPUT_USD_PER_MILLION = 5.0
OPENAI_OUTPUT_USD_PER_MILLION = 30.0


class OpenAIExamConfigurationError(RuntimeError):
    """Sanitized optional-provider configuration failure."""


@dataclass(frozen=True)
class OpenAIExamRuntimeConfig:
    """Validated runtime settings; the key is never serialized or logged."""

    api_key: SecretStr
    model: str = OPENAI_EXAM_MODEL
    reasoning_effort: str = OPENAI_REASONING_EFFORT
    timeout_seconds: float = OPENAI_TIMEOUT_SECONDS
    max_technical_retries: int = OPENAI_MAX_TECHNICAL_RETRIES

    def __post_init__(self) -> None:
        if not self.api_key.get_secret_value().strip():
            raise OpenAIExamConfigurationError("OpenAI exam generation is unavailable.")
        if self.model != OPENAI_EXAM_MODEL:
            raise OpenAIExamConfigurationError("OpenAI exam generation is unavailable.")
        if self.reasoning_effort != OPENAI_REASONING_EFFORT:
            raise OpenAIExamConfigurationError("OpenAI exam generation is unavailable.")
        if self.timeout_seconds <= 0 or self.max_technical_retries != 1:
            raise OpenAIExamConfigurationError("OpenAI exam generation is unavailable.")


@dataclass(frozen=True)
class OpenAIProviderUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class OpenAIProviderResult:
    bundle: GeneratedQuestionPartsBundle
    latency_ms: float
    usage: OpenAIProviderUsage
    calls: int
    technical_retries: int


class OpenAIProviderFailure(RuntimeError):
    """Internal sanitized failure with exact bounded-call accounting."""

    def __init__(
        self,
        diagnostic: ProviderFailureDiagnostic,
        *,
        calls: int,
        technical_retries: int,
        usage: OpenAIProviderUsage | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        super().__init__(diagnostic.failure_category.value)
        self.diagnostic = diagnostic
        self.calls = calls
        self.technical_retries = technical_retries
        self.usage = usage or OpenAIProviderUsage()
        self.latency_ms = latency_ms


class OpenAIExamProvider:
    """Strict synchronous Responses API provider over the shallow exam wire."""

    name = "openai"

    def __init__(
        self,
        config: OpenAIExamRuntimeConfig,
        *,
        client_factory: Callable[..., Any] = OpenAI,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.model = config.model
        self.sleeper = sleeper
        self._repaired_parts: set[tuple[str, str, str]] = set()
        self._closed = False
        try:
            self.client = client_factory(
                api_key=config.api_key.get_secret_value(),
                timeout=config.timeout_seconds,
                # This adapter owns the one bounded technical retry.
                max_retries=0,
            )
        except Exception as error:
            raise _provider_failure(
                error,
                calls=0,
                retries=0,
                latency_ms=0.0,
                attempt_count=1,
                request_sent=False,
            ) from None

    def close(self) -> None:
        """Close an adapter-owned SDK client at most once."""

        if self._closed:
            return
        self._closed = True
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def generate(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        instruction: str,
        previous: GeneratedQuestionPartsBundle | None = None,
    ) -> OpenAIProviderResult:
        prompt = _question_parts_provider_prompt(
            context,
            specification,
            instruction=instruction,
            previous=previous,
        )
        return self._call(
            prompt,
            GeminiExamQuestionPartsWireV1,
            lambda wire: normalize_question_parts_wire_v1(
                context, specification, wire
            ),
        )

    def repair(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        previous: GeneratedQuestionPartsBundle,
        *,
        part_key: str,
        validation_code: str,
        validation_field: str | None,
    ) -> OpenAIProviderResult:
        repair_key = (context.exam_id, specification.question_key, part_key)
        if repair_key in self._repaired_parts:
            diagnostic = ProviderFailureDiagnostic(
                failure_category=ProviderFailureCategory.LOCAL_CONSTRUCTION,
                exception_class="SemanticRepairLimitError",
                request_stage="request_construction",
                request_sent=False,
                retryable=False,
                response_content_present=False,
                latency_ms=0.0,
                attempt_count=1,
                validation_errors=[
                    ProviderValidationIssue(
                        location=part_key,
                        error_code="semantic_repair_limit_exceeded",
                    )
                ],
            )
            raise OpenAIProviderFailure(
                diagnostic, calls=0, technical_retries=0
            )
        self._repaired_parts.add(repair_key)
        prompt = _part_repair_provider_prompt(
            context,
            specification,
            previous,
            part_key=part_key,
            validation_code=validation_code,
            validation_field=validation_field,
        )
        return self._call(
            prompt,
            GeminiExamPartRepairWireV1,
            lambda wire: apply_part_repair_wire_v1(
                context,
                specification,
                previous,
                part_key,
                wire,
            ),
        )

    def _call(
        self,
        prompt: str,
        wire_model: type[Any],
        normalize: Callable[[Any], GeneratedQuestionPartsBundle],
    ) -> OpenAIProviderResult:
        calls = 0
        retries = 0
        latency_ms = 0.0
        for attempt in range(self.config.max_technical_retries + 1):
            calls += 1
            started = time.perf_counter()
            try:
                response = self.client.responses.parse(
                    model=self.config.model,
                    reasoning={"effort": self.config.reasoning_effort},
                    input=[{"role": "user", "content": prompt}],
                    text_format=wire_model,
                    store=False,
                    timeout=self.config.timeout_seconds,
                )
                latency_ms += (time.perf_counter() - started) * 1000
            except Exception as error:
                latency_ms += (time.perf_counter() - started) * 1000
                failure = _provider_failure(
                    error,
                    calls=calls,
                    retries=retries,
                    latency_ms=latency_ms,
                    attempt_count=attempt + 1,
                    request_sent=True,
                )
                if (
                    failure.diagnostic.retryable
                    and attempt < self.config.max_technical_retries
                ):
                    retries += 1
                    self.sleeper(_retry_delay(error))
                    continue
                raise failure from None

            usage = _safe_usage(response)
            parsed = getattr(response, "output_parsed", None)
            try:
                if getattr(response, "status", "completed") != "completed":
                    raise ValueError("response_not_completed")
                if parsed is None:
                    raise ValueError("structured_output_missing")
                wire = wire_model.model_validate(parsed)
                bundle = normalize(wire)
            except (
                ValidationError,
                ExamPartsWireNormalizationError,
                TypeError,
                ValueError,
            ) as error:
                diagnostic = ProviderFailureDiagnostic(
                    failure_category=ProviderFailureCategory.SCHEMA,
                    exception_class=type(error).__name__[:80],
                    request_stage="provider_wire_validation",
                    request_sent=True,
                    retryable=False,
                    response_content_present=parsed is not None,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    latency_ms=max(0.0, latency_ms),
                    attempt_count=attempt + 1,
                    validation_errors=_safe_validation_issues(error),
                )
                raise OpenAIProviderFailure(
                    diagnostic,
                    calls=calls,
                    technical_retries=retries,
                    usage=usage,
                    latency_ms=latency_ms,
                ) from None
            return OpenAIProviderResult(
                bundle=bundle,
                latency_ms=latency_ms,
                usage=usage,
                calls=calls,
                technical_retries=retries,
            )
        raise AssertionError("The bounded OpenAI request loop terminated unexpectedly.")


class OpenAIStructuredExamGenerator:
    """Async application-facing adapter matching the Gemini parts interface."""

    def __init__(
        self,
        config: OpenAIExamRuntimeConfig | None = None,
        *,
        provider: OpenAIExamProvider | None = None,
        provider_factory: Callable[[OpenAIExamRuntimeConfig], OpenAIExamProvider]
        | None = None,
    ) -> None:
        if provider is None:
            if config is None:
                raise OpenAIExamConfigurationError(
                    "OpenAI exam generation is unavailable."
                )
            factory = provider_factory or OpenAIExamProvider
            self.provider = factory(config)
            self._owns_provider = True
        else:
            self.provider = provider
            self._owns_provider = False
        self._closed = False

    async def generate_question_parts(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
    ) -> ExamQuestionPartsGenerationAttempt:
        trace = context.tracker.trace(specification.question_key)
        context.tracker.primary_requests += 1
        trace.primary_requests += 1
        result = await self._invoke(
            context,
            specification,
            lambda: self.provider.generate(context, specification, ""),
        )
        return ExamQuestionPartsGenerationAttempt(bundle=result.bundle)

    async def repair_question_part(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        previous: GeneratedQuestionPartsBundle,
        *,
        part_key: str,
        validation_code: str,
        validation_field: str | None,
    ) -> ExamQuestionPartsGenerationAttempt:
        trace = context.tracker.trace(specification.question_key)
        context.tracker.question_semantic_repair_requests += 1
        trace.semantic_repairs += 1
        trace.record_part_repair(part_key)
        result = await self._invoke(
            context,
            specification,
            lambda: self.provider.repair(
                context,
                specification,
                previous,
                part_key=part_key,
                validation_code=validation_code,
                validation_field=validation_field,
            ),
        )
        return ExamQuestionPartsGenerationAttempt(bundle=result.bundle)

    async def replace_generated_question_parts(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        previous: GeneratedQuestionPartsBundle,
    ) -> ExamQuestionPartsGenerationAttempt:
        trace = context.tracker.trace(specification.question_key)
        context.tracker.similarity_replacement_requests += 1
        trace.similarity_replacements += 1
        result = await self._invoke(
            context,
            specification,
            lambda: self.provider.generate(
                context,
                specification,
                (
                    "Generate a substantially different question for the same immutable "
                    "question and part blueprint. Preserve every key, source, and part."
                ),
                previous=previous,
            ),
        )
        return ExamQuestionPartsGenerationAttempt(bundle=result.bundle)

    async def _invoke(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        operation: Callable[[], OpenAIProviderResult],
    ) -> OpenAIProviderResult:
        trace = context.tracker.trace(specification.question_key)
        try:
            result = await asyncio.to_thread(operation)
        except OpenAIProviderFailure as error:
            _record_failure(context, trace, error)
            raise ExamStructuredOutputError(error.diagnostic) from None
        _record_result(context, trace, result)
        trace.validation_stage = "provider_wire_normalized"
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_provider:
            self.provider.close()


def estimated_openai_cost_usd(usage: OpenAIProviderUsage) -> float:
    """Estimate standard-tier short-context cost from billed token counts."""

    return round(
        (
            usage.prompt_tokens * OPENAI_INPUT_USD_PER_MILLION
            + usage.completion_tokens * OPENAI_OUTPUT_USD_PER_MILLION
        )
        / 1_000_000,
        6,
    )


def _record_result(context: Any, trace: Any, result: OpenAIProviderResult) -> None:
    context.tracker.requests += result.calls
    context.tracker.technical_retries += result.technical_retries
    context.tracker.prompt_tokens += result.usage.prompt_tokens
    context.tracker.completion_tokens += result.usage.completion_tokens
    context.tracker.total_tokens += result.usage.total_tokens
    context.tracker.latency_ms += result.latency_ms
    trace.technical_retries += result.technical_retries
    trace.prompt_tokens += result.usage.prompt_tokens
    trace.completion_tokens += result.usage.completion_tokens
    trace.total_tokens += result.usage.total_tokens
    trace.latency_ms += result.latency_ms


def _record_failure(context: Any, trace: Any, error: OpenAIProviderFailure) -> None:
    context.tracker.requests += error.calls
    context.tracker.technical_retries += error.technical_retries
    context.tracker.prompt_tokens += error.usage.prompt_tokens
    context.tracker.completion_tokens += error.usage.completion_tokens
    context.tracker.total_tokens += error.usage.total_tokens
    context.tracker.latency_ms += error.latency_ms
    context.tracker.last_failure = error.diagnostic
    trace.technical_retries += error.technical_retries
    trace.prompt_tokens += error.usage.prompt_tokens
    trace.completion_tokens += error.usage.completion_tokens
    trace.total_tokens += error.usage.total_tokens
    trace.latency_ms += error.latency_ms
    trace.validation_stage = error.diagnostic.request_stage


def _provider_failure(
    error: Exception,
    *,
    calls: int,
    retries: int,
    latency_ms: float,
    attempt_count: int,
    request_sent: bool,
) -> OpenAIProviderFailure:
    status = _safe_status(error)
    if isinstance(error, (openai.APITimeoutError, openai.APIConnectionError)):
        category, retryable = ProviderFailureCategory.TRANSPORT, True
    elif isinstance(error, openai.RateLimitError) or status == 429:
        category, retryable = ProviderFailureCategory.RATE_LIMIT, True
    elif isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)) or status in {401, 403}:
        category, retryable = ProviderFailureCategory.AUTH, False
    elif status is not None and status >= 500:
        category, retryable = ProviderFailureCategory.SERVER, True
    elif isinstance(error, openai.BadRequestError) or (
        status is not None and 400 <= status < 500
    ):
        category, retryable = ProviderFailureCategory.REQUEST_REJECTED, False
    else:
        category, retryable = ProviderFailureCategory.LOCAL_CONSTRUCTION, False
    diagnostic = ProviderFailureDiagnostic(
        failure_category=category,
        exception_class=type(error).__name__[:80],
        request_stage=("provider_request" if request_sent else "request_construction"),
        http_status=status,
        request_sent=request_sent,
        retryable=retryable,
        response_content_present=False,
        latency_ms=max(0.0, latency_ms),
        attempt_count=max(1, min(2, attempt_count)),
    )
    return OpenAIProviderFailure(
        diagnostic,
        calls=calls,
        technical_retries=retries,
        latency_ms=latency_ms,
    )


def _safe_validation_issues(error: Exception) -> list[ProviderValidationIssue]:
    if isinstance(error, ValidationError):
        issues: list[ProviderValidationIssue] = []
        for item in error.errors(include_url=False, include_context=False)[:20]:
            location = ".".join(str(part) for part in item.get("loc", ())) or "response"
            safe_location = "".join(
                character
                for character in location[:160]
                if character.isalnum() or character in "_.[]-"
            ) or "response"
            error_code = str(item.get("type") or "validation_error")[:100]
            safe_code = "".join(
                character
                for character in error_code
                if character.isalnum() or character in "_.-"
            ) or "validation_error"
            issues.append(
                ProviderValidationIssue(
                    location=safe_location,
                    error_code=safe_code,
                )
            )
        return issues
    if isinstance(error, ExamPartsWireNormalizationError):
        return [
            ProviderValidationIssue(
                location=error.location,
                error_code=error.code,
            )
        ]
    return [
        ProviderValidationIssue(
            location="response",
            error_code=type(error).__name__[:100],
        )
    ]


def _safe_usage(response: Any) -> OpenAIProviderUsage:
    usage = getattr(response, "usage", None)
    return OpenAIProviderUsage(
        prompt_tokens=_safe_int(getattr(usage, "input_tokens", 0)),
        completion_tokens=_safe_int(getattr(usage, "output_tokens", 0)),
        total_tokens=_safe_int(getattr(usage, "total_tokens", 0)),
    )


def _retry_delay(error: Exception) -> float:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    value = headers.get("retry-after") if headers is not None else None
    try:
        return min(max(float(value or 0.0), 0.0), 60.0)
    except (TypeError, ValueError):
        return 0.0


def _safe_status(error: Exception) -> int | None:
    value = getattr(error, "status_code", None)
    return value if isinstance(value, int) else None


def _safe_int(value: Any) -> int:
    return int(value) if isinstance(value, int) and value >= 0 else 0
