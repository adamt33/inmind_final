"""Evaluation-only async wrapper around the V5.1-approved OpenAI adapter."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable

from app.exam_generation import (
    ExamQuestionPartsGenerationAttempt,
    ExamStructuredOutputError,
    ProviderFailureCategory,
    ProviderFailureDiagnostic,
)
from app.exam_parts_contracts import BlueprintQuestionSpecificationV2
from app.exam_parts_wire import GeneratedQuestionPartsBundle
from evaluation.exam_generator_openai_provider import (
    OpenAIExamComparisonProvider,
    OpenAIExamEvaluationConfig,
)
from evaluation.exam_provider_comparison import ComparisonError, ProviderResult


class OpenAIStructuredExamGenerator:
    """Expose the approved synchronous Responses adapter to the async service."""

    def __init__(
        self,
        provider: OpenAIExamComparisonProvider | None = None,
        *,
        replay_result: Callable[[Any, BlueprintQuestionSpecificationV2, str], ProviderResult | None] | None = None,
        replay_failure: Callable[[Any, BlueprintQuestionSpecificationV2, str], ComparisonError | None] | None = None,
        on_provider_result: Callable[[Any, BlueprintQuestionSpecificationV2, str, ProviderResult], Any] | None = None,
        on_provider_failure: Callable[[Any, BlueprintQuestionSpecificationV2, str, ComparisonError], Any] | None = None,
    ) -> None:
        self.provider = provider or OpenAIExamComparisonProvider(
            OpenAIExamEvaluationConfig.from_environment()
        )
        self.replay_result = replay_result
        self.replay_failure = replay_failure
        self.on_provider_result = on_provider_result
        self.on_provider_failure = on_provider_failure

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
            "primary",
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
            f"semantic_repair:{part_key}",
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
        instruction = (
            "Generate a substantially different question for the same immutable "
            "question and part blueprint. Preserve every key, source, and part."
        )
        result = await self._invoke(
            context,
            specification,
            "similarity_replacement",
            lambda: self.provider.generate(
                context,
                specification,
                instruction,
                previous=previous,
            ),
        )
        return ExamQuestionPartsGenerationAttempt(bundle=result.bundle)

    async def _invoke(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        attempt_type: str,
        operation,
    ) -> ProviderResult:
        trace = context.tracker.trace(specification.question_key)
        prior_failure = (
            self.replay_failure(context, specification, attempt_type)
            if self.replay_failure is not None
            else None
        )
        if prior_failure is not None:
            self._record_failure(context, trace, prior_failure)
            raise ExamStructuredOutputError(_diagnostic(prior_failure)) from None
        replayed = (
            self.replay_result(context, specification, attempt_type)
            if self.replay_result is not None
            else None
        )
        if replayed is not None:
            _record_result(context, trace, replayed)
            trace.validation_stage = "provider_wire_normalized"
            return replayed
        try:
            result = await asyncio.to_thread(operation)
        except ComparisonError as error:
            self._record_failure(context, trace, error)
            await _notify(
                self.on_provider_failure,
                context,
                specification,
                attempt_type,
                error,
            )
            raise ExamStructuredOutputError(_diagnostic(error)) from None
        _record_result(context, trace, result)
        await _notify(
            self.on_provider_result,
            context,
            specification,
            attempt_type,
            result,
        )
        trace.validation_stage = "provider_wire_normalized"
        return result

    def _record_failure(self, context: Any, trace: Any, error: ComparisonError) -> None:
        _record_failure(context, trace, error)

    def close(self) -> None:
        self.provider.close()


async def _notify(callback: Callable[..., Any] | None, *args: Any) -> None:
    if callback is None:
        return
    value = callback(*args)
    if inspect.isawaitable(value):
        await value


def _record_result(context: Any, trace: Any, result: ProviderResult) -> None:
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


def _record_failure(context: Any, trace: Any, error: ComparisonError) -> None:
    context.tracker.requests += error.calls
    context.tracker.technical_retries += error.technical_retries
    context.tracker.prompt_tokens += error.usage.prompt_tokens
    context.tracker.completion_tokens += error.usage.completion_tokens
    context.tracker.total_tokens += error.usage.total_tokens
    context.tracker.latency_ms += error.latency_ms
    trace.technical_retries += error.technical_retries
    trace.prompt_tokens += error.usage.prompt_tokens
    trace.completion_tokens += error.usage.completion_tokens
    trace.total_tokens += error.usage.total_tokens
    trace.latency_ms += error.latency_ms
    diagnostic = _diagnostic(error)
    context.tracker.last_failure = diagnostic
    trace.validation_stage = diagnostic.request_stage


def _diagnostic(error: ComparisonError) -> ProviderFailureDiagnostic:
    categories = {
        "provider_transport_failure": ProviderFailureCategory.TRANSPORT,
        "provider_rate_limit": ProviderFailureCategory.RATE_LIMIT,
        "provider_server_failure": ProviderFailureCategory.SERVER,
        "provider_auth_failure": ProviderFailureCategory.AUTH,
        "provider_authorization_failure": ProviderFailureCategory.AUTH,
        "provider_request_rejected": ProviderFailureCategory.REQUEST_REJECTED,
        "provider_schema_validation_failure": ProviderFailureCategory.SCHEMA,
        "provider_local_construction_failure": ProviderFailureCategory.LOCAL_CONSTRUCTION,
    }
    safe = error.diagnostic
    stage = str(safe.get("request_stage") or "provider_request")
    if stage not in {
        "request_construction",
        "provider_request",
        "response_extraction",
        "provider_wire_validation",
        "normalization",
        "canonical_validation",
    }:
        stage = "provider_request"
    return ProviderFailureDiagnostic(
        failure_category=categories.get(
            error.category, ProviderFailureCategory.LOCAL_CONSTRUCTION
        ),
        exception_class=str(safe.get("exception_class") or "ComparisonError")[:80],
        request_stage=stage,
        http_status=(
            safe.get("http_status")
            if isinstance(safe.get("http_status"), int)
            else None
        ),
        request_sent=bool(safe.get("request_sent")),
        retryable=bool(error.retryable),
        response_content_present=False,
        latency_ms=max(0.0, round(error.latency_ms, 3)),
        attempt_count=max(1, min(2, int(safe.get("attempt_count") or 1))),
    )
