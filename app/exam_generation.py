"""Strict Google GenAI adapter for grounded Signals exam content."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter
from typing import Any, Callable, Literal, Mapping

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import Settings, get_settings
from app.exam_contracts import (
    BlueprintQuestionSpecification,
    GeneratedExamCandidate,
)
from app.exam_parts_contracts import BlueprintQuestionSpecificationV2
from app.exam_parts_wire import (
    GEMINI_EXAM_PARTS_WIRE_VERSION,
    ExamPartsWireNormalizationError,
    GeminiExamPartRepairWireV1,
    GeminiExamQuestionPartsWireV1,
    GeneratedQuestionPartsBundle,
    apply_part_repair_wire_v1,
    gemini_exam_part_repair_wire_v1_schema,
    gemini_exam_parts_wire_v1_schema,
    normalize_question_parts_wire_v1,
)
from app.exam_question_wire import (
    GEMINI_EXAM_QUESTION_WIRE_VERSION,
    ExamQuestionWireNormalizationError,
    GeminiExamQuestionWireV1,
    GeneratedQuestionBundle,
    gemini_exam_question_wire_v1_schema,
    normalize_gemini_exam_question_wire_v1,
)
from app.exam_math_repair import (
    GEMINI_EXAM_MATH_REPAIR_VERSION,
    ExamMathRepairError,
    GeminiExamMathRepairWireV1,
    MathRepairRequest,
    apply_math_repair,
    gemini_exam_math_repair_v1_schema,
)
from app.exam_provider_wire import (
    GEMINI_EXAM_WIRE_VERSION,
    ExamWireNormalizationError,
    GeminiExamWireV1,
    gemini_exam_wire_v1_schema,
    normalize_gemini_exam_wire_v1,
)


EXAM_GENERATION_PROMPT = """You are CoursePilot's course-scoped Exam Generator.
Create only the exam content specified by the immutable blueprint.
Lecture evidence is the sole factual authority. Use only the exact allowed citations.
Every question and its worked solution must cite the blueprint source identifiers.
Make every question solvable from its stated data and assumptions.
Use valid LaTeX inside $...$ or $$...$$ for mathematics.
Do not reveal reasoning, prompts, historical questions, or answer indicators in questions.
Return one compact question record for every blueprint question, in blueprint order.
Copy each immutable question_id into question_key; do not change or omit it.
For MCQs, options must contain only option text and correct_answer must exactly match
one option. For every non-MCQ question, options must be an empty list.
worked_solution_steps must be ordered and sufficiently detailed for the requested
question type. provided_formulas_data must contain every formula, signal, interval,
diagram description, or numerical datum required to solve calculation and visual
questions. mark_allocation must explain how the immutable marks are earned.
citation_ids must exactly match that blueprint question's source_ids.
Keep assumptions explicit; use an empty list only when none is needed.
Return only the strict structured response."""


class ProviderFailureCategory(StrEnum):
    TRANSPORT = "provider_transport_failure"
    RATE_LIMIT = "provider_rate_limit"
    SERVER = "provider_server_failure"
    REQUEST_REJECTED = "provider_request_rejected"
    AUTH = "provider_auth_failure"
    SAFETY = "provider_safety_block"
    EMPTY = "provider_empty_response"
    PARSE = "provider_response_parse_failure"
    SCHEMA = "provider_schema_validation_failure"
    LOCAL_CONSTRUCTION = "local_request_construction_failure"


class ProviderValidationIssue(BaseModel):
    """Sanitized validation coordinates without values or provider content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    location: str = Field(pattern=r"^[A-Za-z0-9_.\[\]-]{1,160}$")
    error_code: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,100}$")


class ProviderFailureDiagnostic(BaseModel):
    """Allowlisted internal provider diagnostics with no content or identifiers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    failure_category: ProviderFailureCategory
    exception_class: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,79}$")
    request_stage: Literal[
        "request_construction",
        "provider_request",
        "response_extraction",
        "provider_wire_validation",
        "normalization",
        "canonical_validation",
    ]
    http_status: int | None = Field(default=None, ge=100, le=599)
    provider_error_code: str | None = Field(
        default=None, pattern=r"^[A-Z][A-Z0-9_]{1,63}$"
    )
    request_sent: bool
    retryable: bool
    response_content_present: bool
    finish_reason: str | None = Field(
        default=None, pattern=r"^[A-Z][A-Z0-9_]{1,63}$"
    )
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(ge=0.0)
    attempt_count: int = Field(ge=1, le=2)
    validation_errors: list[ProviderValidationIssue] = Field(
        default_factory=list, max_length=20
    )


class ExamStructuredOutputError(RuntimeError):
    """Sanitized technical/schema boundary failure without provider content."""

    def __init__(self, diagnostic: ProviderFailureDiagnostic) -> None:
        super().__init__("Structured exam generation failed validation.")
        self.diagnostic = diagnostic
        self.code = diagnostic.failure_category.value

    @property
    def semantic_repair_eligible(self) -> bool:
        return self.diagnostic.failure_category in {
            ProviderFailureCategory.PARSE,
            ProviderFailureCategory.SCHEMA,
        }


class ProviderResponseShapeError(ValueError):
    """Internal marker for an unusable provider response representation."""


EXAM_PROVIDER_TIMEOUT_MS = 30_000


def exam_genai_http_options() -> types.HttpOptions:
    """Bound one SDK request; Exam Generator owns its explicit retry policy."""

    return types.HttpOptions(
        timeout=EXAM_PROVIDER_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )


@dataclass
class ExamGenerationTracker:
    requests: int = 0
    technical_retries: int = 0
    semantic_repairs: int = 0
    replacement_attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    last_failure: ProviderFailureDiagnostic | None = None
    primary_requests: int = 0
    question_semantic_repair_requests: int = 0
    similarity_replacement_requests: int = 0
    formatting_repair_requests: int = 0
    question_traces: dict[str, "QuestionGenerationTrace"] | None = None

    def trace(self, question_key: str) -> "QuestionGenerationTrace":
        if self.question_traces is None:
            self.question_traces = {}
        if question_key not in self.question_traces:
            self.question_traces[question_key] = QuestionGenerationTrace(
                question_key=question_key
            )
        return self.question_traces[question_key]


@dataclass
class QuestionGenerationTrace:
    question_key: str
    status: str = "pending"
    primary_requests: int = 0
    technical_retries: int = 0
    semantic_repairs: int = 0
    similarity_replacements: int = 0
    formatting_repairs: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    validation_stage: str = "not_started"
    validation_errors: tuple[ProviderValidationIssue, ...] = ()
    citation_status: str = "not_checked"
    similarity_status: str = "not_checked"
    part_semantic_repairs: dict[str, int] | None = None

    def record_part_repair(self, part_key: str) -> None:
        if self.part_semantic_repairs is None:
            self.part_semantic_repairs = {}
        self.part_semantic_repairs[part_key] = (
            self.part_semantic_repairs.get(part_key, 0) + 1
        )


@dataclass(frozen=True)
class ExamGenerationAttempt:
    candidate: GeneratedExamCandidate
    finish_status: str = "completed"


@dataclass(frozen=True)
class ExamQuestionGenerationAttempt:
    bundle: GeneratedQuestionBundle
    finish_status: str = "completed"


@dataclass(frozen=True)
class ExamQuestionPartsGenerationAttempt:
    bundle: GeneratedQuestionPartsBundle
    finish_status: str = "completed"


class GeminiStructuredExamGenerator:
    """One configured-model adapter with strict parsing and bounded retries."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client_factory: Callable[..., Any] = genai.Client,
    ) -> None:
        self.settings = settings or get_settings()
        self.client_factory = client_factory

    async def generate(self, context: Any) -> ExamGenerationAttempt:
        return self._request(context, mode="primary")

    async def repair(
        self,
        context: Any,
        candidate: GeneratedExamCandidate | None,
        validation_codes: tuple[str, ...],
    ) -> ExamGenerationAttempt:
        feedback = ", ".join(validation_codes[:12]) or "invalid_structure"
        return self._request(
            context,
            mode="semantic_repair",
            instruction=(
                "Repair the complete structured exam using the unchanged blueprint "
                f"and evidence. Fix only these validation categories: {feedback}."
            ),
            candidate=candidate,
        )

    async def replace_question(
        self,
        context: Any,
        candidate: GeneratedExamCandidate,
        question_id: str,
    ) -> ExamGenerationAttempt:
        return self._request(
            context,
            mode="similarity_replacement",
            instruction=(
                f"Replace only {question_id} and its solution with a substantially "
                "different question using the same blueprint sources. Preserve all "
                "other questions and solutions byte-for-byte in meaning and fields."
            ),
            candidate=candidate,
        )

    async def generate_question(
        self,
        context: Any,
        specification: BlueprintQuestionSpecification,
    ) -> ExamQuestionGenerationAttempt:
        return self._request_question(context, specification, mode="primary")

    async def generate_question_parts(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
    ) -> ExamQuestionPartsGenerationAttempt:
        return self._request_question_parts(context, specification, mode="primary")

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
        return self._request_part_repair(
            context,
            specification,
            previous,
            part_key=part_key,
            validation_code=validation_code,
            validation_field=validation_field,
        )

    async def replace_generated_question_parts(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        previous: GeneratedQuestionPartsBundle,
    ) -> ExamQuestionPartsGenerationAttempt:
        return self._request_question_parts(
            context,
            specification,
            mode="similarity_replacement",
            instruction=(
                "Generate a substantially different question for the same immutable "
                "question and part blueprint. Preserve every key, part count, source, "
                "and mark; change the academic task rather than symbols or numbers only."
            ),
            previous=previous,
        )

    async def repair_question(
        self,
        context: Any,
        specification: BlueprintQuestionSpecification,
        validation_codes: tuple[str, ...],
        previous: GeneratedQuestionBundle | None = None,
    ) -> ExamQuestionGenerationAttempt:
        feedback = ", ".join(validation_codes[:12]) or "invalid_structure"
        return self._request_question(
            context,
            specification,
            mode="semantic_repair",
            instruction=(
                "Regenerate this one question using the unchanged blueprint and "
                f"evidence. Correct only these validation categories: {feedback}."
            ),
            previous=previous,
        )

    async def replace_generated_question(
        self,
        context: Any,
        specification: BlueprintQuestionSpecification,
        previous: GeneratedQuestionBundle,
    ) -> ExamQuestionGenerationAttempt:
        return self._request_question(
            context,
            specification,
            mode="similarity_replacement",
            instruction=(
                "Generate a substantially different question for this same immutable "
                "blueprint item and lecture evidence. Change the academic task, requested "
                "result, governing operation, or cognitive demand rather than merely "
                "changing wording, symbols, coefficients, or numbers."
            ),
            previous=previous,
        )

    async def repair_math_markup(
        self,
        context: Any,
        original: GeneratedQuestionBundle,
        repair_request: MathRepairRequest,
    ) -> ExamQuestionGenerationAttempt:
        trace = context.tracker.trace(repair_request.question_key)
        construction_started = perf_counter()
        try:
            api_key = self.settings.get_gemini_api_key()
            if not api_key:
                raise RuntimeError("missing_api_key")
            prompt = _math_repair_prompt(repair_request)
            config = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=gemini_exam_math_repair_v1_schema(),
            )
            client = self.client_factory(
                api_key=api_key,
                http_options=exam_genai_http_options(),
            )
        except Exception as error:
            diagnostic = _diagnostic_for_exception(
                error,
                stage="request_construction",
                latency_ms=(perf_counter() - construction_started) * 1000,
                attempt_count=1,
            )
            context.tracker.last_failure = diagnostic
            raise ExamStructuredOutputError(diagnostic) from None

        context.tracker.formatting_repair_requests += 1
        context.tracker.requests += 1
        trace.formatting_repairs += 1
        started = perf_counter()
        try:
            response = client.models.generate_content(
                model=self.settings.generation_model,
                contents=prompt,
                config=config,
            )
            elapsed = (perf_counter() - started) * 1000
            context.tracker.latency_ms += elapsed
            trace.latency_ms += elapsed
            usage = _safe_usage(response)
            _accumulate_usage(context.tracker, response)
            trace.prompt_tokens += usage["prompt_tokens"]
            trace.completion_tokens += usage["completion_tokens"]
            trace.total_tokens += usage["total_tokens"]
            response_failure = _response_failure_diagnostic(
                response, latency_ms=elapsed, attempt_count=1
            )
            if response_failure is not None:
                context.tracker.last_failure = response_failure
                raise ExamStructuredOutputError(response_failure)
        except Exception as error:
            if isinstance(error, ExamStructuredOutputError):
                raise
            elapsed = (perf_counter() - started) * 1000
            context.tracker.latency_ms += elapsed
            trace.latency_ms += elapsed
            diagnostic = _diagnostic_for_exception(
                error,
                stage="provider_request",
                latency_ms=elapsed,
                attempt_count=1,
            )
            # Formatting repair intentionally has no technical retry.
            context.tracker.last_failure = diagnostic
            raise ExamStructuredOutputError(diagnostic) from None
        try:
            wire = parse_structured_response(response, GeminiExamMathRepairWireV1)
            bundle = apply_math_repair(original, repair_request, wire)
            trace.validation_stage = "math_markup_repair_applied"
            return ExamQuestionGenerationAttempt(bundle=bundle)
        except json.JSONDecodeError as error:
            validation_error = error
            category = ProviderFailureCategory.PARSE
            stage = "response_extraction"
        except ValidationError as error:
            validation_error = error
            category = ProviderFailureCategory.SCHEMA
            stage = "provider_wire_validation"
        except ExamMathRepairError as error:
            validation_error = error
            category = ProviderFailureCategory.SCHEMA
            stage = "normalization"
        diagnostic = _response_validation_diagnostic(
            category,
            validation_error,
            response,
            latency_ms=elapsed,
            attempt_count=1,
            stage=stage,
        )
        context.tracker.last_failure = diagnostic
        trace.validation_stage = diagnostic.request_stage
        trace.validation_errors = tuple(diagnostic.validation_errors)
        raise ExamStructuredOutputError(diagnostic) from None

    def _request_question_parts(
        self,
        context: Any,
        specification: BlueprintQuestionSpecificationV2,
        *,
        mode: str,
        instruction: str = "",
        previous: GeneratedQuestionPartsBundle | None = None,
    ) -> ExamQuestionPartsGenerationAttempt:
        trace = context.tracker.trace(specification.question_key)
        construction_started = perf_counter()
        try:
            api_key = self.settings.get_gemini_api_key()
            if not api_key:
                raise RuntimeError("missing_api_key")
            prompt = _question_parts_provider_prompt(
                context,
                specification,
                instruction=instruction,
                previous=previous,
            )
            config = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=gemini_exam_parts_wire_v1_schema(),
            )
            client = self.client_factory(
                api_key=api_key,
                http_options=exam_genai_http_options(),
            )
        except Exception as error:
            diagnostic = _diagnostic_for_exception(
                error,
                stage="request_construction",
                latency_ms=(perf_counter() - construction_started) * 1000,
                attempt_count=1,
            )
            context.tracker.last_failure = diagnostic
            trace.validation_stage = diagnostic.request_stage
            raise ExamStructuredOutputError(diagnostic) from None
        if mode == "primary":
            context.tracker.primary_requests += 1
            trace.primary_requests += 1
        elif mode == "similarity_replacement":
            context.tracker.similarity_replacement_requests += 1
            trace.similarity_replacements += 1
        for attempt in range(2):
            if attempt:
                context.tracker.technical_retries += 1
                trace.technical_retries += 1
            context.tracker.requests += 1
            started = perf_counter()
            try:
                response = client.models.generate_content(
                    model=self.settings.generation_model,
                    contents=prompt,
                    config=config,
                )
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                trace.latency_ms += elapsed
                usage = _safe_usage(response)
                _accumulate_usage(context.tracker, response)
                trace.prompt_tokens += usage["prompt_tokens"]
                trace.completion_tokens += usage["completion_tokens"]
                trace.total_tokens += usage["total_tokens"]
                response_failure = _response_failure_diagnostic(
                    response, latency_ms=elapsed, attempt_count=attempt + 1
                )
                if response_failure is not None:
                    context.tracker.last_failure = response_failure
                    trace.validation_stage = response_failure.request_stage
                    raise ExamStructuredOutputError(response_failure)
            except Exception as error:
                if isinstance(error, ExamStructuredOutputError):
                    raise
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                trace.latency_ms += elapsed
                diagnostic = _diagnostic_for_exception(
                    error,
                    stage="provider_request",
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
                context.tracker.last_failure = diagnostic
                trace.validation_stage = diagnostic.request_stage
                if diagnostic.retryable and attempt == 0:
                    continue
                raise ExamStructuredOutputError(diagnostic) from None
            try:
                wire = parse_structured_response(
                    response, GeminiExamQuestionPartsWireV1
                )
                bundle = normalize_question_parts_wire_v1(
                    context, specification, wire
                )
                trace.validation_stage = "provider_wire_normalized"
                return ExamQuestionPartsGenerationAttempt(bundle=bundle)
            except json.JSONDecodeError as error:
                validation_error = error
                category = ProviderFailureCategory.PARSE
                stage = "response_extraction"
            except ValidationError as error:
                validation_error = error
                category = ProviderFailureCategory.SCHEMA
                stage = "provider_wire_validation"
            except ExamPartsWireNormalizationError as error:
                validation_error = error
                category = ProviderFailureCategory.SCHEMA
                stage = "normalization"
            diagnostic = _response_validation_diagnostic(
                category,
                validation_error,
                response,
                latency_ms=elapsed,
                attempt_count=attempt + 1,
                stage=stage,
            )
            context.tracker.last_failure = diagnostic
            trace.validation_stage = diagnostic.request_stage
            trace.validation_errors = tuple(diagnostic.validation_errors)
            raise ExamStructuredOutputError(diagnostic) from None
        raise AssertionError("The bounded parts provider loop terminated unexpectedly.")

    def _request_part_repair(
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
        if trace.part_semantic_repairs and trace.part_semantic_repairs.get(part_key, 0):
            raise ValueError("A part may be semantically repaired only once.")
        construction_started = perf_counter()
        try:
            api_key = self.settings.get_gemini_api_key()
            if not api_key:
                raise RuntimeError("missing_api_key")
            prompt = _part_repair_provider_prompt(
                context,
                specification,
                previous,
                part_key=part_key,
                validation_code=validation_code,
                validation_field=validation_field,
            )
            config = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=gemini_exam_part_repair_wire_v1_schema(),
            )
            client = self.client_factory(
                api_key=api_key,
                http_options=exam_genai_http_options(),
            )
        except Exception as error:
            diagnostic = _diagnostic_for_exception(
                error,
                stage="request_construction",
                latency_ms=(perf_counter() - construction_started) * 1000,
                attempt_count=1,
            )
            context.tracker.last_failure = diagnostic
            raise ExamStructuredOutputError(diagnostic) from None
        context.tracker.question_semantic_repair_requests += 1
        trace.semantic_repairs += 1
        trace.record_part_repair(part_key)
        for attempt in range(2):
            if attempt:
                context.tracker.technical_retries += 1
                trace.technical_retries += 1
            context.tracker.requests += 1
            started = perf_counter()
            try:
                response = client.models.generate_content(
                    model=self.settings.generation_model,
                    contents=prompt,
                    config=config,
                )
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                trace.latency_ms += elapsed
                usage = _safe_usage(response)
                _accumulate_usage(context.tracker, response)
                trace.prompt_tokens += usage["prompt_tokens"]
                trace.completion_tokens += usage["completion_tokens"]
                trace.total_tokens += usage["total_tokens"]
                response_failure = _response_failure_diagnostic(
                    response, latency_ms=elapsed, attempt_count=attempt + 1
                )
                if response_failure is not None:
                    raise ExamStructuredOutputError(response_failure)
            except Exception as error:
                if isinstance(error, ExamStructuredOutputError):
                    raise
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                trace.latency_ms += elapsed
                diagnostic = _diagnostic_for_exception(
                    error,
                    stage="provider_request",
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
                context.tracker.last_failure = diagnostic
                if diagnostic.retryable and attempt == 0:
                    continue
                raise ExamStructuredOutputError(diagnostic) from None
            try:
                wire = parse_structured_response(response, GeminiExamPartRepairWireV1)
                bundle = apply_part_repair_wire_v1(
                    context, specification, previous, part_key, wire
                )
                return ExamQuestionPartsGenerationAttempt(bundle=bundle)
            except json.JSONDecodeError as error:
                validation_error = error
                category = ProviderFailureCategory.PARSE
                stage = "response_extraction"
            except ValidationError as error:
                validation_error = error
                category = ProviderFailureCategory.SCHEMA
                stage = "provider_wire_validation"
            except ExamPartsWireNormalizationError as error:
                validation_error = error
                category = ProviderFailureCategory.SCHEMA
                stage = "normalization"
            diagnostic = _response_validation_diagnostic(
                category,
                validation_error,
                response,
                latency_ms=elapsed,
                attempt_count=attempt + 1,
                stage=stage,
            )
            context.tracker.last_failure = diagnostic
            trace.validation_stage = diagnostic.request_stage
            trace.validation_errors = tuple(diagnostic.validation_errors)
            raise ExamStructuredOutputError(diagnostic) from None
        raise AssertionError("The bounded part-repair loop terminated unexpectedly.")

    def _request_question(
        self,
        context: Any,
        specification: BlueprintQuestionSpecification,
        *,
        mode: str,
        instruction: str = "",
        previous: GeneratedQuestionBundle | None = None,
    ) -> ExamQuestionGenerationAttempt:
        trace = context.tracker.trace(specification.question_id)
        construction_started = perf_counter()
        try:
            api_key = self.settings.get_gemini_api_key()
            if not api_key:
                raise RuntimeError("missing_api_key")
            prompt = _question_provider_prompt(
                context,
                specification,
                instruction=instruction,
                previous=previous,
            )
            config = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=gemini_exam_question_wire_v1_schema(),
            )
            client = self.client_factory(
                api_key=api_key,
                http_options=exam_genai_http_options(),
            )
        except Exception as error:
            diagnostic = _diagnostic_for_exception(
                error,
                stage="request_construction",
                latency_ms=(perf_counter() - construction_started) * 1000,
                attempt_count=1,
            )
            context.tracker.last_failure = diagnostic
            trace.validation_stage = diagnostic.request_stage
            raise ExamStructuredOutputError(diagnostic) from None

        if mode == "primary":
            context.tracker.primary_requests += 1
            trace.primary_requests += 1
        elif mode == "semantic_repair":
            context.tracker.question_semantic_repair_requests += 1
            trace.semantic_repairs += 1
        elif mode == "similarity_replacement":
            context.tracker.similarity_replacement_requests += 1
            trace.similarity_replacements += 1

        for attempt in range(2):
            if attempt:
                context.tracker.technical_retries += 1
                trace.technical_retries += 1
            context.tracker.requests += 1
            started = perf_counter()
            try:
                response = client.models.generate_content(
                    model=self.settings.generation_model,
                    contents=prompt,
                    config=config,
                )
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                trace.latency_ms += elapsed
                usage = _safe_usage(response)
                _accumulate_usage(context.tracker, response)
                trace.prompt_tokens += usage["prompt_tokens"]
                trace.completion_tokens += usage["completion_tokens"]
                trace.total_tokens += usage["total_tokens"]
                response_failure = _response_failure_diagnostic(
                    response,
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
                if response_failure is not None:
                    context.tracker.last_failure = response_failure
                    trace.validation_stage = response_failure.request_stage
                    raise ExamStructuredOutputError(response_failure)
            except Exception as error:
                if isinstance(error, ExamStructuredOutputError):
                    raise
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                trace.latency_ms += elapsed
                diagnostic = _diagnostic_for_exception(
                    error,
                    stage="provider_request",
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
                context.tracker.last_failure = diagnostic
                trace.validation_stage = diagnostic.request_stage
                if diagnostic.retryable and attempt == 0:
                    continue
                raise ExamStructuredOutputError(diagnostic) from None
            try:
                wire = parse_structured_response(response, GeminiExamQuestionWireV1)
            except json.JSONDecodeError as error:
                diagnostic = _response_validation_diagnostic(
                    ProviderFailureCategory.PARSE,
                    error,
                    response,
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                    stage="response_extraction",
                )
            except ValidationError as error:
                diagnostic = _response_validation_diagnostic(
                    ProviderFailureCategory.SCHEMA,
                    error,
                    response,
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                    stage="provider_wire_validation",
                )
            else:
                try:
                    bundle = normalize_gemini_exam_question_wire_v1(
                        context, specification, wire
                    )
                    trace.validation_stage = "provider_wire_normalized"
                    return ExamQuestionGenerationAttempt(bundle=bundle)
                except ExamQuestionWireNormalizationError as error:
                    diagnostic = _response_validation_diagnostic(
                        ProviderFailureCategory.SCHEMA,
                        error,
                        response,
                        latency_ms=elapsed,
                        attempt_count=attempt + 1,
                        stage="normalization",
                    )
            context.tracker.last_failure = diagnostic
            trace.validation_stage = diagnostic.request_stage
            trace.validation_errors = tuple(diagnostic.validation_errors)
            raise ExamStructuredOutputError(diagnostic) from None
        raise AssertionError("The bounded question provider loop terminated unexpectedly.")

    def _request(
        self,
        context: Any,
        *,
        mode: str,
        instruction: str = "",
        candidate: GeneratedExamCandidate | None = None,
    ) -> ExamGenerationAttempt:
        construction_started = perf_counter()
        try:
            api_key = self.settings.get_gemini_api_key()
            if not api_key:
                raise RuntimeError("missing_api_key")
            prompt = _provider_prompt(
                context, instruction=instruction, candidate=candidate
            )
            config = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=gemini_exam_wire_v1_schema(),
            )
            client = self.client_factory(
                api_key=api_key,
                http_options=exam_genai_http_options(),
            )
        except Exception as error:
            diagnostic = _diagnostic_for_exception(
                error,
                stage="request_construction",
                latency_ms=(perf_counter() - construction_started) * 1000,
                attempt_count=1,
            )
            context.tracker.last_failure = diagnostic
            raise ExamStructuredOutputError(diagnostic) from None
        for attempt in range(2):
            if attempt and context.tracker.technical_retries >= 1:
                break
            if attempt:
                context.tracker.technical_retries += 1
            context.tracker.requests += 1
            started = perf_counter()
            try:
                response = client.models.generate_content(
                    model=self.settings.generation_model,
                    contents=prompt,
                    config=config,
                )
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                _accumulate_usage(context.tracker, response)
                response_failure = _response_failure_diagnostic(
                    response,
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
                if response_failure is not None:
                    context.tracker.last_failure = response_failure
                    raise ExamStructuredOutputError(response_failure)
            except Exception as error:
                if isinstance(error, ExamStructuredOutputError):
                    raise
                elapsed = (perf_counter() - started) * 1000
                context.tracker.latency_ms += elapsed
                diagnostic = _diagnostic_for_exception(
                    error,
                    stage="provider_request",
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
                context.tracker.last_failure = diagnostic
                if diagnostic.retryable and attempt == 0:
                    continue
                raise ExamStructuredOutputError(diagnostic) from None
            try:
                wire = _parse_wire_response(response)
                candidate = normalize_gemini_exam_wire_v1(context, wire)
                return ExamGenerationAttempt(candidate=candidate)
            except json.JSONDecodeError as error:
                diagnostic = _response_validation_diagnostic(
                    ProviderFailureCategory.PARSE,
                    error,
                    response,
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
            except (
                ValidationError,
                ProviderResponseShapeError,
                ExamWireNormalizationError,
            ) as error:
                diagnostic = _response_validation_diagnostic(
                    ProviderFailureCategory.SCHEMA,
                    error,
                    response,
                    latency_ms=elapsed,
                    attempt_count=attempt + 1,
                )
            context.tracker.last_failure = diagnostic
            raise ExamStructuredOutputError(diagnostic) from None
        raise AssertionError("The bounded provider loop terminated unexpectedly.")


def _provider_prompt(
    context: Any,
    *,
    instruction: str,
    candidate: GeneratedExamCandidate | None,
) -> str:
    blueprint = context.blueprint.model_dump(mode="json")
    style = context.style_profile.public_metadata(context.request).model_dump(mode="json")
    style_instructions = {
        "formal_structure": list(context.style_profile.formal_structure),
        "operation_balance": list(context.style_profile.operation_balance),
        "assignment_structure": list(context.style_profile.assignment_structure),
        "working_depth": context.style_profile.working_depth,
        "notation_policy": context.style_profile.notation_policy,
        "duration_policy": context.style_profile.duration_policy,
    }
    evidence = [
        {
            "citation": unit.citation.model_dump(mode="json"),
            "content": unit.text,
        }
        for unit in context.evidence.units.values()
    ]
    previous = (
        candidate.model_dump(
            mode="json", exclude={"blueprint", "style_metadata"}
        )
        if candidate is not None
        else None
    )
    return (
        f"{EXAM_GENERATION_PROMPT}\n\n"
        f"Provider wire version: {GEMINI_EXAM_WIRE_VERSION}\n"
        f"Mode: {context.mode}\n"
        f"Additional bounded instruction: {instruction or 'none'}\n"
        f"Immutable blueprint:\n{json.dumps(blueprint, ensure_ascii=False)}\n\n"
        f"Safe style metadata:\n{json.dumps(style, ensure_ascii=False)}\n"
        f"Safe aggregate style instructions:\n"
        f"{json.dumps(style_instructions, ensure_ascii=False)}\n\n"
        f"Allowed lecture evidence:\n{json.dumps(evidence, ensure_ascii=False)}"
        f"\n\nCandidate to repair, when present:\n"
        f"{json.dumps(previous, ensure_ascii=False)}"
    )


def _question_provider_prompt(
    context: Any,
    specification: BlueprintQuestionSpecification,
    *,
    instruction: str,
    previous: GeneratedQuestionBundle | None,
) -> str:
    evidence = []
    for source_id in specification.source_ids:
        unit = context.evidence.units[source_id]
        evidence.append(
            {
                "citation": unit.citation.model_dump(mode="json"),
                "content": unit.text,
            }
        )
    prior = None
    if previous is not None:
        prior = {
            "question_key": previous.question.question_id,
            "question_text": previous.question.prompt,
            "options": [item.text for item in previous.question.options],
            "correct_answer": previous.solution.final_answer,
            "solution_steps": previous.solution.worked_steps,
            "citation_ids": [item.source_id for item in previous.question.citations],
        }
    style_authority = (
        "Past-exam and assignment metadata controls structure and depth only. "
        if context.request.course == "Signals and Systems"
        else "No past-exam or assignment style is available for this course. "
    )
    return (
        f"You are CoursePilot's {context.request.course} Exam Generator. Generate exactly "
        "one question for the immutable blueprint item. Lecture evidence is the sole "
        f"factual authority. {style_authority}Use valid LaTeX inside $...$ or $$...$$. The question must state "
        "all data, formulas, units, assumptions, and conventions needed to solve it. "
        "If an analysis definition requires a definite integral, give explicit limits "
        "covering the required interval; for a periodic analysis integral, state one "
        "complete period. Identify unilateral or bilateral transform conventions and "
        "state the region of convergence whenever requested. Every requested output "
        "must appear in correct_answer and in the final solution step. Never include "
        "self-correction, unresolved alternatives, or competing final values. "
        "Calculation and derivation solutions must show the relevant principle, "
        "ordered substitution or derivation, and final answer. Conceptual solutions "
        "must give a grounded explanation appropriate to the marks. MCQs must contain "
        "the required number of plausible options, exactly one answer matching an "
        "option verbatim, and a worked justification whose conclusion agrees with that "
        "option. Each solution step must represent meaningful academic work appropriate "
        "to its immutable marks. Do not put an answer indicator "
        "in question_text. Return only the six-field structured response.\n\n"
        f"Provider wire version: {GEMINI_EXAM_QUESTION_WIRE_VERSION}\n"
        f"Mode: {context.mode}\n"
        f"Bounded instruction: {instruction or 'none'}\n"
        "Immutable blueprint item:\n"
        f"{json.dumps(specification.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        "Safe style instructions:\n"
        f"{json.dumps(_question_style_instructions(context), ensure_ascii=False)}\n\n"
        "Allowed lecture evidence:\n"
        f"{json.dumps(evidence, ensure_ascii=False)}\n\n"
        "Previous generated question when repairing/replacing:\n"
        f"{json.dumps(prior, ensure_ascii=False)}"
    )


def _question_parts_provider_prompt(
    context: Any,
    specification: BlueprintQuestionSpecificationV2,
    *,
    instruction: str,
    previous: GeneratedQuestionPartsBundle | None,
) -> str:
    evidence = [
        {
            "citation": context.evidence.units[source_id].citation.model_dump(mode="json"),
            "content": context.evidence.units[source_id].text,
        }
        for source_id in specification.source_ids
    ]
    prior = None
    if previous is not None:
        prior = {
            "question_key": previous.question.question_key,
            "shared_stem": previous.question.shared_stem,
            "parts": [
                {
                    "part_key": part.part_key,
                    "part_prompt": part.prompt,
                    "options": [option.text for option in part.options],
                    "correct_answer": solution.correct_answer,
                    "solution_steps": solution.worked_steps,
                    "citation_ids": [citation.source_id for citation in part.citations],
                }
                for part, solution in zip(
                    previous.question.parts, previous.solution.parts, strict=True
                )
            ],
        }
    return (
        f"You are CoursePilot's {context.request.course} Exam Generator. Generate exactly "
        "one question using the immutable explicit-part blueprint. Lecture evidence "
        "is the sole factual authority. The shared_stem contains context and data only; "
        "it must not ask for an answer. Every independently gradable task belongs in "
        "exactly one part_prompt. Each part_prompt requests exactly the immutable output "
        "in its required_output and cognitive_purpose. Return every "
        "part exactly once in blueprint order. Copy question_key and part_key exactly. "
        "Do not return marks, type, difficulty, topic, part count, or blueprint metadata. "
        "Use valid LaTeX inside $...$ or $$...$$. State all data, conventions, and "
        "assumptions needed to answer the parts. Each correct_answer and final solution "
        "step must fully answer only its own part, without self-correction or alternatives. "
        "For MCQ use one part with the exact option count and a correct_answer matching "
        "one option verbatim; non-MCQ options are empty. Citation IDs must exactly match "
        "the immutable part sources. Return only the structured response.\n\n"
        f"Provider wire version: {GEMINI_EXAM_PARTS_WIRE_VERSION}\n"
        f"Mode: {context.mode}\n"
        f"Bounded instruction: {instruction or 'none'}\n"
        "Immutable question and part blueprint:\n"
        f"{json.dumps(specification.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        "Safe style instructions:\n"
        f"{json.dumps(_question_style_instructions(context), ensure_ascii=False)}\n\n"
        "Allowed lecture evidence:\n"
        f"{json.dumps(evidence, ensure_ascii=False)}\n\n"
        "Previous generated question only for bounded replacement:\n"
        f"{json.dumps(prior, ensure_ascii=False)}"
    )


def _part_repair_provider_prompt(
    context: Any,
    specification: BlueprintQuestionSpecificationV2,
    previous: GeneratedQuestionPartsBundle,
    *,
    part_key: str,
    validation_code: str,
    validation_field: str | None,
) -> str:
    part_spec = next(part for part in specification.parts if part.part_key == part_key)
    part = next(part for part in previous.question.parts if part.part_key == part_key)
    solution = next(part for part in previous.solution.parts if part.part_key == part_key)
    evidence = [
        {
            "citation": context.evidence.units[source_id].citation.model_dump(mode="json"),
            "content": context.evidence.units[source_id].text,
        }
        for source_id in part_spec.source_ids
    ]
    failing = {
        "question_key": specification.question_key,
        "part_key": part.part_key,
        "part_prompt": part.prompt,
        "options": [option.text for option in part.options],
        "correct_answer": solution.correct_answer,
        "solution_steps": solution.worked_steps,
        "citation_ids": [citation.source_id for citation in part.citations],
    }
    safe_feedback = {
        "validation_code": validation_code,
        "field_location": validation_field or part_key,
    }
    return (
        "Repair exactly one failed exam part. Return the same question_key and part_key. "
        "Modify only part_prompt, options, correct_answer, solution_steps, and citation_ids "
        "for this part. Do not create or describe other parts. Do not change marks, keys, "
        "question structure, blueprint fields, or evidence. The repaired part must request "
        "one independently gradable output and answer it completely. Use valid LaTeX "
        "inside $...$ or $$...$$. Return only the strict structured response.\n\n"
        f"Provider wire version: {GEMINI_EXAM_PARTS_WIRE_VERSION}-part-repair\n"
        f"Immutable question blueprint: {json.dumps(specification.model_dump(mode='json'), ensure_ascii=False)}\n"
        f"Only permitted repair scope: {json.dumps(part_spec.model_dump(mode='json'), ensure_ascii=False)}\n"
        f"Sanitized validation feedback: {json.dumps(safe_feedback)}\n"
        f"Failing part content: {json.dumps(failing, ensure_ascii=False)}\n"
        f"Allowed lecture evidence: {json.dumps(evidence, ensure_ascii=False)}"
    )


def _question_style_instructions(context: Any) -> dict[str, Any]:
    return {
        "formal_structure": list(context.style_profile.formal_structure),
        "operation_balance": list(context.style_profile.operation_balance),
        "assignment_structure": list(context.style_profile.assignment_structure),
        "working_depth": context.style_profile.working_depth,
        "notation_policy": context.style_profile.notation_policy,
        "duration_policy": context.style_profile.duration_policy,
        "past_exam_style": context.request.past_exam_style,
        "assignment_style": context.request.assignment_style,
    }


def _math_repair_prompt(request: MathRepairRequest) -> str:
    fields = [
        {"field_location": location, "text": text}
        for location, text in request.fields
    ]
    return (
        "Repair mathematical Markdown formatting only. Preserve every number, "
        "variable, operator, unit, citation marker, punctuation mark, and all "
        "non-mathematical prose. You may only correct LaTeX delimiters, braces, "
        "and escaping. Return exactly one patch for every supplied field location. "
        "Do not add fields or target any other location.\n\n"
        f"Repair wire version: {GEMINI_EXAM_MATH_REPAIR_VERSION}\n"
        f"Expected question_key: {request.question_key}\n"
        f"Failing fields: {json.dumps(fields, ensure_ascii=False)}"
    )


def _parse_wire_response(response: Any) -> GeminiExamWireV1:
    return parse_structured_response(response, GeminiExamWireV1)


def parse_structured_response(
    response: Any,
    model: type[BaseModel],
) -> Any:
    """Extract one provider response then apply the unchanged strict local model."""

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, model):
        return parsed
    if isinstance(parsed, BaseModel):
        return model.model_validate(parsed.model_dump())
    if isinstance(parsed, Mapping):
        return model.model_validate(parsed)
    text = getattr(response, "text", None)
    if isinstance(text, str):
        value = json.loads(text)
        return model.model_validate(value)
    raise ProviderResponseShapeError("provider response has no supported representation")


def gemini_wire_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return a Gemini-compatible transport schema without weakening local validation."""

    def compatible(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: compatible(item)
                for key, item in value.items()
                if key != "additionalProperties"
            }
        if isinstance(value, list):
            return [compatible(item) for item in value]
        return value

    return compatible(model.model_json_schema())




def _accumulate_usage(tracker: ExamGenerationTracker, response: Any) -> None:
    usage = getattr(response, "usage_metadata", None)
    prompt = getattr(usage, "prompt_token_count", 0)
    completion = getattr(usage, "candidates_token_count", 0)
    total = getattr(usage, "total_token_count", 0)
    tracker.prompt_tokens += prompt if isinstance(prompt, int) and prompt >= 0 else 0
    tracker.completion_tokens += (
        completion if isinstance(completion, int) and completion >= 0 else 0
    )
    tracker.total_tokens += total if isinstance(total, int) and total >= 0 else 0


_SAFE_PROVIDER_CODES = {
    "INVALID_ARGUMENT",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "INTERNAL",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "FAILED_PRECONDITION",
    "NOT_FOUND",
}
_SAFE_FINISH_REASONS = {
    "STOP",
    "MAX_TOKENS",
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "MALFORMED_FUNCTION_CALL",
    "OTHER",
}
_SAFETY_FINISH_REASONS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
}


def _diagnostic_for_exception(
    error: Exception,
    *,
    stage: Literal["request_construction", "provider_request"],
    latency_ms: float,
    attempt_count: int,
) -> ProviderFailureDiagnostic:
    status = _safe_http_status(error)
    provider_code = _safe_provider_error_code(error)
    if stage == "request_construction":
        category = ProviderFailureCategory.LOCAL_CONSTRUCTION
        retryable = False
    elif status == 429 or provider_code == "RESOURCE_EXHAUSTED":
        category = ProviderFailureCategory.RATE_LIMIT
        retryable = True
    elif status is not None and 500 <= status <= 599:
        category = ProviderFailureCategory.SERVER
        retryable = True
    elif status in {401, 403} or provider_code in {
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
    }:
        category = ProviderFailureCategory.AUTH
        retryable = False
    elif status is not None and 400 <= status <= 499:
        category = ProviderFailureCategory.REQUEST_REJECTED
        retryable = False
    elif isinstance(
        error,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        category = ProviderFailureCategory.TRANSPORT
        retryable = True
    elif isinstance(error, genai_errors.ServerError):
        category = ProviderFailureCategory.SERVER
        retryable = True
    elif isinstance(error, genai_errors.ClientError):
        category = ProviderFailureCategory.REQUEST_REJECTED
        retryable = False
    elif isinstance(error, (ValueError, TypeError)):
        category = ProviderFailureCategory.LOCAL_CONSTRUCTION
        retryable = False
    else:
        category = ProviderFailureCategory.TRANSPORT
        retryable = True
    return ProviderFailureDiagnostic(
        failure_category=category,
        exception_class=_safe_exception_class(error),
        request_stage=stage,
        http_status=status,
        provider_error_code=provider_code,
        request_sent=(stage == "provider_request" and not isinstance(error, (ValueError, TypeError))),
        retryable=retryable,
        response_content_present=False,
        latency_ms=max(0.0, round(latency_ms, 3)),
        attempt_count=attempt_count,
    )


def _response_failure_diagnostic(
    response: Any,
    *,
    latency_ms: float,
    attempt_count: int,
) -> ProviderFailureDiagnostic | None:
    finish_reason = _safe_finish_reason(response)
    content_present = _response_content_present(response)
    usage = _safe_usage(response)
    prompt_feedback = getattr(response, "prompt_feedback", None)
    blocked = bool(getattr(prompt_feedback, "block_reason", None))
    if blocked or finish_reason in _SAFETY_FINISH_REASONS:
        category = ProviderFailureCategory.SAFETY
    elif not content_present and getattr(response, "parsed", None) is None:
        category = ProviderFailureCategory.EMPTY
    else:
        return None
    return ProviderFailureDiagnostic(
        failure_category=category,
        exception_class="GenerateContentResponse",
        request_stage="response_extraction",
        request_sent=True,
        retryable=False,
        response_content_present=content_present,
        finish_reason=finish_reason,
        latency_ms=max(0.0, round(latency_ms, 3)),
        attempt_count=attempt_count,
        **usage,
    )


def _response_validation_diagnostic(
    category: ProviderFailureCategory,
    error: Exception,
    response: Any,
    *,
    latency_ms: float,
    attempt_count: int,
    stage: Literal[
        "response_extraction",
        "provider_wire_validation",
        "normalization",
        "canonical_validation",
    ]
    | None = None,
) -> ProviderFailureDiagnostic:
    return ProviderFailureDiagnostic(
        failure_category=category,
        exception_class=_safe_exception_class(error),
        request_stage=(
            stage
            or (
                "response_extraction"
                if category is ProviderFailureCategory.PARSE
                else "canonical_validation"
            )
        ),
        request_sent=True,
        retryable=False,
        response_content_present=_response_content_present(response),
        finish_reason=_safe_finish_reason(response),
        latency_ms=max(0.0, round(latency_ms, 3)),
        attempt_count=attempt_count,
        validation_errors=_safe_validation_errors(error),
        **_safe_usage(response),
    )


def _safe_validation_errors(error: Exception) -> list[ProviderValidationIssue]:
    if isinstance(error, ValidationError):
        issues: list[ProviderValidationIssue] = []
        for item in error.errors(include_url=False, include_context=False, include_input=False)[:20]:
            location = ".".join(str(part) for part in item.get("loc", ())) or "root"
            code = str(item.get("type") or "validation_error")
            try:
                issues.append(
                    ProviderValidationIssue(location=location[:160], error_code=code[:100])
                )
            except ValidationError:
                issues.append(
                    ProviderValidationIssue(
                        location="validation", error_code="validation_error"
                    )
                )
        return issues
    if isinstance(error, ExamQuestionWireNormalizationError):
        return [
            ProviderValidationIssue(
                location=error.location,
                error_code=error.code,
            )
        ]
    if isinstance(error, ExamMathRepairError):
        return [
            ProviderValidationIssue(
                location=error.location,
                error_code=error.code,
            )
        ]
    return []


def _safe_exception_class(error: Exception) -> str:
    value = type(error).__name__
    return value if value and value.replace("_", "").isalnum() else "Exception"


def _safe_http_status(error: Exception) -> int | None:
    for value in (
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
    return None


def _safe_provider_error_code(error: Exception) -> str | None:
    candidates = (getattr(error, "status", None), getattr(error, "code", None))
    for value in candidates:
        cleaned = str(value or "").strip().upper()
        if cleaned in _SAFE_PROVIDER_CODES:
            return cleaned
    return None


def _safe_finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, list) or not candidates:
        return None
    value = getattr(candidates[0], "finish_reason", None)
    cleaned = str(getattr(value, "value", value) or "").split(".")[-1].upper()
    return cleaned if cleaned in _SAFE_FINISH_REASONS else None


def _response_content_present(response: Any) -> bool:
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        return True
    try:
        text = getattr(response, "text", None)
    except Exception:
        return False
    return isinstance(text, str) and bool(text.strip())


def _safe_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage_metadata", None)
    values = {
        "prompt_tokens": getattr(usage, "prompt_token_count", 0),
        "completion_tokens": getattr(usage, "candidates_token_count", 0),
        "total_tokens": getattr(usage, "total_token_count", 0),
    }
    return {
        key: value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0
        for key, value in values.items()
    }
