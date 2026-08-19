"""Grounded course-isolated Exam Generator orchestration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
from time import perf_counter
from typing import Callable, Protocol
from uuid import uuid4

from app.exam_blueprint import build_exam_blueprint
from app.exam_parts_blueprint import build_exam_parts_blueprint
from app.exam_parts_contracts import (
    BlueprintQuestionSpecificationV2,
    ExamBlueprintV2,
    GeneratedExamCandidateV2,
)
from app.exam_parts_validation import (
    SharedStemNormalizationError,
    normalize_shared_stem_task,
    validate_parts_candidate,
    validate_parts_question_bundle,
)
from app.exam_parts_wire import (
    GeneratedQuestionPartsBundle,
    assemble_parts_candidate,
)
from app.core.config import Settings, get_settings
from app.exam_contracts import (
    BlueprintQuestionSpecification,
    ExamActivity,
    ExamArtifactMetadata,
    ExamBlueprint,
    ExamRejectionDiagnostic,
    ExamRequest,
    ExamRunDiagnostics,
    GeneratedExamCandidate,
    SIGNALS_COURSE,
)
from app.exam_artifacts import (
    AnswerKeyResponse,
    CanonicalExamRecord,
    ExamGenerationResponse,
    StudentExamResponse,
)
from app.exam_generation import (
    ExamGenerationAttempt,
    ExamGenerationTracker,
    ExamStructuredOutputError,
    GeminiStructuredExamGenerator,
    ProviderValidationIssue,
)
from app.exam_provider_factory import (
    ExamProviderConfigurationError,
    build_exam_structured_generator,
)
from app.exam_question_wire import (
    GeneratedQuestionBundle,
    assemble_exam_candidate,
)
from app.exam_math_repair import build_math_repair_request
from app.exam_pdf_contracts import RenderedPdf
from app.exam_repository import (
    ExamArtifactNotFound,
    ExamArtifactRepository,
    ExamPdfUnavailable,
    InMemoryExamArtifactRepository,
    StoredExamArtifacts,
)
from app.exam_retrieval import (
    ExamEvidenceBundle,
    ExamEvidenceUnavailable,
    ProductionCourseEvidenceLoader,
)
from app.exam_similarity import (
    PrivateQuestionInventory,
    compare_within_exam,
    load_private_signals_question_inventory,
)
from app.exam_style_profiles import ExamStyleProfile, load_exam_style_profile
from app.exam_validation import (
    validate_artifact_metadata,
    validate_exam_request,
    validate_generated_candidate,
    validate_generated_question_bundle,
)


LOGGER = logging.getLogger(__name__)


class ExamGeneratorUnavailable(RuntimeError):
    """Raised when the generation boundary is not configured."""


class ExamGenerationRejected(RuntimeError):
    """Sanitized deterministic validation failure."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        diagnostic: ExamRejectionDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.diagnostic = diagnostic or ExamRejectionDiagnostic(
            failure_stage="unspecified",
            validation_code=code,
        )


@dataclass(frozen=True)
class ExamGenerationContext:
    exam_id: str
    request: ExamRequest
    style_profile: ExamStyleProfile
    evidence: ExamEvidenceBundle
    blueprint: ExamBlueprint | ExamBlueprintV2
    tracker: ExamGenerationTracker
    mode: str = "primary"


def _rejection_diagnostic(
    code: str,
    *,
    stage: str,
    context: ExamGenerationContext | None = None,
    question_key: str | None = None,
    part_key: str | None = None,
    field: str | None = None,
    provider_error: ExamStructuredOutputError | None = None,
) -> ExamRejectionDiagnostic:
    """Snapshot only allowlisted counters and failure coordinates."""

    tracker = context.tracker if context is not None else None
    trace = (
        tracker.question_traces.get(question_key)
        if tracker is not None
        and tracker.question_traces is not None
        and question_key is not None
        else None
    )
    provider = provider_error.diagnostic if provider_error is not None else None
    return ExamRejectionDiagnostic(
        failure_stage=stage,
        validation_code=code,
        validation_field=field,
        question_key=question_key,
        part_key=part_key,
        generation_requests=tracker.requests if tracker is not None else 0,
        primary_requests=tracker.primary_requests if tracker is not None else 0,
        technical_retries=tracker.technical_retries if tracker is not None else 0,
        semantic_repairs=tracker.semantic_repairs if tracker is not None else 0,
        replacement_attempts=(
            tracker.replacement_attempts if tracker is not None else 0
        ),
        prompt_tokens=(
            tracker.prompt_tokens if tracker is not None and tracker.prompt_tokens else None
        ),
        completion_tokens=(
            tracker.completion_tokens
            if tracker is not None and tracker.completion_tokens
            else None
        ),
        total_tokens=(
            tracker.total_tokens if tracker is not None and tracker.total_tokens else None
        ),
        generation_latency_ms=(
            round(tracker.latency_ms, 3)
            if tracker is not None and tracker.latency_ms > 0
            else None
        ),
        question_primary_requests=trace.primary_requests if trace is not None else 0,
        question_technical_retries=(
            trace.technical_retries if trace is not None else 0
        ),
        question_semantic_repairs=trace.semantic_repairs if trace is not None else 0,
        question_similarity_replacements=(
            trace.similarity_replacements if trace is not None else 0
        ),
        question_formatting_repairs=(
            trace.formatting_repairs if trace is not None else 0
        ),
        part_semantic_repairs=(
            (trace.part_semantic_repairs or {}).get(part_key, 0)
            if trace is not None and part_key is not None
            else None
        ),
        provider_failure_category=(
            provider.failure_category.value if provider is not None else None
        ),
        provider_attempt_count=provider.attempt_count if provider is not None else None,
        provider_http_status=provider.http_status if provider is not None else None,
        provider_error_code=provider.provider_error_code if provider is not None else None,
        provider_request_sent=provider.request_sent if provider is not None else None,
        provider_retryable=provider.retryable if provider is not None else None,
    )


class StructuredExamGenerator(Protocol):
    async def generate(self, context: ExamGenerationContext) -> ExamGenerationAttempt: ...

    async def repair(
        self,
        context: ExamGenerationContext,
        candidate: GeneratedExamCandidate | None,
        validation_codes: tuple[str, ...],
    ) -> ExamGenerationAttempt: ...

    async def replace_question(
        self,
        context: ExamGenerationContext,
        candidate: GeneratedExamCandidate,
        question_id: str,
    ) -> ExamGenerationAttempt: ...


class UnavailableStructuredExamGenerator:
    async def generate(self, context: ExamGenerationContext) -> ExamGenerationAttempt:
        raise ExamGeneratorUnavailable("Signals exam generation is not configured.")

    async def repair(
        self,
        context: ExamGenerationContext,
        candidate: GeneratedExamCandidate | None,
        validation_codes: tuple[str, ...],
    ) -> ExamGenerationAttempt:
        raise ExamGeneratorUnavailable("Signals exam generation is not configured.")

    async def replace_question(
        self,
        context: ExamGenerationContext,
        candidate: GeneratedExamCandidate,
        question_id: str,
    ) -> ExamGenerationAttempt:
        raise ExamGeneratorUnavailable("Signals exam generation is not configured.")


class ExamGeneratorService:
    """Retrieve, blueprint, generate, validate, render, and atomically publish."""

    def __init__(
        self,
        *,
        generator: StructuredExamGenerator | None = None,
        evidence_loader: Callable[[ExamRequest], object] | None = None,
        repository: ExamArtifactRepository | None = None,
        private_inventory: PrivateQuestionInventory | None = None,
        style_loader: Callable[[str], ExamStyleProfile] = load_exam_style_profile,
    ) -> None:
        self.generator = generator or UnavailableStructuredExamGenerator()
        self.evidence_loader = evidence_loader
        self.repository = repository or InMemoryExamArtifactRepository()
        self.private_inventory = private_inventory or PrivateQuestionInventory()
        self.style_loader = style_loader

    def close(self) -> None:
        """Close the selected provider when this service owns application lifetime."""

        close = getattr(self.generator, "close", None)
        if callable(close):
            close()

    async def generate(
        self,
        request: ExamRequest,
        *,
        thread_id: str,
        active_course: str,
    ) -> ExamGenerationResponse:
        total_started = perf_counter()
        validation = validate_exam_request(request, active_course=active_course)
        if not validation.valid:
            issue = validation.issues[0]
            raise ExamGenerationRejected(
                issue.code,
                issue.message,
                diagnostic=_rejection_diagnostic(
                    issue.code,
                    stage="request_validation",
                    field=issue.field,
                ),
            )
        if self.evidence_loader is None:
            raise ExamGeneratorUnavailable("Course lecture retrieval is not configured.")
        exam_id = str(uuid4())
        style = self.style_loader(request.course)
        try:
            evidence = await self.evidence_loader(request)  # type: ignore[misc]
        except ExamEvidenceUnavailable as error:
            raise ExamGenerationRejected(
                "insufficient_lecture_evidence",
                str(error),
                diagnostic=_rejection_diagnostic(
                    "insufficient_lecture_evidence",
                    stage="evidence_retrieval",
                ),
            ) from None
        if not isinstance(evidence, ExamEvidenceBundle) or not evidence.units:
            raise ExamGenerationRejected(
                "insufficient_lecture_evidence",
                "No suitable course lecture evidence was available.",
                diagnostic=_rejection_diagnostic(
                    "insufficient_lecture_evidence",
                    stage="evidence_retrieval",
                ),
            )
        try:
            if _supports_parts_generation(self.generator):
                blueprint = build_exam_parts_blueprint(
                    request,
                    exam_id=exam_id,
                    topic_source_ids=evidence.topic_source_ids,
                )
            else:
                blueprint = build_exam_blueprint(
                    request,
                    exam_id=exam_id,
                    topic_source_ids=evidence.topic_source_ids,
                )
        except ValueError:
            raise ExamGenerationRejected(
                "blueprint_unavailable",
                "The requested exam could not be grounded in the available lectures.",
                diagnostic=_rejection_diagnostic(
                    "blueprint_unavailable",
                    stage="blueprint_construction",
                ),
            ) from None
        tracker = ExamGenerationTracker()
        context = ExamGenerationContext(
            exam_id=exam_id,
            request=request,
            style_profile=style,
            evidence=evidence,
            blueprint=blueprint,
            tracker=tracker,
        )
        activities = [
            ExamActivity(name="exam_request_validated"),
            ExamActivity(name="exam_evidence_retrieved"),
            ExamActivity(name="exam_blueprint_validated"),
            ExamActivity(name="exam_generation_started"),
        ]
        if _supports_parts_generation(self.generator):
            candidate = await self._generate_per_question_parts(context, activities)
        elif _supports_per_question_generation(self.generator):
            candidate = await self._generate_per_question(context, activities)
        else:
            # Compatibility seam for existing deterministic injected test doubles.
            # The configured production Gemini adapter always uses the branch above.
            candidate = await self._generate_and_semantically_validate(context, activities)
            candidate = await self._replace_similarity_rejections(context, candidate)
        if isinstance(candidate, GeneratedExamCandidateV2):
            final_validation = validate_parts_candidate(
                request,
                candidate,
                allowed_evidence=evidence.citations,
                expected_style_metadata=style.public_metadata(request),
            )
        else:
            final_validation = validate_generated_candidate(
                request,
                candidate,
                allowed_evidence=evidence.citations,
                expected_style_metadata=style.public_metadata(request),
            )
        if not final_validation.valid:
            issue = final_validation.issues[0]
            raise ExamGenerationRejected(
                issue.code,
                issue.message,
                diagnostic=_rejection_diagnostic(
                    issue.code,
                    stage="canonical_exam_validation",
                    context=context,
                    field=issue.field,
                ),
            )
        activities.extend(
            [
                ExamActivity(name="exam_validation_completed"),
                ExamActivity(name="similarity_check_completed"),
            ]
        )

        metadata = ExamArtifactMetadata(
            exam_id=exam_id,
            thread_id=thread_id,
            course=request.course,
            title=candidate.student_exam.title,
            question_count=len(candidate.student_exam.questions),
            total_marks=candidate.student_exam.total_marks,
            duration_minutes=candidate.student_exam.duration_minutes,
            student_filename=f"coursepilot-{exam_id}-student-exam.pdf",
            answer_key_filename=f"coursepilot-{exam_id}-answer-key.pdf",
        )
        metadata_validation = validate_artifact_metadata(metadata)
        if not metadata_validation.valid:
            issue = metadata_validation.issues[0]
            raise ExamGenerationRejected(
                issue.code,
                issue.message,
                diagnostic=_rejection_diagnostic(
                    issue.code,
                    stage="artifact_metadata_validation",
                    context=context,
                    field=issue.field,
                ),
            )
        self.repository.save_atomic(
            StoredExamArtifacts(
                metadata=metadata,
                canonical=CanonicalExamRecord(
                    metadata=metadata,
                    request=request,
                    style_metadata=candidate.style_metadata,
                    student_exam=candidate.student_exam,
                    answer_key=candidate.answer_key,
                    created_at=datetime.now(timezone.utc),
                ),
            )
        )
        activities.append(ExamActivity(name="exam_completed"))
        return ExamGenerationResponse(
            exam=metadata,
            student_exam=candidate.student_exam,
            pdf_availability=self.repository.pdf_availability(
                exam_id, thread_id=thread_id
            ),
            activity=activities,
            diagnostics=ExamRunDiagnostics(
                course=request.course,
                topics=request.topics,
                retrieval_calls=evidence.retrieval_calls,
                retrieved_results=evidence.retrieved_results,
                unique_evidence_units=len(evidence.units),
                generation_requests=tracker.requests,
                technical_retries=tracker.technical_retries,
                semantic_repairs=tracker.semantic_repairs,
                replacement_attempts=tracker.replacement_attempts,
                prompt_tokens=tracker.prompt_tokens,
                completion_tokens=tracker.completion_tokens,
                total_tokens=tracker.total_tokens,
                retrieval_latency_ms=round(evidence.latency_ms, 3),
                generation_latency_ms=round(tracker.latency_ms, 3),
                total_latency_ms=round((perf_counter() - total_started) * 1000, 3),
            ),
        )

    def student_view(self, exam_id: str, *, thread_id: str) -> StudentExamResponse:
        record = self.repository.canonical(exam_id, thread_id=thread_id)
        return StudentExamResponse(
            exam=record.metadata,
            student_exam=record.student_exam,
            pdf_availability=self.repository.pdf_availability(
                exam_id, thread_id=thread_id
            ),
        )

    def answer_key_view(self, exam_id: str, *, thread_id: str) -> AnswerKeyResponse:
        record = self.repository.canonical(exam_id, thread_id=thread_id)
        return AnswerKeyResponse(
            exam=record.metadata,
            answer_key=record.answer_key,
            pdf_availability=self.repository.pdf_availability(
                exam_id, thread_id=thread_id
            ),
        )

    def pdf(self, exam_id: str, *, thread_id: str, kind: str) -> RenderedPdf:
        try:
            return self.repository.pdf(exam_id, thread_id=thread_id, kind=kind)
        except ExamPdfUnavailable:
            self._render_optional_pdfs(exam_id, thread_id=thread_id)
            return self.repository.pdf(exam_id, thread_id=thread_id, kind=kind)

    def _render_optional_pdfs(self, exam_id: str, *, thread_id: str) -> None:
        record = self.repository.canonical(exam_id, thread_id=thread_id)
        try:
            from app.exam_rendering import (
                render_answer_key_pdf,
                render_student_exam_pdf,
            )

            student_pdf = render_student_exam_pdf(record.student_exam)
            answer_key_pdf = render_answer_key_pdf(
                record.answer_key, record.student_exam
            )
            self.repository.save_pdfs_atomic(
                exam_id,
                thread_id=thread_id,
                student_pdf=student_pdf,
                answer_key_pdf=answer_key_pdf,
            )
        except (ExamArtifactNotFound, ExamPdfUnavailable):
            raise
        except Exception as error:
            try:
                self.repository.mark_pdfs_unavailable(exam_id, thread_id=thread_id)
            except Exception:
                LOGGER.warning(
                    "Optional exam PDF status update failed safely (%s)",
                    type(error).__name__,
                )
            LOGGER.warning(
                "Optional exam PDF rendering failed safely (%s)",
                type(error).__name__,
            )
            raise ExamPdfUnavailable(
                "The optional exam PDF is unavailable."
            ) from None

    async def _generate_per_question_parts(
        self,
        context: ExamGenerationContext,
        activities: list[ExamActivity],
    ) -> GeneratedExamCandidateV2:
        generator = self.generator
        accepted: list[GeneratedQuestionPartsBundle] = []
        assert isinstance(context.blueprint, ExamBlueprintV2)
        for specification in context.blueprint.question_specs:
            trace = context.tracker.trace(specification.question_key)
            try:
                attempt = await generator.generate_question_parts(  # type: ignore[attr-defined]
                    context, specification
                )
            except ExamStructuredOutputError as error:
                trace.status = "failed"
                raise ExamGenerationRejected(
                    error.code,
                    "The configured exam-generation provider could not complete the request safely.",
                    diagnostic=_rejection_diagnostic(
                        error.code,
                        stage=error.diagnostic.request_stage,
                        context=context,
                        question_key=specification.question_key,
                        provider_error=error,
                    ),
                ) from None
            bundle = attempt.bundle
            repaired_parts: set[str] = set()
            while True:
                try:
                    bundle = normalize_shared_stem_task(specification, bundle)
                except SharedStemNormalizationError:
                    # The normal validator emits the public, sanitized structural
                    # failure.  Ambiguous placement is never guessed or repaired.
                    pass
                result = validate_parts_question_bundle(
                    specification,
                    bundle,
                    allowed_evidence=context.evidence.citations,
                )
                if result.valid:
                    trace.validation_stage = "canonical_question_validation"
                    trace.validation_errors = ()
                    trace.citation_status = "passed"
                    break
                issue = result.issues[0]
                part_key = _part_key_for_issue(specification, issue.field)
                trace.validation_stage = "canonical_question_validation"
                trace.validation_errors = tuple(
                    ProviderValidationIssue(
                        location=(item.field or specification.question_key),
                        error_code=item.code,
                    )
                    for item in result.issues[:20]
                )
                if part_key is None or part_key in repaired_parts:
                    trace.status = "failed"
                    raise ExamGenerationRejected(
                        issue.code,
                        issue.message,
                        diagnostic=_rejection_diagnostic(
                            issue.code,
                            stage="canonical_question_validation",
                            context=context,
                            question_key=specification.question_key,
                            part_key=part_key,
                            field=issue.field,
                        ),
                    )
                context.tracker.semantic_repairs += 1
                activities.append(ExamActivity(name="exam_repair_attempted"))
                repaired_parts.add(part_key)
                try:
                    repaired = await generator.repair_question_part(  # type: ignore[attr-defined]
                        replace(context, mode="semantic_repair"),
                        specification,
                        bundle,
                        part_key=part_key,
                        validation_code=issue.code,
                        validation_field=issue.field,
                    )
                except (ExamStructuredOutputError, ValueError) as error:
                    trace.status = "failed"
                    if isinstance(error, ExamStructuredOutputError):
                        code = error.code
                        stage = error.diagnostic.request_stage
                        provider = error
                    else:
                        code = "part_repair_scope_violation"
                        stage = "normalization"
                        provider = None
                    raise ExamGenerationRejected(
                        code,
                        "A failed exam part could not be repaired safely.",
                        diagnostic=_rejection_diagnostic(
                            code,
                            stage=stage,
                            context=context,
                            question_key=specification.question_key,
                            part_key=part_key,
                            field=issue.field,
                            provider_error=provider,
                        ),
                    ) from None
                bundle = repaired.bundle
            bundle = await self._accept_parts_similarity(
                context, specification, bundle, accepted
            )
            trace.status = "completed"
            trace.similarity_status = "passed"
            accepted.append(bundle)
        return assemble_parts_candidate(context, accepted)

    async def _accept_parts_similarity(
        self,
        context: ExamGenerationContext,
        specification: BlueprintQuestionSpecificationV2,
        bundle: GeneratedQuestionPartsBundle,
        accepted: list[GeneratedQuestionPartsBundle],
    ) -> GeneratedQuestionPartsBundle:
        prompt = _parts_similarity_text(bundle)
        prior = [_parts_similarity_text(item) for item in accepted]
        historical = (
            self.private_inventory.compare(prompt)
            if context.request.course == SIGNALS_COURSE
            else None
        )
        duplicate = compare_within_exam(
            prior + [prompt],
            required_outputs=[
                *[_parts_required_output(item) for item in accepted],
                _parts_required_output(bundle),
            ],
        )
        if (historical is None or historical.accepted) and len(accepted) not in duplicate:
            return bundle
        if context.tracker.replacement_attempts >= 1:
            raise ExamGenerationRejected(
                "similarity_replacement_failed",
                "A generated question failed the bounded similarity policy.",
                diagnostic=_rejection_diagnostic(
                    "similarity_replacement_failed",
                    stage="similarity_validation",
                    context=context,
                    question_key=specification.question_key,
                ),
            )
        context.tracker.replacement_attempts += 1
        try:
            replacement = await self.generator.replace_generated_question_parts(  # type: ignore[attr-defined]
                replace(context, mode="similarity_replacement"), specification, bundle
            )
        except ExamStructuredOutputError as error:
            raise ExamGenerationRejected(
                error.code,
                "A similar question could not be replaced safely.",
                diagnostic=_rejection_diagnostic(
                    error.code,
                    stage=error.diagnostic.request_stage,
                    context=context,
                    question_key=specification.question_key,
                    provider_error=error,
                ),
            ) from None
        candidate = replacement.bundle
        result = validate_parts_question_bundle(
            specification,
            candidate,
            allowed_evidence=context.evidence.citations,
        )
        if not result.valid:
            issue = result.issues[0]
            part_key = _part_key_for_issue(specification, issue.field)
            raise ExamGenerationRejected(
                issue.code,
                issue.message,
                diagnostic=_rejection_diagnostic(
                    issue.code,
                    stage="canonical_question_validation",
                    context=context,
                    question_key=specification.question_key,
                    part_key=part_key,
                    field=issue.field,
                ),
            )
        if (
            context.request.course == SIGNALS_COURSE
            and not self.private_inventory.compare(
                _parts_similarity_text(candidate)
            ).accepted
        ):
            raise ExamGenerationRejected(
                "similarity_replacement_failed",
                "A generated question remained too similar after replacement.",
                diagnostic=_rejection_diagnostic(
                    "similarity_replacement_failed",
                    stage="similarity_validation",
                    context=context,
                    question_key=specification.question_key,
                ),
            )
        if len(accepted) in compare_within_exam(
            prior + [_parts_similarity_text(candidate)],
            required_outputs=[
                *[_parts_required_output(item) for item in accepted],
                _parts_required_output(candidate),
            ],
        ):
            raise ExamGenerationRejected(
                "similarity_replacement_failed",
                "A replacement duplicated another generated question.",
                diagnostic=_rejection_diagnostic(
                    "similarity_replacement_failed",
                    stage="similarity_validation",
                    context=context,
                    question_key=specification.question_key,
                ),
            )
        return candidate

    async def _generate_per_question(
        self,
        context: ExamGenerationContext,
        activities: list[ExamActivity],
    ) -> GeneratedExamCandidate:
        generator = self.generator
        accepted: list[GeneratedQuestionBundle] = []
        for specification in context.blueprint.question_specs:
            trace = context.tracker.trace(specification.question_id)
            bundle: GeneratedQuestionBundle | None = None
            repair_previous: GeneratedQuestionBundle | None = None
            validation_codes: tuple[str, ...] = ()
            try:
                attempt = await generator.generate_question(context, specification)  # type: ignore[attr-defined]
                bundle = attempt.bundle
            except ExamStructuredOutputError as error:
                if not error.semantic_repair_eligible:
                    trace.status = "failed"
                    raise ExamGenerationRejected(
                        error.code,
                        "The configured exam-generation provider could not complete the request safely.",
                        diagnostic=_rejection_diagnostic(
                            error.code,
                            stage=error.diagnostic.request_stage,
                            context=context,
                            question_key=specification.question_id,
                            provider_error=error,
                        ),
                    ) from None
                validation_codes = tuple(
                    item.error_code for item in error.diagnostic.validation_errors
                ) or (error.code,)

            if bundle is not None:
                result = _validate_one_question(context, specification, bundle)
                if result.valid:
                    trace.validation_stage = "canonical_question_validation"
                    trace.citation_status = "passed"
                else:
                    validation_codes = tuple(item.code for item in result.issues)
                    repair_previous = bundle
                    trace.validation_stage = "canonical_question_validation"
                    trace.validation_errors = tuple(
                        ProviderValidationIssue(
                            location=(item.field or specification.question_id),
                            error_code=item.code,
                        )
                        for item in result.issues[:20]
                    )
                    if (
                        set(validation_codes) == {"unsafe_math_markup"}
                        and callable(getattr(generator, "repair_math_markup", None))
                    ):
                        locations = tuple(
                            item.field
                            for item in result.issues
                            if item.field is not None
                        )
                        try:
                            repair_request = build_math_repair_request(
                                bundle, locations
                            )
                            repaired = await generator.repair_math_markup(  # type: ignore[attr-defined]
                                replace(context, mode="math_markup_repair"),
                                bundle,
                                repair_request,
                            )
                        except (ExamStructuredOutputError, ValueError) as error:
                            trace.status = "failed"
                            if isinstance(error, ExamStructuredOutputError):
                                trace.validation_stage = error.diagnostic.request_stage
                                trace.validation_errors = tuple(
                                    error.diagnostic.validation_errors
                                )
                                code = error.code
                            else:
                                code = "math_markup_repair_failed"
                            raise ExamGenerationRejected(
                                code,
                                "Mathematical formatting could not be repaired safely.",
                                diagnostic=_rejection_diagnostic(
                                    code,
                                    stage="math_markup_repair",
                                    context=context,
                                    question_key=specification.question_id,
                                    provider_error=(
                                        error
                                        if isinstance(error, ExamStructuredOutputError)
                                        else None
                                    ),
                                ),
                            ) from None
                        bundle = repaired.bundle
                        repaired_validation = _validate_one_question(
                            context, specification, bundle
                        )
                        if not repaired_validation.valid:
                            trace.status = "failed"
                            trace.validation_stage = "canonical_question_validation"
                            trace.validation_errors = tuple(
                                ProviderValidationIssue(
                                    location=(item.field or specification.question_id),
                                    error_code=item.code,
                                )
                                for item in repaired_validation.issues[:20]
                            )
                            issue = repaired_validation.issues[0]
                            raise ExamGenerationRejected(
                                issue.code,
                                issue.message,
                                diagnostic=_rejection_diagnostic(
                                    issue.code,
                                    stage="canonical_question_validation",
                                    context=context,
                                    question_key=specification.question_id,
                                    field=issue.field,
                                ),
                            )
                        trace.validation_stage = "canonical_question_validation"
                        trace.validation_errors = ()
                        trace.citation_status = "passed"
                    else:
                        bundle = None

            if bundle is None:
                context.tracker.semantic_repairs += 1
                activities.append(ExamActivity(name="exam_repair_attempted"))
                try:
                    repaired = await generator.repair_question(  # type: ignore[attr-defined]
                        replace(context, mode="semantic_repair"),
                        specification,
                        validation_codes,
                        repair_previous,
                    )
                except ExamStructuredOutputError as error:
                    trace.status = "failed"
                    trace.validation_stage = error.diagnostic.request_stage
                    trace.validation_errors = tuple(
                        error.diagnostic.validation_errors
                    )
                    raise ExamGenerationRejected(
                        error.code,
                        "Generated exam content did not pass strict validation.",
                        diagnostic=_rejection_diagnostic(
                            error.code,
                            stage=error.diagnostic.request_stage,
                            context=context,
                            question_key=specification.question_id,
                            provider_error=error,
                        ),
                    ) from None
                bundle = repaired.bundle
                result = _validate_one_question(context, specification, bundle)
                if not result.valid:
                    trace.status = "failed"
                    trace.validation_stage = "canonical_question_validation"
                    trace.validation_errors = tuple(
                        ProviderValidationIssue(
                            location=(item.field or specification.question_id),
                            error_code=item.code,
                        )
                        for item in result.issues[:20]
                    )
                    issue = result.issues[0]
                    raise ExamGenerationRejected(
                        issue.code,
                        issue.message,
                        diagnostic=_rejection_diagnostic(
                            issue.code,
                            stage="canonical_question_validation",
                            context=context,
                            question_key=specification.question_id,
                            field=issue.field,
                        ),
                    )
                trace.validation_stage = "canonical_question_validation"
                trace.citation_status = "passed"

            bundle = await self._accept_question_similarity(
                context, specification, bundle, accepted
            )
            trace.status = "completed"
            trace.similarity_status = "passed"
            accepted.append(bundle)

        return assemble_exam_candidate(context, accepted)

    async def _accept_question_similarity(
        self,
        context: ExamGenerationContext,
        specification: BlueprintQuestionSpecification,
        bundle: GeneratedQuestionBundle,
        accepted: list[GeneratedQuestionBundle],
    ) -> GeneratedQuestionBundle:
        trace = context.tracker.trace(specification.question_id)
        historical = (
            self.private_inventory.compare(bundle.question.prompt)
            if context.request.course == SIGNALS_COURSE
            else None
        )
        duplicate = compare_within_exam(
            [item.question.prompt for item in accepted] + [bundle.question.prompt]
        )
        if (historical is None or historical.accepted) and len(accepted) not in duplicate:
            return bundle
        if context.tracker.replacement_attempts >= 1:
            trace.status = "failed"
            trace.similarity_status = "failed"
            raise ExamGenerationRejected(
                "similarity_replacement_failed",
                "A generated question failed the bounded similarity policy.",
                diagnostic=_rejection_diagnostic(
                    "similarity_replacement_failed",
                    stage="similarity_validation",
                    context=context,
                    question_key=specification.question_id,
                ),
            )
        context.tracker.replacement_attempts += 1
        try:
            replacement = await self.generator.replace_generated_question(  # type: ignore[attr-defined]
                replace(context, mode="similarity_replacement"),
                specification,
                bundle,
            )
        except ExamStructuredOutputError as error:
            trace.status = "failed"
            raise ExamGenerationRejected(
                error.code,
                "A similar question could not be replaced safely.",
                diagnostic=_rejection_diagnostic(
                    error.code,
                    stage=error.diagnostic.request_stage,
                    context=context,
                    question_key=specification.question_id,
                    provider_error=error,
                ),
            ) from None
        candidate = replacement.bundle
        result = _validate_one_question(context, specification, candidate)
        if not result.valid:
            trace.status = "failed"
            issue = result.issues[0]
            raise ExamGenerationRejected(
                issue.code,
                issue.message,
                diagnostic=_rejection_diagnostic(
                    issue.code,
                    stage="canonical_question_validation",
                    context=context,
                    question_key=specification.question_id,
                    field=issue.field,
                ),
            )
        historical = (
            self.private_inventory.compare(candidate.question.prompt)
            if context.request.course == SIGNALS_COURSE
            else None
        )
        duplicate = compare_within_exam(
            [item.question.prompt for item in accepted] + [candidate.question.prompt]
        )
        if (historical is not None and not historical.accepted) or len(accepted) in duplicate:
            trace.status = "failed"
            trace.similarity_status = "failed"
            raise ExamGenerationRejected(
                "similarity_replacement_failed",
                "A generated question remained too similar after replacement.",
                diagnostic=_rejection_diagnostic(
                    "similarity_replacement_failed",
                    stage="similarity_validation",
                    context=context,
                    question_key=specification.question_id,
                ),
            )
        return candidate

    async def _generate_and_semantically_validate(
        self,
        context: ExamGenerationContext,
        activities: list[ExamActivity],
    ) -> GeneratedExamCandidate:
        candidate: GeneratedExamCandidate | None = None
        validation_codes: tuple[str, ...] = ()
        try:
            attempt = await self.generator.generate(context)
            candidate = attempt.candidate
        except ExamStructuredOutputError as error:
            if not error.semantic_repair_eligible:
                raise ExamGenerationRejected(
                    error.code,
                    "The configured exam-generation provider could not complete the request safely.",
                    diagnostic=_rejection_diagnostic(
                        error.code,
                        stage=error.diagnostic.request_stage,
                        context=context,
                        provider_error=error,
                    ),
                ) from None
            validation_codes = (error.code,)
        except ExamGeneratorUnavailable:
            raise
        if candidate is not None:
            result = validate_generated_candidate(
                context.request,
                candidate,
                allowed_evidence=context.evidence.citations,
                expected_style_metadata=context.style_profile.public_metadata(
                    context.request
                ),
                check_internal_duplicates=False,
            )
            if result.valid:
                return candidate
            validation_codes = tuple(item.code for item in result.issues)
        if context.tracker.semantic_repairs >= 1:
            raise ExamGenerationRejected(
                "semantic_repair_exhausted",
                "Generated exam content did not pass strict validation.",
                diagnostic=_rejection_diagnostic(
                    "semantic_repair_exhausted",
                    stage="canonical_validation",
                    context=context,
                ),
            )
        context.tracker.semantic_repairs += 1
        activities.append(ExamActivity(name="exam_repair_attempted"))
        try:
            repair = await self.generator.repair(
                replace(context, mode="semantic_repair"),
                candidate,
                validation_codes,
            )
        except ExamStructuredOutputError as error:
            raise ExamGenerationRejected(
                error.code,
                "Generated exam content did not pass strict validation.",
                diagnostic=_rejection_diagnostic(
                    error.code,
                    stage=error.diagnostic.request_stage,
                    context=context,
                    provider_error=error,
                ),
            ) from None
        repaired = repair.candidate
        result = validate_generated_candidate(
            context.request,
            repaired,
            allowed_evidence=context.evidence.citations,
            expected_style_metadata=context.style_profile.public_metadata(
                context.request
            ),
            check_internal_duplicates=False,
        )
        if not result.valid:
            issue = result.issues[0]
            raise ExamGenerationRejected(
                issue.code,
                issue.message,
                diagnostic=_rejection_diagnostic(
                    issue.code,
                    stage="canonical_validation",
                    context=context,
                    field=issue.field,
                ),
            )
        return repaired

    async def _replace_similarity_rejections(
        self,
        context: ExamGenerationContext,
        candidate: GeneratedExamCandidate,
    ) -> GeneratedExamCandidate:
        attempted: set[str] = set()
        while True:
            rejected_ids = _similarity_rejections(candidate, self.private_inventory)
            if not rejected_ids:
                return candidate
            question_id = rejected_ids[0]
            if question_id in attempted or context.tracker.replacement_attempts >= 2:
                raise ExamGenerationRejected(
                    "similarity_replacement_failed",
                    "A generated question remained too similar after the bounded replacement attempt.",
                    diagnostic=_rejection_diagnostic(
                        "similarity_replacement_failed",
                        stage="similarity_validation",
                        context=context,
                        question_key=question_id,
                    ),
                )
            attempted.add(question_id)
            context.tracker.replacement_attempts += 1
            before = candidate
            try:
                replacement = await self.generator.replace_question(
                    replace(context, mode="similarity_replacement"),
                    candidate,
                    question_id,
                )
            except ExamStructuredOutputError as error:
                raise ExamGenerationRejected(
                    error.code,
                    "A similar question could not be replaced safely.",
                    diagnostic=_rejection_diagnostic(
                        error.code,
                        stage=error.diagnostic.request_stage,
                        context=context,
                        question_key=question_id,
                        provider_error=error,
                    ),
                ) from None
            candidate = replacement.candidate
            if not _replacement_is_bounded(before, candidate, question_id):
                raise ExamGenerationRejected(
                    "replacement_scope_violation",
                    "A question replacement changed unrelated exam content.",
                    diagnostic=_rejection_diagnostic(
                        "replacement_scope_violation",
                        stage="similarity_validation",
                        context=context,
                        question_key=question_id,
                    ),
                )


def _similarity_rejections(
    candidate: GeneratedExamCandidate,
    inventory: PrivateQuestionInventory,
) -> list[str]:
    duplicate_indexes = compare_within_exam(
        [item.prompt for item in candidate.generated_questions]
    )
    rejected = [
        candidate.generated_questions[index].question_id
        for index in duplicate_indexes
    ]
    rejected.extend(
        question.question_id
        for question in candidate.generated_questions
        if not inventory.compare(question.prompt).accepted
    )
    return list(dict.fromkeys(rejected))


def _supports_per_question_generation(generator: object) -> bool:
    return all(
        callable(getattr(generator, name, None))
        for name in (
            "generate_question",
            "repair_question",
            "replace_generated_question",
        )
    )


def _supports_parts_generation(generator: object) -> bool:
    return all(
        callable(getattr(generator, name, None))
        for name in (
            "generate_question_parts",
            "repair_question_part",
            "replace_generated_question_parts",
        )
    )


def _part_key_for_issue(
    specification: BlueprintQuestionSpecificationV2,
    field: str | None,
) -> str | None:
    if field is None:
        return None
    return next(
        (part.part_key for part in specification.parts if field.startswith(part.part_key)),
        None,
    )


def _parts_similarity_text(bundle: GeneratedQuestionPartsBundle) -> str:
    value = " ".join(
        [bundle.question.shared_stem, *[part.prompt for part in bundle.question.parts]]
    ).strip()
    if not value:
        raise ExamGenerationRejected(
            "missing_required_output",
            "A generated question cannot be blank before similarity validation.",
        )
    return value


def _parts_required_output(bundle: GeneratedQuestionPartsBundle) -> str:
    return " ".join(part.required_output.strip() for part in bundle.question.parts)


def _validate_one_question(
    context: ExamGenerationContext,
    specification: BlueprintQuestionSpecification,
    bundle: GeneratedQuestionBundle,
):
    return validate_generated_question_bundle(
        specification,
        bundle.question,
        bundle.solution,
        allowed_evidence=context.evidence.citations,
    )


def _replacement_is_bounded(
    before: GeneratedExamCandidate,
    after: GeneratedExamCandidate,
    question_id: str,
) -> bool:
    if before.blueprint != after.blueprint or before.style_metadata != after.style_metadata:
        return False
    if before.student_exam.model_copy(update={"questions": []}) != after.student_exam.model_copy(update={"questions": []}):
        return False
    if before.answer_key.model_copy(update={"solutions": []}) != after.answer_key.model_copy(update={"solutions": []}):
        return False
    for left, right in zip(before.generated_questions, after.generated_questions, strict=True):
        if left.question_id != question_id and left != right:
            return False
    for left, right in zip(before.student_exam.questions, after.student_exam.questions, strict=True):
        if left.question_id != question_id and left != right:
            return False
    for left, right in zip(before.answer_key.solutions, after.answer_key.solutions, strict=True):
        if left.question_id != question_id and left != right:
            return False
    return True


def build_production_exam_generator_service(
    *,
    repository: ExamArtifactRepository,
    private_inventory: PrivateQuestionInventory | None = None,
    settings: Settings | None = None,
    provider_factory: Callable[[Settings], object | None] = (
        build_exam_structured_generator
    ),
) -> ExamGeneratorService:
    """Construct the selected read-only exam provider lazily."""

    selected_settings = settings or get_settings()
    try:
        generator = provider_factory(selected_settings)
    except ExamProviderConfigurationError:
        raise ExamGeneratorUnavailable(
            "The optional Exam Generator provider is unavailable."
        ) from None
    if generator is None:
        return ExamGeneratorService(repository=repository)

    return ExamGeneratorService(
        generator=generator,  # type: ignore[arg-type]
        evidence_loader=ProductionCourseEvidenceLoader(),
        repository=repository,
        private_inventory=(
            private_inventory
            if private_inventory is not None
            else load_private_signals_question_inventory()
        ),
    )
