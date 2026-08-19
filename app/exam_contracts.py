"""Strict public and internal contracts for the Signals Exam Generator."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SIGNALS_COURSE = "Signals and Systems"
CANONICAL_EXAM_COURSES = (
    "Arabic Narrative Elements",
    "Computer Programming",
    "Data Structures",
    "Database Systems",
    "Deep Learning",
    "Electronics",
    "Large Language Models",
    "Machine Learning",
    "Networks",
    SIGNALS_COURSE,
    "Software Engineering",
)
CanonicalExamCourse = Literal[
    "Arabic Narrative Elements",
    "Computer Programming",
    "Data Structures",
    "Database Systems",
    "Deep Learning",
    "Electronics",
    "Large Language Models",
    "Machine Learning",
    "Networks",
    "Signals and Systems",
    "Software Engineering",
]


class StrictModel(BaseModel):
    """Reject undeclared fields at every exam boundary."""

    model_config = ConfigDict(extra="forbid")


class QuestionType(StrEnum):
    MCQ = "mcq"
    CONCEPTUAL = "conceptual"
    SHORT_ANSWER = "short_answer"
    CALCULATION = "calculation"
    DERIVATION = "derivation"
    VISUAL_INTERPRETATION = "visual_interpretation"
    CODE_OR_STRUCTURED_RESPONSE = "code_or_structured_response"


class Difficulty(StrEnum):
    INTRODUCTORY = "introductory"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    MIXED = "mixed"


class CitationMetadata(StrictModel):
    source_id: str = Field(min_length=1, max_length=64)
    course: str = Field(min_length=1, max_length=120)
    document_id: str = Field(min_length=1, max_length=128)
    filename: str = Field(min_length=1, max_length=255)
    citation_unit: Literal["page", "slide", "section"]
    unit_number: int | str
    page_number: int | None = Field(default=None, ge=1)

    @field_validator("source_id", "course", "document_id", "filename")
    @classmethod
    def clean_text(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("citation text must not be blank")
        return cleaned


class ExamRequest(StrictModel):
    course: CanonicalExamCourse
    topics: list[str] = Field(min_length=1, max_length=12)
    question_count: int = Field(ge=1, le=50)
    difficulty: Difficulty
    question_types: list[QuestionType] = Field(min_length=1, max_length=7)
    duration_minutes: int = Field(ge=1, le=600)
    total_marks: int | None = Field(default=None, ge=1, le=1000)
    past_exam_style: bool = False
    assignment_style: bool = True

    @field_validator("topics")
    @classmethod
    def clean_topics(cls, value: list[str]) -> list[str]:
        cleaned = [" ".join(topic.split()) for topic in value]
        if any(not topic or len(topic) > 160 for topic in cleaned):
            raise ValueError("topics must be nonblank and at most 160 characters")
        folded = [topic.casefold() for topic in cleaned]
        if len(folded) != len(set(folded)):
            raise ValueError("topics must be unique")
        return cleaned

    @field_validator("question_types")
    @classmethod
    def unique_question_types(
        cls, value: list[QuestionType]
    ) -> list[QuestionType]:
        if len(value) != len(set(value)):
            raise ValueError("question_types must be unique")
        return value


class BlueprintQuestionSpecification(StrictModel):
    question_id: str = Field(pattern=r"^Q[1-9][0-9]{0,2}$")
    question_type: QuestionType
    difficulty: Literal["introductory", "intermediate", "advanced"]
    topic: str = Field(min_length=1, max_length=160)
    marks: int = Field(ge=1, le=200)
    source_ids: list[str] = Field(min_length=1, max_length=12)
    mcq_option_count: int | None = Field(default=None, ge=2, le=6)
    requires_subparts: bool = False
    requires_plot: bool = False
    requires_derivation_steps: bool = False

    @model_validator(mode="after")
    def validate_mcq_shape(self) -> "BlueprintQuestionSpecification":
        if self.question_type is QuestionType.MCQ and self.mcq_option_count is None:
            raise ValueError("MCQ blueprint questions require an option count")
        if self.question_type is not QuestionType.MCQ and self.mcq_option_count is not None:
            raise ValueError("only MCQ blueprint questions have an option count")
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("source_ids must be unique")
        return self


class ExamBlueprint(StrictModel):
    exam_id: str = Field(min_length=1, max_length=64)
    course: CanonicalExamCourse = SIGNALS_COURSE
    topics: list[str] = Field(min_length=1, max_length=12)
    duration_minutes: int = Field(ge=1, le=600)
    total_marks: int = Field(ge=1, le=1000)
    question_specs: list[BlueprintQuestionSpecification] = Field(
        min_length=1, max_length=50
    )


class MCQOption(StrictModel):
    option_id: str = Field(pattern=r"^[A-F]$")
    text: str = Field(min_length=1, max_length=1000)


class StudentQuestion(StrictModel):
    question_id: str = Field(pattern=r"^Q[1-9][0-9]{0,2}$")
    question_type: QuestionType
    difficulty: Literal["introductory", "intermediate", "advanced"]
    prompt: str = Field(min_length=1, max_length=8000)
    marks: int = Field(ge=1, le=200)
    options: list[MCQOption] = Field(default_factory=list, max_length=6)
    provided_formulas_data: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def validate_options(self) -> "StudentQuestion":
        if self.question_type is QuestionType.MCQ and len(self.options) < 2:
            raise ValueError("MCQ questions require at least two options")
        if self.question_type is not QuestionType.MCQ and self.options:
            raise ValueError("only MCQ questions may contain options")
        option_ids = [item.option_id for item in self.options]
        if len(option_ids) != len(set(option_ids)):
            raise ValueError("MCQ option identifiers must be unique")
        return self


class GeneratedQuestion(StudentQuestion):
    citations: list[CitationMetadata] = Field(min_length=1, max_length=12)


class StudentExam(StrictModel):
    exam_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    course: CanonicalExamCourse = SIGNALS_COURSE
    topics: list[str] = Field(min_length=1, max_length=12)
    instructions: list[str] = Field(min_length=1, max_length=20)
    duration_minutes: int | None = Field(default=None, ge=1, le=600)
    total_marks: int = Field(ge=1, le=1000)
    questions: list[StudentQuestion] = Field(min_length=1, max_length=50)


class WorkedSolution(StrictModel):
    question_id: str = Field(pattern=r"^Q[1-9][0-9]{0,2}$")
    final_answer: str = Field(min_length=1, max_length=8000)
    worked_steps: list[str] = Field(min_length=1, max_length=50)
    mark_allocation: list[str] = Field(min_length=1, max_length=30)
    misconceptions_or_checks: list[str] = Field(default_factory=list, max_length=20)
    citations: list[CitationMetadata] = Field(min_length=1, max_length=12)
    correct_option_id: str | None = Field(default=None, pattern=r"^[A-F]$")
    assumptions: list[str] = Field(default_factory=list, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=20)


class AnswerKey(StrictModel):
    exam_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    course: CanonicalExamCourse = SIGNALS_COURSE
    total_marks: int = Field(ge=1, le=1000)
    solutions: list[WorkedSolution] = Field(min_length=1, max_length=50)


class GeneratedExamCandidate(StrictModel):
    blueprint: ExamBlueprint
    generated_questions: list[GeneratedQuestion] = Field(min_length=1, max_length=50)
    student_exam: StudentExam
    answer_key: AnswerKey
    style_metadata: "StyleMetadata"


class GeneratedExamWire(StrictModel):
    """Provider-owned content only; blueprint and style stay deterministic."""

    title: str = Field(min_length=1, max_length=200)
    instructions: list[str] = Field(min_length=1, max_length=20)
    generated_questions: list[GeneratedQuestion] = Field(min_length=1, max_length=50)
    solutions: list[WorkedSolution] = Field(min_length=1, max_length=50)


class StyleMetadata(StrictModel):
    profile_version: str = Field(min_length=1, max_length=80)
    formal_source: Literal[
        "aggregate_signals_past_exam_audit",
        "course_lectures_only",
    ]
    practice_source: Literal[
        "aggregate_signals_assignment_audit",
        "course_lectures_only",
    ]
    factual_source: Literal["signals_lectures_only", "course_lectures_only"]
    past_exam_style_applied: bool
    assignment_style_applied: bool


class SimilarityDecision(StrictModel):
    category: Literal[
        "none",
        "exact_match",
        "high_lexical_overlap",
        "mathematical_structure",
        "trivial_numerical_substitution",
        "within_exam_duplicate",
    ]
    score: float = Field(ge=0.0, le=1.0)
    safe_band: Literal["low", "review", "reject"]
    accepted: bool
    rule_version: str = Field(min_length=1, max_length=80)


class ExamArtifactMetadata(StrictModel):
    exam_id: str = Field(min_length=1, max_length=64)
    thread_id: str = Field(min_length=1, max_length=128)
    course: CanonicalExamCourse = SIGNALS_COURSE
    title: str = Field(min_length=1, max_length=200)
    question_count: int = Field(ge=1, le=50)
    total_marks: int = Field(ge=1, le=1000)
    duration_minutes: int | None = Field(default=None, ge=1, le=600)
    student_filename: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*\.pdf$")
    answer_key_filename: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*\.pdf$")
    status: Literal["completed"] = "completed"


class ValidationIssue(StrictModel):
    code: str = Field(pattern=r"^[a-z][a-z0-9_]{1,79}$")
    field: str | None = Field(default=None, max_length=120)
    message: str = Field(min_length=1, max_length=300)


class ValidationResult(StrictModel):
    valid: bool
    issues: list[ValidationIssue] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def match_validity(self) -> "ValidationResult":
        if self.valid == bool(self.issues):
            raise ValueError("valid must be true exactly when issues is empty")
        return self


class ExamRejectionDiagnostic(StrictModel):
    """Sanitized immutable coordinates for an unpublished exam rejection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    failure_stage: Literal[
        "request_validation",
        "evidence_retrieval",
        "blueprint_construction",
        "request_construction",
        "provider_request",
        "response_extraction",
        "provider_wire_validation",
        "normalization",
        "canonical_validation",
        "canonical_question_validation",
        "math_markup_repair",
        "similarity_validation",
        "canonical_exam_validation",
        "artifact_metadata_validation",
        "unspecified",
    ]
    validation_code: str = Field(pattern=r"^[a-z][a-z0-9_]{1,99}$")
    validation_field: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_.\[\]-]{1,160}$"
    )
    question_key: str | None = Field(default=None, pattern=r"^Q[1-9][0-9]{0,2}$")
    part_key: str | None = Field(
        default=None, pattern=r"^Q[1-9][0-9]{0,2}\.[a-z]$"
    )
    generation_requests: int = Field(default=0, ge=0)
    primary_requests: int = Field(default=0, ge=0)
    technical_retries: int = Field(default=0, ge=0)
    semantic_repairs: int = Field(default=0, ge=0)
    replacement_attempts: int = Field(default=0, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    generation_latency_ms: float | None = Field(default=None, ge=0.0)
    question_primary_requests: int = Field(default=0, ge=0)
    question_technical_retries: int = Field(default=0, ge=0)
    question_semantic_repairs: int = Field(default=0, ge=0)
    question_similarity_replacements: int = Field(default=0, ge=0)
    question_formatting_repairs: int = Field(default=0, ge=0)
    part_semantic_repairs: int | None = Field(default=None, ge=0)
    provider_failure_category: str | None = Field(
        default=None, pattern=r"^[a-z][a-z0-9_]{1,99}$"
    )
    provider_attempt_count: int | None = Field(default=None, ge=1, le=2)
    provider_http_status: int | None = Field(default=None, ge=100, le=599)
    provider_error_code: str | None = Field(
        default=None, pattern=r"^[A-Z][A-Z0-9_]{1,63}$"
    )
    provider_request_sent: bool | None = None
    provider_retryable: bool | None = None


class ExamActivity(StrictModel):
    type: Literal["exam"] = "exam"
    name: Literal[
        "exam_request_validated",
        "exam_evidence_retrieved",
        "exam_blueprint_validated",
        "exam_generation_started",
        "exam_validation_completed",
        "similarity_check_completed",
        "exam_repair_attempted",
        "student_pdf_created",
        "answer_key_pdf_created",
        "exam_completed",
    ]
    status: Literal["completed"] = "completed"


class ExamRunDiagnostics(StrictModel):
    course: CanonicalExamCourse = SIGNALS_COURSE
    topics: list[str] = Field(min_length=1, max_length=12)
    retrieval_calls: int = Field(ge=0, le=12)
    retrieved_results: int = Field(ge=0, le=60)
    unique_evidence_units: int = Field(ge=0, le=60)
    generation_requests: int = Field(ge=0, le=200)
    technical_retries: int = Field(ge=0, le=100)
    semantic_repairs: int = Field(ge=0, le=50)
    replacement_attempts: int = Field(ge=0, le=2)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    retrieval_latency_ms: float = Field(ge=0.0)
    generation_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    validation_status: Literal["passed"] = "passed"
    similarity_status: Literal["passed"] = "passed"
    provider_finish_status: Literal["completed"] = "completed"


class ExamGenerationResponse(StrictModel):
    exam: ExamArtifactMetadata
    activity: list[ExamActivity]
    diagnostics: ExamRunDiagnostics


class ExamGenerationApiRequest(ExamRequest):
    thread_id: str = Field(min_length=1, max_length=128)


class ExamCapabilitiesResponse(StrictModel):
    enabled: bool
    course: CanonicalExamCourse = SIGNALS_COURSE
    selection: Literal["explicit_exam_ui_mode"]
    question_types: list[str]
    conditional_question_types: list[str]
    difficulties: list[str]
    past_exam_style_available: bool
    assignment_style_available: bool
    generator_status: Literal["disabled", "configured", "unavailable"]
