"""Versioned canonical contracts for explicit exam question parts."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from app.exam_contracts import (
    CanonicalExamCourse,
    CitationMetadata,
    MCQOption,
    QuestionType,
    SIGNALS_COURSE,
    StrictModel,
    StyleMetadata,
)


EXAM_PARTS_SCHEMA_VERSION = "2.0"


class BlueprintPartSpecification(StrictModel):
    part_key: str = Field(pattern=r"^Q[1-9][0-9]{0,2}\.[a-z]$")
    marks: int = Field(ge=1, le=200)
    cognitive_purpose: Literal[
        "focused_response",
        "establish_relation",
        "perform_calculation",
        "derive_result",
        "interpret_or_verify",
    ]
    required_output: str = Field(min_length=1, max_length=300)
    source_ids: list[str] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def unique_sources(self) -> "BlueprintPartSpecification":
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("part source identifiers must be unique")
        return self


class BlueprintQuestionSpecificationV2(StrictModel):
    question_key: str = Field(pattern=r"^Q[1-9][0-9]{0,2}$")
    question_type: QuestionType
    difficulty: Literal["introductory", "intermediate", "advanced"]
    topic: str = Field(min_length=1, max_length=160)
    marks: int = Field(ge=1, le=200)
    source_ids: list[str] = Field(min_length=1, max_length=12)
    parts: list[BlueprintPartSpecification] = Field(min_length=1, max_length=6)
    mcq_option_count: int | None = Field(default=None, ge=2, le=6)

    @model_validator(mode="after")
    def validate_part_blueprint(self) -> "BlueprintQuestionSpecificationV2":
        expected = [f"{self.question_key}.{chr(ord('a') + index)}" for index in range(len(self.parts))]
        if [part.part_key for part in self.parts] != expected:
            raise ValueError("part keys must be stable, ordered, and sequential")
        if sum(part.marks for part in self.parts) != self.marks:
            raise ValueError("part marks must equal question marks")
        if self.question_type is QuestionType.MCQ:
            if len(self.parts) != 1 or self.mcq_option_count is None:
                raise ValueError("MCQ questions require exactly one part and options")
        elif self.mcq_option_count is not None:
            raise ValueError("only MCQ questions may declare options")
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("question source identifiers must be unique")
        return self


class ExamBlueprintV2(StrictModel):
    schema_version: Literal["2.0"] = "2.0"
    exam_id: str = Field(min_length=1, max_length=64)
    course: CanonicalExamCourse = SIGNALS_COURSE
    topics: list[str] = Field(min_length=1, max_length=12)
    duration_minutes: int = Field(ge=1, le=600)
    total_marks: int = Field(ge=1, le=1000)
    question_specs: list[BlueprintQuestionSpecificationV2] = Field(
        min_length=1, max_length=50
    )


class StudentQuestionPart(StrictModel):
    part_key: str = Field(pattern=r"^Q[1-9][0-9]{0,2}\.[a-z]$")
    prompt: str = Field(min_length=1, max_length=8000)
    required_output: str = Field(min_length=1, max_length=300)
    marks: int = Field(ge=1, le=200)
    options: list[MCQOption] = Field(default_factory=list, max_length=6)


class GeneratedQuestionPart(StudentQuestionPart):
    citations: list[CitationMetadata] = Field(min_length=1, max_length=12)


class StudentQuestionV2(StrictModel):
    question_key: str = Field(pattern=r"^Q[1-9][0-9]{0,2}$")
    question_type: QuestionType
    difficulty: Literal["introductory", "intermediate", "advanced"]
    shared_stem: str = Field(min_length=1, max_length=8000)
    marks: int = Field(ge=1, le=200)
    parts: list[StudentQuestionPart] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def validate_parts(self) -> "StudentQuestionV2":
        if sum(part.marks for part in self.parts) != self.marks:
            raise ValueError("student part marks must equal question marks")
        if self.question_type is QuestionType.MCQ:
            if len(self.parts) != 1 or len(self.parts[0].options) < 2:
                raise ValueError("MCQ questions require one part with options")
        elif any(part.options for part in self.parts):
            raise ValueError("only MCQ parts may contain options")
        return self


class GeneratedQuestionV2(StudentQuestionV2):
    parts: list[GeneratedQuestionPart] = Field(min_length=1, max_length=6)


class WorkedSolutionPart(StrictModel):
    part_key: str = Field(pattern=r"^Q[1-9][0-9]{0,2}\.[a-z]$")
    correct_answer: str = Field(min_length=1, max_length=8000)
    worked_steps: list[str] = Field(min_length=1, max_length=50)
    marks: int = Field(ge=1, le=200)
    mark_allocation: list[str] = Field(min_length=1, max_length=30)
    citations: list[CitationMetadata] = Field(min_length=1, max_length=12)
    correct_option_id: str | None = Field(default=None, pattern=r"^[A-F]$")


class AnswerKeyQuestionV2(StrictModel):
    question_key: str = Field(pattern=r"^Q[1-9][0-9]{0,2}$")
    shared_stem: str = Field(min_length=1, max_length=8000)
    question_type: QuestionType
    difficulty: Literal["introductory", "intermediate", "advanced"]
    marks: int = Field(ge=1, le=200)
    parts: list[WorkedSolutionPart] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def validate_marks(self) -> "AnswerKeyQuestionV2":
        if sum(part.marks for part in self.parts) != self.marks:
            raise ValueError("answer-key part marks must equal question marks")
        return self


class StudentExamV2(StrictModel):
    schema_version: Literal["2.0"] = "2.0"
    exam_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    course: CanonicalExamCourse = SIGNALS_COURSE
    topics: list[str] = Field(min_length=1, max_length=12)
    instructions: list[str] = Field(min_length=1, max_length=20)
    duration_minutes: int | None = Field(default=None, ge=1, le=600)
    total_marks: int = Field(ge=1, le=1000)
    questions: list[StudentQuestionV2] = Field(min_length=1, max_length=50)


class AnswerKeyV2(StrictModel):
    schema_version: Literal["2.0"] = "2.0"
    exam_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    course: CanonicalExamCourse = SIGNALS_COURSE
    total_marks: int = Field(ge=1, le=1000)
    solutions: list[AnswerKeyQuestionV2] = Field(min_length=1, max_length=50)


class GeneratedExamCandidateV2(StrictModel):
    schema_version: Literal["2.0"] = "2.0"
    blueprint: ExamBlueprintV2
    generated_questions: list[GeneratedQuestionV2] = Field(min_length=1, max_length=50)
    student_exam: StudentExamV2
    answer_key: AnswerKeyV2
    style_metadata: StyleMetadata
