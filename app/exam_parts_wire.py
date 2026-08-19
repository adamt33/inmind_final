"""Shallow Gemini wire and strict normalization for explicit exam parts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.exam_contracts import MCQOption, QuestionType
from app.exam_parts_contracts import (
    AnswerKeyQuestionV2,
    AnswerKeyV2,
    BlueprintPartSpecification,
    BlueprintQuestionSpecificationV2,
    GeneratedExamCandidateV2,
    GeneratedQuestionPart,
    GeneratedQuestionV2,
    StudentExamV2,
    StudentQuestionPart,
    StudentQuestionV2,
    WorkedSolutionPart,
)
from app.exam_question_wire import _deterministic_mark_allocation


GEMINI_EXAM_PARTS_WIRE_VERSION = "gemini-exam-parts-wire-v1"


class GeminiExamPartWireV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part_key: str = Field(min_length=1, max_length=12)
    part_prompt: str = Field(min_length=1, max_length=8000)
    options: list[str] = Field(max_length=6)
    correct_answer: str = Field(min_length=1, max_length=8000)
    solution_steps: list[str] = Field(min_length=1, max_length=50)
    citation_ids: list[str] = Field(min_length=1, max_length=12)

    @field_validator("part_key", "part_prompt", "correct_answer")
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("wire text must not be blank")
        return value

    @field_validator("options", "solution_steps", "citation_ids")
    @classmethod
    def safe_lists(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("wire list values must not be blank")
        if len(value) != len(set(value)):
            raise ValueError("wire list values must be unique")
        return value


class GeminiExamQuestionPartsWireV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_key: str = Field(min_length=1, max_length=8)
    shared_stem: str = Field(min_length=1, max_length=8000)
    parts: list[GeminiExamPartWireV1] = Field(min_length=1, max_length=6)


class GeminiExamPartRepairWireV1(GeminiExamPartWireV1):
    question_key: str = Field(min_length=1, max_length=8)


class ExamPartsWireNormalizationError(ValueError):
    def __init__(self, code: str, location: str) -> None:
        super().__init__("Exam parts wire normalization failed.")
        self.code = code
        self.location = location


@dataclass(frozen=True)
class GeneratedQuestionPartsBundle:
    question: GeneratedQuestionV2
    solution: AnswerKeyQuestionV2


def gemini_exam_parts_wire_v1_schema() -> dict[str, Any]:
    string_array = {"type": "array", "items": {"type": "string"}}
    part = {
        "type": "object",
        "properties": {
            "part_key": {"type": "string"},
            "part_prompt": {"type": "string"},
            "options": string_array,
            "correct_answer": {"type": "string"},
            "solution_steps": string_array,
            "citation_ids": string_array,
        },
        "required": [
            "part_key",
            "part_prompt",
            "options",
            "correct_answer",
            "solution_steps",
            "citation_ids",
        ],
    }
    return {
        "type": "object",
        "properties": {
            "question_key": {"type": "string"},
            "shared_stem": {"type": "string"},
            "parts": {"type": "array", "items": part},
        },
        "required": ["question_key", "shared_stem", "parts"],
    }


def gemini_exam_part_repair_wire_v1_schema() -> dict[str, Any]:
    schema = gemini_exam_parts_wire_v1_schema()["properties"]["parts"]["items"].copy()
    properties = dict(schema["properties"])
    properties["question_key"] = {"type": "string"}
    return {
        "type": "object",
        "properties": properties,
        "required": ["question_key", *schema["required"]],
    }


def normalize_question_parts_wire_v1(
    context: Any,
    specification: BlueprintQuestionSpecificationV2,
    wire: GeminiExamQuestionPartsWireV1,
) -> GeneratedQuestionPartsBundle:
    if wire.question_key != specification.question_key:
        raise ExamPartsWireNormalizationError("question_key_mismatch", "question_key")
    expected_keys = [part.part_key for part in specification.parts]
    observed_keys = [part.part_key for part in wire.parts]
    if len(observed_keys) != len(set(observed_keys)):
        raise ExamPartsWireNormalizationError("duplicate_part_key", "parts")
    if set(observed_keys) != set(expected_keys):
        code = "missing_or_unknown_part_key"
        raise ExamPartsWireNormalizationError(code, "parts")
    if observed_keys != expected_keys:
        raise ExamPartsWireNormalizationError("reordered_part_key", "parts")
    generated_parts: list[GeneratedQuestionPart] = []
    solutions: list[WorkedSolutionPart] = []
    for part_spec, part_wire in zip(specification.parts, wire.parts, strict=True):
        generated, solution = _normalize_part(context, specification, part_spec, part_wire)
        generated_parts.append(generated)
        solutions.append(solution)
    question = GeneratedQuestionV2(
        question_key=specification.question_key,
        question_type=specification.question_type,
        difficulty=specification.difficulty,
        shared_stem=wire.shared_stem,
        marks=specification.marks,
        parts=generated_parts,
    )
    solution = AnswerKeyQuestionV2(
        question_key=specification.question_key,
        shared_stem=wire.shared_stem,
        question_type=specification.question_type,
        difficulty=specification.difficulty,
        marks=specification.marks,
        parts=solutions,
    )
    return GeneratedQuestionPartsBundle(question=question, solution=solution)


def apply_part_repair_wire_v1(
    context: Any,
    specification: BlueprintQuestionSpecificationV2,
    original: GeneratedQuestionPartsBundle,
    part_key: str,
    wire: GeminiExamPartRepairWireV1,
) -> GeneratedQuestionPartsBundle:
    if wire.question_key != specification.question_key:
        raise ExamPartsWireNormalizationError("question_key_mismatch", "question_key")
    if wire.part_key != part_key:
        raise ExamPartsWireNormalizationError("part_key_mismatch", "part_key")
    try:
        part_spec = next(part for part in specification.parts if part.part_key == part_key)
    except StopIteration:
        raise ExamPartsWireNormalizationError("unknown_part_key", "part_key") from None
    generated, solution = _normalize_part(context, specification, part_spec, wire)
    generated_parts = [generated if part.part_key == part_key else part for part in original.question.parts]
    solution_parts = [solution if part.part_key == part_key else part for part in original.solution.parts]
    return GeneratedQuestionPartsBundle(
        question=original.question.model_copy(update={"parts": generated_parts}),
        solution=original.solution.model_copy(update={"parts": solution_parts}),
    )


def _normalize_part(
    context: Any,
    specification: BlueprintQuestionSpecificationV2,
    part_spec: BlueprintPartSpecification,
    wire: GeminiExamPartWireV1,
) -> tuple[GeneratedQuestionPart, WorkedSolutionPart]:
    if wire.part_key != part_spec.part_key:
        raise ExamPartsWireNormalizationError("part_key_mismatch", "part_key")
    if set(wire.citation_ids) != set(part_spec.source_ids):
        raise ExamPartsWireNormalizationError("citation_set_mismatch", "citation_ids")
    try:
        citations = [context.evidence.citations[source_id] for source_id in wire.citation_ids]
    except KeyError:
        raise ExamPartsWireNormalizationError("unknown_citation", "citation_ids") from None
    if specification.question_type is QuestionType.MCQ:
        if len(wire.options) != specification.mcq_option_count:
            raise ExamPartsWireNormalizationError("mcq_option_count_mismatch", "options")
        if wire.options.count(wire.correct_answer) != 1:
            raise ExamPartsWireNormalizationError("mcq_correct_answer_mismatch", "correct_answer")
        options = [
            MCQOption(option_id=chr(ord("A") + index), text=value)
            for index, value in enumerate(wire.options)
        ]
        correct_option_id = options[wire.options.index(wire.correct_answer)].option_id
    else:
        if wire.options:
            raise ExamPartsWireNormalizationError("unexpected_non_mcq_options", "options")
        options = []
        correct_option_id = None
    return (
        GeneratedQuestionPart(
            part_key=part_spec.part_key,
            prompt=wire.part_prompt,
            required_output=part_spec.required_output,
            marks=part_spec.marks,
            options=options,
            citations=citations,
        ),
        WorkedSolutionPart(
            part_key=part_spec.part_key,
            correct_answer=wire.correct_answer,
            worked_steps=wire.solution_steps,
            marks=part_spec.marks,
            mark_allocation=_deterministic_mark_allocation(
                part_spec.marks, len(wire.solution_steps)
            ),
            citations=citations,
            correct_option_id=correct_option_id,
        ),
    )


def assemble_parts_candidate(
    context: Any,
    bundles: list[GeneratedQuestionPartsBundle],
) -> GeneratedExamCandidateV2:
    generated = [bundle.question for bundle in bundles]
    student_questions = [
        StudentQuestionV2(
            question_key=item.question_key,
            question_type=item.question_type,
            difficulty=item.difficulty,
            shared_stem=item.shared_stem,
            marks=item.marks,
            parts=[
                StudentQuestionPart.model_validate(part.model_dump(exclude={"citations"}))
                for part in item.parts
            ],
        )
        for item in generated
    ]
    title = f"{context.request.course} Exam"
    return GeneratedExamCandidateV2(
        blueprint=context.blueprint,
        generated_questions=generated,
        student_exam=StudentExamV2(
            exam_id=context.exam_id,
            title=title,
            course=context.request.course,
            topics=context.request.topics,
            instructions=[
                "Answer all questions and every labeled part.",
                "Show all required working and use the stated conventions.",
            ],
            duration_minutes=context.request.duration_minutes,
            total_marks=context.blueprint.total_marks,
            questions=student_questions,
        ),
        answer_key=AnswerKeyV2(
            exam_id=context.exam_id,
            title=title,
            course=context.request.course,
            total_marks=context.blueprint.total_marks,
            solutions=[bundle.solution for bundle in bundles],
        ),
        style_metadata=context.style_profile.public_metadata(context.request),
    )
