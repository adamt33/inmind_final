"""Single-question Gemini wire contract for Phase 2B.2D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.exam_contracts import (
    AnswerKey,
    ExamBlueprint,
    GeneratedExamCandidate,
    GeneratedQuestion,
    MCQOption,
    QuestionType,
    StudentExam,
    StudentQuestion,
    WorkedSolution,
)


GEMINI_EXAM_QUESTION_WIRE_VERSION = "gemini-exam-question-wire-v1"


class GeminiExamQuestionWireV1(BaseModel):
    """Exactly one provider-authored question and answer."""

    model_config = ConfigDict(extra="forbid")

    question_key: str = Field(min_length=1, max_length=8)
    question_text: str = Field(min_length=1, max_length=8000)
    options: list[str] = Field(max_length=6)
    correct_answer: str = Field(min_length=1, max_length=8000)
    solution_steps: list[str] = Field(min_length=1, max_length=50)
    citation_ids: list[str] = Field(min_length=1, max_length=12)

    @field_validator("question_key", "question_text", "correct_answer")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("wire text must not be blank")
        return value

    @field_validator("options", "solution_steps", "citation_ids")
    @classmethod
    def reject_blank_or_duplicate_list_items(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("wire list items must not be blank")
        if len(value) != len(set(value)):
            raise ValueError("wire list items must be unique")
        return value


class ExamQuestionWireNormalizationError(ValueError):
    """A safe, categorized question normalization failure."""

    def __init__(self, code: str, location: str) -> None:
        super().__init__("Exam question wire normalization failed.")
        self.code = code
        self.location = location


@dataclass(frozen=True)
class GeneratedQuestionBundle:
    question: GeneratedQuestion
    solution: WorkedSolution


def gemini_exam_question_wire_v1_schema() -> dict[str, Any]:
    """Return the shallow six-field Gemini response schema."""

    string_array = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object",
        "properties": {
            "question_key": {"type": "string"},
            "question_text": {"type": "string"},
            "options": string_array,
            "correct_answer": {"type": "string"},
            "solution_steps": string_array,
            "citation_ids": string_array,
        },
        "required": [
            "question_key",
            "question_text",
            "options",
            "correct_answer",
            "solution_steps",
            "citation_ids",
        ],
    }


def normalize_gemini_exam_question_wire_v1(
    context: Any,
    specification: Any,
    wire: GeminiExamQuestionWireV1,
) -> GeneratedQuestionBundle:
    """Merge one provider response with one immutable blueprint item."""

    if wire.question_key != specification.question_id:
        raise ExamQuestionWireNormalizationError(
            "question_key_mismatch", "question_key"
        )
    if set(wire.citation_ids) != set(specification.source_ids):
        raise ExamQuestionWireNormalizationError(
            "citation_set_mismatch", "citation_ids"
        )
    try:
        citations = [context.evidence.citations[item] for item in wire.citation_ids]
    except KeyError as error:
        raise ExamQuestionWireNormalizationError(
            "unknown_citation", "citation_ids"
        ) from error

    if specification.question_type is QuestionType.MCQ:
        if len(wire.options) != specification.mcq_option_count:
            raise ExamQuestionWireNormalizationError(
                "mcq_option_count_mismatch", "options"
            )
        if wire.options.count(wire.correct_answer) != 1:
            raise ExamQuestionWireNormalizationError(
                "mcq_correct_answer_mismatch", "correct_answer"
            )
        options = [
            MCQOption(option_id=chr(ord("A") + index), text=text)
            for index, text in enumerate(wire.options)
        ]
        correct_option_id = options[wire.options.index(wire.correct_answer)].option_id
    else:
        if wire.options:
            raise ExamQuestionWireNormalizationError(
                "unexpected_non_mcq_options", "options"
            )
        options = []
        correct_option_id = None

    if specification.question_type in {
        QuestionType.CALCULATION,
        QuestionType.DERIVATION,
    } and len(wire.solution_steps) < 2:
        raise ExamQuestionWireNormalizationError(
            "incomplete_worked_solution", "solution_steps"
        )

    # The compact provider contract intentionally has no redundant data field.
    # For canonical calculation/visual questions, the exact authored prompt is
    # retained as the authoritative stated-data record; no text is inferred.
    stated_data = (
        [wire.question_text]
        if specification.question_type
        in {QuestionType.CALCULATION, QuestionType.VISUAL_INTERPRETATION}
        else []
    )
    mark_allocation = _deterministic_mark_allocation(
        specification.marks, len(wire.solution_steps)
    )
    question = GeneratedQuestion(
        question_id=specification.question_id,
        question_type=specification.question_type,
        difficulty=specification.difficulty,
        prompt=wire.question_text,
        marks=specification.marks,
        options=options,
        provided_formulas_data=stated_data,
        citations=citations,
    )
    solution = WorkedSolution(
        question_id=specification.question_id,
        final_answer=wire.correct_answer,
        worked_steps=wire.solution_steps,
        mark_allocation=mark_allocation,
        citations=citations,
        correct_option_id=correct_option_id,
    )
    return GeneratedQuestionBundle(question=question, solution=solution)


def assemble_exam_candidate(
    context: Any,
    bundles: list[GeneratedQuestionBundle],
    *,
    blueprint: ExamBlueprint | None = None,
) -> GeneratedExamCandidate:
    """Assemble canonical artifacts only from already accepted questions."""

    selected_blueprint = blueprint or context.blueprint
    questions = [item.question for item in bundles]
    solutions = [item.solution for item in bundles]
    student_questions = [
        StudentQuestion.model_validate(question.model_dump(exclude={"citations"}))
        for question in questions
    ]
    title = f"{context.request.course} Exam"
    return GeneratedExamCandidate(
        blueprint=selected_blueprint,
        generated_questions=questions,
        student_exam=StudentExam(
            exam_id=context.exam_id,
            title=title,
            course=context.request.course,
            topics=context.request.topics,
            instructions=[
                "Answer all questions.",
                "Show all required working and use the stated conventions.",
            ],
            duration_minutes=context.request.duration_minutes,
            total_marks=selected_blueprint.total_marks,
            questions=student_questions,
        ),
        answer_key=AnswerKey(
            exam_id=context.exam_id,
            title=title,
            course=context.request.course,
            total_marks=selected_blueprint.total_marks,
            solutions=solutions,
        ),
        style_metadata=context.style_profile.public_metadata(context.request),
    )


def _deterministic_mark_allocation(total_marks: int, step_count: int) -> list[str]:
    """Allocate marks to principle, working, and conclusion by stable weights."""

    count = max(1, step_count)
    if count == 1:
        return [f"Complete correct response: {total_marks} mark(s)"]
    # The conclusion is important, while the substantive middle working receives
    # the largest collective share. Every authored step must still earn a mark.
    weights = [2] + ([3] * max(0, count - 2)) + [2]
    base_marks = [1] * count
    remaining = total_marks - count
    if remaining < 0:
        raise ExamQuestionWireNormalizationError(
            "mark_allocation_impossible", "solution_steps"
        )
    weight_total = sum(weights)
    quotas = [remaining * weight / weight_total for weight in weights]
    marks = [base_marks[index] + int(quota) for index, quota in enumerate(quotas)]
    leftover = total_marks - sum(marks)
    order = sorted(
        range(count),
        key=lambda index: (-(quotas[index] - int(quotas[index])), index),
    )
    for index in order[:leftover]:
        marks[index] += 1
    labels = [
        "Method or governing principle",
        *[f"Substantive working step {index}" for index in range(2, count)],
        "Final result and conclusion",
    ]
    return [
        f"{label}: {mark} mark(s)"
        for label, mark in zip(labels, marks, strict=True)
    ]
