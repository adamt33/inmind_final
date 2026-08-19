"""Compact Gemini transport contract for the Signals Exam Generator.

The provider supplies only authored academic content.  The immutable blueprint
continues to own routing, structure, difficulty, marks, and source selection.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.exam_contracts import (
    AnswerKey,
    GeneratedExamCandidate,
    GeneratedQuestion,
    MCQOption,
    QuestionType,
    StudentExam,
    StudentQuestion,
    WorkedSolution,
)


GEMINI_EXAM_WIRE_VERSION = "gemini-exam-wire-v1"


class _StrictWireModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeminiExamQuestionWireV1(_StrictWireModel):
    """One shallow, uniform provider-authored question record."""

    question_key: str = Field(min_length=1, max_length=8)
    question_text: str = Field(min_length=1, max_length=8000)
    options: list[str] = Field(max_length=6)
    correct_answer: str = Field(min_length=1, max_length=8000)
    worked_solution_steps: list[str] = Field(min_length=1, max_length=50)
    citation_ids: list[str] = Field(min_length=1, max_length=12)
    provided_formulas_data: list[str] = Field(max_length=20)
    mark_allocation: list[str] = Field(min_length=1, max_length=30)
    assumptions: list[str] = Field(max_length=20)

    @field_validator(
        "question_text",
        "correct_answer",
        mode="after",
    )
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("wire text must not be blank")
        return value

    @field_validator(
        "options",
        "worked_solution_steps",
        "citation_ids",
        "provided_formulas_data",
        "mark_allocation",
        "assumptions",
        mode="after",
    )
    @classmethod
    def reject_blank_list_items(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("wire list items must not be blank")
        return value


class GeminiExamWireV1(_StrictWireModel):
    questions: list[GeminiExamQuestionWireV1] = Field(min_length=1, max_length=50)


class ExamWireNormalizationError(ValueError):
    """A compact response cannot be merged with the immutable blueprint."""


def gemini_exam_wire_v1_schema() -> dict[str, Any]:
    """Return the deliberately shallow schema sent to Gemini.

    Bounds and extra-field rejection stay in the strict local Pydantic model.
    Omitting them here keeps the provider schema within Gemini's supported
    structured-output subset without weakening local validation.
    """

    string_array = {"type": "array", "items": {"type": "string"}}
    question = {
        "type": "object",
        "properties": {
            "question_key": {"type": "string"},
            "question_text": {"type": "string"},
            "options": string_array,
            "correct_answer": {"type": "string"},
            "worked_solution_steps": string_array,
            "citation_ids": string_array,
            "provided_formulas_data": string_array,
            "mark_allocation": string_array,
            "assumptions": string_array,
        },
        "required": [
            "question_key",
            "question_text",
            "options",
            "correct_answer",
            "worked_solution_steps",
            "citation_ids",
            "provided_formulas_data",
            "mark_allocation",
            "assumptions",
        ],
    }
    return {
        "type": "object",
        "properties": {"questions": {"type": "array", "items": question}},
        "required": ["questions"],
    }


def normalize_gemini_exam_wire_v1(
    context: Any,
    wire: GeminiExamWireV1,
) -> GeneratedExamCandidate:
    """Merge provider-authored content with immutable blueprint fields."""

    specs = context.blueprint.question_specs
    expected_keys = [spec.question_id for spec in specs]
    returned_keys = [item.question_key for item in wire.questions]
    if len(returned_keys) != len(set(returned_keys)):
        raise ExamWireNormalizationError("duplicate question key")
    if returned_keys != expected_keys:
        raise ExamWireNormalizationError("question keys do not match blueprint order")

    allowed_citations = context.evidence.citations
    generated_questions: list[GeneratedQuestion] = []
    solutions: list[WorkedSolution] = []
    for spec, item in zip(specs, wire.questions, strict=True):
        if len(item.citation_ids) != len(set(item.citation_ids)):
            raise ExamWireNormalizationError("duplicate citation identifier")
        if set(item.citation_ids) != set(spec.source_ids):
            raise ExamWireNormalizationError("citation identifiers differ from blueprint")
        try:
            citations = [allowed_citations[source_id] for source_id in item.citation_ids]
        except KeyError as error:
            raise ExamWireNormalizationError("unknown citation identifier") from error

        if spec.question_type is QuestionType.MCQ:
            if len(item.options) != spec.mcq_option_count:
                raise ExamWireNormalizationError("MCQ option count differs from blueprint")
            if len(set(item.options)) != len(item.options):
                raise ExamWireNormalizationError("MCQ options must be unique")
            if item.options.count(item.correct_answer) != 1:
                raise ExamWireNormalizationError(
                    "MCQ correct answer must exactly match one option"
                )
            options = [
                MCQOption(option_id=chr(ord("A") + index), text=text)
                for index, text in enumerate(item.options)
            ]
            correct_option_id = options[item.options.index(item.correct_answer)].option_id
        else:
            if item.options:
                raise ExamWireNormalizationError("non-MCQ options must be empty")
            options = []
            correct_option_id = None

        question = GeneratedQuestion(
            question_id=spec.question_id,
            question_type=spec.question_type,
            difficulty=spec.difficulty,
            prompt=item.question_text,
            marks=spec.marks,
            options=options,
            provided_formulas_data=item.provided_formulas_data,
            citations=citations,
        )
        solution = WorkedSolution(
            question_id=spec.question_id,
            final_answer=item.correct_answer,
            worked_steps=item.worked_solution_steps,
            mark_allocation=item.mark_allocation,
            citations=citations,
            correct_option_id=correct_option_id,
            assumptions=item.assumptions,
        )
        generated_questions.append(question)
        solutions.append(solution)

    title = "Signals and Systems Exam"
    instructions = [
        "Answer all questions.",
        "Show all required working and use the stated conventions.",
    ]
    student_questions = [
        StudentQuestion.model_validate(question.model_dump(exclude={"citations"}))
        for question in generated_questions
    ]
    return GeneratedExamCandidate(
        blueprint=context.blueprint,
        generated_questions=generated_questions,
        student_exam=StudentExam(
            exam_id=context.exam_id,
            title=title,
            course=context.request.course,
            topics=context.request.topics,
            instructions=instructions,
            duration_minutes=context.request.duration_minutes,
            total_marks=context.blueprint.total_marks,
            questions=student_questions,
        ),
        answer_key=AnswerKey(
            exam_id=context.exam_id,
            title=title,
            course=context.request.course,
            total_marks=context.blueprint.total_marks,
            solutions=solutions,
        ),
        style_metadata=context.style_profile.public_metadata(context.request),
    )
