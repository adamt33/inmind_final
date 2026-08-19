"""Deterministic explicit-part blueprint construction for Phase 2B.4."""

from __future__ import annotations

from collections.abc import Mapping

from app.exam_blueprint import allocate_question_marks
from app.exam_contracts import Difficulty, ExamRequest, QuestionType
from app.exam_parts_contracts import (
    BlueprintPartSpecification,
    BlueprintQuestionSpecificationV2,
    ExamBlueprintV2,
)


_MIXED_DIFFICULTIES = ("introductory", "intermediate", "advanced")


def build_exam_parts_blueprint(
    request: ExamRequest,
    *,
    exam_id: str,
    topic_source_ids: Mapping[str, tuple[str, ...]],
) -> ExamBlueprintV2:
    """Freeze question and independently gradable part structure before generation."""

    for topic in request.topics:
        if not topic_source_ids.get(topic):
            raise ValueError("Every requested topic requires lecture evidence")
    total_marks = request.total_marks or request.question_count * 10
    types = [
        request.question_types[index % len(request.question_types)]
        for index in range(request.question_count)
    ]
    topics = [request.topics[index % len(request.topics)] for index in range(request.question_count)]
    difficulties = [
        (
            _MIXED_DIFFICULTIES[index % len(_MIXED_DIFFICULTIES)]
            if request.difficulty is Difficulty.MIXED
            else request.difficulty.value
        )
        for index in range(request.question_count)
    ]
    marks = allocate_question_marks(types, difficulties, total_marks=total_marks)
    questions: list[BlueprintQuestionSpecificationV2] = []
    for index, (question_type, topic, difficulty, question_marks) in enumerate(
        zip(types, topics, difficulties, marks, strict=True), start=1
    ):
        question_key = f"Q{index}"
        source_ids = list(topic_source_ids[topic][:2])
        purposes = _part_purposes(question_type, question_marks)
        part_marks = _allocate_part_marks(question_marks, len(purposes))
        parts = [
            BlueprintPartSpecification(
                part_key=f"{question_key}.{chr(ord('a') + offset)}",
                marks=part_marks[offset],
                cognitive_purpose=purpose,
                required_output=_required_output(purpose),
                source_ids=source_ids,
            )
            for offset, purpose in enumerate(purposes)
        ]
        questions.append(
            BlueprintQuestionSpecificationV2(
                question_key=question_key,
                question_type=question_type,
                difficulty=difficulty,
                topic=topic,
                marks=question_marks,
                source_ids=source_ids,
                parts=parts,
                mcq_option_count=4 if question_type is QuestionType.MCQ else None,
            )
        )
    return ExamBlueprintV2(
        exam_id=exam_id,
        course=request.course,
        topics=request.topics,
        duration_minutes=request.duration_minutes,
        total_marks=total_marks,
        question_specs=questions,
    )


def _part_purposes(question_type: QuestionType, marks: int) -> tuple[str, ...]:
    if question_type is QuestionType.DERIVATION and marks >= 15:
        return ("establish_relation", "derive_result", "interpret_or_verify")
    if question_type in {
        QuestionType.CALCULATION,
        QuestionType.DERIVATION,
        QuestionType.VISUAL_INTERPRETATION,
    } and marks >= 10:
        return ("establish_relation", "perform_calculation")
    return ("focused_response",)


def _required_output(purpose: str) -> str:
    return {
        "focused_response": "Provide one focused answer to the part prompt.",
        "establish_relation": "State one governing relation, setup, or principle.",
        "perform_calculation": "Compute one requested result and state it clearly.",
        "derive_result": "Derive one requested result in ordered steps.",
        "interpret_or_verify": "Provide one interpretation or verification of the preceding result.",
    }[purpose]


def _allocate_part_marks(total: int, count: int) -> list[int]:
    marks = [total // count] * count
    for index in range(total % count):
        marks[index] += 1
    if any(mark < 1 for mark in marks):
        raise ValueError("Question marks cannot support the required parts")
    return marks
