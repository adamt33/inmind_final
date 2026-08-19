"""Deterministic Signals exam blueprint construction."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

from app.exam_contracts import (
    BlueprintQuestionSpecification,
    Difficulty,
    ExamBlueprint,
    ExamRequest,
    QuestionType,
)


_MIXED_DIFFICULTIES = ("introductory", "intermediate", "advanced")
_TYPE_MARK_WEIGHTS = {
    QuestionType.MCQ: Fraction(1, 2),
    QuestionType.SHORT_ANSWER: Fraction(3, 4),
    QuestionType.CONCEPTUAL: Fraction(1, 1),
    QuestionType.CALCULATION: Fraction(3, 2),
    QuestionType.DERIVATION: Fraction(2, 1),
    QuestionType.VISUAL_INTERPRETATION: Fraction(3, 2),
    QuestionType.CODE_OR_STRUCTURED_RESPONSE: Fraction(3, 2),
}


def build_exam_blueprint(
    request: ExamRequest,
    *,
    exam_id: str,
    topic_source_ids: Mapping[str, tuple[str, ...]],
) -> ExamBlueprint:
    """Allocate count, type, topic, difficulty, marks, and evidence exactly."""

    for topic in request.topics:
        if not topic_source_ids.get(topic):
            raise ValueError("Every requested topic requires lecture evidence")
    total_marks = request.total_marks or request.question_count * 10
    assigned_types = [
        request.question_types[offset % len(request.question_types)]
        for offset in range(request.question_count)
    ]
    assigned_topics = [
        request.topics[offset % len(request.topics)]
        for offset in range(request.question_count)
    ]
    assigned_difficulties = [
        (
            _MIXED_DIFFICULTIES[offset % len(_MIXED_DIFFICULTIES)]
            if request.difficulty is Difficulty.MIXED
            else request.difficulty.value
        )
        for offset in range(request.question_count)
    ]
    marks_by_question = allocate_question_marks(
        assigned_types,
        assigned_difficulties,
        total_marks=total_marks,
    )
    specifications = []
    for offset in range(request.question_count):
        question_type = assigned_types[offset]
        topic = assigned_topics[offset]
        difficulty = assigned_difficulties[offset]
        marks = marks_by_question[offset]
        source_ids = list(topic_source_ids[topic][:2])
        specifications.append(
            BlueprintQuestionSpecification(
                question_id=f"Q{offset + 1}",
                question_type=question_type,
                difficulty=difficulty,
                topic=topic,
                marks=marks,
                source_ids=source_ids,
                mcq_option_count=4 if question_type is QuestionType.MCQ else None,
                requires_subparts=(
                    request.assignment_style
                    and question_type
                    in {
                        QuestionType.CALCULATION,
                        QuestionType.DERIVATION,
                        QuestionType.VISUAL_INTERPRETATION,
                    }
                ),
                requires_plot=question_type is QuestionType.VISUAL_INTERPRETATION,
                requires_derivation_steps=question_type is QuestionType.DERIVATION,
            )
        )
    return ExamBlueprint(
        exam_id=exam_id,
        course=request.course,
        topics=request.topics,
        duration_minutes=request.duration_minutes,
        total_marks=total_marks,
        question_specs=specifications,
    )


def allocate_question_marks(
    question_types: list[QuestionType],
    difficulties: list[str],
    *,
    total_marks: int,
) -> list[int]:
    """Allocate immutable integer marks by task complexity via largest remainder."""

    if not question_types or len(question_types) != len(difficulties):
        raise ValueError("Question mark allocation requires aligned inputs")
    if total_marks < len(question_types):
        raise ValueError("Total marks cannot be distributed safely")
    difficulty_weight = {
        "introductory": Fraction(9, 10),
        "intermediate": Fraction(1, 1),
        "advanced": Fraction(6, 5),
    }
    weights = [
        _TYPE_MARK_WEIGHTS[item] * difficulty_weight[difficulty]
        for item, difficulty in zip(question_types, difficulties, strict=True)
    ]
    discretionary = total_marks - len(question_types)
    weight_total = sum(weights, start=Fraction(0, 1))
    quotas = [Fraction(discretionary, 1) * item / weight_total for item in weights]
    marks = [1 + int(item) for item in quotas]
    remaining = total_marks - sum(marks)
    order = sorted(
        range(len(quotas)),
        key=lambda index: (-(quotas[index] - int(quotas[index])), index),
    )
    for index in order[:remaining]:
        marks[index] += 1
    return marks
