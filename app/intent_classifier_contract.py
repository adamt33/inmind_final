"""Framework-neutral contract for CoursePilot intent classification."""

from __future__ import annotations

from typing import Final, Literal, Mapping

CoursePilotIntent = Literal[
    "grounded_academic_answer",
    "concept_explanation",
    "exercise_generation",
    "session_planning",
    "explicit_visual_question",
    "tutor_discovery",
    "scheduling",
    "clarification_or_unsupported",
]

INTENT_LABELS: Final[tuple[CoursePilotIntent, ...]] = (
    "grounded_academic_answer",
    "concept_explanation",
    "exercise_generation",
    "session_planning",
    "explicit_visual_question",
    "tutor_discovery",
    "scheduling",
    "clarification_or_unsupported",
)

CONTEXT_FIELDS: Final[tuple[str, ...]] = (
    "has_course_context",
    "has_tutor_context",
    "has_pending_booking",
    "has_prior_academic_context",
)


def serialize_classifier_input(
    message: str,
    context: Mapping[str, bool],
) -> str:
    """Serialize only the message and four allowlisted boolean flags."""

    cleaned = " ".join(str(message or "").split())
    if not cleaned:
        raise ValueError("classifier message must not be blank")
    if len(cleaned) > 1_000:
        raise ValueError("classifier message is too long")
    if set(context) != set(CONTEXT_FIELDS) or any(
        not isinstance(context[field], bool) for field in CONTEXT_FIELDS
    ):
        raise ValueError("classifier context must contain four booleans")
    values = " ".join(
        f"{field.removeprefix('has_')}={'yes' if context[field] else 'no'}"
        for field in CONTEXT_FIELDS
    )
    return f"{cleaned} [SAFE_CONTEXT] {values}"
