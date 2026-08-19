"""Canonical CoursePilot course names understood by TutorConnect."""

from __future__ import annotations


CANONICAL_COURSES: tuple[str, ...] = (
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
)

COURSE_ALIASES: dict[str, str] = {
    **{course.casefold(): course for course in CANONICAL_COURSES},
    "database": "Database Systems",
    "llms": "Large Language Models",
}


def normalize_course(value: str) -> str | None:
    """Resolve only exact canonical names and explicitly approved aliases."""

    cleaned = " ".join(str(value).strip().split())
    return COURSE_ALIASES.get(cleaned.casefold())
