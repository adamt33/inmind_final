"""Private aggregate style profiles derived from the completed local audits."""

from __future__ import annotations

from dataclasses import dataclass

from app.exam_contracts import ExamRequest, StyleMetadata


@dataclass(frozen=True)
class SignalsExamStyleProfile:
    version: str
    formal_problem_count_range: tuple[int, int]
    observed_formal_total_marks: tuple[int, ...]
    formal_structure: tuple[str, ...]
    operation_balance: tuple[str, ...]
    assignment_exercise_count_range: tuple[int, int]
    assignment_structure: tuple[str, ...]
    working_depth: str
    notation_policy: str
    duration_policy: str
    factual_authority: str

    def public_metadata(self, request: ExamRequest) -> StyleMetadata:
        return StyleMetadata(
            profile_version=self.version,
            formal_source="aggregate_signals_past_exam_audit",
            practice_source="aggregate_signals_assignment_audit",
            factual_source="signals_lectures_only",
            past_exam_style_applied=request.past_exam_style,
            assignment_style_applied=request.assignment_style,
        )


SIGNALS_STYLE_PROFILE = SignalsExamStyleProfile(
    version="signals-style-audit-v2",
    formal_problem_count_range=(8, 12),
    observed_formal_total_marks=(100, 105),
    formal_structure=(
        "separately marked problems",
        "explicitly allocated subparts where needed",
        "past-exam structure overrides assignment structure",
    ),
    operation_balance=(
        "calculation and determination are common",
        "plot, sketch, and draw tasks occur regularly",
        "classification and explanation are present",
        "derivation is used selectively",
    ),
    assignment_exercise_count_range=(4, 23),
    assignment_structure=(
        "topic-focused practice progression",
        "lettered or roman subparts where useful",
        "multi-stage calculation and transformation patterns",
    ),
    working_depth="show intermediate steps, units, transforms, and plots when required",
    notation_policy="use only notation and conventions supported by supplied lectures",
    duration_policy="historical duration is unknown; validate only the requested duration",
    factual_authority="Signals and Systems lecture evidence only",
)


def load_signals_style_profile() -> SignalsExamStyleProfile:
    """Return the static profile without opening private historical files."""

    return SIGNALS_STYLE_PROFILE


@dataclass(frozen=True)
class LectureOnlyExamStyleProfile:
    """Provider-independent style boundary for courses without audited exams."""

    version: str = "course-lecture-only-v1"
    factual_authority: str = "Selected course lecture evidence only"
    formal_structure: tuple[str, ...] = (
        "lecture-grounded questions only",
        "deterministic blueprint controls marks and order",
    )
    operation_balance: tuple[str, ...] = (
        "use only question types enabled for the selected course",
    )
    assignment_structure: tuple[str, ...] = ()
    working_depth: str = "show working proportional to the immutable marks"
    notation_policy: str = "use only notation and conventions supported by supplied lectures"
    duration_policy: str = "validate only the requested duration"

    def public_metadata(self, request: ExamRequest) -> StyleMetadata:
        if request.past_exam_style or request.assignment_style:
            raise ValueError("Historical style controls are Signals-only.")
        return StyleMetadata(
            profile_version=self.version,
            formal_source="course_lectures_only",
            practice_source="course_lectures_only",
            factual_source="course_lectures_only",
            past_exam_style_applied=False,
            assignment_style_applied=False,
        )


ExamStyleProfile = SignalsExamStyleProfile | LectureOnlyExamStyleProfile


def load_exam_style_profile(course: str) -> ExamStyleProfile:
    """Select historical style only for the audited flagship course."""

    if course == "Signals and Systems":
        return SIGNALS_STYLE_PROFILE
    return LectureOnlyExamStyleProfile()
