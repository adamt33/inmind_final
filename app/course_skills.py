"""Immutable course-domain capability profiles for exercise generation.

These profiles are configuration selected from an already validated active course.
They are not agents, retrieval sources, prompts, or factual authorities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


SkillExerciseType = Literal[
    "conceptual", "calculation", "application", "analysis", "code", "comparison"
]
DisciplineFamily = Literal[
    "mathematical_engineering",
    "programming_computational",
    "database_structured_systems",
    "conceptual_theoretical",
    "language_humanities",
]
SolutionForm = Literal[
    "numerical",
    "symbolic",
    "ordered_derivation",
    "code",
    "trace",
    "sql_or_schema",
    "structured_prose",
    "classification",
    "evidence_interpretation",
]
ValidationCapability = Literal[
    "citation_scope",
    "requested_count",
    "ordered_answers",
    "latex_transport",
    "code_structure",
    "numeric_working",
    "schema_structure",
    "interpretive_grounding",
]


class DifficultyExpectations(BaseModel):
    """Discipline-level meaning of the three existing difficulty labels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    introductory: str = Field(min_length=1, max_length=240)
    intermediate: str = Field(min_length=1, max_length=240)
    advanced: str = Field(min_length=1, max_length=240)


class CourseSkillProfile(BaseModel):
    """One immutable, declarative course capability profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    skill_id: str = Field(pattern=r"^course-skill-[a-z0-9-]+$")
    version: Literal["1.0"] = "1.0"
    canonical_course: str = Field(min_length=1, max_length=120)
    discipline_family: DisciplineFamily
    supported_exercise_types: tuple[SkillExerciseType, ...] = Field(min_length=1)
    conditional_exercise_types: tuple[SkillExerciseType, ...] = ()
    preferred_cognitive_operations: tuple[str, ...] = Field(min_length=1)
    difficulty_expectations: DifficultyExpectations
    expected_solution_forms: tuple[SolutionForm, ...] = Field(min_length=1)
    hint_policy: tuple[str, ...] = Field(min_length=1)
    validation_capabilities: tuple[ValidationCapability, ...] = Field(min_length=1)
    style_profile_id: str | None = Field(default=None, max_length=120)
    known_limitations: tuple[str, ...] = ()

    def safe_activity(self, *, selected_types: Sequence[str]) -> dict[str, Any]:
        """Return the only metadata allowed to cross activity/trace boundaries."""

        return {
            "type": "course_skill",
            "name": "course_skill",
            "status": "selected",
            "course_skill_id": self.skill_id,
            "course_skill_version": self.version,
            "discipline_family": self.discipline_family,
            "supported_exercise_types": list(selected_types),
        }

    def generation_projection(self, *, selected_types: Sequence[str]) -> str:
        """Return concise deterministic policy context, never generated content."""

        expectations = self.difficulty_expectations
        return (
            f"Course skill {self.skill_id} version {self.version}; "
            f"family={self.discipline_family}; allowed exercise types="
            f"{', '.join(selected_types)}; preferred cognitive operations="
            f"{', '.join(self.preferred_cognitive_operations)}; expected solution forms="
            f"{', '.join(self.expected_solution_forms)}; difficulty expectations: "
            f"introductory={expectations.introductory}; "
            f"intermediate={expectations.intermediate}; "
            f"advanced={expectations.advanced}; hint policy="
            f"{' | '.join(self.hint_policy)}."
        )


_SHARED_VALIDATION: tuple[ValidationCapability, ...] = (
    "citation_scope",
    "requested_count",
    "ordered_answers",
)
_GENERAL_HINTS = (
    "Point to the first useful method or distinction without revealing the answer.",
    "Use only concepts and notation supported by the selected course evidence.",
)

_MATH_DIFFICULTY = DifficultyExpectations(
    introductory="one direct supported computation or concept interpretation",
    intermediate="two connected operations or interpretation after computation",
    advanced="multi-stage symbolic reasoning, derivation, comparison, or transfer",
)
_PROGRAMMING_DIFFICULTY = DifficultyExpectations(
    introductory="identify or trace one supported construct",
    intermediate="connect two constructs through tracing, debugging, or implementation",
    advanced="design, analyze, or compare a multi-step computational solution",
)
_DATABASE_DIFFICULTY = DifficultyExpectations(
    introductory="identify one supported schema, dependency, or query concept",
    intermediate="apply multiple relational or query steps to a supplied structure",
    advanced="analyze or transform a schema with explicit justified stages",
)
_CONCEPTUAL_DIFFICULTY = DifficultyExpectations(
    introductory="explain or classify one supported concept",
    intermediate="compare concepts or apply one concept to a supplied scenario",
    advanced="synthesize multiple supported ideas in a structured analysis",
)
_HUMANITIES_DIFFICULTY = DifficultyExpectations(
    introductory="identify and explain one supported narrative element",
    intermediate="interpret or compare supported elements in a supplied passage context",
    advanced="produce a structured evidence-based interpretation across elements",
)


def _profile(
    course: str,
    family: DisciplineFamily,
    supported: tuple[SkillExerciseType, ...],
    *,
    conditional: tuple[SkillExerciseType, ...] = (),
    operations: tuple[str, ...],
    difficulty: DifficultyExpectations,
    solutions: tuple[SolutionForm, ...],
    validation: tuple[ValidationCapability, ...] = _SHARED_VALIDATION,
    limitations: tuple[str, ...] = (),
) -> CourseSkillProfile:
    slug = course.casefold().replace(" and ", "-").replace(" ", "-")
    return CourseSkillProfile(
        skill_id=f"course-skill-{slug}",
        canonical_course=course,
        discipline_family=family,
        supported_exercise_types=supported,
        conditional_exercise_types=conditional,
        preferred_cognitive_operations=operations,
        difficulty_expectations=difficulty,
        expected_solution_forms=solutions,
        hint_policy=_GENERAL_HINTS,
        validation_capabilities=validation,
        known_limitations=limitations,
    )


_COURSE_SKILLS: tuple[CourseSkillProfile, ...] = (
    _profile(
        "Arabic Narrative Elements",
        "language_humanities",
        ("conceptual", "application", "analysis", "comparison"),
        operations=("identify", "interpret", "compare", "support an interpretation"),
        difficulty=_HUMANITIES_DIFFICULTY,
        solutions=("structured_prose", "evidence_interpretation", "classification"),
        validation=(*_SHARED_VALIDATION, "interpretive_grounding"),
        limitations=("Exercises require sufficient lecture-supported passage context.",),
    ),
    _profile(
        "Computer Programming",
        "programming_computational",
        ("conceptual", "application", "analysis", "code", "comparison"),
        conditional=("calculation",),
        operations=("trace", "debug", "implement", "compare", "analyze complexity"),
        difficulty=_PROGRAMMING_DIFFICULTY,
        solutions=("code", "trace", "structured_prose"),
        validation=(*_SHARED_VALIDATION, "code_structure"),
        limitations=("Language and construct details must appear in lecture evidence.",),
    ),
    _profile(
        "Data structures",
        "programming_computational",
        ("conceptual", "application", "analysis", "code", "comparison"),
        conditional=("calculation",),
        operations=("trace", "implement", "compare", "analyze complexity"),
        difficulty=_PROGRAMMING_DIFFICULTY,
        solutions=("code", "trace", "structured_prose"),
        validation=(*_SHARED_VALIDATION, "code_structure", "numeric_working"),
        limitations=("Complexity calculations require complete supported assumptions.",),
    ),
    _profile(
        "Database Systems",
        "database_structured_systems",
        ("conceptual", "application", "analysis", "code", "comparison"),
        operations=("classify", "write SQL", "transform schema", "derive", "compare designs"),
        difficulty=_DATABASE_DIFFICULTY,
        solutions=("sql_or_schema", "ordered_derivation", "structured_prose", "classification"),
        validation=(*_SHARED_VALIDATION, "schema_structure", "code_structure"),
        limitations=("Code exercises are limited to SQL or structured relational work." ,),
    ),
    _profile(
        "Deep learning",
        "mathematical_engineering",
        ("conceptual", "calculation", "application", "analysis", "comparison"),
        conditional=("code",),
        operations=("compute", "derive", "interpret", "compare", "apply"),
        difficulty=_MATH_DIFFICULTY,
        solutions=("numerical", "symbolic", "ordered_derivation", "structured_prose"),
        validation=(*_SHARED_VALIDATION, "latex_transport", "numeric_working"),
        limitations=("Code and derivation depth depend on complete supporting units.",),
    ),
    _profile(
        "Electronics",
        "mathematical_engineering",
        ("conceptual", "calculation", "application", "analysis", "comparison"),
        operations=("compute", "derive", "interpret", "compare", "apply"),
        difficulty=_MATH_DIFFICULTY,
        solutions=("numerical", "symbolic", "ordered_derivation", "structured_prose"),
        validation=(*_SHARED_VALIDATION, "latex_transport", "numeric_working"),
        limitations=("Circuit calculations require complete values and topology." ,),
    ),
    _profile(
        "Large Language Models",
        "conceptual_theoretical",
        ("conceptual", "application", "analysis", "comparison"),
        conditional=("calculation", "code"),
        operations=("explain", "classify", "compare", "apply", "analyze", "derive"),
        difficulty=_CONCEPTUAL_DIFFICULTY,
        solutions=(
            "structured_prose",
            "classification",
            "evidence_interpretation",
            "ordered_derivation",
        ),
        validation=(*_SHARED_VALIDATION, "interpretive_grounding"),
        limitations=("Quantitative or code work requires exact supporting evidence." ,),
    ),
    _profile(
        "Machine Learning",
        "mathematical_engineering",
        ("conceptual", "calculation", "application", "analysis", "comparison"),
        conditional=("code",),
        operations=("compute", "derive", "classify", "compare", "apply"),
        difficulty=_MATH_DIFFICULTY,
        solutions=("numerical", "symbolic", "ordered_derivation", "structured_prose"),
        validation=(*_SHARED_VALIDATION, "latex_transport", "numeric_working"),
        limitations=("Numerical work requires complete data and conventions." ,),
    ),
    _profile(
        "Networks",
        "mathematical_engineering",
        ("conceptual", "calculation", "application", "analysis", "comparison"),
        conditional=("code",),
        operations=("compute", "classify", "interpret", "compare", "apply"),
        difficulty=_MATH_DIFFICULTY,
        solutions=("numerical", "structured_prose", "classification"),
        validation=(*_SHARED_VALIDATION, "numeric_working"),
        limitations=("Code work requires explicit protocol or algorithm evidence." ,),
    ),
    _profile(
        "Signals and Systems",
        "mathematical_engineering",
        ("conceptual", "calculation", "application", "analysis", "comparison"),
        operations=("compute", "derive", "classify", "interpret", "compare"),
        difficulty=_MATH_DIFFICULTY,
        solutions=("numerical", "symbolic", "ordered_derivation", "classification"),
        validation=(*_SHARED_VALIDATION, "latex_transport", "numeric_working"),
        limitations=("Visual or plotting work requires complete renderable evidence." ,),
    ),
    _profile(
        "software engineering",
        "conceptual_theoretical",
        ("conceptual", "application", "analysis", "comparison"),
        conditional=("calculation",),
        operations=("classify", "compare", "apply", "analyze", "design"),
        difficulty=_CONCEPTUAL_DIFFICULTY,
        solutions=("structured_prose", "classification", "evidence_interpretation"),
        validation=(*_SHARED_VALIDATION, "interpretive_grounding"),
        limitations=("Calculations are limited to supported estimation material." ,),
    ),
)

_BY_COURSE = {
    profile.canonical_course.casefold(): profile for profile in _COURSE_SKILLS
}


def list_course_skills() -> tuple[CourseSkillProfile, ...]:
    """Return the stable registry ordered by canonical course."""

    return tuple(sorted(_COURSE_SKILLS, key=lambda item: item.canonical_course.casefold()))


def get_course_skill(canonical_course: str) -> CourseSkillProfile:
    """Select exactly one profile; aliases and guessing are intentionally forbidden."""

    try:
        return _BY_COURSE[canonical_course.casefold()]
    except KeyError:
        raise ValueError("No course skill exists for the selected canonical course") from None


def validate_course_skill_registry(
    catalog: Mapping[str, Any],
    *,
    profiles: Sequence[CourseSkillProfile] | None = None,
) -> None:
    """Require exact one-to-one coverage of the authoritative catalog courses."""

    selected = tuple(profiles or _COURSE_SKILLS)
    catalog_courses = catalog.get("courses")
    if not isinstance(catalog_courses, list) or not all(
        isinstance(course, str) and course.strip() for course in catalog_courses
    ):
        raise ValueError("The authoritative course catalog is invalid")
    profile_courses = [profile.canonical_course for profile in selected]
    skill_ids = [profile.skill_id for profile in selected]
    if len(profile_courses) != len(set(profile_courses)):
        raise ValueError("Course skill registry contains duplicate courses")
    if len(profile_courses) != len({course.casefold() for course in profile_courses}):
        raise ValueError("Course skill registry contains case-conflicting courses")
    if len(skill_ids) != len(set(skill_ids)):
        raise ValueError("Course skill registry contains duplicate skill identifiers")
    if set(profile_courses) != set(catalog_courses):
        raise ValueError("Course skill registry does not exactly match the catalog")
    for profile in selected:
        if set(profile.supported_exercise_types) & set(
            profile.conditional_exercise_types
        ):
            raise ValueError("Course skill types cannot be both supported and conditional")
