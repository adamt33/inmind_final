"""Deterministic coverage for Course Skills Foundation V1."""

from __future__ import annotations

import asyncio
import json
from dataclasses import FrozenInstanceError, dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.agents.exercise_generator import (
    ExerciseGenerationRequest,
    allowed_course_skill_types,
    make_exercise_generator_specialist,
)
from app.chat_api import _safe_activity
from app.catalog import build_coursepilot_catalog
from app.course_skills import (
    CourseSkillProfile,
    get_course_skill,
    list_course_skills,
    validate_course_skill_registry,
)
from app.streamlit_client import format_activity_event, sanitize_activity
from app.observability import sanitize_metadata


COURSES = (
    "Arabic Narrative Elements",
    "Computer Programming",
    "Data structures",
    "Database Systems",
    "Deep learning",
    "Electronics",
    "Large Language Models",
    "Machine Learning",
    "Networks",
    "Signals and Systems",
    "software engineering",
)


def catalog() -> dict[str, Any]:
    return {"courses": list(COURSES), "documents": []}


@dataclass
class FakeTool:
    name: str
    result: dict[str, Any]
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(arguments))
        return self.result


def evidence(course: str, text: str = "A supported definition and worked example.") -> dict[str, Any]:
    return {
        "text": text,
        "course": course,
        "document_id": "doc-1",
        "filename": "Lecture.pdf",
        "citation_unit": "page",
        "authoritative_unit_number": 2,
        "page_number": 2,
    }


def tools(course: str, text: str) -> tuple[FakeTool, FakeTool]:
    return (
        FakeTool(
            "retrieve_course_evidence",
            {"evidence": [evidence(course, text)], "routing": {"strategy": "fake"}},
        ),
        FakeTool("get_document_details", {"status": "not_found", "document": None}),
    )


def valid_draft(request: ExerciseGenerationRequest) -> dict[str, Any]:
    chosen = request.requested_types or request.allowed_exercise_types
    exercises = []
    answers = []
    for index in range(1, request.count + 1):
        exercise_type = chosen[(index - 1) % len(chosen)]
        difficulty = (
            request.requested_difficulty
            if request.requested_difficulty != "mixed"
            else ("introductory", "intermediate", "advanced")[(index - 1) % 3]
        )
        exercises.append(
            {
                "exercise_number": index,
                "exercise_type": exercise_type,
                "difficulty": difficulty,
                "question": f"Apply the supported idea in case {index}.",
                "optional_hint": None,
                "source_ids": ["S1"],
            }
        )
        answers.append(
            {
                "exercise_number": index,
                "concise_answer": f"Use the supported method for case {index}.",
                "solution_steps": ["Identify the supported rule.", "Apply it in order."],
                "source_ids": ["S1"],
            }
        )
    return {
        "title": request.topic,
        "exercises": exercises,
        "answer_key": answers,
        "limitations": [],
    }


def run(value: Any) -> Any:
    return asyncio.run(value)


def test_registry_has_exact_immutable_one_to_one_course_coverage() -> None:
    profiles = list_course_skills()
    validate_course_skill_registry(catalog())
    assert len(profiles) == len(COURSES) == 11
    assert {item.canonical_course for item in profiles} == set(COURSES)
    assert len({item.skill_id for item in profiles}) == 11
    with pytest.raises((ValidationError, FrozenInstanceError)):
        profiles[0].canonical_course = "Changed"  # type: ignore[misc]


def test_registry_matches_authoritative_runtime_catalog_exactly() -> None:
    authoritative = build_coursepilot_catalog()
    validate_course_skill_registry(authoritative)
    assert {item.canonical_course for item in list_course_skills()} == set(
        authoritative["courses"]
    )


def test_registry_rejects_unknown_missing_and_duplicate_entries() -> None:
    with pytest.raises(ValueError, match="exactly match"):
        validate_course_skill_registry({"courses": [*COURSES, "Unknown"]})
    duplicate = [*list_course_skills(), list_course_skills()[0]]
    with pytest.raises(ValueError, match="duplicate courses"):
        validate_course_skill_registry(catalog(), profiles=duplicate)
    with pytest.raises(ValueError, match="No course skill"):
        get_course_skill("Signals")


def test_profiles_use_five_actual_families_without_course_content() -> None:
    profiles = list_course_skills()
    assert len({item.discipline_family for item in profiles}) == 5
    serialized = " ".join(item.model_dump_json() for item in profiles).casefold()
    for forbidden in ("source_documents", "qdrant", "past exam", "assignment id", "api_key"):
        assert forbidden not in serialized


def test_family_capabilities_are_defensible_and_schema_compatible() -> None:
    signals = get_course_skill("Signals and Systems")
    programming = get_course_skill("Computer Programming")
    database = get_course_skill("Database Systems")
    humanities = get_course_skill("Arabic Narrative Elements")
    assert "calculation" in signals.supported_exercise_types
    assert "derive" in signals.preferred_cognitive_operations
    assert "ordered_derivation" in signals.expected_solution_forms
    assert "code" in programming.supported_exercise_types
    assert "sql_or_schema" in database.expected_solution_forms
    assert "calculation" not in humanities.supported_exercise_types
    assert "code" not in humanities.supported_exercise_types


def test_profiles_match_frozen_capability_matrix_or_narrower_public_subset() -> None:
    matrix = json.loads(
        Path("evaluation/datasets/exam_generator_contract_v2.json").read_text(
            encoding="utf-8"
        )
    )["capability_matrix"]
    for row in matrix:
        profile = get_course_skill(row["canonical_course"])
        calculation = row["calculation_support"]
        code = row["code_support"]
        if calculation is True:
            assert "calculation" in profile.supported_exercise_types
        elif calculation == "conditional":
            assert "calculation" in profile.conditional_exercise_types
        else:
            assert "calculation" not in (
                *profile.supported_exercise_types,
                *profile.conditional_exercise_types,
            )
        if code is True or code == "sql_and_relational_algebra_only":
            assert "code" in profile.supported_exercise_types
        elif code == "conditional":
            assert "code" in profile.conditional_exercise_types
        else:
            assert "code" not in (
                *profile.supported_exercise_types,
                *profile.conditional_exercise_types,
            )


def test_conditional_types_require_matching_evidence_signals() -> None:
    profile = get_course_skill("Computer Programming")
    plain = allowed_course_skill_types(profile, [evidence(profile.canonical_course)])
    numeric = allowed_course_skill_types(
        profile, [evidence(profile.canonical_course, "Compute complexity using T(n)=n^2.")]
    )
    assert "calculation" not in plain
    assert "calculation" in numeric


def test_selected_skill_reaches_shared_generator_and_safe_activity() -> None:
    retrieve, details = tools(
        "Signals and Systems", "Use the equation X(z)=1/(1-z^-1) in a worked calculation."
    )
    captured: list[ExerciseGenerationRequest] = []

    def generator(request: ExerciseGenerationRequest) -> dict[str, Any]:
        captured.append(request)
        return valid_draft(request)

    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=generator, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Generate 3 mixed exercises on the Z-transform.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    assert result["status"] == "exercise_set_created"
    assert captured[0].course_skill == get_course_skill("Signals and Systems")
    assert all(
        item["exercise_type"] in captured[0].allowed_exercise_types
        for item in result["exercise_set"]["exercises"]
    )
    skill_event = next(item for item in result["activity"] if item["type"] == "course_skill")
    public = [item.model_dump(mode="json") for item in _safe_activity([skill_event])]
    assert public == sanitize_activity([skill_event])
    assert format_activity_event(public[0]) == "Course skill: mathematical/engineering"
    assert "text" not in repr(public)


def test_unsupported_explicit_type_fails_before_retrieval() -> None:
    retrieve, details = tools("Arabic Narrative Elements", "Narrative viewpoint and setting.")
    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=valid_draft, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Generate one code exercise on narrative viewpoint.",
                "course": "Arabic Narrative Elements",
                "activity": [],
            }
        )
    )
    assert result["status"] == "exercise_generation_unsupported_type"
    assert retrieve.calls == []
    assert result["exercise_set_created_this_turn"] is False


def test_conditional_requested_type_fails_safely_when_evidence_cannot_support_it() -> None:
    retrieve, details = tools("Software Engineering", "Requirements and design concepts.")
    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=valid_draft, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Generate one calculation exercise on software estimation.",
                "course": "Software Engineering",
                "activity": [],
            }
        )
    )
    assert result["status"] == "exercise_generation_unsupported_type"
    assert len(retrieve.calls) == 1


def test_provider_cannot_override_active_course_or_emit_disallowed_type() -> None:
    retrieve, details = tools("Database Systems", "SQL SELECT and schema normalization.")

    def disallowed(request: ExerciseGenerationRequest) -> dict[str, Any]:
        draft = valid_draft(request)
        draft["course"] = "Deep Learning"
        draft["exercises"][0]["exercise_type"] = "calculation"
        return draft

    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=disallowed, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Generate one exercise on normalization.",
                "course": "Database Systems",
                "activity": [],
            }
        )
    )
    assert result["status"] == "exercise_generation_validation_error"
    assert result["exercise_set_created_this_turn"] is False


def test_safe_activity_rejects_unknown_fields_and_invalid_types() -> None:
    event = get_course_skill("Data Structures").safe_activity(selected_types=("code",))
    assert len(_safe_activity([{**event, "raw_evidence": "secret"}])) == 1
    assert sanitize_activity([{**event, "supported_exercise_types": ["unknown"]}]) == []
    metadata = sanitize_metadata(
        {
            "course_skill_id": event["course_skill_id"],
            "course_skill_version": event["course_skill_version"],
            "course_skill_selection_status": "selected",
            "discipline_family": event["discipline_family"],
            "supported_exercise_types": event["supported_exercise_types"],
            "raw_evidence": "must-not-cross-boundary",
            "source_path": "C:/private/file.pdf",
        }
    )
    assert set(metadata) == {
        "course_skill_id",
        "course_skill_version",
        "course_skill_selection_status",
        "discipline_family",
        "supported_exercise_types",
    }


def test_rolled_back_pedagogy_candidate_is_absent() -> None:
    import app.agents.exercise_generator as module

    for name in ("ExerciseBlueprint", "ExercisePedagogyError", "validate_exercise_set_pedagogy"):
        assert not hasattr(module, name)
