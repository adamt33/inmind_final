"""Deterministic coverage for bounded supervisor academic interpretation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from app.agents import graph as graph_module
from app.agents.concept_explainer import resolve_concept_request
from app.agents.exercise_generator import resolve_exercise_request
from app.agents.graph import (
    GeminiSupervisorRouter,
    SupervisorRouteOutput,
    initialize_turn_node,
    make_supervisor_node,
    parse_supervisor_response,
    route_validator_node,
)
from app.agents.session_planner import (
    CANONICAL_COURSES,
    resolve_exact_course_mention,
    resolve_session_request,
)
from evaluation.run_supervisor_interpretation_eval import run_evaluation


def run(value: Any) -> Any:
    return asyncio.run(value)


def catalog() -> dict[str, Any]:
    return {"courses": list(CANONICAL_COURSES), "documents": []}


def response_for(**overrides: Any) -> Any:
    payload: dict[str, Any] = {
        "route": "exercise_generator_specialist",
        "completion_mode": "exercise_generation",
        "scheduling_intent": None,
        "intent": "exercise_generation",
        "course": "Signals and Systems",
        "topic": "Z-transform",
        "exercise_count": 3,
        "difficulty": None,
        "duration_minutes": None,
        "artifact_reference": "none",
        "needs_clarification": False,
    }
    payload.update(overrides)
    return type(
        "Response",
        (),
        {"text": json.dumps(payload), "parsed": None},
    )()


def test_complete_supervisor_interpretation_parses() -> None:
    result = parse_supervisor_response(response_for())

    assert result == {
        "route": "exercise_generator_specialist",
        "completion_mode": "exercise_generation",
        "scheduling_intent": None,
        "intent": "exercise_generation",
        "course": "Signals and Systems",
        "topic": "Z-transform",
        "exercise_count": 3,
        "difficulty": None,
        "duration_minutes": None,
        "artifact_reference": "none",
        "needs_clarification": False,
    }


def test_optional_null_fields_and_alias_course_are_valid() -> None:
    result = parse_supervisor_response(
        response_for(
            route="retrieval_specialist",
            completion_mode="grounded_answer",
            intent="academic_answer",
            course="Database",
            topic=None,
            exercise_count=None,
        )
    )

    assert result["course"] == "Database Systems"
    assert result["topic"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("course", "Astrology"),
        ("intent", "solve_everything"),
        ("exercise_count", 9),
        ("exercise_count", 2.5),
        ("duration_minutes", 10),
        ("difficulty", "expert"),
        ("topic", "student@example.edu"),
        ("artifact_reference", "some_old_state"),
    ],
)
def test_invalid_interpretation_fields_are_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        parse_supervisor_response(response_for(**{field: value}))


def test_invalid_route_intent_pair_becomes_safe_clarification() -> None:
    result = parse_supervisor_response(
        response_for(route="session_planner_specialist")
    )

    assert result["route"] == "FINISH"
    assert result["intent"] == "clarify"
    assert result["needs_clarification"] is True


@pytest.mark.parametrize(
    "response",
    [
        type("Missing", (), {"text": None, "parsed": None})(),
        type("Malformed", (), {"text": "not-json", "parsed": None})(),
        response_for(route="unknown_specialist"),
    ],
)
def test_malformed_or_unknown_provider_response_is_rejected(response: Any) -> None:
    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_supervisor_response(response)


def test_provider_schema_is_bounded_and_gemini_compatible() -> None:
    serialized = json.dumps(SupervisorRouteOutput.model_json_schema())

    assert "additionalProperties" not in serialized
    for course in CANONICAL_COURSES:
        assert course in serialized


def test_interpretation_state_has_one_coherent_field_set() -> None:
    annotations = graph_module.CoursePilotAgentState.__annotations__
    assert {
        "academic_intent",
        "interpreted_course",
        "interpreted_topic",
        "exercise_count",
        "interpreted_difficulty",
        "interpreted_duration_minutes",
        "artifact_reference",
        "needs_clarification",
    } <= set(annotations)
    assert "requested_exercise_count" not in annotations
    assert "next_agent" not in annotations


def test_original_failed_request_uses_one_supervisor_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class Settings:
        generation_model = "test-supervisor"

        @staticmethod
        def get_gemini_api_key() -> str:
            return "test-key-not-recorded"

    class Models:
        def generate_content(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return response_for()

    class Client:
        def __init__(self, *, api_key: str) -> None:
            assert api_key == "test-key-not-recorded"
            self.models = Models()

    monkeypatch.setattr(graph_module, "get_settings", lambda: Settings())
    monkeypatch.setattr(graph_module.genai, "Client", Client)
    result = run(
        GeminiSupervisorRouter()(
            {
                "question": (
                    "Generate 3 exercises for the Signals and Systems course "
                    "on the Z-transform using the differentiation and time-shift "
                    "properties."
                )
            }
        )
    )

    assert len(calls) == 1
    assert result["route"] == "exercise_generator_specialist"
    assert result["intent"] == "exercise_generation"
    assert result["course"] == "Signals and Systems"
    assert result["topic"] == "Z-transform"
    assert result["exercise_count"] == 3
    assert result["needs_clarification"] is False


def test_exact_course_fallback_uses_catalog_aliases_only() -> None:
    assert resolve_exact_course_mention("work in Signals and Systems") == (
        "Signals and Systems"
    )
    assert resolve_exact_course_mention("a plan for Database") == "Database Systems"
    assert resolve_exact_course_mention("summarize LLMs") == "Large Language Models"
    assert resolve_exact_course_mention("a made-up signal course") is None
    assert resolve_exact_course_mention("compare Networks and Deep Learning") is None


def test_interpretation_survives_specialist_finish_and_resets_next_turn() -> None:
    decisions = iter(
        [
            {
                "route": "exercise_generator_specialist",
                "completion_mode": "exercise_generation",
                "intent": "exercise_generation",
                "course": "Signals and Systems",
                "topic": "Z-transform",
                "exercise_count": 3,
                "difficulty": None,
                "duration_minutes": None,
                "artifact_reference": "none",
                "needs_clarification": False,
            },
            {"route": "FINISH", "completion_mode": "exercise_generation"},
        ]
    )

    async def router(_: dict[str, Any]) -> dict[str, Any]:
        return next(decisions)

    node = make_supervisor_node(router)
    first = run(node({"question": "Generate exercises.", "supervisor_iterations": 0}))
    second = run(node({**first, "answer": "done"}))
    reset = initialize_turn_node(
        {
            **second,
            "turn_reset_required": True,
            "turn_input_fields": ["question"],
            "question": "What is normalization?",
            "messages": [HumanMessage(content="What is normalization?")],
            "concept_explanation": {
                "course": "Deep Learning",
                "topic": "pooling",
            },
        }
    )

    assert second["interpreted_topic"] == "Z-transform"
    assert second["exercise_count"] == 3
    assert reset["academic_intent"] is None
    assert reset["interpreted_course"] is None
    assert reset["interpreted_topic"] is None
    assert reset["exercise_count"] is None
    assert "concept_explanation" not in reset


def test_specialists_prefer_current_interpretation_over_old_context() -> None:
    common = {
        "question": "Use the earlier material.",
        "course": "Deep Learning",
        "interpreted_course": "Signals and Systems",
        "interpreted_topic": "Z-transform",
        "concept_explanation": {"course": "Deep Learning", "topic": "pooling"},
        "session_plan": {"course": "Deep Learning", "topic": "CNN pooling"},
        "exercise_set": {
            "course": "Deep Learning",
            "topic": "convolution",
            "requested_difficulty": "introductory",
            "exercises": [{}, {}],
        },
    }
    exercise = resolve_exercise_request(
        {
            **common,
            "exercise_count": 3,
            "interpreted_difficulty": "advanced",
        },
        catalog_loader=catalog,
    )
    concept = resolve_concept_request(common, catalog_loader=catalog)
    plan = resolve_session_request(
        {**common, "interpreted_duration_minutes": 60},
        catalog_loader=catalog,
    )

    assert exercise[:4] == ("Signals and Systems", "Z-transform", 3, "advanced")
    assert concept == ("Signals and Systems", "Z-transform")
    assert plan == ("Signals and Systems", "Z-transform", 60)


def test_concept_and_plan_consume_valid_same_thread_artifacts() -> None:
    concept = resolve_concept_request(
        {
            "question": "Explain that plan topic.",
            "artifact_reference": "latest_session_plan",
            "session_plan": {
                "course": "Signals and Systems",
                "topic": "Z-transform",
            },
        },
        catalog_loader=catalog,
    )
    plan = resolve_session_request(
        {
            "question": "Turn that into a 60-minute plan.",
            "artifact_reference": "latest_concept",
            "concept_explanation": {
                "course": "Deep Learning",
                "topic": "CNN pooling",
            },
            "interpreted_duration_minutes": 60,
        },
        catalog_loader=catalog,
    )

    assert concept == ("Signals and Systems", "Z-transform")
    assert plan == ("Deep Learning", "CNN pooling", 60)


@pytest.mark.parametrize(
    ("reference", "field"),
    [
        ("latest_concept", "concept_explanation"),
        ("latest_session_plan", "session_plan"),
        ("latest_exercise_set", "exercise_set"),
    ],
)
def test_exercise_artifact_references_are_same_state_only(
    reference: str,
    field: str,
) -> None:
    artifact = {
        "course": "Signals and Systems",
        "topic": "Z-transform",
        "requested_difficulty": "mixed",
        "exercises": [{}, {}, {}],
    }
    result = resolve_exercise_request(
        {
            "question": "Make exercises from it.",
            "artifact_reference": reference,
            field: artifact,
        },
        catalog_loader=catalog,
    )
    assert result[0:2] == ("Signals and Systems", "Z-transform")


def test_unavailable_artifact_clarifies_before_specialist() -> None:
    state = run(
        make_supervisor_node(
            lambda _: {
                "route": "exercise_generator_specialist",
                "completion_mode": "exercise_generation",
                "intent": "exercise_generation",
                "course": None,
                "topic": None,
                "artifact_reference": "latest_exercise_set",
                "needs_clarification": False,
            }
        )({"question": "Make the previous exercises harder."})
    )
    validated = route_validator_node(state)

    assert state["needs_clarification"] is True
    assert validated["route"] == "FINISH"
    assert validated["status"] == "clarification_required"


def test_frozen_paraphrase_contract_runner_is_deterministic(tmp_path) -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "datasets"
        / "supervisor_interpretation_paraphrases.json"
    )
    result = run_evaluation(source, tmp_path / "result.json")

    assert result["summary"] == {
        "passed": 36,
        "total": 36,
        "by_category": {
            "academic_answer": {"passed": 6, "total": 6},
            "clarification": {"passed": 2, "total": 2},
            "concept_explanation": {"passed": 5, "total": 5},
            "context_reference": {"passed": 2, "total": 2},
            "exercise_generation": {"passed": 8, "total": 8},
            "scheduling": {"passed": 3, "total": 3},
            "session_planning": {"passed": 6, "total": 6},
            "tutor_discovery": {"passed": 4, "total": 4},
        },
    }
    assert result["external_model_calls"] == 0
