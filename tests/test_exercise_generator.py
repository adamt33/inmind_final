"""Focused deterministic tests for the grounded Exercise Generator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.agents.academic_rendering import (
    LATEX_MARKDOWN_INSTRUCTION,
    validate_latex_transport,
)
from app.agents.exercise_generator import (
    ExerciseGenerationRequest,
    ExerciseSet,
    ExerciseSetWire,
    format_exercise_set_markdown,
    is_exercise_generation_request,
    make_exercise_generator_specialist,
    resolve_exercise_request,
)
from app.agents.graph import (
    GeminiSupervisorRouter,
    build_coursepilot_agent_graph,
    invoke_coursepilot_agent,
)
from app.agents.session_planner import CANONICAL_COURSES
from app.chat_api import create_chat_app
from app.scheduling import (
    InMemoryBookingRepository,
    TutoringSlot,
    new_booking_workflow,
)
from app.streamlit_client import parse_chat_response


def run(value: Any) -> Any:
    return asyncio.run(value)


class ExerciseRouter:
    async def __call__(self, state: dict[str, Any]) -> dict[str, str]:
        if state.get("completion_mode") == "exercise_generation" and state.get("answer"):
            return {"route": "FINISH", "completion_mode": "exercise_generation"}
        return {
            "route": "exercise_generator_specialist",
            "completion_mode": "exercise_generation",
        }


def catalog() -> dict[str, Any]:
    return {"courses": list(CANONICAL_COURSES), "documents": []}


def evidence(course: str = "Signals and Systems") -> dict[str, Any]:
    return {
        "text": (
            "The Z-transform maps a discrete-time sequence to a Z-domain "
            "representation. The lecture applies the definition and inverse "
            "methods to worked examples."
        ),
        "course": course,
        "document_id": "doc-z",
        "filename": "Lecture16 Z Transform.pdf",
        "citation_unit": "page",
        "authoritative_unit_number": 3,
        "page_number": 3,
        "chunk_id": "doc-z:p0003:c0001",
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
        "retrieval_score": 0.91,
    }


@dataclass
class FakeTool:
    name: str
    result: dict[str, Any]
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(arguments))
        return self.result


def tools(items: list[dict[str, Any]] | None = None) -> tuple[FakeTool, FakeTool]:
    return (
        FakeTool(
            "retrieve_course_evidence",
            {
                "evidence": [evidence()] if items is None else items,
                "routing": {
                    "strategy": "single_corpus_dense",
                    "final_embedding_model": "nomic-embed-text:latest",
                    "queried_backends": [
                        {
                            "collection_name": "coursepilot_corpus_v2_nomic",
                            "embedding_model": "nomic-embed-text:latest",
                        }
                    ],
                },
            },
        ),
        FakeTool("get_document_details", {"status": "not_found", "document": None}),
    )


def valid_draft(request: ExerciseGenerationRequest) -> dict[str, Any]:
    requested_types = list(request.requested_types)
    difficulties = (
        [request.requested_difficulty] * request.count
        if request.requested_difficulty != "mixed"
        else ["introductory", "intermediate", "advanced"] * 3
    )
    fallback_types = ["conceptual", "calculation", "application", "analysis"] * 2
    exercises = []
    answers = []
    for index in range(1, request.count + 1):
        exercise_type = (
            requested_types[index - 1]
            if index <= len(requested_types)
            else fallback_types[index - 1]
        )
        if request.target_language == "ar":
            question = f"اشرح الفكرة الأساسية للتحويل في المسألة رقم {index}."
            answer = f"تطبّق الإجابة تعريف التحويل كما تعرضه المادة للمسألة {index}."
            steps = ["حدّد التعريف المدعوم في المحاضرة.", "طبّق الخطوة المطلوبة."]
        else:
            question = f"Apply the evidence-backed Z-transform idea in scenario {index}."
            answer = f"Scenario {index} uses the Z-transform definition from the lecture."
            steps = ["Identify the supported definition.", f"Apply it to scenario {index}."]
        exercises.append(
            {
                "exercise_number": index,
                "exercise_type": exercise_type,
                "difficulty": difficulties[index - 1],
                "question": question,
                "optional_hint": None,
                "source_ids": ["S1"],
            }
        )
        answers.append(
            {
                "exercise_number": index,
                "concise_answer": answer,
                "solution_steps": steps,
                "source_ids": ["S1"],
            }
        )
    return {
        "title": request.topic,
        "exercises": exercises,
        "answer_key": answers,
        "limitations": [],
    }


def valid_exercise_set() -> ExerciseSet:
    request = ExerciseGenerationRequest(
        course="Signals and Systems",
        topic="Z-transform",
        question="Generate three exercises.",
        count=3,
        requested_difficulty="mixed",
        requested_types=[],
        target_language="en",
        labelled_evidence={"S1": evidence()},
    )
    draft = valid_draft(request)
    return ExerciseSet.model_validate(
        {
            "schema_version": "1.0",
            "title": draft["title"],
            "course": request.course,
            "topic": request.topic,
            "requested_difficulty": request.requested_difficulty,
            "exercises": draft["exercises"],
            "answer_key": draft["answer_key"],
            "citations": [
                {
                    "source_id": "S1",
                    "course": request.course,
                    "document_id": "doc-z",
                    "filename": "Lecture16 Z Transform.pdf",
                    "citation_unit": "page",
                    "unit_number": 3,
                    "page_number": 3,
                }
            ],
            "limitations": [],
        }
    )


def test_supervisor_routes_exercises_without_capturing_existing_modes() -> None:
    router = ExerciseRouter()
    exercise_route = run(
        router(
            {
                "question": "Give me three exercises about normalization.",
                "course": "Database Systems",
            }
        )
    )
    assert exercise_route == {
        "route": "exercise_generator_specialist",
        "completion_mode": "exercise_generation",
    }
    assert is_exercise_generation_request("What is normalization?") is False


@pytest.mark.parametrize("course", CANONICAL_COURSES)
def test_all_courses_and_exact_aliases_resolve(course: str) -> None:
    resolved = resolve_exercise_request(
        {
            "question": "Give me 2 exercises on foundations.",
            "course": course,
        },
        catalog_loader=catalog,
    )
    assert resolved[:3] == (course, "foundations", 2)

    for alias, expected in (
        ("Database", "Database Systems"),
        ("LLMs", "Large Language Models"),
    ):
        resolved = resolve_exercise_request(
            {"question": "Give me exercises on foundations.", "course": alias},
            catalog_loader=catalog,
        )
        assert resolved[0] == expected


def test_context_resolution_priority_difficulty_and_ambiguity() -> None:
    concept = {
        "course": "Signals and Systems",
        "topic": "inverse Z-transform",
    }
    plan = {"course": "Deep Learning", "topic": "CNN pooling"}
    previous = valid_exercise_set().model_dump(mode="json")

    assert resolve_exercise_request(
        {
            "question": "Give me exercises on this concept.",
            "concept_explanation": concept,
        },
        catalog_loader=catalog,
    )[:2] == ("Signals and Systems", "inverse Z-transform")
    assert resolve_exercise_request(
        {
            "question": "Create practice questions for this tutoring plan.",
            "session_plan": plan,
        },
        catalog_loader=catalog,
    )[:2] == ("Deep Learning", "CNN pooling")
    harder = resolve_exercise_request(
        {"question": "Make them harder.", "exercise_set": previous},
        catalog_loader=catalog,
    )
    assert harder[:4] == ("Signals and Systems", "Z-transform", 3, "advanced")
    explicit = resolve_exercise_request(
        {
            "question": "Give me 2 advanced exercises on normalization.",
            "course": "Database",
            "concept_explanation": concept,
        },
        catalog_loader=catalog,
    )
    assert explicit[:4] == ("Database Systems", "normalization", 2, "advanced")
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_exercise_request(
            {
                "question": "Give me exercises about this.",
                "concept_explanation": concept,
                "session_plan": plan,
            },
            catalog_loader=catalog,
        )
    with pytest.raises(ValueError, match="unavailable"):
        resolve_exercise_request(
            {"question": "Give me exercises on this concept."},
            catalog_loader=catalog,
        )


def test_valid_generation_is_filtered_aligned_grounded_and_clears_evidence() -> None:
    retrieve, details = tools()
    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=valid_draft, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": (
                    "Generate 3 exercises on the Z-transform: one conceptual, "
                    "one calculation and one application exercise."
                ),
                "course": "Signals and Systems",
                "evidence": [{"text": "stale raw evidence"}],
                "activity": [],
            }
        )
    )

    exercise_set = ExerciseSet.model_validate(result["exercise_set"])
    assert result["status"] == "exercise_set_created"
    assert result["evidence"] == []
    assert len(exercise_set.exercises) == len(exercise_set.answer_key) == 3
    assert [item.exercise_number for item in exercise_set.exercises] == [1, 2, 3]
    assert [item.exercise_type for item in exercise_set.exercises] == [
        "conceptual",
        "calculation",
        "application",
    ]
    assert all(item.source_ids == ["S1"] for item in exercise_set.exercises)
    assert retrieve.calls[0]["course"] == "Signals and Systems"
    assert "stale raw evidence" not in repr(result)


@pytest.mark.parametrize(
    ("mutation", "status"),
    [
        ("wrong_count", "exercise_generation_validation_error"),
        ("wrong_number", "exercise_generation_validation_error"),
        ("unknown_source", "exercise_generation_validation_error"),
        ("duplicate", "exercise_generation_validation_error"),
        ("unsupported_formula", "exercise_generation_validation_error"),
    ],
)
def test_malformed_or_unsupported_provider_output_fails_safely(
    mutation: str,
    status: str,
) -> None:
    retrieve, details = tools()

    def invalid(request: ExerciseGenerationRequest) -> dict[str, Any]:
        draft = valid_draft(request)
        if mutation == "wrong_count":
            draft["exercises"].pop()
        elif mutation == "wrong_number":
            draft["answer_key"][1]["exercise_number"] = 1
        elif mutation in {"unknown_source", "unsupported_formula"}:
            draft["exercises"][0]["question"] = "Use the unsupported formula E=mc^2."
            draft["exercises"][0]["source_ids"] = ["S9"]
        elif mutation == "duplicate":
            draft["exercises"][1]["question"] = draft["exercises"][0]["question"]
        return draft

    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=invalid, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Give me 3 exercises on the Z-transform.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    assert result["status"] == status
    assert "exercise_set" not in result
    assert "E=mc^2" not in repr(result)


def test_empty_evidence_and_provider_failure_preserve_previous_set() -> None:
    previous = valid_exercise_set().model_dump(mode="json")
    empty_retrieve, empty_details = tools([])
    empty = make_exercise_generator_specialist(
        lambda: (empty_retrieve, empty_details),
        generator=valid_draft,
        catalog_loader=catalog,
    )
    empty_result = run(
        empty(
            {
                "question": "Give me exercises on the Z-transform.",
                "course": "Signals and Systems",
                "exercise_set": previous,
                "activity": [],
            }
        )
    )
    assert empty_result["status"] == "exercise_generation_insufficient_evidence"
    assert "exercise_set" not in empty_result

    retrieve, details = tools()

    def failed(_: ExerciseGenerationRequest) -> dict[str, Any]:
        raise RuntimeError("private provider error")

    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=failed, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Make them harder.",
                "exercise_set": previous,
                "activity": [],
            }
        )
    )
    assert result["status"] == "exercise_generation_error"
    assert "exercise_set" not in result
    assert "private" not in repr(result)


def test_unsupported_requested_type_requires_specific_safe_limitation() -> None:
    retrieve, details = tools()

    def supported_substitution(request: ExerciseGenerationRequest) -> dict[str, Any]:
        draft = valid_draft(request)
        draft["exercises"][1]["exercise_type"] = "conceptual"
        draft["limitations"] = [
            "Calculation exercises were unavailable because the retrieved evidence "
            "did not support a complete calculation method."
        ]
        return draft

    node = make_exercise_generator_specialist(
        lambda: (retrieve, details),
        generator=supported_substitution,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": (
                    "Generate 3 exercises on the Z-transform: one conceptual, "
                    "one calculation and one application exercise."
                ),
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    assert result["status"] == "exercise_set_created"
    assert "Calculation exercises were unavailable" in result["answer"]


def test_arabic_output_wire_schema_and_canonical_markdown() -> None:
    retrieve, details = tools()
    node = make_exercise_generator_specialist(
        lambda: (retrieve, details), generator=valid_draft, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "أعطني ثلاثة تمارين عن تحويل Z.",
                "course": "Signals and Systems",
                "response_language": "ar",
                "activity": [],
            }
        )
    )
    assert result["status"] == "exercise_set_created"
    assert "اشرح" in result["answer"]

    schema = ExerciseSetWire.model_json_schema()

    def forbidden(value: Any) -> bool:
        if isinstance(value, dict):
            return "additionalProperties" in value or any(
                forbidden(item) for item in value.values()
            )
        if isinstance(value, list):
            return any(forbidden(item) for item in value)
        return False

    markdown = format_exercise_set_markdown(valid_exercise_set())
    assert forbidden(schema) is False
    assert markdown.count("## Exercise Set: Z-transform") == 1
    assert markdown.count("## Answer Key") == 1
    assert markdown.count("### Sources") == 1
    for corrupted in ("â€“", "â€”", "Ã¢"):
        assert corrupted not in markdown


def latex_draft(request: ExerciseGenerationRequest) -> dict[str, Any]:
    """Return deterministic structured equations without invoking a model."""

    draft = valid_draft(request)
    draft["exercises"][0]["question"] = (
        r"Find the transform of $x[n] = n\alpha^n u[n]$."
    )
    draft["exercises"][0]["optional_hint"] = (
        r"Use $-n x[n] \longleftrightarrow z\frac{dX(z)}{dz}$."
    )
    draft["answer_key"][0]["concise_answer"] = (
        r"$\mathcal{Z}\{n\alpha^n u[n]\} = "
        r"\frac{\alpha z}{(z-\alpha)^2}$."
    )
    draft["answer_key"][0]["solution_steps"] = [
        r"Apply $-n x[n] \longleftrightarrow z\frac{dX(z)}{dz}$.",
        r"For a shift, use $\mathcal{Z}\{\alpha^{n-k}u[n-k]\} "
        r"= \frac{z^{1-k}}{z-\alpha}$.",
    ]
    draft["limitations"] = ["No fallback was required."]
    return draft


def test_latex_survives_validation_formatting_api_and_checkpoint_history() -> None:
    retrieve, details = tools()
    graph = build_coursepilot_agent_graph(
        supervisor_router=ExerciseRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        exercise_set_generator=latex_draft,
        catalog_loader=catalog,
    )
    api = create_chat_app(graph=graph)
    with TestClient(api) as client:
        response = client.post(
            "/chat",
            json={
                "message": "Give me 3 exercises on the Z-transform.",
                "course": "Signals and Systems",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        history = client.get(
            f"/threads/{payload['thread_id']}/messages"
        ).json()["messages"]

    expected_fragments = (
        r"$x[n] = n\alpha^n u[n]$",
        r"$\mathcal{Z}\{n\alpha^n u[n]\} = \frac{\alpha z}{(z-\alpha)^2}$",
        r"$\mathcal{Z}\{\alpha^{n-k}u[n-k]\} = \frac{z^{1-k}}{z-\alpha}$",
        r"$-n x[n] \longleftrightarrow z\frac{dX(z)}{dz}$",
    )
    structured = payload["exercise_set"]
    assert structured["exercises"][0]["question"].endswith(
        r"$x[n] = n\alpha^n u[n]$."
    )
    for fragment in expected_fragments:
        assert fragment in payload["answer"]
    assert r"\*" not in payload["answer"]
    assert "### Limitations" not in payload["answer"]
    assistant = [item["content"] for item in history if item["role"] == "assistant"]
    assert assistant == [payload["answer"]]
    for fragment in expected_fragments:
        assert fragment in assistant[0]


def test_json_escape_instruction_and_transport_corruption_rejection() -> None:
    assert r"\\frac" in LATEX_MARKDOWN_INSTRUCTION
    assert r"\\alpha" in LATEX_MARKDOWN_INSTRUCTION
    validate_latex_transport(
        [r"$\frac{\alpha z}{(z-\alpha)^2}$", "ordinary prose"]
    )

    with pytest.raises(ValueError, match="control character"):
        validate_latex_transport(["$z\x0crac{dX(z)}{dz}$"])
    with pytest.raises(ValueError, match="JSON transport"):
        validate_latex_transport(["$n\nu^n$"])
    with pytest.raises(ValueError, match="must not be escaped"):
        validate_latex_transport([r"$z \* X(z)$"])


def test_nonmathematical_exercises_remain_unchanged() -> None:
    exercise_set = valid_exercise_set()
    markdown = format_exercise_set_markdown(exercise_set)

    assert exercise_set.exercises[1].question in markdown
    assert exercise_set.answer_key[1].concise_answer in markdown
    assert "$" not in exercise_set.exercises[1].question


def test_streamlit_preserves_one_latex_markdown_render_across_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = ExerciseGenerationRequest(
        course="Signals and Systems",
        topic="Z-transform",
        question="Generate three exercises.",
        count=3,
        requested_difficulty="mixed",
        requested_types=[],
        target_language="en",
        labelled_evidence={"S1": evidence()},
    )
    draft = latex_draft(request)
    exercise_set = ExerciseSet.model_validate(
        {
            "schema_version": "1.0",
            "title": draft["title"],
            "course": request.course,
            "topic": request.topic,
            "requested_difficulty": request.requested_difficulty,
            "exercises": draft["exercises"],
            "answer_key": draft["answer_key"],
            "citations": [
                {
                    "source_id": "S1",
                    "course": request.course,
                    "document_id": "doc-z",
                    "filename": "Lecture16 Z Transform.pdf",
                    "citation_unit": "page",
                    "unit_number": 3,
                    "page_number": 3,
                }
            ],
            "limitations": draft["limitations"],
        }
    )
    answer = format_exercise_set_markdown(exercise_set)
    real_client = httpx.Client

    def handler(request_value: httpx.Request) -> httpx.Response:
        if request_value.method == "GET" and request_value.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request_value.method == "GET" and request_value.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request_value.method == "GET" and request_value.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request_value.method == "POST" and request_value.url.path == "/chat":
            return httpx.Response(
                200,
                json={
                    "thread_id": "latex-thread",
                    "answer": answer,
                    "citations": [item.model_dump(mode="json") for item in exercise_set.citations],
                    "activity": [],
                    "status": "exercise_set_created",
                    "exercise_set": exercise_set.model_dump(mode="json"),
                },
            )
        raise AssertionError(
            f"Unexpected request: {request_value.method} {request_value.url.path}"
        )

    transport = httpx.MockTransport(handler)

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.session_state["active_course"] = "Signals and Systems"
    app.session_state["course_status"] = "valid"
    app.run()
    app.chat_input[0].set_value("Give me Z-transform exercises.").run()
    app.run()
    rendered_values = [str(item.value) for item in app.markdown]
    canonical_blocks = [item for item in rendered_values if "## Exercise Set:" in item]
    assert canonical_blocks == [answer]
    assert r"\frac{\alpha z}{(z-\alpha)^2}" in canonical_blocks[0]
    assert r"\*" not in canonical_blocks[0]


def exercise_graph() -> Any:
    retrieve, details = tools()
    return build_coursepilot_agent_graph(
        supervisor_router=ExerciseRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        exercise_set_generator=valid_draft,
        catalog_loader=catalog,
    )


def test_chat_exposes_structured_set_and_history_once() -> None:
    api = create_chat_app(graph=exercise_graph())
    with TestClient(api) as client:
        response = client.post(
            "/chat",
            json={
                "message": "Give me 3 exercises on the Z-transform.",
                "course": "Signals and Systems",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        history = client.get(
            f"/threads/{payload['thread_id']}/messages"
        ).json()["messages"]

    assert len(payload["exercise_set"]["exercises"]) == 3
    assert payload["answer"].count("Exercise Set: Z-transform") == 1
    assistant = [item["content"] for item in history if item["role"] == "assistant"]
    assert len(assistant) == 1
    assert assistant[0].count("Exercise Set: Z-transform") == 1
    assert [item["name"] for item in payload["activity"] if item["type"] == "agent"] == [
        "input_guard",
        "supervisor",
        "exercise_generator_specialist",
        "supervisor",
        "output_guard",
    ]


def test_pending_booking_survives_exercises_without_side_effect_tools() -> None:
    repository = InMemoryBookingRepository()
    slot = TutoringSlot(
        slot_id="pending",
        start_time=datetime(2030, 1, 2, 17, tzinfo=timezone.utc),
        end_time=datetime(2030, 1, 2, 18, tzinfo=timezone.utc),
        timezone="UTC",
    )
    workflow = repository.create_or_get(
        new_booking_workflow(
            student_id="student",
            thread_id="exercise-pending-thread",
            tutor_id="synthetic-tutor",
            tutor_display_name="Tutor One (Synthetic)",
            course="Signals and Systems",
            topic="Z-transform",
            objectives=["Practice Z-transform"],
            slot=slot,
            confirmation_email="student@example.edu",
        )
    )
    retrieve, details = tools()
    scheduling_calls: list[str] = []
    tutor_calls: list[str] = []

    def scheduling_loader():
        scheduling_calls.append("called")
        raise AssertionError("Scheduling tools must not load")

    def tutor_factory():
        tutor_calls.append("called")
        raise AssertionError("TutorConnect must not load")

    graph = build_coursepilot_agent_graph(
        supervisor_router=ExerciseRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        exercise_set_generator=valid_draft,
        catalog_loader=catalog,
        scheduling_mcp_tool_loader=scheduling_loader,
        tutor_connect_client_factory=tutor_factory,
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "exercise-pending-thread"}}
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Before I confirm, give me 2 exercises on this session topic.",
                "course": "Signals and Systems",
                "session_plan": {"course": "Signals and Systems", "topic": "Z-transform"},
                "booking_workflow": workflow.model_dump(mode="json"),
                "booking_operation": "create",
                "booking_approval_required": True,
                "scheduling_state": "approval_pending",
            },
            config=config,
        )
    )
    snapshot = run(graph.aget_state(config))

    assert len(result["__interrupt__"]) == 1
    assert result["exercise_set_created_this_turn"] is True
    assert snapshot.next == ("booking_approval",)
    assert scheduling_calls == []
    assert tutor_calls == []


def test_streamlit_renders_current_and_restored_set_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exercise_set = valid_exercise_set()
    answer = format_exercise_set_markdown(exercise_set)
    real_client = httpx.Client
    mode = {"submitted": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "POST" and request.url.path == "/chat":
            mode["submitted"] = True
            return httpx.Response(
                200,
                json={
                    "thread_id": "exercise-thread",
                    "answer": answer,
                    "citations": [item.model_dump(mode="json") for item in exercise_set.citations],
                    "activity": [],
                    "status": "exercise_set_created",
                    "exercise_set": exercise_set.model_dump(mode="json"),
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.session_state["active_course"] = "Signals and Systems"
    app.session_state["course_status"] = "valid"
    app.run()
    app.chat_input[0].set_value("Give me Z-transform exercises.").run()
    app.run()
    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert mode["submitted"] is True
    assert rendered.count("Exercise Set: Z-transform") == 1
    assert rendered.count("Lecture16 Z Transform.pdf - Page 3") == 1


def test_parser_preserves_structured_set_without_raw_evidence() -> None:
    exercise_set = valid_exercise_set()
    parsed = parse_chat_response(
        {
            "thread_id": "thread-1",
            "answer": format_exercise_set_markdown(exercise_set),
            "status": "exercise_set_created",
            "citations": [item.model_dump(mode="json") for item in exercise_set.citations],
            "activity": [],
            "exercise_set": exercise_set.model_dump(mode="json"),
            "raw_evidence": "must be discarded",
        }
    )
    assert parsed["exercise_set"]["topic"] == "Z-transform"
    assert "raw_evidence" not in parsed
