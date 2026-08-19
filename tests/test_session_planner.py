"""Deterministic coverage for the grounded Session Planner vertical slice."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.agents.graph import (
    GeminiSupervisorRouter,
    build_coursepilot_agent_graph,
    invoke_coursepilot_agent,
)
from app.agents.session_planner import (
    CANONICAL_COURSES,
    SessionPlan,
    SessionPlanGenerationRequest,
    SessionPlanWire,
    format_session_plan_markdown,
    is_session_planning_request,
    make_session_planner_specialist,
    normalize_session_course,
    resolve_session_request,
)
from app.chat_api import create_chat_app
from app.streamlit_client import parse_chat_response
from app.session_plan_context import session_plan_fingerprint


def run(value: Any) -> Any:
    return asyncio.run(value)


def catalog() -> dict[str, Any]:
    return {"courses": list(CANONICAL_COURSES), "documents": []}


def evidence(course: str = "Signals and Systems") -> dict[str, Any]:
    return {
        "text": "The Z-transform represents a discrete-time sequence in the complex z domain.",
        "course": course,
        "document_id": "doc-z",
        "filename": "Z Transform Lecture.pdf",
        "citation_unit": "page",
        "authoritative_unit_number": 4,
        "page_number": 4,
        "chunk_id": "doc-z:p0004:c0001",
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


def tools(*, items: list[dict[str, Any]] | None = None) -> tuple[FakeTool, FakeTool]:
    return (
        FakeTool(
            "retrieve_course_evidence",
            {
                "evidence": items if items is not None else [evidence()],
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


def valid_draft(request: SessionPlanGenerationRequest) -> dict[str, Any]:
    duration = request.duration_minutes
    split = min(10, duration - 5)
    return {
        "objectives": [{"objective": f"Explain {request.topic}.", "source_ids": ["S1"]}],
        "key_concepts": [
            {
                "concept": request.topic,
                "explanation": "Use the retrieved course definition and representation.",
                "source_ids": ["S1"],
            }
        ],
        "agenda": [
            {
                "start_minute": 0,
                "end_minute": split,
                "activity": "Evidence-guided introduction",
                "academic_focus": request.topic,
                "source_ids": ["S1"],
            },
            {
                "start_minute": split,
                "end_minute": duration,
                "activity": "Guided practice and recap",
                "academic_focus": request.topic,
                "source_ids": ["S1"],
            },
        ],
        "practice_activities": [
            {
                "title": "Apply the concept",
                "instruction": "Explain the retrieved definition in your own words.",
                "difficulty": "introductory",
                "source_ids": ["S1"],
            }
        ],
        "limitations": [],
    }


def valid_plan() -> SessionPlan:
    request = SessionPlanGenerationRequest(
        course="Signals and Systems",
        topic="Z-transform",
        duration_minutes=45,
        question="plan",
        labelled_evidence={"S1": evidence()},
    )
    return SessionPlan.model_validate(
        {
            "schema_version": "1.0",
            "course": request.course,
            "topic": request.topic,
            "duration_minutes": request.duration_minutes,
            **valid_draft(request),
            "citations": [
                {
                    "source_id": "S1",
                    "course": request.course,
                    "document_id": "doc-z",
                    "filename": "Z Transform Lecture.pdf",
                    "citation_unit": "page",
                    "unit_number": 4,
                    "page_number": 4,
                }
            ],
        }
    )


class PlannerRouter:
    async def __call__(self, state: dict[str, Any]) -> dict[str, str]:
        if str(state.get("question") or "").startswith("Ordinary"):
            return {"route": "FINISH", "completion_mode": "grounded_answer"}
        if state.get("completion_mode") == "session_plan" and state.get("answer"):
            return {"route": "FINISH", "completion_mode": "session_plan"}
        return {
            "route": "session_planner_specialist",
            "completion_mode": "session_plan",
        }


def test_planning_detection_does_not_capture_factual_or_tutor_requests() -> None:
    assert is_session_planning_request("Create a tutoring plan for Z-transform.")
    assert is_session_planning_request("I want to study normalization for one hour.")
    assert not is_session_planning_request("What does a pooling layer do?")
    assert not is_session_planning_request("Find me a tutor for CNN pooling.")


def test_production_supervisor_routes_plans_and_preserves_tutor_discovery() -> None:
    router = GeminiSupervisorRouter()
    planning = run(
        PlannerRouter()(
            {
                "question": "Create a tutoring plan for Z-transform.",
                "supervisor_iterations": 0,
            }
        )
    )
    tutor = run(
        router(
            {
                "question": "Find me a tutor for CNN pooling.",
                "supervisor_iterations": 0,
            }
        )
    )
    assert planning == {
        "route": "session_planner_specialist",
        "completion_mode": "session_plan",
    }
    assert tutor["route"] == "tutor_connect_specialist"
    assert tutor["completion_mode"] == "tutor_options"


def test_gemini_wire_schema_uses_enum_without_additional_properties() -> None:
    schema = SessionPlanWire.model_json_schema()

    def contains_forbidden(value: Any) -> bool:
        if isinstance(value, dict):
            return "additionalProperties" in value or any(
                contains_forbidden(item) for item in value.values()
            )
        if isinstance(value, list):
            return any(contains_forbidden(item) for item in value)
        return False

    assert contains_forbidden(schema) is False
    difficulty = schema["$defs"]["PracticeActivityWire"]["properties"]["difficulty"]
    assert difficulty["enum"] == ["introductory", "intermediate", "advanced"]


@pytest.mark.parametrize("course", CANONICAL_COURSES)
def test_all_canonical_courses_resolve(course: str) -> None:
    resolved, topic, duration = resolve_session_request(
        {
            "question": f"Create a tutoring plan for foundations in {course}.",
            "course": course,
        },
        catalog_loader=catalog,
    )
    assert resolved == course
    assert topic == "foundations"
    assert duration == 45


def test_exact_aliases_and_explicit_duration() -> None:
    assert normalize_session_course("Database") == "Database Systems"
    assert normalize_session_course("LLMs") == "Large Language Models"
    course, topic, duration = resolve_session_request(
        {
            "question": "Plan a 60-minute session on normalization in Database.",
            "course": "Database",
        },
        catalog_loader=catalog,
    )
    assert (course, topic, duration) == ("Database Systems", "normalization", 60)


def test_ambiguous_course_and_insufficient_evidence_fail_safely() -> None:
    retrieve, details = tools(items=[evidence("Deep Learning"), evidence("Signals and Systems")])
    node = make_session_planner_specialist(
        lambda: (retrieve, details),
        generator=valid_draft,
        catalog_loader=catalog,
    )
    result = run(node({"question": "Create a tutoring plan for convolution.", "activity": []}))
    assert result["status"] == "session_plan_clarification_required"
    assert result["session_plan_created_this_turn"] is False
    assert result["evidence"] == []

    empty_retrieve, empty_details = tools(items=[])
    empty_node = make_session_planner_specialist(
        lambda: (empty_retrieve, empty_details),
        generator=valid_draft,
        catalog_loader=catalog,
    )
    empty = run(
        empty_node(
            {
                "question": "Create a tutoring plan for Z-transform in Signals and Systems.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    assert empty["status"] == "session_plan_insufficient_evidence"


def test_grounded_plan_validates_agenda_sources_and_discards_raw_evidence() -> None:
    retrieve, details = tools()
    node = make_session_planner_specialist(
        lambda: (retrieve, details),
        generator=valid_draft,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Create a 45-minute tutoring plan for Z-transform in Signals and Systems.",
                "course": "Signals and Systems",
                "activity": [],
                "execution_trace": [],
            }
        )
    )
    plan = SessionPlan.model_validate(result["session_plan"])
    assert result["session_plan_id"] == session_plan_fingerprint(plan)
    assert plan.agenda[0].start_minute == 0
    assert plan.agenda[-1].end_minute == 45
    assert result["evidence"] == []
    assert retrieve.calls == [
        {
            "question": "Create a 45-minute tutoring plan for Z-transform in Signals and Systems.",
            "course": "Signals and Systems",
            "document_id": None,
            "top_k": 5,
        }
    ]
    assert {citation.source_id for citation in plan.citations} == {"S1"}


@pytest.mark.parametrize("defect", ["gap", "hallucinated_source"])
def test_invalid_plan_is_rejected_safely(defect: str) -> None:
    def invalid(request: SessionPlanGenerationRequest) -> dict[str, Any]:
        draft = valid_draft(request)
        if defect == "gap":
            draft["agenda"][1]["start_minute"] += 1
        else:
            draft["objectives"][0]["source_ids"] = ["S9"]
        return draft

    retrieve, details = tools()
    node = make_session_planner_specialist(
        lambda: (retrieve, details), generator=invalid, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Create a plan for Z-transform in Signals and Systems.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    assert result["status"] == "session_plan_validation_error"
    assert "session_plan" not in result


def test_strict_contract_rejects_invalid_agenda_directly() -> None:
    with pytest.raises(ValidationError):
        SessionPlan.model_validate(
            {
                "schema_version": "1.0",
                "course": "Signals and Systems",
                "topic": "Z-transform",
                "duration_minutes": 45,
                **valid_draft(
                    SessionPlanGenerationRequest(
                        course="Signals and Systems",
                        topic="Z-transform",
                        duration_minutes=45,
                        question="plan",
                        labelled_evidence={"S1": evidence()},
                    )
                ),
                "agenda": [
                    {
                        "start_minute": 1,
                        "end_minute": 45,
                        "activity": "Invalid",
                        "academic_focus": "Z-transform",
                        "source_ids": ["S1"],
                    }
                ],
                "citations": [
                    {
                        "source_id": "S1",
                        "course": "Signals and Systems",
                        "document_id": "doc-z",
                        "filename": "Z Transform Lecture.pdf",
                        "citation_unit": "page",
                        "unit_number": 4,
                        "page_number": 4,
                    }
                ],
            }
        )


def test_graph_route_and_chat_emit_plan_once_per_successful_turn() -> None:
    retrieve, details = tools()
    graph = build_coursepilot_agent_graph(
        supervisor_router=PlannerRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        session_plan_generator=valid_draft,
        catalog_loader=catalog,
        enable_evidence_auditor=False,
    )
    api = create_chat_app(graph=graph)
    with TestClient(api) as client:
        first = client.post(
            "/chat",
            json={
                "message": "Create a 45-minute tutoring plan for Z-transform in Signals and Systems.",
                "course": "Signals and Systems",
            },
        )
        thread_id = first.json()["thread_id"]
        assert first.status_code == 200
        assert first.json()["session_plan"]["duration_minutes"] == 45
        assert first.json()["citations"]
        assert first.json()["session_plan"]["citations"][0]["course"] == "Signals and Systems"
        assert [
            event.get("destination")
            for event in first.json()["activity"]
            if event["name"] == "supervisor"
        ] == ["session_planner_specialist", "FINISH"]
        history = client.get(f"/threads/{thread_id}/messages")
        persisted_plan = history.json()["messages"][-1]["content"]
        assert persisted_plan.count("Tutoring Plan: Z-transform") == 1
        assert "### Learning objectives" in persisted_plan
        assert "### Timed agenda" in persisted_plan
        assert "### Practice activities" in persisted_plan
        assert "### Sources" in persisted_plan
        assert "â€“" not in persisted_plan
        assert "â€”" not in persisted_plan

        second = client.post(
            "/chat",
            json={"message": "Ordinary unrelated turn.", "thread_id": thread_id},
        )
        assert second.status_code == 200
        assert "session_plan" not in second.json()
        snapshot = run(graph.aget_state({"configurable": {"thread_id": thread_id}}))
        assert snapshot.values["session_plan"]["topic"] == "Z-transform"


def test_provider_failure_leaves_previous_plan_unchanged_and_threads_isolate() -> None:
    retrieve, details = tools()
    calls = 0

    def generator(request: SessionPlanGenerationRequest) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("provider unavailable")
        return valid_draft(request)

    graph = build_coursepilot_agent_graph(
        supervisor_router=PlannerRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        session_plan_generator=generator,
        catalog_loader=catalog,
        enable_evidence_auditor=False,
    )
    config_a = {"configurable": {"thread_id": "plan-a"}}
    config_b = {"configurable": {"thread_id": "plan-b"}}
    first = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Create a plan for Z-transform in Signals and Systems.",
                "course": "Signals and Systems",
            },
            config=config_a,
        )
    )
    failed = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Create a plan for convolution in Deep Learning.",
                "course": "Deep Learning",
            },
            config=config_a,
        )
    )
    assert failed["session_plan"] == first["session_plan"]
    snapshot_b = run(graph.aget_state(config_b))
    assert not snapshot_b.values


def test_streamlit_client_preserves_only_valid_structured_plan() -> None:
    request = SessionPlanGenerationRequest(
        course="Signals and Systems",
        topic="Z-transform",
        duration_minutes=45,
        question="plan",
        labelled_evidence={"S1": evidence()},
    )
    value = valid_draft(request)
    value.update(
        {
            "schema_version": "1.0",
            "course": request.course,
            "topic": request.topic,
            "duration_minutes": 45,
            "citations": [
                {
                    "source_id": "S1",
                    "course": request.course,
                    "document_id": "doc-z",
                    "filename": "Z Transform Lecture.pdf",
                    "citation_unit": "page",
                    "unit_number": 4,
                    "page_number": 4,
                }
            ],
        }
    )
    parsed = parse_chat_response(
        {
            "thread_id": "thread-1",
            "answer": "Plan",
            "status": "session_plan_created",
            "citations": [],
            "activity": [],
            "session_plan": value,
        }
    )
    assert parsed["session_plan"]["topic"] == "Z-transform"
    assert "raw_evidence" not in str(parsed)


def test_canonical_plan_markdown_is_complete_and_ascii_safe() -> None:
    markdown = format_session_plan_markdown(valid_plan())

    for expected in (
        "## Tutoring Plan: Z-transform",
        "### Learning objectives",
        "### Key concepts",
        "### Timed agenda",
        "**0-10 min:**",
        "### Practice activities",
        "(introductory)",
        "### Sources",
        "[S1] Z Transform Lecture.pdf - Page 4",
    ):
        assert markdown.count(expected) == 1
    assert "### Limitations" not in markdown
    assert "â€“" not in markdown
    assert "â€”" not in markdown
    assert "–" not in markdown
    assert "—" not in markdown


def test_streamlit_renders_structured_plan_once_across_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = valid_plan()
    answer = format_session_plan_markdown(plan)
    real_client = httpx.Client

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
            return httpx.Response(
                200,
                json={
                    "thread_id": "session-plan-thread",
                    "answer": answer,
                    "citations": [
                        {
                            "source_id": "S1",
                            "document_id": "doc-z",
                            "filename": "Z Transform Lecture.pdf",
                            "citation_unit": "page",
                            "unit_number": 4,
                            "page_number": 4,
                        }
                    ],
                    "activity": [],
                    "status": "session_plan_created",
                    "session_plan": plan.model_dump(mode="json"),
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
    app.chat_input[0].set_value(
        "Create a 45-minute tutoring plan for Z-transform in Signals and Systems."
    ).run()
    app.run()

    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert rendered.count("Tutoring Plan: Z-transform") == 1
    assert rendered.count("Learning objectives") == 1
    assert rendered.count("Timed agenda") == 1
    assert rendered.count("Practice activities") == 1
    assert rendered.count("Z Transform Lecture.pdf - Page 4") == 1
    assert "â€“" not in rendered
    assert "â€”" not in rendered


def test_restored_thread_renders_one_complete_canonical_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = format_session_plan_markdown(valid_plan())
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(
                200,
                json={
                    "threads": [
                        {
                            "thread_id": "restored-plan-thread",
                            "title": "Z-transform plan",
                            "created_at": "2026-08-09T10:00:00+00:00",
                            "updated_at": "2026-08-09T10:01:00+00:00",
                        }
                    ]
                },
            )
        if (
            request.method == "GET"
            and request.url.path == "/threads/restored-plan-thread/messages"
        ):
            return httpx.Response(
                200,
                json={
                    "thread_id": "restored-plan-thread",
                    "active_course": "Signals and Systems",
                    "course_status": "valid",
                    "messages": [
                        {"role": "user", "content": "Create a Z-transform plan."},
                        {"role": "assistant", "content": answer},
                    ],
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
    app.run()
    next(button for button in app.button if button.label == "Z-transform plan").click().run()
    app.run()

    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert rendered.count("Tutoring Plan: Z-transform") == 1
    assert rendered.count("Learning objectives") == 1
    assert rendered.count("Timed agenda") == 1
    assert rendered.count("Practice activities") == 1
    assert rendered.count("Z Transform Lecture.pdf - Page 4") == 1
    assert "â€“" not in rendered
    assert "â€”" not in rendered
