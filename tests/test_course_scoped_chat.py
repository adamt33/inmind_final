from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents.session_planner import CANONICAL_COURSES
from app.chat_api import create_chat_app
from app.mongodb_persistence import InMemoryChatThreadRepository


class RecordingThreadGraph:
    """Checkpoint-like deterministic boundary with no academic providers."""

    checkpointer = object()

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.states: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _thread(config: dict[str, Any]) -> str:
        return str(config["configurable"]["thread_id"])

    async def aget_state(self, config: dict[str, Any]) -> Any:
        return SimpleNamespace(
            values=deepcopy(self.states.get(self._thread(config), {})),
            next=(),
        )

    async def ainvoke(
        self, state: dict[str, Any], *, config: dict[str, Any]
    ) -> dict[str, Any]:
        thread_id = self._thread(config)
        self.calls.append({"thread_id": thread_id, "state": deepcopy(state)})
        previous = self.states.get(thread_id, {})
        messages = [
            *list(previous.get("messages") or []),
            *list(state.get("messages") or []),
        ]
        answer = f"Safe response for {state.get('course') or 'legacy scope'}."
        from langchain_core.messages import AIMessage

        messages.append(AIMessage(content=answer))
        saved = {
            **previous,
            **state,
            "messages": messages,
            "course": state.get("course"),
            "answer": answer,
            "status": "answered",
        }
        self.states[thread_id] = saved
        return {
            **saved,
            "citations": [],
            "activity": [],
        }

    async def aupdate_state(
        self, config: dict[str, Any], values: dict[str, Any]
    ) -> None:
        thread_id = self._thread(config)
        previous = self.states.get(thread_id, {})
        self.states[thread_id] = {
            **previous,
            **values,
            "messages": [
                *list(previous.get("messages") or []),
                *list(values.get("messages") or []),
            ],
        }


def _catalog() -> dict[str, Any]:
    return {"courses": list(CANONICAL_COURSES), "documents": []}


def _app() -> tuple[Any, RecordingThreadGraph, InMemoryChatThreadRepository]:
    graph = RecordingThreadGraph()
    threads = InMemoryChatThreadRepository()
    return (
        create_chat_app(
            graph=graph,
            chat_thread_repository=threads,
            course_catalog_loader=_catalog,
        ),
        graph,
        threads,
    )


def _new_thread(client: TestClient, course: str) -> str:
    response = client.post("/threads", json={"course": course})
    assert response.status_code == 201
    return str(response.json()["thread_id"])


def test_public_catalog_projects_all_authoritative_courses_only() -> None:
    api, _, _ = _app()
    with TestClient(api) as client:
        response = client.get("/courses")

    assert response.status_code == 200
    assert {item["name"] for item in response.json()["courses"]} == set(
        CANONICAL_COURSES
    )
    serialized = response.text.casefold()
    for forbidden in (
        "document_id",
        "mongodb",
        "provider",
        "evidence",
        "prompt",
        "filesystem",
    ):
        assert forbidden not in serialized


def test_created_thread_course_is_immutable_and_inherited_by_chat_and_sse() -> None:
    api, graph, _ = _app()
    with TestClient(api) as client:
        thread_id = _new_thread(client, "Signals and Systems")
        ordinary = client.post(
            "/chat",
            json={"thread_id": thread_id, "message": "Explain the Laplace transform."},
        )
        streamed = client.post(
            "/chat/stream",
            json={"thread_id": thread_id, "message": "What is its region of convergence?"},
        )
        conflict = client.post(
            "/chat",
            json={
                "thread_id": thread_id,
                "message": "Continue.",
                "course": "Deep Learning",
            },
        )

    assert ordinary.status_code == streamed.status_code == 200
    assert [call["state"]["course"] for call in graph.calls] == [
        "Signals and Systems",
        "Signals and Systems",
    ]
    assert "event: final" in streamed.text
    assert conflict.status_code == 409
    assert len(graph.calls) == 2


def test_two_course_threads_and_artifacts_remain_isolated() -> None:
    api, graph, _ = _app()
    with TestClient(api) as client:
        signals = _new_thread(client, "Signals and Systems")
        deep = _new_thread(client, "Deep Learning")
        client.post("/chat", json={"thread_id": signals, "message": "Explain convolution."})
        graph.states[signals]["concept_explanation"] = {
            "course": "Signals and Systems",
            "topic": "convolution",
        }
        client.post("/chat", json={"thread_id": deep, "message": "Explain pooling."})
        signals_history = client.get(f"/threads/{signals}/messages").json()
        deep_history = client.get(f"/threads/{deep}/messages").json()

    assert signals_history["active_course"] == "Signals and Systems"
    assert deep_history["active_course"] == "Deep Learning"
    assert graph.calls[1]["state"]["course"] == "Deep Learning"
    assert "concept_explanation" not in graph.calls[1]["state"]


def test_explicit_conflicting_course_and_cross_course_requests_skip_graph() -> None:
    api, graph, _ = _app()
    with TestClient(api) as client:
        thread_id = _new_thread(client, "Signals and Systems")
        different = client.post(
            "/chat",
            json={
                "thread_id": thread_id,
                "message": "Explain CNN pooling using the Deep Learning course.",
            },
        )
        cross = client.post(
            "/chat",
            json={
                "thread_id": thread_id,
                "message": (
                    "Compare the Signals and Systems course with the Deep Learning "
                    "course for convolution."
                ),
            },
        )

    assert different.status_code == cross.status_code == 200
    assert different.json()["status"] == "course_change_required"
    assert "Start a new chat" in different.json()["answer"]
    assert cross.json()["status"] == "cross_course_unsupported"
    assert "Cross-course comparisons are not supported" in cross.json()["answer"]
    assert graph.calls == []


@pytest.mark.parametrize(
    "message",
    [
        "Explain recurrent neural networks.",
        "How do NEURAL NETWORKS learn?",
        "Explain MACHINE LEARNING, optimization and give an example.",
        "Discuss software engineering practices.",
        "What data structures are used here?",
        "Explain signals and systems concepts involved in this model.",
    ],
)
def test_bare_catalog_words_in_academic_topics_do_not_change_course(
    message: str,
) -> None:
    api, graph, threads = _app()
    with TestClient(api) as client:
        thread_id = _new_thread(client, "Deep Learning")
        response = client.post(
            "/chat",
            json={"thread_id": thread_id, "message": message},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "answered"
    assert graph.calls[-1]["state"]["course"] == "Deep Learning"
    assert threads.get(thread_id).active_course == "Deep Learning"


@pytest.mark.parametrize(
    "message,expected_course",
    [
        ("Using the Networks course, explain routing protocols.", "Networks"),
        ("Explain it from the NETWORKS lectures.", "Networks"),
        ("Use my Networks materials for this question.", "Networks"),
        ("Switch to Networks.", "Networks"),
        ("Please start a Networks chat.", "Networks"),
        ("Change the course to Networks!", "Networks"),
        ("Use the Software Engineering notes.", "Software Engineering"),
        ("From the Data Structures slides, explain trees.", "Data Structures"),
    ],
)
def test_structurally_explicit_course_scope_is_blocked_without_execution(
    message: str,
    expected_course: str,
) -> None:
    api, graph, threads = _app()
    with TestClient(api) as client:
        thread_id = _new_thread(client, "Deep Learning")
        response = client.post(
            "/chat",
            json={"thread_id": thread_id, "message": message},
        )
        restored = client.get(f"/threads/{thread_id}/messages")

    assert response.status_code == 200
    assert response.json()["status"] == "course_change_required"
    assert f"work with {expected_course}" in response.json()["answer"]
    assert graph.calls == []
    assert threads.get(thread_id).active_course == "Deep Learning"
    assert restored.json()["active_course"] == "Deep Learning"


def test_signals_thread_treats_neural_network_as_academic_content() -> None:
    api, graph, _ = _app()
    with TestClient(api) as client:
        thread_id = _new_thread(client, "Signals and Systems")
        response = client.post(
            "/chat",
            json={
                "thread_id": thread_id,
                "message": "What is a neural network?",
            },
        )

    assert response.status_code == 200
    assert graph.calls[-1]["state"]["course"] == "Signals and Systems"


def test_reviewed_voice_text_uses_the_same_structural_conflict_contract() -> None:
    api, graph, _ = _app()
    with TestClient(api) as client:
        thread_id = _new_thread(client, "Deep Learning")
        ordinary_voice_transcript = client.post(
            "/chat",
            json={
                "thread_id": thread_id,
                "message": "Explain recurrent neural networks.",
                "course": "Deep Learning",
            },
        )
        explicit_voice_transcript = client.post(
            "/chat",
            json={
                "thread_id": thread_id,
                "message": "Using the Networks materials, explain routing.",
                "course": "Deep Learning",
            },
        )

    assert ordinary_voice_transcript.json()["status"] == "answered"
    assert explicit_voice_transcript.json()["status"] == "course_change_required"
    assert len(graph.calls) == 1


def test_unknown_course_fails_safely_without_graph_execution() -> None:
    api, graph, _ = _app()
    with TestClient(api) as client:
        create = client.post("/threads", json={"course": "General"})
        chat = client.post(
            "/chat",
            json={"message": "Explain it.", "course": "Unknown Course"},
        )

    assert create.status_code == chat.status_code == 422
    assert graph.calls == []
    assert "Unsupported CoursePilot course" in chat.text


def test_legacy_valid_missing_and_conflicting_course_projection_is_read_only() -> None:
    api, graph, threads = _app()
    from langchain_core.messages import AIMessage, HumanMessage

    graph.states["legacy-valid"] = {
        "course": "Networks",
        "messages": [HumanMessage(content="Old question"), AIMessage(content="Old answer")],
    }
    graph.states["legacy-missing"] = {
        "messages": [HumanMessage(content="Old question"), AIMessage(content="Old answer")],
    }
    graph.states["legacy-conflict"] = {
        "course": "Networks",
        "session_plan": {"course": "Deep Learning"},
        "messages": [HumanMessage(content="Old question"), AIMessage(content="Old answer")],
    }

    with TestClient(api) as client:
        valid = client.get("/threads/legacy-valid/messages")
        missing = client.get("/threads/legacy-missing/messages")
        conflicting = client.get("/threads/legacy-conflict/messages")

    assert valid.json()["active_course"] == "Networks"
    assert valid.json()["course_status"] == "valid"
    assert missing.json()["course_status"] == "missing"
    assert "active_course" not in missing.json()
    assert conflicting.json()["course_status"] == "conflicting"
    assert len(missing.json()["messages"]) == 2
    assert threads.list_threads() == []


def test_new_course_thread_does_not_touch_pending_booking_in_another_thread() -> None:
    api, graph, _ = _app()
    graph.states["pending-thread"] = {
        "course": "Signals and Systems",
        "booking_approval_required": True,
        "booking_workflow": {"course": "Signals and Systems", "status": "pending"},
    }
    before = deepcopy(graph.states["pending-thread"])

    with TestClient(api) as client:
        created = client.post("/threads", json={"course": "Deep Learning"})

    assert created.status_code == 201
    assert graph.states["pending-thread"] == before
    assert graph.calls == []
