"""Deterministic contract tests for CoursePilot's safe chat SSE endpoint."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from app.agents.graph import build_coursepilot_agent_graph
from app.chat_api import ChatRequest, _chat_sse_events, create_chat_app
from app.mongodb_persistence import InMemoryChatThreadRepository


def _concept_explanation() -> dict[str, Any]:
    citation = {
        "source_id": "S1",
        "course": "Signals and Systems",
        "document_id": "signals-1",
        "filename": "Signals.pdf",
        "citation_unit": "page",
        "unit_number": 12,
        "page_number": 12,
    }
    return {
        "schema_version": "1.0",
        "title": "Time shifting",
        "course": "Signals and Systems",
        "topic": "Z-transform",
        "definition": {
            "text": "A sequence shift changes its Z-domain factor.",
            "source_ids": ["S1"],
        },
        "key_points": [
            {"point": "A delay introduces a power of z.", "source_ids": ["S1"]},
            {"point": "The sign follows the shift convention.", "source_ids": ["S1"]},
        ],
        "example": {
            "text": "The lecture applies the property to a delayed sequence.",
            "source_ids": ["S1"],
        },
        "summary": {
            "text": "Relate the time shift to the corresponding z power.",
            "source_ids": ["S1"],
        },
        "citations": [citation],
        "limitations": [],
    }


def _safe_result() -> dict[str, Any]:
    return {
        "answer": "A grounded explanation [S1].",
        "status": "concept_explanation_created",
        "citations": [
            {
                "source_id": "S1",
                "document_id": "signals-1",
                "filename": "Signals.pdf",
                "citation_unit": "page",
                "unit_number": 12,
                "page_number": 12,
                "raw_evidence": "must not appear",
            }
        ],
        "activity": [
            {
                "type": "agent",
                "name": "supervisor",
                "destination": "concept_explainer_specialist",
                "reasoning": "private reasoning",
            },
            {
                "type": "tool",
                "name": "retrieve_course_evidence",
                "status": "completed",
                "result_count": 3,
                "arguments": {"api_key": "secret-token-value"},
                "raw_result": "private evidence",
            },
            {
                "type": "tool",
                "name": "unapproved_tool",
                "status": "completed",
            },
        ],
        "concept_explanation": _concept_explanation(),
        "concept_explanation_created_this_turn": True,
    }


@dataclass
class CountingGraph:
    result: dict[str, Any] = field(default_factory=_safe_result)
    calls: list[tuple[dict[str, Any], dict[str, Any] | None]] = field(
        default_factory=list
    )
    checkpointer: None = None

    async def ainvoke(self, state: dict[str, Any], *, config=None):
        self.calls.append((state, config))
        return self.result


class FailingGraph:
    checkpointer = None

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, *_: Any, **__: Any):
        self.calls += 1
        raise RuntimeError("secret-token-value at C:/private/path")


def _events(response_text: str) -> list[tuple[str, dict[str, Any]]]:
    parsed: list[tuple[str, dict[str, Any]]] = []
    for block in response_text.strip().split("\n\n"):
        lines = block.splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("event: ")
        assert lines[1].startswith("data: ")
        parsed.append(
            (
                lines[0].removeprefix("event: "),
                json.loads(lines[1].removeprefix("data: ")),
            )
        )
    return parsed


def test_stream_contract_is_ordered_safe_and_executes_graph_once() -> None:
    graph = CountingGraph()
    api = create_chat_app(graph=graph)

    with TestClient(api) as client:
        response = client.post(
            "/chat/stream",
            json={
                "message": "Explain the Z-transform.",
                "thread_id": "sse-thread",
                "course": "Signals and Systems",
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    events = _events(response.text)
    assert [name for name, _ in events] == [
        "started",
        "activity",
        "activity",
        "final",
        "done",
    ]
    assert events[0][1] == {"thread_id": "sse-thread"}
    assert events[-1][1] == {
        "thread_id": "sse-thread",
        "status": "completed",
    }
    assert len(graph.calls) == 1
    state, config = graph.calls[0]
    assert config == {"configurable": {"thread_id": "sse-thread"}}
    assert len(state["messages"]) == 1
    assert isinstance(state["messages"][0], HumanMessage)
    assert state["messages"][0].content == "Explain the Z-transform."

    activity = [data for name, data in events if name == "activity"]
    assert activity == [
        {
            "type": "agent",
            "name": "supervisor",
            "destination": "concept_explainer_specialist",
        },
        {
            "type": "tool",
            "name": "retrieve_course_evidence",
            "status": "completed",
            "result_count": 3,
        },
    ]
    final = next(data for name, data in events if name == "final")
    assert final["thread_id"] == "sse-thread"
    assert final["citations"][0]["document_id"] == "signals-1"
    assert final["concept_explanation"]["title"] == "Time shifting"
    for forbidden in (
        "secret-token-value",
        "private reasoning",
        "private evidence",
        "raw_evidence",
        "arguments",
        "C:/private/path",
    ):
        assert forbidden not in response.text


def test_stream_final_payload_matches_post_chat_public_projection() -> None:
    regular_graph = CountingGraph()
    stream_graph = CountingGraph()
    regular_api = create_chat_app(graph=regular_graph)
    stream_api = create_chat_app(graph=stream_graph)
    payload = {
        "message": "Explain the Z-transform.",
        "thread_id": "parity-thread",
        "course": "Signals and Systems",
    }

    with TestClient(regular_api) as client:
        regular = client.post("/chat", json=payload)
    with TestClient(stream_api) as client:
        streamed = client.post("/chat/stream", json=payload)

    final = next(
        data for name, data in _events(streamed.text) if name == "final"
    )
    assert regular.status_code == streamed.status_code == 200
    assert final == regular.json()
    assert len(regular_graph.calls) == len(stream_graph.calls) == 1


def test_stream_retains_scheduling_approval_state() -> None:
    result = {
        "answer": "Review this booking and confirm or cancel.",
        "status": "approval_required",
        "citations": [],
        "activity": [
            {
                "type": "approval",
                "name": "booking_confirmation",
                "status": "waiting",
            }
        ],
        "booking_workflow": {
            "tutor_display_name": "Tutor One (Synthetic)",
            "course": "Signals and Systems",
            "topic": "Z-transform",
            "start_time": "2030-05-11T17:00:00+03:00",
            "end_time": "2030-05-11T18:00:00+03:00",
            "timezone": "Asia/Beirut",
            "confirmation_email": "student@example.edu",
            "status": "pending_approval",
            "email_delivery_status": "not_sent",
            "provider_id": "must-not-appear",
        },
        "__interrupt__": [object()],
    }
    api = create_chat_app(graph=CountingGraph(result=result))

    with TestClient(api) as client:
        response = client.post(
            "/chat/stream",
            json={"message": "Propose the selected slot.", "thread_id": "approval-thread"},
        )

    final = next(
        data for name, data in _events(response.text) if name == "final"
    )
    assert final["status"] == "approval_required"
    assert final["approval_required"] is True
    assert final["booking_workflow"]["topic"] == "Z-transform"
    assert "provider_id" not in response.text


def test_stream_provider_failure_is_sanitized_and_done() -> None:
    graph = FailingGraph()
    api = create_chat_app(graph=graph)

    with TestClient(api) as client:
        response = client.post(
            "/chat/stream",
            json={"message": "Explain CNNs.", "thread_id": "failed-thread"},
        )

    events = _events(response.text)
    assert [name for name, _ in events] == ["started", "error", "done"]
    assert events[1][1] == {
        "category": "chat_execution_failed",
        "message": "CoursePilot could not complete this chat turn safely.",
    }
    assert events[2][1]["status"] == "error"
    assert graph.calls == 1
    assert "secret-token-value" not in response.text
    assert "C:/private/path" not in response.text
    assert "Traceback" not in response.text


def test_stream_uses_same_request_validation_as_chat() -> None:
    api = create_chat_app(graph=CountingGraph())
    with TestClient(api) as client:
        regular = client.post("/chat", json={"message": "   "})
        streamed = client.post("/chat/stream", json={"message": "   "})

    assert regular.status_code == streamed.status_code == 422


def test_stream_turn_creates_one_checkpointed_user_message() -> None:
    class FinishRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def __call__(self, _: dict[str, Any]):
            self.calls += 1
            return {"route": "FINISH", "completion_mode": "grounded_answer"}

    router = FinishRouter()
    graph = build_coursepilot_agent_graph(supervisor_router=router)
    api = create_chat_app(graph=graph)

    with TestClient(api) as client:
        response = client.post(
            "/chat/stream",
            json={"message": "Hello CoursePilot.", "thread_id": "checkpoint-thread"},
        )
        history = client.get("/threads/checkpoint-thread/messages")

    assert response.status_code == history.status_code == 200
    messages = history.json()["messages"]
    assert [item["role"] for item in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "Hello CoursePilot."
    assert sum(item["role"] == "user" for item in messages) == 1
    assert router.calls == 1


def test_started_event_precedes_execution() -> None:
    graph = CountingGraph()
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                coursepilot_graph=graph,
                chat_thread_repository=InMemoryChatThreadRepository(),
            )
        ),
        is_disconnected=lambda: asyncio.sleep(0, result=False),
    )

    async def scenario():
        stream = _chat_sse_events(
            payload=ChatRequest(message="Explain pooling."),
            request=request,
            thread_id="prompt-thread",
        )
        started = await anext(stream)
        calls_at_started = len(graph.calls)
        remaining = [item async for item in stream]
        return started, calls_at_started, remaining

    started, calls_at_started, remaining = asyncio.run(scenario())
    assert _events(started)[0] == (
        "started",
        {"thread_id": "prompt-thread"},
    )
    assert calls_at_started == 0
    assert len(graph.calls) == 1
    assert _events("".join(remaining))[-1][0] == "done"


def test_client_disconnect_cancels_in_flight_execution() -> None:
    class BlockingGraph:
        checkpointer = None

        def __init__(self) -> None:
            self.calls = 0
            self.cancelled = False

        async def ainvoke(self, *_: Any, **__: Any):
            self.calls += 1
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    graph = BlockingGraph()
    disconnect_checks = 0

    async def is_disconnected() -> bool:
        nonlocal disconnect_checks
        disconnect_checks += 1
        return disconnect_checks >= 2

    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                coursepilot_graph=graph,
                chat_thread_repository=InMemoryChatThreadRepository(),
            )
        ),
        is_disconnected=is_disconnected,
    )

    async def scenario():
        stream = _chat_sse_events(
            payload=ChatRequest(message="Explain pooling."),
            request=request,
            thread_id="disconnect-thread",
            timeout_seconds=1,
            disconnect_poll_seconds=0.001,
        )
        started = await anext(stream)
        remaining = [item async for item in stream]
        return started, remaining

    started, remaining = asyncio.run(scenario())
    assert _events(started)[0][0] == "started"
    assert remaining == []
    assert graph.calls == 1
    assert graph.cancelled is True


def test_stream_timeout_is_bounded_and_sanitized() -> None:
    class BlockingGraph:
        checkpointer = None

        async def ainvoke(self, *_: Any, **__: Any):
            await asyncio.Event().wait()

    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                coursepilot_graph=BlockingGraph(),
                chat_thread_repository=InMemoryChatThreadRepository(),
            )
        ),
        is_disconnected=lambda: asyncio.sleep(0, result=False),
    )

    async def scenario():
        return [
            item
            async for item in _chat_sse_events(
                payload=ChatRequest(message="Explain pooling."),
                request=request,
                thread_id="timeout-thread",
                timeout_seconds=0.01,
                disconnect_poll_seconds=0.001,
            )
        ]

    events = _events("".join(asyncio.run(scenario())))
    assert [name for name, _ in events] == ["started", "error", "done"]
    assert events[1][1]["category"] == "timeout"
    assert events[-1][1]["status"] == "error"
