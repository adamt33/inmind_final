from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agents.graph import build_coursepilot_agent_graph
from app.chat_api import create_chat_app
from app.core.config import Settings
from app.observability import (
    LangfuseObservability,
    NoOpObservability,
    RecordingObservability,
    create_observability,
    generation_usage_metadata,
    sanitize_metadata,
)


class SimpleGraph:
    checkpointer = None

    def __init__(self, *, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    async def ainvoke(self, *_: Any, **__: Any) -> dict[str, Any]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("private provider response secret-value")
        return {
            "answer": "Safe public answer.",
            "citations": [],
            "status": "answered",
            "activity": [],
        }


class FakeTool:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    async def ainvoke(self, _: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.name == "get_document_details":
            return {"status": "not_found", "document": None}
        return {
            "evidence": [
                {
                    "text": "private lecture evidence",
                    "course": "Deep Learning",
                    "document_id": "private-document-id",
                    "filename": "private.pdf",
                    "page_number": 2,
                    "citation_unit": "page",
                    "unit_number": 2,
                }
            ],
            "routing": {"retrieval_mode": "course_filtered"},
        }


class FakeRouter:
    def __init__(self) -> None:
        self.routes = iter(
            ["retrieval_specialist", "answer_specialist", "FINISH"]
        )

    async def __call__(self, _: dict[str, Any]) -> str:
        return next(self.routes)


async def fake_answer(_: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": "Pooling reduces spatial dimensions.",
        "answerable": True,
        "citations": [
            {
                "document_id": "private-document-id",
                "course": "Deep Learning",
                "filename": "private.pdf",
                "page_number": 2,
                "citation_unit": "page",
                "unit_number": 2,
            }
        ],
    }


def _flatten(item: Any) -> list[Any]:
    result = [item]
    for child in item.children:
        result.extend(_flatten(child))
    return result


def test_configuration_is_disabled_by_default_and_validates_sample_rate() -> None:
    settings = Settings(_env_file=None)
    assert settings.langfuse_enabled is False
    assert settings.langfuse_sample_rate == 1.0
    assert settings.langfuse_observe_decorator_io_capture_enabled is False
    assert isinstance(create_observability(settings), NoOpObservability)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, langfuse_sample_rate=1.1)


def test_enabled_missing_keys_and_invalid_url_fail_open() -> None:
    missing = Settings(_env_file=None, langfuse_enabled=True)
    assert isinstance(create_observability(missing), NoOpObservability)
    invalid = Settings(
        _env_file=None,
        langfuse_enabled=True,
        langfuse_public_key="public-placeholder",
        langfuse_secret_key="secret-placeholder",
        langfuse_base_url="not-a-url",
    )
    assert isinstance(create_observability(invalid), NoOpObservability)


def test_metadata_allowlist_removes_all_content_and_identifiers() -> None:
    safe = sanitize_metadata(
        {
            "active_course": "Signals and Systems",
            "latency_ms": 12.5,
            "raw_user_message": "secret student message",
            "answer": "private model answer",
            "evidence": "private evidence",
            "filename": "lecture.pdf",
            "email": "student@example.test",
            "workflow_id": "private-workflow",
            "path": "C:/private/path",
            "api_key": "secret-value",
            "exception": "stack trace",
        }
    )
    assert safe == {"active_course": "Signals and Systems", "latency_ms": 12.5}


def test_one_root_per_chat_and_thread_is_the_session() -> None:
    observer = RecordingObservability()
    graph = SimpleGraph()
    app = create_chat_app(graph=graph, observability=observer)
    with TestClient(app) as client:
        first = client.post(
            "/chat", json={"message": "private first question", "thread_id": "thread-a"}
        )
        second = client.post(
            "/chat", json={"message": "private second question", "thread_id": "thread-a"}
        )
        third = client.post(
            "/chat", json={"message": "private third question", "thread_id": "thread-b"}
        )
    assert first.status_code == second.status_code == third.status_code == 200
    assert graph.calls == 3
    assert [item.name for item in observer.records] == ["coursepilot.chat"] * 3
    assert [item.session_id for item in observer.records] == [
        "thread-a",
        "thread-a",
        "thread-b",
    ]
    assert all(item.ended for item in observer.records)
    assert observer.flush_calls == observer.shutdown_calls == 1


def test_stream_has_one_distinct_root_and_one_graph_invocation() -> None:
    observer = RecordingObservability()
    graph = SimpleGraph()
    app = create_chat_app(graph=graph, observability=observer)
    with TestClient(app) as client:
        response = client.post(
            "/chat/stream",
            json={"message": "private streamed question", "thread_id": "stream-thread"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert graph.calls == 1
    assert [(item.name, item.session_id) for item in observer.records] == [
        ("coursepilot.chat_stream", "stream-thread")
    ]
    assert observer.records[0].ended is True


def test_actual_graph_nodes_tools_and_generation_are_nested_without_content() -> None:
    observer = RecordingObservability()
    retrieve = FakeTool("retrieve_course_evidence")
    details = FakeTool("get_document_details")
    graph = build_coursepilot_agent_graph(
        supervisor_router=FakeRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        answer_generator=fake_answer,
    )
    app = create_chat_app(graph=graph, observability=observer)
    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={
                "message": "private pooling question",
                "thread_id": "trace-thread",
                "course": "Deep Learning",
            },
        )
    assert response.status_code == 200
    assert retrieve.calls == 1
    records = _flatten(observer.records[0])
    names = [item.name for item in records]
    assert names.count("input_guard") == 1
    assert names.count("supervisor") == 3
    assert names.count("retrieval_specialist") == 1
    assert names.count("retrieve_course_evidence") == 1
    assert names.count("answer_specialist") == 1
    assert names.count("model_generation") == 1
    assert names.count("output_guard") == 1
    tool = next(item for item in records if item.name == "retrieve_course_evidence")
    assert tool.as_type == "tool"
    assert tool.parent is not None and tool.parent.name == "retrieval_specialist"
    serialized = json.dumps(
        [
            {"name": item.name, "metadata": item.metadata}
            for item in records
        ],
        sort_keys=True,
    )
    for forbidden in (
        "private pooling question",
        "private lecture evidence",
        "private-document-id",
        "private.pdf",
    ):
        assert forbidden not in serialized


def test_observability_start_failure_cannot_change_response_or_retry_graph() -> None:
    observer = RecordingObservability(fail_on_start=True)
    graph = SimpleGraph()
    app = create_chat_app(graph=graph, observability=observer)
    with TestClient(app) as client:
        response = client.post("/chat", json={"message": "safe question"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Safe public answer."
    assert graph.calls == 1
    assert observer.records == []


class FakeRawObservation:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class FakeObservationContext:
    def __init__(self, raw: FakeRawObservation, *, fail_close: bool = False) -> None:
        self.raw = raw
        self.fail_close = fail_close

    def __enter__(self) -> FakeRawObservation:
        return self.raw

    def __exit__(self, *_: Any) -> None:
        if self.fail_close:
            raise RuntimeError("private close failure")


class FakeLangfuseClient:
    def __init__(self, *, fail_child: bool = False, fail_shutdown: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_child = fail_child
        self.fail_shutdown = fail_shutdown

    def start_as_current_observation(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.fail_child and len(self.calls) > 1:
            raise RuntimeError("private child failure")
        return FakeObservationContext(FakeRawObservation())

    def flush(self) -> None:
        if self.fail_shutdown:
            raise RuntimeError("private flush failure")

    def shutdown(self) -> None:
        if self.fail_shutdown:
            raise RuntimeError("private shutdown failure")


def test_langfuse_adapter_never_captures_input_output_and_child_failure_is_open() -> None:
    client = FakeLangfuseClient(fail_child=True)
    observer = LangfuseObservability(client, environment="test")
    with observer.root("coursepilot.chat", session_id="opaque-thread"):
        with observer.observation(
            "supervisor",
            as_type="agent",
            metadata={"validated_intent": "concept_explanation"},
        ):
            pass
    assert len(client.calls) == 2
    assert all(call.get("input") is None and call.get("output") is None for call in client.calls)
    assert "private child failure" not in json.dumps(client.calls)


def test_shutdown_failure_is_swallowed() -> None:
    observer = LangfuseObservability(
        FakeLangfuseClient(fail_shutdown=True), environment="test"
    )
    observer.flush_shutdown()


def test_generation_usage_is_recorded_only_when_available() -> None:
    response = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=11,
            candidates_token_count=7,
            total_token_count=18,
        )
    )
    assert generation_usage_metadata(response) == {
        "prompt_token_count": 11,
        "completion_token_count": 7,
        "total_token_count": 18,
    }
    assert generation_usage_metadata(SimpleNamespace()) == {}
