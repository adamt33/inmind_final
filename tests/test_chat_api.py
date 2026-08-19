"""Deterministic tests for the conversational FastAPI wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.evidence_auditor import (
    EvidenceAudit,
    EvidenceAuditContext,
    EvidenceRequirement,
)
from app.agents.graph import build_coursepilot_agent_graph
from app.chat_api import create_chat_app
from app.mastery import MasteryStore
from app.mongodb_persistence import (
    InMemoryChatThreadRepository,
    PersistenceConfigurationError,
)


def evidence_item(index: int) -> dict[str, Any]:
    return {
        "text": f"Grounded evidence {index}",
        "document_id": f"document-{index}",
        "course": "Deep Learning",
        "filename": f"lecture-{index}.pdf",
        "citation_unit": "page",
        "authoritative_unit_number": index,
        "unit_number": index,
        "page_number": index,
        "chunk_id": f"chunk-{index}",
        "collection_name": "coursepilot_multicourse_multimodal",
        "embedding_model": "nomic-embed-text",
        "retrieval_score": 0.9,
    }


def citation_for(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": "S1",
        "document_id": item["document_id"],
        "filename": item["filename"],
        "citation_unit": item["citation_unit"],
        "unit_number": item["authoritative_unit_number"],
        "page_number": item["page_number"],
        "chunk_id": item["chunk_id"],
        "collection_name": item["collection_name"],
        "embedding_model": item["embedding_model"],
    }


@dataclass
class FakeRouter:
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def __call__(self, state: dict[str, Any]) -> str:
        self.calls.append(dict(state))
        if not state.get("evidence"):
            return "retrieval_specialist"
        if not str(state.get("answer") or "").strip():
            return "answer_specialist"
        return "FINISH"


@dataclass
class FakeRetrieveTool:
    name: str = "retrieve_course_evidence"
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(arguments)
        item = evidence_item(len(self.calls))
        return {
            "evidence": [item],
            "routing": {
                "strategy": "dense",
                "final_embedding_model": "nomic-embed-text",
                "queried_backends": [
                    {
                        "collection_name": item["collection_name"],
                        "embedding_model": item["embedding_model"],
                    }
                ],
            },
        }


@dataclass
class FakeDetailsTool:
    name: str = "get_document_details"
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(arguments)
        return {
            "status": "not_found",
            "document_id": arguments.get("document_id"),
            "document": None,
        }


async def sufficient_audit(context: EvidenceAuditContext) -> EvidenceAudit:
    return EvidenceAudit(
        sufficient=True,
        requirements=[
            EvidenceRequirement(
                requirement_id="R1",
                claim="Support the requested answer.",
                required_document_ids=[],
                required_document_names=[],
                support_citation_ids=["S1"],
                status="SUPPORTED",
                reason="Synthetic evidence directly supports the answer.",
                recovery_query=None,
            )
        ],
        missing_documents=[],
        recommended_action="ANSWER",
        reason="Synthetic evidence is sufficient.",
    )


async def grounded_answer(state: dict[str, Any]) -> dict[str, Any]:
    item = state["evidence"][0]
    return {
        "answer": f"Grounded response to: {state['question']} [S1].",
        "citations": [citation_for(item)],
        "answerable": True,
    }


def test_chat_generates_thread_and_reuses_shared_conversation() -> None:
    router = FakeRouter()
    retrieve = FakeRetrieveTool()
    details = FakeDetailsTool()
    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        mcp_tool_loader=lambda: (retrieve, details),
        answer_generator=grounded_answer,
        evidence_auditor=sufficient_audit,
        catalog_loader=lambda: {"documents": []},
    )
    api = create_chat_app(graph=graph)

    with TestClient(api) as client:
        first = client.post("/chat", json={"message": "What is a Transformer?"})
        assert first.status_code == 200
        thread_id = first.json()["thread_id"]
        assert str(UUID(thread_id)) == thread_id
        assert api.state.coursepilot_graph is graph

        second = client.post(
            "/chat",
            json={
                "message": "How is it different from an RNN?",
                "thread_id": thread_id,
            },
        )
        history = client.get(f"/threads/{thread_id}/messages")
        thread_list = client.get("/threads")

    assert second.status_code == 200
    assert second.json()["thread_id"] == thread_id
    assert set(second.json()) == {
        "thread_id",
        "answer",
        "citations",
        "activity",
            "status",
            "evidence_mode",
            "visual_units_used",
        }
    assert set(second.json()["citations"][0]) == {
        "source_id",
        "document_id",
        "filename",
        "citation_unit",
        "unit_number",
        "page_number",
    }
    assert "Grounded evidence" not in second.text
    assert "route_history" not in second.text
    assert "checkpoint" not in second.text
    assert [
        event
        for event in second.json()["activity"]
        if event["type"] == "tool"
    ] == [
        {
            "type": "tool",
            "name": "retrieve_course_evidence",
            "status": "completed",
            "result_count": 1,
        }
    ]
    assert "What is a Transformer?" in retrieve.calls[1]["question"]
    assert "How is it different from an RNN?" in retrieve.calls[1]["question"]
    assert history.status_code == 200
    assert history.json() == {
        "thread_id": thread_id,
        "course_status": "missing",
        "messages": [
            {"role": "user", "content": "What is a Transformer?"},
            {
                "role": "assistant",
                "content": "Grounded response to: What is a Transformer? [S1].",
            },
            {"role": "user", "content": "How is it different from an RNN?"},
            {
                "role": "assistant",
                "content": (
                    "Grounded response to: How is it different from an RNN? "
                    "[S1]."
                ),
            },
        ],
    }
    assert thread_list.status_code == 200
    assert thread_list.json()["threads"][0]["thread_id"] == thread_id
    assert thread_list.json()["threads"][0]["title"] == (
        "What is a Transformer?"
    )
    assert set(thread_list.json()["threads"][0]) == {
        "thread_id",
        "title",
        "created_at",
        "updated_at",
    }


def test_recreated_application_restores_and_continues_persisted_thread() -> None:
    saver = InMemorySaver()
    threads = InMemoryChatThreadRepository()

    def make_api() -> Any:
        return create_chat_app(
            graph=build_coursepilot_agent_graph(
                supervisor_router=FakeRouter(),
                mcp_tool_loader=lambda: (
                    FakeRetrieveTool(),
                    FakeDetailsTool(),
                ),
                answer_generator=grounded_answer,
                checkpointer=saver,
            ),
            chat_thread_repository=threads,
        )

    with TestClient(make_api()) as first_client:
        first = first_client.post(
            "/chat",
            json={"message": "Explain pooling.", "thread_id": "persistent-chat"},
        )
    assert first.status_code == 200

    with TestClient(make_api()) as second_client:
        restored = second_client.get("/threads/persistent-chat/messages")
        continued = second_client.post(
            "/chat",
            json={
                "message": "What did I ask earlier?",
                "thread_id": "persistent-chat",
            },
        )
        listed = second_client.get("/threads")

    assert restored.status_code == 200
    assert restored.json()["messages"][0]["content"] == "Explain pooling."
    assert continued.status_code == 200
    assert listed.json()["threads"][0]["thread_id"] == "persistent-chat"


def test_different_thread_ids_remain_isolated() -> None:
    router = FakeRouter()
    retrieve = FakeRetrieveTool()
    details = FakeDetailsTool()
    api = create_chat_app(
        graph=build_coursepilot_agent_graph(
            supervisor_router=router,
            mcp_tool_loader=lambda: (retrieve, details),
            answer_generator=grounded_answer,
            evidence_auditor=sufficient_audit,
            catalog_loader=lambda: {"documents": []},
        )
    )

    with TestClient(api) as client:
        first = client.post(
            "/chat",
            json={"message": "Explain CNNs.", "thread_id": "thread-one"},
        )
        second = client.post(
            "/chat",
            json={"message": "Explain RNNs.", "thread_id": "thread-two"},
        )
        first_history = client.get("/threads/thread-one/messages")
        second_history = client.get("/threads/thread-two/messages")

    assert first.status_code == second.status_code == 200
    assert first_history.json()["messages"][0]["content"] == "Explain CNNs."
    assert second_history.json()["messages"][0]["content"] == "Explain RNNs."
    assert len(first_history.json()["messages"]) == 2
    assert len(second_history.json()["messages"]) == 2
    assert retrieve.calls[0]["question"] == "Explain CNNs."
    assert retrieve.calls[1]["question"] == "Explain RNNs."


def test_chat_and_thread_validation_fail_safely() -> None:
    api = create_chat_app(
        graph=build_coursepilot_agent_graph(
            supervisor_router=FakeRouter(),
            mcp_tool_loader=lambda: (FakeRetrieveTool(), FakeDetailsTool()),
            answer_generator=grounded_answer,
            evidence_auditor=sufficient_audit,
            catalog_loader=lambda: {"documents": []},
        )
    )

    with TestClient(api) as client:
        blank = client.post("/chat", json={"message": "   "})
        invalid_thread = client.post(
            "/chat",
            json={"message": "Explain CNNs.", "thread_id": "../unsafe"},
        )
        unknown = client.get("/threads/unknown-thread/messages")

    assert blank.status_code == 422
    assert invalid_thread.status_code == 422
    assert unknown.status_code == 404
    assert "checkpoint" not in unknown.text.casefold()


def test_health_does_not_invoke_the_agent() -> None:
    router = FakeRouter()
    retrieve = FakeRetrieveTool()
    details = FakeDetailsTool()
    api = create_chat_app(
        graph=build_coursepilot_agent_graph(
            supervisor_router=router,
            mcp_tool_loader=lambda: (retrieve, details),
            answer_generator=grounded_answer,
            evidence_auditor=sufficient_audit,
            catalog_loader=lambda: {"documents": []},
        )
    )

    with TestClient(api) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert router.calls == []
    assert retrieve.calls == []
    assert details.calls == []


def test_fastapi_default_explicitly_disables_evidence_auditor(
    monkeypatch: Any,
) -> None:
    selected: dict[str, Any] = {}
    sentinel_graph = object()
    sentinel_checkpointer = object()
    closed: list[bool] = []

    def fake_builder(**kwargs: Any) -> object:
        selected.update(kwargs)
        return sentinel_graph

    monkeypatch.setattr("app.chat_api.build_coursepilot_agent_graph", fake_builder)

    runtime = SimpleNamespace(
        checkpointer=sentinel_checkpointer,
        chat_threads=InMemoryChatThreadRepository(),
        mastery=MasteryStore(":memory:"),
        close=lambda: closed.append(True),
    )
    api = create_chat_app(mongodb_runtime_factory=lambda _: runtime)

    with TestClient(api):
        assert api.state.coursepilot_graph is sentinel_graph
        assert selected["enable_evidence_auditor"] is False
        assert selected["checkpointer"] is sentinel_checkpointer
        assert selected["booking_repository"] is None
        assert selected["attachment_repository"] is api.state.attachment_repository
    assert closed == [True]


def test_fastapi_mongodb_startup_failure_is_sanitized() -> None:
    def unavailable(_: Any) -> Any:
        raise PersistenceConfigurationError(
            "mongodb+srv://private-user:private-password@example.invalid"
        )

    api = create_chat_app(mongodb_runtime_factory=unavailable)

    with pytest.raises(RuntimeError) as raised:
        with TestClient(api):
            pass

    assert str(raised.value) == (
        "CoursePilot MongoDB persistence could not start safely."
    )
    assert "private-user" not in str(raised.value)
    assert "private-password" not in str(raised.value)


def test_agent_failure_returns_sanitized_500() -> None:
    class FailingGraph:
        checkpointer = None

        async def ainvoke(self, *_: Any, **__: Any) -> dict[str, Any]:
            raise RuntimeError("secret-token-value")

    api = create_chat_app(graph=FailingGraph())

    with TestClient(api) as client:
        response = client.post("/chat", json={"message": "Explain CNNs."})

    assert response.status_code == 500
    assert response.json() == {"detail": "CoursePilot chat processing failed."}
    assert "secret-token-value" not in response.text


def test_document_details_activity_records_the_actual_mcp_tool() -> None:
    class DetailsRouter:
        async def __call__(self, state: dict[str, Any]) -> dict[str, str]:
            if not str(state.get("answer") or "").strip():
                return {
                    "route": "retrieval_specialist",
                    "completion_mode": "document_details_only",
                }
            return {
                "route": "FINISH",
                "completion_mode": "document_details_only",
            }

    retrieve = FakeRetrieveTool()
    details = FakeDetailsTool()
    api = create_chat_app(
        graph=build_coursepilot_agent_graph(
            supervisor_router=DetailsRouter(),
            mcp_tool_loader=lambda: (retrieve, details),
            answer_generator=grounded_answer,
            evidence_auditor=sufficient_audit,
            catalog_loader=lambda: {"documents": []},
        )
    )

    with TestClient(api) as client:
        response = client.post(
            "/chat",
            json={
                "message": "Show this document's details.",
                "document_id": "document-1",
            },
        )

    assert response.status_code == 200
    assert details.calls == [{"document_id": "document-1"}]
    assert retrieve.calls == []
    assert [
        event
        for event in response.json()["activity"]
        if event["type"] == "tool"
    ] == [
        {
            "type": "tool",
            "name": "get_document_details",
            "status": "completed",
        }
    ]


def test_tool_activity_resets_between_conversation_turns() -> None:
    retrieve = FakeRetrieveTool()
    api = create_chat_app(
        graph=build_coursepilot_agent_graph(
            supervisor_router=FakeRouter(),
            mcp_tool_loader=lambda: (retrieve, FakeDetailsTool()),
            answer_generator=grounded_answer,
            evidence_auditor=sufficient_audit,
            catalog_loader=lambda: {"documents": []},
        )
    )

    with TestClient(api) as client:
        first = client.post(
            "/chat",
            json={"message": "Explain CNNs.", "thread_id": "same-thread"},
        )
        second = client.post(
            "/chat",
            json={"message": "And pooling?", "thread_id": "same-thread"},
        )

    for response in (first, second):
        tool_events = [
            event
            for event in response.json()["activity"]
            if event["type"] == "tool"
        ]
        assert len(tool_events) == 1
        assert tool_events[0]["name"] == "retrieve_course_evidence"
    assert len(retrieve.calls) == 2


def test_no_tool_activity_is_inferred_when_no_tool_was_invoked() -> None:
    class FinishRouter:
        async def __call__(self, _: dict[str, Any]) -> str:
            return "FINISH"

    retrieve = FakeRetrieveTool()
    details = FakeDetailsTool()
    api = create_chat_app(
        graph=build_coursepilot_agent_graph(
            supervisor_router=FinishRouter(),
            mcp_tool_loader=lambda: (retrieve, details),
            answer_generator=grounded_answer,
            evidence_auditor=sufficient_audit,
            catalog_loader=lambda: {"documents": []},
        )
    )

    with TestClient(api) as client:
        response = client.post("/chat", json={"message": "Hello."})

    assert response.status_code == 200
    assert retrieve.calls == []
    assert details.calls == []
    assert all(
        event["type"] != "tool" for event in response.json()["activity"]
    )


def test_chat_activity_exposes_only_allowlisted_safe_fields() -> None:
    class CraftedGraph:
        checkpointer = None

        async def ainvoke(self, *_: Any, **__: Any) -> dict[str, Any]:
            return {
                "answer": "Safe answer.",
                "citations": [],
                "status": "answered",
                "activity": [
                    {
                        "type": "tool",
                        "name": "retrieve_course_evidence",
                        "status": "completed",
                        "result_count": 99,
                        "arguments": {"api_key": "secret-token-value"},
                        "raw_result": "private evidence text",
                        "filesystem_path": "C:/private/path",
                    },
                    {
                        "type": "tool",
                        "name": "unapproved_tool",
                        "status": "completed",
                        "secret": "secret-token-value",
                    },
                    {
                        "type": "agent",
                        "name": "supervisor",
                        "destination": "retrieval_specialist",
                        "reasoning": "private chain of thought",
                    },
                ],
            }

    api = create_chat_app(graph=CraftedGraph())

    with TestClient(api) as client:
        response = client.post("/chat", json={"message": "Safe question."})

    assert response.status_code == 200
    assert response.json()["activity"] == [
        {
            "type": "tool",
            "name": "retrieve_course_evidence",
            "status": "completed",
            "result_count": 5,
        },
        {
            "type": "agent",
            "name": "supervisor",
            "destination": "retrieval_specialist",
        },
    ]
    for forbidden in (
        "secret-token-value",
        "private evidence text",
        "private chain of thought",
        "C:/private/path",
        "arguments",
        "raw_result",
        "reasoning",
    ):
        assert forbidden not in response.text
