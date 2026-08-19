"""Deterministic tests for the transactional tutoring booking workflow."""

from __future__ import annotations

import asyncio
import base64
from email import message_from_bytes
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from langgraph.types import Command

from app.agents.concept_explainer import ConceptExplanationGenerationRequest
from app.agents.graph import build_coursepilot_agent_graph, invoke_coursepilot_agent
from app.agents.multimodal_answer_specialist import (
    PreparedVisualEvidence,
    RenderedEvidenceUnit,
)
from app.agents.scheduling_state import safe_scheduling_context
from app.booking_tools import (
    BookingToolRuntime,
    cancel_booking,
    create_booking,
    list_slots,
    send_confirmation,
    set_booking_tool_runtime_for_tests,
    update_booking,
)
from app.chat_api import _chat_response_from_result, create_chat_app
from app.scheduling import (
    BookingWorkflow,
    GoogleGmailProvider,
    InMemoryBookingRepository,
    GoogleCalendarProvider,
    SchedulingUnavailable,
    TutoringSlot,
    new_booking_workflow,
)
from app.streamlit_client import (
    booking_approval_pending,
    build_booking_resume_payload,
    classify_booking_approval_text,
    format_activity_event,
    format_booking_time_range,
    parse_chat_response,
    resume_booking_approval,
)


def run(coroutine):
    return asyncio.run(coroutine)


def slot(number: int = 1) -> TutoringSlot:
    start = datetime(2030, 5, 10 + number, 17, tzinfo=timezone.utc)
    return TutoringSlot(
        slot_id=f"slot-{number}",
        start_time=start,
        end_time=start + timedelta(minutes=60),
        timezone="UTC",
    )


def pending_workflow(
    repository: InMemoryBookingRepository,
    *,
    thread_id: str = "thread-one",
    student_id: str = "student-one",
) -> BookingWorkflow:
    return repository.create_or_get(
        new_booking_workflow(
            student_id=student_id,
            thread_id=thread_id,
            tutor_id="synthetic-tutor-1",
            tutor_display_name="Tutor One (Synthetic)",
            course="Deep Learning",
            topic="pooling",
            objectives=["Explain pooling"],
            slot=slot(),
            confirmation_email="student@example.edu",
        )
    )


@dataclass
class FakeCalendar:
    fail_create: bool = False
    slots: list[TutoringSlot] = field(default_factory=lambda: [slot(1), slot(2)])
    list_calls: int = 0
    create_calls: int = 0
    update_calls: int = 0
    cancel_calls: int = 0

    def list_slots(self, *, timezone_name: str, duration_minutes: int):
        self.list_calls += 1
        return self.slots

    def create_event(self, workflow: BookingWorkflow) -> str:
        self.create_calls += 1
        if self.fail_create:
            raise RuntimeError("private calendar failure")
        return "provider-event-private"

    def update_event(self, workflow: BookingWorkflow) -> str:
        self.update_calls += 1
        return str(workflow.calendar_event_id)

    def cancel_event(self, workflow: BookingWorkflow) -> None:
        self.cancel_calls += 1


@dataclass
class FakeGmail:
    fail: bool = False
    calls: int = 0

    def send_confirmation(self, workflow: BookingWorkflow) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("private gmail failure")


@pytest.fixture(autouse=True)
def reset_booking_runtime():
    set_booking_tool_runtime_for_tests(None)
    yield
    set_booking_tool_runtime_for_tests(None)


def install_runtime(
    repository: InMemoryBookingRepository,
    calendar: FakeCalendar,
    gmail: FakeGmail,
) -> None:
    set_booking_tool_runtime_for_tests(
        BookingToolRuntime(repository=repository, calendar=calendar, gmail=gmail)
    )


def confirm(repository: InMemoryBookingRepository, workflow: BookingWorkflow):
    confirmed = workflow.model_copy(
        update={"status": "confirmed", "updated_at": datetime.now(timezone.utc)}
    )
    return repository.save(confirmed)


def test_availability_lookup_is_read_only() -> None:
    repository = InMemoryBookingRepository()
    calendar = FakeCalendar()
    gmail = FakeGmail()
    install_runtime(repository, calendar, gmail)

    result = list_slots(timezone_name="UTC", duration_minutes=60)

    assert len(result) == 2
    assert calendar.list_calls == 1
    assert calendar.create_calls == gmail.calls == 0


def test_beirut_times_are_aware_local_and_dst_sensitive() -> None:
    summer = TutoringSlot(
        slot_id="summer",
        start_time=datetime(2026, 8, 10, 14, tzinfo=timezone.utc),
        end_time=datetime(2026, 8, 10, 15, tzinfo=timezone.utc),
        timezone="Asia/Beirut",
    )
    winter = TutoringSlot(
        slot_id="winter",
        start_time=datetime(2026, 12, 10, 15, tzinfo=timezone.utc),
        end_time=datetime(2026, 12, 10, 16, tzinfo=timezone.utc),
        timezone="Asia/Beirut",
    )

    assert summer.start_time.isoformat() == "2026-08-10T17:00:00+03:00"
    assert winter.start_time.isoformat() == "2026-12-10T17:00:00+02:00"
    assert format_booking_time_range(summer.model_dump(mode="json")) == (
        "2026-08-10 17:00–18:00 Asia/Beirut"
    )
    assert format_booking_time_range(winter.model_dump(mode="json")) == (
        "2026-12-10 17:00–18:00 Asia/Beirut"
    )


def test_utf8_time_renderer_does_not_emit_mojibake() -> None:
    rendered = format_booking_time_range(slot(1).model_dump(mode="json"))
    assert rendered is not None
    assert "\N{EN DASH}" in rendered
    assert "\N{LATIN CAPITAL LETTER A WITH TILDE}" not in rendered


def test_naive_and_contradictory_slot_datetimes_are_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        TutoringSlot(
            slot_id="naive",
            start_time=datetime(2026, 8, 10, 17),
            end_time=datetime(2026, 8, 10, 18),
            timezone="Asia/Beirut",
        )
    with pytest.raises(ValueError, match="contradicts"):
        TutoringSlot(
            slot_id="wrong-offset",
            start_time=datetime.fromisoformat("2026-08-10T17:00:00+02:00"),
            end_time=datetime.fromisoformat("2026-08-10T18:00:00+02:00"),
            timezone="Asia/Beirut",
        )
    with pytest.raises(ValueError, match="contradicts"):
        TutoringSlot(
            slot_id="wrong-zone",
            start_time=datetime(2026, 8, 10, 17, tzinfo=ZoneInfo("Europe/Paris")),
            end_time=datetime(2026, 8, 10, 18, tzinfo=ZoneInfo("Europe/Paris")),
            timezone="Asia/Beirut",
        )


def test_google_calendar_payload_uses_beirut_rfc3339_offset() -> None:
    repository = InMemoryBookingRepository()
    beirut_slot = TutoringSlot(
        slot_id="beirut",
        start_time=datetime(2026, 8, 10, 14, tzinfo=timezone.utc),
        end_time=datetime(2026, 8, 10, 15, tzinfo=timezone.utc),
        timezone="Asia/Beirut",
    )
    workflow = repository.create_or_get(
        new_booking_workflow(
            student_id="student",
            thread_id="thread",
            tutor_id="tutor",
            tutor_display_name="Tutor Kappa",
            course="Deep Learning",
            topic="CNN pooling",
            objectives=["Explain pooling"],
            slot=beirut_slot,
            confirmation_email="student@example.edu",
        )
    )

    body = GoogleCalendarProvider._body(workflow)

    assert body["start"] == {
        "dateTime": "2026-08-10T17:00:00+03:00",
        "timeZone": "Asia/Beirut",
    }
    assert body["end"] == {
        "dateTime": "2026-08-10T18:00:00+03:00",
        "timeZone": "Asia/Beirut",
    }
    assert body["summary"] == "CoursePilot Tutoring Session — CNN pooling"
    assert "Tutor: Tutor Kappa" in body["description"]
    assert "Duration: 60 minutes" in body["description"]
    assert "workflow" not in body["description"].casefold()
    assert "provider" not in body["description"].casefold()


def test_gmail_confirmation_uses_clean_public_booking_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = InMemoryBookingRepository()
    workflow = repository.create_or_get(
        new_booking_workflow(
            student_id="student",
            thread_id="thread",
            tutor_id="tutor",
            tutor_display_name="Tutor Kappa",
            course="Signals and Systems",
            topic="Z-transform",
            objectives=["Explain the Z-transform"],
            slot=TutoringSlot(
                slot_id="beirut",
                start_time=datetime(2026, 8, 10, 14, tzinfo=timezone.utc),
                end_time=datetime(2026, 8, 10, 14, 45, tzinfo=timezone.utc),
                timezone="Asia/Beirut",
            ),
            confirmation_email="student@example.edu",
        )
    )
    captured: dict[str, Any] = {}

    class Execute:
        def execute(self):
            return {"id": "message"}

    class Messages:
        def send(self, *, userId, body):
            captured["user_id"] = userId
            captured["body"] = body
            return Execute()

    class Users:
        def messages(self):
            return Messages()

    class Service:
        def users(self):
            return Users()

    provider = GoogleGmailProvider(
        credentials=object(),  # type: ignore[arg-type]
        sender="coursepilot@example.edu",
        timeout_seconds=5,
    )
    monkeypatch.setattr(provider, "_service", lambda: Service())

    provider.send_confirmation(workflow)

    raw = base64.urlsafe_b64decode(captured["body"]["raw"])
    message = message_from_bytes(raw)
    content = message.get_payload(decode=True).decode("utf-8")
    assert message["Subject"] == "CoursePilot tutoring session confirmed"
    assert "Tutor: Tutor Kappa" in content
    assert "10 August 2026, 17:00–17:45 Asia/Beirut" in content
    assert "Duration: 45 minutes" in content
    assert "workflow_id" not in content
    assert "provider" not in content.casefold()


def test_booking_and_email_retries_are_idempotent() -> None:
    repository = InMemoryBookingRepository()
    calendar = FakeCalendar()
    gmail = FakeGmail()
    install_runtime(repository, calendar, gmail)
    workflow = confirm(repository, pending_workflow(repository))

    first = create_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )
    second = create_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )
    email_first = send_confirmation(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )
    email_second = send_confirmation(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )

    assert first["status"] == "booked"
    assert second["status"] == "already_booked"
    assert email_first["email_status"] == "sent"
    assert email_second["status"] == "already_sent"
    assert calendar.create_calls == 1
    assert gmail.calls == 1


def test_calendar_failure_prevents_email_and_remains_retryable() -> None:
    repository = InMemoryBookingRepository()
    calendar = FakeCalendar(fail_create=True)
    gmail = FakeGmail()
    install_runtime(repository, calendar, gmail)
    workflow = confirm(repository, pending_workflow(repository))

    with pytest.raises(SchedulingUnavailable, match="Calendar event"):
        create_booking(
            workflow_id=workflow.workflow_id,
            idempotency_key=workflow.idempotency_key,
            confirmed=True,
        )

    failed = repository.get(workflow.workflow_id)
    assert failed is not None and failed.status == "calendar_failed"
    assert gmail.calls == 0
    calendar.fail_create = False
    assert create_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )["status"] == "booked"
    assert calendar.create_calls == 2


def test_gmail_failure_keeps_booking_and_retry_does_not_recreate_calendar() -> None:
    repository = InMemoryBookingRepository()
    calendar = FakeCalendar()
    gmail = FakeGmail(fail=True)
    install_runtime(repository, calendar, gmail)
    workflow = confirm(repository, pending_workflow(repository))
    create_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )

    failed_email = send_confirmation(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )
    assert failed_email == {"status": "booked", "email_status": "pending"}
    assert repository.get(workflow.workflow_id).status == "booked"  # type: ignore[union-attr]
    gmail.fail = False
    retry = send_confirmation(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )
    assert retry["email_status"] == "sent"
    assert calendar.create_calls == 1
    assert gmail.calls == 2


def test_update_and_cancel_require_confirmation_and_are_idempotent() -> None:
    repository = InMemoryBookingRepository()
    calendar = FakeCalendar()
    gmail = FakeGmail()
    install_runtime(repository, calendar, gmail)
    workflow = confirm(repository, pending_workflow(repository))
    create_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )

    with pytest.raises(ValueError, match="confirmed workflow"):
        update_booking(
            workflow_id=workflow.workflow_id,
            idempotency_key=workflow.idempotency_key,
            confirmed=False,
        )
    assert update_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )["status"] == "updated"
    assert cancel_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )["status"] == "cancelled"
    assert cancel_booking(
        workflow_id=workflow.workflow_id,
        idempotency_key=workflow.idempotency_key,
        confirmed=True,
    )["status"] == "already_cancelled"
    assert calendar.update_calls == 1
    assert calendar.cancel_calls == 1


@dataclass
class FakeMCPTool:
    name: str
    callback: Callable[[dict[str, Any]], dict[str, Any]]
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ainvoke(self, arguments: dict[str, Any]):
        self.calls.append(dict(arguments))
        return self.callback(arguments)


def scheduling_tools(
    repository: InMemoryBookingRepository,
) -> dict[str, FakeMCPTool]:
    def create(arguments: dict[str, Any]) -> dict[str, Any]:
        workflow = repository.get(arguments["workflow_id"])
        assert workflow is not None and workflow.status == "confirmed"
        repository.save(
            workflow.model_copy(
                update={
                    "status": "booked",
                    "calendar_event_id": "internal-provider-event",
                    "email_delivery_status": "pending",
                }
            )
        )
        return {"status": "booked", "calendar_status": "created"}

    def email(arguments: dict[str, Any]) -> dict[str, Any]:
        workflow = repository.get(arguments["workflow_id"])
        assert workflow is not None
        repository.save(
            workflow.model_copy(update={"email_delivery_status": "sent"})
        )
        return {"status": "booked", "email_status": "sent"}

    tools = {
        "list_tutoring_slots": FakeMCPTool(
            "list_tutoring_slots",
            lambda _: {
                "status": "available",
                "slots": [slot(1).model_dump(mode="json"), slot(2).model_dump(mode="json")],
            },
        ),
        "create_tutoring_booking": FakeMCPTool("create_tutoring_booking", create),
        "update_tutoring_booking": FakeMCPTool(
            "update_tutoring_booking", lambda _: {"status": "updated"}
        ),
        "cancel_tutoring_booking": FakeMCPTool(
            "cancel_tutoring_booking", lambda _: {"status": "cancelled"}
        ),
        "send_booking_confirmation": FakeMCPTool("send_booking_confirmation", email),
    }
    return tools


def academic_tools() -> tuple[FakeMCPTool, FakeMCPTool]:
    retrieve = FakeMCPTool(
        "retrieve_course_evidence",
        lambda _: {
            "evidence": [
                {
                    "text": "Pooling reduces spatial dimensions.",
                    "document_id": "doc-1",
                    "filename": "lecture.pdf",
                    "citation_unit": "page",
                    "authoritative_unit_number": 4,
                    "page_number": 4,
                    "collection_name": "test",
                    "embedding_model": "test",
                }
            ],
            "routing": {"strategy": "dense"},
        },
    )
    details = FakeMCPTool(
        "get_document_details",
        lambda _: {"status": "not_found", "document": None},
    )
    return retrieve, details


class MixedRouter:
    async def __call__(self, state: dict[str, Any]):
        question = str(state.get("question") or "")
        if "review" in question.casefold():
            if not state.get("evidence"):
                return {"route": "retrieval_specialist", "completion_mode": "grounded_answer"}
            if not state.get("answer"):
                return {"route": "answer_specialist", "completion_mode": "grounded_answer"}
            return {"route": "FINISH", "completion_mode": "grounded_answer"}
        if state.get("completion_mode") == "scheduling" and state.get("answer"):
            return {"route": "FINISH", "completion_mode": "scheduling"}
        return {"route": "scheduling_specialist", "completion_mode": "scheduling"}


class ConceptDetourRouter:
    async def __call__(self, state: dict[str, Any]):
        question = str(state.get("question") or "")
        if "explain" in question.casefold():
            if state.get("completion_mode") == "concept_explanation" and state.get(
                "answer"
            ):
                return {
                    "route": "FINISH",
                    "completion_mode": "concept_explanation",
                }
            return {
                "route": "concept_explainer_specialist",
                "completion_mode": "concept_explanation",
                "intent": "concept_explanation",
                "course": "Signals and Systems",
                "topic": "Z-transform time-shift property",
                "exercise_count": None,
                "difficulty": None,
                "duration_minutes": None,
                "artifact_reference": "none",
                "needs_clarification": False,
            }
        if state.get("completion_mode") == "scheduling" and state.get("answer"):
            return {"route": "FINISH", "completion_mode": "scheduling"}
        return {"route": "scheduling_specialist", "completion_mode": "scheduling"}


@dataclass
class StateAwareSchedulingRouter:
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def __call__(self, state: dict[str, Any]):
        self.calls.append(dict(state))
        if str(state.get("answer") or "").strip():
            return {"route": "FINISH", "completion_mode": state.get("completion_mode") or "scheduling"}
        question = str(state.get("question") or "").casefold()
        if "available" in question:
            intent = "list_slots"
        elif "slot" in question and "same slot" not in question:
            intent = "select_slot"
        elif "changed my mind" in question or "same slot" in question:
            intent = "reopen_cancelled"
        else:
            intent = "clarify"
        return {
            "route": "scheduling_specialist",
            "completion_mode": "scheduling",
            "scheduling_intent": intent,
        }


def tutor_context() -> dict[str, Any]:
    return {
        "tutor_request": {
            "student_session_id": "student-one",
            "course": "Deep Learning",
            "topic": "pooling",
            "grounded_learning_objectives": ["Explain pooling"],
            "duration_minutes": 60,
            "timezone": "UTC",
        },
        "tutor_options": [
            {
                "tutor_id": "synthetic-tutor-1",
                "tutor_display_name": "Tutor One (Synthetic)",
            }
        ],
    }


async def cancelled_proposal_scenario(
    graph: Any,
    *,
    config: dict[str, Any],
    recovery_phrase: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    await invoke_coursepilot_agent(
        graph,
        {"question": "Show available time slots", **tutor_context()},
        config=config,
    )
    proposed = await invoke_coursepilot_agent(
        graph,
        {"question": "Select slot 1 for student@example.edu"},
        config=config,
    )
    cancelled = await invoke_coursepilot_agent(
        graph,
        Command(resume={"approved": False}),
        config=config,
    )
    reopened = await invoke_coursepilot_agent(
        graph,
        {"question": recovery_phrase},
        config=config,
    )
    return proposed, cancelled, reopened


def test_graph_requires_native_confirmation_and_rejection_has_zero_side_effects() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-rejected"}}

    async def scenario():
        availability = await invoke_coursepilot_agent(
            graph,
            {"question": "Show available time slots", **tutor_context()},
            config=config,
        )
        proposed = await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )
        rejected = await invoke_coursepilot_agent(
            graph,
            Command(resume={"approved": False}),
            config=config,
        )
        return availability, proposed, rejected, await graph.aget_state(config)

    availability, proposed, rejected, snapshot = run(scenario())
    assert len(availability["available_slots"]) == 2
    assert len(proposed["__interrupt__"]) == 1
    assert proposed["__interrupt__"][0].value["confirmation_email"] == "student@example.edu"
    public = _chat_response_from_result(
        thread_id="booking-rejected",
        result=proposed,
    ).model_dump(mode="json", exclude_none=True)
    parsed_public = parse_chat_response(public)
    assert parsed_public["approval_required"] is True
    assert booking_approval_pending(parsed_public)
    assert rejected["booking_approval_status"] == "rejected"
    assert rejected["booking_workflow"]["status"] == "cancelled"
    assert snapshot.next == ()
    assert tools["create_tutoring_booking"].calls == []
    assert tools["send_booking_confirmation"].calls == []


def test_slot_only_then_email_only_creates_one_validated_proposal() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-two-turn"}}

    async def scenario():
        await invoke_coursepilot_agent(
            graph,
            {"question": "Show available time slots", **tutor_context()},
            config=config,
        )
        selected = await invoke_coursepilot_agent(
            graph,
            {"question": "Slot 1 seems good."},
            config=config,
        )
        before_email = await graph.aget_state(config)
        proposed = await invoke_coursepilot_agent(
            graph,
            {"question": "student@example.edu"},
            config=config,
        )
        return selected, before_email, proposed

    selected, before_email, proposed = run(scenario())
    assert selected["answer"] == (
        "What email address should receive the confirmation?"
    )
    assert before_email.values["booking_draft"]["slot_number"] == 1
    assert before_email.values.get("booking_workflow") is None
    assert len(proposed["__interrupt__"]) == 1
    assert proposed["__interrupt__"][0].value["confirmation_email"] == (
        "student@example.edu"
    )
    assert proposed.get("booking_draft") is None
    assert tools["create_tutoring_booking"].calls == []
    assert tools["send_booking_confirmation"].calls == []


def test_interrupted_booking_proposal_is_checkpointed_once_for_restoration() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "proposal-history"}}

    async def scenario():
        await invoke_coursepilot_agent(
            graph,
            {"question": "Show available time slots", **tutor_context()},
            config=config,
        )
        await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )
        first = await graph.aget_state(config)
        second = await graph.aget_state(config)
        return first, second

    first, second = run(scenario())
    for snapshot in (first, second):
        proposals = [
            str(message.content)
            for message in snapshot.values.get("messages", [])
            if str(getattr(message, "content", "")).startswith(
                "**Booking proposal**"
            )
        ]
        assert len(proposals) == 1


@pytest.mark.parametrize(
    "recovery_phrase",
    [
        "I changed my mind, book it.",
        "Use that same slot after all.",
    ],
)
def test_cancelled_proposal_can_create_a_fresh_same_thread_proposal(
    recovery_phrase: str,
) -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    router = StateAwareSchedulingRouter()
    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-reopen"}}

    proposed, cancelled, reopened = run(
        cancelled_proposal_scenario(
            graph,
            config=config,
            recovery_phrase=recovery_phrase,
        )
    )

    assert cancelled["scheduling_state"] == "cancelled"
    assert len(reopened["__interrupt__"]) == 1
    assert reopened["scheduling_state"] == "approval_pending"
    assert reopened["booking_workflow"]["workflow_id"] != (
        proposed["booking_workflow"]["workflow_id"]
    )
    assert reopened["booking_workflow"]["start_time"] == (
        proposed["booking_workflow"]["start_time"]
    )
    assert tools["create_tutoring_booking"].calls == []
    assert tools["send_booking_confirmation"].calls == []


def test_fresh_reopened_proposal_confirm_calls_each_provider_once() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        supervisor_router=StateAwareSchedulingRouter(),
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-reopen-confirm"}}

    async def scenario():
        _, _, reopened = await cancelled_proposal_scenario(
            graph,
            config=config,
            recovery_phrase="I changed my mind, book it.",
        )
        confirmed = await invoke_coursepilot_agent(
            graph,
            Command(resume={"approved": True}),
            config=config,
        )
        return reopened, confirmed

    reopened, confirmed = run(scenario())
    assert len(reopened["__interrupt__"]) == 1
    assert confirmed["scheduling_state"] == "booked"
    assert len(tools["create_tutoring_booking"].calls) == 1
    assert len(tools["send_booking_confirmation"].calls) == 1


def test_fresh_reopened_proposal_cancel_has_zero_provider_calls() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        supervisor_router=StateAwareSchedulingRouter(),
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-reopen-cancel"}}

    async def scenario():
        await cancelled_proposal_scenario(
            graph,
            config=config,
            recovery_phrase="Use that same slot after all.",
        )
        return await invoke_coursepilot_agent(
            graph,
            Command(resume={"approved": False}),
            config=config,
        )

    cancelled = run(scenario())
    assert cancelled["scheduling_state"] == "cancelled"
    assert tools["create_tutoring_booking"].calls == []
    assert tools["send_booking_confirmation"].calls == []


def test_reopen_without_previous_proposal_asks_for_context() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        supervisor_router=StateAwareSchedulingRouter(),
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "I changed my mind, book it.",
                "scheduling_state": "cancelled",
            },
            config={"configurable": {"thread_id": "missing-proposal"}},
        )
    )

    assert result["status"] == "scheduling_clarification_required"
    assert "choose a tutor and slot" in result["answer"].casefold()
    assert result.get("__interrupt__") is None


def test_different_thread_cannot_reopen_previous_proposal() -> None:
    repository = InMemoryBookingRepository()
    workflow = pending_workflow(repository, thread_id="owner-thread")
    cancelled = repository.save(
        workflow.model_copy(update={"status": "cancelled"})
    )
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        supervisor_router=StateAwareSchedulingRouter(),
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "I changed my mind, book it.",
                "scheduling_state": "cancelled",
                "booking_workflow": {
                    **cancelled.model_dump(mode="json"),
                },
            },
            config={"configurable": {"thread_id": "other-thread"}},
        )
    )

    assert result["status"] == "scheduling_clarification_required"
    assert result.get("__interrupt__") is None
    assert tools["create_tutoring_booking"].calls == []


def test_safe_supervisor_scheduling_context_excludes_private_fields() -> None:
    context = safe_scheduling_context(
        {
            "scheduling_state": "cancelled",
            "tutor_request": {
                "course": "Signals and Systems",
                "topic": "Z-transform",
            },
            "booking_workflow": {
                "status": "cancelled",
                "course": "Signals and Systems",
                "topic": "Z-transform",
                "confirmation_email": "private@example.edu",
                "workflow_id": "private-workflow",
                "calendar_event_id": "private-provider-event",
            },
        }
    )

    assert context == {
        "current_state": "cancelled",
        "has_previous_proposal": True,
        "has_confirmed_booking": False,
        "course": "Signals and Systems",
        "topic": "Z-transform",
    }
    assert "private" not in repr(context)


@pytest.mark.parametrize(
    "question",
    [
        "What should I review before this session?",
        "What does the course book say about pooling?",
    ],
)
def test_academic_intent_during_scheduling_reaches_rag(
    question: str,
) -> None:
    retrieve, details = academic_tools()

    class AcademicRouter:
        async def __call__(self, state: dict[str, Any]):
            if not state.get("evidence"):
                return {
                    "route": "retrieval_specialist",
                    "completion_mode": "grounded_answer",
                    "scheduling_intent": "academic",
                }
            if not str(state.get("answer") or "").strip():
                return {
                    "route": "answer_specialist",
                    "completion_mode": "grounded_answer",
                    "scheduling_intent": "academic",
                }
            return {
                "route": "FINISH",
                "completion_mode": "grounded_answer",
                "scheduling_intent": "academic",
            }

    async def answer(_: dict[str, Any]):
        return {
            "answer": "Pooling reduces spatial dimensions [S1].",
            "citations": [
                {
                    "source_id": "S1",
                    "document_id": "doc-1",
                    "filename": "lecture.pdf",
                    "citation_unit": "page",
                    "unit_number": 4,
                    "page_number": 4,
                }
            ],
            "answerable": True,
        }

    graph = build_coursepilot_agent_graph(
        supervisor_router=AcademicRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        answer_generator=answer,
    )
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": question,
                "scheduling_state": "cancelled",
                "tutor_request": {
                    "course": "Deep Learning",
                    "topic": "pooling",
                },
            },
            config={"configurable": {"thread_id": "academic-book"}},
        )
    )

    assert result["answer"] == "Pooling reduces spatial dimensions [S1]."
    assert len(retrieve.calls) == 1
    assert "scheduling_specialist" not in result["route_history"]


@pytest.mark.parametrize(
    ("intent", "expected_error"),
    [
        ("clarify", None),
        ("untrusted_side_effect", "invalid_supervisor_scheduling_intent"),
    ],
)
def test_ambiguous_or_invalid_scheduling_intent_clarifies_safely(
    intent: str,
    expected_error: str | None,
) -> None:
    class Router:
        async def __call__(self, state: dict[str, Any]):
            if str(state.get("answer") or "").strip():
                return {"route": "FINISH", "completion_mode": "scheduling"}
            return {
                "route": "scheduling_specialist",
                "completion_mode": "scheduling",
                "scheduling_intent": intent,
            }

    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        supervisor_router=Router(),
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Maybe do something with that session.",
                **tutor_context(),
            },
            config={"configurable": {"thread_id": f"clarify-{intent}"}},
        )
    )

    assert result["status"] == "scheduling_clarification_required"
    assert "not sure which scheduling step" in result["answer"].casefold()
    if expected_error:
        assert expected_error in result["errors"]
    assert tools["create_tutoring_booking"].calls == []
    assert tools["send_booking_confirmation"].calls == []


def test_booking_interrupt_summary_uses_beirut_local_time() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    beirut_slot = TutoringSlot(
        slot_id="beirut",
        start_time=datetime(2026, 8, 10, 14, tzinfo=timezone.utc),
        end_time=datetime(2026, 8, 10, 15, tzinfo=timezone.utc),
        timezone="Asia/Beirut",
    )
    tools["list_tutoring_slots"] = FakeMCPTool(
        "list_tutoring_slots",
        lambda _: {
            "status": "available",
            "slots": [beirut_slot.model_dump(mode="json")],
        },
    )
    graph = build_coursepilot_agent_graph(
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "beirut-booking"}}
    context = tutor_context()
    context["tutor_request"]["timezone"] = "Asia/Beirut"

    async def scenario():
        await invoke_coursepilot_agent(
            graph, {"question": "Show availability", **context}, config=config
        )
        return await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )

    proposed = run(scenario())
    summary = proposed["__interrupt__"][0].value
    assert summary["start_time"] == "2026-08-10T17:00:00+03:00"
    assert summary["end_time"] == "2026-08-10T18:00:00+03:00"
    assert summary["timezone"] == "Asia/Beirut"


def test_confirmed_graph_flow_calls_calendar_then_email_once_and_keeps_threads_isolated() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )

    async def scenario():
        first = {"configurable": {"thread_id": "booking-first"}}
        second = {"configurable": {"thread_id": "booking-second"}}
        await invoke_coursepilot_agent(
            graph, {"question": "Show availability", **tutor_context()}, config=first
        )
        proposed = await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 2 for student@example.edu"},
            config=first,
        )
        resumed = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": True}), config=first
        )
        duplicate = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": True}), config=first
        )
        wrong_thread = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": True}), config=second
        )
        return proposed, resumed, duplicate, wrong_thread

    proposed, resumed, duplicate, wrong_thread = run(scenario())
    assert len(proposed["__interrupt__"]) == 1
    assert resumed["booking_result"] == {
        "status": "booked",
        "calendar_status": "created",
        "email_status": "sent",
    }
    assert len(tools["create_tutoring_booking"].calls) == 1
    assert len(tools["send_booking_confirmation"].calls) == 1
    assert duplicate["human_approval_error_code"] == "human_approval_thread_not_found"
    assert wrong_thread["human_approval_error_code"] == "human_approval_thread_not_found"
    assert any(
        item.get("name") == "create_tutoring_booking" and item.get("status") == "completed"
        for item in resumed["activity"]
    )


def test_academic_question_during_pending_booking_preserves_workflow() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    retrieve, details = academic_tools()

    async def answer(_: dict[str, Any]):
        return {
            "answer": "Review pooling before the session [S1].",
            "citations": [
                {
                    "source_id": "S1",
                    "document_id": "doc-1",
                    "filename": "lecture.pdf",
                    "citation_unit": "page",
                    "unit_number": 4,
                    "page_number": 4,
                }
            ],
            "answerable": True,
        }

    graph = build_coursepilot_agent_graph(
        supervisor_router=MixedRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        answer_generator=answer,
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-academic"}}

    async def scenario():
        await invoke_coursepilot_agent(
            graph, {"question": "Show availability", **tutor_context()}, config=config
        )
        proposed = await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )
        academic = await invoke_coursepilot_agent(
            graph,
            {"question": "What material should I review before this session?"},
            config=config,
        )
        snapshot = await graph.aget_state(config)
        resumed = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": True}), config=config
        )
        return proposed, academic, snapshot, resumed

    proposed, academic, snapshot, resumed = run(scenario())
    assert len(proposed["__interrupt__"]) == 1
    assert academic["answer"] == "Review pooling before the session [S1]."
    assert academic["booking_workflow"]["workflow_id"] == proposed["booking_workflow"]["workflow_id"]
    assert snapshot.values["booking_approval_required"] is True
    assert snapshot.next == ("booking_approval",)
    assert resumed["booking_result"]["status"] == "booked"


def test_thanks_during_pending_booking_is_friendly_and_preserves_interrupt() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    graph = build_coursepilot_agent_graph(
        supervisor_router=MixedRouter(),
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-friendly-thanks"}}

    async def scenario():
        await invoke_coursepilot_agent(
            graph,
            {"question": "Show availability", **tutor_context()},
            config=config,
        )
        proposed = await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )
        thanked = await invoke_coursepilot_agent(
            graph,
            {"question": "Thanks for your help"},
            config=config,
        )
        snapshot = await graph.aget_state(config)
        return proposed, thanked, snapshot

    proposed, thanked, snapshot = run(scenario())
    assert len(proposed["__interrupt__"]) == 1
    assert len(thanked["__interrupt__"]) == 1
    assert thanked["completion_mode"] == "friendly_conversation"
    assert any(
        item.get("name") == "friendly_conversation"
        for item in thanked["activity"]
    )
    assert snapshot.values["booking_approval_required"] is True
    assert snapshot.next == ("booking_approval",)
    assert tools["create_tutoring_booking"].calls == []
    assert tools["send_booking_confirmation"].calls == []


def test_multimodal_academic_detour_preserves_pending_booking_without_side_effects() -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    retrieve, details = academic_tools()

    class VisualDetourRouter:
        async def __call__(self, state: dict[str, Any]):
            question = str(state.get("question") or "")
            if "visual" in question.casefold():
                route = (
                    "answer_specialist"
                    if state.get("evidence")
                    else "retrieval_specialist"
                )
                if state.get("answer"):
                    route = "FINISH"
                return {
                    "route": route,
                    "completion_mode": "grounded_answer",
                    "intent": "academic_answer",
                    "course": "Deep Learning",
                    "topic": "pooling",
                    "artifact_reference": "none",
                    "needs_clarification": False,
                }
            if state.get("completion_mode") == "scheduling" and state.get("answer"):
                return {"route": "FINISH", "completion_mode": "scheduling"}
            return {"route": "scheduling_specialist", "completion_mode": "scheduling"}

    async def visual_answer(
        state: dict[str, Any], prepared: PreparedVisualEvidence
    ) -> dict[str, Any]:
        assert len(prepared.units) == 1
        item = state["evidence"][0]
        return {
            "answer": "The retrieved pooling figure is grounded [S1].",
            "citations": [
                {
                    "source_id": "S1",
                    "document_id": item["document_id"],
                    "filename": item["filename"],
                    "citation_unit": item["citation_unit"],
                    "unit_number": item["authoritative_unit_number"],
                    "page_number": item["page_number"],
                    "collection_name": item["collection_name"],
                    "embedding_model": item["embedding_model"],
                }
            ],
            "answerable": True,
        }

    graph = build_coursepilot_agent_graph(
        supervisor_router=VisualDetourRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        visual_evidence_preparer=lambda _: PreparedVisualEvidence(
            (RenderedEvidenceUnit(b"png", "S1", "page", 4),)
        ),
        multimodal_answer_generator=visual_answer,
        enable_multimodal_academic=True,
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "booking-visual"}}

    async def scenario():
        await invoke_coursepilot_agent(
            graph, {"question": "Show availability", **tutor_context()}, config=config
        )
        proposed = await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )
        before = {name: len(tool.calls) for name, tool in tools.items()}
        detour = await invoke_coursepilot_agent(
            graph,
            {
                "question": "Use visual evidence to inspect the pooling figure.",
                "course": "Deep Learning",
            },
            config=config,
        )
        after = {name: len(tool.calls) for name, tool in tools.items()}
        snapshot = await graph.aget_state(config)
        confirmed = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": True}), config=config
        )
        return proposed, detour, before, after, snapshot, confirmed

    proposed, detour, before, after, snapshot, confirmed = run(scenario())
    assert len(proposed["__interrupt__"]) == 1
    assert detour["evidence_mode"] == "hybrid"
    assert detour["visual_units_used"] == 1
    assert detour["answer"] == "The retrieved pooling figure is grounded [S1]."
    assert before == after
    assert snapshot.next == ("booking_approval",)
    assert snapshot.values["booking_workflow"]["workflow_id"] == (
        proposed["booking_workflow"]["workflow_id"]
    )
    assert confirmed["booking_result"]["status"] == "booked"
    assert len(tools["create_tutoring_booking"].calls) == 1
    assert len(tools["send_booking_confirmation"].calls) == 1


def test_pending_booking_concept_detour_repairs_schema_and_can_confirm() -> None:
    repository = InMemoryBookingRepository()
    provider_tools = scheduling_tools(repository)
    retrieve = FakeMCPTool(
        "retrieve_course_evidence",
        lambda arguments: {
            "evidence": [
                {
                    "text": (
                        "A time shift in a sequence corresponds to multiplication "
                        "by a power of z in its Z-transform."
                    ),
                    "course": "Signals and Systems",
                    "document_id": "signals-time-shift",
                    "filename": "Z Transform Lecture.pdf",
                    "citation_unit": "page",
                    "authoritative_unit_number": 12,
                    "page_number": 12,
                    "collection_name": "test",
                    "embedding_model": "test",
                }
            ],
            "routing": {"strategy": "dense"},
        },
    )
    details = FakeMCPTool(
        "get_document_details",
        lambda _: {"status": "not_found", "document": None},
    )
    generation_requests: list[ConceptExplanationGenerationRequest] = []

    def generator(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        generation_requests.append(request)
        key_points = [
            {
                "point": "A delay changes the Z-domain expression by a power of z.",
                "source_ids": ["S1"],
            },
            {
                "point": "The exponent direction follows the lecture convention.",
                "source_ids": ["S1"],
            },
        ]
        if len(generation_requests) == 1:
            key_points = key_points[:1]
        return {
            "title": "Z-transform time-shift property",
            "intuition": {
                "text": "A time shift changes how the same sequence is represented in the Z domain.",
                "source_ids": ["S1"],
            },
            "definition": {
                "text": "The property relates a sequence shift to a z-domain factor.",
                "source_ids": ["S1"],
            },
            "equation_walkthrough": None,
            "key_points": key_points,
            "example": {
                "text": "The cited lecture demonstrates the shift relationship.",
                "source_ids": ["S1"],
            },
            "summary": {
                "text": "Track the shift sign and the corresponding z exponent.",
                "source_ids": ["S1"],
            },
            "quick_check": {
                "question": {
                    "text": "What changes in the Z domain when the sequence shifts?",
                    "source_ids": ["S1"],
                },
                "self_check_answer": {
                    "text": "The Z-domain expression gains the corresponding power-of-z factor.",
                    "source_ids": ["S1"],
                },
            },
            "limitations": [],
        }

    tutor_calls: list[str] = []

    def tutor_factory():
        tutor_calls.append("called")
        raise AssertionError("TutorConnect must not run during the detour")

    graph = build_coursepilot_agent_graph(
        supervisor_router=ConceptDetourRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        concept_explanation_generator=generator,
        scheduling_mcp_tool_loader=lambda: tuple(provider_tools.values()),
        tutor_connect_client_factory=tutor_factory,
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "concept-detour"}}

    async def scenario():
        await invoke_coursepilot_agent(
            graph,
            {"question": "Show available time slots", **tutor_context()},
            config=config,
        )
        proposed = await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )
        detour = await invoke_coursepilot_agent(
            graph,
            {
                "question": (
                    "Before I confirm, explain the Z-transform time-shift "
                    "property more simply using Signals and Systems."
                )
            },
            config=config,
        )
        snapshot = await graph.aget_state(config)
        side_effect_counts_before_confirm = (
            len(provider_tools["create_tutoring_booking"].calls),
            len(provider_tools["send_booking_confirmation"].calls),
        )
        confirmed = await invoke_coursepilot_agent(
            graph,
            Command(resume={"approved": True}),
            config=config,
        )
        return (
            proposed,
            detour,
            snapshot,
            side_effect_counts_before_confirm,
            confirmed,
        )

    proposed, detour, snapshot, before_confirm, confirmed = run(scenario())

    assert len(proposed["__interrupt__"]) == 1
    assert len(detour["__interrupt__"]) == 1
    assert detour["status"] == "concept_explanation_created"
    assert detour["concept_explanation_created_this_turn"] is True
    assert detour["concept_explanation"]["course"] == "Signals and Systems"
    assert detour["concept_explanation"]["topic"] == (
        "Z-transform time-shift property"
    )
    assert detour["concept_explanation"]["citations"][0]["course"] == (
        "Signals and Systems"
    )
    assert retrieve.calls[0]["course"] == "Signals and Systems"
    assert "Z-transform time-shift property" in retrieve.calls[0]["question"]
    assert len(generation_requests) == 2
    assert generation_requests[1].labelled_evidence is (
        generation_requests[0].labelled_evidence
    )
    assert any(item.get("type") == "repair" for item in detour["activity"])
    assert snapshot.next == ("booking_approval",)
    assert snapshot.values["booking_workflow"]["workflow_id"] == (
        proposed["booking_workflow"]["workflow_id"]
    )
    assert before_confirm == (0, 0)
    assert tutor_calls == []
    assert confirmed["booking_result"]["status"] == "booked"
    assert len(provider_tools["create_tutoring_booking"].calls) == 1
    assert len(provider_tools["send_booking_confirmation"].calls) == 1


@pytest.mark.parametrize(
    ("question", "operation", "tool_name"),
    [
        ("Update my tutoring booking", "update", "update_tutoring_booking"),
        ("Cancel my tutoring booking", "cancel", "cancel_tutoring_booking"),
    ],
)
def test_update_and_cancel_use_native_confirmation(
    question: str,
    operation: str,
    tool_name: str,
) -> None:
    repository = InMemoryBookingRepository()
    tools = scheduling_tools(repository)
    workflow = confirm(repository, pending_workflow(repository))
    repository.save(
        workflow.model_copy(
            update={
                "status": "booked",
                "calendar_event_id": "provider-event",
                "email_delivery_status": "sent",
            }
        )
    )
    graph = build_coursepilot_agent_graph(
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )

    async def scenario():
        config = {"configurable": {"thread_id": f"booking-{operation}"}}
        proposed = await invoke_coursepilot_agent(
            graph,
            {
                "question": question,
                "booking_workflow": {
                    "workflow_id": workflow.workflow_id,
                    "tutor_display_name": workflow.tutor_display_name,
                    "course": workflow.course,
                    "topic": workflow.topic,
                    "start_time": workflow.start_time.isoformat(),
                    "end_time": workflow.end_time.isoformat(),
                    "timezone": workflow.timezone,
                    "confirmation_email": workflow.confirmation_email,
                    "status": "booked",
                    "email_delivery_status": "sent",
                },
            },
            config=config,
        )
        if operation == "update":
            assert proposed["status"] == "answered"
            assert len(proposed["available_slots"]) == 2
            proposed = await invoke_coursepilot_agent(
                graph,
                {"question": "Slot 2 seems good."},
                config=config,
            )
        rejected = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": False}), config=config
        )
        return proposed, rejected

    proposed, rejected = run(scenario())
    assert len(proposed["__interrupt__"]) == 1
    assert proposed["booking_operation"] == operation
    assert rejected["booking_approval_status"] == "rejected"
    assert repository.get(workflow.workflow_id).status == "booked"  # type: ignore[union-attr]
    assert tools[tool_name].calls == []


def test_calendar_tool_failure_is_recorded_and_email_is_not_called() -> None:
    repository = InMemoryBookingRepository()
    calendar = FakeCalendar(fail_create=True)
    gmail = FakeGmail()
    install_runtime(repository, calendar, gmail)
    tools = scheduling_tools(repository)
    tools["create_tutoring_booking"] = FakeMCPTool(
        "create_tutoring_booking",
        lambda arguments: create_booking(
            workflow_id=arguments["workflow_id"],
            idempotency_key=arguments["idempotency_key"],
            confirmed=arguments["confirmed"],
        ),
    )
    graph = build_coursepilot_agent_graph(
        scheduling_mcp_tool_loader=lambda: tuple(tools.values()),
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "calendar-failure"}}

    async def scenario():
        await invoke_coursepilot_agent(
            graph, {"question": "Show availability", **tutor_context()}, config=config
        )
        await invoke_coursepilot_agent(
            graph,
            {"question": "Select slot 1 for student@example.edu"},
            config=config,
        )
        failed = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": True}), config=config
        )
        side_effects_after_failure = (
            len(tools["send_booking_confirmation"].calls),
            gmail.calls,
        )
        calendar.fail_create = False
        retry_proposed = await invoke_coursepilot_agent(
            graph, {"question": "Retry my tutoring Calendar booking"}, config=config
        )
        retried = await invoke_coursepilot_agent(
            graph, Command(resume={"approved": True}), config=config
        )
        return failed, retry_proposed, retried, side_effects_after_failure

    result, retry_proposed, retried, side_effects_after_failure = run(scenario())
    assert result["status"] == "scheduling_error"
    assert any(
        event.get("name") == "create_tutoring_booking"
        and event.get("status") == "failed"
        for event in result["activity"]
    )
    assert side_effects_after_failure == (0, 0)
    assert len(retry_proposed.get("__interrupt__", [])) == 1, {
        key: retry_proposed.get(key)
        for key in (
            "question",
            "status",
            "answer",
            "route_history",
            "booking_workflow",
            "booking_approval_required",
        )
    }
    assert retried["booking_result"]["status"] == "booked"
    assert calendar.create_calls == 2
    assert len(tools["send_booking_confirmation"].calls) == 1


class SafeGraph:
    checkpointer = None

    async def ainvoke(self, state, *, config=None):
        return {
            "answer": "Review this booking.",
            "status": "answered",
            "citations": [],
            "available_slots": [
                {
                    **slot(1).model_dump(mode="json"),
                    "provider_secret": "must-not-leak",
                }
            ],
            "booking_workflow": {
                "workflow_id": "private-workflow-id",
                "calendar_event_id": "private-event-id",
                "tutor_display_name": "Tutor One (Synthetic)",
                "course": "Deep Learning",
                "topic": "pooling",
                "start_time": slot(1).start_time.isoformat(),
                "end_time": slot(1).end_time.isoformat(),
                "timezone": "UTC",
                "confirmation_email": "student@example.edu",
                "status": "booked",
                "email_delivery_status": "sent",
            },
            "booking_result": {
                "status": "booked",
                "email_status": "sent",
                "calendar_event_id": "must-not-leak",
            },
            "activity": [
                {
                    "type": "tool",
                    "name": "create_tutoring_booking",
                    "status": "completed",
                    "arguments": {"idempotency_key": "must-not-leak"},
                }
            ],
        }


class FakeResumeGraph:
    checkpointer = object()

    def __init__(self) -> None:
        self.pending = True
        self.calls: list[tuple[Any, Any]] = []

    async def aget_state(self, config):
        return SimpleNamespace(
            next=("booking_approval",) if self.pending else (),
            values={"booking_approval_required": self.pending},
        )

    async def ainvoke(self, state, *, config=None):
        self.calls.append((state, config))
        if isinstance(state, Command):
            approved = state.resume.get("approved")
            self.pending = False
            return {
                "answer": "Booking confirmed." if approved else "Booking cancelled.",
                "status": "answered" if approved else "booking_cancelled",
                "citations": [],
                "activity": [
                    {
                        "type": "approval",
                        "name": "booking_confirmation",
                        "status": "approved" if approved else "rejected",
                    }
                ],
            }
        return {
            "answer": "Ordinary chat handled.",
            "status": "answered",
            "citations": [],
            "activity": [],
        }


@pytest.mark.parametrize(
    ("decision", "approved", "answer"),
    [
        ("confirm", True, "Booking confirmed."),
        ("cancel", False, "Booking cancelled."),
    ],
)
def test_dedicated_resume_endpoint_uses_same_thread_without_human_message(
    decision: str,
    approved: bool,
    answer: str,
) -> None:
    graph = FakeResumeGraph()
    api = create_chat_app(graph=graph)
    with TestClient(api) as client:
        response = client.post(
            "/chat/booking-resume",
            json={"thread_id": "booking-thread", "decision": decision},
        )

    assert response.status_code == 200
    assert response.json()["answer"] == answer
    command, config = graph.calls[0]
    assert isinstance(command, Command)
    assert command.resume == {"approved": approved}
    assert config == {"configurable": {"thread_id": "booking-thread"}}
    assert not hasattr(command, "message")
    assert graph.pending is False


def test_duplicate_confirm_is_idempotently_rejected_before_graph_execution() -> None:
    graph = FakeResumeGraph()
    api = create_chat_app(graph=graph)
    payload = {"thread_id": "booking-thread", "decision": "confirm"}
    with TestClient(api) as client:
        first = client.post("/chat/booking-resume", json=payload)
        second = client.post("/chat/booking-resume", json=payload)

    assert first.status_code == 200
    assert second.status_code == 409
    assert len(graph.calls) == 1


def test_ordinary_chat_cannot_supply_or_infer_a_booking_resume() -> None:
    graph = FakeResumeGraph()
    api = create_chat_app(graph=graph)
    with TestClient(api) as client:
        malformed = client.post(
            "/chat",
            json={
                "message": "Cancel this booking",
                "thread_id": "booking-thread",
                "decision": "cancel",
            },
        )
        ordinary = client.post(
            "/chat",
            json={
                "message": "Cancel this booking",
                "thread_id": "booking-thread",
            },
        )

    assert malformed.status_code == 422
    assert ordinary.status_code == 200
    assert len(graph.calls) == 1
    assert isinstance(graph.calls[0][0], dict)
    assert graph.pending is True


def test_streamlit_resume_client_uses_strict_dedicated_contract() -> None:
    captured: dict[str, Any] = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = request.read().decode("utf-8")
        return __import__("httpx").Response(
            200,
            json={
                "thread_id": "booking-thread",
                "answer": "Booking cancelled.",
                "citations": [],
                "activity": [],
                "status": "booking_cancelled",
            },
        )

    import httpx

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = resume_booking_approval(
            client,
            api_url="http://127.0.0.1:8000",
            thread_id="booking-thread",
            decision="cancel",
        )

    assert captured["path"] == "/chat/booking-resume"
    assert captured["body"] == '{"thread_id":"booking-thread","decision":"cancel"}'
    assert result["status"] == "booking_cancelled"
    assert build_booking_resume_payload(
        thread_id="booking-thread", decision="confirm"
    ) == {"thread_id": "booking-thread", "decision": "confirm"}


def test_fastapi_and_streamlit_expose_only_safe_booking_fields() -> None:
    api = create_chat_app(graph=SafeGraph())
    with TestClient(api) as client:
        response = client.post("/chat", json={"message": "booking status"})
    assert response.status_code == 200
    raw = response.json()
    assert "workflow_id" not in repr(raw)
    assert "event_id" not in repr(raw)
    assert "must-not-leak" not in repr(raw)
    parsed = parse_chat_response(raw)
    assert parsed["booking_workflow"]["status"] == "booked"
    assert parsed["available_slots"] == []
    assert format_activity_event(parsed["activity"][0]).endswith("completed")


def test_api_response_delta_does_not_replay_historical_scheduling_blocks() -> None:
    result = SafeGraph()
    projected = _chat_response_from_result(
        thread_id="booking-thread",
        result=run(result.ainvoke({}))
        | {
            "answer": "Your next academic question is ready.",
            "activity": [
                {"type": "agent", "name": "output_guard"}
            ],
        },
    ).model_dump(mode="json")

    assert projected["tutor_options"] is None
    assert projected["available_slots"] is None
    assert projected["booking_workflow"] is None
    assert projected["booking_result"] is None


def test_streamlit_uses_chat_only_scheduling_controls() -> None:
    source = Path("streamlit_app.py").read_text(encoding="utf-8")
    assert 'button(\n        "Confirm booking"' not in source
    assert 'button(\n        "Cancel booking"' not in source
    assert '"Type confirm or cancel"' in source
    assert '"Choose a tutoring slot"' not in source
    assert '"Confirmation email"' not in source
    assert '"Propose selected slot"' not in source
    assert 'button("Change booking"' not in source
    assert 'button("Retry Calendar booking"' not in source
    assert 'button("Resend confirmation email"' not in source
    assert '"Cancel booked session"' not in source
    assert "booking_confirmation" not in source
    assert classify_booking_approval_text("confirm") == "confirm"
    assert classify_booking_approval_text("cancel") == "cancel"
    assert classify_booking_approval_text("confirm something else") == "ambiguous"
    assert booking_approval_pending(
        {"status": "approval_required", "approval_required": True}
    )
    assert not booking_approval_pending(
        {"status": "answered", "approval_required": True}
    )


def test_workflows_are_isolated_by_thread_and_student() -> None:
    repository = InMemoryBookingRepository()
    first = pending_workflow(repository, thread_id="thread-one", student_id="student-one")
    second = pending_workflow(repository, thread_id="thread-two", student_id="student-two")

    assert first.workflow_id != second.workflow_id
    assert first.idempotency_key != second.idempotency_key
    assert repository.get(first.workflow_id).student_id == "student-one"  # type: ignore[union-attr]
    assert repository.get(second.workflow_id).thread_id == "thread-two"  # type: ignore[union-attr]
