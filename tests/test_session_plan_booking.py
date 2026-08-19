"""Deterministic tests for plan-associated tutor discovery and booking."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email import message_from_bytes
from typing import Any

import pytest

from app.agents.scheduling_specialist import _create_workflow_from_context
from app.agents.session_planner import SessionPlan
from app.agents.tutor_connect_specialist import (
    build_tutor_request,
    make_tutor_connect_specialist,
)
from app.booking_tools import (
    BookingToolRuntime,
    create_booking,
    send_confirmation,
    set_booking_tool_runtime_for_tests,
)
from app.scheduling import (
    BookingWorkflow,
    GoogleCalendarProvider,
    GoogleGmailProvider,
    InMemoryBookingRepository,
    TutoringSlot,
    new_booking_workflow,
)
from app.session_plan_context import (
    booking_plan_context,
    session_plan_fingerprint,
)
from app.tutor_connect_client import (
    TutorConnectArtifact,
    TutorConnectCandidate,
    TutorConnectRemoteResult,
)


def run(value: Any) -> Any:
    return asyncio.run(value)


def plan(*, topic: str = "Z-transform") -> SessionPlan:
    return SessionPlan.model_validate(
        {
            "schema_version": "1.0",
            "course": "Signals and Systems",
            "topic": topic,
            "duration_minutes": 45,
            "objectives": [
                {
                    "objective": f"Explain the {topic} representation.",
                    "source_ids": ["S1"],
                }
            ],
            "key_concepts": [
                {
                    "concept": topic,
                    "explanation": "Connect the representation to discrete-time signals.",
                    "source_ids": ["S1"],
                }
            ],
            "agenda": [
                {
                    "start_minute": 0,
                    "end_minute": 15,
                    "activity": "Review the grounded definition",
                    "academic_focus": topic,
                    "source_ids": ["S1"],
                },
                {
                    "start_minute": 15,
                    "end_minute": 45,
                    "activity": "Solve and discuss a guided example",
                    "academic_focus": f"Applying {topic}",
                    "source_ids": ["S1"],
                },
            ],
            "practice_activities": [
                {
                    "title": "Transform practice",
                    "instruction": "Apply the lecture convention to one sequence.",
                    "difficulty": "intermediate",
                    "source_ids": ["S1"],
                }
            ],
            "citations": [
                {
                    "source_id": "S1",
                    "course": "Signals and Systems",
                    "document_id": "internal-document-id-not-for-provider",
                    "filename": "Z Transform Lecture.pdf",
                    "citation_unit": "page",
                    "unit_number": 4,
                    "page_number": 4,
                }
            ],
            "limitations": [],
        }
    )


def plan_state(*, question: str = "Find me a tutor for this plan in Asia/Beirut.") -> dict[str, Any]:
    value = plan().model_dump(mode="json")
    return {
        "question": question,
        "session_plan": value,
        "session_plan_id": session_plan_fingerprint(value),
        "activity": [],
    }


def slot() -> TutoringSlot:
    return TutoringSlot(
        slot_id="slot-one",
        start_time=datetime(2030, 5, 10, 17, tzinfo=timezone.utc),
        end_time=datetime(2030, 5, 10, 17, 45, tzinfo=timezone.utc),
        timezone="UTC",
    )


@dataclass
class FakeTutorClient:
    calls: list[Any] = field(default_factory=list)

    async def find_tutoring_options(self, request, *, context_id=None):
        self.calls.append(request)
        candidate = TutorConnectCandidate(
            tutor_id="signals-tutor",
            tutor_display_name="Tutor Sigma (Synthetic)",
            synthetic_identity=True,
            tutor_specialism="Signals and systems",
            supported_course=request.course,
            supported_topic=request.topic,
            proposed_duration_minutes=request.duration_minutes,
            availability_status="placeholder_unconfirmed",
            availability_description="Synthetic availability; not confirmed.",
            timezone=request.timezone,
            match_reasons=["Course and topic match"],
        )
        artifact = TutorConnectArtifact(
            schema_version="1.0",
            task_id="task-one",
            context_id=context_id,
            student_session_id=request.student_session_id,
            artifact_status="completed",
            skill="find_tutoring_options",
            candidate_options=[candidate],
            assumptions=["Synthetic directory."],
            limitations=["Availability is unconfirmed."],
            context_request_index=1,
        )
        return TutorConnectRemoteResult(
            task_id="task-one",
            context_id=context_id,
            task_state="TASK_STATE_COMPLETED",
            artifact=artifact,
        )


def test_latest_plan_fields_cross_a2a_without_plan_or_evidence_payload() -> None:
    state = plan_state()
    request = build_tutor_request(state, thread_id="thread-a")

    assert request.course == "Signals and Systems"
    assert request.topic == "Z-transform"
    assert request.duration_minutes == 45
    assert request.grounded_learning_objectives == [
        "Explain the Z-transform representation."
    ]
    assert request.timezone == "Asia/Beirut"
    payload = request.model_dump(mode="json")
    assert set(payload) == {
        "schema_version",
        "student_session_id",
        "course",
        "topic",
        "grounded_learning_objectives",
        "duration_minutes",
        "timezone",
        "scheduling_preferences",
    }
    serialized = repr(payload)
    assert "internal-document-id" not in serialized
    assert "citations" not in serialized
    assert "agenda" not in serialized
    assert "evidence" not in serialized


def test_plan_reference_without_same_thread_plan_clarifies_without_a2a() -> None:
    client = FakeTutorClient()
    node = make_tutor_connect_specialist(lambda: client)
    result = run(
        node(
            {
                "question": "Find me a tutor for this plan.",
                "activity": [],
            },
            {"configurable": {"thread_id": "thread-without-plan"}},
        )
    )

    assert result["status"] == "tutor_connect_clarification_required"
    assert result["tutor_connect_error"] == "session_plan_context_required"
    assert client.calls == []


def test_tutor_discovery_associates_exact_plan_identity() -> None:
    client = FakeTutorClient()
    node = make_tutor_connect_specialist(lambda: client)
    state = plan_state()
    result = run(
        node(state, {"configurable": {"thread_id": "thread-a"}})
    )

    assert result["tutor_request_plan_id"] == state["session_plan_id"]
    assert result["session_plan_id"] == state["session_plan_id"]
    assert len(client.calls) == 1


def test_plan_fingerprint_is_deterministic_and_changes_with_new_plan() -> None:
    first = plan()
    assert session_plan_fingerprint(first) == session_plan_fingerprint(
        first.model_dump(mode="json")
    )
    assert session_plan_fingerprint(first) != session_plan_fingerprint(
        plan(topic="Fourier transform")
    )


def scheduling_state() -> dict[str, Any]:
    state = plan_state()
    request = build_tutor_request(state, thread_id="thread-a")
    state.update(
        {
            "tutor_request": request.model_dump(mode="json"),
            "tutor_request_plan_id": state["session_plan_id"],
            "tutor_options": [
                {
                    "tutor_id": "signals-tutor",
                    "tutor_display_name": "Tutor Sigma (Synthetic)",
                }
            ],
        }
    )
    return state


def test_workflow_preserves_plan_across_serialization_and_rejects_stale_plan() -> None:
    repository = InMemoryBookingRepository()
    state = scheduling_state()
    workflow = _create_workflow_from_context(
        state=state,
        config={"configurable": {"thread_id": "thread-a"}},
        repository=repository,
        slot=slot(),
        email="student@example.edu",
    )
    restored = BookingWorkflow.model_validate(
        workflow.model_dump(mode="python")
    )
    assert restored.session_plan is not None
    assert restored.session_plan.plan_id == state["session_plan_id"]
    assert restored.session_plan.agenda[1].end_minute == 45

    stale = dict(state)
    stale["session_plan"] = plan(topic="Fourier transform").model_dump(
        mode="json"
    )
    stale["session_plan_id"] = session_plan_fingerprint(
        stale["session_plan"]
    )
    with pytest.raises(ValueError, match="changed after tutor discovery"):
        _create_workflow_from_context(
            state=stale,
            config={"configurable": {"thread_id": "thread-a"}},
            repository=InMemoryBookingRepository(),
            slot=slot(),
            email="student@example.edu",
        )

    with pytest.raises(ValueError, match="different conversation"):
        _create_workflow_from_context(
            state=state,
            config={"configurable": {"thread_id": "thread-b"}},
            repository=InMemoryBookingRepository(),
            slot=slot(),
            email="student@example.edu",
        )


def test_calendar_and_gmail_include_safe_grounded_plan_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = booking_plan_context(plan())
    workflow = new_booking_workflow(
        student_id="student",
        thread_id="thread-a",
        tutor_id="signals-tutor",
        tutor_display_name="Tutor Sigma (Synthetic)",
        course=context.course,
        topic=context.topic,
        objectives=context.objectives,
        session_plan=context,
        slot=slot(),
        confirmation_email="student@example.edu",
    )
    body = GoogleCalendarProvider._body(workflow)
    description = body["description"]
    for expected in (
        "Explain the Z-transform representation.",
        "0-15 min: Review the grounded definition",
        "Transform practice [intermediate]",
        "Z Transform Lecture.pdf, page 4",
        "grounded in CoursePilot course materials",
    ):
        assert expected in description
    for forbidden in (
        context.plan_id,
        "internal-document-id",
        "workflow_id",
        "provider-event",
    ):
        assert forbidden not in description

    captured: dict[str, Any] = {}

    class Execute:
        def execute(self):
            return {"id": "message"}

    class Messages:
        def send(self, *, userId, body):
            captured["body"] = body
            return Execute()

    class Users:
        def messages(self):
            return Messages()

    class Service:
        def users(self):
            return Users()

    gmail = GoogleGmailProvider(
        credentials=object(),  # type: ignore[arg-type]
        sender="coursepilot@example.edu",
        timeout_seconds=5,
    )
    monkeypatch.setattr(gmail, "_service", lambda: Service())
    gmail.send_confirmation(workflow)
    raw = base64.urlsafe_b64decode(captured["body"]["raw"])
    content = message_from_bytes(raw).get_payload(decode=True).decode("utf-8")
    assert "Timed agenda:" in content
    assert "CoursePilot sources:" in content
    assert "Calendar: the tutoring event was created successfully." in content
    assert context.plan_id not in content


@dataclass
class FakeCalendar:
    create_calls: int = 0

    def list_slots(self, *, timezone_name: str, duration_minutes: int):
        return [slot()]

    def create_event(self, workflow: BookingWorkflow) -> str:
        self.create_calls += 1
        return "provider-event"

    def update_event(self, workflow: BookingWorkflow) -> str:
        return str(workflow.calendar_event_id)

    def cancel_event(self, workflow: BookingWorkflow) -> None:
        return None


@dataclass
class FakeGmail:
    fail: bool = False
    calls: int = 0

    def send_confirmation(self, workflow: BookingWorkflow) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("safe fake failure")


def test_plan_booking_retry_keeps_one_calendar_and_plan_history() -> None:
    repository = InMemoryBookingRepository()
    context = booking_plan_context(plan())
    workflow = repository.create_or_get(
        new_booking_workflow(
            student_id="student",
            thread_id="thread-a",
            tutor_id="signals-tutor",
            tutor_display_name="Tutor Sigma (Synthetic)",
            course=context.course,
            topic=context.topic,
            objectives=context.objectives,
            session_plan=context,
            slot=slot(),
            confirmation_email="student@example.edu",
        )
    )
    workflow = repository.save(
        workflow.model_copy(
            update={"status": "confirmed", "updated_at": datetime.now(timezone.utc)}
        )
    )
    calendar = FakeCalendar()
    gmail = FakeGmail(fail=True)
    set_booking_tool_runtime_for_tests(
        BookingToolRuntime(repository=repository, calendar=calendar, gmail=gmail)
    )
    try:
        create_booking(
            workflow_id=workflow.workflow_id,
            idempotency_key=workflow.idempotency_key,
            confirmed=True,
        )
        assert send_confirmation(
            workflow_id=workflow.workflow_id,
            idempotency_key=workflow.idempotency_key,
            confirmed=True,
        )["email_status"] == "pending"
        gmail.fail = False
        assert send_confirmation(
            workflow_id=workflow.workflow_id,
            idempotency_key=workflow.idempotency_key,
            confirmed=True,
        )["email_status"] == "sent"
        saved = repository.get(workflow.workflow_id)
        assert saved is not None and saved.session_plan == context
        assert calendar.create_calls == 1
        assert gmail.calls == 2
    finally:
        set_booking_tool_runtime_for_tests(None)


def test_standalone_tutor_discovery_remains_independent_of_plan() -> None:
    request = build_tutor_request(
        {
            "question": (
                "Find me a tutor for Z-transform in Signals and Systems for "
                "a 60-minute session in Asia/Beirut."
            )
        },
        thread_id="standalone-thread",
    )
    assert request.course == "Signals and Systems"
    assert request.topic == "Z-transform"
    assert request.duration_minutes == 60
    assert request.timezone == "Asia/Beirut"
