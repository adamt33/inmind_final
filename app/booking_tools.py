"""Transactional booking operations shared by FastMCP tool wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Callable

from pymongo import MongoClient

from app.core.config import get_settings
from app.scheduling import (
    BookingRepository,
    BookingWorkflow,
    CalendarProvider,
    GmailProvider,
    GoogleCalendarProvider,
    GoogleGmailProvider,
    GoogleOAuthCredentials,
    MongoBookingRepository,
    SchedulingUnavailable,
    TutoringSlot,
)


@dataclass
class BookingToolRuntime:
    repository: BookingRepository
    calendar: CalendarProvider
    gmail: GmailProvider


_runtime: BookingToolRuntime | None = None
_runtime_lock = RLock()


def _default_runtime() -> BookingToolRuntime:
    settings = get_settings()
    uri = settings.get_mongodb_uri()
    if not uri:
        raise SchedulingUnavailable("Booking persistence is unavailable.")
    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=5_000,
        appname="CoursePilot-MCP",
        tz_aware=True,
    )
    client.admin.command("ping")
    credentials = GoogleOAuthCredentials(
        settings.google_oauth_credentials_path,
        settings.google_oauth_token_path,
    )
    return BookingToolRuntime(
        repository=MongoBookingRepository(
            client[settings.mongodb_database]["booking_workflows"]
        ),
        calendar=GoogleCalendarProvider(
            credentials,
            calendar_id=settings.google_calendar_id,
            timeout_seconds=settings.google_workspace_timeout_seconds,
        ),
        gmail=GoogleGmailProvider(
            credentials,
            sender=settings.google_gmail_sender,
            timeout_seconds=settings.google_workspace_timeout_seconds,
        ),
    )


def get_booking_tool_runtime() -> BookingToolRuntime:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = _default_runtime()
        return _runtime


def set_booking_tool_runtime_for_tests(runtime: BookingToolRuntime | None) -> None:
    global _runtime
    with _runtime_lock:
        _runtime = runtime


def list_slots(*, timezone_name: str, duration_minutes: int) -> list[TutoringSlot]:
    if not 15 <= duration_minutes <= 180:
        raise ValueError("duration_minutes must be between 15 and 180")
    return get_booking_tool_runtime().calendar.list_slots(
        timezone_name=timezone_name,
        duration_minutes=duration_minutes,
    )[:5]


def _confirmed_workflow(
    workflow_id: str, idempotency_key: str, confirmed: bool
) -> tuple[BookingToolRuntime, BookingWorkflow]:
    if confirmed is not True:
        raise ValueError("A confirmed workflow is required for this side effect")
    runtime = get_booking_tool_runtime()
    workflow = runtime.repository.get(workflow_id)
    if workflow is None or workflow.idempotency_key != idempotency_key:
        raise SchedulingUnavailable("Confirmed booking workflow was not found.")
    if workflow.status not in {"confirmed", "booked", "calendar_failed"}:
        raise SchedulingUnavailable("Booking workflow is not confirmed.")
    return runtime, workflow


def create_booking(
    *, workflow_id: str, idempotency_key: str, confirmed: bool
) -> dict[str, Any]:
    runtime, workflow = _confirmed_workflow(
        workflow_id, idempotency_key, confirmed
    )
    if workflow.calendar_event_id:
        return {"status": "already_booked", "calendar_status": "created"}
    try:
        event_id = runtime.calendar.create_event(workflow)
    except Exception:
        runtime.repository.save(
            workflow.model_copy(
                update={
                    "status": "calendar_failed",
                    "updated_at": datetime.now(timezone.utc),
                }
            )
        )
        raise SchedulingUnavailable("Calendar event could not be created.") from None
    runtime.repository.save(
        workflow.model_copy(
            update={
                "calendar_event_id": event_id,
                "status": "booked",
                "email_delivery_status": "pending",
                "updated_at": datetime.now(timezone.utc),
            }
        )
    )
    return {"status": "booked", "calendar_status": "created"}


def send_confirmation(
    *, workflow_id: str, idempotency_key: str, confirmed: bool
) -> dict[str, Any]:
    runtime, workflow = _confirmed_workflow(
        workflow_id, idempotency_key, confirmed
    )
    if not workflow.calendar_event_id:
        raise SchedulingUnavailable("Calendar event must exist before email.")
    if workflow.email_delivery_status == "sent":
        return {"status": "already_sent", "email_status": "sent"}
    try:
        runtime.gmail.send_confirmation(workflow)
    except Exception:
        runtime.repository.save(
            workflow.model_copy(
                update={
                    "email_delivery_status": "failed",
                    "updated_at": datetime.now(timezone.utc),
                }
            )
        )
        return {"status": "booked", "email_status": "pending"}
    runtime.repository.save(
        workflow.model_copy(
            update={
                "email_delivery_status": "sent",
                "updated_at": datetime.now(timezone.utc),
            }
        )
    )
    return {"status": "booked", "email_status": "sent"}


def update_booking(
    *, workflow_id: str, idempotency_key: str, confirmed: bool
) -> dict[str, Any]:
    runtime, workflow = _confirmed_workflow(
        workflow_id, idempotency_key, confirmed
    )
    if not workflow.calendar_event_id:
        raise SchedulingUnavailable("Calendar event was not found.")
    event_id = runtime.calendar.update_event(workflow)
    runtime.repository.save(
        workflow.model_copy(
            update={
                "calendar_event_id": event_id,
                "status": "booked",
                "updated_at": datetime.now(timezone.utc),
            }
        )
    )
    return {"status": "updated"}


def cancel_booking(
    *, workflow_id: str, idempotency_key: str, confirmed: bool
) -> dict[str, Any]:
    if confirmed is not True:
        raise ValueError("A confirmed workflow is required for this side effect")
    runtime = get_booking_tool_runtime()
    workflow = runtime.repository.get(workflow_id)
    if workflow is None or workflow.idempotency_key != idempotency_key:
        raise SchedulingUnavailable("Confirmed booking workflow was not found.")
    if workflow.status == "cancelled":
        return {"status": "already_cancelled"}
    if workflow.status not in {"confirmed", "booked"}:
        raise SchedulingUnavailable("Booking workflow is not confirmed.")
    runtime.calendar.cancel_event(workflow)
    runtime.repository.save(
        workflow.model_copy(
            update={
                "status": "cancelled",
                "updated_at": datetime.now(timezone.utc),
            }
        )
    )
    return {"status": "cancelled"}
