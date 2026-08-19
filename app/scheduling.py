"""Safe booking contracts, persistence, and lazy Google Workspace providers."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from threading import RLock
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.session_plan_context import (
    BookingPlanContext,
    format_plan_provider_details,
)

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pymongo import ASCENDING, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.scheduling_presentation import format_mapping_time_range


class SchedulingUnavailable(RuntimeError):
    """Raised when persistence or a Google provider fails safely."""


class TutoringSlot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slot_id: str = Field(min_length=1, max_length=80)
    start_time: datetime
    end_time: datetime
    timezone: str = Field(min_length=1, max_length=80)
    status: Literal["available"] = "available"

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("timezone must be a valid IANA name") from exc
        return value

    @model_validator(mode="after")
    def validate_and_localize_times(self) -> "TutoringSlot":
        self.start_time, self.end_time = localized_time_range(
            self.start_time,
            self.end_time,
            self.timezone,
        )
        return self


class SlotListResult(BaseModel):
    """Strict safe result for read-only tutoring availability."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["available"] = "available"
    slots: list[TutoringSlot] = Field(max_length=5)


class BookingActionResult(BaseModel):
    """Strict safe result shared by transactional booking tools."""

    model_config = ConfigDict(extra="forbid")
    status: Literal[
        "booked",
        "already_booked",
        "already_sent",
        "updated",
        "cancelled",
        "already_cancelled",
    ]
    calendar_status: Literal["created"] | None = None
    email_status: Literal["sent", "pending"] | None = None


class BookingWorkflow(BaseModel):
    """Minimal persistent workflow; no prompts, evidence text, or secrets."""

    model_config = ConfigDict(extra="forbid")
    workflow_id: str = Field(min_length=1, max_length=128)
    student_id: str = Field(min_length=1, max_length=128)
    thread_id: str = Field(min_length=1, max_length=128)
    tutor_id: str = Field(min_length=1, max_length=80)
    tutor_display_name: str = Field(min_length=1, max_length=120)
    course: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=300)
    objectives: list[str] = Field(min_length=1, max_length=8)
    session_plan: BookingPlanContext | None = None
    start_time: datetime
    end_time: datetime
    timezone: str = Field(min_length=1, max_length=80)
    confirmation_email: str = Field(min_length=3, max_length=254)
    status: Literal[
        "pending_confirmation",
        "confirmed",
        "booked",
        "cancelled",
        "update_pending_confirmation",
        "cancel_pending_confirmation",
        "calendar_failed",
    ]
    calendar_event_id: str | None = Field(default=None, max_length=256)
    email_delivery_status: Literal["not_sent", "sent", "pending", "failed"]
    idempotency_key: str = Field(min_length=32, max_length=128)
    created_at: datetime
    updated_at: datetime

    @field_validator("confirmation_email")
    @classmethod
    def valid_confirmation_email(cls, value: str) -> str:
        cleaned = value.strip()
        if (
            "@" not in cleaned
            or cleaned.startswith("@")
            or cleaned.endswith("@")
            or "." not in cleaned.rsplit("@", 1)[-1]
        ):
            raise ValueError("confirmation_email must be a valid email address")
        return cleaned

    @field_validator("timezone")
    @classmethod
    def valid_workflow_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("timezone must be a valid IANA name") from exc
        return value

    @model_validator(mode="after")
    def validate_and_localize_times(self) -> "BookingWorkflow":
        self.start_time, self.end_time = localized_time_range(
            self.start_time,
            self.end_time,
            self.timezone,
        )
        return self


def _localized_datetime(value: datetime, timezone_name: str) -> datetime:
    """Return one aware instant in its declared IANA display timezone."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("booking datetimes must be timezone-aware")
    zone = ZoneInfo(timezone_name)
    source_zone = getattr(value.tzinfo, "key", None)
    if isinstance(source_zone, str) and source_zone != timezone_name:
        raise ValueError("datetime timezone contradicts the declared timezone")
    localized = value.astimezone(zone)
    source_offset = value.utcoffset()
    if source_offset not in {timedelta(0), localized.utcoffset()}:
        raise ValueError("datetime offset contradicts the declared timezone")
    return localized


def localized_time_range(
    start_time: datetime,
    end_time: datetime,
    timezone_name: str,
) -> tuple[datetime, datetime]:
    """Validate and canonicalize a booking range in one IANA timezone."""

    start = _localized_datetime(start_time, timezone_name)
    end = _localized_datetime(end_time, timezone_name)
    if end <= start:
        raise ValueError("booking end_time must be after start_time")
    return start, end


@runtime_checkable
class BookingRepository(Protocol):
    def create_or_get(self, workflow: BookingWorkflow) -> BookingWorkflow: ...
    def get(self, workflow_id: str) -> BookingWorkflow | None: ...
    def save(self, workflow: BookingWorkflow) -> BookingWorkflow: ...


class InMemoryBookingRepository:
    def __init__(self) -> None:
        self._items: dict[str, BookingWorkflow] = {}
        self._keys: dict[str, str] = {}
        self._lock = RLock()

    def create_or_get(self, workflow: BookingWorkflow) -> BookingWorkflow:
        item = BookingWorkflow.model_validate(workflow)
        with self._lock:
            existing_id = self._keys.get(item.idempotency_key)
            if existing_id:
                return self._items[existing_id].model_copy(deep=True)
            self._items[item.workflow_id] = item.model_copy(deep=True)
            self._keys[item.idempotency_key] = item.workflow_id
            return item.model_copy(deep=True)

    def get(self, workflow_id: str) -> BookingWorkflow | None:
        with self._lock:
            item = self._items.get(workflow_id)
            return item.model_copy(deep=True) if item else None

    def save(self, workflow: BookingWorkflow) -> BookingWorkflow:
        item = BookingWorkflow.model_validate(workflow)
        with self._lock:
            current = self._items.get(item.workflow_id)
            if current and current.idempotency_key != item.idempotency_key:
                raise SchedulingUnavailable("Booking identity changed unexpectedly")
            self._items[item.workflow_id] = item.model_copy(deep=True)
            self._keys[item.idempotency_key] = item.workflow_id
            return item.model_copy(deep=True)


class MongoBookingRepository:
    def __init__(self, collection: Collection[dict[str, Any]]) -> None:
        self._collection = collection
        try:
            collection.create_index("workflow_id", unique=True)
            collection.create_index("idempotency_key", unique=True)
            collection.create_index(
                [("thread_id", ASCENDING), ("updated_at", ASCENDING)]
            )
        except PyMongoError:
            raise SchedulingUnavailable(
                "Booking storage could not be initialized safely."
            ) from None

    @staticmethod
    def _clean(document: dict[str, Any]) -> BookingWorkflow:
        return BookingWorkflow.model_validate(
            {key: value for key, value in document.items() if key != "_id"}
        )

    def create_or_get(self, workflow: BookingWorkflow) -> BookingWorkflow:
        item = BookingWorkflow.model_validate(workflow)
        try:
            document = self._collection.find_one_and_update(
                {"idempotency_key": item.idempotency_key},
                {"$setOnInsert": item.model_dump(mode="python")},
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
            if not isinstance(document, dict):
                raise SchedulingUnavailable("Booking could not be stored safely.")
            return self._clean(document)
        except DuplicateKeyError:
            existing = self._collection.find_one(
                {"idempotency_key": item.idempotency_key}
            )
            if isinstance(existing, dict):
                return self._clean(existing)
            raise SchedulingUnavailable("Booking could not be stored safely.") from None
        except (PyMongoError, ValueError):
            raise SchedulingUnavailable("Booking could not be stored safely.") from None

    def get(self, workflow_id: str) -> BookingWorkflow | None:
        try:
            document = self._collection.find_one({"workflow_id": workflow_id})
            return self._clean(document) if isinstance(document, dict) else None
        except (PyMongoError, ValueError):
            raise SchedulingUnavailable("Booking could not be read safely.") from None

    def save(self, workflow: BookingWorkflow) -> BookingWorkflow:
        item = BookingWorkflow.model_validate(workflow)
        try:
            document = self._collection.find_one_and_update(
                {
                    "workflow_id": item.workflow_id,
                    "idempotency_key": item.idempotency_key,
                },
                {"$set": item.model_dump(mode="python")},
                upsert=False,
                return_document=ReturnDocument.AFTER,
            )
            if not isinstance(document, dict):
                raise SchedulingUnavailable("Booking state changed unexpectedly.")
            return self._clean(document)
        except (PyMongoError, ValueError):
            raise SchedulingUnavailable("Booking could not be updated safely.") from None


class CalendarProvider(Protocol):
    def list_slots(self, *, timezone_name: str, duration_minutes: int) -> list[TutoringSlot]: ...
    def create_event(self, workflow: BookingWorkflow) -> str: ...
    def update_event(self, workflow: BookingWorkflow) -> str: ...
    def cancel_event(self, workflow: BookingWorkflow) -> None: ...


class GmailProvider(Protocol):
    def send_confirmation(self, workflow: BookingWorkflow) -> None: ...


def booking_idempotency_key(
    *,
    thread_id: str,
    tutor_id: str,
    start_time: datetime,
    email: str,
    session_plan_id: str | None = None,
) -> str:
    parts = [thread_id, tutor_id, start_time.isoformat(), email.casefold()]
    if session_plan_id:
        parts.append(session_plan_id)
    value = "|".join(parts)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def new_booking_workflow(
    *,
    student_id: str,
    thread_id: str,
    tutor_id: str,
    tutor_display_name: str,
    course: str,
    topic: str,
    objectives: list[str],
    session_plan: BookingPlanContext | None = None,
    slot: TutoringSlot,
    confirmation_email: str,
) -> BookingWorkflow:
    now = datetime.now(timezone.utc)
    return BookingWorkflow(
        workflow_id=str(uuid4()),
        student_id=student_id,
        thread_id=thread_id,
        tutor_id=tutor_id,
        tutor_display_name=tutor_display_name,
        course=course,
        topic=topic,
        objectives=objectives,
        session_plan=session_plan,
        start_time=slot.start_time,
        end_time=slot.end_time,
        timezone=slot.timezone,
        confirmation_email=confirmation_email,
        status="pending_confirmation",
        calendar_event_id=None,
        email_delivery_status="not_sent",
        idempotency_key=booking_idempotency_key(
            thread_id=thread_id,
            tutor_id=tutor_id,
            start_time=slot.start_time,
            email=confirmation_email,
            session_plan_id=(session_plan.plan_id if session_plan else None),
        ),
        created_at=now,
        updated_at=now,
    )


class GoogleOAuthCredentials:
    """Load official Google OAuth credentials lazily from ignored files."""

    SCOPES = (
        "https://www.googleapis.com/auth/calendar.events",
        "https://www.googleapis.com/auth/calendar.freebusy",
        "https://www.googleapis.com/auth/gmail.send",
    )

    def __init__(self, credentials_path: str, token_path: str) -> None:
        self.credentials_path = Path(credentials_path)
        self.token_path = Path(token_path)

    def load(self) -> Any:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow

        credentials = None
        if self.token_path.exists():
            credentials = Credentials.from_authorized_user_file(
                str(self.token_path), list(self.SCOPES)
            )
        if credentials and not credentials.has_scopes(self.SCOPES):
            credentials = None
        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())
        if not credentials or not credentials.valid:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(self.credentials_path), list(self.SCOPES)
            )
            credentials = flow.run_local_server(port=0)
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(credentials.to_json(), encoding="utf-8")
        return credentials


class GoogleCalendarProvider:
    def __init__(self, credentials: GoogleOAuthCredentials, *, calendar_id: str, timeout_seconds: float) -> None:
        self.credentials = credentials
        self.calendar_id = calendar_id
        self.timeout_seconds = timeout_seconds

    def _service(self) -> Any:
        import httplib2
        from google_auth_httplib2 import AuthorizedHttp
        from googleapiclient.discovery import build

        http = AuthorizedHttp(
            self.credentials.load(),
            http=httplib2.Http(timeout=self.timeout_seconds),
        )
        return build("calendar", "v3", http=http, cache_discovery=False)

    def list_slots(self, *, timezone_name: str, duration_minutes: int) -> list[TutoringSlot]:
        zone = ZoneInfo(timezone_name)
        start = datetime.now(zone).replace(minute=0, second=0, microsecond=0) + timedelta(days=1)
        candidates = []
        for day in range(7):
            for hour in (17, 18, 19):
                slot_start = (start + timedelta(days=day)).replace(hour=hour)
                candidates.append((slot_start, slot_start + timedelta(minutes=duration_minutes)))
        end = max(item[1] for item in candidates)
        response = self._service().freebusy().query(
            body={
                "timeMin": candidates[0][0].isoformat(),
                "timeMax": end.isoformat(),
                "timeZone": timezone_name,
                "items": [{"id": self.calendar_id}],
            }
        ).execute()
        busy = response.get("calendars", {}).get(self.calendar_id, {}).get("busy", [])
        busy_ranges = [
            (datetime.fromisoformat(item["start"]), datetime.fromisoformat(item["end"]))
            for item in busy
        ]
        available = []
        for slot_start, slot_end in candidates:
            if any(slot_start < busy_end and slot_end > busy_start for busy_start, busy_end in busy_ranges):
                continue
            available.append(
                TutoringSlot(
                    slot_id=hashlib.sha256(slot_start.isoformat().encode()).hexdigest()[:16],
                    start_time=slot_start,
                    end_time=slot_end,
                    timezone=timezone_name,
                )
            )
            if len(available) == 5:
                break
        return available

    @staticmethod
    def _body(workflow: BookingWorkflow) -> dict[str, Any]:
        zone = ZoneInfo(workflow.timezone)
        start = workflow.start_time.astimezone(zone)
        end = workflow.end_time.astimezone(zone)
        duration_minutes = int((end - start).total_seconds() // 60)
        local_time = format_mapping_time_range(
            workflow.model_dump(mode="json"),
            long_date=True,
        )
        description = (
            f"Course: {workflow.course}\n"
            f"Topic: {workflow.topic}\n"
            f"Tutor: {workflow.tutor_display_name}\n"
            f"Local time: {local_time}\n"
            f"Timezone: {workflow.timezone}\n"
            f"Duration: {duration_minutes} minutes"
        )
        if workflow.session_plan is not None:
            description = (
                f"{description}\n\n"
                f"{format_plan_provider_details(workflow.session_plan)}"
            )
        return {
            "summary": f"CoursePilot Tutoring Session \N{EM DASH} {workflow.topic}",
            "description": description,
            "start": {"dateTime": start.isoformat(), "timeZone": workflow.timezone},
            "end": {"dateTime": end.isoformat(), "timeZone": workflow.timezone},
        }

    def create_event(self, workflow: BookingWorkflow) -> str:
        from googleapiclient.errors import HttpError

        event_id = workflow.idempotency_key[:32]
        try:
            result = self._service().events().insert(
                calendarId=self.calendar_id,
                body={**self._body(workflow), "id": event_id},
                sendUpdates="none",
            ).execute()
        except HttpError as error:
            if getattr(error.resp, "status", None) == 409:
                return event_id
            raise
        event_id = result.get("id")
        if not isinstance(event_id, str) or not event_id:
            raise SchedulingUnavailable("Calendar returned an invalid event result.")
        return event_id

    def update_event(self, workflow: BookingWorkflow) -> str:
        if not workflow.calendar_event_id:
            raise SchedulingUnavailable("Calendar event is unavailable.")
        result = self._service().events().update(
            calendarId=self.calendar_id,
            eventId=workflow.calendar_event_id,
            body=self._body(workflow),
            sendUpdates="none",
        ).execute()
        return str(result.get("id") or workflow.calendar_event_id)

    def cancel_event(self, workflow: BookingWorkflow) -> None:
        if not workflow.calendar_event_id:
            return
        self._service().events().delete(
            calendarId=self.calendar_id,
            eventId=workflow.calendar_event_id,
            sendUpdates="none",
        ).execute()


class GoogleGmailProvider:
    def __init__(self, credentials: GoogleOAuthCredentials, *, sender: str, timeout_seconds: float) -> None:
        self.credentials = credentials
        self.sender = sender
        self.timeout_seconds = timeout_seconds

    def _service(self) -> Any:
        import httplib2
        from google_auth_httplib2 import AuthorizedHttp
        from googleapiclient.discovery import build

        http = AuthorizedHttp(self.credentials.load(), http=httplib2.Http(timeout=self.timeout_seconds))
        return build("gmail", "v1", http=http, cache_discovery=False)

    def send_confirmation(self, workflow: BookingWorkflow) -> None:
        message = EmailMessage()
        message["To"] = str(workflow.confirmation_email)
        message["From"] = self.sender
        message["Subject"] = "CoursePilot tutoring session confirmed"
        local_time = format_mapping_time_range(
            workflow.model_dump(mode="json"),
            long_date=True,
        )
        duration_minutes = int(
            (workflow.end_time - workflow.start_time).total_seconds() // 60
        )
        content = (
            "Your CoursePilot tutoring session is confirmed.\n\n"
            f"Course: {workflow.course}\n"
            f"Topic: {workflow.topic}\n"
            f"Tutor: {workflow.tutor_display_name}\n"
            f"Local date and time: {local_time}\n"
            f"Timezone: {workflow.timezone}\n"
            f"Duration: {duration_minutes} minutes\n\n"
        )
        if workflow.session_plan is not None:
            content += (
                f"{format_plan_provider_details(workflow.session_plan)}\n\n"
                "Calendar: the tutoring event was created successfully.\n\n"
            )
        content += (
            "To change or cancel this session, return to CoursePilot and "
            "request the change in the same conversation."
        )
        message.set_content(content)
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        self._service().users().messages().send(
            userId="me", body={"raw": raw}
        ).execute()
