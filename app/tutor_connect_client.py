"""Framework-neutral A2A HTTP client for the independent TutorConnect service.

This module intentionally does not import TutorConnect service code. CoursePilot
System A communicates with System B only through the A2A network contract.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from a2a.client import ClientConfig, create_client
from a2a.types import Message, Part, Role, SendMessageRequest, TaskState
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value
from pydantic import BaseModel, ConfigDict, Field, field_validator


TUTOR_CONNECT_CANONICAL_COURSES: tuple[str, ...] = (
    "Arabic Narrative Elements",
    "Computer Programming",
    "Data Structures",
    "Database Systems",
    "Deep Learning",
    "Electronics",
    "Large Language Models",
    "Machine Learning",
    "Networks",
    "Signals and Systems",
    "Software Engineering",
)
TUTOR_CONNECT_COURSE_ALIASES: dict[str, str] = {
    **{
        course.casefold(): course
        for course in TUTOR_CONNECT_CANONICAL_COURSES
    },
    "database": "Database Systems",
    "llms": "Large Language Models",
}


def normalize_tutor_course(value: str) -> str | None:
    """Resolve exact canonical course names and approved aliases only."""

    cleaned = " ".join(str(value).strip().split())
    return TUTOR_CONNECT_COURSE_ALIASES.get(cleaned.casefold())


class TutorConnectRequest(BaseModel):
    """System A's versioned copy of the TutorConnect wire request."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    student_session_id: str = Field(min_length=1, max_length=128)
    course: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=300)
    grounded_learning_objectives: list[str] = Field(min_length=1, max_length=8)
    duration_minutes: int = Field(ge=15, le=180)
    timezone: str = Field(min_length=1, max_length=80)
    scheduling_preferences: "TutorConnectSchedulingPreferences | None" = None

    @field_validator("course")
    @classmethod
    def normalize_known_course(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Course must be non-empty")
        return normalize_tutor_course(cleaned) or cleaned

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("Timezone must be a valid IANA timezone") from exc
        return value


class TutorConnectRemoteResult(BaseModel):
    """Sanitized A2A result projected for CoursePilot System A."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=128)
    context_id: str = Field(min_length=1, max_length=128)
    task_state: str
    artifact: "TutorConnectArtifact"


class TutorConnectCandidate(BaseModel):
    """Validated synthetic candidate received over the A2A boundary."""

    model_config = ConfigDict(extra="forbid")

    tutor_id: str = Field(min_length=1, max_length=80)
    tutor_display_name: str = Field(min_length=1, max_length=120)
    synthetic_identity: Literal[True]
    tutor_specialism: str = Field(min_length=1, max_length=200)
    supported_course: str = Field(min_length=1, max_length=120)
    supported_topic: str = Field(min_length=1, max_length=300)
    proposed_duration_minutes: int = Field(ge=15, le=180)
    availability_status: Literal["placeholder_unconfirmed"]
    availability_description: str = Field(min_length=1, max_length=300)
    timezone: str = Field(min_length=1, max_length=80)
    match_reasons: list[str] = Field(default_factory=list, max_length=8)


class TutorConnectSchedulingPreferences(BaseModel):
    """Strict System A copy of the optional non-binding preferences."""

    model_config = ConfigDict(extra="forbid")

    preferred_days: list[str] = Field(default_factory=list, max_length=7)
    preferred_time_windows: list[str] = Field(
        default_factory=list, max_length=4
    )
    notes: str | None = Field(default=None, max_length=300)


class TutorConnectArtifact(BaseModel):
    """System A's strict local copy of the versioned artifact schema."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    task_id: str = Field(min_length=1, max_length=128)
    context_id: str = Field(min_length=1, max_length=128)
    student_session_id: str | None = Field(default=None, max_length=128)
    artifact_status: Literal["completed", "failed"]
    skill: Literal["find_tutoring_options"]
    candidate_options: list[TutorConnectCandidate] = Field(max_length=10)
    assumptions: list[str] = Field(max_length=8)
    limitations: list[str] = Field(max_length=8)
    context_request_index: int = Field(ge=0)


class TutorConnectUnavailable(RuntimeError):
    """Raised when the remote A2A service cannot return a valid artifact."""


def _artifact_data(parts: Any) -> dict[str, Any] | None:
    for part in parts:
        if part.HasField("data"):
            value = MessageToDict(part.data)
            if isinstance(value, dict):
                return value
    return None


class TutorConnectA2AClient:
    """Call TutorConnect over its discovered JSON-RPC A2A interface."""

    def __init__(self, base_url: str, *, timeout_seconds: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def find_tutoring_options(
        self,
        request: TutorConnectRequest,
        *,
        context_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> TutorConnectRemoteResult:
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            a2a_client = await create_client(
                self.base_url,
                client_config=ClientConfig(
                    streaming=False,
                    polling=False,
                    httpx_client=client,
                    supported_protocol_bindings=["JSONRPC"],
                    accepted_output_modes=["application/json"],
                ),
            )
            message = Message(
                message_id=uuid4().hex,
                context_id=context_id or "",
                role=Role.ROLE_USER,
                parts=[
                    Part(
                        data=ParseDict(
                            request.model_dump(mode="json"), Value()
                        )
                    )
                ],
            )
            latest_task = None
            artifact = None
            async for response in a2a_client.send_message(
                SendMessageRequest(message=message)
            ):
                if response.HasField("task"):
                    latest_task = response.task
                    for item in response.task.artifacts:
                        artifact = _artifact_data(item.parts) or artifact
                elif response.HasField("artifact_update"):
                    artifact = (
                        _artifact_data(response.artifact_update.artifact.parts)
                        or artifact
                    )
                elif response.HasField("status_update") and latest_task:
                    latest_task.status.CopyFrom(response.status_update.status)
            if latest_task is None or artifact is None:
                raise TutorConnectUnavailable(
                    "TutorConnect did not return a valid A2A task artifact"
                )
            return TutorConnectRemoteResult(
                task_id=latest_task.id,
                context_id=latest_task.context_id,
                task_state=TaskState.Name(latest_task.status.state),
                artifact=TutorConnectArtifact.model_validate(artifact),
            )
        except TutorConnectUnavailable:
            raise
        except Exception as exc:
            raise TutorConnectUnavailable(
                "TutorConnect A2A request failed safely"
            ) from exc
        finally:
            if owns_client:
                await client.aclose()
