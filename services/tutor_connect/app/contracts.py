"""Versioned TutorConnect A2A payload and artifact contracts."""

from __future__ import annotations

from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

from services.tutor_connect.app.course_catalog import normalize_course


class SchedulingPreferences(BaseModel):
    """Optional, non-binding preferences for a future scheduling step."""

    model_config = ConfigDict(extra="forbid")

    preferred_days: list[str] = Field(default_factory=list, max_length=7)
    preferred_time_windows: list[str] = Field(default_factory=list, max_length=4)
    notes: str | None = Field(default=None, max_length=300)


class FindTutoringOptionsInput(BaseModel):
    """Grounded tutoring intent sent by CoursePilot System A."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    student_session_id: str = Field(min_length=1, max_length=128)
    course: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=300)
    grounded_learning_objectives: list[str] = Field(min_length=1, max_length=8)
    duration_minutes: int = Field(ge=15, le=180)
    timezone: str = Field(min_length=1, max_length=80)
    scheduling_preferences: SchedulingPreferences | None = None

    @field_validator("course")
    @classmethod
    def normalize_known_course(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Course must be non-empty")
        return normalize_course(cleaned) or cleaned

    @field_validator("grounded_learning_objectives")
    @classmethod
    def validate_objectives(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned or len(cleaned) != len(value):
            raise ValueError("Learning objectives must be non-empty strings")
        if any(len(item) > 500 for item in cleaned):
            raise ValueError("A learning objective is too long")
        return cleaned

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("Timezone must be a valid IANA timezone") from exc
        return value


class TutorSessionCandidate(BaseModel):
    """Synthetic tutor/session option; not a confirmed booking."""

    model_config = ConfigDict(extra="forbid")

    tutor_id: str
    tutor_display_name: str
    synthetic_identity: Literal[True] = True
    tutor_specialism: str
    supported_course: str
    supported_topic: str
    proposed_duration_minutes: int
    availability_status: Literal["placeholder_unconfirmed"]
    availability_description: str
    timezone: str
    match_reasons: list[str]


class TutorOptionsArtifact(BaseModel):
    """Structured A2A artifact returned by TutorConnect."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    task_id: str
    context_id: str
    student_session_id: str | None
    artifact_status: Literal["completed", "failed"]
    skill: Literal["find_tutoring_options"] = "find_tutoring_options"
    candidate_options: list[TutorSessionCandidate]
    assumptions: list[str]
    limitations: list[str]
    context_request_index: int = Field(ge=0)


class TutorMatchResult(BaseModel):
    """Internal ADK output before A2A task identifiers are attached."""

    model_config = ConfigDict(extra="forbid")

    student_session_id: str
    candidate_options: list[TutorSessionCandidate]
    assumptions: list[str]
    limitations: list[str]
    context_request_index: int = Field(ge=1)
