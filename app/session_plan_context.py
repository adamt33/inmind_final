"""Safe deterministic session-plan context for tutoring bookings."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from app.agents.session_planner import SessionPlan


class BookingPlanAgendaItem(BaseModel):
    """One concise, evidence-grounded agenda item safe for providers."""

    model_config = ConfigDict(extra="forbid")

    start_minute: int = Field(ge=0)
    end_minute: int = Field(gt=0)
    activity: str = Field(min_length=1, max_length=500)
    academic_focus: str = Field(min_length=1, max_length=500)


class BookingPlanPracticeItem(BaseModel):
    """One concise practice activity safe for Calendar and email."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=300)
    instruction: str = Field(min_length=1, max_length=800)
    difficulty: Literal["introductory", "intermediate", "advanced"]


class BookingPlanCitation(BaseModel):
    """Authoritative citation label without evidence text or internal IDs."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=500)
    citation_unit: str = Field(min_length=1, max_length=40)
    unit_number: int | str


class BookingPlanContext(BaseModel):
    """Strict plan snapshot preserved with the booking workflow."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    title: str = Field(min_length=1, max_length=500)
    course: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=300)
    duration_minutes: int = Field(ge=15, le=180)
    objectives: list[str] = Field(min_length=1, max_length=8)
    agenda: list[BookingPlanAgendaItem] = Field(min_length=1)
    practice_activities: list[BookingPlanPracticeItem] = Field(min_length=1)
    citations: list[BookingPlanCitation] = Field(min_length=1, max_length=5)


def _validated_session_plan(value: Any) -> Any:
    # Local import prevents the planner/context modules from forming a cycle.
    from app.agents.session_planner import SessionPlan

    return value if isinstance(value, SessionPlan) else SessionPlan.model_validate(value)


def session_plan_fingerprint(value: "SessionPlan" | Mapping[str, Any]) -> str:
    """Return a stable identity for the complete validated plan."""

    plan = _validated_session_plan(value)
    canonical = json.dumps(
        plan.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def booking_plan_context(
    value: "SessionPlan" | Mapping[str, Any],
) -> BookingPlanContext:
    """Project a validated plan into an evidence-free provider-safe snapshot."""

    plan = _validated_session_plan(value)
    return BookingPlanContext(
        plan_id=session_plan_fingerprint(plan),
        title=f"{plan.topic} Tutoring Session Plan",
        course=plan.course,
        topic=plan.topic,
        duration_minutes=plan.duration_minutes,
        objectives=[item.objective for item in plan.objectives],
        agenda=[
            BookingPlanAgendaItem(
                start_minute=item.start_minute,
                end_minute=item.end_minute,
                activity=item.activity,
                academic_focus=item.academic_focus,
            )
            for item in plan.agenda
        ],
        practice_activities=[
            BookingPlanPracticeItem(
                title=item.title,
                instruction=item.instruction,
                difficulty=item.difficulty,
            )
            for item in plan.practice_activities
        ],
        citations=[
            BookingPlanCitation(
                filename=item.filename,
                citation_unit=item.citation_unit,
                unit_number=item.unit_number,
            )
            for item in plan.citations
        ],
    )


def format_plan_provider_details(plan: BookingPlanContext) -> str:
    """Render concise, safe plan details for Calendar and Gmail."""

    objectives = "\n".join(f"- {item}" for item in plan.objectives)
    agenda = "\n".join(
        f"- {item.start_minute}-{item.end_minute} min: "
        f"{item.activity} ({item.academic_focus})"
        for item in plan.agenda
    )
    practice = "\n".join(
        f"- {item.title} [{item.difficulty}]: {item.instruction}"
        for item in plan.practice_activities
    )
    citations = "\n".join(
        f"- {item.filename}, {item.citation_unit} {item.unit_number}"
        for item in plan.citations
    )
    return (
        f"Plan: {plan.title}\n"
        f"Duration: {plan.duration_minutes} minutes\n\n"
        f"Learning objectives:\n{objectives}\n\n"
        f"Timed agenda:\n{agenda}\n\n"
        f"Practice activities:\n{practice}\n\n"
        f"CoursePilot sources:\n{citations}\n\n"
        "This session plan was grounded in CoursePilot course materials."
    )
