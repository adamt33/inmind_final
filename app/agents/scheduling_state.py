"""Validated, provider-free scheduling lifecycle and routing context."""

from __future__ import annotations

from typing import Any, Literal, Mapping, cast

SchedulingLifecycle = Literal[
    "idle",
    "tutor_selected",
    "slots_offered",
    "awaiting_email",
    "approval_pending",
    "booked",
    "cancelled",
]
SchedulingIntent = Literal[
    "tutor_discovery",
    "list_slots",
    "select_slot",
    "provide_email",
    "propose_booking",
    "reopen_cancelled",
    "modify_booking",
    "cancel_existing_booking",
    "academic",
    "clarify",
]

SCHEDULING_LIFECYCLES = frozenset(
    {
        "idle",
        "tutor_selected",
        "slots_offered",
        "awaiting_email",
        "approval_pending",
        "booked",
        "cancelled",
    }
)
SCHEDULING_INTENTS = frozenset(
    {
        "tutor_discovery",
        "list_slots",
        "select_slot",
        "provide_email",
        "propose_booking",
        "reopen_cancelled",
        "modify_booking",
        "cancel_existing_booking",
        "academic",
        "clarify",
    }
)

_ALLOWED_INTENTS: dict[SchedulingLifecycle, frozenset[SchedulingIntent]] = {
    "idle": frozenset({"tutor_discovery", "academic", "clarify"}),
    "tutor_selected": frozenset(
        {"tutor_discovery", "list_slots", "academic", "clarify"}
    ),
    "slots_offered": frozenset(
        {
            "tutor_discovery",
            "list_slots",
            "select_slot",
            "propose_booking",
            "academic",
            "clarify",
        }
    ),
    "awaiting_email": frozenset(
        {
            "list_slots",
            "select_slot",
            "provide_email",
            "propose_booking",
            "academic",
            "clarify",
        }
    ),
    "approval_pending": frozenset({"academic", "clarify"}),
    "booked": frozenset(
        {
            "tutor_discovery",
            "list_slots",
            "modify_booking",
            "cancel_existing_booking",
            "academic",
            "clarify",
        }
    ),
    "cancelled": frozenset(
        {
            "tutor_discovery",
            "list_slots",
            "reopen_cancelled",
            "academic",
            "clarify",
        }
    ),
}


def normalize_scheduling_lifecycle(value: Any) -> SchedulingLifecycle | None:
    cleaned = str(value or "").strip().casefold()
    if cleaned in SCHEDULING_LIFECYCLES:
        return cast(SchedulingLifecycle, cleaned)
    return None


def normalize_scheduling_intent(value: Any) -> SchedulingIntent | None:
    cleaned = str(value or "").strip().casefold()
    if cleaned in SCHEDULING_INTENTS:
        return cast(SchedulingIntent, cleaned)
    return None


def scheduling_lifecycle(state: Mapping[str, Any]) -> SchedulingLifecycle:
    """Read explicit state, with a safe migration for existing checkpoints."""

    explicit = normalize_scheduling_lifecycle(state.get("scheduling_state"))
    if explicit is not None:
        return explicit
    workflow = state.get("booking_workflow")
    workflow_status = (
        str(workflow.get("status") or "").casefold()
        if isinstance(workflow, Mapping)
        else ""
    )
    if workflow_status == "booked":
        return "booked"
    if workflow_status == "cancelled":
        return "cancelled"
    if workflow_status in {
        "pending_confirmation",
        "confirmed",
        "update_pending_confirmation",
        "cancel_pending_confirmation",
    }:
        return "approval_pending"
    if isinstance(state.get("booking_draft"), Mapping):
        return "awaiting_email"
    if state.get("available_slots"):
        return "slots_offered"
    if state.get("tutor_options"):
        return "tutor_selected"
    return "idle"


def is_valid_scheduling_transition(
    lifecycle: SchedulingLifecycle,
    intent: SchedulingIntent,
) -> bool:
    return intent in _ALLOWED_INTENTS[lifecycle]


def safe_scheduling_context(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return only scheduling facts safe for the tool-free supervisor."""

    lifecycle = scheduling_lifecycle(state)
    workflow = state.get("booking_workflow")
    tutor_request = state.get("tutor_request")
    course: str | None = None
    topic: str | None = None
    if isinstance(tutor_request, Mapping):
        raw_course = tutor_request.get("course")
        raw_topic = tutor_request.get("topic")
        course = str(raw_course).strip()[:120] if raw_course else None
        topic = str(raw_topic).strip()[:300] if raw_topic else None
    if isinstance(workflow, Mapping):
        raw_course = workflow.get("course")
        raw_topic = workflow.get("topic")
        course = course or (str(raw_course).strip()[:120] if raw_course else None)
        topic = topic or (str(raw_topic).strip()[:300] if raw_topic else None)
    return {
        "current_state": lifecycle,
        "has_previous_proposal": isinstance(workflow, Mapping),
        "has_confirmed_booking": lifecycle == "booked",
        "course": course,
        "topic": topic,
    }
