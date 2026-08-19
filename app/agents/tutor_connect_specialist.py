"""Narrow System A specialist for TutorConnect A2A delegation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid5
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from app.agents.state import CoursePilotAgentState
from app.catalog import build_coursepilot_catalog
from app.core.config import get_settings
from app.observability import observe_current
from app.session_plan_context import booking_plan_context
from app.tutor_connect_client import (
    TUTOR_CONNECT_CANONICAL_COURSES,
    TUTOR_CONNECT_COURSE_ALIASES,
    TutorConnectA2AClient,
    TutorConnectRemoteResult,
    TutorConnectRequest,
    TutorConnectUnavailable,
    normalize_tutor_course,
)

TUTOR_CONNECT_SPECIALIST_PROMPT = (
    "Delegate only explicit tutor-discovery requests to TutorConnect through "
    "A2A. Never teach, retrieve academic evidence, book sessions, send email, "
    "or invent tutor candidates. Accept only the validated versioned artifact "
    "and return safe synthetic option summaries."
)
SAFE_TUTOR_UNAVAILABLE = (
    "Tutoring options are temporarily unavailable. No tutor candidate was "
    "created or booked."
)
BOOKING_NOT_ENABLED = (
    "Tutor booking is not enabled yet. I can only show unconfirmed synthetic "
    "tutoring options in this demonstration."
)

_DISCOVERY_PATTERN = re.compile(
    r"(?i)(?:\bfind\b|\bconnect\b|\bshow\b|\bneed\b|\bwho\b|\blooking\b)"
    r".{0,100}\b(?:tutor|tutoring)\b|"
    r"\b(?:tutor|tutoring)\b.{0,100}"
    r"(?:\boption|\bhelp|\bavailable|\bfor me|\bcan teach)"
)
_BOOKING_PATTERN = re.compile(
    r"(?i)\b(?:book|schedule|confirm|cancel|reschedule)\b.{0,100}\btutor\b|"
    r"\btutor\b.{0,100}\b(?:tomorrow|book|schedule|confirm|cancel)\b"
)
_FOLLOWUP_PATTERN = re.compile(
    r"(?i)\b(?:prefer|available|availability|online|in[ -]person|minute|"
    r"duration|timezone|morning|afternoon|evening|weekday|weekend|session)\b"
)
_DURATION_PATTERN = re.compile(r"(?i)\b(1[5-9]|[2-9]\d|1[0-7]\d)\s*[- ]?minutes?\b")
_TIMEZONE_PATTERN = re.compile(r"\b[A-Za-z]+/[A-Za-z_+-]+\b")
_HELP_TOPIC_PATTERN = re.compile(
    r"(?i)\bhelp(?:\s+me)?\s+with\s+(.+?)(?=(?:\.\s|,?\s+i\s+prefer\b|$))"
)
_PLAN_REFERENCE_PATTERN = re.compile(
    r"(?i)\b(?:this|that|the|my|latest)\s+(?:grounded\s+)?"
    r"(?:session\s+)?plan\b"
)
_TOPIC_STOP_PATTERN = (
    r"(?=\s+(?:for\s+)?(?:a\s+)?\d+\s*[- ]?minutes?\b|"
    r"\s+(?:in\s+)?(?:the\s+)?(?:timezone\s+)?[A-Za-z]+/[A-Za-z_+-]+\b|"
    r"\s+(?:online|in[ -]person|morning|afternoon|evening)\b|[,.;]|$)"
)


class SessionPlanContextRequired(ValueError):
    """The user referenced a plan that is unavailable in this thread."""


def is_latest_plan_tutor_request(question: str) -> bool:
    """Recognize an explicit tutor request referring to the current plan."""

    return bool(
        re.search(r"(?i)\b(?:tutor|tutoring)\b", question)
        and _PLAN_REFERENCE_PATTERN.search(question)
    )


class TutorConnectClient(Protocol):
    async def find_tutoring_options(
        self,
        request: TutorConnectRequest,
        *,
        context_id: str | None = None,
    ) -> TutorConnectRemoteResult: ...


TutorConnectClientFactory = Callable[[], TutorConnectClient]
CatalogLoader = Callable[[], dict[str, Any]]


def is_tutor_discovery_request(question: str) -> bool:
    """Recognize an explicit tutor-discovery request, not academic tutoring."""

    return bool(_DISCOVERY_PATTERN.search(question))


def is_tutor_booking_request(question: str) -> bool:
    """Recognize unsupported booking-management intent safely."""

    return bool(_BOOKING_PATTERN.search(question))


def is_tutor_context_followup(
    question: str, *, has_tutor_context: bool
) -> bool:
    """Recognize a preference update only inside an established tutor thread."""

    return bool(has_tutor_context and _FOLLOWUP_PATTERN.search(question))


def tutor_context_id(thread_id: str) -> str:
    """Map one CoursePilot thread deterministically to one opaque A2A context."""

    return uuid5(NAMESPACE_URL, f"coursepilot:tutor-connect:{thread_id}").hex


def _student_session_id(thread_id: str) -> str:
    digest = hashlib.sha256(f"coursepilot:{thread_id}".encode()).hexdigest()
    return f"coursepilot-session-{digest[:24]}"


def tutor_student_session_id(thread_id: str) -> str:
    """Return the opaque System-A session identity for one graph thread."""

    return _student_session_id(thread_id)


def _config_thread_id(config: Mapping[str, Any] | None) -> str | None:
    configurable = config.get("configurable") if isinstance(config, Mapping) else None
    value = configurable.get("thread_id") if isinstance(configurable, Mapping) else None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _catalog_courses(catalog_loader: CatalogLoader) -> list[str]:
    catalog = catalog_loader()
    raw = catalog.get("courses") if isinstance(catalog, dict) else None
    courses = list(TUTOR_CONNECT_CANONICAL_COURSES)
    for item in raw or []:
        if not isinstance(item, str) or not item.strip():
            continue
        resolved = normalize_tutor_course(item) or " ".join(item.strip().split())
        if resolved not in courses:
            courses.append(resolved)
    return courses


def _course_from_question(question: str, courses: list[str]) -> str | None:
    candidates = {
        **{course.casefold(): course for course in courses},
        **TUTOR_CONNECT_COURSE_ALIASES,
    }
    for label in sorted(candidates, key=len, reverse=True):
        if re.search(rf"(?i)(?<!\w){re.escape(label)}(?!\w)", question):
            return candidates[label]
    return None


def _course_span(question: str, course: str) -> tuple[int, int] | None:
    """Locate an exact canonical course/alias span without fuzzy matching."""

    labels = {course}
    labels.update(
        alias
        for alias, resolved in TUTOR_CONNECT_COURSE_ALIASES.items()
        if resolved == course
    )
    matches = [
        match
        for label in sorted(labels, key=len, reverse=True)
        if (
            match := re.search(
                rf"(?i)(?<!\w){re.escape(label)}(?!\w)", question
            )
        )
    ]
    if not matches:
        return None
    selected = min(matches, key=lambda item: item.start())
    return selected.start(), selected.end()


def _timezone(question: str, previous: str | None) -> str:
    match = _TIMEZONE_PATTERN.search(question)
    candidate = match.group(0) if match else previous or "UTC"
    try:
        ZoneInfo(candidate)
    except ZoneInfoNotFoundError:
        return previous or "UTC"
    return candidate


def _topic(
    question: str,
    course: str,
    previous: str | None,
    interpreted: str | None = None,
) -> str:
    def valid(candidate: str) -> bool:
        return bool(
            candidate
            and normalize_tutor_course(candidate) != course
            and not re.fullmatch(
                r"(?i)(?:a\s+)?\d+\s*[- ]?minutes?(?:\s+session)?",
                candidate,
            )
            and not re.fullmatch(r"[A-Za-z]+/[A-Za-z_+-]+", candidate)
        )

    if interpreted:
        candidate = " ".join(interpreted.strip(" .,;:-").split())
        if valid(candidate):
            return candidate[:300]
    match = _HELP_TOPIC_PATTERN.search(question)
    if match:
        candidate = " ".join(match.group(1).strip(" .,").split())
        if valid(candidate):
            return candidate[:300]

    span = _course_span(question, course)
    if span is not None:
        before = question[: span[0]]
        after = question[span[1] :]
        before = re.sub(r"(?i)\s+(?:in|for)\s+(?:the\s+)?$", "", before)
        before_match = re.search(
            r"(?i)\b(?:tutor|tutoring(?:\s+options?)?)\b.*?"
            r"(?:\bfor\b|\bon\b|\babout\b|\bcover\b|\bwith\b)\s+"
            r"(?P<topic>.+)$",
            before,
        )
        if before_match:
            candidate = " ".join(
                before_match.group("topic").strip(" .,;:-").split()
            )
            if valid(candidate):
                return candidate[:300]
        direct_match = re.search(
            r"(?i)\b(?:can\s+)?tutor\s+(?P<topic>.+)$",
            before,
        )
        if direct_match:
            candidate = " ".join(
                direct_match.group("topic").strip(" .,;:-").split()
            )
            if valid(candidate):
                return candidate[:300]

        after_match = re.match(
            r"^\s*(?:course\s+)?(?:tutor(?:ing)?\s+)?"
            r"(?:who\s+can\s+)?(?:and|for|on|about|with|cover(?:ing)?)\s+"
            r"(?P<topic>.+?)"
            + _TOPIC_STOP_PATTERN,
            after,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if after_match:
            candidate = " ".join(
                after_match.group("topic").strip(" .,;:-").split()
            )
            if valid(candidate):
                return candidate[:300]
    if previous:
        return previous
    raise ValueError("A distinct academic topic is required for tutor discovery")


def build_tutor_request(
    state: CoursePilotAgentState,
    *,
    thread_id: str,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> TutorConnectRequest:
    """Build one strict request from current intent and prior safe tutor context."""

    question = str(state.get("question") or "").strip()
    previous = state.get("tutor_request")
    previous = previous if isinstance(previous, dict) else {}
    if is_latest_plan_tutor_request(question):
        raw_plan = state.get("session_plan")
        if not isinstance(raw_plan, Mapping):
            raise SessionPlanContextRequired(
                "A valid session plan is required in this conversation"
            )
        try:
            plan = booking_plan_context(raw_plan)
        except (TypeError, ValueError) as error:
            raise SessionPlanContextRequired(
                "The latest session plan is not valid"
            ) from error
        stored_plan_id = str(state.get("session_plan_id") or "").strip()
        if stored_plan_id and stored_plan_id != plan.plan_id:
            raise SessionPlanContextRequired(
                "The latest session plan identity does not match"
            )
        notes = "Online session preferred." if re.search(
            r"(?i)\bonline\b", question
        ) else None
        return TutorConnectRequest(
            student_session_id=_student_session_id(thread_id),
            course=plan.course,
            topic=plan.topic,
            grounded_learning_objectives=list(plan.objectives),
            duration_minutes=plan.duration_minutes,
            timezone=_timezone(question, None),
            scheduling_preferences={
                "preferred_days": [],
                "preferred_time_windows": [],
                "notes": notes,
            },
        )
    courses = _catalog_courses(catalog_loader)
    explicit_course = str(state.get("course") or "").strip()
    previous_course = str(previous.get("course") or "").strip()
    course = (
        normalize_tutor_course(explicit_course)
        or explicit_course
        or _course_from_question(question, courses)
        or normalize_tutor_course(previous_course)
        or previous_course
    )
    if not course:
        raise ValueError("A known course is required for tutor discovery")
    previous_topic = str(previous.get("topic") or "").strip() or None
    interpreted_topic = str(state.get("interpreted_topic") or "").strip() or None
    topic = _topic(question, course, previous_topic, interpreted_topic)
    if normalize_tutor_course(topic) == course:
        raise ValueError("A distinct academic topic is required for tutor discovery")
    duration_match = _DURATION_PATTERN.search(question)
    duration = (
        int(duration_match.group(1))
        if duration_match
        else int(previous.get("duration_minutes") or 60)
    )
    timezone = _timezone(
        question,
        str(previous.get("timezone") or "").strip() or None,
    )
    notes = []
    if re.search(r"(?i)\bonline\b", question):
        notes.append("Online session preferred.")
    preferences = {"preferred_days": [], "preferred_time_windows": [], "notes": " ".join(notes) or None}
    objectives = previous.get("grounded_learning_objectives")
    if not isinstance(objectives, list) or not objectives:
        objectives = [f"Receive tutoring support for {topic}."]
    return TutorConnectRequest(
        student_session_id=_student_session_id(thread_id),
        course=course,
        topic=topic,
        grounded_learning_objectives=objectives,
        duration_minutes=duration,
        timezone=timezone,
        scheduling_preferences=preferences,
    )


def _validate_result(
    result: TutorConnectRemoteResult,
    *,
    request: TutorConnectRequest,
    expected_context_id: str,
    max_candidates: int,
) -> None:
    artifact = result.artifact
    if (
        result.task_state != "TASK_STATE_COMPLETED"
        or artifact.artifact_status != "completed"
        or artifact.skill != "find_tutoring_options"
        or artifact.schema_version != "1.0"
        or result.task_id != artifact.task_id
        or result.context_id != artifact.context_id
        or result.context_id != expected_context_id
        or artifact.student_session_id != request.student_session_id
        or len(artifact.candidate_options) > max_candidates
    ):
        raise ValueError("TutorConnect returned an invalid completed artifact")


def _safe_options(
    result: TutorConnectRemoteResult,
    request: TutorConnectRequest,
) -> list[dict[str, Any]]:
    online = "online" in str(request.scheduling_preferences or {}).casefold()
    return [
        {
            "tutor_id": item.tutor_id,
            "tutor_display_name": item.tutor_display_name,
            "synthetic_identity": True,
            "tutor_specialism": item.tutor_specialism,
            "supported_course": item.supported_course,
            "supported_topic": item.supported_topic,
            "proposed_duration_minutes": item.proposed_duration_minutes,
            "tutoring_mode": "online" if online else "unspecified",
            "availability_status": item.availability_status,
            "availability_description": item.availability_description,
            "timezone": item.timezone,
            "match_reasons": list(item.match_reasons[:5]),
        }
        for item in result.artifact.candidate_options
    ]


def _format_options(options: list[dict[str, Any]]) -> str:
    """Present current tutor matches once without internal fixture labels."""

    if not options:
        return "TutorConnect found no matching tutoring options. No session was booked."
    lines = ["**Tutoring options**", ""]
    for option in options:
        reasons = "; ".join(option["match_reasons"]) or "Course/topic match"
        lines.extend(
            [
                f"- **{option['tutor_display_name']}** \N{EM DASH} {option['tutor_specialism']}",
                f"  - Course/topic: {option['supported_course']} / {option['supported_topic']}",
                f"  - Duration: {option['proposed_duration_minutes']} minutes",
                f"  - Fit: {reasons}",
            ]
        )
    return "\n".join(lines)


def make_tutor_connect_specialist(
    client_factory: TutorConnectClientFactory | None = None,
    *,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> Callable[[CoursePilotAgentState, RunnableConfig], Any]:
    """Create a lazy A2A-only specialist with injectable deterministic clients."""

    async def tutor_connect_specialist(
        state: CoursePilotAgentState,
        config: RunnableConfig,
    ) -> CoursePilotAgentState:
        activity = [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "tutor_connect_specialist"},
        ]
        question = str(state.get("question") or "")
        if is_tutor_booking_request(question):
            return {
                "answer": BOOKING_NOT_ENABLED,
                "tutor_options": [],
                "tutor_connect_status": "booking_not_enabled",
                "status": "answered",
                "execution_trace": [*list(state.get("execution_trace") or []), "tutor_connect_specialist"],
                "activity": activity,
            }
        thread_id = _config_thread_id(config)
        if thread_id is None:
            return {
                "answer": SAFE_TUTOR_UNAVAILABLE,
                "tutor_options": [],
                "tutor_connect_status": "failed",
                "tutor_connect_error": "thread_context_unavailable",
                "status": "tutor_connect_error",
                "activity": activity,
            }
        context_id = tutor_context_id(thread_id)
        try:
            request = build_tutor_request(
                state, thread_id=thread_id, catalog_loader=catalog_loader
            )
            request_plan_id = None
            if is_latest_plan_tutor_request(question):
                request_plan_id = booking_plan_context(
                    state["session_plan"]
                ).plan_id
            settings = get_settings()
            factory = client_factory or (
                lambda: TutorConnectA2AClient(
                    settings.tutor_connect_base_url,
                    timeout_seconds=settings.tutor_connect_timeout_seconds,
                )
            )
            with observe_current(
                "TutorConnect",
                as_type="tool",
                metadata={
                    "tool_name": "TutorConnect",
                    "operation_category": "tutor_discovery",
                    "active_course": request.course,
                    "request_sent": True,
                },
            ) as observation:
                result = await factory().find_tutoring_options(
                    request, context_id=context_id
                )
                observation.update(
                    {
                        "tool_status": "completed",
                        "candidate_count": len(result.artifact.candidate_options),
                    }
                )
            _validate_result(
                result,
                request=request,
                expected_context_id=context_id,
                max_candidates=settings.tutor_connect_max_candidates,
            )
            options = _safe_options(result, request)
            return {
                "tutor_request": request.model_dump(mode="json"),
                "tutor_request_plan_id": request_plan_id,
                "session_plan_id": (
                    request_plan_id or state.get("session_plan_id")
                ),
                "tutor_options": options,
                "scheduling_state": (
                    "tutor_selected" if options else "idle"
                ),
                "tutor_connect_status": "completed",
                "tutor_connect_error": None,
                "tutor_connect_task_id": result.task_id,
                "tutor_connect_context_id": result.context_id,
                "answer": _format_options(options),
                "citations": [],
                "status": "answered",
                "execution_trace": [*list(state.get("execution_trace") or []), "tutor_connect_specialist"],
                "activity": [
                    *activity,
                    {
                        "type": "a2a",
                        "name": "TutorConnect",
                        "status": "completed",
                        "result_count": len(options),
                    },
                ],
            }
        except SessionPlanContextRequired:
            return {
                "answer": (
                    "I cannot find a valid session plan in this conversation. "
                    "Please create a grounded session plan first, or identify "
                    "the course and topic for standalone tutor discovery."
                ),
                "citations": [],
                "tutor_connect_status": "plan_context_required",
                "tutor_connect_error": "session_plan_context_required",
                "status": "tutor_connect_clarification_required",
                "execution_trace": [
                    *list(state.get("execution_trace") or []),
                    "tutor_connect_specialist",
                ],
                "activity": activity,
            }
        except (TutorConnectUnavailable, ValidationError, ValueError):
            return {
                "answer": SAFE_TUTOR_UNAVAILABLE,
                "citations": [],
                "tutor_options": [],
                "tutor_connect_status": "failed",
                "tutor_connect_error": "tutor_connect_unavailable",
                "tutor_connect_context_id": context_id,
                "status": "tutor_connect_error",
                "execution_trace": [*list(state.get("execution_trace") or []), "tutor_connect_specialist"],
                "activity": [
                    *activity,
                    {"type": "a2a", "name": "TutorConnect", "status": "failed"},
                ],
            }

    return tutor_connect_specialist
