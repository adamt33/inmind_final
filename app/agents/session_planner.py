"""Citation-grounded tutoring-session planning specialist."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.agents.retrieval_specialist import (
    CoursePilotMCPToolProvider,
    MCPToolLoader,
    retrieve_evidence_with_tools,
)
from app.agents.state import CoursePilotAgentState
from app.catalog import build_coursepilot_catalog
from app.core.config import get_settings
from app.observability import generation_usage_metadata, observe_current
from app.session_plan_context import session_plan_fingerprint

SESSION_PLANNER_PROMPT = (
    "Create a tutoring-session plan using only the supplied CoursePilot "
    "evidence. Do not answer unrelated academic questions, discover tutors, "
    "schedule bookings, or use outside knowledge. Every objective, key "
    "concept, agenda segment, and practice activity must cite one or more of "
    "the allowed source identifiers. The agenda must start at minute zero, "
    "have positive contiguous segments with no gaps or overlaps, and end "
    "exactly at the requested duration. Practice difficulty must be exactly "
    "introductory, intermediate, or advanced. Return only the structured output."
)
DEFAULT_SESSION_DURATION_MINUTES = 45
MIN_SESSION_DURATION_MINUTES = 15
MAX_SESSION_DURATION_MINUTES = 180
SESSION_PLAN_SCHEMA_VERSION = "1.0"

CANONICAL_COURSES: tuple[str, ...] = (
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
COURSE_ALIASES: dict[str, str] = {
    **{course.casefold(): course for course in CANONICAL_COURSES},
    "database": "Database Systems",
    "llms": "Large Language Models",
}

_PLAN_REQUEST_PATTERN = re.compile(
    r"(?i)(?:\b(?:create|make|prepare|build|draft|design|plan)\b.{0,45}"
    r"\b(?:plan|agenda|session|revision)\b|"
    r"\b(?:tutoring|study|revision)\s+(?:plan|session|agenda)\b|"
    r"\bi\s+want\s+to\s+study\b.{0,120}"
    r"\b(?:minutes?|hours?|session)\b)"
)
_MINUTE_PATTERN = re.compile(r"(?i)\b(\d{1,3})\s*[- ]?minutes?\b")
_HOUR_PATTERN = re.compile(
    r"(?i)\b(?:(\d{1,2})|one|an?)\s*[- ]?hours?\b|\bfor\s+one\s+hour\b"
)


class SessionPlanCitation(BaseModel):
    """Authoritative citation metadata copied from retrieved evidence."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=r"^S[1-5]$")
    course: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    citation_unit: str = Field(min_length=1)
    unit_number: int | str
    page_number: int | None = None


class Objective(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class KeyConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concept: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class AgendaSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_minute: int = Field(ge=0)
    end_minute: int = Field(gt=0)
    activity: str = Field(min_length=1)
    academic_focus: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class PracticeActivity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    difficulty: Literal["introductory", "intermediate", "advanced"]
    source_ids: list[str] = Field(min_length=1)


class SessionPlan(BaseModel):
    """Validated, checkpoint-safe grounded tutoring plan."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = SESSION_PLAN_SCHEMA_VERSION
    course: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    duration_minutes: int = Field(
        ge=MIN_SESSION_DURATION_MINUTES,
        le=MAX_SESSION_DURATION_MINUTES,
    )
    objectives: list[Objective] = Field(min_length=1)
    key_concepts: list[KeyConcept] = Field(min_length=1)
    agenda: list[AgendaSegment] = Field(min_length=1)
    practice_activities: list[PracticeActivity] = Field(min_length=1)
    citations: list[SessionPlanCitation] = Field(min_length=1, max_length=5)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_agenda_and_sources(self) -> "SessionPlan":
        if self.agenda[0].start_minute != 0:
            raise ValueError("agenda must start at minute zero")
        previous_end = 0
        for segment in self.agenda:
            if segment.start_minute != previous_end:
                raise ValueError("agenda must be contiguous")
            if segment.end_minute <= segment.start_minute:
                raise ValueError("agenda segments must have positive duration")
            previous_end = segment.end_minute
        if previous_end != self.duration_minutes:
            raise ValueError("agenda must end at the requested duration")

        allowed = {citation.source_id for citation in self.citations}
        if len(allowed) != len(self.citations):
            raise ValueError("plan citations must be unique")
        referenced: set[str] = set()
        grounded_items: Sequence[Any] = (
            *self.objectives,
            *self.key_concepts,
            *self.agenda,
            *self.practice_activities,
        )
        for item in grounded_items:
            source_ids = item.source_ids
            if len(source_ids) != len(set(source_ids)):
                raise ValueError("item source identifiers must be unique")
            if not set(source_ids).issubset(allowed):
                raise ValueError("plan contains an unsupported source identifier")
            referenced.update(source_ids)
        if referenced != allowed:
            raise ValueError("every returned citation must support the plan")
        return self


# Gemini wire models intentionally omit extra="forbid" because the provider
# rejects JSON schemas containing additionalProperties.
class ObjectiveWire(BaseModel):
    objective: str
    source_ids: list[str]


class KeyConceptWire(BaseModel):
    concept: str
    explanation: str
    source_ids: list[str]


class AgendaSegmentWire(BaseModel):
    start_minute: int
    end_minute: int
    activity: str
    academic_focus: str
    source_ids: list[str]


class PracticeActivityWire(BaseModel):
    title: str
    instruction: str
    difficulty: Literal["introductory", "intermediate", "advanced"]
    source_ids: list[str]


class SessionPlanWire(BaseModel):
    objectives: list[ObjectiveWire]
    key_concepts: list[KeyConceptWire]
    agenda: list[AgendaSegmentWire]
    practice_activities: list[PracticeActivityWire]
    limitations: list[str]


class SessionPlanGenerationRequest(BaseModel):
    """Bounded generation input used by injectable planner implementations."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    course: str
    topic: str
    duration_minutes: int
    question: str
    labelled_evidence: dict[str, dict[str, Any]]


SessionPlanGenerator = Callable[
    [SessionPlanGenerationRequest],
    Mapping[str, Any] | BaseModel | Awaitable[Mapping[str, Any] | BaseModel],
]
CatalogLoader = Callable[[], dict[str, Any]]


def is_session_planning_request(question: str) -> bool:
    """Recognize an explicit request for a study-session plan or agenda."""

    return bool(_PLAN_REQUEST_PATTERN.search(str(question or "")))


def normalize_session_course(value: str) -> str | None:
    """Resolve only exact canonical course labels and approved aliases."""

    cleaned = " ".join(str(value or "").strip().split())
    return COURSE_ALIASES.get(cleaned.casefold())


def resolve_exact_course_mention(
    value: str,
    *,
    allowed: set[str] | None = None,
) -> str | None:
    """Resolve one exact catalog course/alias mention without fuzzy guessing."""

    matches: list[tuple[int, str]] = []
    for alias, course in COURSE_ALIASES.items():
        if allowed is not None and course not in allowed:
            continue
        if re.search(rf"(?i)(?<!\w){re.escape(alias)}(?!\w)", value):
            matches.append((len(alias), course))
    if not matches:
        return None
    resolved = {course for _, course in matches}
    if len(resolved) != 1:
        return None
    course = next(iter(resolved))
    longest = max(length for length, matched in matches if matched == course)
    return course if longest else None


def _catalog_courses(loader: CatalogLoader) -> set[str]:
    catalog = loader()
    raw = catalog.get("courses") if isinstance(catalog, dict) else None
    return {
        resolved
        for item in raw or []
        if isinstance(item, str)
        and (resolved := normalize_session_course(item)) is not None
    }


def _course_in_question(question: str, allowed: set[str]) -> str | None:
    return resolve_exact_course_mention(question, allowed=allowed)


def _duration(question: str) -> int:
    minute_match = _MINUTE_PATTERN.search(question)
    if minute_match:
        value = int(minute_match.group(1))
    else:
        hour_match = _HOUR_PATTERN.search(question)
        if not hour_match:
            return DEFAULT_SESSION_DURATION_MINUTES
        token = hour_match.group(1)
        value = (int(token) if token else 1) * 60
    if not MIN_SESSION_DURATION_MINUTES <= value <= MAX_SESSION_DURATION_MINUTES:
        raise ValueError("Session duration must be between 15 and 180 minutes")
    return value


def _topic(question: str, course: str | None) -> str:
    cleaned = " ".join(question.strip().split())
    cleaned = re.sub(
        r"(?i)^.*?\b(?:plan|agenda|session)\s+(?:for|on|about|covering)\s+",
        "",
        cleaned,
        count=1,
    )
    cleaned = re.sub(r"(?i)^i\s+want\s+to\s+study\s+", "", cleaned)
    cleaned = re.sub(
        r"(?i)^.*?\b(?:tutoring|revision|study)\s+(?:plan|session|agenda)\s+(?:for|on|about)\s+",
        "",
        cleaned,
        count=1,
    )
    cleaned = _MINUTE_PATTERN.sub("", cleaned)
    cleaned = _HOUR_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"(?i)\bfor\s+(?:a|an|one|\d+)\s*$", "", cleaned)
    if course:
        aliases = [alias for alias, canonical in COURSE_ALIASES.items() if canonical == course]
        for alias in sorted(aliases, key=len, reverse=True):
            cleaned = re.sub(
                rf"(?i)\s+(?:in|for)\s+{re.escape(alias)}\b.*$",
                "",
                cleaned,
            )
    cleaned = cleaned.strip(" .,:;-â€“â€”")
    return cleaned[:300]


def resolve_session_request(
    state: CoursePilotAgentState,
    *,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> tuple[str | None, str, int]:
    """Resolve explicit/thread course, topic, and validated duration."""

    question = str(state.get("question") or "").strip()
    allowed = _catalog_courses(catalog_loader)
    concept = state.get("concept_explanation")
    concept = concept if isinstance(concept, Mapping) else {}
    previous = state.get("session_plan")
    previous = previous if isinstance(previous, Mapping) else {}
    exercises = state.get("exercise_set")
    exercises = exercises if isinstance(exercises, Mapping) else {}
    reference = str(state.get("artifact_reference") or "none")
    selected: Mapping[str, Any] = {
        "latest_concept": concept,
        "latest_session_plan": previous,
        "latest_exercise_set": exercises,
    }.get(reference, {})
    if reference != "none" and not selected:
        raise ValueError("The requested session-plan context is unavailable")
    interpreted_raw = str(state.get("interpreted_course") or "").strip()
    interpreted_course = (
        normalize_session_course(interpreted_raw) if interpreted_raw else None
    )
    explicit_raw = str(state.get("course") or "").strip()
    if explicit_raw:
        explicit_course = normalize_session_course(explicit_raw)
        if explicit_course not in allowed:
            raise ValueError("The selected course is not in the CoursePilot catalog")
    else:
        explicit_course = None
    selected_course = normalize_session_course(str(selected.get("course") or ""))
    course = interpreted_course or explicit_course or selected_course
    if course is None:
        course = _course_in_question(question, allowed)
    if course is None:
        course = normalize_session_course(str(previous.get("course") or ""))
        if course not in allowed:
            course = None
    topic = (
        str(state.get("interpreted_topic") or "").strip()
        or str(selected.get("topic") or "").strip()
        or _topic(question, course)
    )
    if not topic:
        raise ValueError("A specific tutoring topic is required")
    interpreted_duration = state.get("interpreted_duration_minutes")
    duration = (
        interpreted_duration
        if isinstance(interpreted_duration, int)
        and not isinstance(interpreted_duration, bool)
        and MIN_SESSION_DURATION_MINUTES
        <= interpreted_duration
        <= MAX_SESSION_DURATION_MINUTES
        else _duration(question)
    )
    return course, topic, duration


def _source_context(labelled: Mapping[str, Mapping[str, Any]]) -> str:
    return "\n\n".join(
        f"[{source_id}]\nContent: {item.get('text', '')}"
        for source_id, item in labelled.items()
    )


def generate_grounded_session_plan(
    request: SessionPlanGenerationRequest,
) -> Mapping[str, Any]:
    """Generate one structured plan with the existing Gemini client pattern."""

    settings = get_settings()
    api_key = settings.get_gemini_api_key()
    if not api_key:
        raise RuntimeError("Session planner model is unavailable")
    allowed = ", ".join(request.labelled_evidence)
    prompt = (
        f"{SESSION_PLANNER_PROMPT}\n\n"
        f"Course: {request.course}\nTopic: {request.topic}\n"
        f"Duration: {request.duration_minutes} minutes\n"
        f"Allowed source identifiers: {allowed}\n\n"
        f"CoursePilot evidence:\n{_source_context(request.labelled_evidence)}"
    )
    client = genai.Client(api_key=api_key)
    with observe_current(
        "model_generation",
        as_type="generation",
        model=settings.generation_model,
        metadata={
            "provider_name": "gemini",
            "model_name": settings.generation_model,
        },
    ) as observation:
        response = client.models.generate_content(
            model=settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SessionPlanWire,
            ),
        )
        observation.update(
            {**generation_usage_metadata(response), "outcome_category": "completed"}
        )
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        return parsed.model_dump()
    if isinstance(parsed, Mapping):
        return parsed
    text = getattr(response, "text", None)
    if isinstance(text, str):
        value = json.loads(text)
        if isinstance(value, Mapping):
            return value
    raise ValueError("Gemini returned no structured session plan")


def _citation(source_id: str, item: Mapping[str, Any]) -> SessionPlanCitation:
    return SessionPlanCitation(
        source_id=source_id,
        course=str(item.get("course") or ""),
        document_id=str(item.get("document_id") or ""),
        filename=str(item.get("filename") or ""),
        citation_unit=str(item.get("citation_unit") or "page"),
        unit_number=item.get(
            "authoritative_unit_number",
            item.get("unit_number", item.get("page_number")),
        ),
        page_number=item.get("page_number"),
    )


def _validated_plan(
    draft: Mapping[str, Any] | BaseModel,
    *,
    course: str,
    topic: str,
    duration: int,
    labelled: Mapping[str, Mapping[str, Any]],
) -> SessionPlan:
    value = draft.model_dump() if isinstance(draft, BaseModel) else dict(draft)
    references: list[str] = []
    for field in ("objectives", "key_concepts", "agenda", "practice_activities"):
        for item in value.get(field) or []:
            if isinstance(item, Mapping):
                for source_id in item.get("source_ids") or []:
                    if isinstance(source_id, str) and source_id not in references:
                        references.append(source_id)
    if not references or not set(references).issubset(labelled):
        raise ValueError("Session plan cited evidence outside the retrieved set")
    return SessionPlan.model_validate(
        {
            "schema_version": SESSION_PLAN_SCHEMA_VERSION,
            "course": course,
            "topic": topic,
            "duration_minutes": duration,
            "objectives": value.get("objectives"),
            "key_concepts": value.get("key_concepts"),
            "agenda": value.get("agenda"),
            "practice_activities": value.get("practice_activities"),
            "citations": [_citation(source_id, labelled[source_id]) for source_id in references],
            "limitations": value.get("limitations") or [],
        }
    )


def _legacy_format_session_plan(plan: SessionPlan) -> str:
    """Create the one complete, restorable visible rendering of a plan."""

    lines = [
        f"## Tutoring Plan: {plan.topic}",
        "",
        f"- **Course:** {plan.course}",
        f"- **Duration:** {plan.duration_minutes} minutes",
        "",
        "### Learning objectives",
    ]
    lines.extend(f"- {item.objective}" for item in plan.objectives)
    lines.extend(["", "### Key concepts"])
    lines.extend(
        f"- **{item.concept}:** {item.explanation}"
        for item in plan.key_concepts
    )
    lines.extend(["", "### Timed agenda"])
    lines.extend(
        f"- {item.start_minute}â€“{item.end_minute} min: {item.activity} â€” {item.academic_focus}"
        for item in plan.agenda
    )
    lines.extend(["", "Practice activities:"])
    lines.extend(f"- {item.title}: {item.instruction}" for item in plan.practice_activities)
    if plan.limitations:
        lines.extend(["", "Limitations:"])
        lines.extend(f"- {item}" for item in plan.limitations)
    return "\n".join(lines)


def format_session_plan_markdown(plan: SessionPlan) -> str:
    """Create the one complete, ASCII-safe visible rendering of a plan."""

    lines = [
        f"## Tutoring Plan: {plan.topic}",
        "",
        f"- **Course:** {plan.course}",
        f"- **Duration:** {plan.duration_minutes} minutes",
        "",
        "### Learning objectives",
    ]
    lines.extend(f"- {item.objective}" for item in plan.objectives)
    lines.extend(["", "### Key concepts"])
    lines.extend(
        f"- **{item.concept}:** {item.explanation}"
        for item in plan.key_concepts
    )
    lines.extend(["", "### Timed agenda"])
    lines.extend(
        f"- **{item.start_minute}-{item.end_minute} min:** "
        f"{item.activity} - {item.academic_focus}"
        for item in plan.agenda
    )
    lines.extend(["", "### Practice activities"])
    lines.extend(
        f"- **{item.title} ({item.difficulty}):** {item.instruction}"
        for item in plan.practice_activities
    )
    lines.extend(["", "### Sources"])
    lines.extend(
        f"- [{item.source_id}] {item.filename} - "
        f"{item.citation_unit.capitalize()} {item.unit_number}"
        for item in plan.citations
    )
    meaningful_limitations = [
        " ".join(item.split())
        for item in plan.limitations
        if " ".join(item.split()).casefold()
        not in {"", "none", "no limitations", "n/a", "not applicable"}
    ]
    if meaningful_limitations:
        lines.extend(["", "### Limitations"])
        lines.extend(f"- {item}" for item in meaningful_limitations)
    return "\n".join(lines)


def make_session_planner_specialist(
    tool_loader: MCPToolLoader | CoursePilotMCPToolProvider,
    *,
    generator: SessionPlanGenerator = generate_grounded_session_plan,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> Callable[[CoursePilotAgentState], Awaitable[CoursePilotAgentState]]:
    """Create the MCP-retrieval-only planner with injectable dependencies."""

    provider = (
        tool_loader
        if isinstance(tool_loader, CoursePilotMCPToolProvider)
        else CoursePilotMCPToolProvider(tool_loader)
    )

    async def session_planner_specialist(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        activity = [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "session_planner_specialist"},
        ]
        execution_trace = [
            *list(state.get("execution_trace") or []),
            "session_planner_specialist",
        ]
        try:
            course, topic, duration = resolve_session_request(
                state, catalog_loader=catalog_loader
            )
        except ValueError as error:
            return {
                "answer": f"I need a supported course and specific topic before I can create the plan. {error}",
                "status": "session_plan_clarification_required",
                "execution_trace": execution_trace,
                "activity": activity,
                "session_plan_created_this_turn": False,
            }

        try:
            tools = await provider.get_tools()
            result = await retrieve_evidence_with_tools(
                tools,
                question=str(state.get("question") or topic),
                course=course,
                document_id=None,
                top_k=5,
            )
            evidence = [item for item in result["evidence"] if isinstance(item, dict)]
            activity.append(
                {
                    "type": "tool",
                    "name": "retrieve_course_evidence",
                    "status": "completed",
                    "result_count": len(evidence),
                }
            )
            if not evidence:
                return {
                    "answer": "The CoursePilot materials did not provide enough evidence for a grounded plan. Please refine the topic or select a supported course.",
                    "status": "session_plan_insufficient_evidence",
                    "execution_trace": execution_trace,
                    "activity": activity,
                    "session_plan_created_this_turn": False,
                    "evidence": [],
                }
            evidence_courses = {
                normalize_session_course(str(item.get("course") or ""))
                for item in evidence
            }
            evidence_courses.discard(None)
            if course is None:
                if len(evidence_courses) != 1:
                    return {
                        "answer": "I found evidence in more than one course. Please select the course for this tutoring plan.",
                        "status": "session_plan_clarification_required",
                        "execution_trace": execution_trace,
                        "activity": activity,
                        "session_plan_created_this_turn": False,
                        "evidence": [],
                    }
                course = next(iter(evidence_courses))
            evidence = [
                item
                for item in evidence
                if normalize_session_course(str(item.get("course") or "")) == course
            ]
            if not evidence:
                return {
                    "answer": "The retrieved evidence did not match the selected course. Please refine the topic.",
                    "status": "session_plan_insufficient_evidence",
                    "execution_trace": execution_trace,
                    "activity": activity,
                    "session_plan_created_this_turn": False,
                    "evidence": [],
                }
            labelled = {f"S{index}": item for index, item in enumerate(evidence[:5], 1)}
            request = SessionPlanGenerationRequest(
                course=course,
                topic=topic,
                duration_minutes=duration,
                question=str(state.get("question") or ""),
                labelled_evidence=labelled,
            )
            proposed = generator(request)
            draft = await proposed if inspect.isawaitable(proposed) else proposed
            plan = _validated_plan(
                draft,
                course=course,
                topic=topic,
                duration=duration,
                labelled=labelled,
            )
            plan_value = plan.model_dump(mode="json")
            return {
                "course": course,
                "answer": format_session_plan_markdown(plan),
                "citations": [item.model_dump(mode="json") for item in plan.citations],
                "session_plan": plan_value,
                "session_plan_id": session_plan_fingerprint(plan),
                "session_plan_created_this_turn": True,
                "status": "session_plan_created",
                "retrieval_metadata": result["routing"],
                "evidence": [],
                "execution_trace": execution_trace,
                "activity": activity,
            }
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError):
            return {
                "answer": "CoursePilot could not validate a fully grounded session plan. Your previous valid plan, if any, remains unchanged.",
                "status": "session_plan_validation_error",
                "execution_trace": execution_trace,
                "activity": activity,
                "session_plan_created_this_turn": False,
                "evidence": [],
                "errors": [*list(state.get("errors") or []), "session_plan_validation_failed"],
            }
        except Exception:
            failed_activity = list(activity)
            if not any(item.get("type") == "tool" for item in failed_activity):
                failed_activity.append(
                    {"type": "tool", "name": "retrieve_course_evidence", "status": "failed"}
                )
            return {
                "answer": "CoursePilot could not create the grounded session plan safely. Your previous valid plan, if any, remains unchanged.",
                "status": "session_plan_error",
                "execution_trace": execution_trace,
                "activity": failed_activity,
                "session_plan_created_this_turn": False,
                "evidence": [],
                "errors": [*list(state.get("errors") or []), "session_planner_failed"],
            }

    return session_planner_specialist
