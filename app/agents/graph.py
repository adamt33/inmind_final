"""Validated LangGraph supervisor for the CoursePilot specialists."""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import json
import random
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Awaitable, Callable, Literal, Mapping, cast

from google import genai
from google.genai import types
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agents.answer_specialist import (
    AnswerGenerator,
    generate_answer_from_state,
    make_answer_specialist,
)
from app.agents.concept_explainer import (
    ConceptExplanationGenerator,
    generate_grounded_concept_explanation,
    is_concept_explanation_request,
    make_concept_explainer_specialist,
    resolve_concept_topic_from_question,
)
from app.agents.evidence_auditor import (
    CatalogLoader,
    EvidenceAuditor,
    GeminiEvidenceAuditor,
    after_evidence_audit,
    finish_partial_node,
    make_evidence_auditor_node,
    make_targeted_retrieval_node,
)
from app.agents.exercise_generator import (
    ExerciseSetGenerator,
    generate_grounded_exercise_set,
    make_exercise_generator_specialist,
)
from app.agents.evidence_mode import select_evidence_mode, visual_retry_request
from app.agents.guards import (
    InputClassifier,
    graceful_partial_response,
    input_guard_node,
    make_hybrid_input_guard_node,
    output_guard_node,
)
from app.agents.input_classifier import GeminiInputClassifier
from app.agents.intent_classifier_shadow import (
    ClassifierToolLoader,
    ShadowIntentClassifier,
    classifier_activity,
    load_intent_classifier_mcp_tool,
    should_bypass_classifier,
)
from app.agents.friendly_conversation import (
    detect_friendly_intent_from_state,
    friendly_conversation_node,
)
from app.agents.multimodal_answer_specialist import (
    AttachmentAwareVisualEvidencePreparer,
    CorpusVisualEvidencePreparer,
    MultimodalAnswerGenerator,
    VisualEvidencePreparer,
    generate_multimodal_answer_from_state,
    make_multimodal_answer_specialist,
)
from app.attachments import AttachmentRepository, requests_course_grounding
from app.agents.retrieval_specialist import (
    CoursePilotMCPToolProvider,
    MCPToolLoader,
    load_coursepilot_mcp_tools,
    make_retrieval_specialist,
)
from app.agents.state import (
    AcademicIntent,
    ArtifactReference,
    CompletionMode,
    CoursePilotAgentState,
    InterpretedDifficulty,
    SupervisorCompletionMode,
    RetrievalIntent,
)
from app.agents.scheduling_specialist import (
    SchedulingToolLoader,
    is_scheduling_request,
    load_scheduling_mcp_tools,
    make_scheduling_specialist,
)
from app.agents.scheduling_state import (
    SchedulingIntent,
    is_valid_scheduling_transition,
    normalize_scheduling_intent,
    safe_scheduling_context,
    scheduling_lifecycle,
)
from app.agents.session_planner import (
    CANONICAL_COURSES,
    SessionPlanGenerator,
    generate_grounded_session_plan,
    is_session_planning_request,
    make_session_planner_specialist,
    normalize_session_course,
    resolve_exact_course_mention,
)
from app.agents.tutor_connect_specialist import (
    TutorConnectClientFactory,
    build_tutor_request,
    is_tutor_booking_request,
    is_tutor_context_followup,
    is_tutor_discovery_request,
    make_tutor_connect_specialist,
)
from app.catalog import build_coursepilot_catalog
from app.core.config import get_settings
from app.knowledge_graph import normalize_retrieval_intent, validate_retrieval_scope
from app.observability import ObservationType, observe_current
from app.scheduling import BookingRepository, InMemoryBookingRepository

EVIDENCE_AUDITOR_ENABLED = False
ADOPTED_SUPERVISOR_ALLOWED_ROUTES = {
    "retrieval_specialist",
    "session_planner_specialist",
    "concept_explainer_specialist",
    "exercise_generator_specialist",
    "tutor_connect_specialist",
    "scheduling_specialist",
    "answer_specialist",
    "multimodal_answer_specialist",
    "FINISH",
}
SUPERVISOR_ALLOWED_ROUTES = {
    *ADOPTED_SUPERVISOR_ALLOWED_ROUTES,
    "evidence_auditor",
}
SUPERVISOR_COMPLETION_MODES = {
    "document_details_only",
    "evidence_only",
    "grounded_answer",
    "tutor_options",
    "scheduling",
    "session_plan",
    "concept_explanation",
    "exercise_generation",
}
MAX_SUPERVISOR_DECISIONS = 4
MAX_APPROVAL_SUMMARY_CHARACTERS = 160
MAX_APPROVAL_REASON_CHARACTERS = 240


def _safe_node_metadata(state: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only the observability allowlist from graph state."""

    evidence = state.get("evidence")
    citations = state.get("citations")
    attachment = state.get("attachment")
    metadata: dict[str, Any] = {
        "active_course": state.get("course") or state.get("interpreted_course"),
        "validated_intent": state.get("academic_intent"),
        "selected_route": state.get("next"),
        "completion_mode": state.get("completion_mode"),
        "evidence_mode": state.get("evidence_mode"),
        "retrieval_unit_count": len(evidence) if isinstance(evidence, list) else 0,
        "citation_count": len(citations) if isinstance(citations, list) else 0,
        "outcome_category": state.get("status"),
        "clarification_required": state.get("needs_clarification"),
    }
    if isinstance(attachment, Mapping):
        metadata.update(
            {
                "attachment_kind": attachment.get("media_type"),
                "validated_page_count": attachment.get("page_count"),
            }
        )
    visual_units = state.get("visual_units_used")
    if isinstance(visual_units, int) and not isinstance(visual_units, bool):
        metadata["visual_unit_count"] = visual_units
    if state.get("multimodal_reassessment_attempted") is True:
        metadata.update(
            {
                "reassessment_attempted": True,
                "reassessment_reason": state.get(
                    "multimodal_reassessment_reason"
                ),
                "additional_generation_count": 1,
                "reassessment_outcome": state.get(
                    "multimodal_reassessment_outcome"
                ),
                "reassessment_latency_ms": state.get(
                    "multimodal_reassessment_latency_ms"
                ),
                "prompt_token_count": state.get(
                    "multimodal_reassessment_prompt_tokens"
                ),
                "completion_token_count": state.get(
                    "multimodal_reassessment_completion_tokens"
                ),
                "total_token_count": state.get(
                    "multimodal_reassessment_total_tokens"
                ),
            }
        )
    return metadata


def _observed_node(
    name: str,
    node: Callable[..., Any],
    *,
    as_type: ObservationType,
) -> Callable[..., Awaitable[Any]]:
    """Wrap an actual LangGraph node without changing its return contract."""

    @functools.wraps(node)
    async def observed(
        state: CoursePilotAgentState, *args: Any, **kwargs: Any
    ) -> Any:
        with observe_current(
            name,
            as_type=as_type,
            metadata={**_safe_node_metadata(state), "specialist": name},
        ) as observation:
            try:
                value = node(state, *args, **kwargs)
                result = await value if inspect.isawaitable(value) else value
            except BaseException as error:
                observation.record_error(error)
                raise
            if isinstance(result, Mapping):
                observation.update(_safe_node_metadata(result))
            return result

    return observed
MAX_CONVERSATION_CONTEXT_MESSAGES = 6
MAX_CONVERSATION_MESSAGE_CHARACTERS = 600
SUPERVISOR_PROMPT = (
    "You are CoursePilot's tool-free routing supervisor. Never answer the "
    "user, retrieve evidence, call tools, or authorize side effects. Return "
    "only the requested structured decision. Choose retrieval_specialist then "
    "answer_specialist for ordinary grounded academic answers. When the safe "
    "state evidence_mode is hybrid, choose retrieval_specialist first and then "
    "multimodal_answer_specialist after evidence exists; choose "
    "concept_explainer_specialist for an explicit structured explanation; "
    "exercise_generator_specialist for exercises, problems, or quizzes; "
    "session_planner_specialist for a timed study plan; "
    "tutor_connect_specialist for tutor discovery; scheduling_specialist only "
    "for the existing validated scheduling workflow; and FINISH when the "
    "current task is complete or must safely clarify. FINISH is never valid "
    "for a complete new explanation, exercise, or plan request before its "
    "matching specialist has run. Preserve an existing completion mode and "
    "interpretation after a specialist has run. On the first decision for a "
    "user turn, extract one bounded intent, canonical course when explicit, a "
    "concise academic topic, exercise count, difficulty, duration, and an "
    "explicit reference to a same-thread artifact, and a selected slot number "
    "when scheduling text identifies one. Also classify retrieval_intent as "
    "single_hop for ordinary questions, within_course_multi_hop only when the "
    "question requires synthesis across sources in one explicit course, or "
    "explicit_cross_course_multi_hop only when it explicitly names multiple "
    "courses and asks to compare or connect them. Use null/none when absent. "
    "The topic is the shortest named academic subject, not the whole request: "
    "exclude task wording, course wording, count/duration/difficulty, and "
    "requested methods, properties, examples, or output constraints because "
    "the unchanged current question already carries those requirements. "
    "The current request overrides prior context. Use needs_clarification=true "
    "when required information is genuinely missing, an artifact is "
    "unavailable, or inputs conflict. Do not include email, slots, IDs, raw "
    "evidence, prompts, credentials, tool arguments, or reasoning. Detailed "
    "scheduling_intent remains separate and cannot approve Calendar or Gmail."
)
EVIDENCE_AUDITOR_SUPERVISOR_PROMPT = (
    "You are the CoursePilot routing supervisor. Route only; never answer, "
    "retrieve evidence, or call tools. On the initial decision, also select "
    "exactly one completion mode. Use document_details_only only when the "
    "user explicitly requests safe document metadata. Use evidence_only only "
    "when the user explicitly asks to retrieve, list, or show supporting "
    "evidence or sources without a synthesized answer. Use grounded_answer "
    "for normal CoursePilot questions. Use session_plan and select "
    "session_planner_specialist only for an explicit tutoring/study plan. "
    "Preserve any completion_mode already "
    "present in state. Select tutor_connect_specialist with tutor_options "
    "only for explicit tutor discovery or an established tutor-preference "
    "follow-up. When scheduling context is supplied, classify the optional "
    "scheduling_intent enum; use academic for course questions and clarify "
    "for ambiguity. Never approve or perform a scheduling side effect. "
    "Select retrieval_specialist when evidence is needed "
    "Select scheduling_specialist only for an established booking workflow. "
    "and absent. Evidence Auditor is a separate, tool-free specialist; select "
    "evidence_auditor only when grounded evidence was supplied directly and "
    "has not been audited. Select answer_specialist only when the evidence "
    "audit is sufficient, the completion mode is grounded_answer, and no "
    "grounded answer exists. For document_details_only or evidence_only, "
    "select FINISH after the retrieval specialist has created the "
    "deterministic final response. Select FINISH when an answer is ready, the "
    "task is unsupported, or no useful action remains. You may select only "
    "retrieval_specialist, session_planner_specialist, tutor_connect_specialist, scheduling_specialist, evidence_auditor, "
    "answer_specialist, or FINISH."
)

_TURN_REQUEST_FIELDS = {
    "question",
    "course",
    "document_id",
    "top_k",
    "response_language",
    "evidence_mode_override",
    "require_human_approval",
    "evidence",
    "retrieval_metadata",
    "attachment_id",
    "attachment",
}
_TURN_RESET_DEFAULTS: CoursePilotAgentState = {
    "question": "",
    "course": None,
    "document_id": None,
    "top_k": 5,
    "response_language": "auto",
    "evidence_mode": "text",
    "evidence_mode_override": None,
    "evidence_mode_reason": "default_text",
    "visual_units_used": 0,
    "attachment_id": None,
    "attachment": None,
    "attachment_visual_units": [],
    "attachment_course_grounding_required": False,
    "retrieval_attempted_this_turn": False,
    "retrieval_intent": "single_hop",
    "answer_specialist_completed_this_turn": False,
    "multimodal_answer_completed_this_turn": False,
    "multimodal_reassessment_attempted": False,
    "multimodal_reassessment_reason": "not_applicable",
    "multimodal_reassessment_outcome": "not_attempted",
    "multimodal_reassessment_latency_ms": None,
    "multimodal_reassessment_prompt_tokens": None,
    "multimodal_reassessment_completion_tokens": None,
    "multimodal_reassessment_total_tokens": None,
    "completion_mode": None,
    "academic_intent": None,
    "interpreted_course": None,
    "interpreted_topic": None,
    "exercise_count": None,
    "interpreted_difficulty": None,
    "interpreted_duration_minutes": None,
    "interpreted_slot_number": None,
    "artifact_reference": "none",
    "needs_clarification": False,
    "require_human_approval": False,
    "human_approval_status": None,
    "human_approval_reason": None,
    "human_approval_error_code": None,
    "route": "",
    "route_history": [],
    "execution_trace": [],
    "activity": [],
    "academic_diagnostics": [],
    "intent_classifier_advisory": None,
    "scheduling_intent": None,
    "session_plan_created_this_turn": False,
    "concept_explanation_created_this_turn": False,
    "concept_response_mode": "full_explanation",
    "exercise_set_created_this_turn": False,
    "supervisor_iterations": 0,
    "evidence": [],
    "retrieval_metadata": {},
    "tutor_connect_status": None,
    "tutor_connect_error": None,
    "tutor_connect_task_id": None,
    "evidence_audit": None,
    "evidence_audit_history": [],
    "requirement_plan": [],
    "requirement_plan_created": False,
    "requirement_plan_version": None,
    "recovery_attempts": 0,
    "missing_documents": [],
    "missing_aspects": [],
    "targeted_retrieval_performed": False,
    "targeted_retrieval_queries": [],
    "answer": "",
    "citations": [],
    "status": "pending",
    "input_guard_triggered": False,
    "input_classifier_enabled": False,
    "input_classifier_called": False,
    "input_classifier_label": None,
    "input_classifier_reason": None,
    "input_classifier_failed": False,
    "output_guard_triggered": False,
    "route_validation_failed": False,
    "iteration_limit_reached": False,
    "supervisor_error_type": None,
    "supervisor_error_code": None,
    "supervisor_error_message": None,
    "errors": [],
    "conversation_context": "",
    "turn_reset_required": False,
    "turn_input_fields": [],
}

SupervisorRouter = Callable[
    [CoursePilotAgentState],
    str | Mapping[str, Any] | Awaitable[str | Mapping[str, Any]],
]


def _clean_message_content(message: AnyMessage) -> str:
    """Return bounded plain text for conversational reference resolution."""

    content = message.content
    if not isinstance(content, str):
        content = str(content)
    return re.sub(r"\s+", " ", content).strip()[
        :MAX_CONVERSATION_MESSAGE_CHARACTERS
    ]


def _latest_user_message(messages: list[AnyMessage]) -> str | None:
    if messages and isinstance(messages[-1], HumanMessage):
        cleaned = _clean_message_content(messages[-1])
        return cleaned or None
    return None


def _conversation_context(
    messages: list[AnyMessage],
    current_question: str,
) -> str:
    """Format prior chat only; it is context, never authoritative evidence."""

    prior = list(messages)
    if (
        prior
        and isinstance(prior[-1], HumanMessage)
        and _clean_message_content(prior[-1]) == current_question
    ):
        prior.pop()
    lines = []
    for message in prior[-MAX_CONVERSATION_CONTEXT_MESSAGES:]:
        if isinstance(message, HumanMessage):
            role = "User"
        elif isinstance(message, AIMessage):
            role = "Assistant"
        else:
            continue
        content = _clean_message_content(message)
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _prepare_new_turn_state(
    state: CoursePilotAgentState,
) -> CoursePilotAgentState:
    """Create a clean turn update while leaving checkpointed messages intact."""

    incoming = dict(state)
    supplied_messages = list(incoming.pop("messages", []) or [])
    question = _latest_user_message(supplied_messages) or str(
        incoming.get("question") or ""
    ).strip()
    prepared = copy.deepcopy(_TURN_RESET_DEFAULTS)
    prepared.update(incoming)
    prepared.update(
        {
            "question": question,
            "course": incoming.get("course"),
            "document_id": incoming.get("document_id"),
            "top_k": int(incoming.get("top_k", 5)),
            "response_language": incoming.get(
                "response_language", "auto"
            ),
            "evidence_mode_override": incoming.get(
                "evidence_mode_override"
            ),
            "attachment_id": incoming.get("attachment_id"),
            "attachment": incoming.get("attachment"),
            "require_human_approval": bool(
                incoming.get("require_human_approval", False)
            ),
            "turn_reset_required": True,
            "turn_input_fields": sorted(
                _TURN_REQUEST_FIELDS.intersection(incoming)
                | {
                    "question",
                    "course",
                    "document_id",
                    "top_k",
                    "response_language",
                    "evidence_mode_override",
                    "attachment_id",
                    "attachment",
                    "require_human_approval",
                }
            ),
        }
    )
    if question:
        prepared["messages"] = [HumanMessage(content=question)]
    return cast(CoursePilotAgentState, prepared)


def initialize_turn_node(
    state: CoursePilotAgentState,
) -> CoursePilotAgentState:
    """Reset execution state once while retaining checkpointed chat messages."""

    messages = list(state.get("messages") or [])
    latest_message = _latest_user_message(messages)
    question = latest_message or str(state.get("question") or "").strip()
    update: CoursePilotAgentState = {}
    if state.get("turn_reset_required"):
        update = copy.deepcopy(_TURN_RESET_DEFAULTS)
        for field in state.get("turn_input_fields") or []:
            if field in _TURN_REQUEST_FIELDS and field in state:
                update[field] = state[field]  # type: ignore[literal-required]
    update.update(
        {
            "question": question,
            "conversation_context": _conversation_context(
                messages,
                question,
            ),
            "turn_reset_required": False,
            "turn_input_fields": [],
        }
    )
    evidence_mode, evidence_mode_reason = select_evidence_mode(
        question,
        override=state.get("evidence_mode_override"),
    )
    if state.get("attachment_id") and isinstance(state.get("attachment"), dict):
        evidence_mode = "hybrid"
        evidence_mode_reason = "uploaded_attachment"
    update.update(
        {
            "evidence_mode": evidence_mode,
            "evidence_mode_reason": evidence_mode_reason,
        }
    )
    if state.get("attachment_id") and isinstance(state.get("attachment"), dict):
        metadata = state["attachment"]
        update["activity"] = [
            {
                "type": "attachment",
                "name": "fresh_attachment",
                "status": "validated",
                "media_type": str(metadata.get("media_type") or ""),
                "page_count": metadata.get("page_count"),
                "result_count": 0,
            }
        ]
        update["attachment_course_grounding_required"] = requests_course_grounding(
            question
        )
    if update.get("evidence") or state.get("evidence"):
        update["retrieval_attempted_this_turn"] = True
    if question and not (
        messages
        and isinstance(messages[-1], HumanMessage)
        and _clean_message_content(messages[-1]) == question
    ):
        update["messages"] = [HumanMessage(content=question)]
    return update


def record_assistant_message_node(
    state: CoursePilotAgentState,
) -> CoursePilotAgentState:
    """Append the guarded user-facing answer and mark the turn complete."""

    answer = str(state.get("answer") or "").strip()
    update: CoursePilotAgentState = {
        "turn_reset_required": True,
        "turn_input_fields": [],
    }
    if answer:
        update["messages"] = [AIMessage(content=answer)]
    return update


SupervisorRoute = Literal[
    "retrieval_specialist",
    "session_planner_specialist",
    "concept_explainer_specialist",
    "exercise_generator_specialist",
    "tutor_connect_specialist",
    "scheduling_specialist",
    "evidence_auditor",
    "answer_specialist",
    "multimodal_answer_specialist",
    "FINISH",
]
CanonicalCourse = Literal[*CANONICAL_COURSES]


class SupervisorRouteOutput(BaseModel):
    """Provider-compatible structured output sent to Gemini."""

    route: SupervisorRoute
    completion_mode: SupervisorCompletionMode
    scheduling_intent: SchedulingIntent | None
    intent: AcademicIntent
    course: CanonicalCourse | None
    topic: str | None
    exercise_count: int | None
    difficulty: InterpretedDifficulty | None
    duration_minutes: int | None
    slot_number: int | None = None
    retrieval_intent: RetrievalIntent = "single_hop"
    artifact_reference: ArtifactReference
    needs_clarification: bool


class ValidatedSupervisorDecision(BaseModel):
    """Strict local validation; this schema is never sent to Gemini."""

    model_config = ConfigDict(extra="forbid")

    route: SupervisorRoute
    completion_mode: SupervisorCompletionMode
    scheduling_intent: SchedulingIntent | None = None
    intent: AcademicIntent
    course: CanonicalCourse | None = None
    topic: str | None = Field(default=None, min_length=1, max_length=300)
    exercise_count: int | None = Field(default=None, ge=1, le=8)
    difficulty: InterpretedDifficulty | None = None
    duration_minutes: int | None = Field(default=None, ge=15, le=180)
    slot_number: int | None = Field(default=None, ge=1, le=5)
    retrieval_intent: RetrievalIntent = "single_hop"
    artifact_reference: ArtifactReference = "none"
    needs_clarification: bool = False


_UNSAFE_TOPIC_PATTERN = re.compile(
    r"(?i)(?:[\w.+-]+@[\w.-]+\.[a-z]{2,}|api[_ -]?key|access[_ -]?token|"
    r"workflow[_ -]?id|provider[_ -]?id|tool[_ -]?arguments?|system[_ -]?prompt)"
)


def _validated_topic(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Supervisor topic must be text or null")
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        raise ValueError("Supervisor topic must not be blank")
    if len(cleaned) > 300 or _UNSAFE_TOPIC_PATTERN.search(cleaned):
        raise ValueError("Supervisor topic contained unsafe or oversized data")
    return cleaned


def _route_matches_academic_intent(
    route: str,
    intent: AcademicIntent,
) -> bool:
    allowed = {
        "academic_answer": {
            "retrieval_specialist",
            "evidence_auditor",
            "answer_specialist",
            "multimodal_answer_specialist",
            "FINISH",
        },
        "concept_explanation": {"concept_explainer_specialist", "FINISH"},
        "exercise_generation": {"exercise_generator_specialist", "FINISH"},
        "session_planning": {"session_planner_specialist", "FINISH"},
        "tutor_discovery": {"tutor_connect_specialist", "FINISH"},
        "scheduling": {"scheduling_specialist", "FINISH"},
        "clarify": {"FINISH"},
    }
    return route in allowed[intent]


def parse_supervisor_response(response: Any) -> dict[str, Any]:
    """Read and strictly validate the SDK's structured response."""

    response_text = getattr(response, "text", None)
    if isinstance(response_text, str) and response_text.strip():
        raw_output = json.loads(response_text)
    else:
        raw_output = getattr(response, "parsed", None)
    if isinstance(raw_output, BaseModel):
        raw_output = raw_output.model_dump()
    if not isinstance(raw_output, dict):
        raise ValueError("Gemini supervisor returned no structured route")
    candidate = dict(raw_output)
    raw_course = candidate.get("course")
    if raw_course is not None:
        if not isinstance(raw_course, str):
            raise ValueError("Gemini supervisor returned an invalid course")
        candidate["course"] = normalize_session_course(raw_course)
        if candidate["course"] is None:
            raise ValueError("Gemini supervisor returned an unknown course")
    candidate["topic"] = _validated_topic(candidate.get("topic"))
    try:
        decision = ValidatedSupervisorDecision.model_validate(candidate)
    except ValidationError as error:
        raise ValueError("Gemini supervisor returned invalid structured fields") from error
    result = decision.model_dump()
    if "slot_number" not in candidate:
        result.pop("slot_number", None)
    if "retrieval_intent" not in candidate:
        result.pop("retrieval_intent", None)
    if not _route_matches_academic_intent(decision.route, decision.intent):
        result.update(
            {
                "route": "FINISH",
                "intent": "clarify",
                "needs_clarification": True,
            }
        )
    return result


def safe_supervisor_diagnostic(error: Exception) -> dict[str, str]:
    """Return an allowlisted failure diagnostic without raw exception text."""

    error_type = type(error).__name__
    type_key = error_type.casefold()
    status_code = getattr(error, "status_code", None)
    raw_code = getattr(error, "code", None)
    numeric_code = status_code if isinstance(status_code, int) else raw_code
    if (
        "connect" in type_key
        or "protocol" in type_key
        or isinstance(error, (ConnectionError, PermissionError))
    ):
        code = "connection_error"
        message = "Gemini supervisor connection failed."
    elif numeric_code in {401, 403} or "auth" in type_key:
        code = "authentication_error"
        message = "Gemini supervisor authentication failed."
    elif numeric_code == 429 or "quota" in type_key or "resourceexhausted" in type_key:
        code = "quota_error"
        message = "Gemini supervisor quota was unavailable."
    elif numeric_code == 404 or "notfound" in type_key:
        code = "model_unavailable"
        message = "The configured Gemini supervisor model was unavailable."
    elif isinstance(error, (json.JSONDecodeError, ValueError)):
        code = "response_parse_error"
        message = "Gemini supervisor returned an invalid structured response."
    elif isinstance(error, RuntimeError) and "unavailable" in str(error).casefold():
        code = "configuration_error"
        message = "Gemini supervisor configuration was unavailable."
    else:
        code = "router_error"
        message = "Gemini supervisor request failed."
    return {
        "supervisor_error_type": error_type,
        "supervisor_error_code": code,
        "supervisor_error_message": message,
    }


def _supervisor_status_code(error: Exception) -> int | None:
    """Read an HTTP status without retaining provider exception content."""

    for candidate in (
        getattr(error, "status_code", None),
        getattr(error, "code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(candidate, int):
            return candidate
        if isinstance(candidate, str) and candidate.isdigit():
            return int(candidate)
    return None


def is_retryable_supervisor_error(error: Exception) -> bool:
    """Return whether one provider failure is safe to retry technically."""

    status_code = _supervisor_status_code(error)
    if status_code == 429 or (status_code is not None and 500 <= status_code <= 599):
        return True
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    type_name = type(error).__name__.casefold()
    return any(
        marker in type_name
        for marker in (
            "connection",
            "connecterror",
            "network",
            "protocol",
            "resourceexhausted",
            "serviceunavailable",
            "timeout",
            "transport",
        )
    )


def provider_retry_after_seconds(error: Exception) -> float | None:
    """Extract documented retry metadata without exposing provider details."""

    headers = getattr(getattr(error, "response", None), "headers", None)
    value = headers.get("Retry-After") if isinstance(headers, Mapping) else None
    if value is not None:
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(value))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(
                    0.0,
                    (retry_at - datetime.now(timezone.utc)).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                pass
    metadata = getattr(error, "retry_delay", None)
    if metadata is None:
        metadata = getattr(error, "retry_after", None)
    if isinstance(metadata, (int, float)) and not isinstance(metadata, bool):
        return max(0.0, float(metadata))
    seconds = getattr(metadata, "seconds", None)
    nanos = getattr(metadata, "nanos", None)
    if isinstance(seconds, (int, float)):
        extra = float(nanos) / 1_000_000_000 if isinstance(nanos, int) else 0.0
        return max(0.0, float(seconds) + extra)
    return None


def _response_token_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage_metadata", None)
    fields = {
        "prompt_tokens": "prompt_token_count",
        "completion_tokens": "candidates_token_count",
        "total_tokens": "total_token_count",
    }
    result: dict[str, int] = {}
    for output_name, provider_name in fields.items():
        value = getattr(usage, provider_name, None)
        if isinstance(value, int) and value >= 0:
            result[output_name] = value
    return result


def _safe_artifact_summary(value: Any) -> dict[str, Any] | None:
    """Expose only academic reference fields needed by the tool-free router."""

    if not isinstance(value, Mapping):
        return None
    allowed = {
        "course",
        "topic",
        "duration_minutes",
        "requested_difficulty",
    }
    summary = {key: value.get(key) for key in allowed if value.get(key) is not None}
    exercises = value.get("exercises")
    if isinstance(exercises, list):
        summary["exercise_count"] = len(exercises)
    return summary or None


def _intent_from_route(
    route: str,
    completion_mode: CompletionMode,
    raw_intent: Any,
) -> AcademicIntent:
    allowed = {
        "academic_answer",
        "concept_explanation",
        "exercise_generation",
        "session_planning",
        "tutor_discovery",
        "scheduling",
        "clarify",
    }
    cleaned = str(raw_intent or "").strip().casefold()
    if cleaned in allowed:
        return cast(AcademicIntent, cleaned)
    by_mode: dict[str, AcademicIntent] = {
        "concept_explanation": "concept_explanation",
        "exercise_generation": "exercise_generation",
        "session_plan": "session_planning",
        "tutor_options": "tutor_discovery",
        "scheduling": "scheduling",
    }
    if route == "FINISH" and completion_mode == "grounded_answer":
        return "academic_answer"
    return by_mode.get(completion_mode, "academic_answer")


def _validated_optional_int(value: Any, *, minimum: int, maximum: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Supervisor numeric field must be an integer or null")
    if not minimum <= value <= maximum:
        raise ValueError("Supervisor numeric field was outside its allowed range")
    return value


def _artifact_available(state: CoursePilotAgentState, reference: str) -> bool:
    field = {
        "latest_concept": "concept_explanation",
        "latest_session_plan": "session_plan",
        "latest_exercise_set": "exercise_set",
    }.get(reference)
    return reference == "none" or bool(field and isinstance(state.get(field), Mapping))


_SLOT_WORD_NUMBERS = {
    "one": 1,
    "first": 1,
    "two": 2,
    "second": 2,
    "three": 3,
    "third": 3,
    "four": 4,
    "fourth": 4,
    "five": 5,
    "fifth": 5,
}


def _selected_slot_number(question: str) -> int | None:
    numbered = re.search(r"(?i)\b(?:slot|option|time)\s*#?\s*([1-5])\b", question)
    if numbered:
        return int(numbered.group(1))
    tokens = re.findall(r"[a-z]+", question.casefold())
    if not {"slot", "option", "time"}.intersection(tokens):
        return None
    for token in tokens:
        if token in _SLOT_WORD_NUMBERS:
            return _SLOT_WORD_NUMBERS[token]
    return None


def _deterministic_scheduling_decision(
    state: CoursePilotAgentState,
    question: str,
) -> dict[str, Any] | None:
    """Return a strict lifecycle decision for structurally explicit steps."""

    lifecycle = scheduling_lifecycle(state)
    if not is_scheduling_request(
        question,
        has_context=bool(state.get("tutor_options") or state.get("booking_workflow")),
        awaiting_email=isinstance(state.get("booking_draft"), dict),
    ):
        return None
    slot_number = _selected_slot_number(question)
    has_email = bool(re.search(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b", question))
    tokens = set(re.findall(r"[a-z]+", question.casefold()))
    intent: SchedulingIntent | None = None
    if lifecycle == "tutor_selected":
        intent = "list_slots"
    elif lifecycle == "slots_offered" and slot_number is not None:
        intent = "propose_booking" if has_email else "select_slot"
    elif lifecycle == "awaiting_email" and has_email:
        intent = "provide_email"
    elif lifecycle == "booked":
        if tokens & {"cancel", "delete"}:
            intent = "cancel_existing_booking"
        elif tokens & {"change", "move", "reschedule", "update"}:
            intent = "modify_booking"
    return {
        "route": "scheduling_specialist",
        "completion_mode": "scheduling",
        "scheduling_intent": intent,
        "slot_number": slot_number,
    }


def _interpretation_needs_clarification(
    *,
    intent: AcademicIntent,
    course: str | None,
    topic: str | None,
    artifact_reference: ArtifactReference,
    requested: bool,
    enforce_required_fields: bool,
    state: CoursePilotAgentState,
) -> bool:
    if not _artifact_available(state, artifact_reference):
        return True
    if intent in {"concept_explanation", "exercise_generation", "session_planning"}:
        if artifact_reference != "none":
            return False
        if enforce_required_fields:
            return course is None or topic is None
        return False
    if intent == "clarify":
        return True
    return requested


class GeminiSupervisorRouter:
    """Gemini router with no tools and no answering or retrieval capability."""

    def __init__(
        self,
        *,
        enable_evidence_auditor: bool = EVIDENCE_AUDITOR_ENABLED,
        max_technical_retries: int = 1,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        random_uniform: Callable[[float, float], float] = random.uniform,
        before_provider_request: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if max_technical_retries not in {0, 1}:
            raise ValueError("Supervisor permits at most one technical retry")
        if retry_base_seconds < 0 or retry_max_seconds <= 0:
            raise ValueError("Supervisor retry timing must be nonnegative and bounded")
        self.enable_evidence_auditor = enable_evidence_auditor
        self.allowed_routes = frozenset(
            SUPERVISOR_ALLOWED_ROUTES
            if enable_evidence_auditor
            else ADOPTED_SUPERVISOR_ALLOWED_ROUTES
        )
        self.prompt = (
            EVIDENCE_AUDITOR_SUPERVISOR_PROMPT
            if enable_evidence_auditor
            else SUPERVISOR_PROMPT
        )
        self.max_technical_retries = max_technical_retries
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self._sleep = sleep
        self._random_uniform = random_uniform
        self._before_provider_request = before_provider_request
        self.logical_action_count = 0
        self.provider_request_count = 0
        self.technical_retry_count = 0
        self.successful_decision_count = 0
        self.exhausted_technical_failure_count = 0
        self.rate_limit_wait_seconds = 0.0
        self.retry_wait_seconds = 0.0
        self.token_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self.sanitized_failure_categories: list[str] = []

    def _successful(self, result: dict[str, Any]) -> dict[str, Any]:
        self.successful_decision_count += 1
        return result

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return safe aggregate call accounting for evaluation diagnostics."""

        return {
            "logical_supervisor_actions": self.logical_action_count,
            "provider_requests": self.provider_request_count,
            "technical_retries": self.technical_retry_count,
            "successful_decisions": self.successful_decision_count,
            "exhausted_technical_failures": self.exhausted_technical_failure_count,
            "rate_limit_wait_seconds": self.rate_limit_wait_seconds,
            "retry_wait_seconds": self.retry_wait_seconds,
            "token_usage": dict(self.token_usage),
            "sanitized_failure_categories": list(
                self.sanitized_failure_categories
            ),
        }

    async def __call__(self, state: CoursePilotAgentState) -> dict[str, Any]:
        self.logical_action_count += 1
        question = str(state.get("question") or "")
        scheduling_context = safe_scheduling_context(state)
        completion_mode = state.get("completion_mode")
        evidence_mode = state.get("evidence_mode")
        if completion_mode == "grounded_answer":
            if evidence_mode == "hybrid":
                if state.get("multimodal_answer_completed_this_turn"):
                    return self._successful(
                        {"route": "FINISH", "completion_mode": "grounded_answer"}
                    )
                if state.get("retrieval_attempted_this_turn"):
                    return self._successful(
                        {
                            "route": (
                                "multimodal_answer_specialist"
                                if bool(state.get("evidence"))
                                else "FINISH"
                            ),
                            "completion_mode": "grounded_answer",
                        }
                    )
            else:
                if state.get("answer_specialist_completed_this_turn"):
                    return self._successful(
                        {"route": "FINISH", "completion_mode": "grounded_answer"}
                    )
                if state.get("retrieval_attempted_this_turn"):
                    return self._successful(
                        {
                            "route": (
                                "answer_specialist"
                                if bool(state.get("evidence"))
                                else "FINISH"
                            ),
                            "completion_mode": "grounded_answer",
                        }
                    )
        if (
            completion_mode in {"document_details_only", "evidence_only"}
            and state.get("retrieval_attempted_this_turn")
        ):
            return self._successful(
                {"route": "FINISH", "completion_mode": completion_mode}
            )
        execution_trace = set(state.get("execution_trace") or [])
        if (
            completion_mode == "exercise_generation"
            and "exercise_generator_specialist" in execution_trace
        ):
            return self._successful({
                "route": "FINISH",
                "completion_mode": "exercise_generation",
            })
        if (
            completion_mode == "session_plan"
            and "session_planner_specialist" in execution_trace
        ):
            return self._successful(
                {"route": "FINISH", "completion_mode": "session_plan"}
            )
        if (
            completion_mode == "concept_explanation"
            and "concept_explainer_specialist" in execution_trace
        ):
            return self._successful({
                "route": "FINISH",
                "completion_mode": "concept_explanation",
            })
        if (
            completion_mode == "scheduling"
            and str(state.get("answer") or "").strip()
        ):
            return self._successful(
                {"route": "FINISH", "completion_mode": "scheduling"}
            )
        if (
            completion_mode == "tutor_options"
            and str(state.get("answer") or "").strip()
        ):
            return self._successful({
                "route": "FINISH",
                "completion_mode": "tutor_options",
            })
        scheduling_decision = _deterministic_scheduling_decision(state, question)
        if scheduling_decision is not None:
            return self._successful(scheduling_decision)
        if (
            is_tutor_discovery_request(question)
            or is_tutor_booking_request(question)
            or is_tutor_context_followup(
                question,
                has_tutor_context=isinstance(state.get("tutor_request"), dict),
            )
        ):
            try:
                tutor_request = build_tutor_request(
                    state,
                    thread_id="supervisor-contract-validation",
                )
            except (TypeError, ValueError):
                # The deterministic route is safe only when it can also
                # preserve the strict A2A fields.  Otherwise the existing
                # supervisor interpretation call extracts the missing topic
                # or requests clarification; no second model call is added.
                pass
            else:
                return self._successful({
                    "route": "tutor_connect_specialist",
                    "completion_mode": "tutor_options",
                    "scheduling_intent": "tutor_discovery",
                    "intent": "tutor_discovery",
                    "course": tutor_request.course,
                    "topic": tutor_request.topic,
                    "duration_minutes": tutor_request.duration_minutes,
                    "artifact_reference": "none",
                    "needs_clarification": False,
                })
        settings = get_settings()
        api_key = settings.get_gemini_api_key()
        if not api_key:
            raise RuntimeError("Supervisor model is unavailable")
        summary = {
            "question": state.get("question", ""),
            "selected_course": state.get("course"),
            "evidence_mode": state.get("evidence_mode", "text"),
            "conversation_context": (
                state.get("conversation_context", "")
                if scheduling_context["current_state"] == "idle"
                else ""
            ),
            "conversation_context_is_evidence": False,
            "scheduling_context": scheduling_context,
            "has_evidence": bool(state.get("evidence")),
            "has_document_details": bool(
                (state.get("retrieval_metadata") or {}).get(
                    "document_details"
                )
            ),
            "has_answer": bool(str(state.get("answer") or "").strip()),
            "has_session_plan": isinstance(state.get("session_plan"), dict),
            "latest_session_plan": _safe_artifact_summary(
                state.get("session_plan")
            ),
            "has_concept_explanation": isinstance(
                state.get("concept_explanation"), dict
            ),
            "latest_concept": _safe_artifact_summary(
                state.get("concept_explanation")
            ),
            "has_exercise_set": isinstance(state.get("exercise_set"), dict),
            "latest_exercise_set": _safe_artifact_summary(
                state.get("exercise_set")
            ),
            "has_tutor_context": isinstance(
                state.get("tutor_request"), dict
            ),
            "has_tutor_options": bool(state.get("tutor_options")),
            "tutor_connect_status": state.get("tutor_connect_status"),
            "evidence_audit_sufficient": bool(
                (state.get("evidence_audit") or {}).get("sufficient")
            ),
            "status": state.get("status", "pending"),
            "completion_mode": state.get("completion_mode"),
            "interpreted_intent": state.get("academic_intent"),
            "interpreted_course": state.get("interpreted_course"),
            "interpreted_topic": state.get("interpreted_topic"),
            "interpreted_exercise_count": state.get("exercise_count"),
            "interpreted_difficulty": state.get("interpreted_difficulty"),
            "interpreted_duration_minutes": state.get(
                "interpreted_duration_minutes"
            ),
            "interpreted_slot_number": state.get("interpreted_slot_number"),
            "retrieval_intent": state.get("retrieval_intent", "single_hop"),
            "supervisor_decisions": state.get("supervisor_iterations", 0),
        }

        def call_model() -> Any:
            client = genai.Client(api_key=api_key)
            return client.models.generate_content(
                model=settings.generation_model,
                contents=(
                    f"{self.prompt}\n\n"
                    f"State summary:\n{json.dumps(summary, ensure_ascii=False)}"
                ),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SupervisorRouteOutput,
                ),
            )

        response = None
        for attempt in range(self.max_technical_retries + 1):
            if self._before_provider_request is not None:
                await self._before_provider_request()
            self.provider_request_count += 1
            try:
                response = await asyncio.to_thread(call_model)
                break
            except Exception as error:
                diagnostic = safe_supervisor_diagnostic(error)
                category = diagnostic["supervisor_error_code"]
                retryable = is_retryable_supervisor_error(error)
                if retryable and attempt < self.max_technical_retries:
                    self.technical_retry_count += 1
                    supplied_delay = provider_retry_after_seconds(error)
                    if supplied_delay is not None:
                        delay = min(supplied_delay, self.retry_max_seconds)
                        self.rate_limit_wait_seconds += delay
                    else:
                        exponential = min(
                            self.retry_max_seconds,
                            self.retry_base_seconds * (2**attempt),
                        )
                        delay = min(
                            self.retry_max_seconds,
                            exponential + self._random_uniform(0.0, exponential * 0.25),
                        )
                    self.retry_wait_seconds += delay
                    await self._sleep(delay)
                    continue
                self.sanitized_failure_categories.append(category)
                if retryable:
                    self.exhausted_technical_failure_count += 1
                raise
        if response is None:
            raise RuntimeError("Supervisor provider response was unavailable")
        for name, value in _response_token_usage(response).items():
            self.token_usage[name] += value
        result = parse_supervisor_response(response)
        supplied_course = normalize_session_course(str(state.get("course") or ""))
        mentioned_course = resolve_exact_course_mention(question)
        is_visual_retry = bool(
            state.get("evidence_mode") == "hybrid"
            and visual_retry_request(question)
        )
        prior_course = (
            normalize_session_course(str(state.get("last_academic_course") or ""))
            if is_visual_retry
            else None
        )
        fallback_course = supplied_course or mentioned_course or prior_course
        interpreted_course = result.get("course")
        if (
            supplied_course is not None
            and mentioned_course is not None
            and supplied_course != mentioned_course
        ):
            result.update(
                {
                    "route": "FINISH",
                    "intent": "clarify",
                    "needs_clarification": True,
                }
            )
        elif interpreted_course is None:
            result["course"] = fallback_course
        elif fallback_course is not None and interpreted_course != fallback_course:
            result.update(
                {
                    "route": "FINISH",
                    "intent": "clarify",
                    "needs_clarification": True,
                }
            )
        if is_visual_retry:
            if not result.get("topic") and state.get("last_academic_topic"):
                result["topic"] = state["last_academic_topic"]
            if result.get("course") and result.get("topic"):
                result["needs_clarification"] = False
        return self._successful(result)


def make_supervisor_node(
    router: SupervisorRouter,
    *,
    knowledge_graph_enabled: bool = False,
    intent_classifier_shadow: ShadowIntentClassifier | None = None,
) -> Callable[[CoursePilotAgentState], Awaitable[CoursePilotAgentState]]:
    """Create a routing-only supervisor node with an injected router."""

    async def supervisor(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        iterations = int(state.get("supervisor_iterations") or 0)
        if iterations >= MAX_SUPERVISOR_DECISIONS:
            return {
                "route": "FINISH",
                "iteration_limit_reached": True,
                "answer": state.get("answer")
                or graceful_partial_response(state, "iteration_limit"),
                "status": state.get("status", "partial"),
            }
        diagnostic: dict[str, str] = {}
        academic_intent = state.get("academic_intent")
        interpreted_course = state.get("interpreted_course")
        interpreted_topic = state.get("interpreted_topic")
        exercise_count = state.get("exercise_count")
        interpreted_difficulty = state.get("interpreted_difficulty")
        interpreted_duration = state.get("interpreted_duration_minutes")
        interpreted_slot_number = state.get("interpreted_slot_number")
        retrieval_intent = normalize_retrieval_intent(
            state.get("retrieval_intent", "single_hop")
        ) or "single_hop"
        artifact_reference = state.get("artifact_reference", "none")
        needs_clarification = bool(state.get("needs_clarification", False))
        classifier_update: CoursePilotAgentState = {}
        if (
            iterations == 0
            and intent_classifier_shadow is not None
            and not should_bypass_classifier(state)
        ):
            try:
                advisory = await intent_classifier_shadow(state)
                classifier_update = {
                    "intent_classifier_advisory": advisory.model_dump(
                        mode="json"
                    ),
                    "activity": [
                        *list(state.get("activity") or []),
                        classifier_activity(advisory),
                    ],
                }
            except Exception:
                # Advisory failure must never change or block Gemini routing.
                classifier_update = {
                    "intent_classifier_advisory": None,
                }
        try:
            proposed = router(state)
            decision = (
                await proposed if inspect.isawaitable(proposed) else proposed
            )
            if isinstance(decision, Mapping):
                route_text = str(decision.get("route") or "")
                proposed_mode = decision.get("completion_mode")
                raw_scheduling_intent = decision.get("scheduling_intent")
                raw_academic_intent = decision.get("intent")
            else:
                route_text = str(decision)
                proposed_mode = None
                raw_scheduling_intent = None
                raw_academic_intent = None
            existing_mode = _normalized_completion_mode(
                state.get("completion_mode")
            )
            completion_mode = (
                existing_mode
                or _normalized_completion_mode(proposed_mode)
                or "grounded_answer"
            )
            errors = list(state.get("errors") or [])
            scheduling_intent = normalize_scheduling_intent(
                raw_scheduling_intent
            )
            if raw_scheduling_intent is not None and scheduling_intent is None:
                scheduling_intent = "clarify"
                errors.append("invalid_supervisor_scheduling_intent")
            if iterations == 0:
                academic_intent = _intent_from_route(
                    route_text,
                    completion_mode,
                    raw_academic_intent,
                )
                raw_course = decision.get("course") if isinstance(decision, Mapping) else None
                if raw_course is not None:
                    interpreted_course = normalize_session_course(str(raw_course))
                    if interpreted_course is None:
                        raise ValueError("Supervisor selected an unknown course")
                else:
                    interpreted_course = (
                        normalize_session_course(str(state.get("course") or ""))
                        or resolve_exact_course_mention(str(state.get("question") or ""))
                    )
                interpreted_topic = _validated_topic(
                    decision.get("topic") if isinstance(decision, Mapping) else None
                )
                explicit_concept_request = bool(
                    raw_academic_intent is not None
                    and is_concept_explanation_request(
                        str(state.get("question") or ""),
                        has_context=isinstance(
                            state.get("concept_explanation"), dict
                        ),
                    )
                )
                validated_concept_contract = bool(
                    raw_academic_intent == "concept_explanation"
                    and interpreted_course is not None
                    and interpreted_topic is not None
                )
                explicit_visual_contract = bool(
                    state.get("evidence_mode") == "hybrid"
                    and academic_intent
                    in {"academic_answer", "concept_explanation", "clarify"}
                )
                concept_topic_recovered = False
                if (
                    explicit_concept_request
                    and not explicit_visual_contract
                    and interpreted_topic is None
                ):
                    recovered_topic = resolve_concept_topic_from_question(
                        str(state.get("question") or "")
                    )
                    if recovered_topic:
                        interpreted_topic = _validated_topic(recovered_topic)
                        concept_topic_recovered = True
                concept_contract_recovered = bool(
                    not explicit_visual_contract
                    and (
                        validated_concept_contract
                        or (
                            explicit_concept_request
                            and interpreted_course is not None
                            and interpreted_topic is not None
                        )
                    )
                )
                if concept_contract_recovered:
                    academic_intent = "concept_explanation"
                    route_text = "concept_explainer_specialist"
                    completion_mode = "concept_explanation"
                if explicit_visual_contract:
                    academic_intent = "academic_answer"
                    route_text = "retrieval_specialist"
                    completion_mode = "grounded_answer"
                exercise_count = _validated_optional_int(
                    decision.get("exercise_count")
                    if isinstance(decision, Mapping)
                    else None,
                    minimum=1,
                    maximum=8,
                )
                raw_difficulty = (
                    decision.get("difficulty")
                    if isinstance(decision, Mapping)
                    else None
                )
                if raw_difficulty not in {
                    None,
                    "introductory",
                    "intermediate",
                    "advanced",
                    "mixed",
                }:
                    raise ValueError("Supervisor selected an invalid difficulty")
                interpreted_difficulty = cast(
                    InterpretedDifficulty | None,
                    raw_difficulty,
                )
                interpreted_duration = _validated_optional_int(
                    decision.get("duration_minutes")
                    if isinstance(decision, Mapping)
                    else None,
                    minimum=15,
                    maximum=180,
                )
                session_plan_contract_recovered = bool(
                    completion_mode == "session_plan"
                    and interpreted_course is not None
                    and interpreted_topic is not None
                    and is_session_planning_request(
                        str(state.get("question") or "")
                    )
                )
                if session_plan_contract_recovered:
                    academic_intent = "session_planning"
                    route_text = "session_planner_specialist"
                    completion_mode = "session_plan"
                interpreted_slot_number = _validated_optional_int(
                    decision.get("slot_number")
                    if isinstance(decision, Mapping)
                    else None,
                    minimum=1,
                    maximum=5,
                )
                raw_retrieval_intent = (
                    decision.get("retrieval_intent", "single_hop")
                    if isinstance(decision, Mapping)
                    else "single_hop"
                )
                retrieval_intent = normalize_retrieval_intent(raw_retrieval_intent)
                if retrieval_intent is None:
                    raise ValueError("Supervisor selected an invalid retrieval intent")
                raw_reference = (
                    decision.get("artifact_reference", "none")
                    if isinstance(decision, Mapping)
                    else "none"
                )
                if raw_reference not in {
                    "none",
                    "latest_concept",
                    "latest_session_plan",
                    "latest_exercise_set",
                }:
                    raise ValueError("Supervisor selected an invalid artifact reference")
                artifact_reference = cast(ArtifactReference, raw_reference)
                supplied_course = normalize_session_course(
                    str(state.get("course") or "")
                )
                conflict = bool(
                    supplied_course
                    and interpreted_course
                    and supplied_course != interpreted_course
                )
                needs_clarification = _interpretation_needs_clarification(
                    intent=academic_intent,
                    course=interpreted_course,
                    topic=interpreted_topic,
                    artifact_reference=artifact_reference,
                    requested=(
                        bool(decision.get("needs_clarification", False))
                        and not (
                            concept_topic_recovered
                            or concept_contract_recovered
                            or explicit_visual_contract
                            or session_plan_contract_recovered
                        )
                        if isinstance(decision, Mapping)
                        else False
                    )
                    or conflict,
                    enforce_required_fields=raw_academic_intent is not None,
                    state=state,
                )
                if retrieval_intent != "single_hop":
                    if not knowledge_graph_enabled:
                        retrieval_intent = "single_hop"
                    else:
                        try:
                            validate_retrieval_scope(
                                question=str(state.get("question") or ""),
                                intent=retrieval_intent,
                                course=interpreted_course,
                            )
                        except ValueError:
                            retrieval_intent = "single_hop"
                            route_text = "FINISH"
                            academic_intent = "clarify"
                            needs_clarification = True
                            errors.append("invalid_multi_hop_scope")
        except Exception as error:
            route_text = "FINISH"
            completion_mode = (
                _normalized_completion_mode(state.get("completion_mode"))
                or "grounded_answer"
            )
            errors = [
                *list(state.get("errors") or []),
                "supervisor_router_failed",
            ]
            diagnostic = safe_supervisor_diagnostic(error)
            scheduling_intent = None
        return {
            "route": route_text,
            "route_history": [
                *list(state.get("route_history") or []),
                route_text,
            ],
            "supervisor_iterations": iterations + 1,
            "completion_mode": completion_mode,
            "errors": errors,
            "scheduling_intent": scheduling_intent,
            "academic_intent": academic_intent,
            "interpreted_course": interpreted_course,
            "interpreted_topic": interpreted_topic,
            "exercise_count": exercise_count,
            "interpreted_difficulty": interpreted_difficulty,
            "interpreted_duration_minutes": interpreted_duration,
            "interpreted_slot_number": interpreted_slot_number,
            "retrieval_intent": retrieval_intent,
            "artifact_reference": artifact_reference,
            "needs_clarification": needs_clarification,
            **classifier_update,
            **(
                {"course": interpreted_course}
                if state.get("course") is None
                and interpreted_course is not None
                else {}
            ),
            **(
                {
                    "last_academic_course": interpreted_course,
                    "last_academic_topic": interpreted_topic,
                }
                if academic_intent == "academic_answer"
                and interpreted_course is not None
                and interpreted_topic is not None
                else {}
            ),
            **diagnostic,
        }

    return supervisor


def _normalized_route(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    if cleaned.casefold() == "retrieval_specialist":
        return "retrieval_specialist"
    if cleaned.casefold() == "session_planner_specialist":
        return "session_planner_specialist"
    if cleaned.casefold() == "concept_explainer_specialist":
        return "concept_explainer_specialist"
    if cleaned.casefold() == "exercise_generator_specialist":
        return "exercise_generator_specialist"
    if cleaned.casefold() == "tutor_connect_specialist":
        return "tutor_connect_specialist"
    if cleaned.casefold() == "scheduling_specialist":
        return "scheduling_specialist"
    if cleaned.casefold() == "evidence_auditor":
        return "evidence_auditor"
    if cleaned.casefold() == "answer_specialist":
        return "answer_specialist"
    if cleaned.casefold() == "multimodal_answer_specialist":
        return "multimodal_answer_specialist"
    if cleaned.upper() == "FINISH":
        return "FINISH"
    return None


def _normalized_completion_mode(value: Any) -> CompletionMode | None:
    cleaned = str(value or "").strip().casefold()
    if cleaned in SUPERVISOR_COMPLETION_MODES:
        return cast(CompletionMode, cleaned)
    return None


def route_validator_node(
    state: CoursePilotAgentState,
    *,
    enable_evidence_auditor: bool = EVIDENCE_AUDITOR_ENABLED,
) -> CoursePilotAgentState:
    """Normalize supervisor output before it can select a graph edge."""

    normalized = _normalized_route(state.get("route"))
    allowed_routes = (
        SUPERVISOR_ALLOWED_ROUTES
        if enable_evidence_auditor
        else ADOPTED_SUPERVISOR_ALLOWED_ROUTES
    )
    completion_mode = (
        _normalized_completion_mode(state.get("completion_mode"))
        or "grounded_answer"
    )
    if normalized == "tutor_connect_specialist":
        completion_mode = "tutor_options"
    if normalized == "session_planner_specialist":
        completion_mode = "session_plan"
    if normalized == "concept_explainer_specialist":
        completion_mode = "concept_explanation"
    if normalized == "exercise_generator_specialist":
        completion_mode = "exercise_generation"
    if normalized == "scheduling_specialist":
        completion_mode = "scheduling"
    if normalized == "multimodal_answer_specialist":
        if state.get("evidence_mode") != "hybrid":
            normalized = (
                "answer_specialist"
                if bool(state.get("evidence"))
                else "retrieval_specialist"
            )
        elif not bool(state.get("evidence")):
            normalized = "retrieval_specialist"
    if (
        completion_mode == "grounded_answer"
        and state.get("evidence_mode") == "hybrid"
        and bool(state.get("evidence"))
        and normalized == "answer_specialist"
    ):
        normalized = "multimodal_answer_specialist"
    elif (
        completion_mode == "grounded_answer"
        and state.get("evidence_mode") == "hybrid"
        and not bool(state.get("evidence"))
        and normalized == "answer_specialist"
    ):
        normalized = "retrieval_specialist"
    errors = list(state.get("errors") or [])
    activity = list(state.get("activity") or [])
    academic_intent = state.get("academic_intent")
    router_failed = "supervisor_router_failed" in errors
    execution_trace = set(state.get("execution_trace") or [])
    needs_clarification = bool(state.get("needs_clarification"))
    if state.get("attachment_id") and isinstance(state.get("attachment"), dict):
        # A validated upload is a structural academic signal.  The supervisor
        # still interprets the turn, while this boundary prevents an upload
        # from reaching a text-only or side-effect specialist.
        if state.get("multimodal_answer_completed_this_turn"):
            attachment_route = "FINISH"
        elif int(state.get("supervisor_iterations") or 0) >= MAX_SUPERVISOR_DECISIONS:
            attachment_route = "FINISH"
        elif (
            state.get("attachment_course_grounding_required")
            and not state.get("retrieval_attempted_this_turn")
        ):
            attachment_route = "retrieval_specialist"
        else:
            attachment_route = "multimodal_answer_specialist"
        return {
            "route": attachment_route,
            "route_history": [
                *list(state.get("route_history") or [])[:-1],
                attachment_route,
            ],
            "completion_mode": "grounded_answer",
            "academic_intent": "academic_answer",
            "scheduling_intent": "academic",
            "needs_clarification": False,
            "iteration_limit_reached": bool(
                attachment_route == "FINISH"
                and not state.get("multimodal_answer_completed_this_turn")
            ),
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": attachment_route,
                },
            ],
            **(
                {
                    "execution_trace": [
                        *list(state.get("execution_trace") or []),
                        "FINISH",
                    ]
                }
                if attachment_route == "FINISH"
                else {}
            ),
        }
    concept_contract_complete = bool(
        academic_intent == "concept_explanation"
        and normalize_session_course(
            str(state.get("interpreted_course") or state.get("course") or "")
        )
        is not None
        and str(state.get("interpreted_topic") or "").strip()
        and not (
            state.get("evidence_mode") == "hybrid"
            and state.get("evidence_mode_reason") == "explicit_visual_request"
        )
    )
    if concept_contract_complete and not router_failed:
        needs_clarification = False
    artifact_contracts = {
        "concept_explanation": (
            "concept_explainer_specialist",
            "concept_explanation",
        ),
        "exercise_generation": (
            "exercise_generator_specialist",
            "exercise_generation",
        ),
        "session_planning": ("session_planner_specialist", "session_plan"),
    }
    artifact_contract = artifact_contracts.get(str(academic_intent or ""))
    if (
        artifact_contract is not None
        and not router_failed
        and normalized in allowed_routes
    ):
        specialist, required_mode = artifact_contract
        completion_mode = cast(CompletionMode, required_mode)
        if specialist in execution_trace:
            normalized = "FINISH"
        elif not needs_clarification:
            normalized = specialist
    if (
        academic_intent == "academic_answer"
        and completion_mode == "grounded_answer"
        and not router_failed
        and normalized in allowed_routes
        and not needs_clarification
    ):
        attempted = bool(state.get("retrieval_attempted_this_turn"))
        if state.get("evidence_mode") == "hybrid":
            if state.get("multimodal_answer_completed_this_turn"):
                normalized = "FINISH"
            elif attempted:
                normalized = (
                    "multimodal_answer_specialist"
                    if bool(state.get("evidence"))
                    else "FINISH"
                )
            else:
                normalized = "retrieval_specialist"
        else:
            if state.get("answer_specialist_completed_this_turn"):
                normalized = "FINISH"
            elif attempted:
                normalized = (
                    "answer_specialist"
                    if bool(state.get("evidence"))
                    else "FINISH"
                )
    if needs_clarification:
        return {
            "route": "FINISH",
            "completion_mode": completion_mode,
            "answer": (
                "Please specify one supported course and a clear academic topic "
                "for this request, or explicitly reference the relevant prior "
                "CoursePilot artifact."
            ),
            "status": "clarification_required",
            "errors": errors,
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": "FINISH",
                },
            ],
        }
    known_academic_intents = {
        "academic_answer",
        "concept_explanation",
        "exercise_generation",
        "session_planning",
        "tutor_discovery",
        "scheduling",
        "clarify",
    }
    if academic_intent is not None and academic_intent not in known_academic_intents:
        normalized = None
    if (
        academic_intent is not None
        and normalized is not None
        and not _route_matches_academic_intent(
            normalized,
            cast(AcademicIntent, academic_intent),
        )
    ):
        return {
            "route": "FINISH",
            "completion_mode": completion_mode,
            "route_validation_failed": True,
            "needs_clarification": True,
            "answer": (
                "I could not safely match the requested academic task to a "
                "CoursePilot specialist. Please clarify the intended action."
            ),
            "status": "clarification_required",
            "errors": [*errors, "invalid_supervisor_route_intent_pair"],
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": "FINISH",
                },
            ],
        }
    scheduling_intent = normalize_scheduling_intent(
        state.get("scheduling_intent")
    )
    if normalized == "scheduling_specialist" and scheduling_intent == "academic":
        normalized = "retrieval_specialist"
        completion_mode = "grounded_answer"
    elif normalized == "scheduling_specialist" and scheduling_intent is not None:
        lifecycle = scheduling_lifecycle(state)
        if not is_valid_scheduling_transition(lifecycle, scheduling_intent):
            scheduling_intent = "clarify"
            errors.append("invalid_scheduling_state_transition")
    if normalized not in allowed_routes:
        return {
            "route": "FINISH",
            "completion_mode": completion_mode,
            "route_validation_failed": True,
            "answer": state.get("answer")
            or graceful_partial_response(state, "invalid_route"),
            "status": state.get("status", "partial"),
            "errors": [*errors, "invalid_supervisor_route"],
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": "FINISH",
                },
            ],
        }
    if scheduling_intent is not None:
        intent_route_valid = (
            (
                scheduling_intent == "academic"
                and normalized
                in {
                    "retrieval_specialist",
                    "answer_specialist",
                    "multimodal_answer_specialist",
                    "FINISH",
                }
            )
            or (
                scheduling_intent == "tutor_discovery"
                and normalized == "tutor_connect_specialist"
            )
            or (
                scheduling_intent
                in {
                    "list_slots",
                    "select_slot",
                    "provide_email",
                    "propose_booking",
                    "reopen_cancelled",
                    "modify_booking",
                    "cancel_existing_booking",
                    "clarify",
                }
                and normalized == "scheduling_specialist"
            )
        )
        if not intent_route_valid:
            return {
                "route": "FINISH",
                "completion_mode": completion_mode,
                "scheduling_intent": "clarify",
                "route_validation_failed": True,
                "answer": (
                    "I could not safely determine the requested scheduling "
                    "step. Please clarify the tutoring or academic request."
                ),
                "status": "scheduling_clarification_required",
                "errors": [*errors, "invalid_supervisor_route_intent_pair"],
                "activity": [
                    *activity,
                    {
                        "type": "agent",
                        "name": "supervisor",
                        "destination": "FINISH",
                    },
                ],
            }
    if (
        int(state.get("supervisor_iterations") or 0)
        >= MAX_SUPERVISOR_DECISIONS
        and normalized != "FINISH"
    ):
        return {
            "route": "FINISH",
            "completion_mode": completion_mode,
            "iteration_limit_reached": True,
            "answer": state.get("answer")
            or graceful_partial_response(state, "iteration_limit"),
            "status": state.get("status", "partial"),
            "errors": [*errors, "supervisor_iteration_limit_reached"],
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": "FINISH",
                },
            ],
        }
    if normalized in {
        "answer_specialist",
        "multimodal_answer_specialist",
    } and completion_mode != "grounded_answer":
        return {
            "route": "FINISH",
            "completion_mode": completion_mode,
            "answer": state.get("answer")
            or graceful_partial_response(state, "partial"),
            "status": state.get("status", "partial"),
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": "FINISH",
                },
            ],
        }
    if enable_evidence_auditor and normalized in {
        "answer_specialist",
        "multimodal_answer_specialist",
    } and not bool(
        (state.get("evidence_audit") or {}).get("sufficient")
    ):
        return {
            "route": "evidence_auditor",
            "completion_mode": completion_mode,
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": "evidence_auditor",
                },
            ],
        }
    if normalized == "FINISH" and not str(state.get("answer") or "").strip():
        return {
            "route": "FINISH",
            "completion_mode": completion_mode,
            "answer": graceful_partial_response(state, "partial"),
            "status": (
                "unsupported"
                if state.get("status") == "unsupported"
                else "partial"
            ),
            "activity": [
                *activity,
                {
                    "type": "agent",
                    "name": "supervisor",
                    "destination": "FINISH",
                },
            ],
        }
    update: CoursePilotAgentState = {
        "route": normalized,
        "route_history": [
            *list(state.get("route_history") or [])[:-1],
            normalized,
        ],
        "completion_mode": completion_mode,
        "activity": [
            *activity,
            {
                "type": "agent",
                "name": "supervisor",
                "destination": normalized,
            },
        ],
    }
    if concept_contract_complete:
        update["needs_clarification"] = False
    if scheduling_intent is not None:
        update["scheduling_intent"] = scheduling_intent
    if normalized == "FINISH":
        update["execution_trace"] = [
            *list(state.get("execution_trace") or []),
            "FINISH",
        ]
    return update


def _after_input_guard(state: CoursePilotAgentState) -> str:
    if state.get("input_guard_triggered"):
        return "output_guard"
    if detect_friendly_intent_from_state(state) is not None:
        return "friendly_conversation"
    return "supervisor"


def _after_route_validation(
    state: CoursePilotAgentState,
    *,
    enable_evidence_auditor: bool = EVIDENCE_AUDITOR_ENABLED,
) -> str:
    route = state.get("route")
    if route in {
        "answer_specialist",
        "multimodal_answer_specialist",
    } and _human_approval_required(state):
        return "human_approval"
    allowed_routes = (
        SUPERVISOR_ALLOWED_ROUTES
        if enable_evidence_auditor
        else ADOPTED_SUPERVISOR_ALLOWED_ROUTES
    )
    return route if route in allowed_routes else "FINISH"


def _after_retrieval(
    state: CoursePilotAgentState,
    *,
    enable_evidence_auditor: bool = EVIDENCE_AUDITOR_ENABLED,
) -> str:
    """Return to the adopted supervisor unless audit is explicitly enabled."""

    return (
        "evidence_auditor"
        if enable_evidence_auditor
        and state.get("completion_mode") == "grounded_answer"
        else "supervisor"
    )


def _human_approval_required(state: CoursePilotAgentState) -> bool:
    """Return whether grounded generation must pause for human approval."""

    return (
        bool(state.get("require_human_approval"))
        and state.get("completion_mode") == "grounded_answer"
        and bool(state.get("evidence") or state.get("attachment_id"))
        and not str(state.get("answer") or "").strip()
    )


def _thread_id(config: Mapping[str, Any] | None) -> str | None:
    configurable = (
        config.get("configurable") if isinstance(config, Mapping) else None
    )
    if not isinstance(configurable, Mapping):
        return None
    value = configurable.get("thread_id")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _short_safe_text(value: Any, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(value or "")).strip()
    return cleaned[:limit]


def _approval_failure(
    state: CoursePilotAgentState,
    *,
    status: Literal["rejected", "invalid", "configuration_error"],
    code: str,
    answer: str,
    reason: str | None = None,
) -> CoursePilotAgentState:
    return {
        "route": "FINISH",
        "answer": answer,
        "citations": [],
        "status": f"human_approval_{status}",
        "human_approval_status": status,
        "human_approval_reason": reason,
        "human_approval_error_code": code,
        "errors": [*list(state.get("errors") or []), code],
    }


def make_human_approval_node(
    *,
    checkpointing_enabled: bool,
) -> Callable[[CoursePilotAgentState, RunnableConfig], CoursePilotAgentState]:
    """Create the native LangGraph interrupt before grounded generation."""

    def human_approval(
        state: CoursePilotAgentState,
        config: RunnableConfig,
    ) -> CoursePilotAgentState:
        if not checkpointing_enabled or _thread_id(config) is None:
            return _approval_failure(
                state,
                status="configuration_error",
                code="human_approval_checkpoint_required",
                answer=(
                    "Grounded answer generation was not run because human "
                    "approval requires a stable checkpoint thread ID."
                ),
            )

        evidence = list(state.get("evidence") or [])[:5]
        payload: dict[str, Any] = {
            "action": "generate_grounded_answer",
            "question_summary": _short_safe_text(
                state.get("question"),
                MAX_APPROVAL_SUMMARY_CHARACTERS,
            ),
            "evidence_count": len(evidence),
            "available_citation_labels": [
                f"S{index}" for index in range(1, len(evidence) + 1)
            ],
            "quota_notice": (
                "Grounded answer generation may consume external model quota."
            ),
        }
        course = _short_safe_text(state.get("course"), 120)
        if course:
            payload["course"] = course

        resume = interrupt(payload)
        if not isinstance(resume, Mapping):
            return _approval_failure(
                state,
                status="invalid",
                code="human_approval_invalid_response",
                answer=(
                    "Grounded answer generation was not run because the "
                    "approval response was invalid."
                ),
            )
        approved = resume.get("approved")
        raw_reason = resume.get("reason")
        if not isinstance(approved, bool) or (
            raw_reason is not None and not isinstance(raw_reason, str)
        ):
            return _approval_failure(
                state,
                status="invalid",
                code="human_approval_invalid_response",
                answer=(
                    "Grounded answer generation was not run because the "
                    "approval response was invalid."
                ),
            )
        reason = (
            _short_safe_text(raw_reason, MAX_APPROVAL_REASON_CHARACTERS)
            if raw_reason
            else None
        )
        if not approved:
            return _approval_failure(
                state,
                status="rejected",
                code="human_approval_rejected",
                answer=(
                    "Grounded answer generation was cancelled by human "
                    "approval. Retrieved evidence remains available."
                ),
                reason=reason,
            )
        return {
            "human_approval_status": "approved",
            "human_approval_reason": reason,
            "human_approval_error_code": None,
            "status": "human_approval_approved",
        }

    return human_approval


def _after_human_approval(state: CoursePilotAgentState) -> str:
    if state.get("human_approval_status") != "approved":
        return "output_guard"
    return (
        "multimodal_answer_specialist"
        if state.get("evidence_mode") == "hybrid"
        else "answer_specialist"
    )


def make_booking_approval_node(
    repository: BookingRepository,
) -> Callable[[CoursePilotAgentState], CoursePilotAgentState]:
    """Pause before any booking side effect and persist the decision."""

    def booking_approval(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        summary = state.get("booking_workflow")
        if not isinstance(summary, Mapping):
            return {
                "booking_approval_required": False,
                "booking_approval_status": "invalid",
                "answer": "The proposed booking is unavailable.",
                "status": "booking_approval_invalid",
            }
        workflow_id = summary.get("workflow_id")
        workflow = (
            repository.get(workflow_id)
            if isinstance(workflow_id, str)
            else None
        )
        if workflow is None:
            return {
                "booking_approval_required": False,
                "booking_approval_status": "invalid",
                "answer": "The proposed booking is unavailable.",
                "status": "booking_approval_invalid",
            }
        resume = interrupt(
            {
                "action": f"{state.get('booking_operation') or 'create'}_tutoring_booking",
                "tutor": workflow.tutor_display_name,
                "course": workflow.course,
                "topic": workflow.topic,
                "objectives": workflow.objectives,
                "start_time": workflow.start_time.isoformat(),
                "end_time": workflow.end_time.isoformat(),
                "timezone": workflow.timezone,
                "confirmation_email": str(workflow.confirmation_email),
            }
        )
        approved = resume.get("approved") if isinstance(resume, Mapping) else None
        if not isinstance(approved, bool):
            return {
                "booking_approval_required": False,
                "booking_approval_status": "invalid",
                "answer": "The booking confirmation response was invalid.",
                "status": "booking_approval_invalid",
            }
        if not approved:
            rejected_status = (
                "cancelled"
                if str(state.get("booking_operation") or "create") == "create"
                else "booked"
            )
            repository.save(
                workflow.model_copy(
                    update={
                        "status": rejected_status,
                        "updated_at": datetime.now(timezone.utc),
                    }
                )
            )
            return {
                "booking_workflow": {
                    **dict(summary),
                    "status": rejected_status,
                },
                "scheduling_state": (
                    "cancelled" if rejected_status == "cancelled" else "booked"
                ),
                "booking_approval_required": False,
                "booking_approval_status": "rejected",
                "answer": "The tutoring booking action was cancelled. No Calendar event or email was created.",
                "status": "booking_cancelled",
                "activity": [
                    *list(state.get("activity") or []),
                    {"type": "approval", "name": "booking_confirmation", "status": "rejected"},
                ],
            }
        confirmed = repository.save(
            workflow.model_copy(
                update={
                    "status": "confirmed",
                    "updated_at": datetime.now(timezone.utc),
                }
            )
        )
        return {
            "booking_workflow": {
                **dict(summary),
                "status": confirmed.status,
            },
            "booking_approval_required": False,
            "booking_approval_status": "approved",
            "scheduling_state": "approval_pending",
            "status": "booking_confirmed",
            "activity": [
                *list(state.get("activity") or []),
                {"type": "approval", "name": "booking_confirmation", "status": "approved"},
            ],
        }

    return booking_approval


def _after_scheduling(state: CoursePilotAgentState) -> str:
    return (
        "booking_approval"
        if state.get("booking_approval_required")
        else "supervisor"
    )


def _after_booking_approval(state: CoursePilotAgentState) -> str:
    return (
        "scheduling_specialist"
        if state.get("booking_approval_status") == "approved"
        else "output_guard"
    )


def _after_record_assistant(state: CoursePilotAgentState) -> str:
    """Keep a pending booking interrupt resumable after an academic detour."""

    return (
        "booking_approval"
        if state.get("booking_approval_required")
        else "END"
    )


def build_coursepilot_agent_graph(
    *,
    supervisor_router: SupervisorRouter | None = None,
    mcp_tool_loader: MCPToolLoader | None = None,
    answer_generator: AnswerGenerator | None = None,
    multimodal_answer_generator: MultimodalAnswerGenerator | None = None,
    visual_evidence_preparer: VisualEvidencePreparer | None = None,
    attachment_repository: AttachmentRepository | None = None,
    session_plan_generator: SessionPlanGenerator | None = None,
    concept_explanation_generator: ConceptExplanationGenerator | None = None,
    exercise_set_generator: ExerciseSetGenerator | None = None,
    evidence_auditor: EvidenceAuditor | None = None,
    catalog_loader: CatalogLoader | None = None,
    input_classifier: InputClassifier | None = None,
    enable_input_classifier: bool | None = None,
    intent_classifier_tool_loader: ClassifierToolLoader | None = None,
    enable_intent_classifier_shadow: bool | None = None,
    tutor_connect_client_factory: TutorConnectClientFactory | None = None,
    scheduling_mcp_tool_loader: SchedulingToolLoader | None = None,
    booking_repository: BookingRepository | None = None,
    enable_evidence_auditor: bool = EVIDENCE_AUDITOR_ENABLED,
    enable_knowledge_graph: bool | None = None,
    enable_multimodal_academic: bool | None = None,
    enable_conversation_memory: bool = True,
    enable_human_approval: bool = False,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the injectable asynchronous CoursePilot specialist graph.

    Evidence audit is a rejected opt-in experiment. When explicitly enabled,
    its one recovery edge is internal and does not consume or weaken the four
    supervisor-decision safeguard.
    Direct graph construction keeps an InMemorySaver default for isolated
    tests and evaluations. Production FastAPI injects one application-lifetime
    MongoDBSaver so thread checkpoints survive process restarts.
    """

    settings = get_settings()
    classifier_enabled = (
        settings.input_classifier_enabled
        if enable_input_classifier is None
        else enable_input_classifier
    )
    selected_classifier = input_classifier or GeminiInputClassifier()
    guarded_input = make_hybrid_input_guard_node(
        selected_classifier,
        enabled=classifier_enabled,
        timeout_seconds=settings.input_classifier_timeout_seconds,
    )
    shadow_enabled = (
        settings.intent_classifier_shadow_enabled
        if enable_intent_classifier_shadow is None
        else enable_intent_classifier_shadow
    )
    shadow_classifier = (
        ShadowIntentClassifier(
            intent_classifier_tool_loader
            or load_intent_classifier_mcp_tool
        )
        if shadow_enabled
        else None
    )
    supervisor = make_supervisor_node(
        supervisor_router
        or GeminiSupervisorRouter(
            enable_evidence_auditor=enable_evidence_auditor
        ),
        knowledge_graph_enabled=(
            settings.knowledge_graph_enabled
            if enable_knowledge_graph is None
            else enable_knowledge_graph
        ),
        intent_classifier_shadow=shadow_classifier,
    )
    tool_provider = CoursePilotMCPToolProvider(
        mcp_tool_loader or load_coursepilot_mcp_tools
    )
    retrieval_specialist = make_retrieval_specialist(tool_provider)
    session_planner_specialist = make_session_planner_specialist(
        tool_provider,
        generator=session_plan_generator or generate_grounded_session_plan,
        catalog_loader=catalog_loader or build_coursepilot_catalog,
    )
    concept_explainer_specialist = make_concept_explainer_specialist(
        tool_provider,
        generator=(
            concept_explanation_generator
            or generate_grounded_concept_explanation
        ),
        catalog_loader=catalog_loader or build_coursepilot_catalog,
    )
    exercise_generator_specialist = make_exercise_generator_specialist(
        tool_provider,
        generator=exercise_set_generator or generate_grounded_exercise_set,
        catalog_loader=catalog_loader or build_coursepilot_catalog,
    )
    tutor_connect_specialist = make_tutor_connect_specialist(
        tutor_connect_client_factory,
        catalog_loader=catalog_loader or build_coursepilot_catalog,
    )
    selected_booking_repository = (
        booking_repository or InMemoryBookingRepository()
    )
    scheduling_specialist = make_scheduling_specialist(
        scheduling_mcp_tool_loader or load_scheduling_mcp_tools,
        booking_repository=selected_booking_repository,
    )
    answer_specialist = make_answer_specialist(
        answer_generator or generate_answer_from_state
    )
    multimodal_enabled = (
        settings.multimodal_academic_enabled
        if enable_multimodal_academic is None
        else enable_multimodal_academic
    )
    selected_visual_preparer = (
        visual_evidence_preparer or CorpusVisualEvidencePreparer(settings)
    )
    if attachment_repository is not None and visual_evidence_preparer is None:
        selected_visual_preparer = AttachmentAwareVisualEvidencePreparer(
            repository=attachment_repository,
            corpus_preparer=selected_visual_preparer,
        )
    multimodal_answer_specialist = make_multimodal_answer_specialist(
        preparer=selected_visual_preparer,
        generator=(
            multimodal_answer_generator or generate_multimodal_answer_from_state
        ),
        enabled=multimodal_enabled,
    )
    selected_checkpointer = checkpointer
    if (
        enable_human_approval or enable_conversation_memory
    ) and selected_checkpointer is None:
        selected_checkpointer = InMemorySaver()
    human_approval = make_human_approval_node(
        checkpointing_enabled=selected_checkpointer is not None
    )
    booking_approval = make_booking_approval_node(
        selected_booking_repository
    )

    builder = StateGraph(CoursePilotAgentState)
    builder.add_node(
        "initialize_turn",
        _observed_node("initialize_turn", initialize_turn_node, as_type="span"),
    )
    builder.add_node(
        "input_guard",
        _observed_node("input_guard", guarded_input, as_type="span"),
    )
    builder.add_node(
        "friendly_conversation",
        _observed_node(
            "friendly_conversation",
            friendly_conversation_node,
            as_type="span",
        ),
    )
    builder.add_node(
        "supervisor",
        _observed_node("supervisor", supervisor, as_type="agent"),
    )
    builder.add_node(
        "route_validator",
        _observed_node(
            "route_validator",
            lambda state: route_validator_node(
                state,
                enable_evidence_auditor=enable_evidence_auditor,
            ),
            as_type="span",
        ),
    )
    for node_name, node in (
        ("retrieval_specialist", retrieval_specialist),
        ("session_planner_specialist", session_planner_specialist),
        ("concept_explainer_specialist", concept_explainer_specialist),
        ("exercise_generator_specialist", exercise_generator_specialist),
        ("tutor_connect_specialist", tutor_connect_specialist),
        ("scheduling_specialist", scheduling_specialist),
    ):
        builder.add_node(
            node_name,
            _observed_node(node_name, node, as_type="agent"),
        )
    builder.add_node(
        "booking_approval",
        _observed_node("booking_approval", booking_approval, as_type="span"),
    )
    if enable_evidence_auditor:
        auditor = make_evidence_auditor_node(
            evidence_auditor or GeminiEvidenceAuditor(),
            catalog_loader or build_coursepilot_catalog,
        )
        targeted_retrieval = make_targeted_retrieval_node(
            tool_provider,
            catalog_loader or build_coursepilot_catalog,
        )
        builder.add_node(
            "evidence_auditor",
            _observed_node("evidence_auditor", auditor, as_type="agent"),
        )
        builder.add_node(
            "targeted_retrieval",
            _observed_node("targeted_retrieval", targeted_retrieval, as_type="agent"),
        )
        builder.add_node(
            "finish_partial",
            _observed_node("finish_partial", finish_partial_node, as_type="span"),
        )
    builder.add_node(
        "human_approval",
        _observed_node("human_approval", human_approval, as_type="span"),
    )
    builder.add_node(
        "answer_specialist",
        _observed_node("answer_specialist", answer_specialist, as_type="agent"),
    )
    builder.add_node(
        "multimodal_answer_specialist",
        _observed_node(
            "multimodal_answer_specialist",
            multimodal_answer_specialist,
            as_type="agent",
        ),
    )
    builder.add_node(
        "output_guard",
        _observed_node("output_guard", output_guard_node, as_type="span"),
    )
    builder.add_node(
        "record_assistant_message",
        _observed_node(
            "record_assistant_message", record_assistant_message_node, as_type="span"
        ),
    )

    builder.add_edge(START, "initialize_turn")
    builder.add_edge("initialize_turn", "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        _after_input_guard,
        {
            "supervisor": "supervisor",
            "friendly_conversation": "friendly_conversation",
            "output_guard": "output_guard",
        },
    )
    builder.add_edge("friendly_conversation", "output_guard")
    builder.add_edge("supervisor", "route_validator")
    builder.add_conditional_edges(
        "route_validator",
        lambda state: _after_route_validation(
            state,
            enable_evidence_auditor=enable_evidence_auditor,
        ),
        {
            "retrieval_specialist": "retrieval_specialist",
            "session_planner_specialist": "session_planner_specialist",
            "concept_explainer_specialist": "concept_explainer_specialist",
            "exercise_generator_specialist": "exercise_generator_specialist",
            "tutor_connect_specialist": "tutor_connect_specialist",
            "scheduling_specialist": "scheduling_specialist",
            "human_approval": "human_approval",
            "answer_specialist": "answer_specialist",
            "multimodal_answer_specialist": "multimodal_answer_specialist",
            "FINISH": "output_guard",
            **(
                {"evidence_auditor": "evidence_auditor"}
                if enable_evidence_auditor
                else {}
            ),
        },
    )
    builder.add_conditional_edges(
        "retrieval_specialist",
        lambda state: _after_retrieval(
            state,
            enable_evidence_auditor=enable_evidence_auditor,
        ),
        {
            "supervisor": "supervisor",
            **(
                {"evidence_auditor": "evidence_auditor"}
                if enable_evidence_auditor
                else {}
            ),
        },
    )
    builder.add_edge("session_planner_specialist", "supervisor")
    builder.add_edge("concept_explainer_specialist", "supervisor")
    builder.add_edge("exercise_generator_specialist", "supervisor")
    builder.add_edge("tutor_connect_specialist", "supervisor")
    builder.add_conditional_edges(
        "scheduling_specialist",
        _after_scheduling,
        {
            "booking_approval": "booking_approval",
            "supervisor": "supervisor",
        },
    )
    builder.add_conditional_edges(
        "booking_approval",
        _after_booking_approval,
        {
            "scheduling_specialist": "scheduling_specialist",
            "output_guard": "output_guard",
        },
    )
    if enable_evidence_auditor:
        builder.add_conditional_edges(
            "evidence_auditor",
            after_evidence_audit,
            {
                "ANSWER": "supervisor",
                "TARGETED_RETRIEVAL": "targeted_retrieval",
                "FINISH_PARTIAL": "finish_partial",
            },
        )
        builder.add_edge("targeted_retrieval", "evidence_auditor")
        builder.add_edge("finish_partial", "output_guard")
    builder.add_conditional_edges(
        "human_approval",
        _after_human_approval,
        {
            "answer_specialist": "answer_specialist",
            "multimodal_answer_specialist": "multimodal_answer_specialist",
            "output_guard": "output_guard",
        },
    )
    builder.add_edge("answer_specialist", "supervisor")
    builder.add_edge("multimodal_answer_specialist", "supervisor")
    builder.add_edge("output_guard", "record_assistant_message")
    builder.add_conditional_edges(
        "record_assistant_message",
        _after_record_assistant,
        {
            "booking_approval": "booking_approval",
            "END": END,
        },
    )
    return builder.compile(
        checkpointer=selected_checkpointer,
        name="coursepilot_agent",
    )


async def invoke_coursepilot_agent(
    graph: Any,
    state: CoursePilotAgentState | Command,
    *,
    config: Mapping[str, Any] | None = None,
) -> CoursePilotAgentState:
    """Start one clean chat turn or resume HITL on the configured thread."""

    thread_id = _thread_id(config)
    if isinstance(state, Command):
        if thread_id is None or getattr(graph, "checkpointer", None) is None:
            return output_guard_node(
                _approval_failure(
                    {},
                    status="configuration_error",
                    code="human_approval_checkpoint_required",
                    answer=(
                        "Grounded answer generation was not run because "
                        "resume requires the original checkpoint thread ID."
                    ),
                )
            )
        snapshot = await graph.aget_state(config)
        if not getattr(snapshot, "next", ()):
            return output_guard_node(
                _approval_failure(
                    {},
                    status="configuration_error",
                    code="human_approval_thread_not_found",
                    answer=(
                        "Grounded answer generation was not run because no "
                        "paused approval exists for this thread ID."
                    ),
                )
            )
    else:
        state = _prepare_new_turn_state(state)
        if state.get("require_human_approval") and (
            thread_id is None or getattr(graph, "checkpointer", None) is None
        ):
            return output_guard_node(
                _approval_failure(
                    state,
                    status="configuration_error",
                    code="human_approval_checkpoint_required",
                    answer=(
                        "Grounded answer generation was not run because human "
                        "approval requires a stable checkpoint thread ID."
                    ),
                )
            )

    result = await graph.ainvoke(state, config=config)
    return cast(CoursePilotAgentState, result)
