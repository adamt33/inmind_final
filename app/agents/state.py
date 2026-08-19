"""Typed state shared by the CoursePilot LangGraph nodes."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.agents.scheduling_state import (
    SchedulingIntent,
    SchedulingLifecycle,
    scheduling_lifecycle,
)
from app.agents.evidence_mode import EvidenceMode, EvidenceModeReason

ResponseLanguage = Literal["auto", "en", "ar"]
ConceptResponseMode = Literal[
    "full_explanation",
    "simpler_example",
    "one_sentence_summary",
]
RetrievalIntent = Literal[
    "single_hop",
    "within_course_multi_hop",
    "explicit_cross_course_multi_hop",
]
AcademicIntent = Literal[
    "academic_answer",
    "concept_explanation",
    "exercise_generation",
    "session_planning",
    "tutor_discovery",
    "scheduling",
    "clarify",
]
ArtifactReference = Literal[
    "none",
    "latest_concept",
    "latest_session_plan",
    "latest_exercise_set",
]
InterpretedDifficulty = Literal[
    "introductory",
    "intermediate",
    "advanced",
    "mixed",
]
CompletionMode = Literal[
    "document_details_only",
    "evidence_only",
    "grounded_answer",
    "tutor_options",
    "scheduling",
    "session_plan",
    "concept_explanation",
    "exercise_generation",
    "friendly_conversation",
]
SupervisorCompletionMode = Literal[
    "document_details_only",
    "evidence_only",
    "grounded_answer",
    "tutor_options",
    "scheduling",
    "session_plan",
    "concept_explanation",
    "exercise_generation",
]
HumanApprovalStatus = Literal[
    "approved",
    "rejected",
    "invalid",
    "configuration_error",
]
MultimodalReassessmentReason = Literal[
    "not_applicable",
    "grounded_visual_false_abstention",
]
MultimodalReassessmentOutcome = Literal[
    "not_attempted",
    "recovered",
    "remained_unsupported",
    "failed_safely",
]


class CoursePilotAgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    conversation_context: str
    turn_reset_required: bool
    turn_input_fields: list[str]
    question: str
    course: str | None
    document_id: str | None
    top_k: int
    response_language: ResponseLanguage
    evidence_mode: EvidenceMode
    evidence_mode_override: EvidenceMode | None
    evidence_mode_reason: EvidenceModeReason
    visual_units_used: int
    attachment_id: str | None
    attachment: dict[str, Any] | None
    attachment_visual_units: list[dict[str, Any]]
    attachment_course_grounding_required: bool
    retrieval_attempted_this_turn: bool
    retrieval_intent: RetrievalIntent
    answer_specialist_completed_this_turn: bool
    multimodal_answer_completed_this_turn: bool
    multimodal_reassessment_attempted: bool
    multimodal_reassessment_reason: MultimodalReassessmentReason
    multimodal_reassessment_outcome: MultimodalReassessmentOutcome
    multimodal_reassessment_latency_ms: float | None
    multimodal_reassessment_prompt_tokens: int | None
    multimodal_reassessment_completion_tokens: int | None
    multimodal_reassessment_total_tokens: int | None
    last_academic_course: str | None
    last_academic_topic: str | None
    completion_mode: CompletionMode | None
    academic_intent: AcademicIntent | None
    interpreted_course: str | None
    interpreted_topic: str | None
    exercise_count: int | None
    interpreted_difficulty: InterpretedDifficulty | None
    interpreted_duration_minutes: int | None
    interpreted_slot_number: int | None
    artifact_reference: ArtifactReference
    needs_clarification: bool
    require_human_approval: bool
    human_approval_status: HumanApprovalStatus | None
    human_approval_reason: str | None
    human_approval_error_code: str | None
    route: str
    route_history: list[str]
    execution_trace: list[str]
    activity: list[dict[str, Any]]
    academic_diagnostics: list[dict[str, Any]]
    intent_classifier_advisory: dict[str, Any] | None
    supervisor_iterations: int
    evidence: list[dict[str, Any]]
    retrieval_metadata: dict[str, Any]
    tutor_request: dict[str, Any] | None
    tutor_request_plan_id: str | None
    tutor_options: list[dict[str, Any]]
    tutor_connect_status: str | None
    tutor_connect_error: str | None
    tutor_connect_task_id: str | None
    tutor_connect_context_id: str | None
    available_slots: list[dict[str, Any]]
    scheduling_state: SchedulingLifecycle
    scheduling_intent: SchedulingIntent | None
    booking_draft: dict[str, Any] | None
    booking_proposal_generation: int
    booking_workflow: dict[str, Any] | None
    booking_result: dict[str, Any] | None
    booking_operation: str | None
    booking_approval_required: bool
    booking_approval_status: str | None
    session_plan: dict[str, Any] | None
    session_plan_id: str | None
    session_plan_created_this_turn: bool
    concept_explanation: dict[str, Any] | None
    concept_explanation_created_this_turn: bool
    concept_response_mode: ConceptResponseMode
    exercise_set: dict[str, Any] | None
    exercise_set_created_this_turn: bool
    evidence_audit: dict[str, Any] | None
    evidence_audit_history: list[dict[str, Any]]
    requirement_plan: list[dict[str, Any]]
    requirement_plan_created: bool
    requirement_plan_version: str | None
    recovery_attempts: int
    missing_documents: list[str]
    missing_aspects: list[str]
    targeted_retrieval_performed: bool
    targeted_retrieval_queries: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    status: str
    input_guard_triggered: bool
    input_classifier_enabled: bool
    input_classifier_called: bool
    input_classifier_label: str | None
    input_classifier_reason: str | None
    input_classifier_failed: bool
    output_guard_triggered: bool
    route_validation_failed: bool
    iteration_limit_reached: bool
    supervisor_error_type: str | None
    supervisor_error_code: str | None
    supervisor_error_message: str | None
    errors: list[str]


def contextualized_question(state: CoursePilotAgentState) -> str:
    """Add prior chat for reference resolution without making it evidence."""

    question = str(state.get("question") or "")
    context = str(state.get("conversation_context") or "").strip()
    if not context:
        return question
    return (
        "Conversation context for reference resolution only; it is not "
        "authoritative CoursePilot evidence:\n"
        f"{context}\n\nCurrent user question: {question}\n"
        "Use retrieved CoursePilot evidence as the only factual authority."
    )


def state_with_safe_defaults(
    state: CoursePilotAgentState,
) -> CoursePilotAgentState:
    """Return a complete graph state without settings or process internals."""

    return {
        "conversation_context": str(
            state.get("conversation_context") or ""
        ),
        "turn_reset_required": bool(
            state.get("turn_reset_required", False)
        ),
        "turn_input_fields": list(state.get("turn_input_fields") or []),
        "question": str(state.get("question") or ""),
        "course": state.get("course"),
        "document_id": state.get("document_id"),
        "top_k": state.get("top_k", 5),
        "response_language": state.get("response_language", "auto"),
        "evidence_mode": state.get("evidence_mode", "text"),
        "evidence_mode_override": state.get("evidence_mode_override"),
        "evidence_mode_reason": state.get(
            "evidence_mode_reason", "default_text"
        ),
        "visual_units_used": int(state.get("visual_units_used") or 0),
        "attachment_id": state.get("attachment_id"),
        "attachment": (
            dict(state["attachment"])
            if isinstance(state.get("attachment"), dict)
            else None
        ),
        "attachment_visual_units": [
            dict(item)
            for item in state.get("attachment_visual_units") or []
            if isinstance(item, dict)
        ],
        "attachment_course_grounding_required": bool(
            state.get("attachment_course_grounding_required", False)
        ),
        "retrieval_attempted_this_turn": bool(
            state.get("retrieval_attempted_this_turn", False)
        ),
        "retrieval_intent": state.get("retrieval_intent", "single_hop"),
        "answer_specialist_completed_this_turn": bool(
            state.get("answer_specialist_completed_this_turn", False)
        ),
        "multimodal_answer_completed_this_turn": bool(
            state.get("multimodal_answer_completed_this_turn", False)
        ),
        "multimodal_reassessment_attempted": bool(
            state.get("multimodal_reassessment_attempted", False)
        ),
        "multimodal_reassessment_reason": state.get(
            "multimodal_reassessment_reason", "not_applicable"
        ),
        "multimodal_reassessment_outcome": state.get(
            "multimodal_reassessment_outcome", "not_attempted"
        ),
        "multimodal_reassessment_latency_ms": state.get(
            "multimodal_reassessment_latency_ms"
        ),
        "multimodal_reassessment_prompt_tokens": state.get(
            "multimodal_reassessment_prompt_tokens"
        ),
        "multimodal_reassessment_completion_tokens": state.get(
            "multimodal_reassessment_completion_tokens"
        ),
        "multimodal_reassessment_total_tokens": state.get(
            "multimodal_reassessment_total_tokens"
        ),
        "last_academic_course": state.get("last_academic_course"),
        "last_academic_topic": state.get("last_academic_topic"),
        "completion_mode": state.get("completion_mode"),
        "academic_intent": state.get("academic_intent"),
        "interpreted_course": state.get("interpreted_course"),
        "interpreted_topic": state.get("interpreted_topic"),
        "exercise_count": state.get("exercise_count"),
        "interpreted_difficulty": state.get("interpreted_difficulty"),
        "interpreted_duration_minutes": state.get(
            "interpreted_duration_minutes"
        ),
        "interpreted_slot_number": state.get("interpreted_slot_number"),
        "artifact_reference": state.get("artifact_reference", "none"),
        "needs_clarification": bool(state.get("needs_clarification", False)),
        "require_human_approval": bool(
            state.get("require_human_approval", False)
        ),
        "human_approval_status": state.get("human_approval_status"),
        "human_approval_reason": state.get("human_approval_reason"),
        "human_approval_error_code": state.get(
            "human_approval_error_code"
        ),
        "route": str(state.get("route") or ""),
        "route_history": list(state.get("route_history") or []),
        "execution_trace": list(state.get("execution_trace") or []),
        "activity": [
            dict(item)
            for item in state.get("activity") or []
            if isinstance(item, dict)
        ],
        "academic_diagnostics": [
            dict(item)
            for item in state.get("academic_diagnostics") or []
            if isinstance(item, dict)
        ],
        "intent_classifier_advisory": (
            dict(state["intent_classifier_advisory"])
            if isinstance(state.get("intent_classifier_advisory"), dict)
            else None
        ),
        "supervisor_iterations": int(
            state.get("supervisor_iterations") or 0
        ),
        "evidence": list(state.get("evidence") or []),
        "retrieval_metadata": dict(
            state.get("retrieval_metadata") or {}
        ),
        "tutor_request": (
            dict(state["tutor_request"])
            if isinstance(state.get("tutor_request"), dict)
            else None
        ),
        "tutor_request_plan_id": state.get("tutor_request_plan_id"),
        "tutor_options": [
            dict(item)
            for item in state.get("tutor_options") or []
            if isinstance(item, dict)
        ],
        "tutor_connect_status": state.get("tutor_connect_status"),
        "tutor_connect_error": state.get("tutor_connect_error"),
        "tutor_connect_task_id": state.get("tutor_connect_task_id"),
        "tutor_connect_context_id": state.get(
            "tutor_connect_context_id"
        ),
        "available_slots": [
            dict(item)
            for item in state.get("available_slots") or []
            if isinstance(item, dict)
        ],
        "scheduling_state": scheduling_lifecycle(state),
        "scheduling_intent": state.get("scheduling_intent"),
        "booking_draft": (
            dict(state["booking_draft"])
            if isinstance(state.get("booking_draft"), dict)
            else None
        ),
        "booking_proposal_generation": int(
            state.get("booking_proposal_generation") or 0
        ),
        "booking_workflow": (
            dict(state["booking_workflow"])
            if isinstance(state.get("booking_workflow"), dict)
            else None
        ),
        "booking_result": (
            dict(state["booking_result"])
            if isinstance(state.get("booking_result"), dict)
            else None
        ),
        "booking_operation": state.get("booking_operation"),
        "booking_approval_required": bool(
            state.get("booking_approval_required", False)
        ),
        "booking_approval_status": state.get("booking_approval_status"),
        "session_plan": (
            dict(state["session_plan"])
            if isinstance(state.get("session_plan"), dict)
            else None
        ),
        "session_plan_id": state.get("session_plan_id"),
        "session_plan_created_this_turn": bool(
            state.get("session_plan_created_this_turn", False)
        ),
        "concept_explanation": (
            dict(state["concept_explanation"])
            if isinstance(state.get("concept_explanation"), dict)
            else None
        ),
        "concept_explanation_created_this_turn": bool(
            state.get("concept_explanation_created_this_turn", False)
        ),
        "concept_response_mode": state.get(
            "concept_response_mode", "full_explanation"
        ),
        "exercise_set": (
            dict(state["exercise_set"])
            if isinstance(state.get("exercise_set"), dict)
            else None
        ),
        "exercise_set_created_this_turn": bool(
            state.get("exercise_set_created_this_turn", False)
        ),
        "evidence_audit": (
            dict(state["evidence_audit"])
            if isinstance(state.get("evidence_audit"), dict)
            else None
        ),
        "evidence_audit_history": [
            dict(item)
            for item in state.get("evidence_audit_history") or []
            if isinstance(item, dict)
        ],
        "requirement_plan": [
            dict(item)
            for item in state.get("requirement_plan") or []
            if isinstance(item, dict)
        ],
        "requirement_plan_created": bool(
            state.get("requirement_plan_created", False)
        ),
        "requirement_plan_version": state.get("requirement_plan_version"),
        "recovery_attempts": int(state.get("recovery_attempts") or 0),
        "missing_documents": list(state.get("missing_documents") or []),
        "missing_aspects": list(state.get("missing_aspects") or []),
        "targeted_retrieval_performed": bool(
            state.get("targeted_retrieval_performed", False)
        ),
        "targeted_retrieval_queries": [
            dict(item)
            for item in state.get("targeted_retrieval_queries") or []
            if isinstance(item, dict)
        ],
        "answer": str(state.get("answer") or ""),
        "citations": list(state.get("citations") or []),
        "status": str(state.get("status") or "pending"),
        "input_guard_triggered": bool(
            state.get("input_guard_triggered", False)
        ),
        "input_classifier_enabled": bool(
            state.get("input_classifier_enabled", False)
        ),
        "input_classifier_called": bool(
            state.get("input_classifier_called", False)
        ),
        "input_classifier_label": state.get("input_classifier_label"),
        "input_classifier_reason": state.get("input_classifier_reason"),
        "input_classifier_failed": bool(
            state.get("input_classifier_failed", False)
        ),
        "output_guard_triggered": bool(
            state.get("output_guard_triggered", False)
        ),
        "route_validation_failed": bool(
            state.get("route_validation_failed", False)
        ),
        "iteration_limit_reached": bool(
            state.get("iteration_limit_reached", False)
        ),
        "supervisor_error_type": state.get("supervisor_error_type"),
        "supervisor_error_code": state.get("supervisor_error_code"),
        "supervisor_error_message": state.get("supervisor_error_message"),
        "errors": list(state.get("errors") or []),
    }
