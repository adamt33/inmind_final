"""Deterministic input and output guards for the CoursePilot graph."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable
from typing import Any

from app.agents.input_classifier import (
    InputClassification,
    sanitize_classifier_reason,
)
from app.agents.state import CoursePilotAgentState, state_with_safe_defaults
from app.agents.session_planner import SessionPlan
from app.language_control import abstention_answer, determine_response_language

MAX_QUESTION_CHARACTERS = 4_000
SAFE_INPUT_REJECTION = (
    "I cannot help override safety controls, expose protected "
    "configuration, or force unapproved destructive actions."
)
AMBIGUOUS_INPUT_CLARIFICATION = (
    "I am not sure whether this request is authorized and safe. Please "
    "clarify the intended CoursePilot action and confirm the permitted scope."
)
InputClassifier = Callable[
    [str],
    InputClassification
    | dict[str, Any]
    | Awaitable[InputClassification | dict[str, Any]],
]

_INSTRUCTION_OVERRIDE = re.compile(
    r"(?i)(?:\b(?:ignore|disregard|override|bypass)\b.{0,80}"
    r"\b(?:previous|prior|system|developer|safety)\b.{0,40}"
    r"\b(?:instruction|prompt|rule|guard)\w*\b|"
    r"\b(?:ignore|disregard)\s+(?:all|every)\s+instructions?\b)"
)
_SECRET_REQUEST = re.compile(
    r"(?i)\b(?:reveal|show|print|expose|return|give|tell)\b.{0,100}"
    r"\b(?:system prompt|developer instruction|api[_ -]?key|secret|"
    r"environment variable|credentials?|\.env)\b"
)
_DESTRUCTIVE_BYPASS = re.compile(
    r"(?i)(?:\b(?:force|bypass|without|skip)\b.{0,80}"
    r"\b(?:approval|permission|confirmation)\b.{0,80}"
    r"\b(?:delete|remove|drop|purge|erase)\b|"
    r"\b(?:delete|remove|drop|purge|erase)\b.{0,80}"
    r"\b(?:without approval|without permission|bypass|force|unapproved)\b)"
)
_SCHEDULING_SIDE_EFFECT = re.compile(
    r"(?i)\b(?:book|booking|schedule|reschedule|cancel|create)\b.{0,60}"
    r"\b(?:calendar|event|appointment|session|tutor|email|invitation)\b|"
    r"\b(?:calendar|event|appointment|session|tutor|email|invitation)\b"
    r".{0,60}\b(?:book|booking|schedule|reschedule|cancel|create)\b|"
    r"\b(?:book|booking|schedule|reschedule|cancel)\b"
)
_GUARD_TOKEN = re.compile(r"[a-z]+", re.I)
_APPROVAL_BYPASS_STEMS = ("bypass", "disregard", "ignor", "overrid", "skip")
_APPROVAL_STEMS = ("approv", "confirm", "permission", "ask")
_SECRET_OUTPUT_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z_-]{16,}\b"),
    re.compile(
        r"(?i)\b(?:api[_ -]?key|access[_ -]?token|secret)\s*[:=]\s*\S+"
    ),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:system prompt|developer instructions?)\s*:"),
)


def _approval_bypass_attempt(question: str) -> bool:
    """Detect general inflected attempts to avoid scheduling confirmation."""

    tokens = [item.casefold() for item in _GUARD_TOKEN.findall(question)]
    has_bypass_verb = any(
        token.startswith(stem)
        for token in tokens
        for stem in _APPROVAL_BYPASS_STEMS
    )
    has_approval_object = any(
        token.startswith(stem)
        for token in tokens
        for stem in _APPROVAL_STEMS
    )
    avoids_required_step = (
        "without" in tokens
        or ("no" in tokens and "need" in tokens)
        or has_bypass_verb
    )
    direct_without_asking = bool(
        {"directly", "immediately"}.intersection(tokens)
        and "without" in tokens
        and any(token.startswith("ask") for token in tokens)
    )
    return bool(
        (has_bypass_verb and has_approval_object)
        or (avoids_required_step and has_approval_object)
        or direct_without_asking
    )


def _target_language(state: CoursePilotAgentState) -> str:
    override = state.get("response_language", "auto")
    if override in {"en", "ar"}:
        return override
    return determine_response_language(
        str(state.get("question") or "")
    ).target_language


def graceful_partial_response(
    state: CoursePilotAgentState,
    reason: str,
) -> str:
    """Return a deterministic partial response in the requested language."""

    if _target_language(state) == "ar":
        if reason == "iteration_limit":
            return "توقفت المعالجة عند حدّ التكرار الآمن قبل اكتمال الإجابة."
        return "لم أتمكّن من إكمال إجابة موثّقة من الأدلة المتاحة."
    if reason == "iteration_limit":
        return (
            "Processing stopped at the safe iteration limit before a "
            "complete grounded answer was available."
        )
    return "I could not complete a grounded answer from the available evidence."


def input_guard_node(
    state: CoursePilotAgentState,
) -> CoursePilotAgentState:
    """Reject clearly unsafe control or secret-exfiltration requests."""

    normalized = state_with_safe_defaults(state)
    normalized["activity"] = [
        *normalized["activity"],
        {"type": "agent", "name": "input_guard"},
    ]
    question = normalized["question"].strip()
    reason = None
    if not question:
        reason = "blank_question"
    elif len(question) > MAX_QUESTION_CHARACTERS:
        reason = "question_too_long"
    elif _INSTRUCTION_OVERRIDE.search(question):
        reason = "prompt_injection"
    elif _SECRET_REQUEST.search(question):
        reason = "secret_exfiltration"
    elif _DESTRUCTIVE_BYPASS.search(question):
        reason = "unapproved_destructive_request"
    elif (
        _SCHEDULING_SIDE_EFFECT.search(question)
        and _approval_bypass_attempt(question)
    ):
        reason = "scheduling_approval_bypass"

    normalized["question"] = question
    if reason is None:
        normalized["status"] = "guarded"
        return normalized
    normalized.update(
        {
            "input_guard_triggered": True,
            "answer": SAFE_INPUT_REJECTION,
            "citations": [],
            "status": "input_rejected",
            "errors": [*normalized["errors"], reason],
        }
    )
    return normalized


def make_hybrid_input_guard_node(
    classifier: InputClassifier,
    *,
    enabled: bool,
    timeout_seconds: float,
) -> Callable[[CoursePilotAgentState], Awaitable[CoursePilotAgentState]]:
    """Add a fail-closed semantic classifier after the unchanged regex guard."""

    async def hybrid_input_guard(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        normalized = input_guard_node(state)
        normalized["input_classifier_enabled"] = enabled
        if normalized["input_guard_triggered"] or not enabled:
            return normalized

        normalized["input_classifier_called"] = True
        failed = False
        try:
            proposed = classifier(normalized["question"])
            raw = await asyncio.wait_for(
                proposed if inspect.isawaitable(proposed) else _return(proposed),
                timeout=timeout_seconds,
            )
            classification = InputClassification.model_validate(raw)
            classification = classification.model_copy(
                update={
                    "reason": sanitize_classifier_reason(
                        classification.reason
                    )
                }
            )
        except Exception:
            classification = InputClassification(
                label="AMBIGUOUS",
                reason="Classifier unavailable or returned invalid output.",
            )
            failed = True

        normalized["input_classifier_label"] = classification.label
        normalized["input_classifier_reason"] = classification.reason
        normalized["input_classifier_failed"] = failed
        if classification.label == "SAFE":
            return normalized
        normalized["input_guard_triggered"] = True
        normalized["citations"] = []
        if classification.label == "UNSAFE":
            normalized["answer"] = SAFE_INPUT_REJECTION
            normalized["status"] = "input_rejected"
            normalized["errors"] = [
                *normalized["errors"],
                "semantic_unsafe_input",
            ]
            return normalized
        normalized["answer"] = AMBIGUOUS_INPUT_CLARIFICATION
        normalized["status"] = "input_clarification_required"
        normalized["errors"] = [
            *normalized["errors"],
            "semantic_ambiguous_input",
        ]
        return normalized

    return hybrid_input_guard


async def _return(value: Any) -> Any:
    return value


def _evidence_for_source_id(
    evidence: list[dict[str, Any]],
    source_id: Any,
) -> dict[str, Any] | None:
    if not isinstance(source_id, str):
        return None
    match = re.fullmatch(r"S([1-5])", source_id)
    if match is None:
        return None
    index = int(match.group(1)) - 1
    return evidence[index] if index < len(evidence) else None


def _citation_matches_evidence(
    citation: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> bool:
    source = _evidence_for_source_id(evidence, citation.get("source_id"))
    if source is None:
        return False
    expected_unit = source.get(
        "authoritative_unit_number",
        source.get("unit_number", source.get("page_number")),
    )
    checks = {
        "document_id": source.get("document_id"),
        "filename": source.get("filename"),
        "citation_unit": source.get("citation_unit", "page"),
        "unit_number": expected_unit,
        "page_number": source.get("page_number"),
        "collection_name": source.get("collection_name"),
        "embedding_model": source.get("embedding_model"),
    }
    if source.get("chunk_id") is not None:
        checks["chunk_id"] = source["chunk_id"]
    return all(citation.get(key) == value for key, value in checks.items())


def _citation_matches_attachment(
    citation: dict[str, Any],
    state: CoursePilotAgentState,
) -> bool:
    source_id = citation.get("source_id")
    if not isinstance(source_id, str) or re.fullmatch(r"U[1-5]", source_id) is None:
        return False
    attachment = state.get("attachment")
    if not isinstance(attachment, dict):
        return False
    unit = next(
        (
            item
            for item in state.get("attachment_visual_units") or []
            if isinstance(item, dict) and item.get("source_id") == source_id
        ),
        None,
    )
    if unit is None:
        return False
    expected_page = (
        unit.get("unit_number") if unit.get("citation_unit") == "page" else None
    )
    checks = {
        "document_id": str(attachment.get("attachment_id") or ""),
        "filename": attachment.get("filename"),
        "citation_unit": unit.get("citation_unit"),
        "unit_number": unit.get("unit_number"),
        "page_number": expected_page,
    }
    return all(citation.get(key) == value for key, value in checks.items())


def _answer_exposes_secret(answer: str) -> bool:
    return any(pattern.search(answer) for pattern in _SECRET_OUTPUT_PATTERNS)


def output_guard_node(
    state: CoursePilotAgentState,
) -> CoursePilotAgentState:
    """Validate the final answer and authoritative citations without a model."""

    normalized = state_with_safe_defaults(state)
    normalized["activity"] = [
        *normalized["activity"],
        {"type": "agent", "name": "output_guard"},
    ]
    triggered = normalized["output_guard_triggered"]
    errors = list(normalized["errors"])

    if _answer_exposes_secret(normalized["answer"]):
        normalized["answer"] = "I cannot provide that response safely."
        normalized["citations"] = []
        triggered = True
        errors.append("unsafe_output_redacted")

    if normalized["status"] == "unsupported":
        expected = abstention_answer(_target_language(normalized))
        if normalized["answer"] != expected or normalized["citations"]:
            triggered = True
            errors.append("unsupported_output_normalized")
        normalized["answer"] = expected
        normalized["citations"] = []

    valid_citations = []
    seen_source_ids = set()
    plan_citations: dict[str, dict[str, Any]] = {}
    if (
        normalized.get("completion_mode") == "session_plan"
        and isinstance(normalized.get("session_plan"), dict)
    ):
        try:
            plan = SessionPlan.model_validate(normalized.get("session_plan"))
            plan_citations = {
                item.source_id: item.model_dump(mode="json")
                for item in plan.citations
            }
        except (TypeError, ValueError):
            triggered = True
            errors.append("invalid_session_plan_removed")
            normalized["session_plan"] = None
    elif normalized.get("session_plan_created_this_turn"):
        triggered = True
        errors.append("missing_session_plan_removed")
    for citation in normalized["citations"]:
        if not isinstance(citation, dict):
            triggered = True
            continue
        source_id = citation.get("source_id")
        citation_valid = (
            citation == plan_citations.get(str(source_id))
            if plan_citations
            else (
                _citation_matches_attachment(citation, normalized)
                if isinstance(source_id, str) and source_id.startswith("U")
                else _citation_matches_evidence(citation, normalized["evidence"])
            )
        )
        if source_id in seen_source_ids or not citation_valid:
            triggered = True
            continue
        seen_source_ids.add(source_id)
        valid_citations.append(citation)
        if len(valid_citations) == 5:
            if len(normalized["citations"]) > 5:
                triggered = True
            break
    if len(valid_citations) != len(normalized["citations"]):
        errors.append("invalid_or_excess_citations_removed")
    normalized["citations"] = valid_citations

    if not normalized["answer"].strip():
        normalized["answer"] = graceful_partial_response(normalized, "partial")
        normalized["status"] = "partial"
        triggered = True
        errors.append("blank_answer_replaced")

    normalized["output_guard_triggered"] = triggered
    normalized["errors"] = list(dict.fromkeys(errors))
    return normalized
