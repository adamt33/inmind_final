"""Evidence-only answer specialist using CoursePilot generation."""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Awaitable, Callable

from app.agents.state import CoursePilotAgentState, contextualized_question
from app.core.config import get_settings
from app.generation import generate_language_controlled_answer_from_evidence
from app.language_control import abstention_answer, determine_response_language
from app.signals_rule_application import (
    SIGNALS_COURSE,
    SIGNALS_RULE_ROUTE_VERSION,
)

ANSWER_SPECIALIST_PROMPT = (
    "Create a grounded answer only from evidence already stored in graph "
    "state. Never retrieve, never connect to Qdrant, and never invent or "
    "reassign citation metadata."
)

AnswerGenerator = Callable[
    [CoursePilotAgentState],
    dict[str, Any] | Awaitable[dict[str, Any]],
]
LOGGER = logging.getLogger(__name__)


def _safe_academic_diagnostic(
    state: CoursePilotAgentState,
    *,
    outcome: str,
    generator_received_evidence: bool,
    retry_count: int = 0,
    fallback_used: bool = False,
    failure_category: str | None = None,
) -> dict[str, Any]:
    """Build checkpoint-safe academic diagnostics without evidence text."""

    units: list[dict[str, Any]] = []
    for item in list(state.get("evidence") or [])[:5]:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename") or "").replace("\\", "/")
        units.append(
            {
                "filename": filename.rsplit("/", 1)[-1],
                "citation_unit": str(item.get("citation_unit") or "page"),
                "unit_number": item.get(
                    "authoritative_unit_number",
                    item.get("unit_number", item.get("page_number")),
                ),
            }
        )
    return {
        "specialist": "answer_specialist",
        "course": state.get("course") or state.get("interpreted_course"),
        "topic": state.get("interpreted_topic"),
        "completion_mode": state.get("completion_mode"),
        "retrieved_unit_count": len(units),
        "evidence_units": units,
        "generator_received_evidence": generator_received_evidence,
        "generation_outcome": outcome,
        "retry_count": min(max(int(retry_count), 0), 1),
        "fallback_used": bool(fallback_used),
        "failure_category": failure_category,
    }


def _target_language(state: CoursePilotAgentState) -> str:
    override = state.get("response_language", "auto")
    if override in {"en", "ar"}:
        return override
    return determine_response_language(
        str(state.get("question") or "")
    ).target_language


def _generation_evidence(state: CoursePilotAgentState) -> list[dict[str, Any]]:
    sources = []
    for rank, item in enumerate(state.get("evidence") or [], start=1):
        score = item.get("retrieval_score")
        sources.append(
            {
                **item,
                "score": score if isinstance(score, (int, float)) else 0.0,
                "unit_number": item.get("authoritative_unit_number"),
                "backend_rank": item.get("backend_rank", rank),
                "backend_score": item.get("backend_score", score or 0.0),
                "retrieval_sources": item.get(
                    "retrieval_sources", ["dense"]
                ),
            }
        )
    return sources


def _generation_routing(state: CoursePilotAgentState) -> dict[str, Any]:
    metadata = dict(state.get("retrieval_metadata") or {})
    backends = metadata.get("queried_backends")
    if not isinstance(backends, list):
        backends = [
            {
                "collection_name": item.get("collection_name"),
                "embedding_model": item.get("embedding_model"),
            }
            for item in state.get("evidence") or []
            if item.get("collection_name") and item.get("embedding_model")
        ]
    routing = {
        "strategy": metadata.get("strategy", "dense"),
        "final_embedding_model": (
            metadata.get("final_embedding_model")
            or next(
                (
                    item.get("embedding_model")
                    for item in state.get("evidence") or []
                    if item.get("embedding_model")
                ),
                get_settings().bge_embed_model,
            )
        ),
        "queried_backends": backends,
    }
    if (
        state.get("course") == SIGNALS_COURSE
        and metadata.get("strategy") == SIGNALS_RULE_ROUTE_VERSION
        and metadata.get("signals_rule_route_version")
        == SIGNALS_RULE_ROUTE_VERSION
    ):
        routing.update(
            {
                "active_course": SIGNALS_COURSE,
                **{
                    key: metadata.get(key)
                    for key in (
                        "signals_rule_route_version",
                        "transform_family",
                        "required_rule_families",
                        "covered_rule_families",
                        "route_status",
                    )
                },
            }
        )
    return routing


def _audited_generation_question(state: CoursePilotAgentState) -> str:
    """Attach the validated atomic support plan without adding new facts."""

    question = contextualized_question(state)
    audit = state.get("evidence_audit")
    requirements = audit.get("requirements") if isinstance(audit, dict) else None
    if not isinstance(requirements, list):
        return question
    lines = [question, "", "Validated evidence requirements:"]
    for requirement in requirements:
        if not isinstance(requirement, dict) or requirement.get("status") != "SUPPORTED":
            continue
        claim = " ".join(str(requirement.get("claim") or "").split())
        source_ids = [
            str(item)
            for item in requirement.get("support_citation_ids") or []
            if str(item).startswith("S")
        ]
        if claim and source_ids:
            lines.append(f"- {claim} — cite only {', '.join(source_ids)}")
    lines.append(
        "Answer every listed requirement using only its approved evidence."
    )
    return "\n".join(lines)


async def generate_answer_from_state(
    state: CoursePilotAgentState,
) -> dict[str, Any]:
    """Call the adopted generation-from-evidence path without retrieval."""

    return await asyncio.to_thread(
        generate_language_controlled_answer_from_evidence,
        question=_audited_generation_question(state),
        retrieved=_generation_evidence(state),
        routing=_generation_routing(state),
        settings=get_settings(),
        document_id=state.get("document_id"),
        explicit_override=state.get("response_language", "auto"),
    )


def _document_details_answer(details: dict[str, Any]) -> str | None:
    if details.get("status") != "found":
        return None
    document = details.get("document")
    if not isinstance(document, dict):
        return None
    filename = document.get("filename")
    course = document.get("course") or "an unspecified course"
    if not filename:
        return None
    return f"{filename} is cataloged under {course}."


def make_answer_specialist(
    answer_generator: AnswerGenerator,
) -> Callable[[CoursePilotAgentState], Awaitable[CoursePilotAgentState]]:
    """Create the evidence-only specialist with injectable generation."""

    async def answer_specialist(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        execution_trace = [
            *list(state.get("execution_trace") or []),
            "answer_specialist",
        ]
        activity = [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "answer_specialist"},
        ]
        details = (state.get("retrieval_metadata") or {}).get(
            "document_details"
        )
        if isinstance(details, dict):
            answer = _document_details_answer(details)
            if answer is None:
                return {
                    "answer_specialist_completed_this_turn": True,
                    "answer": abstention_answer(_target_language(state)),
                    "citations": [],
                    "status": "unsupported",
                    "execution_trace": execution_trace,
                    "activity": activity,
                }
            return {
                "answer_specialist_completed_this_turn": True,
                "answer": answer,
                "citations": [],
                "status": "answered",
                "execution_trace": execution_trace,
                "activity": activity,
            }

        if not state.get("evidence"):
            diagnostic = _safe_academic_diagnostic(
                state,
                outcome="insufficient_evidence",
                generator_received_evidence=False,
            )
            return {
                "answer_specialist_completed_this_turn": True,
                "answer": abstention_answer(_target_language(state)),
                "citations": [],
                "status": "unsupported",
                "execution_trace": execution_trace,
                "activity": activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    diagnostic,
                ],
            }
        try:
            generated = answer_generator(state)
            result = await generated if inspect.isawaitable(generated) else generated
            if not isinstance(result, dict):
                raise RuntimeError("Answer generator returned an invalid result")
            raw_diagnostic = result.get("_generation_diagnostics")
            raw_diagnostic = (
                raw_diagnostic if isinstance(raw_diagnostic, dict) else {}
            )
            diagnostic = _safe_academic_diagnostic(
                state,
                outcome=(
                    "answered"
                    if result.get("answerable", True)
                    else "abstained"
                ),
                generator_received_evidence=True,
                retry_count=int(raw_diagnostic.get("retry_count") or 0),
                fallback_used=bool(raw_diagnostic.get("fallback_used")),
                failure_category=(
                    str(raw_diagnostic["support_reassessment_error_category"])
                    if raw_diagnostic.get(
                        "support_reassessment_error_category"
                    )
                    else None
                ),
            )
            return {
                "answer_specialist_completed_this_turn": True,
                "answer": str(result.get("answer") or ""),
                "citations": list(result.get("citations") or [])[:5],
                "status": (
                    "answered" if result.get("answerable", True) else "unsupported"
                ),
                "execution_trace": execution_trace,
                "activity": activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    diagnostic,
                ],
            }
        except Exception as error:
            LOGGER.warning(
                "academic_specialist_failure specialist=answer_specialist "
                "category=%s field=provider_or_result course=%s topic=%s "
                "evidence_returned=%s",
                type(error).__name__,
                state.get("course") or state.get("interpreted_course"),
                state.get("interpreted_topic"),
                bool(state.get("evidence")),
            )
            diagnostic = _safe_academic_diagnostic(
                state,
                outcome="generation_error",
                generator_received_evidence=bool(state.get("evidence")),
                failure_category=type(error).__name__,
            )
            return {
                "answer_specialist_completed_this_turn": True,
                "status": "generation_error",
                "execution_trace": execution_trace,
                "activity": activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    diagnostic,
                ],
                "errors": [
                    *list(state.get("errors") or []),
                    "answer_specialist_failed",
                ],
            }

    return answer_specialist
