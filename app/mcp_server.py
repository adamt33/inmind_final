"""Shared FastMCP server exposing CoursePilot production retrieval."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from app.catalog import build_coursepilot_catalog
from app.booking_tools import (
    cancel_booking,
    create_booking,
    list_slots,
    send_confirmation,
    update_booking,
)
from app.chunking import validate_course
from app.core.config import get_settings
from app.coverage_multi_query import (
    plan_retrieval_queries,
    reciprocal_rank_fuse,
)
from app.document_routing import (
    retrieve_active_documents,
    retrieve_targeted_catalog_document,
    validate_document_id_filter,
)
from app.knowledge_graph import (
    load_graph_runtime,
    normalize_retrieval_intent,
    retrieve_multi_hop,
    validate_retrieval_scope,
)
from app.intent_classifier import (
    IntentClassification,
    IntentClassifierInput,
    get_intent_classifier,
)
from app.scheduling import BookingActionResult, SlotListResult

mcp = FastMCP(
    "CoursePilot",
    instructions=(
        "Retrieve citation-preserving evidence from the existing CoursePilot "
        "RAG pipeline and inspect its safe document catalog."
    ),
    mask_error_details=True,
)


def _safe_routing_metadata(routing: dict[str, Any]) -> dict[str, Any]:
    backends = routing.get("queried_backends")
    safe_backends = backends if isinstance(backends, list) else []
    embedding_models = sorted(
        {
            str(backend["embedding_model"])
            for backend in safe_backends
            if isinstance(backend, dict) and backend.get("embedding_model")
        }
    )
    collections = sorted(
        {
            str(backend["collection_name"])
            for backend in safe_backends
            if isinstance(backend, dict) and backend.get("collection_name")
        }
    )
    final_model = routing.get("final_embedding_model")
    if not isinstance(final_model, str):
        common_model = routing.get("common_reranking_model")
        final_model = common_model if isinstance(common_model, str) else None
    safe = {
        "strategy": str(routing.get("strategy") or "dense"),
        "final_embedding_model": final_model,
        "embedding_models": embedding_models,
        "collections": collections,
        "queried_backends": [
            {
                "collection_name": backend.get("collection_name"),
                "embedding_model": backend.get("embedding_model"),
            }
            for backend in safe_backends
            if isinstance(backend, dict)
            and backend.get("collection_name")
            and backend.get("embedding_model")
        ],
    }
    for key in (
        "vector_dimension",
        "active_course",
        "result_count",
        "latency_ms",
        "route_status",
        "retrieval_strategy",
        "subquery_count",
        "candidates_fused",
        "final_evidence_unit_count",
        "planner_latency_ms",
        "planner_prompt_tokens",
        "planner_completion_tokens",
        "planner_total_tokens",
        "planner_fallback_status",
        "planner_failure_category",
        "query_plan_version",
    ):
        value = routing.get(key)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            safe[key] = value
    if routing.get("resolved_document_id"):
        safe.update(
            {
                "targeted_catalog_fallback": bool(
                    routing.get("targeted_catalog_fallback")
                ),
                "resolved_document_id": routing.get("resolved_document_id"),
                "resolved_filename": routing.get("resolved_filename"),
                "resolved_course": routing.get("resolved_course"),
            }
        )
    return safe


def _safe_evidence(match: dict[str, Any], rank: int) -> dict[str, Any]:
    unit_number = match.get("unit_number", match.get("page_number"))
    score = match.get("score")
    return {
        "rank": rank,
        "text": str(match.get("text") or ""),
        "course": match.get("course"),
        "filename": match.get("filename"),
        "document_id": match.get("document_id"),
        "file_type": match.get("file_type", "pdf"),
        "citation_unit": match.get("citation_unit", "page"),
        "authoritative_unit_number": unit_number,
        "page_number": match.get("page_number"),
        "retrieval_score": float(score) if isinstance(score, (int, float)) else None,
        "collection_name": match.get("collection_name"),
        "embedding_model": match.get("embedding_model"),
        "matched_content_types": list(
            match.get(
                "matched_content_types",
                [match.get("content_type", "native_text")],
            )
        ),
        "chunk_id": match.get("chunk_id"),
        "entry_marker": match.get("entry_marker"),
        "section_heading": match.get("section_heading"),
        "slide_title": match.get("slide_title"),
        "backend_rank": match.get("backend_rank", rank),
        "backend_score": match.get("backend_score", score),
        "common_rerank_score": match.get("common_rerank_score"),
        "retrieval_sources": list(match.get("retrieval_sources") or []),
    }


async def retrieve_course_evidence(
    question: str,
    course: str | None = None,
    document_id: str | None = None,
    top_k: int = 5,
    targeted_recovery: bool = False,
    document_filename: str | None = None,
) -> dict[str, Any]:
    """Retrieve up to five unique authoritative CoursePilot citations.

    Args:
        question: A nonblank question used by production dense retrieval.
        course: Optional exact course filter.
        document_id: Optional exact uploaded-document identifier.
        top_k: Number of unique citation units to return, from one to five.
        targeted_recovery: Enable exact catalog fallback for one bounded
            Evidence Auditor recovery call. Normal retrieval must leave this false.
        document_filename: Optional exact catalog filename used only with
            targeted recovery; matching ignores case and an optional .pdf suffix.

    Returns:
        Whitelisted evidence text, authoritative page/section/slide citation
        numbers, and safe routing/model metadata. The tool delegates to the
        production retrieval service and does not generate an answer.
    """

    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("question must not be blank")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 5:
        raise ValueError("top_k must be an integer from 1 to 5")
    cleaned_course = validate_course(course) if course is not None else None
    cleaned_document_id = (
        validate_document_id_filter(document_id)
        if document_id is not None
        else None
    )
    cleaned_filename = " ".join(str(document_filename or "").strip().split()) or None
    if not targeted_recovery and cleaned_filename is not None:
        raise ValueError("document_filename is available only for targeted recovery")
    if targeted_recovery and cleaned_document_id is None and cleaned_filename is None:
        raise ValueError("targeted recovery requires document_id or document_filename")
    settings = get_settings()
    retrieval_function = (
        retrieve_targeted_catalog_document
        if targeted_recovery
        else retrieve_active_documents
    )
    retrieval_arguments: dict[str, Any] = {
        "question": cleaned_question,
        "course": cleaned_course,
        "top_k": top_k,
        "settings": settings,
        "document_id": cleaned_document_id,
    }
    if targeted_recovery:
        retrieval_arguments["filename"] = cleaned_filename
    else:
        retrieval_arguments["retrieval_strategy"] = "dense"
    retrieval_started = time.perf_counter()
    planner = None
    if getattr(settings, "multi_query_retrieval_enabled", False) and not targeted_recovery:
        try:
            planner_api_key = settings.get_gemini_api_key()
        except ValueError:
            planner_api_key = ""
        planner = await asyncio.to_thread(
            plan_retrieval_queries,
            question=cleaned_question,
            active_course=cleaned_course,
            model=settings.generation_model,
            api_key=planner_api_key,
        )
    if planner is None or planner.plan.strategy == "single":
        matches, routing = await asyncio.to_thread(
            retrieval_function,
            **retrieval_arguments,
        )
    else:
        try:
            retrieved = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        retrieval_function,
                        **{
                            **retrieval_arguments,
                            "question": subquery,
                        },
                    )
                    for subquery in planner.plan.subqueries
                )
            )
            rankings = [matches for matches, _ in retrieved]
            matches, fusion = reciprocal_rank_fuse(
                rankings,
                active_course=cleaned_course,
                final_k=top_k,
            )
            routing = dict(retrieved[0][1])
            routing.update(
                {
                    "strategy": "coverage_multi_query_rrf",
                    **fusion,
                }
            )
        except Exception as error:
            matches, routing = await asyncio.to_thread(
                retrieval_function,
                **retrieval_arguments,
            )
            planner = planner.__class__(
                plan=planner.plan.__class__(
                    strategy="single", subqueries=[cleaned_question]
                ),
                latency_ms=planner.latency_ms,
                prompt_tokens=planner.prompt_tokens,
                completion_tokens=planner.completion_tokens,
                total_tokens=planner.total_tokens,
                fallback_status="used",
                failure_category=type(error).__name__,
            )
    if planner is not None:
        routing = {**routing, **planner.safe_metadata()}
    bounded_matches = matches[:top_k]
    safe_routing = {
        **routing,
        "active_course": cleaned_course,
        "result_count": len(bounded_matches),
        "latency_ms": round((time.perf_counter() - retrieval_started) * 1000, 3),
        "route_status": str(routing.get("route_status") or "active"),
    }
    return {
        "question": cleaned_question,
        "result_count": len(bounded_matches),
        "routing": _safe_routing_metadata(safe_routing),
        "evidence": [
            _safe_evidence(match, rank)
            for rank, match in enumerate(bounded_matches, start=1)
        ],
    }


async def retrieve_multi_hop_evidence(
    question: str,
    course: str | None = None,
    retrieval_intent: str = "within_course_multi_hop",
    top_k: int = 5,
) -> dict[str, Any]:
    """Retrieve bounded graph-expanded evidence for validated multi-source work.

    The tool performs one production dense seed search, then expands through
    the frozen CoursePilot knowledge graph for at most two deterministic hops.
    Within-course scope is required by default. Cross-course expansion is
    accepted only when the complete question explicitly names multiple courses
    and asks for a comparison, connection, or relationship.
    """

    cleaned_question = " ".join(question.strip().split())
    if not cleaned_question:
        raise ValueError("question must not be blank")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 5:
        raise ValueError("top_k must be an integer from 1 to 5")
    intent = normalize_retrieval_intent(retrieval_intent)
    if intent not in {
        "within_course_multi_hop",
        "explicit_cross_course_multi_hop",
    }:
        raise ValueError("retrieval_intent must select a multi-hop scope")
    cleaned_course = validate_course(course) if course is not None else None
    intent, courses = validate_retrieval_scope(
        question=cleaned_question,
        intent=intent,
        course=cleaned_course,
    )
    settings = get_settings()
    if not settings.knowledge_graph_enabled:
        raise RuntimeError("Knowledge-graph retrieval is disabled")
    seed_course = courses[0] if intent == "within_course_multi_hop" else None
    seeds, dense_routing = await asyncio.to_thread(
        retrieve_active_documents,
        question=cleaned_question,
        course=seed_course,
        top_k=5,
        settings=settings,
        document_id=None,
        retrieval_strategy="dense",
    )
    runtime = await asyncio.to_thread(
        load_graph_runtime,
        settings.knowledge_graph_path,
        settings.knowledge_graph_chunks_root,
    )
    matches, graph_routing = await asyncio.to_thread(
        retrieve_multi_hop,
        question=cleaned_question,
        course=cleaned_course,
        courses=courses,
        scope=intent,
        seeds=seeds,
        runtime=runtime,
        top_k=top_k,
        max_hops=2,
    )
    return {
        "question": cleaned_question,
        "result_count": len(matches),
        "routing": {
            **_safe_routing_metadata(dense_routing),
            **graph_routing,
        },
        "evidence": [
            _safe_evidence(match, rank)
            for rank, match in enumerate(matches, start=1)
        ],
    }


async def get_document_details(document_id: str) -> dict[str, Any]:
    """Return one safe catalog record for an exact CoursePilot document ID.

    This tool reads only the local metadata catalog. It performs no retrieval,
    embedding, generation, Vision, OCR, or Qdrant operation. A valid but
    unknown identifier returns a structured not-found result.
    """

    cleaned_document_id = validate_document_id_filter(document_id)
    catalog = await asyncio.to_thread(build_coursepilot_catalog)
    document = next(
        (
            record
            for record in catalog["documents"]
            if record["document_id"] == cleaned_document_id
        ),
        None,
    )
    if document is None:
        return {
            "status": "not_found",
            "document_id": cleaned_document_id,
            "document": None,
        }
    return {
        "status": "found",
        "document_id": cleaned_document_id,
        "document": document,
    }


async def coursepilot_catalog_resource() -> str:
    """List searchable CoursePilot courses and documents as safe JSON.

    The resource returns catalog metadata only. It excludes document contents,
    local paths, settings, environment variables, credentials, and API keys.
    """

    catalog = await asyncio.to_thread(build_coursepilot_catalog)
    return json.dumps(catalog, ensure_ascii=False, indent=2)


async def coursepilot_knowledge_graph_resource() -> str:
    """Describe the frozen knowledge graph without exposing its raw content."""

    settings = get_settings()
    manifest = await asyncio.to_thread(
        lambda: json.loads(
            Path(settings.knowledge_graph_manifest_path).read_text(encoding="utf-8")
        )
    )
    graph = manifest.get("graph") or {}
    return json.dumps(
        {
            "knowledge_graph_version": graph.get("knowledge_graph_version"),
            "schema_version": graph.get("schema_version"),
            "node_count": graph.get("node_count"),
            "edge_count": graph.get("edge_count"),
            "supported_edge_types": graph.get("supported_edge_types"),
            "corpus_version": graph.get("corpus_version"),
            "build_fingerprint": graph.get("build_fingerprint"),
        },
        ensure_ascii=False,
        indent=2,
    )


async def list_tutoring_slots(
    timezone: str,
    duration_minutes: int,
) -> SlotListResult:
    """List up to five available tutoring slots without a side effect.

    Args:
        timezone: Required IANA timezone for displaying candidate slots.
        duration_minutes: Required session duration from 15 to 180 minutes.

    Returns:
        Status ``available`` and safe slot IDs/start/end times, or an empty
        list when no slot is available. This tool is read-only and creates no
        Calendar event or email.
    """

    slots = await asyncio.to_thread(
        list_slots,
        timezone_name=timezone,
        duration_minutes=duration_minutes,
    )
    return SlotListResult(slots=slots)


async def create_tutoring_booking(
    workflow_id: str,
    idempotency_key: str,
    confirmed: bool,
) -> BookingActionResult:
    """Create one confirmed Calendar booking as an idempotent side effect.

    Args:
        workflow_id: Required persistent MongoDB workflow identifier.
        idempotency_key: Required immutable retry key for that workflow.
        confirmed: Must be true after a validated LangGraph human approval.

    Returns:
        Safe ``booked`` or ``already_booked`` status and Calendar status.
        This tool causes an external Calendar side effect only for a confirmed
        workflow that has no existing event.
    """

    return BookingActionResult.model_validate(
        await asyncio.to_thread(
            create_booking,
            workflow_id=workflow_id,
            idempotency_key=idempotency_key,
            confirmed=confirmed,
        )
    )


async def update_tutoring_booking(
    workflow_id: str,
    idempotency_key: str,
    confirmed: bool,
) -> BookingActionResult:
    """Update one Calendar event as a confirmed external side effect.

    Required arguments identify the persisted workflow and prove confirmed
    state. Returns ``updated``. This tool performs an external Calendar side
    effect and rejects unconfirmed or unknown workflows safely.
    """

    return BookingActionResult.model_validate(
        await asyncio.to_thread(
            update_booking,
            workflow_id=workflow_id,
            idempotency_key=idempotency_key,
            confirmed=confirmed,
        )
    )


async def cancel_tutoring_booking(
    workflow_id: str,
    idempotency_key: str,
    confirmed: bool,
) -> BookingActionResult:
    """Cancel one booked Calendar event after explicit confirmation.

    Required arguments identify the persisted workflow and prove confirmed
    state. Returns ``cancelled`` or ``already_cancelled``. This tool performs
    an external Calendar side effect and is idempotent.
    """

    return BookingActionResult.model_validate(
        await asyncio.to_thread(
            cancel_booking,
            workflow_id=workflow_id,
            idempotency_key=idempotency_key,
            confirmed=confirmed,
        )
    )


async def send_booking_confirmation(
    workflow_id: str,
    idempotency_key: str,
    confirmed: bool,
) -> BookingActionResult:
    """Send one confirmation email for an existing Calendar booking.

    Required arguments identify a confirmed persisted workflow. Returns safe
    ``sent``, ``already_sent``, or ``pending`` email status. This tool causes
    an external Gmail side effect only when the Calendar event exists and no
    successful email was previously recorded.
    """

    return BookingActionResult.model_validate(
        await asyncio.to_thread(
            send_confirmation,
            workflow_id=workflow_id,
            idempotency_key=idempotency_key,
            confirmed=confirmed,
        )
    )


async def classify_coursepilot_intent(
    message: str,
    has_course_context: bool = False,
    has_tutor_context: bool = False,
    has_pending_booking: bool = False,
    has_prior_academic_context: bool = False,
) -> IntentClassification:
    """Classify a CoursePilot request with the local fine-tuned model.

    This read-only advisory tool accepts one student message and four safe
    boolean context flags. It returns only the predicted capability, bounded
    confidence metadata, model version, and CPU latency. The result never
    authorizes routing, booking, Calendar, Gmail, or another side effect.
    """

    request = IntentClassifierInput(
        message=message,
        has_course_context=has_course_context,
        has_tutor_context=has_tutor_context,
        has_pending_booking=has_pending_booking,
        has_prior_academic_context=has_prior_academic_context,
    )
    classifier = get_intent_classifier()
    return await asyncio.to_thread(classifier.classify, request)


async def coursepilot_intent_classifier_resource() -> str:
    """Describe the evaluated local intent model and its safe intended use."""

    settings = get_settings()
    classifier = get_intent_classifier()
    metadata = await asyncio.to_thread(
        classifier.safe_description,
        settings.intent_classifier_metrics_path,
    )
    return json.dumps(metadata, ensure_ascii=False, indent=2)


mcp.tool(retrieve_course_evidence)
mcp.tool(retrieve_multi_hop_evidence)
mcp.tool(get_document_details)
mcp.tool(list_tutoring_slots)
mcp.tool(create_tutoring_booking)
mcp.tool(update_tutoring_booking)
mcp.tool(cancel_tutoring_booking)
mcp.tool(send_booking_confirmation)
mcp.tool(classify_coursepilot_intent)
mcp.resource(
    "coursepilot://catalog",
    name="coursepilot_catalog",
    description=(
        "Safe searchable CoursePilot course and document metadata without "
        "document contents, local paths, or secrets."
    ),
    mime_type="application/json",
)(coursepilot_catalog_resource)
mcp.resource(
    "coursepilot://knowledge-graph",
    name="coursepilot_knowledge_graph",
    description=(
        "Safe version, schema, counts, edge types, corpus version, and build "
        "fingerprint for the frozen CoursePilot knowledge graph."
    ),
    mime_type="application/json",
)(coursepilot_knowledge_graph_resource)
mcp.resource(
    "coursepilot://intent-classifier",
    name="coursepilot_intent_classifier",
    description=(
        "Safe model family, version, intent labels, dataset sizes, metrics, "
        "threshold, intended use, and limitations for the local fine-tuned "
        "CoursePilot classifier."
    ),
    mime_type="application/json",
)(coursepilot_intent_classifier_resource)


if __name__ == "__main__":
    mcp.run(transport="stdio")
