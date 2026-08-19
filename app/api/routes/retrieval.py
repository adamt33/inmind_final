import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from app.chunking import validate_course
from app.core.config import get_settings
from app.document_routing import (
    ARABIC_NARRATIVE_STRATEGY,
    DocumentRouteNotFoundError,
    SINGLE_CORPUS_STRATEGY,
    VISUAL_PARENT_CHILD_STRATEGY,
    retrieve_active_documents,
    validate_document_id_filter,
)
from app.generation import sanitized_exception_message

router = APIRouter()
logger = logging.getLogger(__name__)


class RetrievalRequest(BaseModel):
    question: str
    course: str | None = None
    document_id: str | None = Field(
        default=None,
        description=(
            "Optional exact uploaded-document ID. When omitted, all active "
            "collections are searched."
        ),
    )
    top_k: int = Field(default=5, ge=1, le=5)
    retrieval_strategy: Literal["dense"] | None = None

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value

    @field_validator("course")
    @classmethod
    def course_must_be_supported(cls, value: str | None) -> str | None:
        return validate_course(value) if value is not None else None

    @field_validator("document_id")
    @classmethod
    def document_id_must_be_safe(cls, value: str | None) -> str | None:
        return validate_document_id_filter(value) if value is not None else None


@router.post("/retrieve")
def retrieve(request: RetrievalRequest) -> dict[str, Any]:
    settings = get_settings()
    try:
        matches, routing = retrieve_active_documents(
            question=request.question,
            course=request.course,
            top_k=request.top_k,
            settings=settings,
            retrieval_strategy=request.retrieval_strategy,
            document_id=request.document_id,
        )
    except DocumentRouteNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The requested document does not exist",
        ) from None
    except (RuntimeError, ValueError) as error:
        logger.error(
            "Retrieval failed: %s",
            sanitized_exception_message(
                error,
                settings.get_gemini_api_key(),
            ),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The retrieval service is temporarily unavailable",
        ) from None

    results = [
        {
            "rank": rank,
            "score": match["score"],
            "chunk_id": match["chunk_id"],
            "document_id": match["document_id"],
            "course": match["course"],
            "filename": match["filename"],
            "file_type": match.get("file_type", "pdf"),
            "page_number": match.get("page_number"),
            "entry_marker": match.get("entry_marker"),
            "citation_unit": match.get("citation_unit", "page"),
            "unit_number": match.get(
                "unit_number",
                match.get("page_number"),
            ),
            "section_heading": match.get("section_heading"),
            "slide_title": match.get("slide_title"),
            "matched_content_types": match.get(
                "matched_content_types",
                [match.get("content_type", "native_text")],
            ),
            "retrieval_sources": match.get("retrieval_sources", []),
            "collection_name": match["collection_name"],
            "embedding_model": match["embedding_model"],
            "backend_rank": match["backend_rank"],
            "backend_score": match.get("backend_score", match["score"]),
            "original_backend_score": match.get(
                "original_backend_score",
                match["score"],
            ),
            "common_rerank_score": match.get("common_rerank_score"),
            "text": match["text"],
        }
        for rank, match in enumerate(matches, start=1)
    ]
    response = {
        "question": request.question,
        "course": request.course,
        "document_id": request.document_id,
        "top_k": request.top_k,
        "retrieval_strategy": routing["strategy"],
        "results": results,
        "embedding_model": routing.get(
            "final_embedding_model",
            routing.get("common_reranking_model")
            or routing["queried_backends"][0]["embedding_model"],
        ),
        "collection_name": (
            routing["queried_backends"][0]["collection_name"]
            if (
                routing["queried_backends"]
                and (
                    request.document_id
                    or routing["strategy"]
                    in {
                        ARABIC_NARRATIVE_STRATEGY,
                        SINGLE_CORPUS_STRATEGY,
                    }
                )
            )
            else "multiple_active_collections"
        ),
        "embedding_models": sorted(
            {
                backend["embedding_model"]
                for backend in routing["queried_backends"]
            }
        ),
        "collection_names": [
            backend["collection_name"]
            for backend in routing["queried_backends"]
        ],
        "routing_reason": (
            "Exact document routing with its stored embedding backend"
            if request.document_id
            else (
                "Frozen Arabic Narrative Elements course route"
                if routing["strategy"] == ARABIC_NARRATIVE_STRATEGY
                else (
                    "Atomic visual child retrieval grouped into unique "
                    "parent pages"
                    if routing["strategy"] == VISUAL_PARENT_CHILD_STRATEGY
                    else (
                        "Dense retrieval from the promoted CoursePilot "
                        "Corpus v2 collection"
                        if routing["strategy"] == SINGLE_CORPUS_STRATEGY
                        else (
                            "Per-collection dense retrieval followed by BGE-M3 "
                            "common-space dense reranking"
                        )
                    )
                )
            )
        ),
        "routing": routing,
    }
    return response
