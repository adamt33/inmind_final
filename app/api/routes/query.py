import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from app.chunking import validate_course
from app.core.config import get_settings
from app.document_routing import (
    DocumentRouteNotFoundError,
    validate_document_id_filter,
)
from app.generation import generate_grounded_answer, sanitized_exception_message

router = APIRouter()
logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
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
    response_language: Literal["auto", "en", "ar"] = Field(
        default="auto",
        description=(
            "Optional answer-language control. Auto selects from the "
            "question and never from retrieved evidence."
        ),
    )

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


@router.post("/query")
def query(request: QueryRequest) -> dict[str, Any]:
    settings = get_settings()
    try:
        generation = generate_grounded_answer(
            question=request.question,
            course=request.course,
            top_k=request.top_k,
            retrieval_strategy=request.retrieval_strategy,
            response_language=request.response_language,
            settings=settings,
            **(
                {"document_id": request.document_id}
                if request.document_id is not None
                else {}
            ),
        )
    except DocumentRouteNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The requested document does not exist",
        ) from None
    except Exception as error:
        logger.error(
            "Query generation failed: %s",
            sanitized_exception_message(
                error,
                settings.get_gemini_api_key(),
            ),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The query service is temporarily unavailable",
        ) from None

    routing = generation.get("routing") or {
        "strategy": request.retrieval_strategy or "dense",
    }
    generation_diagnostics = generation.get("_generation_diagnostics")
    generation_diagnostics = (
        generation_diagnostics
        if isinstance(generation_diagnostics, dict)
        else {}
    )
    response = {
        "question": request.question,
        "course": request.course,
        "document_id": request.document_id,
        "answer": generation["answer"],
        "answerable": generation["answerable"],
        "model": generation_diagnostics.get(
            "model_name", settings.generation_model
        ),
        "retrieval_strategy": routing["strategy"],
        "citations": generation["citations"],
        "embedding_model": generation["embedding_model"],
        "collection_name": generation["collection_name"],
        "embedding_models": generation.get("embedding_models", []),
        "collection_names": generation.get("collection_names", []),
        "routing_reason": generation["routing_reason"],
        "routing": generation.get("routing"),
    }
    return response
