import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Path, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.document_deletion import (
    DocumentDeletionError,
    DocumentNotFoundError,
    delete_document,
)

router = APIRouter(tags=["documents"])
logger = logging.getLogger(__name__)


class DocumentDeletionResponse(BaseModel):
    status: Literal["deleted"] = "deleted"
    document_id: str
    deleted_points: dict[str, int] = Field(
        description="Matching points deleted from each Qdrant collection."
    )
    deleted_files: list[str] = Field(
        description="Project-relative storage artifacts deleted locally."
    )
    deleted_artifacts: int = Field(
        description="Number of local files deleted."
    )


class DocumentDeletionErrorDetail(BaseModel):
    status: Literal["error"] = "error"
    stage: str
    document_id: str
    message: str
    collection_name: str | None = None


class DocumentDeletionErrorResponse(BaseModel):
    detail: DocumentDeletionErrorDetail


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeletionResponse,
    summary="Delete an uploaded document and its indexed evidence",
    description=(
        "Deletes points whose payload exactly matches the document ID before "
        "removing safely attributable upload, extraction, chunk, and Vision "
        "cache files. Collections are never deleted."
    ),
    responses={
        404: {
            "description": "The document ID is unknown or already deleted.",
        },
        500: {
            "model": DocumentDeletionErrorResponse,
            "description": "Deletion failed during preflight, Qdrant, or storage cleanup.",
        },
    },
)
def delete_uploaded_document(
    document_id: str = Path(
        ...,
        description="Exact opaque document ID returned by POST /ingest.",
    ),
) -> DocumentDeletionResponse:
    settings = get_settings()
    try:
        result = delete_document(settings, document_id)
    except DocumentNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        ) from None
    except DocumentDeletionError as error:
        logger.error(
            "Document deletion failed at stage=%s document_id=%s collection=%s",
            error.stage,
            document_id,
            error.collection_name,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "status": "error",
                "stage": error.stage,
                "document_id": document_id,
                "message": str(error),
                "collection_name": error.collection_name,
            },
        ) from None

    return DocumentDeletionResponse(
        document_id=result.document_id,
        deleted_points=result.deleted_points,
        deleted_files=result.deleted_files,
        deleted_artifacts=result.deleted_artifacts,
    )
