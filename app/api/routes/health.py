from fastapi import APIRouter

from app.core.config import get_settings

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str | int]:
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "corpus_version": settings.corpus_version,
        "corpus_collection": settings.qdrant_collection,
        "corpus_document_count": settings.corpus_document_count,
    }
