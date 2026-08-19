import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import fitz
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.chunking import chunk_extraction, validate_course
from app.core.config import get_settings
from app.document_routing import (
    register_document_route,
    select_embedding_backend,
)
from app.ingestion import (
    IMAGE_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    UNSUPPORTED_OFFICE_EXTENSIONS,
    InvalidDocumentError,
    NoExtractableNativeTextError,
    UnsupportedDocumentTypeError,
    extract_native_document,
    validate_image_mime,
)
from app.multimodal import (
    enrich_flagged_extraction_pages,
    process_standalone_image_with_cache,
    standalone_visual_point_from_record,
)
from app.vector_store import DOCUMENT_PREFIX, index_chunks
from app.visual_parent_child import atomic_visual_children_from_record

router = APIRouter()


class UploadSizeExceededError(ValueError):
    """Raised after the configured upload byte limit is reached."""


def _safe_filename(upload: UploadFile) -> str:
    original_name = upload.filename or ""
    safe_filename = Path(original_name.replace("\\", "/")).name
    if safe_filename in {"", ".", ".."} or "\x00" in safe_filename:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                "A filename ending in .pdf, .txt, .docx, .pptx, .png, "
                ".jpg, or .jpeg is required"
            ),
        )
    return safe_filename


def _validate_extension(safe_filename: str) -> str:
    extension = Path(safe_filename).suffix.casefold()
    if extension in UNSUPPORTED_OFFICE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                "Legacy .doc/.ppt and macro-enabled .docm/.pptm files "
                "are not supported"
            ),
        )
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                "Supported upload formats are PDF, UTF-8 TXT, DOCX, PPTX, "
                "PNG, and JPEG"
            ),
        )
    return extension


def _validate_declared_mime(
    extension: str,
    content_type: str | None,
) -> None:
    if extension not in IMAGE_EXTENSIONS:
        return
    try:
        validate_image_mime(extension, content_type)
    except InvalidDocumentError as error:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(error),
        ) from error


async def _save_upload(
    upload: UploadFile,
    destination: Path,
    maximum_bytes: int,
) -> None:
    received = 0
    with destination.open("wb") as output:
        while block := await upload.read(1024 * 1024):
            received += len(block)
            if received > maximum_bytes:
                raise UploadSizeExceededError
            output.write(block)


def _remove_failed_upload(upload_path: Path, document_upload_dir: Path) -> None:
    upload_path.unlink(missing_ok=True)
    try:
        document_upload_dir.rmdir()
    except OSError:
        pass


def _extraction_texts(extraction: dict[str, Any]) -> list[str]:
    units = extraction.get("units", extraction.get("pages", []))
    return [
        str(unit.get("text", ""))
        for unit in units
        if str(unit.get("text", "")).strip()
    ]


@router.post(
    "/ingest",
    summary="Ingest a native document or standalone PNG/JPEG image",
    description=(
        "Native PDF/TXT/DOCX/PPTX files use their established extraction "
        "paths. A standalone PNG or JPEG is validated locally, then the "
        "complete image is sent to Gemini Vision and cited as image 1."
    ),
    responses={
        413: {"description": "Upload exceeds the configured size limit"},
        415: {"description": "Unsupported document type"},
        422: {"description": "Invalid document or no extractable native text"},
        503: {"description": "Vector indexing is temporarily unavailable"},
    },
)
async def ingest_document(
    course: str | None = Form(
        default=None,
        description="Optional organizational label used only for filtering.",
    ),
    file: UploadFile = File(
        ...,
        description=(
            "A PDF, UTF-8 TXT, DOCX, PPTX, PNG, JPG, or JPEG file. "
            "Image MIME and decoded format must match the extension."
        ),
    ),
) -> dict[str, Any]:
    safe_filename = _safe_filename(file)
    extension = _validate_extension(safe_filename)
    try:
        _validate_declared_mime(extension, file.content_type)
    except HTTPException:
        await file.close()
        raise
    settings = get_settings()
    document_id = str(uuid4())
    UUID(document_id)
    normalized_course = (
        validate_course(course) if course is not None and course.strip() else None
    )
    upload_dir = Path(settings.upload_dir)
    extracted_dir = Path(settings.extracted_dir)
    document_upload_dir = upload_dir / document_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    document_upload_dir.mkdir(parents=False, exist_ok=False)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    upload_path = document_upload_dir / safe_filename

    try:
        await _save_upload(
            file,
            upload_path,
            maximum_bytes=settings.max_upload_bytes,
        )
        result = extract_native_document(
            path=upload_path,
            document_id=document_id,
            filename=safe_filename,
            course=normalized_course,
            low_text_threshold=settings.low_text_threshold,
            max_image_pixels=settings.max_image_pixels,
            max_image_dimension=settings.max_image_dimension,
        )
    except UploadSizeExceededError as error:
        _remove_failed_upload(upload_path, document_upload_dir)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="The upload exceeds the configured size limit",
        ) from error
    except UnsupportedDocumentTypeError as error:
        _remove_failed_upload(upload_path, document_upload_dir)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(error),
        ) from error
    except NoExtractableNativeTextError as error:
        _remove_failed_upload(upload_path, document_upload_dir)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except (
        InvalidDocumentError,
        fitz.FileDataError,
        fitz.EmptyFileError,
        ValueError,
        OSError,
    ) as error:
        _remove_failed_upload(upload_path, document_upload_dir)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Invalid or unreadable {extension.removeprefix('.').upper()} "
                "document"
            ),
        ) from error
    finally:
        await file.close()

    vision_records: list[dict[str, Any]] = []
    visual_points: list[dict[str, Any]] = []
    atomic_visual_points: list[dict[str, Any]] = []
    if extension == ".pdf":
        vision_records, visual_points = enrich_flagged_extraction_pages(
            extraction=result,
            pdf_path=upload_path,
            cache_dir=Path(settings.vision_cache_dir),
            vision_model=settings.vision_model,
            api_key=settings.get_gemini_api_key(),
        )
        for point in visual_points:
            point.update(
                {
                    "file_type": "pdf",
                    "citation_unit": "page",
                    "unit_number": point["page_number"],
                    "section_heading": None,
                    "slide_title": None,
                }
            )
        if settings.visual_parent_child_enabled:
            atomic_visual_points = [
                child
                for record in vision_records
                for child in atomic_visual_children_from_record(record)
            ]

    if extension in IMAGE_EXTENSIONS:
        image_record = process_standalone_image_with_cache(
            image_path=upload_path,
            document_id=document_id,
            filename=safe_filename,
            course=normalized_course,
            file_type=result["file_type"],
            mime_type=result["image_mime_type"],
            content_hash=result["content_hash"],
            cache_dir=Path(settings.vision_cache_dir),
            vision_model=settings.vision_model,
            api_key=settings.get_gemini_api_key(),
            max_attempts=settings.standalone_vision_max_attempts,
        )
        vision_records = [image_record]
        image_point = standalone_visual_point_from_record(image_record)
        if image_point is not None:
            visual_points = [image_point]
            result["status"] = "extracted_with_vision"
            result["warning"] = None
        elif image_record["status"] == "blank_confirmed":
            result["status"] = "blank_confirmed"
            result["warning"] = (
                "Vision confirmed that the image has no meaningful "
                "retrievable content; no vector was created."
            )
        else:
            result["status"] = image_record["status"]
            result["warning"] = (
                "The image does not have a searchable Vision representation; "
                "no vector was created."
            )
        result.update(
            {
                "vision_status": image_record["status"],
                "vision_prompt_version": image_record["prompt_version"],
                "vision_model": image_record["vision_model"],
                "vision_call_count": image_record["vision_call_count"],
                "vision_cache_key": image_record["cache_key"],
                "vision_success_count": int(bool(visual_points)),
                "blank_confirmed_count": int(
                    image_record["status"] == "blank_confirmed"
                ),
                "vision_failure_count": int(
                    image_record["status"]
                    in {"needs_vision", "vision_failed", "vision_unclear"}
                ),
                "searchable": bool(visual_points),
            }
        )

    document_text = "\n".join(
        [
            *_extraction_texts(result),
            *(point["text"] for point in visual_points if point["text"].strip()),
        ]
    )
    detected_languages, language_profile, backend = select_embedding_backend(
        document_text,
        settings,
    )
    has_visual_enrichment = bool(visual_points)
    result.update(
        {
            "detected_languages": detected_languages,
            "language_profile": language_profile,
            "embedding_model": backend.embedding_model,
            "collection_name": backend.collection_name,
            "embedding_dimension": None,
            "has_visual_enrichment": has_visual_enrichment,
            "storage": {
                "source_relative_path": f"{document_id}/{safe_filename}",
                "extraction_filename": f"{document_id}.json",
                "chunks_filename": f"{document_id}.json",
                "vision_cache_files": [
                    f"{record['cache_key']}.json"
                    for record in vision_records
                    if record.get("cache_key")
                ],
            },
        }
    )
    extraction_path = extracted_dir / f"{document_id}.json"

    try:
        chunk_result = chunk_extraction(
            result,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        chunks_dir = Path(settings.chunks_dir)
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunk_path = chunks_dir / f"{document_id}.json"
        routing_payload = {
            "detected_languages": detected_languages,
            "language_profile": language_profile,
            "embedding_model": backend.embedding_model,
            "collection_name": backend.collection_name,
            "has_visual_enrichment": has_visual_enrichment,
            "embedding_dimension": (
                settings.nomic_embedding_dimension
                if backend.backend == "nomic"
                else settings.bge_embedding_dimension
            ),
        }
        for point in [
            *chunk_result["chunks"],
            *visual_points,
            *atomic_visual_points,
        ]:
            point.update(routing_payload)
        chunk_result.update(routing_payload)
        chunk_result["atomic_visual_child_count"] = len(
            atomic_visual_points
        )
        chunk_result["embedding_dimension"] = None
        extraction_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        chunk_path.write_text(
            json.dumps(chunk_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        indexed_chunks, native_dimension = index_chunks(
            chunks=chunk_result["chunks"],
            qdrant_path=settings.qdrant_path,
            collection_name=backend.collection_name,
            ollama_base_url=settings.ollama_base_url,
            model=backend.embedding_model,
            batch_size=settings.embedding_batch_size,
            document_prefix=DOCUMENT_PREFIX if backend.backend == "nomic" else "",
        )
        indexed_visual_points, visual_dimension = index_chunks(
            chunks=visual_points,
            qdrant_path=settings.qdrant_path,
            collection_name=backend.collection_name,
            ollama_base_url=settings.ollama_base_url,
            model=backend.embedding_model,
            batch_size=settings.embedding_batch_size,
            document_prefix=DOCUMENT_PREFIX if backend.backend == "nomic" else "",
        )
        indexed_atomic_visual_points, atomic_dimension = index_chunks(
            chunks=atomic_visual_points,
            qdrant_path=settings.qdrant_path,
            collection_name=backend.collection_name,
            ollama_base_url=settings.ollama_base_url,
            model=backend.embedding_model,
            batch_size=settings.embedding_batch_size,
            document_prefix=(
                DOCUMENT_PREFIX if backend.backend == "nomic" else ""
            ),
        )
        embedding_dimension = (
            native_dimension
            or visual_dimension
            or atomic_dimension
            or (
            settings.nomic_embedding_dimension
            if backend.backend == "nomic"
            else settings.bge_embedding_dimension
            )
        )
        result["embedding_dimension"] = embedding_dimension
        chunk_result["embedding_dimension"] = embedding_dimension
        extraction_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        chunk_path.write_text(
            json.dumps(chunk_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        register_document_route(
            settings,
            {
                "document_id": document_id,
                "filename": safe_filename,
                "course": normalized_course,
                "file_type": result["file_type"],
                "citation_unit": result["citation_unit"],
                "detected_languages": detected_languages,
                "language_profile": language_profile,
                "embedding_model": backend.embedding_model,
                "collection_name": backend.collection_name,
                "embedding_dimension": embedding_dimension,
                "has_visual_enrichment": has_visual_enrichment,
                "status": result["status"],
                "searchable": bool(
                    chunk_result["chunks"] or visual_points
                ),
            },
        )
    except (RuntimeError, ValueError, OSError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document extracted but vector indexing failed",
        ) from error

    response = {
        key: value
        for key, value in result.items()
        if key not in {"pages", "units", "storage"}
    }
    response.update(
        {
            "total_chunks": chunk_result["total_chunks"],
            "indexed_chunks": indexed_chunks,
            "visual_points": len(visual_points),
            "indexed_visual_points": indexed_visual_points,
            "atomic_visual_children": len(atomic_visual_points),
            "indexed_atomic_visual_children": (
                indexed_atomic_visual_points
            ),
            "detected_languages": detected_languages,
            "language_profile": language_profile,
            "embedding_model": backend.embedding_model,
            "collection_name": backend.collection_name,
            "embedding_dimension": embedding_dimension,
            "has_visual_enrichment": has_visual_enrichment,
            "searchable": bool(chunk_result["chunks"] or visual_points),
        }
    )
    return response
