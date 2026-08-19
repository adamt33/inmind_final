"""Read-only, secret-free catalog assembly for CoursePilot clients."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.config import get_settings

DEFAULT_ROUTE_REGISTRY = Path("data/document_routes.json")
DEFAULT_CHUNKS_DIRECTORY = Path("data/chunks")

CATALOG_DOCUMENT_FIELDS = (
    "course",
    "document_id",
    "filename",
    "file_type",
    "citation_unit",
    "searchable",
    "embedding_model",
    "collection_name",
    "exact_document_routing_available",
)


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _nonblank_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _inferred_file_type(filename: str | None) -> str | None:
    if not filename:
        return None
    suffix = Path(filename).suffix.casefold().removeprefix(".")
    return suffix or None


def _inferred_citation_unit(file_type: str | None) -> str | None:
    return {
        "pdf": "page",
        "png": "image",
        "jpg": "image",
        "jpeg": "image",
        "pptx": "slide",
        "docx": "section",
        "txt": "section",
    }.get(file_type or "")


def _chunk_header(record: dict[str, Any]) -> dict[str, Any] | None:
    chunks = record.get("chunks")
    first_chunk = (
        chunks[0]
        if isinstance(chunks, list)
        and chunks
        and isinstance(chunks[0], dict)
        else {}
    )
    document_id = _nonblank_string(
        record.get("document_id") or first_chunk.get("document_id")
    )
    filename = _nonblank_string(
        record.get("filename") or first_chunk.get("filename")
    )
    if not document_id or not filename:
        return None
    file_type = _nonblank_string(
        record.get("file_type") or first_chunk.get("file_type")
    ) or _inferred_file_type(filename)
    citation_unit = _nonblank_string(
        record.get("citation_unit") or first_chunk.get("citation_unit")
    ) or _inferred_citation_unit(file_type)
    return {
        "course": _nonblank_string(
            record.get("course") or first_chunk.get("course")
        ),
        "document_id": document_id,
        "filename": filename,
        "file_type": file_type,
        "citation_unit": citation_unit,
        "searchable": bool(chunks),
        "embedding_model": _nonblank_string(
            record.get("embedding_model")
            or first_chunk.get("embedding_model")
        ),
        "collection_name": _nonblank_string(
            record.get("collection_name")
            or first_chunk.get("collection_name")
        ),
        "exact_document_routing_available": False,
    }


def _route_headers(registry_path: Path) -> dict[str, dict[str, Any]]:
    registry = _read_json_object(registry_path)
    documents = registry.get("documents") if registry else None
    if not isinstance(documents, dict):
        return {}
    headers = {}
    for key in sorted(documents, key=str.casefold):
        route = documents[key]
        if not isinstance(route, dict):
            continue
        document_id = _nonblank_string(route.get("document_id") or key)
        filename = _nonblank_string(route.get("filename"))
        if not document_id or not filename:
            continue
        file_type = _nonblank_string(route.get("file_type"))
        file_type = file_type or _inferred_file_type(filename)
        headers[document_id] = {
            "course": _nonblank_string(route.get("course")),
            "document_id": document_id,
            "filename": filename,
            "file_type": file_type,
            "citation_unit": (
                _nonblank_string(route.get("citation_unit"))
                or _inferred_citation_unit(file_type)
            ),
            "searchable": (
                route["searchable"]
                if isinstance(route.get("searchable"), bool)
                else True
            ),
            "embedding_model": _nonblank_string(
                route.get("embedding_model")
            ),
            "collection_name": _nonblank_string(
                route.get("collection_name")
            ),
            "exact_document_routing_available": True,
        }
    return headers


def build_coursepilot_catalog(
    *,
    registry_path: Path | None = None,
    chunks_directory: Path | None = None,
) -> dict[str, Any]:
    """Return deterministic safe metadata without document text or paths."""

    if registry_path is None or chunks_directory is None:
        settings = get_settings()
        registry_path = registry_path or Path(settings.routing_registry_path)
        chunks_directory = chunks_directory or Path(settings.chunks_dir)

    documents: dict[str, dict[str, Any]] = {}
    try:
        chunk_files = sorted(
            chunks_directory.glob("*.json"),
            key=lambda path: path.name.casefold(),
        )
    except OSError:
        chunk_files = []
    for chunk_path in chunk_files:
        record = _read_json_object(chunk_path)
        header = _chunk_header(record) if record else None
        if header is not None:
            documents.setdefault(header["document_id"], header)

    for document_id, route in _route_headers(registry_path).items():
        existing = documents.get(document_id, {})
        documents[document_id] = {
            field: (
                route.get(field)
                if route.get(field) is not None
                else existing.get(field)
            )
            for field in CATALOG_DOCUMENT_FIELDS
        }

    safe_documents = [
        {
            field: document.get(field)
            for field in CATALOG_DOCUMENT_FIELDS
        }
        for document in sorted(
            documents.values(),
            key=lambda item: (
                str(item.get("course") or "").casefold(),
                str(item.get("filename") or "").casefold(),
                str(item.get("document_id") or ""),
            ),
        )
    ]
    courses = sorted(
        {
            document["course"]
            for document in safe_documents
            if isinstance(document.get("course"), str)
            and document["course"]
        },
        key=str.casefold,
    )
    return {
        "schema_version": 1,
        "course_count": len(courses),
        "document_count": len(safe_documents),
        "courses": courses,
        "documents": safe_documents,
    }
