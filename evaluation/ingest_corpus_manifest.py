"""Safely ingest one frozen CoursePilot corpus manifest into staging storage.

This runner intentionally bypasses the production upload endpoint. It preserves
manifest document IDs, uses one explicitly selected collection, writes metadata
only below a caller-provided staging root, and never invokes Vision or OCR.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from app.chunking import chunk_extraction
from app.core.config import Settings, get_settings
from app.document_routing import (
    register_document_route,
    validate_document_id_filter,
)
from app.ingestion import extract_native_document
from app.vector_store import DOCUMENT_PREFIX, index_chunks

EXPECTED_DOCUMENT_COUNT = 141
STATUS_SCHEMA_VERSION = 1
STATUS_FILENAME = "ingestion_status.json"
ROUTING_FILENAME = "document_routes.json"
SAFE_COLLECTION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
COURSE_ALIASES = {
    "LLMs": "Large Language Models",
    "Database": "Database Systems",
}


class CorpusIngestionError(RuntimeError):
    """Base class for safe, user-facing runner failures."""


class CorpusSafetyError(CorpusIngestionError):
    """Raised when the requested staging operation is unsafe."""


class CorpusManifestError(CorpusIngestionError):
    """Raised when frozen manifest provenance does not validate."""


class CorpusResumeError(CorpusIngestionError):
    """Raised when existing state cannot be resumed safely."""


class CorpusDocumentError(CorpusIngestionError):
    """Raised when one manifest document cannot produce searchable chunks."""


Extractor = Callable[..., dict[str, Any]]
Chunker = Callable[..., dict[str, Any]]
Indexer = Callable[..., tuple[int, int]]
CollectionExists = Callable[[Path, str], bool]
RouteRegistrar = Callable[[Settings, dict[str, Any]], None]


@dataclass(frozen=True)
class RunnerComponents:
    """Injectable integration boundaries used by deterministic tests."""

    extractor: Extractor = extract_native_document
    chunker: Chunker = chunk_extraction
    indexer: Indexer = index_chunks
    collection_exists: CollectionExists | None = None
    route_registrar: RouteRegistrar = register_document_route


@dataclass(frozen=True)
class RunnerConfig:
    manifest_path: Path
    expected_sha256: str
    qdrant_path: Path
    collection: str
    embedding_model: str
    metadata_root: Path
    project_root: Path


@dataclass(frozen=True)
class SafetyBoundaries:
    live_qdrant_path: Path
    live_chunks_dir: Path
    live_extracted_dir: Path
    live_upload_dir: Path
    live_routing_registry: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolved(path: Path, project_root: Path) -> Path:
    return (path if path.is_absolute() else project_root / path).resolve()


def _paths_overlap(first: Path, second: Path) -> bool:
    first = first.resolve()
    second = second.resolve()
    return (
        first == second
        or first in second.parents
        or second in first.parents
    )


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix=f"{path.stem}-",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CorpusManifestError("JSON input is unreadable") from error
    if not isinstance(value, dict):
        raise CorpusManifestError("JSON input must be an object")
    return value


def _default_collection_exists(qdrant_path: Path, collection: str) -> bool:
    client = QdrantClient(path=str(qdrant_path))
    try:
        return client.collection_exists(collection)
    finally:
        client.close()


def safety_boundaries_from_settings(
    settings: Settings,
    project_root: Path,
) -> SafetyBoundaries:
    """Resolve the live paths that a candidate run must never overlap."""

    return SafetyBoundaries(
        live_qdrant_path=_resolved(Path(settings.qdrant_path), project_root),
        live_chunks_dir=_resolved(Path(settings.chunks_dir), project_root),
        live_extracted_dir=_resolved(Path(settings.extracted_dir), project_root),
        live_upload_dir=_resolved(Path(settings.upload_dir), project_root),
        live_routing_registry=_resolved(
            Path(settings.routing_registry_path),
            project_root,
        ),
    )


def validate_staging_paths(
    config: RunnerConfig,
    boundaries: SafetyBoundaries,
) -> None:
    """Reject any candidate path capable of overlapping live RAG storage."""

    qdrant_path = _resolved(config.qdrant_path, config.project_root)
    metadata_root = _resolved(config.metadata_root, config.project_root)
    if _paths_overlap(qdrant_path, boundaries.live_qdrant_path):
        raise CorpusSafetyError(
            "Candidate Qdrant path overlaps the current live Qdrant path"
        )

    live_directories = (
        boundaries.live_chunks_dir,
        boundaries.live_extracted_dir,
        boundaries.live_upload_dir,
    )
    if any(_paths_overlap(metadata_root, live) for live in live_directories):
        raise CorpusSafetyError(
            "Candidate metadata root overlaps a live metadata directory"
        )

    candidate_files = (
        metadata_root / "chunks",
        metadata_root / "extracted",
        metadata_root / ROUTING_FILENAME,
        metadata_root / STATUS_FILENAME,
    )
    live_targets = (*live_directories, boundaries.live_routing_registry)
    if any(
        candidate.resolve() == live.resolve()
        for candidate in candidate_files
        for live in live_targets
    ):
        raise CorpusSafetyError(
            "Candidate metadata output resolves to a live metadata target"
        )
    if _paths_overlap(metadata_root, qdrant_path):
        raise CorpusSafetyError(
            "Candidate metadata and Qdrant paths must be separate"
        )


def _manifest_file_path(raw_path: Any, project_root: Path) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise CorpusManifestError("Manifest document path is missing")
    value = Path(raw_path)
    if value.is_absolute():
        raise CorpusManifestError("Manifest document paths must be project-relative")
    resolved = (project_root / value).resolve()
    if project_root.resolve() not in resolved.parents:
        raise CorpusManifestError("Manifest document path escapes the project root")
    return resolved


def validate_frozen_manifest(config: RunnerConfig) -> dict[str, Any]:
    """Validate manifest identity, cardinality, paths, and all file hashes."""

    manifest_path = _resolved(config.manifest_path, config.project_root)
    expected_hash = config.expected_sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise CorpusManifestError("Expected manifest SHA-256 is invalid")
    actual_hash = _sha256(manifest_path)
    if actual_hash != expected_hash:
        raise CorpusManifestError("Manifest SHA-256 does not match the expected value")

    manifest = _read_json_object(manifest_path)
    documents = manifest.get("documents")
    if not isinstance(documents, list) or len(documents) != EXPECTED_DOCUMENT_COUNT:
        raise CorpusManifestError(
            f"Manifest must contain exactly {EXPECTED_DOCUMENT_COUNT} documents"
        )

    document_ids: set[str] = set()
    canonical_paths: set[Path] = set()
    source_paths: set[Path] = set()
    hash_cache: dict[Path, str] = {}
    for entry in documents:
        if not isinstance(entry, dict):
            raise CorpusManifestError("Manifest document entry is malformed")
        try:
            document_id = validate_document_id_filter(entry["document_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise CorpusManifestError("Manifest document ID is invalid") from error
        if document_id in document_ids:
            raise CorpusManifestError("Manifest document IDs are not unique")
        document_ids.add(document_id)

        source_path = _manifest_file_path(
            entry.get("original_source_path"),
            config.project_root,
        )
        canonical_path = _manifest_file_path(
            entry.get("canonical_ingestion_path"),
            config.project_root,
        )
        if source_path in source_paths:
            raise CorpusManifestError("Manifest source paths are not unique")
        if canonical_path in canonical_paths:
            raise CorpusManifestError("Manifest canonical paths are not unique")
        source_paths.add(source_path)
        canonical_paths.add(canonical_path)
        if not source_path.is_file() or not canonical_path.is_file():
            raise CorpusManifestError("A manifest source or canonical file is missing")

        source_hash = str(entry.get("source_sha256") or "").lower()
        canonical_hash = str(entry.get("canonical_sha256") or "").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", source_hash) or not re.fullmatch(
            r"[0-9a-f]{64}", canonical_hash
        ):
            raise CorpusManifestError("Manifest document SHA-256 is invalid")
        for path, expected in (
            (source_path, source_hash),
            (canonical_path, canonical_hash),
        ):
            actual = hash_cache.setdefault(path, _sha256(path))
            if actual != expected:
                raise CorpusManifestError("Manifest document SHA-256 mismatch")

    return manifest


def resolved_course(source_course: str) -> str:
    """Apply only the two frozen compatibility aliases."""

    return COURSE_ALIASES.get(source_course, source_course)


def apply_manifest_metadata(
    extraction: dict[str, Any],
    entry: dict[str, Any],
) -> dict[str, Any]:
    """Attach safe provenance and preserve normalized-PPT slide identity."""

    prepared = copy.deepcopy(extraction)
    source_course = str(entry["course"])
    original_filename = Path(str(entry["original_source_path"])).name
    provenance = {
        "source_course": source_course,
        "original_filename": original_filename,
        "original_extension": str(entry["original_extension"]),
        "source_citation_unit": str(entry.get("source_citation_unit") or ""),
        "normalization_status": str(entry["normalization_status"]),
        "source_sha256": str(entry["source_sha256"]),
        "canonical_sha256": str(entry["canonical_sha256"]),
    }
    prepared.update(provenance)
    prepared["course"] = resolved_course(source_course)

    units = prepared.get("units", prepared.get("pages"))
    if not isinstance(units, list):
        raise CorpusManifestError("Extraction units are malformed")
    for unit in units:
        if not isinstance(unit, dict):
            raise CorpusManifestError("Extraction unit is malformed")
        unit.update(provenance)
        unit["course"] = prepared["course"]

    if entry["normalization_status"] == "normalized_legacy_ppt_to_pdf":
        if (
            prepared.get("file_type") != "pdf"
            or entry.get("original_extension") != ".ppt"
            or entry.get("canonical_extension") != ".pdf"
            or entry.get("slide_page_equivalence_verified") is not True
            or entry.get("original_slide_count")
            != entry.get("normalized_page_count")
        ):
            raise CorpusManifestError(
                "Normalized PPT provenance is not safely page/slide equivalent"
            )
        prepared["citation_unit"] = "slide"
        for unit in units:
            page_number = unit.get("page_number")
            if not isinstance(page_number, int) or page_number < 1:
                raise CorpusManifestError(
                    "Normalized PPT PDF requires 1-based page numbers"
                )
            unit["citation_unit"] = "slide"
            unit["unit_number"] = page_number
        if len(units) != entry.get("normalized_page_count"):
            raise CorpusManifestError(
                "Normalized PPT extraction page count changed"
            )
    return prepared


def apply_chunk_provenance(
    chunk_result: dict[str, Any],
    entry: dict[str, Any],
) -> dict[str, Any]:
    """Carry manifest provenance into every Qdrant payload."""

    prepared = copy.deepcopy(chunk_result)
    source_course = str(entry["course"])
    values = {
        "source_course": source_course,
        "original_filename": Path(str(entry["original_source_path"])).name,
        "original_extension": str(entry["original_extension"]),
        "source_citation_unit": str(entry.get("source_citation_unit") or ""),
        "normalization_status": str(entry["normalization_status"]),
        "source_sha256": str(entry["source_sha256"]),
        "canonical_sha256": str(entry["canonical_sha256"]),
    }
    prepared.update(values)
    for chunk in prepared.get("chunks", []):
        chunk.update(values)
    return prepared


def _initial_status(config: RunnerConfig, documents: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": STATUS_SCHEMA_VERSION,
        "manifest_sha256": config.expected_sha256.lower(),
        "collection": config.collection,
        "embedding_model": config.embedding_model,
        "qdrant_path": str(_resolved(config.qdrant_path, config.project_root)),
        "metadata_root": str(_resolved(config.metadata_root, config.project_root)),
        "vision_enabled": False,
        "ocr_enabled": False,
        "collection_initialized_by_runner": False,
        "documents": {
            entry["document_id"]: {
                "status": "pending",
                "document_id": entry["document_id"],
                "canonical_hash": entry["canonical_sha256"],
                "chunk_count": 0,
                "collection": config.collection,
                "error_category": None,
                "elapsed_seconds": 0.0,
            }
            for entry in documents
        },
    }


def _validate_resume_status(
    status: dict[str, Any],
    config: RunnerConfig,
    documents: list[dict[str, Any]],
) -> None:
    expected_ids = {entry["document_id"] for entry in documents}
    records = status.get("documents")
    if (
        status.get("schema_version") != STATUS_SCHEMA_VERSION
        or status.get("manifest_sha256") != config.expected_sha256.lower()
        or status.get("collection") != config.collection
        or status.get("embedding_model") != config.embedding_model
        or status.get("qdrant_path")
        != str(_resolved(config.qdrant_path, config.project_root))
        or not isinstance(records, dict)
        or set(records) != expected_ids
    ):
        raise CorpusResumeError("Existing ingestion status does not own this run")
    for entry in documents:
        record = records[entry["document_id"]]
        if (
            not isinstance(record, dict)
            or record.get("canonical_hash") != entry["canonical_sha256"]
            or record.get("collection") != config.collection
            or record.get("status") not in {"pending", "success", "failed"}
        ):
            raise CorpusResumeError("Existing document status is incompatible")


def _safe_error_category(stage: str, error: Exception) -> str:
    class_name = re.sub(
        r"[^a-z0-9]+",
        "_",
        type(error).__name__.casefold(),
    ).strip("_")
    return f"{stage}_{class_name or 'error'}"


def _document_metadata_paths(metadata_root: Path, document_id: str) -> tuple[Path, Path]:
    return (
        metadata_root / "extracted" / f"{document_id}.json",
        metadata_root / "chunks" / f"{document_id}.json",
    )


def _document_prefix(model: str, settings: Settings) -> str:
    if model == settings.ollama_embed_model:
        return DOCUMENT_PREFIX
    if model == settings.bge_embed_model:
        return ""
    raise CorpusSafetyError(
        "Embedding model must match a configured CoursePilot embedding backend"
    )


def run_ingestion(
    config: RunnerConfig,
    *,
    settings: Settings | None = None,
    boundaries: SafetyBoundaries | None = None,
    components: RunnerComponents | None = None,
) -> dict[str, Any]:
    """Run or safely resume one manifest-owned candidate ingestion."""

    project_root = config.project_root.resolve()
    resolved_config = RunnerConfig(
        manifest_path=_resolved(config.manifest_path, project_root),
        expected_sha256=config.expected_sha256.lower(),
        qdrant_path=_resolved(config.qdrant_path, project_root),
        collection=config.collection.strip(),
        embedding_model=config.embedding_model.strip(),
        metadata_root=_resolved(config.metadata_root, project_root),
        project_root=project_root,
    )
    if not SAFE_COLLECTION_PATTERN.fullmatch(resolved_config.collection):
        raise CorpusSafetyError("Target collection name is invalid")
    if not resolved_config.embedding_model:
        raise CorpusSafetyError("Embedding model must not be blank")

    base_settings = settings or get_settings()
    resolved_boundaries = boundaries or safety_boundaries_from_settings(
        base_settings,
        project_root,
    )
    validate_staging_paths(resolved_config, resolved_boundaries)
    manifest = validate_frozen_manifest(resolved_config)
    documents = manifest["documents"]
    document_prefix = _document_prefix(
        resolved_config.embedding_model,
        base_settings,
    )

    selected_components = components or RunnerComponents()
    collection_exists = (
        selected_components.collection_exists or _default_collection_exists
    )
    metadata_root = resolved_config.metadata_root
    status_path = metadata_root / STATUS_FILENAME
    existing_status = _read_json_object(status_path) if status_path.exists() else None
    if existing_status is None:
        if collection_exists(
            resolved_config.qdrant_path,
            resolved_config.collection,
        ):
            raise CorpusSafetyError(
                "Target collection already exists without matching resume state"
            )
        status = _initial_status(resolved_config, documents)
        _atomic_write_json(status_path, status)
    else:
        _validate_resume_status(existing_status, resolved_config, documents)
        status = existing_status
        target_exists = collection_exists(
            resolved_config.qdrant_path,
            resolved_config.collection,
        )
        if target_exists and not status.get("collection_initialized_by_runner"):
            raise CorpusResumeError(
                "Existing collection is not owned by this resumable run"
            )
        if not target_exists and any(
            record.get("status") == "success"
            for record in status["documents"].values()
        ):
            raise CorpusResumeError(
                "Successful resume records exist but the target collection is missing"
            )

    routing_settings = base_settings.model_copy(
        update={
            "qdrant_path": str(resolved_config.qdrant_path),
            "routing_registry_path": str(metadata_root / ROUTING_FILENAME),
            "chunks_dir": str(metadata_root / "chunks"),
            "extracted_dir": str(metadata_root / "extracted"),
            "upload_dir": str(metadata_root / "uploads-unused"),
        }
    )

    for entry in documents:
        document_id = entry["document_id"]
        record = status["documents"][document_id]
        extraction_path, chunks_path = _document_metadata_paths(
            metadata_root,
            document_id,
        )
        if record["status"] == "success":
            if not extraction_path.is_file() or not chunks_path.is_file():
                raise CorpusResumeError(
                    "Successful document metadata is missing from staging"
                )
            continue

        started = time.perf_counter()
        record.update(
            {
                "status": "pending",
                "chunk_count": 0,
                "error_category": None,
                "elapsed_seconds": 0.0,
            }
        )
        _atomic_write_json(status_path, status)
        stage = "extraction"
        try:
            canonical_path = _manifest_file_path(
                entry["canonical_ingestion_path"],
                project_root,
            )
            extraction = selected_components.extractor(
                path=canonical_path,
                document_id=document_id,
                filename=str(entry["canonical_filename"]),
                course=resolved_course(str(entry["course"])),
                low_text_threshold=base_settings.low_text_threshold,
                max_image_pixels=base_settings.max_image_pixels,
                max_image_dimension=base_settings.max_image_dimension,
            )
            extraction = apply_manifest_metadata(extraction, entry)
            if extraction.get("document_id") != document_id:
                raise CorpusDocumentError("Extractor changed the frozen document ID")

            stage = "chunking"
            chunks = selected_components.chunker(
                extraction,
                chunk_size=base_settings.chunk_size,
                chunk_overlap=base_settings.chunk_overlap,
            )
            chunks = apply_chunk_provenance(chunks, entry)
            if chunks.get("document_id") != document_id:
                raise CorpusDocumentError("Chunker changed the frozen document ID")
            chunk_records = chunks.get("chunks")
            if not isinstance(chunk_records, list) or not chunk_records:
                raise CorpusDocumentError("Document produced no searchable native chunks")
            if any(chunk.get("document_id") != document_id for chunk in chunk_records):
                raise CorpusDocumentError("Chunk payload changed the document ID")

            chunks.update(
                {
                    "embedding_model": resolved_config.embedding_model,
                    "collection_name": resolved_config.collection,
                    "embedding_dimension": None,
                }
            )
            for chunk in chunk_records:
                chunk.update(
                    {
                        "embedding_model": resolved_config.embedding_model,
                        "collection_name": resolved_config.collection,
                        "embedding_dimension": None,
                    }
                )
            extraction.update(
                {
                    "embedding_model": resolved_config.embedding_model,
                    "collection_name": resolved_config.collection,
                    "embedding_dimension": None,
                }
            )
            _atomic_write_json(extraction_path, extraction)
            _atomic_write_json(chunks_path, chunks)

            stage = "indexing"
            indexed_count, dimension = selected_components.indexer(
                chunks=chunk_records,
                qdrant_path=str(resolved_config.qdrant_path),
                collection_name=resolved_config.collection,
                ollama_base_url=base_settings.ollama_base_url,
                model=resolved_config.embedding_model,
                batch_size=base_settings.embedding_batch_size,
                document_prefix=document_prefix,
            )
            if indexed_count != len(chunk_records) or dimension <= 0:
                raise CorpusDocumentError("Vector index count or dimension is invalid")
            status["collection_initialized_by_runner"] = True
            record["chunk_count"] = len(chunk_records)
            chunks["embedding_dimension"] = dimension
            extraction["embedding_dimension"] = dimension
            for chunk in chunk_records:
                chunk["embedding_dimension"] = dimension
            _atomic_write_json(extraction_path, extraction)
            _atomic_write_json(chunks_path, chunks)
            _atomic_write_json(status_path, status)

            stage = "routing_metadata"
            selected_components.route_registrar(
                routing_settings,
                {
                    "document_id": document_id,
                    "filename": extraction["filename"],
                    "course": extraction["course"],
                    "source_course": extraction["source_course"],
                    "file_type": extraction["file_type"],
                    "citation_unit": extraction["citation_unit"],
                    "original_filename": extraction["original_filename"],
                    "original_extension": extraction["original_extension"],
                    "source_citation_unit": extraction["source_citation_unit"],
                    "normalization_status": extraction["normalization_status"],
                    "embedding_model": resolved_config.embedding_model,
                    "collection_name": resolved_config.collection,
                    "embedding_dimension": dimension,
                    "has_visual_enrichment": False,
                    "status": extraction["status"],
                    "searchable": True,
                },
            )
            record.update(
                {
                    "status": "success",
                    "error_category": None,
                    "elapsed_seconds": round(time.perf_counter() - started, 6),
                }
            )
        except Exception as error:  # noqa: BLE001 - stored as safe category only
            record.update(
                {
                    "status": "failed",
                    "error_category": _safe_error_category(stage, error),
                    "elapsed_seconds": round(time.perf_counter() - started, 6),
                }
            )
        finally:
            _atomic_write_json(status_path, status)

    return status


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest a frozen CoursePilot corpus manifest into isolated staging.",
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--qdrant-path", required=True, type=Path)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--metadata-root", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    config = RunnerConfig(
        manifest_path=arguments.manifest,
        expected_sha256=arguments.expected_sha256,
        qdrant_path=arguments.qdrant_path,
        collection=arguments.collection,
        embedding_model=arguments.embedding_model,
        metadata_root=arguments.metadata_root,
        project_root=Path.cwd(),
    )
    try:
        status = run_ingestion(config)
    except CorpusIngestionError as error:
        print(f"Corpus v2 ingestion refused safely: {error}", file=sys.stderr)
        return 2

    records = status["documents"].values()
    successful = sum(record["status"] == "success" for record in records)
    failed = sum(record["status"] == "failed" for record in records)
    pending = EXPECTED_DOCUMENT_COUNT - successful - failed
    print(
        json.dumps(
            {
                "collection": status["collection"],
                "successful": successful,
                "failed": failed,
                "pending": pending,
                "vision_enabled": False,
                "ocr_enabled": False,
            },
            indent=2,
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
