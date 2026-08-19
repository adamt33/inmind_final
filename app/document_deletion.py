import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.document_routing import remove_document_route
from app.lexical_search import invalidate_page_bm25_cache

DOCUMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class DocumentNotFoundError(Exception):
    """Raised when trusted metadata does not identify the requested document."""


class DocumentDeletionError(Exception):
    def __init__(
        self,
        stage: str,
        message: str,
        collection_name: str | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.collection_name = collection_name


@dataclass(frozen=True)
class DocumentArtifact:
    path: Path
    display_path: str


@dataclass(frozen=True)
class DocumentDeletionPlan:
    document_id: str
    artifacts: tuple[DocumentArtifact, ...]
    point_counts: dict[str, int]


@dataclass(frozen=True)
class DocumentDeletionResult:
    document_id: str
    deleted_points: dict[str, int]
    deleted_files: list[str]

    @property
    def deleted_artifacts(self) -> int:
        return len(self.deleted_files)


def _validate_document_id(document_id: str) -> str:
    if (
        not DOCUMENT_ID_PATTERN.fullmatch(document_id)
        or document_id in {".", ".."}
        or "/" in document_id
        or "\\" in document_id
    ):
        raise DocumentNotFoundError
    return document_id


def _approved_file(root: Path, filename: str, label: str) -> DocumentArtifact:
    approved_root = root.resolve(strict=False)
    candidate = (approved_root / filename).resolve(strict=False)
    try:
        candidate.relative_to(approved_root)
    except ValueError as error:
        raise DocumentDeletionError(
            "preflight",
            f"Stored {label} target is outside its approved storage root",
        ) from error
    if candidate == approved_root:
        raise DocumentDeletionError(
            "preflight",
            f"Stored {label} target resolves to a storage root",
        )
    return DocumentArtifact(
        path=candidate,
        display_path=f"{label}/{candidate.name}",
    )


def _approved_relative_file(
    root: Path,
    relative_path: str,
    label: str,
) -> DocumentArtifact:
    relative = Path(relative_path)
    if relative.is_absolute():
        raise DocumentDeletionError(
            "preflight",
            f"Stored {label} target must be relative",
        )
    approved_root = root.resolve(strict=False)
    candidate = (approved_root / relative).resolve(strict=False)
    try:
        safe_relative = candidate.relative_to(approved_root)
    except ValueError as error:
        raise DocumentDeletionError(
            "preflight",
            f"Stored {label} target is outside its approved storage root",
        ) from error
    if candidate == approved_root:
        raise DocumentDeletionError(
            "preflight",
            f"Stored {label} target resolves to a storage root",
        )
    return DocumentArtifact(
        path=candidate,
        display_path=f"{label}/{safe_relative.as_posix()}",
    )


def _read_document_json(
    artifact: DocumentArtifact,
    document_id: str,
    stage: str,
) -> dict[str, Any]:
    try:
        record = json.loads(artifact.path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DocumentDeletionError(
            stage,
            "Stored document metadata is unreadable",
        ) from error
    if record.get("document_id") != document_id:
        raise DocumentDeletionError(
            stage,
            "Stored artifact document ID does not match the requested document",
        )
    return record


def _local_artifacts(
    settings: Settings,
    document_id: str,
) -> tuple[DocumentArtifact, ...]:
    metadata = _approved_file(
        Path(settings.extracted_dir),
        f"{document_id}.json",
        "extracted",
    )
    if not metadata.path.is_file():
        raise DocumentNotFoundError
    metadata_record = _read_document_json(
        metadata,
        document_id,
        "metadata_validation",
    )

    artifacts = []
    stored_source = metadata_record.get("storage", {}).get(
        "source_relative_path"
    )
    if isinstance(stored_source, str) and stored_source:
        source_parts = Path(stored_source).parts
        if (
            len(source_parts) != 2
            or source_parts[0] != document_id
            or source_parts[1] in {"", ".", ".."}
        ):
            raise DocumentDeletionError(
                "preflight",
                "Stored upload target is not attributable to this document",
            )
    source = (
        _approved_relative_file(
            Path(settings.upload_dir),
            stored_source,
            "uploads",
        )
        if isinstance(stored_source, str) and stored_source
        else _approved_file(
            Path(settings.upload_dir),
            f"{document_id}.pdf",
            "uploads",
        )
    )
    if source.path.exists():
        if not source.path.is_file():
            raise DocumentDeletionError(
                "preflight",
                "Stored upload target is not a regular file",
            )
        artifacts.append(source)

    chunks = _approved_file(
        Path(settings.chunks_dir),
        f"{document_id}.json",
        "chunks",
    )
    if chunks.path.exists():
        if not chunks.path.is_file():
            raise DocumentDeletionError(
                "preflight",
                "Stored chunk target is not a regular file",
            )
        _read_document_json(chunks, document_id, "chunk_validation")
        artifacts.append(chunks)

    vision_root = Path(settings.vision_cache_dir).resolve(strict=False)
    if vision_root.exists():
        if not vision_root.is_dir():
            raise DocumentDeletionError(
                "preflight",
                "Vision cache root is not a directory",
            )
        for cache_path in sorted(vision_root.glob("*.json")):
            cache = _approved_file(
                vision_root,
                cache_path.name,
                "vision",
            )
            try:
                record = json.loads(cache.path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if record.get("document_id") == document_id:
                artifacts.append(cache)

    artifacts.append(metadata)
    unique = []
    seen_paths = set()
    for artifact in artifacts:
        if artifact.path not in seen_paths:
            unique.append(artifact)
            seen_paths.add(artifact.path)
    return tuple(unique)


def _document_filter(document_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        ]
    )


def _discover_point_counts(
    qdrant_path: str,
    document_id: str,
) -> dict[str, int]:
    client = QdrantClient(path=qdrant_path)
    try:
        counts = {}
        for collection in client.get_collections().collections:
            count = client.count(
                collection_name=collection.name,
                count_filter=_document_filter(document_id),
                exact=True,
            ).count
            if count:
                counts[collection.name] = count
        return counts
    except Exception as error:
        raise DocumentDeletionError(
            "vector_discovery",
            "Unable to inspect vector collections",
        ) from error
    finally:
        client.close()


def plan_document_deletion(
    settings: Settings,
    document_id: str,
) -> DocumentDeletionPlan:
    validated_id = _validate_document_id(document_id)
    artifacts = _local_artifacts(settings, validated_id)
    point_counts = _discover_point_counts(
        settings.qdrant_path,
        validated_id,
    )
    return DocumentDeletionPlan(
        document_id=validated_id,
        artifacts=artifacts,
        point_counts=point_counts,
    )


def _delete_vector_points(
    settings: Settings,
    plan: DocumentDeletionPlan,
) -> None:
    if not plan.point_counts:
        return
    client = QdrantClient(path=settings.qdrant_path)
    mutated_collections: set[str] = set()
    current_collection = None
    try:
        for current_collection in plan.point_counts:
            client.delete(
                collection_name=current_collection,
                points_selector=models.FilterSelector(
                    filter=_document_filter(plan.document_id)
                ),
                wait=True,
            )
            mutated_collections.add(current_collection)
            remaining = client.count(
                collection_name=current_collection,
                count_filter=_document_filter(plan.document_id),
                exact=True,
            ).count
            if remaining:
                raise RuntimeError(
                    "Matching vector points remained after deletion"
                )
    except Exception as error:
        raise DocumentDeletionError(
            "vector_deletion",
            "Unable to delete all matching vector points",
            collection_name=current_collection,
        ) from error
    finally:
        client.close()
        invalidate_page_bm25_cache(
            settings.qdrant_path,
            mutated_collections,
        )


def delete_document(
    settings: Settings,
    document_id: str,
) -> DocumentDeletionResult:
    plan = plan_document_deletion(settings, document_id)

    # Local files remain intact unless every vector deletion and verification
    # succeeds.
    _delete_vector_points(settings, plan)
    try:
        remove_document_route(settings, plan.document_id)
    except RuntimeError as error:
        raise DocumentDeletionError(
            "routing_registry_cleanup",
            "Vector points were deleted but routing registry cleanup failed",
        ) from error

    deleted_files = []
    for artifact in plan.artifacts:
        try:
            artifact.path.unlink()
        except OSError as error:
            raise DocumentDeletionError(
                "local_cleanup",
                "Vector points were deleted but local artifact cleanup failed",
            ) from error
        deleted_files.append(artifact.display_path)

    document_upload_dir = (
        Path(settings.upload_dir).resolve(strict=False) / plan.document_id
    ).resolve(strict=False)
    upload_root = Path(settings.upload_dir).resolve(strict=False)
    if (
        document_upload_dir.parent == upload_root
        and document_upload_dir.is_dir()
    ):
        try:
            document_upload_dir.rmdir()
        except OSError:
            pass

    return DocumentDeletionResult(
        document_id=plan.document_id,
        deleted_points=dict(plan.point_counts),
        deleted_files=deleted_files,
    )
