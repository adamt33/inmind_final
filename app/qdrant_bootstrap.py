"""Non-destructive embedded-to-server Qdrant bootstrap for Corpus v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from app.qdrant_connection import create_qdrant_client, validated_qdrant_url


class QdrantBootstrapError(RuntimeError):
    """Base class for sanitized bootstrap failures."""


class QdrantBootstrapConflictError(QdrantBootstrapError):
    """Raised when a pre-existing server collection is not safely resumable."""


@dataclass(frozen=True)
class BootstrapExpectations:
    collection: str
    point_count: int
    document_count: int
    vector_size: int
    distance: str = "Cosine"
    batch_size: int = 128


@dataclass(frozen=True)
class CollectionSignature:
    point_count: int
    document_count: int
    vector_size: int
    distance: str


def directory_fingerprint(path: Path) -> tuple[str, int]:
    """Hash a directory tree without changing or locking its files."""

    root = path.resolve()
    if not root.is_dir():
        raise QdrantBootstrapError("The embedded Qdrant source is unavailable")
    digest = hashlib.sha256()
    count = 0
    for file_path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = file_path.relative_to(root).as_posix()
        file_hash = hashlib.sha256()
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                file_hash.update(block)
        record = f"{relative}|{file_path.stat().st_size}|{file_hash.hexdigest()}\n"
        digest.update(record.encode("utf-8"))
        count += 1
    if count == 0:
        raise QdrantBootstrapError("The embedded Qdrant source is empty")
    return digest.hexdigest(), count


def _distance_name(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw).split(".")[-1].strip().casefold()


def _vector_parameters(client: Any, collection: str) -> tuple[int, str]:
    info = client.get_collection(collection)
    vectors = info.config.params.vectors
    if not isinstance(vectors, models.VectorParams):
        raise QdrantBootstrapConflictError(
            "Only one unnamed dense vector is supported"
        )
    return int(vectors.size), _distance_name(vectors.distance)


def _document_ids(client: Any, collection: str, batch_size: int) -> set[str]:
    document_ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            document_id = payload.get("document_id")
            if isinstance(document_id, str) and document_id.strip():
                document_ids.add(document_id.strip())
        if offset is None:
            break
    return document_ids


def collection_signature(
    client: Any,
    collection: str,
    *,
    batch_size: int,
) -> CollectionSignature:
    """Read the structural signature needed for safe migration decisions."""

    vector_size, distance = _vector_parameters(client, collection)
    point_count = int(
        client.count(collection_name=collection, exact=True).count
    )
    return CollectionSignature(
        point_count=point_count,
        document_count=len(_document_ids(client, collection, batch_size)),
        vector_size=vector_size,
        distance=distance,
    )


def _expected_signature(
    expectations: BootstrapExpectations,
) -> CollectionSignature:
    return CollectionSignature(
        point_count=expectations.point_count,
        document_count=expectations.document_count,
        vector_size=expectations.vector_size,
        distance=expectations.distance.casefold(),
    )


def _write_artifact(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_artifact(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _artifact_base(
    expectations: BootstrapExpectations,
    source_fingerprint: str,
    source_file_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "collection": expectations.collection,
        "expected": asdict(_expected_signature(expectations)),
        "source_tree_sha256": source_fingerprint,
        "source_file_count": source_file_count,
        "vectors_reembedded": False,
        "source_mutated": False,
    }


def _resume_is_authorized(
    artifact: dict[str, Any] | None,
    *,
    expectations: BootstrapExpectations,
    source_fingerprint: str,
) -> bool:
    if not artifact or artifact.get("status") not in {"copying", "failed"}:
        return False
    return (
        artifact.get("collection") == expectations.collection
        and artifact.get("source_tree_sha256") == source_fingerprint
        and artifact.get("expected") == asdict(_expected_signature(expectations))
        and artifact.get("resume_allowed") is True
    )


def _copy_points(
    source_client: Any,
    target_client: Any,
    expectations: BootstrapExpectations,
) -> int:
    copied = 0
    offset = None
    while True:
        points, offset = source_client.scroll(
            collection_name=expectations.collection,
            limit=expectations.batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        if points:
            target_client.upsert(
                collection_name=expectations.collection,
                points=[
                    models.PointStruct(
                        id=point.id,
                        vector=point.vector,
                        payload=point.payload,
                    )
                    for point in points
                ],
                wait=True,
            )
            copied += len(points)
        if offset is None:
            break
    return copied


def bootstrap_collection(
    *,
    source_client: Any,
    target_client: Any,
    expectations: BootstrapExpectations,
    artifact_path: Path,
    source_fingerprint: str,
    source_file_count: int,
) -> dict[str, Any]:
    """Copy or verify one collection without deletion or recreation."""

    base = _artifact_base(
        expectations, source_fingerprint, source_file_count
    )
    expected = _expected_signature(expectations)
    if not source_client.collection_exists(expectations.collection):
        raise QdrantBootstrapError("The frozen source collection is unavailable")
    source = collection_signature(
        source_client,
        expectations.collection,
        batch_size=expectations.batch_size,
    )
    if source != expected:
        raise QdrantBootstrapConflictError(
            "The frozen source collection signature does not match"
        )

    existing_artifact = _read_artifact(artifact_path)
    target_exists = target_client.collection_exists(expectations.collection)
    if target_exists:
        target = collection_signature(
            target_client,
            expectations.collection,
            batch_size=expectations.batch_size,
        )
        if target == expected:
            result = {
                **base,
                "status": "verified_existing",
                "source": asdict(source),
                "target": asdict(target),
                "copied_points_this_run": 0,
                "resume_allowed": False,
            }
            _write_artifact(artifact_path, result)
            return result
        structurally_resumable = (
            target.vector_size == expected.vector_size
            and target.distance == expected.distance
            and target.point_count <= expected.point_count
            and target.document_count <= expected.document_count
        )
        if not structurally_resumable or not _resume_is_authorized(
            existing_artifact,
            expectations=expectations,
            source_fingerprint=source_fingerprint,
        ):
            conflict = {
                **base,
                "status": "conflict",
                "error_category": "existing_collection_conflict",
                "source": asdict(source),
                "target": asdict(target),
                "resume_allowed": False,
            }
            _write_artifact(artifact_path, conflict)
            raise QdrantBootstrapConflictError(
                "The server collection conflicts with the frozen source"
            )
    else:
        target_client.create_collection(
            collection_name=expectations.collection,
            vectors_config=models.VectorParams(
                size=expectations.vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    copying = {
        **base,
        "status": "copying",
        "source": asdict(source),
        "resume_allowed": True,
    }
    _write_artifact(artifact_path, copying)
    try:
        copied = _copy_points(source_client, target_client, expectations)
        target = collection_signature(
            target_client,
            expectations.collection,
            batch_size=expectations.batch_size,
        )
        if target != expected:
            raise QdrantBootstrapConflictError(
                "The copied server collection failed structural validation"
            )
    except Exception as error:
        failed = {
            **base,
            "status": "failed",
            "error_category": type(error).__name__,
            "resume_allowed": True,
        }
        _write_artifact(artifact_path, failed)
        raise
    result = {
        **base,
        "status": "copied_and_verified",
        "source": asdict(source),
        "target": asdict(target),
        "copied_points_this_run": copied,
        "resume_allowed": False,
    }
    _write_artifact(artifact_path, result)
    return result


def bootstrap_from_paths(
    *,
    source_path: Path,
    target_url: str,
    expectations: BootstrapExpectations,
    artifact_path: Path,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Copy the read-only source into temp storage before opening it."""

    selected_url = validated_qdrant_url(target_url)
    if selected_url is None:
        raise ValueError("A Qdrant server URL is required")
    before, source_file_count = directory_fingerprint(source_path)
    with tempfile.TemporaryDirectory(prefix="coursepilot-qdrant-bootstrap-") as temp:
        safe_copy = Path(temp) / "embedded-source"
        shutil.copytree(source_path, safe_copy)
        source_client = QdrantClient(path=str(safe_copy))
        target_client = create_qdrant_client(
            path="unused-in-server-mode",
            url=selected_url,
            timeout_seconds=timeout_seconds,
        )
        try:
            result = bootstrap_collection(
                source_client=source_client,
                target_client=target_client,
                expectations=expectations,
                artifact_path=artifact_path,
                source_fingerprint=before,
                source_file_count=source_file_count,
            )
        finally:
            source_client.close()
            target_client.close()
    after, after_file_count = directory_fingerprint(source_path)
    if (after, after_file_count) != (before, source_file_count):
        raise QdrantBootstrapError(
            "The frozen source fingerprint changed during bootstrap"
        )
    result = {
        **result,
        "source_tree_sha256_after": after,
        "source_mutated": False,
    }
    _write_artifact(artifact_path, result)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Copy frozen Corpus v2 vectors to Qdrant server mode."
    )
    parser.add_argument("--source-path", type=Path, required=True)
    parser.add_argument("--target-url", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--expected-points", type=int, required=True)
    parser.add_argument("--expected-documents", type=int, required=True)
    parser.add_argument("--expected-dimension", type=int, required=True)
    parser.add_argument("--expected-distance", default="Cosine")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    if min(
        arguments.expected_points,
        arguments.expected_documents,
        arguments.expected_dimension,
        arguments.batch_size,
    ) <= 0:
        raise SystemExit("Bootstrap counts and batch size must be positive")
    expectations = BootstrapExpectations(
        collection=arguments.collection,
        point_count=arguments.expected_points,
        document_count=arguments.expected_documents,
        vector_size=arguments.expected_dimension,
        distance=arguments.expected_distance,
        batch_size=arguments.batch_size,
    )
    try:
        result = bootstrap_from_paths(
            source_path=arguments.source_path,
            target_url=arguments.target_url,
            expectations=expectations,
            artifact_path=arguments.artifact,
            timeout_seconds=arguments.timeout_seconds,
        )
    except Exception as error:
        raise SystemExit(
            f"CoursePilot Qdrant bootstrap failed safely ({type(error).__name__})."
        ) from None
    print(
        json.dumps(
            {
                "status": result["status"],
                "collection": result["collection"],
                "point_count": result["target"]["point_count"],
                "document_count": result["target"]["document_count"],
                "source_mutated": result["source_mutated"],
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
