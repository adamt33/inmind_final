"""Isolated Arabic Narrative Elements BGE-M3 collection support.

The initializer copies no vectors from the promoted Nomic collection.  It
reuses only the already-normalized chunk text and citation payloads, embeds
those Arabic-course chunks with BGE-M3, and upserts the same stable point IDs
into a dedicated collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from app.chunking import normalize_course
from app.qdrant_connection import create_qdrant_client
from app.vector_store import embed_texts

ARABIC_COURSE = "Arabic Narrative Elements"
ARABIC_COURSE_KEY = normalize_course(ARABIC_COURSE)
ARABIC_BGE_COLLECTION = "coursepilot_corpus_v2_arabic_bge_m3"
ARABIC_BGE_MODEL = "bge-m3:latest"
ARABIC_BGE_DIMENSION = 1024
ARABIC_BGE_ROUTE_STATUS = "active"
SOURCE_SIGNATURE_FIELD = "arabic_bge_source_signature"

Embedder = Callable[[Sequence[str]], list[list[float]]]


def _course_filter() -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="course_key",
                match=models.MatchValue(value=ARABIC_COURSE_KEY),
            )
        ]
    )


def _source_signature(point_id: Any, payload: dict[str, Any]) -> str:
    authoritative = {
        "point_id": str(point_id),
        "chunk_id": payload.get("chunk_id"),
        "document_id": payload.get("document_id"),
        "course": payload.get("course"),
        "course_key": payload.get("course_key"),
        "citation_unit": payload.get("citation_unit"),
        "unit_number": payload.get("unit_number"),
        "page_number": payload.get("page_number"),
        "slide_number": payload.get("slide_number"),
        "text": payload.get("text"),
    }
    encoded = json.dumps(
        authoritative,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _scroll_all(
    client: QdrantClient,
    *,
    collection_name: str,
    scroll_filter: models.Filter | None = None,
    batch_size: int = 128,
) -> list[Any]:
    points: list[Any] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            return points


def _validate_source_points(points: list[Any]) -> None:
    if not points:
        raise RuntimeError("The promoted corpus contains no Arabic course points")
    ids: set[str] = set()
    for point in points:
        payload = point.payload or {}
        point_id = str(point.id)
        if point_id in ids:
            raise RuntimeError("The promoted corpus contains duplicate Arabic point IDs")
        ids.add(point_id)
        if payload.get("course") != ARABIC_COURSE:
            raise RuntimeError("An Arabic source point has an invalid canonical course")
        if payload.get("course_key") != ARABIC_COURSE_KEY:
            raise RuntimeError("An Arabic source point has an invalid course key")
        if not isinstance(payload.get("text"), str) or not payload["text"].strip():
            raise RuntimeError("An Arabic source point has no normalized text")
        if not payload.get("document_id") or not payload.get("chunk_id"):
            raise RuntimeError("An Arabic source point has incomplete provenance")
        unit_number = payload.get("unit_number", payload.get("page_number"))
        if not isinstance(unit_number, int) or unit_number < 1:
            raise RuntimeError("An Arabic source point has an invalid citation unit")


def initialize_arabic_bge_collection(
    *,
    source_collection: str,
    target_collection: str = ARABIC_BGE_COLLECTION,
    expected_points: int | None = None,
    batch_size: int = 32,
    client: QdrantClient | None = None,
    qdrant_path: str = "./data/qdrant_corpus_v2_staging",
    qdrant_url: str | None = None,
    qdrant_timeout_seconds: float = 10.0,
    ollama_base_url: str = "http://localhost:11434",
    embedding_model: str = ARABIC_BGE_MODEL,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Create or safely resume the dedicated Arabic BGE-M3 collection."""

    if source_collection == target_collection:
        raise ValueError("Source and target collections must be different")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    started = time.perf_counter()
    qdrant = client or create_qdrant_client(
        path=qdrant_path,
        url=qdrant_url,
        timeout_seconds=qdrant_timeout_seconds,
    )
    owns_client = client is None
    try:
        if not qdrant.collection_exists(source_collection):
            raise RuntimeError("The promoted source collection is unavailable")
        source_points = _scroll_all(
            qdrant,
            collection_name=source_collection,
            scroll_filter=_course_filter(),
            batch_size=max(batch_size, 64),
        )
        _validate_source_points(source_points)
        if expected_points is not None and len(source_points) != expected_points:
            raise RuntimeError("The Arabic source point count does not match the frozen expectation")

        if qdrant.collection_exists(target_collection):
            collection = qdrant.get_collection(target_collection)
            vectors = collection.config.params.vectors
            if not isinstance(vectors, models.VectorParams):
                raise RuntimeError("The Arabic target must use one dense vector")
            if (
                vectors.size != ARABIC_BGE_DIMENSION
                or vectors.distance != models.Distance.COSINE
            ):
                raise RuntimeError("The Arabic target collection configuration is incompatible")
            target_points = _scroll_all(
                qdrant,
                collection_name=target_collection,
                batch_size=max(batch_size, 64),
            )
        else:
            qdrant.create_collection(
                collection_name=target_collection,
                vectors_config=models.VectorParams(
                    size=ARABIC_BGE_DIMENSION,
                    distance=models.Distance.COSINE,
                ),
            )
            target_points = []

        source_by_id = {str(point.id): point for point in source_points}
        target_by_id = {str(point.id): point for point in target_points}
        extras = sorted(set(target_by_id) - set(source_by_id))
        if extras:
            raise RuntimeError("The Arabic target contains unexpected points")
        for point_id, point in target_by_id.items():
            expected = _source_signature(
                source_by_id[point_id].id,
                source_by_id[point_id].payload or {},
            )
            if (point.payload or {}).get(SOURCE_SIGNATURE_FIELD) != expected:
                raise RuntimeError("An existing Arabic target point has changed provenance")

        missing = [point for point in source_points if str(point.id) not in target_by_id]
        embedding_function = embedder or (
            lambda texts: embed_texts(
                texts,
                model=embedding_model,
                ollama_base_url=ollama_base_url,
                prefix="",
                batch_size=batch_size,
            )
        )
        embedded_points = 0
        for start in range(0, len(missing), batch_size):
            source_batch = missing[start : start + batch_size]
            vectors = embedding_function(
                [(point.payload or {})["text"] for point in source_batch]
            )
            if len(vectors) != len(source_batch) or any(
                len(vector) != ARABIC_BGE_DIMENSION for vector in vectors
            ):
                raise RuntimeError("BGE-M3 returned an invalid embedding dimension")
            points = []
            for point, vector in zip(source_batch, vectors, strict=True):
                source_payload = dict(point.payload or {})
                payload = {
                    **source_payload,
                    "embedding_model": embedding_model,
                    "collection_name": target_collection,
                    "embedding_dimension": ARABIC_BGE_DIMENSION,
                    SOURCE_SIGNATURE_FIELD: _source_signature(point.id, source_payload),
                }
                points.append(
                    models.PointStruct(id=point.id, vector=vector, payload=payload)
                )
            qdrant.upsert(
                collection_name=target_collection,
                points=points,
                wait=True,
            )
            embedded_points += len(points)

        final_points = _scroll_all(
            qdrant,
            collection_name=target_collection,
            batch_size=max(batch_size, 64),
        )
        final_ids = {str(point.id) for point in final_points}
        if final_ids != set(source_by_id):
            raise RuntimeError("The Arabic target point set is incomplete")
        _validate_source_points(final_points)
        document_count = len(
            {str((point.payload or {})["document_id"]) for point in final_points}
        )
        return {
            "status": "ready",
            "route_status": ARABIC_BGE_ROUTE_STATUS,
            "active_course": ARABIC_COURSE,
            "embedding_model": embedding_model,
            "collection_name": target_collection,
            "vector_dimension": ARABIC_BGE_DIMENSION,
            "source_point_count": len(source_points),
            "point_count": len(final_points),
            "document_count": document_count,
            "embedded_points_this_run": embedded_points,
            "reused_points": len(final_points) - embedded_points,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }
    finally:
        if owns_client:
            qdrant.close()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-collection", required=True)
    parser.add_argument("--target-collection", default=ARABIC_BGE_COLLECTION)
    parser.add_argument("--expected-points", type=int, required=True)
    parser.add_argument("--qdrant-path", default="./data/qdrant_corpus_v2_staging")
    parser.add_argument("--qdrant-url")
    parser.add_argument("--ollama-base-url", required=True)
    parser.add_argument("--embedding-model", default=ARABIC_BGE_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--artifact", type=Path)
    args = parser.parse_args()
    result = initialize_arabic_bge_collection(
        source_collection=args.source_collection,
        target_collection=args.target_collection,
        expected_points=args.expected_points,
        qdrant_path=args.qdrant_path,
        qdrant_url=args.qdrant_url,
        ollama_base_url=args.ollama_base_url,
        embedding_model=args.embedding_model,
        batch_size=args.batch_size,
    )
    if args.artifact:
        _atomic_write_json(args.artifact, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
