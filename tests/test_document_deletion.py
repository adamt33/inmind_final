import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import fitz
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.document_deletion import DocumentDeletionError
from app.main import app
from app.vector_store import retrieve_chunks


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        gemini_api_key=None,
        qdrant_path=str(tmp_path / "qdrant"),
        qdrant_collection="test_documents",
        multimodal_collection="test_documents",
        nomic_documents_collection="test_documents",
        bge_documents_collection="test_documents",
        routing_registry_path=str(tmp_path / "document_routes.json"),
        upload_dir=str(tmp_path / "uploads"),
        extracted_dir=str(tmp_path / "extracted"),
        chunks_dir=str(tmp_path / "chunks"),
        vision_cache_dir=str(tmp_path / "vision"),
        multi_query_cache_dir=str(tmp_path / "multi_query"),
        low_text_threshold=10,
        embedding_batch_size=4,
    )


def _pdf_bytes(text: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def _fake_embeddings(
    texts,
    model: str,
    ollama_base_url: str,
    prefix: str,
    batch_size: int,
) -> list[list[float]]:
    del model, ollama_base_url, prefix, batch_size
    return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def _patch_endpoint_settings(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
) -> None:
    for module in (
        "app.api.routes.ingestion",
        "app.api.routes.documents",
        "app.api.routes.retrieval",
        "app.api.routes.query",
    ):
        monkeypatch.setattr(f"{module}.get_settings", lambda: settings)


def _upsert(
    settings: Settings,
    collection_name: str,
    payloads: list[dict[str, Any]],
) -> None:
    client = QdrantClient(path=settings.qdrant_path)
    try:
        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=4,
                    distance=models.Distance.COSINE,
                ),
            )
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1.0, 0.0, 0.0, 0.0],
                    payload=payload,
                )
                for payload in payloads
            ],
            wait=True,
        )
    finally:
        client.close()


def _payload(
    document_id: str,
    *,
    content_type: str = "native_text",
    suffix: str = "c0001",
) -> dict[str, Any]:
    return {
        "chunk_id": f"{document_id}:p0001:{suffix}",
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "course": "Deep Learning",
        "course_key": "deep_learning",
        "page_number": 1,
        "chunk_index": 1,
        "text": f"searchable evidence for {document_id}",
        "word_count": 4,
        "content_type": content_type,
    }


def _count(settings: Settings, collection_name: str) -> int:
    client = QdrantClient(path=settings.qdrant_path)
    try:
        return client.count(collection_name, exact=True).count
    finally:
        client.close()


def test_ingested_document_is_removed_everywhere_without_affecting_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _patch_endpoint_settings(monkeypatch, settings)
    monkeypatch.setattr("app.vector_store.embed_texts", _fake_embeddings)
    monkeypatch.setattr(
        "app.api.routes.ingestion.enrich_flagged_extraction_pages",
        lambda **kwargs: ([], []),
    )

    def fake_generation(
        question: str,
        course: str | None,
        top_k: int,
        settings: Settings,
        retrieval_strategy: str | None = None,
        response_language: str = "auto",
    ) -> dict[str, Any]:
        del course, retrieval_strategy, response_language
        matches = retrieve_chunks(
            question=question,
            top_k=top_k,
            qdrant_path=settings.qdrant_path,
            collection_name=settings.multimodal_collection,
            ollama_base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
            batch_size=settings.embedding_batch_size,
            unique_pages=True,
            retrieval_strategy="dense",
        )
        document_ids = [match["document_id"] for match in matches]
        return {
            "answer": " ".join(document_ids) if matches else "no evidence",
            "answerable": bool(matches),
            "citations": [
                {
                    "source_id": f"S{index}",
                    "course": match["course"],
                    "filename": match["filename"],
                    "page_number": match["page_number"],
                    "entry_marker": None,
                    "citation_unit": "page",
                    "chunk_id": match["chunk_id"],
                    "retrieval_score": match["score"],
                    "matched_content_types": match.get(
                        "matched_content_types",
                        [match.get("content_type", "native_text")],
                    ),
                    "retrieval_sources": [],
                }
                for index, match in enumerate(matches, start=1)
            ],
            "embedding_model": settings.ollama_embed_model,
            "collection_name": settings.multimodal_collection,
            "routing_reason": "test route",
        }

    monkeypatch.setattr(
        "app.api.routes.query.generate_grounded_answer",
        fake_generation,
    )
    client = TestClient(app)
    first = client.post(
        "/ingest",
        data={"course": "Deep Learning"},
        files={
            "file": (
                "target.pdf",
                _pdf_bytes("target document deletion evidence"),
                "application/pdf",
            )
        },
    )
    second = client.post(
        "/ingest",
        data={"course": "Deep Learning"},
        files={
            "file": (
                "unrelated.pdf",
                _pdf_bytes("unrelated document remains searchable"),
                "application/pdf",
            )
        },
    )
    assert first.status_code == 200
    assert second.status_code == 200
    target_id = first.json()["document_id"]
    unrelated_id = second.json()["document_id"]

    _upsert(
        settings,
        settings.multimodal_collection,
        [_payload(target_id, content_type="visual_description", suffix="visual")],
    )
    _upsert(
        settings,
        "secondary_with_target",
        [_payload(target_id), _payload(unrelated_id)],
    )
    _upsert(
        settings,
        "unrelated_collection",
        [_payload(unrelated_id)],
    )
    unaffected_count = _count(settings, "unrelated_collection")

    vision_dir = Path(settings.vision_cache_dir)
    vision_dir.mkdir(parents=True)
    target_cache = vision_dir / "target-cache.json"
    target_cache.write_text(
        json.dumps({"document_id": target_id}),
        encoding="utf-8",
    )
    unrelated_cache = vision_dir / "unrelated-cache.json"
    unrelated_cache.write_text(
        json.dumps({"document_id": unrelated_id}),
        encoding="utf-8",
    )

    before_retrieve = client.post(
        "/retrieve",
        json={"question": "deletion evidence", "top_k": 5},
    )
    before_query = client.post(
        "/query",
        json={"question": "deletion evidence", "top_k": 5},
    )
    assert before_retrieve.status_code == 200
    assert any(
        result["chunk_id"].startswith(target_id)
        for result in before_retrieve.json()["results"]
    )
    assert target_id in before_query.json()["answer"]

    deleted = client.delete(f"/documents/{target_id}")

    assert deleted.status_code == 200
    body = deleted.json()
    assert body["status"] == "deleted"
    assert body["document_id"] == target_id
    assert body["deleted_points"][settings.multimodal_collection] == 2
    assert body["deleted_points"]["secondary_with_target"] == 1
    assert body["deleted_artifacts"] == len(body["deleted_files"]) == 4
    assert not (Path(settings.upload_dir) / target_id).exists()
    assert not (Path(settings.extracted_dir) / f"{target_id}.json").exists()
    assert not (Path(settings.chunks_dir) / f"{target_id}.json").exists()
    assert not target_cache.exists()
    assert unrelated_cache.exists()
    registry = json.loads(
        Path(settings.routing_registry_path).read_text(encoding="utf-8")
    )
    assert target_id not in registry["documents"]
    assert unrelated_id in registry["documents"]

    after_retrieve = client.post(
        "/retrieve",
        json={"question": "deletion evidence", "top_k": 5},
    )
    after_query = client.post(
        "/query",
        json={"question": "deletion evidence", "top_k": 5},
    )
    assert after_retrieve.status_code == 200
    assert all(
        not result["chunk_id"].startswith(target_id)
        for result in after_retrieve.json()["results"]
    )
    assert target_id not in after_query.json()["answer"]
    assert any(
        result["chunk_id"].startswith(unrelated_id)
        for result in after_retrieve.json()["results"]
    )
    assert unrelated_id in after_query.json()["answer"]
    assert _count(settings, settings.multimodal_collection) == 1
    assert _count(settings, "unrelated_collection") == unaffected_count
    assert _count(settings, "secondary_with_target") == 1

    second_delete = client.delete(f"/documents/{target_id}")
    assert second_delete.status_code == 404


def test_path_traversal_document_id_cannot_delete_outside_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _patch_endpoint_settings(monkeypatch, settings)
    outside = tmp_path / "outside.json"
    outside.write_text("must remain", encoding="utf-8")

    response = TestClient(app).delete("/documents/..%5Coutside")

    assert response.status_code == 404
    assert outside.read_text(encoding="utf-8") == "must remain"


def test_qdrant_failure_preserves_local_document_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _patch_endpoint_settings(monkeypatch, settings)
    document_id = str(uuid4())
    for directory in (
        Path(settings.upload_dir),
        Path(settings.extracted_dir),
        Path(settings.chunks_dir),
    ):
        directory.mkdir(parents=True)
    source = Path(settings.upload_dir) / f"{document_id}.pdf"
    source.write_bytes(_pdf_bytes("preserve this source"))
    metadata = Path(settings.extracted_dir) / f"{document_id}.json"
    metadata.write_text(
        json.dumps({"document_id": document_id}),
        encoding="utf-8",
    )
    chunks = Path(settings.chunks_dir) / f"{document_id}.json"
    chunks.write_text(
        json.dumps({"document_id": document_id, "chunks": []}),
        encoding="utf-8",
    )
    _upsert(settings, "failure_collection", [_payload(document_id)])

    def fail_vector_deletion(*args, **kwargs) -> None:
        del args, kwargs
        raise DocumentDeletionError(
            "vector_deletion",
            "Unable to delete all matching vector points",
            collection_name="failure_collection",
        )

    monkeypatch.setattr(
        "app.document_deletion._delete_vector_points",
        fail_vector_deletion,
    )

    response = TestClient(app).delete(f"/documents/{document_id}")

    assert response.status_code == 500
    assert response.json()["detail"]["stage"] == "vector_deletion"
    assert source.exists()
    assert metadata.exists()
    assert chunks.exists()
    assert _count(settings, "failure_collection") == 1


def test_document_delete_operation_is_in_openapi_schema() -> None:
    operation = app.openapi()["paths"]["/documents/{document_id}"]["delete"]

    assert operation["summary"] == (
        "Delete an uploaded document and its indexed evidence"
    )
    assert operation["responses"]["200"]["content"]["application/json"][
        "schema"
    ]["$ref"].endswith("/DocumentDeletionResponse")
    assert "404" in operation["responses"]
    assert "500" in operation["responses"]
