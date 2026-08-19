import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr
from qdrant_client import QdrantClient

from app.core.config import Settings
from app.generation import ABSTENTION_ANSWER, GenerationOutput
from app.main import app
from app.multimodal import VisionPageResult


def _settings(tmp_path: Path, **updates: Any) -> Settings:
    values = {
        "gemini_api_key": SecretStr("mock-vision-key"),
        "qdrant_path": str(tmp_path / "qdrant"),
        "multimodal_collection": "protected_multimodal",
        "nomic_documents_collection": "image_nomic",
        "bge_documents_collection": "image_bge",
        "routing_registry_path": str(tmp_path / "document_routes.json"),
        "upload_dir": str(tmp_path / "uploads"),
        "extracted_dir": str(tmp_path / "extracted"),
        "chunks_dir": str(tmp_path / "chunks"),
        "vision_cache_dir": str(tmp_path / "vision"),
        "multi_query_cache_dir": str(tmp_path / "multi_query"),
        "embedding_batch_size": 4,
        "nomic_embedding_dimension": 4,
        "bge_embedding_dimension": 4,
        "max_upload_bytes": 2 * 1024 * 1024,
        "max_image_pixels": 1_000_000,
        "max_image_dimension": 2_000,
    }
    values.update(updates)
    return Settings(**values)


def _patch_settings(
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


def _image_bytes(
    image_format: str,
    *,
    size: tuple[int, int] = (80, 50),
) -> bytes:
    output = BytesIO()
    Image.new("RGB", size, "white").save(output, format=image_format)
    return output.getvalue()


def _vision_result(text: str) -> VisionPageResult:
    return VisionPageResult(
        page_kind="mixed",
        has_meaningful_content=True,
        visible_text=text,
        visual_description=f"The standalone image visibly states: {text}",
        relationships=["The visible label is attached to its stated value."],
        content_summary=text,
        warnings=[],
    )


def _fake_embeddings(
    texts,
    model: str,
    ollama_base_url: str,
    prefix: str,
    batch_size: int,
) -> list[list[float]]:
    del model, ollama_base_url, prefix, batch_size
    anchors = ("orbit", "battery", "campus")
    vectors = []
    for text in texts:
        folded = text.casefold()
        vector = [float(anchor in folded) for anchor in anchors]
        vector.append(1.0 if not any(vector) else 0.0)
        vectors.append(vector)
    return vectors


def _prepare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    vision_text: str = (
        "This image contains the orbit project sensor threshold for the campus."
    ),
    settings_updates: dict[str, Any] | None = None,
) -> tuple[Settings, TestClient, list[dict[str, Any]]]:
    settings = _settings(tmp_path, **(settings_updates or {}))
    _patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.vector_store.embed_texts", _fake_embeddings)
    calls: list[dict[str, Any]] = []

    def fake_vision(**kwargs: Any) -> VisionPageResult:
        calls.append(kwargs)
        return _vision_result(vision_text)

    monkeypatch.setattr("app.multimodal.analyze_image_bytes", fake_vision)
    return settings, TestClient(app), calls


def _collection_count(settings: Settings, collection_name: str) -> int:
    client = QdrantClient(path=settings.qdrant_path)
    try:
        if not client.collection_exists(collection_name):
            return 0
        return client.count(collection_name, exact=True).count
    finally:
        client.close()


def _single_payload(
    settings: Settings,
    collection_name: str,
) -> dict[str, Any]:
    client = QdrantClient(path=settings.qdrant_path)
    try:
        records, _ = client.scroll(
            collection_name=collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        assert len(records) == 1
        return dict(records[0].payload or {})
    finally:
        client.close()


@pytest.mark.parametrize(
    ("filename", "image_format", "mime_type", "file_type"),
    [
        ("fact.png", "PNG", "image/png", "png"),
        ("photo.jpg", "JPEG", "image/jpeg", "jpeg"),
        ("photo.jpeg", "JPEG", "image/jpeg", "jpeg"),
        ("UPPER.PNG", "PNG", "image/png", "png"),
        ("UPPER.JPEG", "JPEG", "image/jpeg", "jpeg"),
    ],
)
def test_valid_images_ingest_retrieve_and_delete_with_image_citations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    image_format: str,
    mime_type: str,
    file_type: str,
) -> None:
    settings, client, vision_calls = _prepare(tmp_path, monkeypatch)

    response = client.post(
        "/ingest",
        data={"course": "Image Verification"},
        files={"file": (filename, _image_bytes(image_format), mime_type)},
    )

    assert response.status_code == 200
    body = response.json()
    document_id = body["document_id"]
    assert len(vision_calls) == 1
    assert vision_calls[0]["mime_type"] == mime_type
    assert body["filename"] == filename
    assert body["file_type"] == file_type
    assert body["citation_unit"] == "image"
    assert body["total_chunks"] == 0
    assert body["indexed_chunks"] == 0
    assert body["visual_points"] == 1
    assert body["indexed_visual_points"] == 1
    assert body["vision_call_count"] == 1
    assert body["status"] == "extracted_with_vision"
    assert body["searchable"] is True
    assert body["collection_name"] == settings.nomic_documents_collection
    assert _collection_count(settings, body["collection_name"]) == 1

    payload = _single_payload(settings, body["collection_name"])
    assert payload["document_id"] == document_id
    assert payload["filename"] == filename
    assert payload["file_type"] == file_type
    assert payload["citation_unit"] == "image"
    assert payload["unit_number"] == 1
    assert payload["page_number"] is None
    assert payload["content_type"] == "visual_description"
    assert payload["representation_type"] == "standalone_image_vision"
    assert payload["vision_status"] == "vision_succeeded"
    assert payload["embedding_dimension"] == 4
    assert len(payload["content_hash"]) == 64
    assert len(payload["vision_cache_key"]) == 64

    chunks = json.loads(
        (
            Path(settings.chunks_dir) / f"{document_id}.json"
        ).read_text(encoding="utf-8")
    )
    assert chunks["chunks"] == []
    retrieval = client.post(
        "/retrieve",
        json={
            "question": "What is the orbit project sensor threshold?",
            "document_id": document_id,
            "top_k": 5,
        },
    )
    assert retrieval.status_code == 200
    result = retrieval.json()["results"][0]
    assert result["document_id"] == document_id
    assert result["filename"] == filename
    assert result["file_type"] == file_type
    assert result["citation_unit"] == "image"
    assert result["unit_number"] == 1
    assert result["page_number"] is None
    assert result["matched_content_types"] == ["visual_description"]

    deleted = client.delete(f"/documents/{document_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_points"] == {body["collection_name"]: 1}
    assert not (Path(settings.upload_dir) / document_id).exists()
    assert not (Path(settings.extracted_dir) / f"{document_id}.json").exists()
    assert not (Path(settings.chunks_dir) / f"{document_id}.json").exists()
    assert not list(Path(settings.vision_cache_dir).glob("*.json"))
    assert client.delete(f"/documents/{document_id}").status_code == 404
    assert (
        client.post(
            "/retrieve",
            json={
                "question": "orbit project threshold",
                "document_id": document_id,
            },
        ).status_code
        == 404
    )


@pytest.mark.parametrize(
    ("vision_text", "expected_languages", "expected_collection"),
    [
        (
            "هذه الصورة تشرح استهلاك الطاقة في المبنى خلال ساعات المساء.",
            ["ar", "en"],
            "image_bge",
        ),
        (
            "The battery supports the campus عندما تنقطع الشبكة العامة.",
            ["ar", "en"],
            "image_bge",
        ),
    ],
)
def test_non_english_and_mixed_images_route_to_bge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    vision_text: str,
    expected_languages: list[str],
    expected_collection: str,
) -> None:
    _, client, _ = _prepare(
        tmp_path,
        monkeypatch,
        vision_text=vision_text,
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "language.png",
                _image_bytes("PNG"),
                "image/png",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["detected_languages"] == expected_languages
    assert response.json()["collection_name"] == expected_collection


@pytest.mark.parametrize(
    ("filename", "payload", "mime_type"),
    [
        ("jpeg-as.png", _image_bytes("JPEG"), "image/png"),
        ("png-as.jpg", _image_bytes("PNG"), "image/jpeg"),
        ("png-as.jpeg", _image_bytes("PNG"), "image/jpeg"),
        ("not-image.png", b"not an image", "image/png"),
        ("gif-as.png", b"GIF89a" + b"\x00" * 30, "image/png"),
        ("corrupt.png", _image_bytes("PNG")[:-12], "image/png"),
        ("corrupt.jpg", _image_bytes("JPEG")[:40] + b"broken", "image/jpeg"),
        ("truncated.jpeg", _image_bytes("JPEG")[:-2], "image/jpeg"),
    ],
)
def test_invalid_or_mislabeled_images_are_rejected_before_vision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    payload: bytes,
    mime_type: str,
) -> None:
    settings, client, vision_calls = _prepare(tmp_path, monkeypatch)

    response = client.post(
        "/ingest",
        files={"file": (filename, payload, mime_type)},
    )

    assert response.status_code == 422
    assert vision_calls == []
    assert not list(Path(settings.upload_dir).rglob("*.*"))
    assert not Path(settings.routing_registry_path).exists()


@pytest.mark.parametrize(
    ("filename", "actual_mime"),
    [
        ("fact.png", "image/jpeg"),
        ("fact.jpg", "image/png"),
        ("fact.jpeg", "application/octet-stream"),
    ],
)
def test_incorrect_image_mime_is_rejected_without_storage_or_vision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    actual_mime: str,
) -> None:
    settings, client, vision_calls = _prepare(tmp_path, monkeypatch)
    image_format = "PNG" if filename.endswith(".png") else "JPEG"

    response = client.post(
        "/ingest",
        files={"file": (filename, _image_bytes(image_format), actual_mime)},
    )

    assert response.status_code == 415
    assert vision_calls == []
    assert not Path(settings.upload_dir).exists()


def test_image_upload_size_and_decode_limits_are_enforced_before_vision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _image_bytes("PNG", size=(20, 20))
    settings, client, calls = _prepare(
        tmp_path,
        monkeypatch,
        settings_updates={"max_upload_bytes": len(image) - 1},
    )
    oversized = client.post(
        "/ingest",
        files={"file": ("large.png", image, "image/png")},
    )
    assert oversized.status_code == 413
    assert calls == []
    assert not list(Path(settings.upload_dir).rglob("*.*"))

    constrained = settings.model_copy(
        update={
            "max_upload_bytes": 2 * 1024 * 1024,
            "max_image_pixels": 300,
            "max_image_dimension": 15,
        }
    )
    _patch_settings(monkeypatch, constrained)
    unsafe = client.post(
        "/ingest",
        files={"file": ("unsafe.png", image, "image/png")},
    )
    assert unsafe.status_code == 422
    assert calls == []
    assert not list(Path(settings.upload_dir).rglob("*.*"))


@pytest.mark.parametrize(
    ("status_kind", "expected_status"),
    [
        ("blank", "blank_confirmed"),
        ("failure", "vision_failed"),
    ],
)
def test_blank_and_failed_vision_create_no_vector_but_remain_deletable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_kind: str,
    expected_status: str,
) -> None:
    settings = _settings(tmp_path)
    _patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.vector_store.embed_texts", _fake_embeddings)

    if status_kind == "blank":
        result = VisionPageResult(
            page_kind="blank",
            has_meaningful_content=False,
            visible_text="",
            visual_description="",
            relationships=[],
            content_summary="",
            warnings=[],
        )
        monkeypatch.setattr(
            "app.multimodal.analyze_image_bytes",
            lambda **kwargs: result,
        )
    else:
        def fail_vision(**kwargs: Any) -> VisionPageResult:
            raise RuntimeError("simulated Vision outage")

        monkeypatch.setattr(
            "app.multimodal.analyze_image_bytes",
            fail_vision,
        )

    client = TestClient(app)
    response = client.post(
        "/ingest",
        files={
            "file": (
                "state.png",
                _image_bytes("PNG"),
                "image/png",
            )
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == expected_status
    assert body["vision_status"] == expected_status
    assert body["searchable"] is False
    assert body["total_chunks"] == 0
    assert body["visual_points"] == 0
    assert body["indexed_visual_points"] == 0
    assert body["vision_call_count"] == (1 if status_kind == "blank" else 3)
    assert _collection_count(settings, settings.bge_documents_collection) == 0
    cache_files = list(Path(settings.vision_cache_dir).glob("*.json"))
    assert len(cache_files) == 1
    cache = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert cache["document_id"] == body["document_id"]
    assert cache["status"] == expected_status
    assert client.delete(f"/documents/{body['document_id']}").status_code == 200
    assert not cache_files[0].exists()


def test_global_retrieval_returns_at_most_five_unique_image_citations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, client, _ = _prepare(tmp_path, monkeypatch)
    document_ids = []
    for index in range(6):
        response = client.post(
            "/ingest",
            files={
                "file": (
                    f"global-{index}.png",
                    _image_bytes("PNG"),
                    "image/png",
                )
            },
        )
        assert response.status_code == 200
        document_ids.append(response.json()["document_id"])

    retrieval = client.post(
        "/retrieve",
        json={"question": "orbit project sensor threshold", "top_k": 5},
    )

    assert retrieval.status_code == 200
    results = retrieval.json()["results"]
    assert len(results) == 5
    assert len(
        {
            (
                result["document_id"],
                result["citation_unit"],
                result["unit_number"],
            )
            for result in results
        }
    ) == 5
    assert all(result["citation_unit"] == "image" for result in results)
    for document_id in document_ids:
        assert client.delete(f"/documents/{document_id}").status_code == 200
    assert _collection_count(settings, settings.nomic_documents_collection) == 0


def test_fabricated_image_source_id_is_rejected_and_metadata_is_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, client, _ = _prepare(tmp_path, monkeypatch)
    response = client.post(
        "/ingest",
        files={
            "file": (
                "citation.png",
                _image_bytes("PNG"),
                "image/png",
            )
        },
    )
    document_id = response.json()["document_id"]

    class FakeModels:
        def generate_content(self, **kwargs: Any) -> SimpleNamespace:
            del kwargs
            return SimpleNamespace(
                parsed=GenerationOutput(
                    answer="Invented answer",
                    answerable=True,
                    used_source_ids=["S9"],
                )
            )

    monkeypatch.setattr(
        "app.generation.genai.Client",
        lambda **kwargs: SimpleNamespace(models=FakeModels()),
    )
    query = client.post(
        "/query",
        json={
            "question": "What is shown?",
            "document_id": document_id,
        },
    )

    assert query.status_code == 200
    assert query.json()["answerable"] is False
    assert query.json()["answer"] == ABSTENTION_ANSWER
    assert query.json()["citations"] == []
    assert client.delete(f"/documents/{document_id}").status_code == 200


def test_ingest_openapi_documents_standalone_image_behavior() -> None:
    operation = app.openapi()["paths"]["/ingest"]["post"]
    assert "standalone PNG/JPEG image" in operation["summary"]
    assert "complete image is sent to Gemini Vision" in operation["description"]
    request_schema = operation["requestBody"]["content"][
        "multipart/form-data"
    ]["schema"]["$ref"].rsplit("/", 1)[-1]
    file_description = app.openapi()["components"]["schemas"][
        request_schema
    ]["properties"]["file"]["description"]
    assert "PNG" in file_description
    assert "JPEG" in file_description
