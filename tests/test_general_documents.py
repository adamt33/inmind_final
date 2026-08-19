import json
from pathlib import Path
from typing import Any

import fitz
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.document_routing import (
    CollectionBackend,
    detect_document_language,
    retrieve_active_documents,
    select_embedding_backend,
)
from app.main import app
from app.vector_store import QUERY_PREFIX


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        corpus_version="v1",
        gemini_api_key=None,
        qdrant_path=str(tmp_path / "qdrant"),
        multimodal_collection="legacy_nomic",
        nomic_documents_collection="general_nomic",
        bge_documents_collection="general_bge",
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


@pytest.mark.parametrize(
    ("text", "languages", "classification", "backend"),
    [
        (
            "This is an English document and it contains the project notes.",
            ["en"],
            "english",
            "nomic",
        ),
        (
            "تشرح هذه الوثيقة استهلاك الطاقة في المبنى خلال ساعات المساء.",
            ["ar"],
            "arabic",
            "bge_m3",
        ),
        (
            "La batterie est active entre les heures de pointe du campus.",
            ["fr"],
            "french",
            "bge_m3",
        ),
        (
            "The battery is active عندما تكون الشبكة غير متاحة.",
            ["ar", "en"],
            "mixed",
            "bge_m3",
        ),
        ("X 123", [], "uncertain", "bge_m3"),
    ],
)
def test_content_language_selects_embedding_backend(
    tmp_path: Path,
    text: str,
    languages: list[str],
    classification: str,
    backend: str,
) -> None:
    settings = _settings(tmp_path)

    detected, profile, selected = select_embedding_backend(text, settings)

    assert detected == languages
    assert profile["classification"] == classification
    assert selected.backend == backend
    if backend == "nomic":
        assert selected.collection_name == settings.nomic_documents_collection
        assert selected.query_prefix == QUERY_PREFIX
    else:
        assert selected.collection_name == settings.bge_documents_collection
        assert selected.query_prefix == ""


def test_pdf_ingestion_without_course_persists_null_and_nomic_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.vector_store.embed_texts", _fake_embeddings)
    monkeypatch.setattr(
        "app.api.routes.ingestion.enrich_flagged_extraction_pages",
        lambda **kwargs: ([], []),
    )
    client = TestClient(app)

    response = client.post(
        "/ingest",
        files={
            "file": (
                "My Notes.pdf",
                _pdf_bytes(
                    "This is an English document and it contains the project notes."
                ),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200
    body = response.json()
    document_id = body["document_id"]
    assert body["course"] is None
    assert body["detected_languages"] == ["en"]
    assert body["language_profile"]["classification"] == "english"
    assert body["embedding_model"] == settings.ollama_embed_model
    assert body["collection_name"] == settings.nomic_documents_collection
    assert body["embedding_dimension"] == 4
    assert body["has_visual_enrichment"] is False
    extraction = json.loads(
        (
            Path(settings.extracted_dir) / f"{document_id}.json"
        ).read_text(encoding="utf-8")
    )
    assert extraction["course"] is None
    assert extraction["filename"] == "My Notes.pdf"
    assert extraction["collection_name"] == settings.nomic_documents_collection
    assert (
        Path(settings.upload_dir) / document_id / "My Notes.pdf"
    ).is_file()
    assert not any(
        extraction["course"] == artificial
        for artificial in ("Demo", "General", "Uncategorized")
    )
    registry = json.loads(
        Path(settings.routing_registry_path).read_text(encoding="utf-8")
    )
    assert registry["documents"][document_id]["course"] is None

    deleted = client.delete(f"/documents/{document_id}")
    assert deleted.status_code == 200
    assert not (Path(settings.upload_dir) / document_id).exists()
    assert client.delete(f"/documents/{document_id}").status_code == 404


def test_ingestion_swagger_marks_course_optional() -> None:
    operation = app.openapi()["paths"]["/ingest"]["post"]
    schema_reference = operation["requestBody"]["content"][
        "multipart/form-data"
    ]["schema"]["$ref"]
    schema_name = schema_reference.rsplit("/", 1)[-1]
    schema = app.openapi()["components"]["schemas"][schema_name]

    assert "file" in schema["required"]
    assert "course" not in schema["required"]
    assert "Optional organizational label" in schema["properties"][
        "course"
    ]["description"]


def test_existing_course_ingestion_request_remains_compatible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.vector_store.embed_texts", _fake_embeddings)
    monkeypatch.setattr(
        "app.api.routes.ingestion.enrich_flagged_extraction_pages",
        lambda **kwargs: ([], []),
    )

    response = TestClient(app).post(
        "/ingest",
        data={"course": "My Research Course"},
        files={
            "file": (
                "notes.pdf",
                _pdf_bytes("This is the course document with research notes."),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["course"] == "My Research Course"


def _match(
    document_id: str,
    page_number: int,
    score: float,
    course: str | None = None,
) -> dict[str, Any]:
    return {
        "score": score,
        "chunk_id": f"{document_id}:p{page_number:04d}:c0001",
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "course": course,
        "course_key": (
            course.lower().replace(" ", "_") if course else None
        ),
        "page_number": page_number,
        "text": f"evidence {document_id}",
        "content_type": "native_text",
    }


def test_global_retrieval_queries_each_backend_and_reranks_in_common_space(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    backends = [
        CollectionBackend(
            "nomic_collection",
            "nomic",
            settings.ollama_embed_model,
            QUERY_PREFIX,
            "test",
        ),
        CollectionBackend(
            "bge_collection",
            "bge_m3",
            settings.bge_embed_model,
            "",
            "test",
        ),
    ]
    monkeypatch.setattr(
        "app.document_routing.active_collection_backends",
        lambda unused: backends,
    )
    monkeypatch.setattr(
        "app.document_routing._existing_collection_names",
        lambda unused: {"nomic_collection", "bge_collection"},
    )
    calls = []

    def fake_retrieve_dense_matches(**kwargs):
        calls.append(kwargs)
        if kwargs["collection_name"] == "nomic_collection":
            return [_match("low-cosine-rank-one", 1, 0.01)]
        return [
            _match("bge-rank-one", 1, 0.02),
            _match("high-cosine-rank-two", 1, 0.99),
        ]

    monkeypatch.setattr(
        "app.document_routing.retrieve_dense_matches",
        fake_retrieve_dense_matches,
    )
    monkeypatch.setattr(
        "app.vector_store.embed_texts",
        lambda texts, **kwargs: [
            (
                [1.0, 0.0]
                if (
                    index == 0
                    or "high-cosine-rank-two" in text
                )
                else [0.0, 1.0]
            )
            for index, text in enumerate(texts)
        ],
    )

    results, routing = retrieve_active_documents(
        question="search all documents",
        course=None,
        top_k=5,
        settings=settings,
    )

    assert {call["collection_name"] for call in calls} == {
        "nomic_collection",
        "bge_collection",
    }
    assert {
        (call["model"], call["query_prefix"]) for call in calls
    } == {
        (settings.ollama_embed_model, QUERY_PREFIX),
        (settings.bge_embed_model, ""),
    }
    assert all(call["course_key"] is None for call in calls)
    ids = [result["document_id"] for result in results]
    assert ids[0] == "high-cosine-rank-two"
    assert results[0]["common_rerank_score"] == 1.0
    assert results[0]["backend_rank"] == 2
    assert results[0]["backend_score"] == 0.99
    assert routing["raw_scores_compared_across_models"] is False
    assert routing["strategy"] == "dense_multi_backend_bge_common_rerank"
    assert routing["common_reranking_model"] == settings.bge_embed_model
    assert routing["candidate_count_before_deduplication"] == 3
    assert routing["candidate_count_after_deduplication"] == 3


def test_course_is_only_a_filter_and_does_not_select_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    backends = [
        CollectionBackend(
            "nomic_collection",
            "nomic",
            settings.ollama_embed_model,
            QUERY_PREFIX,
            "test",
        ),
        CollectionBackend(
            "bge_collection",
            "bge_m3",
            settings.bge_embed_model,
            "",
            "test",
        ),
    ]
    monkeypatch.setattr(
        "app.document_routing.active_collection_backends",
        lambda unused: backends,
    )
    monkeypatch.setattr(
        "app.document_routing._existing_collection_names",
        lambda unused: {"nomic_collection", "bge_collection"},
    )
    calls = []
    monkeypatch.setattr(
        "app.document_routing.retrieve_dense_matches",
        lambda **kwargs: calls.append(kwargs) or [],
    )
    monkeypatch.setattr(
        "app.vector_store.embed_texts",
        lambda texts, **kwargs: [[1.0, 0.0] for _ in texts],
    )

    retrieve_active_documents(
        question="filtered search",
        course="My Research Course",
        top_k=5,
        settings=settings,
    )

    assert {call["collection_name"] for call in calls} == {
        "nomic_collection",
        "bge_collection",
    }
    assert {call["model"] for call in calls} == {
        settings.ollama_embed_model,
        settings.bge_embed_model,
    }
    assert all(
        call["course_key"] == "my_research_course" for call in calls
    )


def test_retrieve_and_query_accept_global_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieval_calls = []
    query_calls = []
    routing = {
        "strategy": "dense_multi_backend_bge_common_rerank",
        "common_reranking_model": "bge-m3:latest",
        "final_embedding_model": "bge-m3:latest",
        "course_filter": None,
        "document_id_filter": None,
        "queried_backends": [
            {
                "collection_name": "general_nomic",
                "backend": "nomic",
                "embedding_model": "nomic-embed-text:latest",
                "query_prefix": QUERY_PREFIX,
                "source": "test",
            }
        ],
        "raw_scores_compared_across_models": False,
    }
    monkeypatch.setattr(
        "app.api.routes.retrieval.retrieve_active_documents",
        lambda **kwargs: (
            retrieval_calls.append(kwargs)
            or [
                {
                    **_match("global-document", 1, 1 / 61),
                    "backend_score": 0.75,
                    "original_backend_score": 0.75,
                    "common_rerank_score": 0.9,
                    "collection_name": "general_nomic",
                    "embedding_model": "nomic-embed-text:latest",
                    "backend_rank": 1,
                    "retrieval_sources": ["dense"],
                }
            ],
            routing,
        ),
    )

    def fake_generation(**kwargs):
        query_calls.append(kwargs)
        return {
            "answer": "global answer",
            "answerable": True,
            "citations": [],
            "embedding_model": "bge-m3:latest",
            "collection_name": "multiple_active_collections",
            "embedding_models": ["nomic-embed-text:latest"],
            "collection_names": ["general_nomic"],
            "routing_reason": "test global routing",
            "routing": routing,
        }

    monkeypatch.setattr(
        "app.api.routes.query.generate_grounded_answer",
        fake_generation,
    )
    client = TestClient(app)

    retrieve_response = client.post(
        "/retrieve",
        json={"question": "search globally"},
    )
    query_response = client.post(
        "/query",
        json={"question": "answer globally"},
    )

    assert retrieve_response.status_code == 200
    assert query_response.status_code == 200
    assert retrieval_calls[0]["course"] is None
    assert query_calls[0]["course"] is None
    assert retrieve_response.json()["routing"][
        "raw_scores_compared_across_models"
    ] is False
    assert query_response.json()["routing"]["course_filter"] is None
