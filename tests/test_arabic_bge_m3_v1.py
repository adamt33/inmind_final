from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from qdrant_client import QdrantClient, models

from app import document_routing, mcp_server
from app.arabic_bge_m3 import (
    ARABIC_BGE_COLLECTION,
    ARABIC_BGE_DIMENSION,
    ARABIC_BGE_MODEL,
    ARABIC_COURSE,
    SOURCE_SIGNATURE_FIELD,
    initialize_arabic_bge_collection,
)
from app.core.config import Settings
from evaluation.run_arabic_bge_m3_comparison import apply_gate, score_ranking


def _settings(**overrides: object) -> Settings:
    values = {
        "corpus_version": "v2",
        "qdrant_path": "unused",
        "qdrant_collection": "coursepilot_corpus_v2_nomic",
        "ollama_embed_model": "nomic-embed-text:latest",
        "bge_embed_model": ARABIC_BGE_MODEL,
        "arabic_bge_m3_enabled": True,
        "arabic_bge_m3_collection": ARABIC_BGE_COLLECTION,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _match(course: str, model: str, collection: str) -> dict[str, object]:
    return {
        "score": 0.9,
        "backend_score": 0.9,
        "text": "safe fixture",
        "course": course,
        "course_key": course.lower().replace(" ", "_"),
        "filename": "fixture.docx",
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
        "citation_unit": "section",
        "unit_number": 1,
        "collection_name": collection,
        "embedding_model": model,
        "embedding_backend": "bge_m3" if model == ARABIC_BGE_MODEL else "nomic",
        "backend_rank": 1,
        "retrieval_sources": ["dense"],
    }


def test_exact_arabic_course_selects_bge_m3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        document_routing,
        "_settings_collection_names",
        lambda settings: {settings.qdrant_collection, settings.arabic_bge_m3_collection},
    )
    monkeypatch.setattr(
        document_routing,
        "_rank_backend_matches",
        lambda **kwargs: [
            _match(
                ARABIC_COURSE,
                kwargs["backend"].embedding_model,
                kwargs["backend"].collection_name,
            )
        ],
    )
    matches, routing = document_routing.retrieve_active_documents(
        question="ما الفرق؟", course=ARABIC_COURSE, top_k=5, settings=_settings()
    )
    assert routing["final_embedding_model"] == ARABIC_BGE_MODEL
    assert routing["queried_backends"][0]["collection_name"] == ARABIC_BGE_COLLECTION
    assert routing["vector_dimension"] == ARABIC_BGE_DIMENSION
    assert matches[0]["course"] == ARABIC_COURSE


@pytest.mark.parametrize("course", ["Deep Learning", "Signals and Systems"])
def test_other_courses_remain_nomic(
    monkeypatch: pytest.MonkeyPatch, course: str
) -> None:
    settings = _settings()
    monkeypatch.setattr(
        document_routing,
        "_global_candidates",
        lambda **kwargs: (
            [_match(course, settings.ollama_embed_model, settings.qdrant_collection)],
            [
                {
                    "collection_name": settings.qdrant_collection,
                    "embedding_model": settings.ollama_embed_model,
                    "candidate_count": 1,
                }
            ],
        ),
    )
    matches, routing = document_routing.retrieve_active_documents(
        question="Explain it", course=course, top_k=5, settings=settings
    )
    assert routing["final_embedding_model"] == "nomic-embed-text:latest"
    assert routing["queried_backends"][0]["collection_name"] == settings.qdrant_collection
    assert matches[0]["embedding_model"] == "nomic-embed-text:latest"


def test_case_invalid_arabic_value_cannot_activate_bge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    called = {"global": False}

    def fake_global(**kwargs: object):
        called["global"] = True
        return [], [
            {
                "collection_name": settings.qdrant_collection,
                "embedding_model": settings.ollama_embed_model,
                "candidate_count": 0,
            }
        ]

    monkeypatch.setattr(document_routing, "_global_candidates", fake_global)
    _, routing = document_routing.retrieve_active_documents(
        question="test",
        course="arabic narrative elements",
        top_k=5,
        settings=settings,
    )
    assert called["global"] is True
    assert routing["final_embedding_model"] == "nomic-embed-text:latest"


def test_missing_arabic_collection_fails_only_arabic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    monkeypatch.setattr(
        document_routing,
        "_settings_collection_names",
        lambda unused: {settings.qdrant_collection},
    )
    with pytest.raises(RuntimeError, match="Arabic BGE-M3 retrieval capability"):
        document_routing.retrieve_active_documents(
            question="test", course=ARABIC_COURSE, top_k=5, settings=settings
        )

    monkeypatch.setattr(
        document_routing,
        "_global_candidates",
        lambda **kwargs: ([], [{
            "collection_name": settings.qdrant_collection,
            "embedding_model": settings.ollama_embed_model,
            "candidate_count": 0,
        }]),
    )
    _, routing = document_routing.retrieve_active_documents(
        question="test", course="Deep Learning", top_k=5, settings=settings
    )
    assert routing["final_embedding_model"] == settings.ollama_embed_model


def _source_payload(index: int) -> dict[str, object]:
    return {
        "text": f"نص عربي {index}",
        "course": ARABIC_COURSE,
        "source_course": ARABIC_COURSE,
        "course_key": "arabic_narrative_elements",
        "filename": f"source-{index}.docx",
        "file_type": "docx",
        "document_id": f"doc-{index}",
        "chunk_id": f"chunk-{index}",
        "citation_unit": "section",
        "unit_number": 1,
        "embedding_model": "nomic-embed-text:latest",
    }


def test_initializer_preserves_ids_citations_and_is_idempotent() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="nomic",
        vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
    )
    client.upsert(
        collection_name="nomic",
        points=[
            models.PointStruct(id=index + 1, vector=[0.1] * 768, payload=_source_payload(index))
            for index in range(2)
        ],
        wait=True,
    )
    embed_calls = {"count": 0}

    def fake_embed(texts):
        embed_calls["count"] += 1
        return [[0.2] * ARABIC_BGE_DIMENSION for _ in texts]

    first = initialize_arabic_bge_collection(
        source_collection="nomic",
        target_collection=ARABIC_BGE_COLLECTION,
        expected_points=2,
        client=client,
        embedder=fake_embed,
    )
    second = initialize_arabic_bge_collection(
        source_collection="nomic",
        target_collection=ARABIC_BGE_COLLECTION,
        expected_points=2,
        client=client,
        embedder=fake_embed,
    )
    points, _ = client.scroll(
        collection_name=ARABIC_BGE_COLLECTION,
        limit=10,
        with_payload=True,
        with_vectors=False,
    )
    assert first["embedded_points_this_run"] == 2
    assert second["embedded_points_this_run"] == 0
    assert second["reused_points"] == 2
    assert embed_calls["count"] == 1
    assert {point.id for point in points} == {1, 2}
    assert all((point.payload or {}).get(SOURCE_SIGNATURE_FIELD) for point in points)
    assert all((point.payload or {})["citation_unit"] == "section" for point in points)
    assert all((point.payload or {})["embedding_model"] == ARABIC_BGE_MODEL for point in points)
    client.close()


def test_initializer_rejects_wrong_vector_dimension() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="nomic",
        vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
    )
    client.upsert(
        collection_name="nomic",
        points=[models.PointStruct(id=1, vector=[0.1] * 768, payload=_source_payload(1))],
        wait=True,
    )
    with pytest.raises(RuntimeError, match="embedding dimension"):
        initialize_arabic_bge_collection(
            source_collection="nomic",
            expected_points=1,
            client=client,
            embedder=lambda texts: [[0.2] * 768 for _ in texts],
        )
    client.close()


def test_mcp_safe_route_metadata_allowlist() -> None:
    safe = mcp_server._safe_routing_metadata(
        {
            "strategy": "dense_course_specific_embedding",
            "final_embedding_model": ARABIC_BGE_MODEL,
            "vector_dimension": ARABIC_BGE_DIMENSION,
            "active_course": ARABIC_COURSE,
            "result_count": 5,
            "latency_ms": 12.3,
            "route_status": "active",
            "raw_text": "must not leak",
            "filesystem_path": Path("private"),
            "queried_backends": [
                {
                    "collection_name": ARABIC_BGE_COLLECTION,
                    "embedding_model": ARABIC_BGE_MODEL,
                    "raw_vector": [1.0],
                }
            ],
        }
    )
    assert safe["vector_dimension"] == 1024
    assert safe["active_course"] == ARABIC_COURSE
    assert safe["result_count"] == 5
    assert "raw_text" not in safe
    assert "filesystem_path" not in safe
    assert "raw_vector" not in safe["queried_backends"][0]


def test_docker_initializes_both_embedding_models_and_arabic_collection() -> None:
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert services["embedding-model-init"]["command"] == [
        "pull",
        "nomic-embed-text:latest",
    ]
    assert services["embedding-bge-model-init"]["command"] == [
        "pull",
        "bge-m3:latest",
    ]
    initializer = services["arabic-bge-init"]
    assert "coursepilot_corpus_v2_arabic_bge_m3" in initializer["command"]
    assert "21" in initializer["command"]
    assert "arabic-bge-init" not in services["mcp-server"]["depends_on"]
    assert services["mcp-server"]["environment"]["ARABIC_BGE_M3_ENABLED"] == (
        "true"
    )
    models_file = Path("docker/embedding-runtime/models.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    assert models_file == ["nomic-embed-text:latest", "bge-m3:latest"]


def test_comparison_scoring_uses_unique_authoritative_units() -> None:
    case = {
        "expected_units": [
            {"document_id": "doc-1", "citation_unit": "section", "unit_number": 1},
            {"document_id": "doc-2", "citation_unit": "section", "unit_number": 1},
        ]
    }
    ranking = [
        {
            "document_id": "doc-1",
            "citation_unit": "section",
            "unit_number": 1,
            "course": ARABIC_COURSE,
        },
        {
            "document_id": "doc-1",
            "citation_unit": "section",
            "unit_number": 1,
            "course": ARABIC_COURSE,
        },
        {
            "document_id": "doc-2",
            "citation_unit": "section",
            "unit_number": 1,
            "course": ARABIC_COURSE,
        },
    ]
    scored = score_ranking(case, ranking)
    assert scored["precision_at_5"] == 1.0
    assert scored["recall_at_5"] == 1.0
    assert scored["complete_evidence_success"] is True
    assert scored["reciprocal_rank_at_10"] == 1.0


def test_adoption_gate_requires_quality_safety_and_meaningful_gain() -> None:
    nomic = {
        "recall_at_5": 1.0,
        "complete_evidence_success_rate": 1.0,
        "reciprocal_rank_at_10": 0.8,
        "ar_mrr_at_10": 0.8,
        "en_mrr_at_10": 0.5,
    }
    bge = {
        "recall_at_5": 1.0,
        "complete_evidence_success_rate": 1.0,
        "reciprocal_rank_at_10": 0.9,
        "ar_mrr_at_10": 0.9,
        "en_mrr_at_10": 0.5,
        "course_purity": 1.0,
        "wrong_course_count": 0,
        "citation_metadata_valid_rate": 1.0,
    }
    assert apply_gate(nomic, bge)["decision"] == "adopt"
    bge["recall_at_5"] = 0.9
    assert apply_gate(nomic, bge)["decision"] == "reject"
