import json
from pathlib import Path
from typing import Any

import pytest

from app.catalog import build_coursepilot_catalog
from app.core.config import Settings
from app.document_routing import (
    SINGLE_CORPUS_STRATEGY,
    active_collection_backends,
    retrieve_active_documents,
)
from app.generation import _routing_result
from app.retrieval_routing import resolve_retrieval_route


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_COLLECTION = "coursepilot_corpus_v2_nomic"
CANONICAL_COURSES = {
    "Arabic Narrative Elements",
    "Computer Programming",
    "Data structures",
    "Database Systems",
    "Deep learning",
    "Electronics",
    "Large Language Models",
    "Machine Learning",
    "Networks",
    "Signals and Systems",
    "software engineering",
}


def _v2_settings(**updates: Any) -> Settings:
    return Settings(
        _env_file=None,
        corpus_version="v2",
        corpus_document_count=141,
        qdrant_path="candidate-qdrant",
        qdrant_collection=CANDIDATE_COLLECTION,
        routing_registry_path="candidate-metadata/document_routes.json",
        chunks_dir="candidate-metadata/chunks",
        extracted_dir="candidate-metadata/extracted",
        visual_parent_child_enabled=False,
        **updates,
    )


def _match(course: str, course_key: str) -> dict[str, Any]:
    return {
        "score": 0.9,
        "chunk_id": "doc:p0001:c0001",
        "document_id": "doc",
        "course": course,
        "course_key": course_key,
        "filename": "lecture.pdf",
        "file_type": "pdf",
        "citation_unit": "page",
        "unit_number": 1,
        "page_number": 1,
        "content_type": "native_text",
        "text": "Grounded evidence.",
    }


def test_v2_has_one_explicit_production_backend() -> None:
    settings = _v2_settings()

    backends = active_collection_backends(
        settings,
        available_collection_names={
            CANDIDATE_COLLECTION,
            "coursepilot_multicourse_visual_parent_child",
            "coursepilot_documents_bge_m3",
        },
    )

    assert [backend.collection_name for backend in backends] == [
        CANDIDATE_COLLECTION
    ]
    assert backends[0].embedding_model == "nomic-embed-text:latest"
    assert backends[0].source == "promoted_corpus_v2"


@pytest.mark.parametrize(
    ("requested", "canonical", "course_key"),
    [
        ("Database", "Database Systems", "database_systems"),
        ("LLMs", "Large Language Models", "large_language_models"),
        ("Signals and Systems", "Signals and Systems", "signals_and_systems"),
    ],
)
def test_v2_course_aliases_and_single_collection_route(
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    canonical: str,
    course_key: str,
) -> None:
    settings = _v2_settings()
    seen: dict[str, Any] = {}

    monkeypatch.setattr(
        "app.document_routing._existing_collection_names",
        lambda _path: {CANDIDATE_COLLECTION},
    )
    monkeypatch.setattr(
        "app.document_routing.vector_store.embed_texts",
        lambda *args, **kwargs: [[0.1, 0.2]],
    )

    def fake_rank(**kwargs: Any) -> list[dict[str, Any]]:
        seen.update(kwargs)
        return [
            {
                **_match(canonical, course_key),
                "backend_score": 0.9,
                "original_backend_score": 0.9,
                "collection_name": CANDIDATE_COLLECTION,
                "embedding_model": "nomic-embed-text:latest",
                "embedding_backend": "nomic",
                "backend_rank": 1,
                "retrieval_sources": ["dense"],
                "parent_child_triggered": False,
            }
        ]

    monkeypatch.setattr("app.document_routing._rank_backend_matches", fake_rank)

    matches, routing = retrieve_active_documents(
        question="A supported question",
        course=requested,
        top_k=5,
        settings=settings,
    )

    assert seen["course_key"] == course_key
    assert routing["strategy"] == SINGLE_CORPUS_STRATEGY
    assert routing["course_filter"] == canonical
    assert routing["queried_backends"][0]["collection_name"] == (
        CANDIDATE_COLLECTION
    )
    assert matches[0]["citation_unit"] == "page"
    assert matches[0]["unit_number"] == 1


def test_v2_never_falls_back_when_candidate_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.document_routing._existing_collection_names",
        lambda _path: set(),
    )

    with pytest.raises(
        RuntimeError,
        match="promoted Corpus v2 collection is unavailable",
    ):
        retrieve_active_documents(
            question="A supported question",
            course="Deep Learning",
            top_k=5,
            settings=_v2_settings(),
        )


def test_route_resolver_uses_promoted_collection_for_arabic_too() -> None:
    route = resolve_retrieval_route(
        "Arabic Narrative Elements",
        _v2_settings(),
    )

    assert route.collection_name == CANDIDATE_COLLECTION
    assert route.embedding_model == "nomic-embed-text:latest"
    assert route.course_key == "arabic_narrative_elements"


def test_generation_reports_the_single_promoted_collection() -> None:
    routing = {
        "strategy": SINGLE_CORPUS_STRATEGY,
        "final_embedding_model": "nomic-embed-text:latest",
        "queried_backends": [
            {
                "collection_name": CANDIDATE_COLLECTION,
                "embedding_model": "nomic-embed-text:latest",
            }
        ],
    }

    result = _routing_result(routing=routing, document_id=None)

    assert result["collection_name"] == CANDIDATE_COLLECTION
    assert result["collection_names"] == [CANDIDATE_COLLECTION]
    assert result["routing_reason"] == (
        "Dense retrieval from the promoted CoursePilot Corpus v2 collection"
    )


def test_promoted_catalog_has_all_documents_courses_and_citation_types() -> None:
    metadata_root = ROOT / "data/corpus_v2_staging"
    catalog = build_coursepilot_catalog(
        registry_path=metadata_root / "document_routes.json",
        chunks_directory=metadata_root / "chunks",
    )

    assert catalog["document_count"] == 141
    assert set(catalog["courses"]) == CANONICAL_COURSES
    assert all(
        document["collection_name"] == CANDIDATE_COLLECTION
        for document in catalog["documents"]
    )
    assert {document["citation_unit"] for document in catalog["documents"]} >= {
        "page",
        "slide",
        "section",
    }

    registry = json.loads(
        (metadata_root / "document_routes.json").read_text(encoding="utf-8")
    )["documents"]
    normalized = [
        record
        for record in registry.values()
        if record.get("normalization_status") == "normalized_legacy_ppt_to_pdf"
    ]
    assert len(normalized) == 36
    assert all(record["file_type"] == "pdf" for record in normalized)
    assert all(record["citation_unit"] == "slide" for record in normalized)
    assert all(record["original_extension"] == ".ppt" for record in normalized)
