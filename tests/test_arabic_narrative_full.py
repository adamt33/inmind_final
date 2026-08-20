from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.arabic_narrative import (
    BGE_M3_COLLECTION,
    COURSE,
    ArabicNarrativeBackend,
)
from app.core.config import Settings
from app.document_routing import (
    ARABIC_NARRATIVE_STRATEGY,
    retrieve_active_documents,
)
from app.generation import GenerationOutput, generate_grounded_answer
from app.main import app
from app.multilingual_embeddings import BGE_M3_COLLECTION as AI_BGE_COLLECTION
from app.retrieval_routing import resolve_retrieval_route
from app.smart_energy import (
    SMART_ENERGY_BGE_M3_COLLECTION,
    SMART_ENERGY_COURSE,
)

DOCUMENTS = (
    (
        "47053293-59a2-587f-9353-2bc5e455ff60",
        "عناصر السّرد(1) (2)(1).docx",
    ),
    (
        "b15e66a6-9286-5cf3-9957-2ef4eb5d4553",
        "المدخل إلى الفنّ القصصيّ (4) (AutoRecovered).docx",
    ),
    (
        "7b9d4993-7166-502f-8739-2a33641fb5c7",
        "الفضاء-الوصف-الحبكة-المنظور (3).docx",
    ),
)


def _candidate(
    document_id: str,
    filename: str,
    chunk_index: int,
) -> dict[str, Any]:
    return {
        "score": 1.0 - chunk_index / 100,
        "backend_score": 1.0 - chunk_index / 100,
        "original_backend_score": 1.0 - chunk_index / 100,
        "chunk_id": f"{document_id}:sec0001:c{chunk_index:04d}",
        "document_id": document_id,
        "course": COURSE,
        "course_key": "arabic_narrative_elements",
        "filename": filename,
        "file_type": "docx",
        "citation_unit": "section",
        "unit_number": 1,
        "page_number": None,
        "section_heading": None,
        "content_type": "native_text",
        "text": f"نص عربي محفوظ {chunk_index}",
        "collection_name": BGE_M3_COLLECTION,
        "embedding_model": "bge-m3:latest",
        "embedding_backend": "bge_m3",
        "backend_rank": chunk_index,
        "retrieval_sources": ["dense"],
        "parent_child_triggered": False,
    }


def test_frozen_route_selects_bge_m3() -> None:
    route = resolve_retrieval_route(
        COURSE,
        Settings(corpus_version="v1"),
    )

    assert route.collection_name == BGE_M3_COLLECTION
    assert route.embedding_model == "bge-m3:latest"
    assert route.course_key == "arabic_narrative_elements"


def test_course_route_groups_sections_and_preserves_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(corpus_version="v1")
    backend = ArabicNarrativeBackend(
        model_key="bge_m3",
        collection_name=BGE_M3_COLLECTION,
        embedding_model=settings.bge_embed_model,
        document_prefix="",
        query_prefix="",
    )
    candidates = [
        _candidate(DOCUMENTS[0][0], DOCUMENTS[0][1], 1),
        _candidate(DOCUMENTS[0][0], DOCUMENTS[0][1], 2),
        _candidate(DOCUMENTS[1][0], DOCUMENTS[1][1], 3),
        _candidate(DOCUMENTS[2][0], DOCUMENTS[2][1], 4),
    ]
    monkeypatch.setattr(
        "app.document_routing.selected_arabic_backend",
        lambda **_: backend,
    )
    monkeypatch.setattr(
        "app.document_routing._existing_collection_names",
        lambda _: {BGE_M3_COLLECTION},
    )
    monkeypatch.setattr(
        "app.document_routing._rank_backend_matches",
        lambda **_: candidates,
    )

    results, routing = retrieve_active_documents(
        question="كيف تُعرّف الشخصية؟",
        course=COURSE,
        top_k=5,
        settings=settings,
    )

    assert routing["strategy"] == ARABIC_NARRATIVE_STRATEGY
    assert routing["frozen_model_decision"] == "bge_m3"
    assert len(results) == 3
    assert len(
        {
            (
                result["document_id"],
                result["citation_unit"],
                result["unit_number"],
            )
            for result in results
        }
    ) == len(results)
    assert {result["filename"] for result in results} == {
        filename for _, filename in DOCUMENTS
    }
    assert all(
        result["course"] == COURSE
        and result["citation_unit"] == "section"
        and result["unit_number"] == 1
        for result in results
    )
    assert "نص عربي محفوظ 1" in results[0]["text"]
    assert "نص عربي محفوظ 2" in results[0]["text"]


@pytest.mark.parametrize(
    "question",
    (
        "ما الوظائف الخمس العامة للوصف؟",
        "What roles do the narrator and discourse play?",
        "How does الفضاء الروائي differ from المكان الجغرافي؟",
    ),
)
def test_retrieve_api_accepts_arabic_english_and_mixed_queries(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
) -> None:
    candidate = _candidate(DOCUMENTS[0][0], DOCUMENTS[0][1], 1)
    routing = {
        "strategy": ARABIC_NARRATIVE_STRATEGY,
        "final_embedding_model": "bge-m3:latest",
        "queried_backends": [
            {
                "collection_name": BGE_M3_COLLECTION,
                "embedding_model": "bge-m3:latest",
                "query_prefix": "",
            }
        ],
    }
    monkeypatch.setattr(
        "app.api.routes.retrieval.retrieve_active_documents",
        lambda **_: ([{**candidate, "common_rerank_score": None}], routing),
    )

    response = TestClient(app).post(
        "/retrieve",
        json={"question": question, "course": COURSE, "top_k": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_strategy"] == ARABIC_NARRATIVE_STRATEGY
    assert body["collection_name"] == BGE_M3_COLLECTION
    assert len(body["results"]) <= 5
    assert body["results"][0]["document_id"] == DOCUMENTS[0][0]


def test_query_uses_same_route_and_unanswerable_can_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_generate_grounded_answer(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["course"] == COURSE
        return {
            "answer": (
                "لا تتضمن المصادر المقدمة معلومات كافية للإجابة عن السؤال."
            ),
            "answerable": False,
            "citations": [],
            "embedding_model": "bge-m3:latest",
            "collection_name": BGE_M3_COLLECTION,
            "embedding_models": ["bge-m3:latest"],
            "collection_names": [BGE_M3_COLLECTION],
            "routing_reason": "Frozen Arabic Narrative Elements course route",
            "routing": {
                "strategy": ARABIC_NARRATIVE_STRATEGY,
                "frozen_model_decision": "bge_m3",
            },
        }

    monkeypatch.setattr(
        "app.api.routes.query.generate_grounded_answer",
        fake_generate_grounded_answer,
    )
    response = TestClient(app).post(
        "/query",
        json={
            "question": "ما تاريخ ميلاد جيرار جينيت؟",
            "course": COURSE,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answerable"] is False
    assert body["citations"] == []
    assert body["retrieval_strategy"] == ARABIC_NARRATIVE_STRATEGY
    assert body["collection_name"] == BGE_M3_COLLECTION


def test_generated_citation_preserves_canonical_document_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _candidate(DOCUMENTS[0][0], DOCUMENTS[0][1], 1)
    routing = {
        "strategy": ARABIC_NARRATIVE_STRATEGY,
        "final_embedding_model": "bge-m3:latest",
        "queried_backends": [
            {
                "collection_name": BGE_M3_COLLECTION,
                "embedding_model": "bge-m3:latest",
            }
        ],
    }
    monkeypatch.setattr(
        "app.generation.retrieve_active_documents",
        lambda **_: ([source], routing),
    )

    class FakeModels:
        @staticmethod
        def generate_content(**_: Any) -> Any:
            return type(
                "Response",
                (),
                {
                    "parsed": GenerationOutput(
                        answerable=True,
                        answer="إجابة موثقة.",
                        used_source_ids=["S1"],
                    )
                },
            )()

    monkeypatch.setattr(
        "app.academic_generation_provider.genai.Client",
        lambda **_: type("Client", (), {"models": FakeModels()})(),
    )

    generated = generate_grounded_answer(
        question="كيف تُعرّف الشخصية؟",
        course=COURSE,
        top_k=5,
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    assert generated["collection_name"] == BGE_M3_COLLECTION
    assert generated["citations"][0]["document_id"] == DOCUMENTS[0][0]


def test_existing_course_routes_remain_unchanged() -> None:
    settings = Settings(
        corpus_version="v1",
        visual_parent_child_enabled=True,
    )

    ai_route = resolve_retrieval_route("AI Terminology", settings)
    smart_route = resolve_retrieval_route(SMART_ENERGY_COURSE, settings)
    english_route = resolve_retrieval_route("Deep Learning", settings)

    assert ai_route.collection_name == AI_BGE_COLLECTION
    assert smart_route.collection_name == SMART_ENERGY_BGE_M3_COLLECTION
    assert english_route.collection_name == (
        settings.visual_parent_child_collection
    )
    assert english_route.embedding_model == settings.ollama_embed_model
