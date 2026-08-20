from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.generation import (
    GenerationOutput,
    LanguageRepairOutput,
    generate_language_controlled_answer_from_evidence,
)
from app.language_control import (
    answer_matches_target_language,
    determine_response_language,
)
from app.main import app


def _source() -> dict[str, Any]:
    return {
        "score": 0.9,
        "backend_score": 0.9,
        "backend_rank": 1,
        "chunk_id": "doc-1:sec0001:c0001",
        "document_id": "doc-1",
        "course": "Arabic Narrative Elements",
        "filename": "narrative.docx",
        "file_type": "docx",
        "citation_unit": "section",
        "unit_number": 1,
        "page_number": None,
        "text": "الرّاوي قناع يستتر خلفه الكاتب.",
        "collection_name": "arabic-bge",
        "embedding_model": "bge-m3:latest",
        "matched_content_types": ["native_text"],
        "retrieval_sources": ["dense"],
    }


def _routing() -> dict[str, Any]:
    return {
        "strategy": "dense_arabic_narrative_course_route",
        "final_embedding_model": "bge-m3:latest",
        "queried_backends": [
            {
                "collection_name": "arabic-bge",
                "embedding_model": "bge-m3:latest",
            }
        ],
    }


@pytest.mark.parametrize(
    ("question", "target", "detected"),
    [
        ("How is the narrator defined?", "en", "english"),
        ("كيف يُعرّف الرّاوي؟", "ar", "arabic"),
        (
            "How does the text define الشّخصيّة؟",
            "en",
            "mixed_english_dominant",
        ),
        (
            "كيف يعرّف النص model؟",
            "ar",
            "mixed_arabic_dominant",
        ),
    ],
)
def test_response_language_is_selected_from_question(
    question: str,
    target: str,
    detected: str,
) -> None:
    decision = determine_response_language(question)

    assert decision.target_language == target
    assert decision.detected_question_language == detected


def test_explicit_response_language_override_is_authoritative() -> None:
    decision = determine_response_language(
        "كيف يُعرّف الرّاوي؟",
        explicit_override="en",
    )

    assert decision.target_language == "en"
    assert decision.explicit_override_applied is True


def test_answer_validation_ignores_citations_urls_and_technical_ids() -> None:
    english = answer_matches_target_language(
        (
            "The narrator is distinct [S1]. See https://example.test "
            "and CNN-L5.pdf."
        ),
        "en",
    )
    arabic = answer_matches_target_language(
        "الرّاوي مختلف عن الكاتب [S2] BGE-M3.",
        "ar",
    )

    assert english.passed is True
    assert arabic.passed is True
    assert arabic.arabic_character_count > arabic.latin_character_count


def test_one_repair_preserves_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            calls.append(kwargs["contents"])
            if len(calls) == 1:
                return SimpleNamespace(
                    parsed=GenerationOutput(
                        answerable=True,
                        answer="الرّاوي قناع يستتر خلفه الكاتب.",
                        used_source_ids=["S1"],
                    )
                )
            return SimpleNamespace(
                parsed=LanguageRepairOutput(
                    answer=(
                        "The narrator is a mask behind which the author hides."
                    )
                )
            )

    monkeypatch.setattr(
        "app.academic_generation_provider.genai.Client",
        lambda **_: SimpleNamespace(models=FakeModels()),
    )
    generated = generate_language_controlled_answer_from_evidence(
        question="How does the text distinguish the narrator?",
        retrieved=[_source()],
        routing=_routing(),
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    control = generated["_language_control"]
    assert len(calls) == 2
    assert control["repair_attempt_count"] == 1
    assert control["final_validation"]["passed"] is True
    assert control["citation_ids_before_repair"] == ["S1"]
    assert control["citation_ids_after_repair"] == ["S1"]
    assert [item["source_id"] for item in generated["citations"]] == ["S1"]
    assert "Authoritative citation identifiers (unchanged): S1" in calls[1]


def test_failed_repair_is_not_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    class FakeModels:
        def generate_content(self, **_: Any) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return SimpleNamespace(
                    parsed=GenerationOutput(
                        answerable=True,
                        answer="الرّاوي قناع يستتر خلفه الكاتب.",
                        used_source_ids=["S1"],
                    )
                )
            return SimpleNamespace(
                parsed=LanguageRepairOutput(
                    answer="الرّاوي قناع يستتر خلفه الكاتب."
                )
            )

    monkeypatch.setattr(
        "app.academic_generation_provider.genai.Client",
        lambda **_: SimpleNamespace(models=FakeModels()),
    )
    generated = generate_language_controlled_answer_from_evidence(
        question="How is the narrator described?",
        retrieved=[_source()],
        routing=_routing(),
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    assert call_count == 2
    assert generated["_language_control"]["repair_attempt_count"] == 1
    assert generated["_language_control"]["final_validation"]["passed"] is False
    assert generated["answer"] == "الرّاوي قناع يستتر خلفه الكاتب."


def test_unsupported_response_follows_question_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModels:
        @staticmethod
        def generate_content(**_: Any) -> Any:
            return SimpleNamespace(
                parsed=GenerationOutput(
                    answerable=False,
                    answer="",
                    used_source_ids=[],
                )
            )

    monkeypatch.setattr(
        "app.academic_generation_provider.genai.Client",
        lambda **_: SimpleNamespace(models=FakeModels()),
    )
    generated = generate_language_controlled_answer_from_evidence(
        question="What is the instructor's office phone number?",
        retrieved=[_source()],
        routing=_routing(),
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    assert generated["answerable"] is False
    assert generated["citations"] == []
    assert generated["answer"].startswith("I cannot answer")
    assert generated["_language_control"]["final_validation"]["passed"] is True


def test_query_passes_language_control_without_exposing_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_generate(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {
            "answer": "Grounded English answer.",
            "answerable": True,
            "citations": [],
            "embedding_model": "bge-m3:latest",
            "collection_name": "arabic-bge",
            "embedding_models": ["bge-m3:latest"],
            "collection_names": ["arabic-bge"],
            "routing_reason": "unchanged route",
            "routing": {"strategy": "dense"},
            "_language_control": {"internal": True},
            "_generation_diagnostics": {
                "model_name": "gpt-5.6-terra",
            },
        }

    monkeypatch.setattr(
        "app.api.routes.query.generate_grounded_answer",
        fake_generate,
    )
    response = TestClient(app).post(
        "/query",
        json={
            "question": "Answer this in English.",
            "course": "Deep Learning",
            "response_language": "en",
        },
    )

    assert response.status_code == 200
    assert calls[0]["response_language"] == "en"
    assert "_language_control" not in response.json()
    assert "_generation_diagnostics" not in response.json()
    assert response.json()["model"] == "gpt-5.6-terra"


def test_retrieve_schema_and_existing_course_values_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_retrieve(**kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
        captured.append(kwargs)
        return [], {
            "strategy": "dense",
            "final_embedding_model": "nomic-embed-text:latest",
            "queried_backends": [
                {
                    "collection_name": "unchanged-collection",
                    "embedding_model": "nomic-embed-text:latest",
                }
            ],
        }

    monkeypatch.setattr(
        "app.api.routes.retrieval.retrieve_active_documents",
        fake_retrieve,
    )
    client = TestClient(app)
    for course in ("Deep Learning", "Arabic Narrative Elements", "Lab"):
        response = client.post(
            "/retrieve",
            json={"question": "test question", "course": course},
        )
        assert response.status_code == 200

    assert [call["course"] for call in captured] == [
        "Deep Learning",
        "Arabic Narrative Elements",
        "Lab",
    ]
    retrieve_schema = app.openapi()["components"]["schemas"][
        "RetrievalRequest"
    ]["properties"]
    query_schema = app.openapi()["components"]["schemas"][
        "QueryRequest"
    ]["properties"]
    assert "response_language" not in retrieve_schema
    assert query_schema["response_language"]["default"] == "auto"
