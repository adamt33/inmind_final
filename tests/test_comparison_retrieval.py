from pathlib import Path
from typing import Any

import pytest

from app.comparison_retrieval import (
    detect_comparison_query,
    retrieve_comparison_candidate,
)
from app.core.config import Settings
from app.document_routing import CollectionBackend


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        qdrant_path=str(tmp_path / "qdrant"),
        routing_registry_path=str(tmp_path / "routes.json"),
        upload_dir=str(tmp_path / "uploads"),
        extracted_dir=str(tmp_path / "extracted"),
        chunks_dir=str(tmp_path / "chunks"),
        vision_cache_dir=str(tmp_path / "vision"),
    )


def test_relation_relationship_comparison_keeps_ordered_two_aspects() -> None:
    result = detect_comparison_query(
        "What is the difference between a relation in the relational model "
        "and a relationship in the ER model?"
    )

    assert result["triggered"] is True
    assert [aspect["concept"] for aspect in result["aspects"]] == [
        "a relation in the relational model",
        "a relationship in the ER model",
    ]
    assert [aspect["order"] for aspect in result["aspects"]] == [1, 2]
    assert all(
        len([aspect["evidence_query"]]) == 1
        for aspect in result["aspects"]
    )


def test_three_aspect_detector_preserves_processing_dimension() -> None:
    result = detect_comparison_query(
        "Compare how CNNs, RNNs, and Transformers process information."
    )

    assert result["triggered"] is True
    assert result["comparison_dimension"] == "process information"
    assert result["aspects"] == [
        {
            "concept": "CNNs",
            "evidence_query": "How do CNNs process information?",
            "order": 1,
        },
        {
            "concept": "RNNs",
            "evidence_query": "How do RNNs process information?",
            "order": 2,
        },
        {
            "concept": "Transformers",
            "evidence_query": "How do Transformers process information?",
            "order": 3,
        },
    ]


def test_four_aspect_detector_preserves_order_and_dimension() -> None:
    result = detect_comparison_query(
        "Compare how CNNs, RNNs, Transformers, and MLPs process information."
    )

    assert result["triggered"] is True
    assert [aspect["concept"] for aspect in result["aspects"]] == [
        "CNNs", "RNNs", "Transformers", "MLPs"
    ]
    assert [aspect["order"] for aspect in result["aspects"]] == [1, 2, 3, 4]
    assert all(
        "process information" in aspect["evidence_query"]
        for aspect in result["aspects"]
    )


@pytest.mark.parametrize(
    "question",
    [
        "Compare how CNNs, RNNs, Transformers, MLPs, and GNNs process information.",
        "Compare how CNNs, RNNs or Transformers process information.",
        "Compare CNNs, RNNs, and Transformers.",
        "Explain pooling and convolution.",
        "What is a convolutional neural network?",
        "ما الفرق بين العلاقة والكيان؟",
    ],
)
def test_unsafe_or_noncomparison_forms_fall_back(question: str) -> None:
    result = detect_comparison_query(question)
    assert result["triggered"] is False
    assert result["fallback_reason"]


def _candidate(concept: str, unit: int) -> dict[str, Any]:
    text = (
        f"{concept} process information using content-supported {concept} "
        "mechanisms."
    )
    return {
        "chunk_id": f"doc:p{unit:04d}:c0001",
        "document_id": "doc",
        "filename": "source.pdf",
        "course": "Deep Learning",
        "course_key": "deep_learning",
        "file_type": "pdf",
        "citation_unit": "page",
        "unit_number": unit,
        "page_number": unit,
        "chunk_index": 1,
        "text": text,
        "word_count": len(text.split()),
        "content_type": "native_text",
        "matched_content_types": ["native_text"],
        "score": 0.9,
        "backend_score": 0.9,
        "original_backend_score": 0.9,
        "collection_name": "collection",
        "embedding_model": "nomic",
        "embedding_backend": "nomic",
        "backend_rank": 1,
        "retrieval_sources": ["dense"],
    }


def _fake_embeddings(
    texts,
    model: str,
    ollama_base_url: str,
    prefix: str,
    batch_size: int,
) -> list[list[float]]:
    del model, ollama_base_url, prefix, batch_size
    anchors = ("cnn", "rnn", "transformer", "mlp")
    vectors = []
    for text in texts:
        folded = text.casefold()
        vector = [float(anchor in folded) for anchor in anchors]
        vector.append(1.0 if not any(vector) else 0.1)
        vectors.append(vector)
    return vectors


def _patch_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_concept: str | None = None,
) -> list[dict[str, Any]]:
    backend = CollectionBackend(
        collection_name="collection",
        backend="nomic",
        embedding_model="nomic",
        query_prefix="search_query: ",
        source="test",
    )
    monkeypatch.setattr(
        "app.comparison_retrieval._candidate_backends",
        lambda settings, document_id: ([backend], document_id),
    )
    calls = []

    def rank(**kwargs: Any) -> list[dict[str, Any]]:
        calls.append(kwargs)
        question = kwargs["question"].casefold()
        mapping = (
            ("cnn", 11, "CNNs"),
            ("rnn", 22, "RNNs"),
            ("transformer", 33, "Transformers"),
            ("mlp", 44, "MLPs"),
        )
        for token, unit, concept in mapping:
            if token in question and question.startswith("how "):
                if fail_concept == token:
                    return [_candidate("irrelevant", 90 + unit)]
                return [
                    _candidate(concept, unit),
                    _candidate("shared filler", 55),
                ]
        return [
            _candidate("shared filler", 55),
            _candidate("CNNs", 11),
        ]

    monkeypatch.setattr(
        "app.comparison_retrieval._rank_backend_matches",
        rank,
    )
    monkeypatch.setattr(
        "app.comparison_retrieval.vector_store.embed_texts",
        _fake_embeddings,
    )
    return calls


def test_three_aspect_retrieval_reserves_content_supported_unique_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_retrieval(monkeypatch)

    results, routing = retrieve_comparison_candidate(
        question="Compare how CNNs, RNNs, and Transformers process information.",
        course="Deep Learning",
        document_id="doc",
        top_k=5,
        settings=_settings(tmp_path),
    )

    assert [result["page_number"] for result in results[:3]] == [11, 22, 33]
    assert len(results) <= 5
    assert len({_citation_key(result) for result in results}) == len(results)
    assert all(result["filename"] == "source.pdf" for result in results)
    assert all(result["citation_unit"] == "page" for result in results)
    assert all(isinstance(result["unit_number"], int) for result in results)
    assert routing["aspect_count"] == 3
    assert routing["raw_scores_compared_across_models"] is False
    assert routing["first_stage_query_embedding_count"] == 4
    assert routing["common_space_query_embedding_count"] == 4
    assert all(call["course_key"] == "deep_learning" for call in calls)
    assert all(call["document_id"] == "doc" for call in calls)


def test_four_aspect_retrieval_reserves_all_aspects_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_retrieval(monkeypatch)

    results, routing = retrieve_comparison_candidate(
        question=(
            "Compare how CNNs, RNNs, Transformers, and MLPs "
            "process information."
        ),
        course="Deep Learning",
        top_k=5,
        settings=_settings(tmp_path),
    )

    assert [result["page_number"] for result in results[:4]] == [
        11, 22, 33, 44
    ]
    assert routing["aspect_count"] == 4
    assert len(results) == len({_citation_key(result) for result in results})
    assert len(results) <= 5


def _citation_key(result: dict[str, Any]) -> tuple[Any, ...]:
    return (
        result["document_id"],
        result["citation_unit"],
        result["unit_number"],
    )


def test_missing_content_supported_aspect_falls_back_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_retrieval(monkeypatch, fail_concept="transformer")
    baseline = [{"chunk_id": "baseline"}]
    monkeypatch.setattr(
        "app.comparison_retrieval.retrieve_active_documents",
        lambda **kwargs: (
            baseline,
            {"strategy": "dense", "raw_scores_compared_across_models": False},
        ),
    )

    results, routing = retrieve_comparison_candidate(
        question="Compare how CNNs, RNNs, and Transformers process information.",
        course=None,
        top_k=5,
        settings=_settings(tmp_path),
    )

    assert results == baseline
    assert routing["comparison_candidate_fallback"] is True


@pytest.mark.parametrize(
    "question",
    [
        "What is a CNN?",
        (
            "Compare how CNNs, RNNs, Transformers, MLPs, and GNNs "
            "process information."
        ),
        "Compare how CNNs, RNNs or Transformers process information.",
    ],
)
def test_nontriggered_questions_are_byte_for_byte_baseline_equivalent(
    question: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_results = [{"chunk_id": "baseline", "score": 0.123}]
    expected_routing = {"strategy": "dense", "exact": True}
    monkeypatch.setattr(
        "app.comparison_retrieval.retrieve_active_documents",
        lambda **kwargs: (expected_results, expected_routing),
    )

    results, routing = retrieve_comparison_candidate(
        question=question,
        course=None,
        top_k=5,
        settings=_settings(tmp_path),
    )

    assert results is expected_results
    assert routing is expected_routing
