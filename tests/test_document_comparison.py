from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.core.config import Settings
from app.document_comparison import (
    DOCUMENT_COMPARISON_STRATEGY,
    DocumentSource,
    _merge_document_rankings,
    _search_source,
    decompose_document_queries,
    is_potential_cross_document_question,
    resolve_explicit_documents,
    try_document_scoped_comparison,
)
from app.document_routing import CollectionBackend, retrieve_active_documents


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        qdrant_path=str(tmp_path / "qdrant"),
        routing_registry_path=str(tmp_path / "routes.json"),
        upload_dir=str(tmp_path / "uploads"),
        extracted_dir=str(tmp_path / "extracted"),
        chunks_dir=str(tmp_path / "chunks"),
        vision_cache_dir=str(tmp_path / "vision"),
    )


def _source(document_id: str, filename: str) -> DocumentSource:
    normalized_stem = " ".join(
        "".join(
            character if character.isalnum() else " "
            for character in Path(filename).stem.casefold()
        ).split()
    )
    return DocumentSource(
        document_id=document_id,
        filename=filename,
        course="Deep Learning",
        file_type="pdf",
        backend=CollectionBackend(
            collection_name="adopted",
            backend="nomic",
            embedding_model="nomic",
            query_prefix="search_query: ",
            source="test",
        ),
        aliases=(normalized_stem, document_id),
    )


def _candidate(
    document_id: str,
    filename: str,
    page: int,
    score: float,
) -> dict[str, Any]:
    return {
        "chunk_id": f"{document_id}:p{page:04d}:c0001",
        "document_id": document_id,
        "filename": filename,
        "course": "Deep Learning",
        "file_type": "pdf",
        "citation_unit": "page",
        "unit_number": page,
        "page_number": page,
        "text": f"Evidence from {filename} unit {page}",
        "content_type": "native_text",
        "score": score,
        "backend_score": score,
        "common_rerank_score": score,
        "document_rerank_score": score,
        "backend_rank": page,
        "comparison_document_rank": page,
        "collection_name": "adopted",
        "embedding_model": "nomic",
        "embedding_backend": "nomic",
        "retrieval_sources": ["dense"],
        "parent_child_triggered": False,
    }


def _citation(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        item["document_id"],
        item["citation_unit"],
        item["unit_number"],
    )


def test_detects_only_explicit_cross_document_requests() -> None:
    assert is_potential_cross_document_question(
        "Compare Lecture A.pdf and Lecture B.pdf."
    )
    assert is_potential_cross_document_question(
        "Synthesize evidence from both Chapter 2 and Chapter 3 documents."
    )
    assert not is_potential_cross_document_question(
        "What does a convolutional layer do?"
    )
    assert not is_potential_cross_document_question(
        "Compare recurrent and convolutional networks."
    )


def test_resolves_every_name_to_canonical_ids_in_question_order() -> None:
    catalog = [
        _source("canonical-a", "Lecture A.pdf"),
        _source("canonical-b", "Lecture B.pdf"),
        _source("canonical-c", "Lecture C.pdf"),
    ]
    detection = resolve_explicit_documents(
        "Compare Lecture C.pdf, Lecture A.pdf, and Lecture B.pdf.",
        catalog,
    )
    assert detection["triggered"] is True
    assert [
        item["document_id"] for item in detection["resolved_documents"]
    ] == ["canonical-c", "canonical-a", "canonical-b"]


def test_ambiguous_or_unresolved_names_use_safe_baseline_behavior() -> None:
    ambiguous = [
        DocumentSource(
            **{
                **_source("doc-a", "Lecture A.pdf").__dict__,
                "aliases": ("shared lecture",),
            }
        ),
        DocumentSource(
            **{
                **_source("doc-b", "Lecture B.pdf").__dict__,
                "aliases": ("shared lecture",),
            }
        ),
    ]
    result = resolve_explicit_documents(
        "Compare Shared Lecture.pdf with Lecture C.pdf.",
        ambiguous,
    )
    assert result == {
        "triggered": False,
        "resolved_documents": [],
        "reason": "ambiguous_document_name",
    }


def test_decomposition_assigns_one_comparison_side_per_document() -> None:
    catalog = [
        _source("doc-a", "Sequence Lecture A.pdf"),
        _source("doc-b", "Sequence Lecture B.pdf"),
    ]
    question = (
        "Compare Sequence Lecture A.pdf and Sequence Lecture B.pdf in how "
        "recurrent networks and Transformers process sequences."
    )
    detection = resolve_explicit_documents(question, catalog)
    queries = decompose_document_queries(question, detection)

    assert [item["focus"] for item in queries] == [
        "recurrent networks process sequences",
        "transformers process sequences",
    ]
    assert all("requested comparison" in item["subquery"] for item in queries)
    assert queries[0]["subquery"] != queries[1]["subquery"]


def test_shared_comparison_dimension_is_preserved_for_each_document() -> None:
    catalog = [
        _source("doc-a", "Lecture A.pdf"),
        _source("doc-b", "Lecture B.pdf"),
    ]
    question = (
        "Compare Lecture A.pdf and Lecture B.pdf in how they preserve "
        "long-term information and control gradients."
    )
    detection = resolve_explicit_documents(question, catalog)
    queries = decompose_document_queries(question, detection)

    assert all("preserve long term information" in item["focus"] for item in queries)
    assert all("control gradients" in item["focus"] for item in queries)
    assert all(item["required_claim_count"] == 2 for item in queries)


def test_search_uses_exact_id_fifteen_candidates_and_parent_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    shared_client = object()

    def fake_rank(**kwargs: Any) -> list[dict[str, Any]]:
        captured.update(kwargs)
        return [_candidate("doc-a", "Architecture.pdf", 1, 0.8)]

    monkeypatch.setattr("app.document_comparison._rank_backend_matches", fake_rank)
    monkeypatch.setattr(
        "app.document_comparison._score_candidates_in_common_bge_space",
        lambda **kwargs: kwargs["candidates"],
    )
    _search_source(
        subquery="Find the architecture blocks.",
        source=_source("doc-a", "Architecture.pdf"),
        settings=_settings(tmp_path),
        qdrant_client=shared_client,  # type: ignore[arg-type]
    )

    assert captured["document_id"] == "doc-a"
    assert captured["candidate_limit"] == 15
    assert captured["qdrant_client"] is shared_client
    assert captured["parent_child_allowed"] is True


def test_coverage_merge_reserves_each_document_then_second_claims() -> None:
    rankings = [
        [
            _candidate("doc-a", "A.pdf", 1, 0.95),
            _candidate("doc-a", "A.pdf", 2, 0.85),
            _candidate("doc-a", "A.pdf", 3, 0.75),
        ],
        [
            _candidate("doc-b", "B.pdf", 1, 0.90),
            _candidate("doc-b", "B.pdf", 2, 0.80),
        ],
        [
            _candidate("doc-c", "C.pdf", 1, 0.70),
            _candidate("doc-c", "C.pdf", 2, 0.60),
        ],
    ]
    merged = _merge_document_rankings(
        rankings,
        required_claim_counts=[2, 1, 1],
        top_k=5,
    )

    assert [item["document_id"] for item in merged[:4]] == [
        "doc-a",
        "doc-b",
        "doc-c",
        "doc-a",
    ]
    assert len(merged) == 5
    assert len({_citation(item) for item in merged}) == 5


class _FakeClient:
    instances: list["_FakeClient"] = []

    def __init__(self, path: str) -> None:
        self.path = path
        self.closed = False
        self.__class__.instances.append(self)

    def close(self) -> None:
        self.closed = True


def test_candidate_searches_sequentially_with_one_shared_qdrant_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeClient.instances.clear()
    sources = [
        _source("doc-a", "Lecture A.pdf"),
        _source("doc-b", "Lecture B.pdf"),
    ]
    seen: list[tuple[str, object]] = []
    monkeypatch.setattr("app.document_comparison.QdrantClient", _FakeClient)

    def fake_catalog(settings: Settings, *, qdrant_client: object) -> list[DocumentSource]:
        assert qdrant_client is _FakeClient.instances[0]
        return sources

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        source = kwargs["source"]
        seen.append((source.document_id, kwargs["qdrant_client"]))
        return [_candidate(source.document_id, source.filename, 1, 0.9)]

    monkeypatch.setattr("app.document_comparison.build_document_catalog", fake_catalog)
    monkeypatch.setattr("app.document_comparison._search_source", fake_search)
    result = try_document_scoped_comparison(
        question="Compare Lecture A.pdf and Lecture B.pdf.",
        course="Deep Learning",
        top_k=5,
        settings=_settings(tmp_path),
    )

    assert result is not None
    matches, routing = result
    assert [item[0] for item in seen] == ["doc-a", "doc-b"]
    assert len(_FakeClient.instances) == 1
    assert all(item[1] is _FakeClient.instances[0] for item in seen)
    assert _FakeClient.instances[0].closed is True
    assert routing["searches_concurrent"] is False
    assert routing["shared_qdrant_client"] is True
    assert routing["strategy"] == DOCUMENT_COMPARISON_STRATEGY
    assert {item["document_id"] for item in matches} == {"doc-a", "doc-b"}


def test_missing_document_evidence_is_reported_without_substitution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeClient.instances.clear()
    sources = [
        _source("doc-a", "Lecture A.pdf"),
        _source("doc-b", "Lecture B.pdf"),
    ]
    monkeypatch.setattr("app.document_comparison.QdrantClient", _FakeClient)
    monkeypatch.setattr(
        "app.document_comparison.build_document_catalog",
        lambda settings, *, qdrant_client: sources,
    )
    monkeypatch.setattr(
        "app.document_comparison._search_source",
        lambda **kwargs: (
            [_candidate("doc-a", "Lecture A.pdf", 1, 0.9)]
            if kwargs["source"].document_id == "doc-a"
            else []
        ),
    )
    result = try_document_scoped_comparison(
        question="Compare Lecture A.pdf and Lecture B.pdf.",
        course="Deep Learning",
        top_k=5,
        settings=_settings(tmp_path),
    )
    assert result is not None
    matches, routing = result
    assert {item["document_id"] for item in matches} == {"doc-a"}
    assert routing["required_document_coverage_complete"] is False
    assert routing["missing_required_documents"] == [
        {
            "document_id": "doc-b",
            "filename": "Lecture B.pdf",
            "reason": "no_sufficiently_relevant_evidence",
        }
    ]


def test_ordinary_question_never_triggers_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.document_comparison.QdrantClient",
        lambda *args, **kwargs: pytest.fail("ordinary route opened Qdrant"),
    )
    result = try_document_scoped_comparison(
        question="What is generalization error?",
        course="Deep Learning",
        top_k=5,
        settings=_settings(tmp_path),
    )
    assert result is None


def test_rejected_candidate_does_not_replace_production_retrieval() -> None:
    from app.api.routes import retrieval
    from app import generation, mcp_server

    assert retrieval.retrieve_active_documents is retrieve_active_documents
    assert generation.retrieve_active_documents is retrieve_active_documents
    assert mcp_server.retrieve_active_documents is retrieve_active_documents


def test_production_source_has_no_frozen_question_page_or_id_hardcoding() -> None:
    source = Path("app/document_comparison.py").read_text(encoding="utf-8").casefold()
    forbidden = (
        "coe548_l10",
        "643f6a61-044d-4b49-b189-cc9e811da36f",
        "page 42",
        "recurrent networks and transformers",
    )
    assert all(value not in source for value in forbidden)
