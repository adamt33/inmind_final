import importlib

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.routes.query import QueryRequest
from app.api.routes.retrieval import RetrievalRequest
from app.chunking import (
    chunk_extraction_recursive,
    recursive_boundary_chunks,
)
from app.core.config import Settings
from app.generation import sanitized_exception_message
from app.lexical_search import PageBM25Index, build_page_documents, unicode_tokens
from app.main import app
from app.multilingual_embeddings import (
    BGE_M3_COLLECTION,
    NOMIC_COLLECTION,
    detect_languages,
    embedding_prefix,
    identical_chunk_fingerprint,
    is_valid_dictionary_citation,
    retrieve_experiment_pages,
    validate_experiment_collection,
)
from app.retrieval_routing import RECURSIVE_COLLECTION, resolve_retrieval_route
from app.smart_energy import (
    SMART_ENERGY_BGE_M3_COLLECTION,
    SMART_ENERGY_COURSE,
    SMART_ENERGY_NOMIC_COLLECTION,
)
from app.multi_query import SubqueryOutput, get_subquery_record
from app.multimodal import (
    VISION_PROMPT_VERSION,
    VisionPageResult,
    classify_vision_status,
)
from app.vector_store import (
    collapse_to_unique_pages,
    maximal_marginal_relevance,
    reciprocal_rank_fusion,
    retrieve_chunks,
)


def test_health_returns_expected_response() -> None:
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "CoursePilot API",
        "version": "0.1.0",
        "corpus_version": "v2",
        "corpus_collection": "coursepilot_corpus_v2_nomic",
        "corpus_document_count": 141,
    }


def test_application_imports_without_env_or_gemini_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    main_module = importlib.import_module("app.main")

    assert main_module.app.title == "CoursePilot API"
    assert main_module.settings.gemini_api_key in ("", None)


def test_invalid_chunk_overlap_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(chunk_size=200, chunk_overlap=200)


def test_recursive_chunks_are_deterministic_bounded_and_overlapping() -> None:
    text = "\n\n".join(
        f"Paragraph {index}. " + " ".join(
            f"word{index}_{word}" for word in range(55)
        )
        for index in range(6)
    )

    first = recursive_boundary_chunks(text, maximum_words=200, overlap_words=40)
    second = recursive_boundary_chunks(text, maximum_words=200, overlap_words=40)

    assert first == second
    assert all(1 <= len(chunk.split()) <= 200 for chunk in first)
    for previous, current in zip(first, first[1:], strict=False):
        assert previous.split()[-40:] == current.split()[:40]


def test_recursive_chunking_never_crosses_pages_and_preserves_metadata() -> None:
    extraction = {
        "document_id": "document-1",
        "filename": "lecture.pdf",
        "course": "Deep Learning",
        "total_pages": 3,
        "pages": [
            {"page_number": 1, "text": "page-one " * 230},
            {"page_number": 2, "text": ""},
            {"page_number": 3, "text": "page-three " * 10},
        ],
    }

    result = chunk_extraction_recursive(
        extraction,
        chunk_size=200,
        chunk_overlap=40,
    )

    assert result["skipped_pages"] == [2]
    assert all(chunk["document_id"] == "document-1" for chunk in result["chunks"])
    assert all(chunk["filename"] == "lecture.pdf" for chunk in result["chunks"])
    assert all(chunk["course"] == "Deep Learning" for chunk in result["chunks"])
    assert all(chunk["page_number"] in {1, 3} for chunk in result["chunks"])
    assert all(
        ("page-one" in chunk["text"]) != ("page-three" in chunk["text"])
        for chunk in result["chunks"]
    )


def test_mmr_preserves_first_result_and_adds_diversity() -> None:
    candidates = [
        {"chunk_id": "first", "score": 0.90, "_vector": [1.0, 0.0]},
        {"chunk_id": "similar", "score": 0.89, "_vector": [0.99, 0.01]},
        {"chunk_id": "diverse", "score": 0.70, "_vector": [0.0, 1.0]},
    ]

    selected = maximal_marginal_relevance(
        candidates=candidates,
        top_k=2,
        lambda_value=0.50,
    )

    assert [item["chunk_id"] for item in selected] == ["first", "diverse"]
    assert all("_vector" not in item for item in selected)


@pytest.mark.parametrize("endpoint", ["/retrieve", "/query"])
def test_invalid_retrieval_strategy_is_rejected(endpoint: str) -> None:
    response = TestClient(app).post(
        endpoint,
        json={
            "question": "What is a neural network?",
            "retrieval_strategy": "automatic",
        },
    )

    assert response.status_code == 422
    assert "dense" in response.text


def test_multimodal_results_collapse_to_unique_pages() -> None:
    matches = [
        {
            "document_id": "document-1",
            "page_number": 4,
            "content_type": "native_text",
            "text": "native",
            "score": 0.9,
        },
        {
            "document_id": "document-1",
            "page_number": 4,
            "content_type": "visual_description",
            "text": "visual",
            "score": 0.8,
        },
        {
            "document_id": "document-1",
            "page_number": 5,
            "text": "another page",
            "score": 0.7,
        },
    ]

    results = collapse_to_unique_pages(matches, top_k=5)

    assert len(results) == 2
    assert results[0]["matched_content_types"] == [
        "native_text",
        "visual_description",
    ]
    assert "[Native text]" in results[0]["text"]
    assert "[Visual description]" in results[0]["text"]


def test_blank_vision_result_is_explicitly_confirmed() -> None:
    result = VisionPageResult(
        page_kind="blank",
        has_meaningful_content=False,
        visible_text="",
        visual_description="",
        relationships=[],
        content_summary="",
        warnings=[],
    )

    assert classify_vision_status(result) == "blank_confirmed"


def test_generation_exception_message_redacts_nested_api_key() -> None:
    api_key = "private-test-key"
    try:
        try:
            raise RuntimeError(f"upstream rejected {api_key}")
        except RuntimeError as error:
            raise ValueError("generation wrapper failed") from error
    except ValueError as error:
        message = sanitized_exception_message(error, api_key)

    assert api_key not in message
    assert "[REDACTED]" in message
    assert "ValueError" in message
    assert "RuntimeError" in message


def test_selective_vision_prompt_version_is_v3() -> None:
    assert VISION_PROMPT_VERSION == "selective-page-vision-v3"


def test_subquery_output_requires_two_to_three_distinct_queries() -> None:
    output = SubqueryOutput(
        subqueries=["query and key roles", "multi-head concatenation"]
    )
    assert len(output.subqueries) == 2

    with pytest.raises(ValidationError):
        SubqueryOutput(subqueries=["only one"])
    with pytest.raises(ValidationError):
        SubqueryOutput(subqueries=["one", "two", "three", "four"])
    with pytest.raises(ValidationError):
        SubqueryOutput(subqueries=["same query", "Same Query"])


def test_multi_query_cache_reuses_completed_decomposition(tmp_path) -> None:
    calls = []

    def fake_request(
        question: str,
        model: str,
        api_key: str,
    ) -> SubqueryOutput:
        calls.append((question, model, api_key))
        return SubqueryOutput(subqueries=["first focus", "second focus"])

    first, first_cached = get_subquery_record(
        question="Explain Q, K, and V.",
        model="gemini-test",
        api_key="secret",
        cache_dir=tmp_path,
        request_fn=fake_request,
    )
    second, second_cached = get_subquery_record(
        question="  Explain Q, K, and V.  ",
        model="gemini-test",
        api_key="different-secret",
        cache_dir=tmp_path,
        request_fn=fake_request,
    )

    assert first["subqueries"] == ["first focus", "second focus"]
    assert second == first
    assert first_cached is False
    assert second_cached is True
    assert len(calls) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_multi_query_failure_uses_dense_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_dense_matches(**kwargs):
        calls.append(kwargs)
        return [
            {
                "document_id": "doc-1",
                "filename": "lecture.pdf",
                "course": "Deep Learning",
                "page_number": 2,
                "chunk_id": "chunk-1",
                "content_type": "native_text",
                "text": "dense evidence",
                "score": 0.8,
            }
        ]

    monkeypatch.setattr(
        "app.vector_store.retrieve_dense_matches",
        fake_dense_matches,
    )
    results = retrieve_chunks(
        question="original question",
        top_k=5,
        qdrant_path="unused",
        collection_name="unused",
        ollama_base_url="unused",
        model="unused",
        batch_size=1,
        retrieval_strategy="multi_query",
        unique_pages=True,
        multi_query_subqueries=[],
    )

    assert len(calls) == 1
    assert results[0]["text"] == "dense evidence"
    assert results[0]["matched_content_types"] == ["native_text"]


def test_reciprocal_rank_fusion_deduplicates_pages_and_merges_content() -> None:
    native = {
        "document_id": "doc-1",
        "filename": "lecture.pdf",
        "course": "Deep Learning",
        "page_number": 4,
        "chunk_id": "native",
        "content_type": "native_text",
        "text": "native evidence",
        "score": 0.9,
    }
    visual = {
        **native,
        "chunk_id": "visual",
        "content_type": "visual_description",
        "text": "visual evidence",
        "score": 0.8,
    }
    other = {
        **native,
        "document_id": "doc-2",
        "page_number": 7,
        "chunk_id": "other",
        "text": "other evidence",
        "score": 0.7,
    }

    results = reciprocal_rank_fusion(
        [[native, visual, other], [visual, other]],
        top_k=5,
    )

    assert len(results) == 2
    assert results[0]["page_number"] == 4
    assert results[0]["matched_content_types"] == [
        "native_text",
        "visual_description",
    ]
    assert "[Native text]" in results[0]["text"]
    assert "[Visual description]" in results[0]["text"]
    assert results[0]["score"] == pytest.approx(2 / 61)


def test_multi_query_searches_original_and_subqueries_with_ten_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_dense_matches(**kwargs):
        calls.append(kwargs)
        index = len(calls)
        return [
            {
                "document_id": f"doc-{index}",
                "filename": f"lecture-{index}.pdf",
                "course": "Database Systems",
                "page_number": index,
                "chunk_id": f"chunk-{index}",
                "content_type": "native_text",
                "text": f"evidence {index}",
                "score": 0.8,
            }
        ]

    monkeypatch.setattr(
        "app.vector_store.retrieve_dense_matches",
        fake_dense_matches,
    )
    results = retrieve_chunks(
        question="original",
        top_k=5,
        qdrant_path="unused",
        collection_name="unused",
        ollama_base_url="unused",
        model="unused",
        batch_size=1,
        retrieval_strategy="multi_query",
        multi_query_subqueries=["first subquery", "second subquery"],
    )

    assert [call["question"] for call in calls] == [
        "original",
        "first subquery",
        "second subquery",
    ]
    assert all(call["limit"] == 10 for call in calls)
    assert len(results) == 3


def test_general_request_schemas_reject_multi_query() -> None:
    with pytest.raises(ValueError):
        RetrievalRequest(
            question="What is attention?",
            retrieval_strategy="multi_query",
        )
    with pytest.raises(ValueError):
        QueryRequest(
            question="What is attention?",
            retrieval_strategy="multi_query",
        )


def _page_payload(
    *,
    document_id: str,
    page_number: int,
    text: str,
    course_key: str = "database_systems",
    content_type: str = "native_text",
    chunk_index: int = 1,
) -> dict:
    return {
        "chunk_id": f"{document_id}:p{page_number:04d}:c{chunk_index:04d}",
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "course": "Database Systems",
        "course_key": course_key,
        "page_number": page_number,
        "chunk_index": chunk_index,
        "content_type": content_type,
        "text": text,
    }


def test_unicode_tokenization_normalizes_identifiers_numbers_and_arabic() -> None:
    tokens = unicode_tokens("ＡI_SCHEMA P_am=0.25 تعلُّم الآلة")

    assert tokens[:5] == ["ai_schema", "p_am", "=", "0", "25"]
    assert "تعلم" in tokens
    assert "الآلة" in tokens


def test_bm25_page_grouping_merges_types_without_duplicate_text() -> None:
    repeated = "FD X → Y appears here."
    pages = build_page_documents(
        [
            _page_payload(
                document_id="db",
                page_number=4,
                text=repeated,
            ),
            _page_payload(
                document_id="db",
                page_number=4,
                text="A table explains the FD.",
                chunk_index=2,
            ),
            _page_payload(
                document_id="db",
                page_number=4,
                text=repeated,
                content_type="visual_description",
            ),
        ]
    )

    assert len(pages) == 1
    assert pages[0]["text"].count(repeated) == 1
    assert pages[0]["matched_content_types"] == [
        "native_text",
        "visual_description",
    ]


def test_lexical_ranking_and_empty_results_are_safe() -> None:
    index = PageBM25Index.from_payloads(
        [
            _page_payload(document_id="db", page_number=1, text="normal forms"),
            _page_payload(
                document_id="db",
                page_number=2,
                text="functional dependency X Y schema",
            ),
            _page_payload(document_id="db", page_number=3, text="transactions"),
            _page_payload(document_id="db", page_number=4, text="indexes"),
        ]
    )

    ranked = index.search("functional dependency", limit=5)

    assert ranked[0]["page_number"] == 2
    assert index.search("term-not-in-corpus", limit=5) == []
    assert index.search("!!!", limit=5) == []


def test_lexical_course_filter_is_applied() -> None:
    index = PageBM25Index.from_payloads(
        [
            _page_payload(
                document_id="db",
                page_number=1,
                text="schema dependency databaseonly",
            ),
            {
                **_page_payload(
                    document_id="llm",
                    page_number=1,
                    text="llmonly probability",
                    course_key="large_language_models",
                ),
                "course": "Large Language Models",
            },
            _page_payload(document_id="db", page_number=2, text="transactions"),
            _page_payload(document_id="db", page_number=3, text="normalization"),
        ]
    )

    ranked = index.search(
        "llmonly",
        limit=5,
        course_key="large_language_models",
    )

    assert len(ranked) == 1
    assert ranked[0]["course_key"] == "large_language_models"


def test_hybrid_rrf_deduplicates_pages_merges_types_and_tracks_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense_calls = []
    lexical_calls = []
    dense_page = _page_payload(
        document_id="shared",
        page_number=2,
        text="dense native evidence",
    )
    lexical_page = {
        **dense_page,
        "text": "[Native Text]\ndense native evidence\n\n"
        "[Visual Description]\nvisual table evidence",
        "matched_content_types": ["native_text", "visual_description"],
        "retrieval_sources": ["lexical"],
    }

    def fake_dense_matches(**kwargs):
        dense_calls.append(kwargs)
        return [{"score": 0.9, **dense_page}]

    def fake_lexical_matches(**kwargs):
        lexical_calls.append(kwargs)
        return [{"score": 3.0, **lexical_page}]

    monkeypatch.setattr(
        "app.vector_store.retrieve_dense_matches",
        fake_dense_matches,
    )
    monkeypatch.setattr(
        "app.vector_store.retrieve_lexical_matches",
        fake_lexical_matches,
    )

    results = retrieve_chunks(
        question="exactterm",
        top_k=5,
        qdrant_path="unused",
        collection_name="unused",
        ollama_base_url="unused",
        model="unused",
        batch_size=1,
        retrieval_strategy="hybrid",
    )

    assert len(results) == 1
    assert results[0]["retrieval_sources"] == ["dense", "lexical"]
    assert results[0]["matched_content_types"] == [
        "native_text",
        "visual_description",
    ]
    assert dense_calls[0]["limit"] == 100
    assert lexical_calls[0]["limit"] == 20


def test_dense_strategy_does_not_call_lexical_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    match = {
        "score": 0.8,
        **_page_payload(
            document_id="dense",
            page_number=1,
            text="dense evidence",
        ),
    }

    monkeypatch.setattr(
        "app.vector_store.retrieve_dense_matches",
        lambda **kwargs: [match],
    )

    def fail_lexical(**kwargs):
        raise AssertionError("dense retrieval called lexical search")

    monkeypatch.setattr(
        "app.vector_store.retrieve_lexical_matches",
        fail_lexical,
    )

    results = retrieve_chunks(
        question="question",
        top_k=5,
        qdrant_path="unused",
        collection_name="unused",
        ollama_base_url="unused",
        model="unused",
        batch_size=1,
        retrieval_strategy="dense",
    )

    assert results[0]["chunk_id"] == match["chunk_id"]


@pytest.mark.parametrize("strategy", ["lexical", "hybrid"])
def test_general_request_schemas_reject_lexical_and_hybrid(
    strategy: str,
) -> None:
    with pytest.raises(ValueError):
        RetrievalRequest(
            question="What is P(am | I)?",
            retrieval_strategy=strategy,
        )
    with pytest.raises(ValueError):
        QueryRequest(
            question="What is P(am | I)?",
            retrieval_strategy=strategy,
        )


def test_multilingual_script_detection_handles_arabic_and_english() -> None:
    assert detect_languages("معالجة اللغات الطبيعية") == ["ar"]
    assert detect_languages("Natural Language Processing") == ["en"]
    assert detect_languages("معالجة Natural Language") == ["ar", "en"]


def test_both_embedding_models_receive_identical_chunk_inputs() -> None:
    chunks = [
        {
            "chunk_id": "dictionary:p0040:c0001",
            "page_number": 40,
            "text": "Affective Computing حوسبة عاطفية",
        }
    ]
    nomic_fingerprint = identical_chunk_fingerprint(chunks)
    bge_fingerprint = identical_chunk_fingerprint([dict(chunks[0])])

    assert nomic_fingerprint == bge_fingerprint


def test_model_specific_query_prefix_selection() -> None:
    assert embedding_prefix("nomic", "query") == "search_query: "
    assert embedding_prefix("bge_m3", "query") == ""


def test_multilingual_experiment_collections_are_isolated() -> None:
    validate_experiment_collection(NOMIC_COLLECTION)
    validate_experiment_collection(BGE_M3_COLLECTION)

    with pytest.raises(ValueError):
        validate_experiment_collection("coursepilot_multicourse_multimodal")


def test_multilingual_dictionary_citation_validation() -> None:
    citation = {
        "filename": "SDAIA_Arabic_English_AI_Dictionary.pdf",
        "course": "AI Terminology",
        "page_number": 88,
        "chunk_id": "dictionary:p0088:c0001",
        "document_id": "dictionary",
    }

    assert is_valid_dictionary_citation(citation)
    assert not is_valid_dictionary_citation(
        {**citation, "page_number": 0}
    )
    assert not is_valid_dictionary_citation(
        {**citation, "filename": "another.pdf"}
    )


def test_multilingual_retrieval_returns_at_most_five_unique_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matches = [
        {
            "score": 1.0 - index / 100,
            "chunk_id": f"dictionary:p{index:04d}:c0001",
            "document_id": "dictionary",
            "filename": "SDAIA_Arabic_English_AI_Dictionary.pdf",
            "course": "AI Terminology",
            "course_key": "ai_terminology",
            "page_number": index,
            "text": f"page {index}",
        }
        for index in range(1, 8)
    ]
    matches.insert(1, {**matches[0], "chunk_id": "duplicate"})
    calls = []

    def fake_retrieve_dense_matches(**kwargs):
        calls.append(kwargs)
        return matches

    monkeypatch.setattr(
        "app.multilingual_embeddings.retrieve_dense_matches",
        fake_retrieve_dense_matches,
    )

    results, _ = retrieve_experiment_pages(
        question="ما هي معالجة اللغات الطبيعية؟",
        model_key="bge_m3",
        top_k=5,
        qdrant_path="unused",
        ollama_base_url="unused",
        batch_size=1,
    )

    assert len(results) == 5
    assert len(
        {
            (result["document_id"], result["page_number"])
            for result in results
        }
    ) == 5
    assert calls[0]["collection_name"] == BGE_M3_COLLECTION
    assert calls[0]["query_prefix"] == ""


def test_explicit_course_embedding_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        corpus_version="v1",
        visual_parent_child_enabled=True,
    )

    ai_route = resolve_retrieval_route("AI Terminology", settings)
    assert ai_route.collection_name == BGE_M3_COLLECTION
    assert ai_route.embedding_model == "bge-m3:latest"

    monkeypatch.setattr(
        "app.retrieval_routing.smart_energy_bge_adopted",
        lambda: True,
    )
    smart_route = resolve_retrieval_route(SMART_ENERGY_COURSE, settings)
    assert smart_route.collection_name == SMART_ENERGY_BGE_M3_COLLECTION
    assert smart_route.embedding_model == "bge-m3:latest"

    monkeypatch.setattr(
        "app.retrieval_routing.recursive_chunking_adopted",
        lambda: False,
    )
    default_route = resolve_retrieval_route("Deep Learning", settings)
    assert (
        default_route.collection_name
        == settings.visual_parent_child_collection
    )
    assert default_route.embedding_model == settings.ollama_embed_model


def test_recursive_route_applies_only_to_non_multilingual_courses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.retrieval_routing.recursive_chunking_adopted",
        lambda: True,
    )
    monkeypatch.setattr(
        "app.retrieval_routing.smart_energy_bge_adopted",
        lambda: True,
    )
    settings = Settings(
        corpus_version="v1",
        visual_parent_child_enabled=True,
    )

    default_route = resolve_retrieval_route("Deep Learning", settings)
    ai_route = resolve_retrieval_route("AI Terminology", settings)
    smart_route = resolve_retrieval_route(SMART_ENERGY_COURSE, settings)

    assert (
        default_route.collection_name
        == settings.visual_parent_child_collection
    )
    assert ai_route.collection_name == BGE_M3_COLLECTION
    assert smart_route.collection_name == SMART_ENERGY_BGE_M3_COLLECTION

    disabled = settings.model_copy(
        update={"visual_parent_child_enabled": False}
    )
    assert (
        resolve_retrieval_route("Deep Learning", disabled).collection_name
        == RECURSIVE_COLLECTION
    )


def test_smart_energy_route_falls_back_to_isolated_nomic_when_gate_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.retrieval_routing.smart_energy_bge_adopted",
        lambda: False,
    )

    route = resolve_retrieval_route(
        SMART_ENERGY_COURSE,
        Settings(corpus_version="v1"),
    )

    assert route.collection_name == SMART_ENERGY_NOMIC_COLLECTION
    assert route.embedding_model == "nomic-embed-text:latest"


def test_retrieve_endpoint_treats_smart_energy_as_metadata_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_retrieve_active_documents(**kwargs):
        calls.append(kwargs)
        return (
            [
                {
                    "score": 0.91,
                    "backend_score": 0.84,
                    "original_backend_score": 0.84,
                    "common_rerank_score": 0.91,
                    "chunk_id": "smart:p0001:c0001",
                    "document_id": "smart",
                    "filename": "multilingual_smart_energy_notes.txt",
                    "course": SMART_ENERGY_COURSE,
                    "course_key": "multilingual_smart_energy",
                    "page_number": 1,
                    "entry_marker": "ENTRY 1",
                    "citation_unit": "entry",
                    "text": "ENTRY 1 — SOLAR CANOPY",
                    "collection_name": SMART_ENERGY_BGE_M3_COLLECTION,
                    "embedding_model": "bge-m3:latest",
                    "backend_rank": 1,
                    "retrieval_sources": ["dense"],
                }
            ],
            {
                "strategy": "dense_multi_backend_bge_common_rerank",
                "common_reranking_model": "bge-m3:latest",
                "final_embedding_model": "bge-m3:latest",
                "course_filter": SMART_ENERGY_COURSE,
                "document_id_filter": None,
                "queried_backends": [
                    {
                        "collection_name": SMART_ENERGY_BGE_M3_COLLECTION,
                        "embedding_model": "bge-m3:latest",
                    }
                ],
                "raw_scores_compared_across_models": False,
            },
        )

    monkeypatch.setattr(
        "app.api.routes.retrieval.retrieve_active_documents",
        fake_retrieve_active_documents,
    )

    response = TestClient(app).post(
        "/retrieve",
        json={
            "question": "ما القدرة القصوى للمظلة الشمسية؟",
            "course": SMART_ENERGY_COURSE,
            "top_k": 5,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["collection_name"] == "multiple_active_collections"
    assert body["embedding_model"] == "bge-m3:latest"
    assert body["retrieval_strategy"] == (
        "dense_multi_backend_bge_common_rerank"
    )
    assert body["results"][0]["entry_marker"] == "ENTRY 1"
    assert calls[0]["retrieval_strategy"] is None
    assert calls[0]["course"] == SMART_ENERGY_COURSE


def test_query_endpoint_preserves_shared_routing_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_generate_grounded_answer(**kwargs):
        calls.append(kwargs)
        return {
            "answer": "120 كيلوواط.",
            "answerable": True,
            "citations": [],
            "embedding_model": "bge-m3:latest",
            "collection_name": SMART_ENERGY_BGE_M3_COLLECTION,
            "routing_reason": "Smart Energy development gate passed",
        }

    monkeypatch.setattr(
        "app.api.routes.query.generate_grounded_answer",
        fake_generate_grounded_answer,
    )

    response = TestClient(app).post(
        "/query",
        json={
            "question": "ما القدرة القصوى للمظلة الشمسية؟",
            "course": SMART_ENERGY_COURSE,
            "top_k": 5,
        },
    )

    assert response.status_code == 200
    assert response.json()["collection_name"] == (
        SMART_ENERGY_BGE_M3_COLLECTION
    )
    assert calls[0]["course"] == SMART_ENERGY_COURSE
