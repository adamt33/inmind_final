import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.document_routing import (
    CollectionBackend,
    DocumentRouteNotFoundError,
    register_document_route,
    remove_document_route,
    resolve_catalog_document,
    retrieve_active_documents,
    retrieve_targeted_catalog_document,
)
from app.generation import GenerationOutput
from app.main import app
from app.vector_store import QUERY_PREFIX

ARABIC_EDUCATION_QUESTION = (
    "كيف يساعد الذكاء الاصطناعي المعلمين على دعم الطلاب الذين يحتاجون "
    "إلى مساعدة إضافية؟"
)
ARABIC_EDUCATION_EVIDENCE = (
    "يساعد الذكاء الاصطناعي المعلم على تقديم مساعدة إضافية عبر تحليل "
    "الحضور والواجبات ونتائج الاختبارات، ثم تنبيه المعلم إلى الطلاب "
    "الذين يحتاجون إلى الدعم."
)


def _settings(
    tmp_path: Path,
    *,
    api_key: str | None = None,
) -> Settings:
    return Settings(
        corpus_version="v1",
        gemini_api_key=SecretStr(api_key) if api_key else None,
        qdrant_path=str(tmp_path / "qdrant"),
        multimodal_collection="legacy_nomic",
        visual_parent_child_enabled=False,
        nomic_documents_collection="general_nomic",
        bge_documents_collection="general_bge",
        routing_registry_path=str(tmp_path / "document_routes.json"),
        upload_dir=str(tmp_path / "uploads"),
        extracted_dir=str(tmp_path / "extracted"),
        chunks_dir=str(tmp_path / "chunks"),
        vision_cache_dir=str(tmp_path / "vision"),
        multi_query_cache_dir=str(tmp_path / "multi_query"),
        embedding_batch_size=32,
    )


def _backend(
    name: str,
    settings: Settings,
    *,
    bge: bool = False,
) -> CollectionBackend:
    return CollectionBackend(
        collection_name=name,
        backend="bge_m3" if bge else "nomic",
        embedding_model=(
            settings.bge_embed_model if bge else settings.ollama_embed_model
        ),
        query_prefix="" if bge else QUERY_PREFIX,
        source="test",
    )


def _candidate(
    document_id: str,
    text: str,
    *,
    filename: str | None = None,
    unit_number: int = 1,
    score: float = 0.99,
    content_type: str = "native_text",
) -> dict[str, Any]:
    return {
        "score": score,
        "chunk_id": f"{document_id}:p{unit_number:04d}:{content_type}",
        "document_id": document_id,
        "filename": filename or f"{document_id}.pdf",
        "course": None,
        "course_key": None,
        "file_type": "pdf",
        "citation_unit": "page",
        "unit_number": unit_number,
        "page_number": unit_number,
        "chunk_index": 1,
        "text": text,
        "content_type": content_type,
    }


def _semantic_embeddings(
    texts,
    model: str,
    ollama_base_url: str,
    prefix: str,
    batch_size: int,
) -> list[list[float]]:
    del model, ollama_base_url, prefix, batch_size
    anchors = (
        "مساعدة",
        "طاقة",
        "batterie",
        "fréquence",
        "العدادات",
        "pooling",
        "attention",
    )
    vectors = []
    for text in texts:
        folded = text.casefold()
        vector = [float(anchor in folded) for anchor in anchors]
        vector.append(1.0 if not any(vector) else 0.0)
        vectors.append(vector)
    return vectors


def _patch_global_backends(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    backends: list[CollectionBackend],
) -> None:
    monkeypatch.setattr(
        "app.document_routing.active_collection_backends",
        lambda unused: backends,
    )
    monkeypatch.setattr(
        "app.document_routing._existing_collection_names",
        lambda unused: {backend.collection_name for backend in backends},
    )
    monkeypatch.setattr(
        "app.vector_store.embed_texts",
        _semantic_embeddings,
    )


def test_arabic_rank_one_candidate_wins_common_space_reranking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    backends = [
        _backend("legacy_nomic", settings),
        _backend("ai_terms_bge", settings, bge=True),
        _backend("smart_energy_bge", settings, bge=True),
        _backend("general_nomic", settings),
        _backend("general_bge", settings, bge=True),
    ]
    _patch_global_backends(monkeypatch, settings, backends)

    def fake_first_stage(**kwargs):
        name = kwargs["collection_name"]
        if name == "general_bge":
            return [
                _candidate(
                    "arabic-education",
                    ARABIC_EDUCATION_EVIDENCE,
                    filename="arabic_ai_education.txt",
                    score=0.61,
                )
            ]
        return [
            _candidate(
                f"irrelevant-{name}",
                f"Unrelated rank-one evidence from {name}.",
                score=0.99,
            )
        ]

    monkeypatch.setattr(
        "app.document_routing.retrieve_dense_matches",
        fake_first_stage,
    )

    results, routing = retrieve_active_documents(
        question=ARABIC_EDUCATION_QUESTION,
        course=None,
        top_k=5,
        settings=settings,
    )

    assert results[0]["filename"] == "arabic_ai_education.txt"
    assert results[0]["collection_name"] == "general_bge"
    assert results[0]["backend_rank"] == 1
    assert results[0]["backend_score"] == 0.61
    assert results[0]["common_rerank_score"] == pytest.approx(1.0)
    assert "الحضور والواجبات ونتائج الاختبارات" in results[0]["text"]
    assert "تنبيه المعلم" in results[0]["text"]
    assert len({result["score"] for result in results}) > 1
    assert routing["strategy"] == "dense_multi_backend_bge_common_rerank"
    assert routing["candidate_count_before_deduplication"] == 5
    assert routing["candidate_count_after_deduplication"] == 5
    assert routing["candidate_count_reranked"] == 5
    assert routing["common_reranking_model"] == settings.bge_embed_model
    assert routing["raw_scores_compared_across_models"] is False


@pytest.mark.parametrize(
    ("question", "relevant_text"),
    [
        (
            "ما مقدار طاقة النظام؟",
            "تبلغ طاقة النظام مئة وعشرين كيلوواط.",
        ),
        (
            "Quand la batterie fonctionne-t-elle ?",
            "La batterie fonctionne entre dix-huit et vingt-deux heures.",
        ),
        (
            "Quelle est la fréquence التي تستخدمها العدادات؟",
            "La fréquence التي تستخدمها العدادات هي خمس دقائق.",
        ),
        (
            "What does pooling do?",
            "Pooling reduces the spatial dimensions of a feature map.",
        ),
    ],
    ids=["arabic", "french", "mixed", "english"],
)
def test_common_reranking_supports_multilingual_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    relevant_text: str,
) -> None:
    settings = _settings(tmp_path)
    backends = [
        _backend("nomic", settings),
        _backend("bge", settings, bge=True),
    ]
    _patch_global_backends(monkeypatch, settings, backends)
    monkeypatch.setattr(
        "app.document_routing.retrieve_dense_matches",
        lambda **kwargs: (
            [_candidate("relevant", relevant_text, score=0.40)]
            if kwargs["collection_name"] == "bge"
            else [_candidate("irrelevant", "Unrelated material.", score=0.99)]
        ),
    )

    results, _ = retrieve_active_documents(
        question=question,
        course=None,
        top_k=5,
        settings=settings,
    )

    assert results[0]["document_id"] == "relevant"
    assert results[0]["common_rerank_score"] > results[1][
        "common_rerank_score"
    ]


def test_visual_and_native_candidates_share_one_final_citation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    backends = [_backend("multimodal", settings)]
    _patch_global_backends(monkeypatch, settings, backends)
    native = _candidate(
        "attention-document",
        "The attention page introduces source and destination tokens.",
        unit_number=4,
        score=0.88,
    )
    visual = _candidate(
        "attention-document",
        "The attention diagram shows the strongest attention connection.",
        unit_number=4,
        score=0.87,
        content_type="visual_description",
    )
    other = _candidate(
        "other-document",
        "Unrelated evidence.",
        unit_number=2,
    )
    monkeypatch.setattr(
        "app.document_routing.retrieve_dense_matches",
        lambda **kwargs: [native, visual, other],
    )

    results, routing = retrieve_active_documents(
        question="Which attention connection is strongest?",
        course=None,
        top_k=5,
        settings=settings,
    )

    assert len(results) == 2
    assert results[0]["document_id"] == "attention-document"
    assert results[0]["page_number"] == 4
    assert results[0]["matched_content_types"] == [
        "native_text",
        "visual_description",
    ]
    assert "[Native text]" in results[0]["text"]
    assert "[Visual description]" in results[0]["text"]
    assert routing["candidate_count_before_deduplication"] == 3
    assert routing["candidate_count_after_deduplication"] == 2


def test_global_results_are_bounded_to_five_unique_citations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    backends = [
        _backend("first", settings),
        _backend("second", settings, bge=True),
    ]
    _patch_global_backends(monkeypatch, settings, backends)
    monkeypatch.setattr(
        "app.document_routing.retrieve_dense_matches",
        lambda **kwargs: [
            _candidate(
                f"{kwargs['collection_name']}-{index}",
                f"Pooling evidence {index}.",
                unit_number=index,
            )
            for index in range(1, 6)
        ],
    )

    results, routing = retrieve_active_documents(
        question="What does pooling do?",
        course=None,
        top_k=5,
        settings=settings,
    )

    citation_keys = {
        (
            result["document_id"],
            result["citation_unit"],
            result["unit_number"],
        )
        for result in results
    }
    assert len(results) == len(citation_keys) == 5
    assert routing["candidate_count_before_deduplication"] == 10
    assert routing["candidate_count_reranked"] == 10


def _create_scoped_collection(
    settings: Settings,
    selected_document_id: str,
    unrelated_document_id: str,
) -> None:
    client = QdrantClient(path=settings.qdrant_path)
    try:
        client.create_collection(
            collection_name=settings.nomic_documents_collection,
            vectors_config=models.VectorParams(
                size=8,
                distance=models.Distance.COSINE,
            ),
        )
        client.upsert(
            collection_name=settings.nomic_documents_collection,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=_semantic_embeddings(
                        ["pooling selected"],
                        "",
                        "",
                        "",
                        32,
                    )[0],
                    payload={
                        **_candidate(
                            selected_document_id,
                            "Pooling selected evidence on page one.",
                            unit_number=1,
                        ),
                        "course": "Chosen Course",
                        "course_key": "chosen_course",
                    },
                ),
                models.PointStruct(
                    id=str(uuid4()),
                    vector=_semantic_embeddings(
                        ["secondary selected evidence"],
                        "",
                        "",
                        "",
                        32,
                    )[0],
                    payload={
                        **_candidate(
                            selected_document_id,
                            "Secondary selected evidence on page two.",
                            unit_number=2,
                        ),
                        "course": "Chosen Course",
                        "course_key": "chosen_course",
                    },
                ),
                models.PointStruct(
                    id=str(uuid4()),
                    vector=_semantic_embeddings(
                        ["pooling unrelated"],
                        "",
                        "",
                        "",
                        32,
                    )[0],
                    payload={
                        **_candidate(
                            unrelated_document_id,
                            "Pooling unrelated evidence.",
                        ),
                        "course": "Chosen Course",
                        "course_key": "chosen_course",
                    },
                ),
            ],
            wait=True,
        )
    finally:
        client.close()


def _register_scoped_route(
    settings: Settings,
    document_id: str,
) -> None:
    register_document_route(
        settings,
        {
            "document_id": document_id,
            "filename": f"{document_id}.pdf",
            "course": "Chosen Course",
            "embedding_model": settings.ollama_embed_model,
            "collection_name": settings.nomic_documents_collection,
        },
    )


def _patch_endpoint_settings(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
) -> None:
    for module in (
        "app.api.routes.retrieval",
        "app.api.routes.query",
    ):
        monkeypatch.setattr(f"{module}.get_settings", lambda: settings)


def test_document_scope_uses_exact_document_and_course_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    selected = str(uuid4())
    unrelated = str(uuid4())
    _create_scoped_collection(settings, selected, unrelated)
    _register_scoped_route(settings, selected)
    monkeypatch.setattr("app.vector_store.embed_texts", _semantic_embeddings)

    results, routing = retrieve_active_documents(
        question="What does pooling do?",
        course="Chosen Course",
        document_id=selected,
        top_k=5,
        settings=settings,
    )

    assert results
    assert {result["document_id"] for result in results} == {selected}
    assert routing["strategy"] == "dense_document_scoped"
    assert routing["document_id_filter"] == selected
    assert routing["course_filter"] == "Chosen Course"
    assert routing["common_reranking_model"] is None
    assert all(result["common_rerank_score"] is None for result in results)

    no_course_match, _ = retrieve_active_documents(
        question="What does pooling do?",
        course="Different Course",
        document_id=selected,
        top_k=5,
        settings=settings,
    )
    assert no_course_match == []


def test_targeted_catalog_fallback_resolves_unregistered_baseline_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    selected = str(uuid4())
    unrelated = str(uuid4())
    _create_scoped_collection(settings, selected, unrelated)
    chunks = Path(settings.chunks_dir)
    chunks.mkdir(parents=True, exist_ok=True)
    (chunks / f"{selected}.json").write_text(
        json.dumps(
            {
                "document_id": selected,
                "filename": "Baseline_Lecture.pdf",
                "course": "Chosen Course",
                "file_type": "pdf",
                "citation_unit": "page",
                "chunks": [
                    {
                        "document_id": selected,
                        "filename": "Baseline_Lecture.pdf",
                        "course": "Chosen Course",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("app.vector_store.embed_texts", _semantic_embeddings)

    resolved = resolve_catalog_document(
        settings=settings,
        filename="BASELINE_LECTURE",
    )
    results, routing = retrieve_targeted_catalog_document(
        question="What does pooling do?",
        course="Chosen Course",
        filename="baseline_lecture",
        top_k=5,
        settings=settings,
    )

    assert resolved["document_id"] == selected
    assert results
    assert {item["document_id"] for item in results} == {selected}
    assert routing["targeted_catalog_fallback"] is True
    assert routing["resolved_document_id"] == selected
    assert routing["resolved_filename"] == "Baseline_Lecture.pdf"
    assert routing["queried_backends"][0]["collection_name"] == "general_nomic"


def test_targeted_catalog_resolution_rejects_unknown_filename(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    Path(settings.chunks_dir).mkdir(parents=True, exist_ok=True)

    with pytest.raises(DocumentRouteNotFoundError):
        resolve_catalog_document(settings=settings, filename="arbitrary lecture words")


def test_targeted_catalog_recovery_prefers_existing_explicit_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    selected = str(uuid4())
    unrelated = str(uuid4())
    _create_scoped_collection(settings, selected, unrelated)
    _register_scoped_route(settings, selected)
    monkeypatch.setattr("app.vector_store.embed_texts", _semantic_embeddings)

    results, routing = retrieve_targeted_catalog_document(
        question="What does pooling do?",
        course="Chosen Course",
        document_id=selected,
        filename=f"{selected}",
        top_k=5,
        settings=settings,
    )

    assert results
    assert routing["targeted_catalog_fallback"] is False
    assert routing["strategy"] == "dense_document_scoped"


def test_unknown_and_deleted_document_scopes_return_404(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    selected = str(uuid4())
    unrelated = str(uuid4())
    _create_scoped_collection(settings, selected, unrelated)
    _register_scoped_route(settings, selected)
    _patch_endpoint_settings(monkeypatch, settings)
    monkeypatch.setattr("app.vector_store.embed_texts", _semantic_embeddings)
    client = TestClient(app)
    unknown = str(uuid4())

    assert client.post(
        "/retrieve",
        json={"question": "pooling", "document_id": unknown},
    ).status_code == 404
    assert client.post(
        "/query",
        json={"question": "pooling", "document_id": unknown},
    ).status_code == 404
    assert remove_document_route(settings, selected) is True
    assert client.post(
        "/retrieve",
        json={"question": "pooling", "document_id": selected},
    ).status_code == 404
    with pytest.raises(DocumentRouteNotFoundError):
        retrieve_active_documents(
            question="pooling",
            course=None,
            document_id=selected,
            top_k=5,
            settings=settings,
        )
    assert client.post(
        "/retrieve",
        json={"question": "pooling", "document_id": "../unsafe"},
    ).status_code == 422


def test_retrieve_and_query_share_document_evidence_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path, api_key="test-only-key").model_copy(
        update={"academic_generation_provider": "gemini"}
    )
    selected = str(uuid4())
    unrelated = str(uuid4())
    _create_scoped_collection(settings, selected, unrelated)
    _register_scoped_route(settings, selected)
    _patch_endpoint_settings(monkeypatch, settings)
    monkeypatch.setattr("app.vector_store.embed_texts", _semantic_embeddings)

    class FakeModels:
        def generate_content(self, **kwargs):
            del kwargs
            return SimpleNamespace(
                parsed=GenerationOutput(
                    answerable=True,
                    answer="The supplied evidence answers the question.",
                    used_source_ids=["S1", "S2"],
                )
            )

    class FakeClient:
        def __init__(self, **kwargs):
            del kwargs
            self.models = FakeModels()

    monkeypatch.setattr(
        "app.academic_generation_provider.genai.Client",
        FakeClient,
    )
    client = TestClient(app)
    request = {
        "question": "What does pooling do?",
        "document_id": selected,
        "top_k": 5,
    }

    retrieval = client.post("/retrieve", json=request)
    query = client.post("/query", json=request)

    assert retrieval.status_code == query.status_code == 200
    retrieved_ids = [
        result["chunk_id"] for result in retrieval.json()["results"]
    ]
    cited_ids = [
        citation["chunk_id"] for citation in query.json()["citations"]
    ]
    assert cited_ids == retrieved_ids
    assert retrieval.json()["retrieval_strategy"] == (
        query.json()["retrieval_strategy"]
    ) == "dense_document_scoped"


def test_openapi_documents_optional_document_scope() -> None:
    schema = app.openapi()
    for endpoint in ("/retrieve", "/query"):
        request_schema = schema["paths"][endpoint]["post"]["requestBody"][
            "content"
        ]["application/json"]["schema"]["$ref"]
        schema_name = request_schema.rsplit("/", 1)[-1]
        body = schema["components"]["schemas"][schema_name]
        assert "document_id" in body["properties"]
        assert "document_id" not in body.get("required", [])
        assert "Optional exact uploaded-document ID" in body["properties"][
            "document_id"
        ]["description"]
