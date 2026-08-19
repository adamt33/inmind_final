from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from app.catalog import CATALOG_DOCUMENT_FIELDS, build_coursepilot_catalog
from app.mcp_server import (
    get_document_details,
    mcp,
    retrieve_course_evidence,
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False),
        encoding="utf-8",
    )


def test_catalog_whitelists_and_deduplicates_metadata(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "document_routes.json"
    chunks = tmp_path / "chunks"
    _write_json(
        chunks / "doc-1.json",
        {
            "document_id": "doc-1",
            "filename": "lecture.pdf",
            "course": "Deep Learning",
            "secret": "must-not-appear",
            "local_path": "C:/private/lecture.pdf",
            "chunks": [
                {
                    "document_id": "doc-1",
                    "filename": "lecture.pdf",
                    "course": "Deep Learning",
                    "citation_unit": "page",
                    "text": "Document content must not enter the catalog.",
                }
            ],
        },
    )
    _write_json(
        chunks / "duplicate.json",
        {
            "document_id": "doc-1",
            "filename": "duplicate-name.pdf",
            "course": "Wrong Course",
            "chunks": [{"text": "duplicate content"}],
        },
    )
    _write_json(
        registry,
        {
            "schema_version": 1,
            "documents": {
                "doc-1": {
                    "document_id": "doc-1",
                    "filename": "lecture.pdf",
                    "course": "Deep Learning",
                    "file_type": "pdf",
                    "citation_unit": "page",
                    "searchable": True,
                    "embedding_model": "nomic-embed-text:latest",
                    "collection_name": "coursepilot-documents",
                    "api_key": "must-not-appear",
                }
            },
        },
    )

    catalog = build_coursepilot_catalog(
        registry_path=registry,
        chunks_directory=chunks,
    )

    assert catalog["document_count"] == 1
    assert catalog["courses"] == ["Deep Learning"]
    document = catalog["documents"][0]
    assert set(document) == set(CATALOG_DOCUMENT_FIELDS)
    assert document["embedding_model"] == "nomic-embed-text:latest"
    assert document["collection_name"] == "coursepilot-documents"
    assert document["exact_document_routing_available"] is True
    serialized = json.dumps(catalog)
    assert "must-not-appear" not in serialized
    assert "Document content" not in serialized
    assert "C:/private" not in serialized


def test_catalog_skips_missing_and_malformed_metadata(tmp_path: Path) -> None:
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    (chunks / "broken.json").write_text("{not json", encoding="utf-8")

    catalog = build_coursepilot_catalog(
        registry_path=tmp_path / "missing-routes.json",
        chunks_directory=chunks,
    )

    assert catalog["documents"] == []
    assert catalog["courses"] == []


@pytest.mark.parametrize("question", ["", "   "])
def test_retrieve_course_evidence_rejects_blank_question(
    question: str,
) -> None:
    with pytest.raises(ValueError, match="question must not be blank"):
        asyncio.run(retrieve_course_evidence(question))


@pytest.mark.parametrize("top_k", [0, 6, True, 1.5])
def test_retrieve_course_evidence_enforces_top_k(top_k: Any) -> None:
    with pytest.raises(ValueError, match="top_k"):
        asyncio.run(
            retrieve_course_evidence("What is generalization?", top_k=top_k)
        )


def test_retrieve_reuses_production_service_and_whitelists_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_retrieve(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        calls.append(kwargs)
        return [
            {
                "score": 0.91,
                "text": "Generalization error concerns unseen examples.",
                "course": "Deep Learning",
                "filename": "lecture.pdf",
                "document_id": "doc-1",
                "file_type": "pdf",
                "citation_unit": "page",
                "unit_number": 12,
                "page_number": 12,
                "collection_name": "coursepilot-multimodal",
                "embedding_model": "nomic-embed-text:latest",
                "content_type": "native_text",
                "secret": "must-not-appear",
                "filesystem_path": "C:/private/file.pdf",
            }
        ], {
            "strategy": "dense_multi_backend_bge_common_rerank",
            "final_embedding_model": "bge-m3:latest",
            "queried_backends": [
                {
                    "collection_name": "coursepilot-multimodal",
                    "embedding_model": "nomic-embed-text:latest",
                    "query_prefix": "search_query: ",
                    "source": "internal-only",
                }
            ],
            "unsafe_internal": "must-not-appear",
        }

    settings = object()
    monkeypatch.setattr("app.mcp_server.get_settings", lambda: settings)
    monkeypatch.setattr(
        "app.mcp_server.retrieve_active_documents",
        fake_retrieve,
    )

    result = asyncio.run(
        retrieve_course_evidence(
            " What is generalization? ",
            course="Deep Learning",
            top_k=3,
        )
    )

    assert len(calls) == 1
    assert calls[0] == {
        "question": "What is generalization?",
        "course": "Deep Learning",
        "top_k": 3,
        "settings": settings,
        "retrieval_strategy": "dense",
        "document_id": None,
    }
    assert result["result_count"] == 1
    assert {
        key: value
        for key, value in result["routing"].items()
        if key not in {"active_course", "latency_ms", "result_count", "route_status"}
    } == {
        "strategy": "dense_multi_backend_bge_common_rerank",
        "final_embedding_model": "bge-m3:latest",
        "embedding_models": ["nomic-embed-text:latest"],
        "collections": ["coursepilot-multimodal"],
        "queried_backends": [
            {
                "collection_name": "coursepilot-multimodal",
                "embedding_model": "nomic-embed-text:latest",
            }
        ],
    }
    assert result["routing"]["active_course"] == "Deep Learning"
    assert result["routing"]["result_count"] == 1
    assert result["routing"]["route_status"] == "active"
    assert result["routing"]["latency_ms"] >= 0
    evidence = result["evidence"][0]
    assert set(evidence) == {
        "rank",
        "text",
        "course",
        "filename",
        "document_id",
        "file_type",
        "citation_unit",
        "authoritative_unit_number",
        "page_number",
        "retrieval_score",
        "collection_name",
        "embedding_model",
        "matched_content_types",
        "chunk_id",
        "entry_marker",
        "section_heading",
        "slide_title",
        "backend_rank",
        "backend_score",
        "common_rerank_score",
        "retrieval_sources",
    }
    assert evidence["authoritative_unit_number"] == 12
    assert "must-not-appear" not in json.dumps(result)
    assert "C:/private" not in json.dumps(result)


def test_targeted_recovery_uses_catalog_fallback_without_changing_normal_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_targeted(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        calls.append(kwargs)
        return [], {
            "strategy": "dense_targeted_catalog_document_scoped",
            "final_embedding_model": "bge-m3:latest",
            "queried_backends": [
                {
                    "collection_name": "course-specific-bge",
                    "embedding_model": "bge-m3:latest",
                }
            ],
            "targeted_catalog_fallback": True,
            "resolved_document_id": "canonical-doc",
            "resolved_filename": "Lecture.pdf",
            "resolved_course": "AI Terminology",
        }

    settings = object()
    monkeypatch.setattr("app.mcp_server.get_settings", lambda: settings)
    monkeypatch.setattr(
        "app.mcp_server.retrieve_targeted_catalog_document",
        fake_targeted,
    )

    result = asyncio.run(
        retrieve_course_evidence(
            "Define the term.",
            course="AI Terminology",
            document_id="canonical-doc",
            top_k=3,
            targeted_recovery=True,
            document_filename="LECTURE",
        )
    )

    assert calls == [
        {
            "question": "Define the term.",
            "course": "AI Terminology",
            "top_k": 3,
            "settings": settings,
            "document_id": "canonical-doc",
            "filename": "LECTURE",
        }
    ]
    assert result["routing"]["resolved_document_id"] == "canonical-doc"
    assert result["routing"]["collections"] == ["course-specific-bge"]


def test_document_filename_is_rejected_outside_targeted_recovery() -> None:
    with pytest.raises(ValueError, match="targeted recovery"):
        asyncio.run(
            retrieve_course_evidence(
                "Define pooling.",
                document_filename="Lecture.pdf",
            )
        )


def test_get_document_details_success_and_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = {
        field: None for field in CATALOG_DOCUMENT_FIELDS
    }
    document.update(
        {
            "document_id": "doc-1",
            "filename": "lecture.pdf",
            "course": "Deep Learning",
            "searchable": True,
            "exact_document_routing_available": True,
        }
    )
    monkeypatch.setattr(
        "app.mcp_server.build_coursepilot_catalog",
        lambda: {"documents": [document]},
    )

    found = asyncio.run(get_document_details("doc-1"))
    missing = asyncio.run(get_document_details("missing-doc"))

    assert found == {
        "status": "found",
        "document_id": "doc-1",
        "document": document,
    }
    assert missing == {
        "status": "not_found",
        "document_id": "missing-doc",
        "document": None,
    }


def test_tools_and_catalog_resource_are_registered_with_descriptions() -> None:
    tools = asyncio.run(mcp.list_tools())
    resources = asyncio.run(mcp.list_resources())

    tool_map = {tool.name: tool for tool in tools}
    assert set(tool_map) == {
        "retrieve_course_evidence",
        "retrieve_multi_hop_evidence",
        "get_document_details",
        "list_tutoring_slots",
        "create_tutoring_booking",
        "update_tutoring_booking",
        "cancel_tutoring_booking",
        "send_booking_confirmation",
        "classify_coursepilot_intent",
    }
    assert all((tool.description or "").strip() for tool in tool_map.values())
    catalog = next(
        resource
        for resource in resources
        if str(resource.uri) == "coursepilot://catalog"
    )
    assert (catalog.description or "").strip()
    knowledge_graph = next(
        resource
        for resource in resources
        if str(resource.uri) == "coursepilot://knowledge-graph"
    )
    assert (knowledge_graph.description or "").strip()
    assert (retrieve_course_evidence.__doc__ or "").strip()
    assert (get_document_details.__doc__ or "").strip()
    intent_resource = next(
        resource
        for resource in resources
        if str(resource.uri) == "coursepilot://intent-classifier"
    )
    assert (intent_resource.description or "").strip()
    assert all("side effect" in (tool.description or "").casefold() for name, tool in tool_map.items() if name.startswith(("list_tutoring", "create_tutoring", "update_tutoring", "cancel_tutoring", "send_booking")))
    assert all(
        tool.parameters.get("additionalProperties") is False
        and (tool.output_schema or {}).get("additionalProperties") is False
        for name, tool in tool_map.items()
        if name.startswith(
            (
                "list_tutoring",
                "create_tutoring",
                "update_tutoring",
                "cancel_tutoring",
                "send_booking",
            )
        )
    )
