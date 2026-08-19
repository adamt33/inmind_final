"""Deterministic tests for Knowledge Graph v1 and bounded multi-hop retrieval."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import app.mcp_server as mcp_server
from app.agents.graph import build_coursepilot_agent_graph, invoke_coursepilot_agent
from app.agents.retrieval_specialist import make_retrieval_specialist
from app.chat_api import _safe_activity
from app.knowledge_graph import (
    GRAPH_SCHEMA_VERSION,
    GraphRuntime,
    build_knowledge_graph,
    explicit_cross_course_request,
    resolve_explicit_courses,
    retrieve_multi_hop,
    validate_retrieval_scope,
)
from app.streamlit_client import format_activity_event, sanitize_activity


def _chunk(
    document_id: str,
    course: str,
    unit: int,
    text: str,
) -> dict[str, Any]:
    return {
        "chunk_id": f"{document_id}:p{unit:04d}:c0001",
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "course": course,
        "course_key": course.casefold().replace(" ", "_"),
        "file_type": "pdf",
        "citation_unit": "page",
        "unit_number": unit,
        "page_number": unit,
        "text": text,
        "canonical_sha256": hashlib.sha256(document_id.encode()).hexdigest(),
        "normalization_status": "native_original",
    }


def _write_chunks(root: Path) -> Path:
    chunks = root / "chunks"
    chunks.mkdir()
    rows = {
        "d1": [_chunk("d1", "Networks", 1, "routing protocol packets forwarding table")],
        "d2": [_chunk("d2", "Networks", 1, "routing protocol convergence forwarding paths")],
        "d3": [_chunk("d3", "Deep Learning", 1, "convolution feature maps pooling")],
    }
    for document_id, values in rows.items():
        (chunks / f"{document_id}.json").write_text(
            json.dumps({"chunks": values}), encoding="utf-8"
        )
    return chunks


def _runtime() -> GraphRuntime:
    units = {
        "unit:d1:page:1": {
            "id": "unit:d1:page:1", "type": "Unit", "document_id": "d1",
            "filename": "d1.pdf", "course": "Networks", "course_key": "networks",
            "citation_unit": "page", "unit_number": 1, "page_number": 1,
            "source_text_fingerprint": "a",
        },
        "unit:d2:page:1": {
            "id": "unit:d2:page:1", "type": "Unit", "document_id": "d2",
            "filename": "d2.pdf", "course": "Networks", "course_key": "networks",
            "citation_unit": "page", "unit_number": 1, "page_number": 1,
            "source_text_fingerprint": "b",
        },
        "unit:d3:page:1": {
            "id": "unit:d3:page:1", "type": "Unit", "document_id": "d3",
            "filename": "d3.pdf", "course": "Deep Learning", "course_key": "deep_learning",
            "citation_unit": "page", "unit_number": 1, "page_number": 1,
            "source_text_fingerprint": "c",
        },
    }
    concepts = {
        "concept:routing": {"unit:d1:page:1", "unit:d2:page:1"},
        "concept:convolution": {"unit:d3:page:1"},
    }
    return GraphRuntime(
        graph={"nodes": [], "edges": []},
        units=units,
        concepts_by_unit={
            "unit:d1:page:1": frozenset({"concept:routing"}),
            "unit:d2:page:1": frozenset({"concept:routing"}),
            "unit:d3:page:1": frozenset({"concept:convolution"}),
        },
        units_by_concept={key: frozenset(value) for key, value in concepts.items()},
        concept_labels={"concept:routing": "routing protocol", "concept:convolution": "convolution"},
        concept_neighbors={},
        direct_unit_neighbors={
            "unit:d1:page:1": (("unit:d2:page:1", 1.0),),
            "unit:d2:page:1": (("unit:d1:page:1", 1.0),),
        },
        unit_text={
            "unit:d1:page:1": "routing protocol forwarding",
            "unit:d2:page:1": "routing protocol convergence",
            "unit:d3:page:1": "convolution feature maps",
        },
    )


def test_graph_build_is_byte_identical_and_source_backed(tmp_path: Path) -> None:
    chunks = _write_chunks(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"corpus":"v2"}', encoding="utf-8")
    first = build_knowledge_graph(chunks_root=chunks, corpus_manifest_path=manifest)
    second = build_knowledge_graph(chunks_root=chunks, corpus_manifest_path=manifest)
    encoded_first = json.dumps(first, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    encoded_second = json.dumps(second, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert encoded_first == encoded_second
    assert first["schema_version"] == GRAPH_SCHEMA_VERSION
    unit = next(item for item in first["nodes"] if item["type"] == "Unit")
    assert len(unit["source_text_fingerprint"]) == 64
    assert "routing protocol packets" not in encoded_first
    for forbidden in ("required_units", "reference_answer", "query_id", "qwen"):
        assert forbidden not in encoded_first.casefold()


def test_graph_expansion_is_bounded_to_two_hops() -> None:
    runtime = _runtime()
    with pytest.raises(ValueError, match="one_or_two"):
        runtime.expand(["unit:d1:page:1"], max_hops=3)
    expanded = runtime.expand(["unit:d1:page:1"], max_hops=2)
    assert expanded["unit:d2:page:1"]["hop"] == 1


def test_multi_hop_deduplicates_limits_and_preserves_course() -> None:
    runtime = _runtime()
    seeds = [
        {
            "document_id": "d1", "filename": "d1.pdf", "course": "Networks",
            "citation_unit": "page", "unit_number": 1, "page_number": 1,
            "text": "routing protocol forwarding", "score": 0.9,
        }
    ]
    results, trace = retrieve_multi_hop(
        question="Compare routing protocol convergence and forwarding.",
        course="Networks",
        courses=["Networks"],
        scope="within_course_multi_hop",
        seeds=seeds,
        runtime=runtime,
        top_k=5,
    )
    assert len(results) == 2
    assert {item["document_id"] for item in results} == {"d1", "d2"}
    assert len({(item["document_id"], item["citation_unit"], item["unit_number"]) for item in results}) == 2
    assert trace["hop_count"] <= 2
    assert trace["scope"] == "within_course"


def test_cross_course_requires_explicit_relationship_and_two_courses() -> None:
    prompt = "Compare convolution in Signals and Systems with Deep Learning."
    assert explicit_cross_course_request(prompt)
    assert resolve_explicit_courses(prompt) == ["Signals and Systems", "Deep Learning"]
    intent, courses = validate_retrieval_scope(
        question=prompt,
        intent="explicit_cross_course_multi_hop",
        course=None,
    )
    assert intent == "explicit_cross_course_multi_hop"
    assert len(courses) == 2
    with pytest.raises(ValueError, match="explicit_cross_course_scope"):
        validate_retrieval_scope(
            question="Explain convolution in Deep Learning.",
            intent="explicit_cross_course_multi_hop",
            course="Deep Learning",
        )


def test_specialist_invokes_multi_hop_once_and_finishes() -> None:
    class Tool:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls: list[dict[str, Any]] = []

        async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
            self.calls.append(arguments)
            if self.name == "retrieve_multi_hop_evidence":
                return {
                    "evidence": [{
                        "text": "source", "course": "Networks", "filename": "d1.pdf",
                        "document_id": "d1", "citation_unit": "page",
                        "authoritative_unit_number": 1, "page_number": 1,
                    }],
                    "routing": {
                        "retrieval_mode": "within_course_multi_hop", "hop_count": 1,
                        "seed_candidate_count": 1, "graph_expanded_candidate_count": 1,
                        "scope": "within_course",
                    },
                }
            return {"evidence": [], "routing": {}}

    tools = [Tool("retrieve_course_evidence"), Tool("get_document_details"), Tool("retrieve_multi_hop_evidence")]

    async def router(state: dict[str, Any]) -> dict[str, Any]:
        if state.get("answer_specialist_completed_this_turn"):
            return {"route": "FINISH", "completion_mode": "grounded_answer"}
        if state.get("retrieval_attempted_this_turn"):
            return {"route": "answer_specialist", "completion_mode": "grounded_answer"}
        return {
            "route": "retrieval_specialist", "completion_mode": "grounded_answer",
            "intent": "academic_answer", "course": "Networks", "topic": "routing",
            "retrieval_intent": "within_course_multi_hop",
        }

    async def answer(state: dict[str, Any]) -> dict[str, Any]:
        return {"answer": "Grounded [S1].", "citations": [{"source_id": "S1", "document_id": "d1", "filename": "d1.pdf", "citation_unit": "page", "unit_number": 1}], "answerable": True}

    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        mcp_tool_loader=lambda: tools,
        answer_generator=answer,
        enable_conversation_memory=False,
        enable_evidence_auditor=False,
        enable_knowledge_graph=True,
    )
    result = asyncio.run(
        invoke_coursepilot_agent(
            graph,
            {"question": "Connect routing ideas across Networks lectures.", "course": "Networks"},
        )
    )
    multi = next(tool for tool in tools if tool.name == "retrieve_multi_hop_evidence")
    assert len(multi.calls) == 1
    assert result["execution_trace"].count("retrieval_specialist") == 1
    assert result["execution_trace"].count("answer_specialist") == 1
    event = next(item for item in result["activity"] if item.get("name") == "retrieve_multi_hop_evidence")
    assert set(event) <= {
        "type", "name", "status", "result_count", "retrieval_mode", "hop_count",
        "seed_candidate_count", "expanded_candidate_count", "scope",
    }


def test_rejected_candidate_is_disabled_by_default() -> None:
    class Tool:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls = 0

        async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            return {"evidence": [], "routing": {}}

    tools = [
        Tool("retrieve_course_evidence"), Tool("get_document_details"),
        Tool("retrieve_multi_hop_evidence"),
    ]

    async def router(state: dict[str, Any]) -> dict[str, Any]:
        if state.get("retrieval_attempted_this_turn"):
            return {"route": "FINISH", "completion_mode": "evidence_only"}
        return {
            "route": "retrieval_specialist", "completion_mode": "evidence_only",
            "intent": "academic_answer", "course": "Networks", "topic": "routing",
            "retrieval_intent": "within_course_multi_hop",
        }

    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        mcp_tool_loader=lambda: tools,
        enable_conversation_memory=False,
        enable_evidence_auditor=False,
        enable_knowledge_graph=False,
    )
    result = asyncio.run(
        invoke_coursepilot_agent(
            graph,
            {"question": "Connect routing ideas across Networks lectures.", "course": "Networks"},
        )
    )
    dense = next(tool for tool in tools if tool.name == "retrieve_course_evidence")
    multi = next(tool for tool in tools if tool.name == "retrieve_multi_hop_evidence")
    assert dense.calls == 1
    assert multi.calls == 0
    assert result["retrieval_intent"] == "single_hop"


def test_knowledge_graph_resource_is_summary_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "kg-manifest.json"
    manifest.write_text(
        json.dumps({"graph": {
            "knowledge_graph_version": "kg-v1", "schema_version": GRAPH_SCHEMA_VERSION,
            "node_count": 10, "edge_count": 20, "supported_edge_types": ["adjacent_unit"],
            "corpus_version": "CoursePilot Corpus v2", "build_fingerprint": "a" * 64,
            "private_path": "C:/private", "raw_graph": [1, 2, 3],
        }}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: SimpleNamespace(knowledge_graph_manifest_path=str(manifest)),
    )
    payload = json.loads(asyncio.run(mcp_server.coursepilot_knowledge_graph_resource()))
    assert payload["node_count"] == 10
    assert "raw_graph" not in payload
    assert "private_path" not in payload


def test_mcp_multi_hop_uses_one_dense_seed_search_and_safe_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def dense_search(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        calls.append(kwargs)
        return ([{
            "document_id": "d1", "filename": "d1.pdf", "course": "Networks",
            "citation_unit": "page", "unit_number": 1, "page_number": 1,
            "text": "routing protocol forwarding", "score": 0.9,
        }], {"strategy": "dense", "queried_backends": []})

    monkeypatch.setattr(mcp_server, "retrieve_active_documents", dense_search)
    monkeypatch.setattr(mcp_server, "load_graph_runtime", lambda *_: _runtime())
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: SimpleNamespace(
            knowledge_graph_enabled=True,
            knowledge_graph_path="graph.json",
            knowledge_graph_chunks_root="chunks",
        ),
    )
    result = asyncio.run(
        mcp_server.retrieve_multi_hop_evidence(
            question="Compare routing protocol convergence and forwarding.",
            course="Networks",
            retrieval_intent="within_course_multi_hop",
            top_k=5,
        )
    )
    assert len(calls) == 1
    assert calls[0]["retrieval_strategy"] == "dense"
    assert calls[0]["top_k"] == 5
    assert result["routing"]["hop_count"] <= 2
    assert {item["document_id"] for item in result["evidence"]} == {"d1", "d2"}
    assert all(item["citation_unit"] == "page" for item in result["evidence"])
    assert all(item["authoritative_unit_number"] == 1 for item in result["evidence"])


def test_single_hop_remains_default_and_multi_hop_failure_is_safe() -> None:
    class Tool:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls = 0

        async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            if self.name == "retrieve_multi_hop_evidence":
                raise TimeoutError("private provider details")
            return {"evidence": [], "routing": {}}

    tools = {
        name: Tool(name)
        for name in (
            "retrieve_course_evidence", "get_document_details",
            "retrieve_multi_hop_evidence",
        )
    }
    specialist = make_retrieval_specialist(lambda: list(tools.values()))
    ordinary = asyncio.run(
        specialist({"question": "Explain routing.", "course": "Networks"})
    )
    assert ordinary["status"] == "unsupported"
    assert tools["retrieve_course_evidence"].calls == 1
    assert tools["retrieve_multi_hop_evidence"].calls == 0

    failed = asyncio.run(
        specialist({
            "question": "Connect routing across lectures.", "course": "Networks",
            "retrieval_intent": "within_course_multi_hop",
        })
    )
    assert failed["status"] == "retrieval_error"
    assert failed["errors"] == ["retrieval_specialist_failed"]
    assert failed["activity"][-1] == {
        "type": "tool", "name": "retrieve_multi_hop_evidence", "status": "failed",
    }
    assert "private provider details" not in json.dumps(failed)


def test_multi_hop_activity_is_allowlisted_and_rendered_once() -> None:
    raw = [{
        "type": "tool", "name": "retrieve_multi_hop_evidence",
        "status": "completed", "result_count": 5,
        "retrieval_mode": "within_course_multi_hop", "hop_count": 2,
        "seed_candidate_count": 5, "expanded_candidate_count": 42,
        "scope": "within_course", "raw_evidence": "secret",
        "filesystem_path": "C:/private",
    }]
    api_event = _safe_activity(raw)[0].model_dump(exclude_none=True)
    assert "raw_evidence" not in api_event
    assert "filesystem_path" not in api_event
    displayed = sanitize_activity([api_event])
    assert len(displayed) == 1
    line = format_activity_event(displayed[0])
    assert line is not None
    assert "retrieve_multi_hop_evidence" in line
    assert "2 hop(s)" in line
