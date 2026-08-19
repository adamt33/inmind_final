"""Deterministic production tests for explicit visual academic requests."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import fitz
import pytest
from fastapi.testclient import TestClient

import app.agents.multimodal_answer_specialist as multimodal_module
import app.agents.graph as graph_module
import app.agents.evidence_mode as evidence_mode_module
from app.agents.evidence_mode import (
    explicit_visual_request,
    select_evidence_mode,
    visual_retry_request,
)
from app.agents.graph import (
    GeminiSupervisorRouter,
    _after_record_assistant,
    build_coursepilot_agent_graph,
    initialize_turn_node,
    invoke_coursepilot_agent,
)
from app.agents.multimodal_answer_specialist import (
    FEATURE_DISABLED_ANSWER,
    CorpusVisualEvidencePreparer,
    PreparedVisualEvidence,
    RenderedEvidenceUnit,
    make_multimodal_answer_specialist,
)
from app.chat_api import create_chat_app
from app.core.config import Settings
from app.streamlit_client import format_activity_event, parse_chat_response


def run(value: Any) -> Any:
    return asyncio.run(value)


def _evidence(
    index: int,
    *,
    document_id: str | None = None,
    filename: str | None = None,
    file_type: str = "pdf",
    citation_unit: str = "page",
    page_number: int | None = None,
) -> dict[str, Any]:
    page = page_number or index
    return {
        "text": f"Grounded visual evidence {index}",
        "document_id": document_id or f"doc-{index}",
        "course": "Deep Learning",
        "filename": filename or f"lecture-{index}.{file_type}",
        "file_type": file_type,
        "citation_unit": citation_unit,
        "authoritative_unit_number": index,
        "unit_number": index,
        "page_number": page,
        "chunk_id": f"chunk-{index}",
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
        "retrieval_score": 0.9,
        "backend_rank": index,
        "backend_score": 0.9,
        "retrieval_sources": ["dense"],
    }


def _citation(item: dict[str, Any], rank: int = 1) -> dict[str, Any]:
    return {
        "source_id": f"S{rank}",
        "document_id": item["document_id"],
        "filename": item["filename"],
        "citation_unit": item["citation_unit"],
        "unit_number": item["authoritative_unit_number"],
        "page_number": item["page_number"],
        "chunk_id": item["chunk_id"],
        "collection_name": item["collection_name"],
        "embedding_model": item["embedding_model"],
    }


@dataclass
class FakeTool:
    name: str
    result: dict[str, Any]
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(arguments))
        return self.result


@dataclass
class AcademicRouter:
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(state))
        if state.get("answer"):
            return {"route": "FINISH", "completion_mode": "grounded_answer"}
        route = "answer_specialist" if state.get("evidence") else "retrieval_specialist"
        return {
            "route": route,
            "completion_mode": "grounded_answer",
            "intent": "academic_answer",
            "course": "Deep Learning",
            "topic": "pooling diagram",
            "artifact_reference": "none",
            "needs_clarification": False,
        }


def _tools(items: list[dict[str, Any]]) -> tuple[FakeTool, FakeTool]:
    return (
        FakeTool(
            "retrieve_course_evidence",
            {
                "evidence": items,
                "routing": {
                    "strategy": "dense",
                    "final_embedding_model": "nomic-embed-text:latest",
                    "queried_backends": [],
                },
            },
        ),
        FakeTool(
            "get_document_details",
            {"status": "not_found", "document": None},
        ),
    )


def test_visual_intent_is_general_explicit_and_defaults_to_text() -> None:
    assert explicit_visual_request("Inspect the diagram and explain it.")
    assert explicit_visual_request("Use visual evidence from the lecture pages.")
    assert explicit_visual_request("Look at the circuit figure, not only text.")
    assert visual_retry_request("Retry this using visual evidence.")
    assert select_evidence_mode("What does pooling do?") == (
        "text",
        "default_text",
    )
    assert not explicit_visual_request("Explain the page replacement algorithm.")
    source = inspect.getsource(__import__("app.agents.evidence_mode", fromlist=["*"]))
    assert "evaluation." not in source
    assert "expected_evidence" not in source
    detector_terms = (
        evidence_mode_module._VISUAL_NOUNS
        | evidence_mode_module._VISUAL_ACTIONS
        | evidence_mode_module._RETRY_TERMS
    )
    assert not detector_terms & {
        "pooling",
        "transformer",
        "z-transform",
        "electronics",
        "signals",
    }
    specialist_source = inspect.getsource(multimodal_module)
    for forbidden in (
        "evaluation.",
        "TutorConnect",
        "Calendar",
        "Gmail",
        "expected_evidence",
        "reference_answer",
    ):
        assert forbidden not in specialist_source


@pytest.mark.parametrize(
    "question",
    [
        "Examine the plotted signal and explain its behavior.",
        "Interpret the waveform shown in the lecture.",
        "Analyze the circuit diagram on the retrieved slide.",
        "Compare the two curves in the graph.",
        "Read the values from the table visually.",
    ],
)
def test_general_visual_action_and_object_select_hybrid(question: str) -> None:
    assert select_evidence_mode(question) == (
        "hybrid",
        "explicit_visual_request",
    )


@pytest.mark.parametrize(
    "question",
    [
        "Examine the definition of normalization.",
        "Explain graph traversal.",
        "What is a circuit?",
        "Compare TCP and UDP using the lecture text.",
        "Derive x[n] = alpha^n u[n] and its Z-transform.",
    ],
)
def test_visual_detector_requires_both_action_and_visual_object(question: str) -> None:
    assert select_evidence_mode(question) == ("text", "default_text")


def test_production_visual_detector_does_not_import_automatic_router() -> None:
    source = inspect.getsource(evidence_mode_module)
    assert "evidence_mode_router_v1" not in source
    assert "evidence_mode_router_v2" not in source
    assert "evidence_mode_router_v3" not in source


def test_visual_retry_reuses_validated_prior_course_and_topic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        text="",
        parsed={
            "route": "retrieval_specialist",
            "completion_mode": "grounded_answer",
            "scheduling_intent": None,
            "intent": "academic_answer",
            "course": None,
            "topic": None,
            "exercise_count": None,
            "difficulty": None,
            "duration_minutes": None,
            "artifact_reference": "none",
            "needs_clarification": True,
        },
    )

    class FakeModels:
        @staticmethod
        def generate_content(**_: Any) -> Any:
            return response

    monkeypatch.setattr(
        graph_module.genai,
        "Client",
        lambda **_: SimpleNamespace(models=FakeModels()),
    )
    monkeypatch.setattr(
        graph_module,
        "get_settings",
        lambda: SimpleNamespace(
            get_gemini_api_key=lambda: "fake-key",
            generation_model="gemini-3.5-flash-lite",
        ),
    )
    decision = run(
        GeminiSupervisorRouter()(
            {
                "question": "Retry this question using visual evidence.",
                "evidence_mode": "hybrid",
                "last_academic_course": "Signals and Systems",
                "last_academic_topic": "Z-transform time shift",
                "supervisor_iterations": 0,
            }
        )
    )
    assert decision["course"] == "Signals and Systems"
    assert decision["topic"] == "Z-transform time shift"
    assert decision["needs_clarification"] is False


def test_explicit_visual_request_runs_retrieval_then_multimodal_specialist() -> None:
    item = _evidence(1)
    retrieve, details = _tools([item])
    prepared_calls: list[dict[str, Any]] = []
    generated_calls: list[PreparedVisualEvidence] = []

    def prepare(state: dict[str, Any]) -> PreparedVisualEvidence:
        prepared_calls.append(dict(state))
        return PreparedVisualEvidence(
            (RenderedEvidenceUnit(b"fake-png", "S1", "page", 1),)
        )

    async def generate(
        state: dict[str, Any], prepared: PreparedVisualEvidence
    ) -> dict[str, Any]:
        generated_calls.append(prepared)
        return {
            "answer": "The retrieved diagram shows grounded pooling behavior [S1].",
            "citations": [_citation(state["evidence"][0])],
            "answerable": True,
        }

    graph = build_coursepilot_agent_graph(
        supervisor_router=AcademicRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        visual_evidence_preparer=prepare,
        multimodal_answer_generator=generate,
        enable_multimodal_academic=True,
        enable_evidence_auditor=False,
        enable_conversation_memory=False,
    )
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Examine the plotted signal and explain its behavior.",
                "course": "Deep Learning",
            },
        )
    )

    assert retrieve.calls and retrieve.calls[0]["top_k"] == 5
    assert len(prepared_calls) == len(generated_calls) == 1
    assert result["evidence_mode"] == "hybrid"
    assert result["visual_units_used"] == 1
    assert "multimodal_answer_specialist" in result["execution_trace"]
    assert "answer_specialist" not in result["execution_trace"]
    assert result["citations"] == [_citation(item)]
    assert any(
        event.get("type") == "multimodal"
        and event.get("result_count") == 1
        for event in result["activity"]
    )


def test_ordinary_question_remains_text_only_and_resets_each_turn() -> None:
    item = _evidence(1)
    retrieve, details = _tools([item])
    visual_calls: list[dict[str, Any]] = []

    async def text_answer(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "answer": "Pooling is grounded in the current evidence [S1].",
            "citations": [_citation(state["evidence"][0])],
            "answerable": True,
        }

    graph = build_coursepilot_agent_graph(
        supervisor_router=AcademicRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        answer_generator=text_answer,
        visual_evidence_preparer=lambda state: visual_calls.append(dict(state)),
        enable_evidence_auditor=False,
        enable_conversation_memory=False,
    )
    result = run(
        invoke_coursepilot_agent(
            graph,
            {"question": "What does pooling do?", "course": "Deep Learning"},
        )
    )

    assert result["evidence_mode"] == "text"
    assert result["visual_units_used"] == 0
    assert "answer_specialist" in result["execution_trace"]
    assert not visual_calls
    reset = initialize_turn_node(
        {
            "question": "What is max pooling?",
            "evidence_mode": "hybrid",
            "turn_reset_required": True,
            "turn_input_fields": ["question"],
        }
    )
    assert reset["evidence_mode"] == "text"


def _write_pdf(path: Path, pages: int = 1) -> None:
    document = fitz.open()
    for index in range(1, pages + 1):
        page = document.new_page()
        page.insert_text((72, 72), f"Page {index}")
    document.save(path)
    document.close()


def _manifest_entry(
    path: Path,
    *,
    document_id: str,
    normalization_status: str = "native_original",
    original_extension: str = ".pdf",
    verified: bool | None = None,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "canonical_ingestion_path": path.as_posix(),
        "canonical_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "normalization_status": normalization_status,
        "original_extension": original_extension,
        "slide_page_equivalence_verified": verified,
    }


def _preparer(
    tmp_path: Path, entries: list[dict[str, Any]]
) -> CorpusVisualEvidencePreparer:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": entries}), encoding="utf-8")
    settings = Settings(
        _env_file=None,
        multimodal_asset_root=str(tmp_path),
        multimodal_manifest_path=str(manifest),
        multimodal_runtime_cache_dir=str(tmp_path / "cache"),
    )
    return CorpusVisualEvidencePreparer(settings)


def test_pdf_and_normalized_ppt_provenance_are_exact(tmp_path: Path) -> None:
    native = tmp_path / "native.pdf"
    normalized = tmp_path / "normalized.pdf"
    _write_pdf(native, 1)
    _write_pdf(normalized, 2)
    entries = [
        _manifest_entry(native, document_id="native"),
        _manifest_entry(
            normalized,
            document_id="normalized",
            normalization_status="normalized_legacy_ppt_to_pdf",
            original_extension=".ppt",
            verified=True,
        ),
    ]
    prepared = _preparer(tmp_path, entries)(
        {
            "evidence": [
                _evidence(1, document_id="native", filename="native.pdf"),
                _evidence(
                    2,
                    document_id="normalized",
                    filename="legacy.ppt",
                    citation_unit="slide",
                    page_number=2,
                ),
            ]
        }
    )

    assert [(unit.citation_unit, unit.unit_number) for unit in prepared.units] == [
        ("page", 1),
        ("slide", 2),
    ]
    assert all(unit.image_bytes.startswith(b"\x89PNG") for unit in prepared.units)


def test_native_pptx_uses_exact_slide_and_only_top_five(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = []
    entries = []
    evidence = []
    calls: list[tuple[str, int]] = []
    for index in range(1, 7):
        path = tmp_path / f"deck-{index}.pptx"
        path.write_bytes(f"deck-{index}".encode())
        paths.append(path)
        entries.append(
            _manifest_entry(
                path,
                document_id=f"pptx-{index}",
                original_extension=".pptx",
            )
        )
        evidence.append(
            _evidence(
                index,
                document_id=f"pptx-{index}",
                filename=path.name,
                file_type="pptx",
                citation_unit="slide",
                page_number=index,
            )
        )

    def fake_render(path: Path, slide: int, **_: Any) -> bytes:
        calls.append((path.name, slide))
        return b"fake-png"

    monkeypatch.setattr(multimodal_module, "_render_pptx_slide", fake_render)
    prepared = _preparer(tmp_path, entries)({"evidence": evidence})

    assert len(prepared.units) == 5
    assert calls == [(f"deck-{index}.pptx", index) for index in range(1, 6)]
    assert all(unit.citation_unit == "slide" for unit in prepared.units)


def test_invalid_or_missing_visual_evidence_fails_truthfully(tmp_path: Path) -> None:
    source = tmp_path / "normalized.pdf"
    _write_pdf(source, 1)
    entry = _manifest_entry(
        source,
        document_id="normalized",
        normalization_status="normalized_legacy_ppt_to_pdf",
        original_extension=".ppt",
        verified=True,
    )
    bad = _evidence(
        1,
        document_id="normalized",
        filename="legacy.ppt",
        citation_unit="slide",
        page_number=2,
    )
    prepared = _preparer(tmp_path, [entry])({"evidence": [bad]})
    assert prepared.units == ()
    assert prepared.failed_unit_count == 1


def test_disabled_specialist_is_truthful_and_never_calls_dependencies() -> None:
    calls: list[str] = []
    specialist = make_multimodal_answer_specialist(
        preparer=lambda _: calls.append("prepare"),
        generator=lambda *_: calls.append("generate"),
        enabled=False,
    )
    result = run(specialist({"evidence_mode": "hybrid"}))
    assert result["answer"] == FEATURE_DISABLED_ANSWER
    assert result["visual_units_used"] == 0
    assert calls == []


def test_specialist_never_checkpoints_image_bytes_or_provider_payloads() -> None:
    async def generate(*_: Any) -> dict[str, Any]:
        return {"answer": "Grounded [S1].", "citations": [], "answerable": True}

    specialist = make_multimodal_answer_specialist(
        preparer=lambda _: PreparedVisualEvidence(
            (RenderedEvidenceUnit(b"private-image", "S1", "page", 1),)
        ),
        generator=generate,
        enabled=True,
    )
    result = run(specialist({"activity": [], "execution_trace": []}))
    serialized = repr(result)
    assert "private-image" not in serialized
    assert "image_bytes" not in serialized
    assert set(result) <= {
        "answer",
        "citations",
        "visual_units_used",
        "status",
        "execution_trace",
        "activity",
        "errors",
        "multimodal_answer_completed_this_turn",
    }


def test_chat_override_is_strict_safe_and_streamlit_renders_count_once() -> None:
    class CapturingGraph:
        checkpointer = None

        def __init__(self) -> None:
            self.states: list[dict[str, Any]] = []

        async def ainvoke(self, state: dict[str, Any], *, config: Any = None):
            del config
            self.states.append(state)
            return {
                "answer": "A visual answer.",
                "citations": [],
                "status": "answered",
                "evidence_mode": "hybrid",
                "visual_units_used": 3,
                "activity": [
                    {
                        "type": "multimodal",
                        "name": "visual_evidence",
                        "status": "completed",
                        "result_count": 3,
                        "path": "C:/private/source.pdf",
                        "image_bytes": "base64-secret",
                    }
                ],
            }

    graph = CapturingGraph()
    app = create_chat_app(graph=graph)
    with TestClient(app) as client:
        good = client.post(
            "/chat",
            json={"message": "Inspect the plot.", "evidence_mode": "hybrid"},
        )
        bad = client.post(
            "/chat",
            json={"message": "Inspect the plot.", "evidence_mode": "visual"},
        )
    assert good.status_code == 200
    assert bad.status_code == 422
    assert graph.states[0]["evidence_mode_override"] == "hybrid"
    payload = good.json()
    assert payload["evidence_mode"] == "hybrid"
    assert payload["visual_units_used"] == 3
    assert "private" not in good.text
    assert "base64" not in good.text
    parsed = parse_chat_response(payload)
    lines = [format_activity_event(event) for event in parsed["activity"]]
    assert lines == ["✓ Multimodal evidence — inspected 3 retrieved units"]


def test_booking_interrupt_reestablishes_after_visual_detour() -> None:
    assert _after_record_assistant({"booking_approval_required": True}) == (
        "booking_approval"
    )
    assert _after_record_assistant({"booking_approval_required": False}) == "END"


def test_thread_turn_modes_are_isolated() -> None:
    visual = initialize_turn_node(
        {
            "question": "Inspect the circuit diagram.",
            "turn_reset_required": True,
            "turn_input_fields": ["question"],
        }
    )
    ordinary = initialize_turn_node(
        {
            "question": "Explain Ohm's law.",
            "turn_reset_required": True,
            "turn_input_fields": ["question"],
        }
    )
    assert visual["evidence_mode"] == "hybrid"
    assert ordinary["evidence_mode"] == "text"
