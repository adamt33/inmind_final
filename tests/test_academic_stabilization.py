from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.agents.answer_specialist import make_answer_specialist
from app.agents.concept_explainer import resolve_concept_topic_from_question
from app.agents.graph import (
    initialize_turn_node,
    is_retryable_supervisor_error,
    make_supervisor_node,
    route_validator_node,
    safe_supervisor_diagnostic,
)
from app.agents.retrieval_specialist import make_retrieval_specialist
from app.agents.state import state_with_safe_defaults
from app.core.config import Settings
from app.generation import (
    GenerationOutput,
    generate_language_controlled_answer_from_evidence,
)
from scripts.pre_demo_readiness import (
    ServiceNotRunning,
    run_readiness,
)


def _source(score: float = 0.9) -> dict[str, Any]:
    return {
        "score": score,
        "backend_score": score,
        "backend_rank": 1,
        "chunk_id": "safe-chunk",
        "document_id": "private-document-id",
        "course": "Signals and Systems",
        "filename": "C:/private/Lecture16_Z Transform 1.pdf",
        "file_type": "pdf",
        "citation_unit": "page",
        "unit_number": 3,
        "page_number": 3,
        "text": "The z-transform is X(z) = sum x[n] z^-n.",
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
        "matched_content_types": ["native_text"],
        "retrieval_sources": ["dense"],
    }


def _routing() -> dict[str, Any]:
    return {
        "strategy": "dense_single_corpus",
        "final_embedding_model": "nomic-embed-text:latest",
        "queried_backends": [
            {
                "collection_name": "coursepilot_corpus_v2_nomic",
                "embedding_model": "nomic-embed-text:latest",
            }
        ],
    }


def test_strong_evidence_provider_abstention_gets_one_bounded_reassessment(
    monkeypatch: Any,
) -> None:
    outputs = [
        GenerationOutput(answerable=False, answer="", used_source_ids=[]),
        GenerationOutput(
            answerable=True,
            answer="The z-transform represents a discrete sequence in z.",
            used_source_ids=["S1"],
        ),
    ]
    calls: list[dict[str, Any]] = []

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(parsed=outputs.pop(0))

    monkeypatch.setattr(
        "app.academic_generation_provider.genai.Client",
        lambda **_: SimpleNamespace(models=FakeModels()),
    )
    result = generate_language_controlled_answer_from_evidence(
        question="Explain the Z-transform.",
        retrieved=[_source()],
        routing=_routing(),
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    assert len(calls) == 2
    assert "every rule it applies is explicitly present" in calls[1]["contents"]
    assert result["answerable"] is True
    assert len(result["citations"]) == 1
    assert result["_generation_diagnostics"] == {
        "retrieved_unit_count": 1,
        "generator_received_evidence": True,
        "generation_outcome": "answered",
        "support_reassessment_attempted": True,
        "support_reassessment_succeeded": True,
        "support_reassessment_error_category": None,
        "retry_count": 1,
        "fallback_used": False,
        "provider_name": "gemini",
        "model_name": "gemini-3.5-flash-lite",
        "provider_primary_failure_category": None,
    }


def test_lower_scored_authoritative_evidence_gets_one_bounded_reassessment(
    monkeypatch: Any,
) -> None:
    outputs = [
        GenerationOutput(answerable=False, answer="", used_source_ids=[]),
        GenerationOutput(answerable=False, answer="", used_source_ids=[]),
    ]
    calls = 0

    class FakeModels:
        @staticmethod
        def generate_content(**_: Any) -> Any:
            nonlocal calls
            calls += 1
            return SimpleNamespace(parsed=outputs.pop(0))

    monkeypatch.setattr(
        "app.academic_generation_provider.genai.Client",
        lambda **_: SimpleNamespace(models=FakeModels()),
    )
    result = generate_language_controlled_answer_from_evidence(
        question="Unsupported request.",
        retrieved=[_source(score=0.79)],
        routing=_routing(),
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    assert calls == 2
    assert result["answerable"] is False
    assert result["_generation_diagnostics"]["retry_count"] == 1


def test_malformed_evidence_cannot_trigger_reassessment(monkeypatch: Any) -> None:
    calls = 0

    class FakeModels:
        @staticmethod
        def generate_content(**_: Any) -> Any:
            nonlocal calls
            calls += 1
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
    malformed = _source(score=0.99)
    malformed["document_id"] = ""
    result = generate_language_controlled_answer_from_evidence(
        question="Unsupported request.",
        retrieved=[malformed],
        routing=_routing(),
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    assert calls == 1
    assert result["answerable"] is False
    assert result["_generation_diagnostics"]["retry_count"] == 0


def test_reassessment_failure_preserves_safe_abstention(monkeypatch: Any) -> None:
    calls = 0

    class FakeModels:
        @staticmethod
        def generate_content(**_: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("provider payload must remain private")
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
    result = generate_language_controlled_answer_from_evidence(
        question="Explain the Z-transform.",
        retrieved=[_source()],
        routing=_routing(),
        settings=Settings(
            gemini_api_key="test-key",
            academic_generation_provider="gemini",
        ),
    )

    assert calls == 2
    assert result["answerable"] is False
    diagnostics = result["_generation_diagnostics"]
    assert diagnostics["fallback_used"] is False
    assert diagnostics["support_reassessment_error_category"] == (
        "AcademicProviderError"
    )
    assert "provider payload" not in json.dumps(diagnostics)


def test_answer_specialist_records_only_safe_diagnostic_metadata() -> None:
    async def generator(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "answer": "Grounded.",
            "answerable": True,
            "citations": [],
            "_generation_diagnostics": {
                "retry_count": 1,
                "fallback_used": False,
            },
        }

    specialist = make_answer_specialist(generator)
    state = state_with_safe_defaults(
        {
            "question": "Explain the Z-transform.",
            "course": "Signals and Systems",
            "interpreted_topic": "Z-transform",
            "completion_mode": "grounded_answer",
            "evidence": [
                {
                    **_source(),
                    "retrieval_score": 0.9,
                    "authoritative_unit_number": 3,
                }
            ],
        }
    )
    result = asyncio.run(specialist(state))
    serialized = json.dumps(result["academic_diagnostics"])

    assert "Lecture16_Z Transform 1.pdf" in serialized
    assert "C:/private" not in serialized
    assert "private-document-id" not in serialized
    assert "X(z)" not in serialized
    assert result["academic_diagnostics"][-1]["retry_count"] == 1


def test_concept_topic_fallback_handles_explicit_course_material_wording() -> None:
    assert (
        resolve_concept_topic_from_question(
            "Explain the Z-transform using Signals and Systems course materials."
        )
        == "Z-transform"
    )


def test_clear_concept_request_recovers_missing_supervisor_topic() -> None:
    async def router(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": "concept_explainer_specialist",
            "completion_mode": "concept_explanation",
            "intent": "concept_explanation",
            "course": None,
            "topic": None,
            "needs_clarification": True,
        }

    node = make_supervisor_node(router)
    state = state_with_safe_defaults(
        {
            "question": (
                "Explain the Z-transform using Signals and Systems course "
                "materials."
            )
        }
    )
    result = asyncio.run(node(state))

    assert result["interpreted_course"] == "Signals and Systems"
    assert result["interpreted_topic"] == "Z-transform"
    assert result["needs_clarification"] is False
    assert result["route"] == "concept_explainer_specialist"


def test_explicit_concept_contract_overrides_inconsistent_clarify_route() -> None:
    async def router(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": "FINISH",
            "completion_mode": "concept_explanation",
            "intent": "clarify",
            "course": "Signals and Systems",
            "topic": "Z-transform",
            "needs_clarification": True,
        }

    node = make_supervisor_node(router)
    state = state_with_safe_defaults(
        {
            "question": (
                "Explain the Z-transform using the Signals and Systems "
                "material."
            )
        }
    )
    result = asyncio.run(node(state))

    assert result["academic_intent"] == "concept_explanation"
    assert result["completion_mode"] == "concept_explanation"
    assert result["route"] == "concept_explainer_specialist"
    assert result["needs_clarification"] is False


def test_validated_concept_semantic_contract_cannot_finish_or_clarify() -> None:
    async def router(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": "FINISH",
            "completion_mode": "concept_explanation",
            "intent": "concept_explanation",
            "course": "Database Systems",
            "topic": "functional dependencies",
            "needs_clarification": True,
        }

    result = asyncio.run(
        make_supervisor_node(router)(
            state_with_safe_defaults(
                {
                    "question": (
                        "I would like a guided conceptual treatment of "
                        "functional dependencies."
                    )
                }
            )
        )
    )

    assert result["academic_intent"] == "concept_explanation"
    assert result["interpreted_course"] == "Database Systems"
    assert result["interpreted_topic"] == "functional dependencies"
    assert result["route"] == "concept_explainer_specialist"
    assert result["completion_mode"] == "concept_explanation"
    assert result["needs_clarification"] is False


def test_route_validator_enforces_complete_concept_contract() -> None:
    result = route_validator_node(
        state_with_safe_defaults(
            {
                "route": "FINISH",
                "completion_mode": "concept_explanation",
                "academic_intent": "concept_explanation",
                "interpreted_course": "Networks",
                "interpreted_topic": "congestion control",
                "needs_clarification": True,
            }
        )
    )

    assert result["route"] == "concept_explainer_specialist"
    assert result["completion_mode"] == "concept_explanation"
    assert result["needs_clarification"] is False


def test_nonconcept_supervisor_contracts_remain_distinct() -> None:
    cases = (
        (
            {
                "route": "retrieval_specialist",
                "completion_mode": "grounded_answer",
                "intent": "academic_answer",
                "course": "Deep Learning",
                "topic": "max pooling",
                "needs_clarification": False,
            },
            "retrieval_specialist",
        ),
        (
            {
                "route": "exercise_generator_specialist",
                "completion_mode": "exercise_generation",
                "intent": "exercise_generation",
                "course": "Data Structures",
                "topic": "linked lists",
                "exercise_count": 3,
                "needs_clarification": False,
            },
            "exercise_generator_specialist",
        ),
        (
            {
                "route": "session_planner_specialist",
                "completion_mode": "session_plan",
                "intent": "session_planning",
                "course": "Signals and Systems",
                "topic": "Fourier series",
                "duration_minutes": 45,
                "needs_clarification": False,
            },
            "session_planner_specialist",
        ),
    )

    for decision, expected_route in cases:
        async def router(
            _: dict[str, Any],
            selected: dict[str, Any] = decision,
        ) -> dict[str, Any]:
            return selected

        result = asyncio.run(
            make_supervisor_node(router)(
                state_with_safe_defaults({"question": "A bounded request"})
            )
        )
        assert result["route"] == expected_route


def test_genuinely_ambiguous_supervisor_contract_still_clarifies() -> None:
    async def router(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": "FINISH",
            "completion_mode": "grounded_answer",
            "intent": "clarify",
            "course": None,
            "topic": None,
            "needs_clarification": True,
        }

    result = asyncio.run(
        make_supervisor_node(router)(
            state_with_safe_defaults({"question": "Help me with this."})
        )
    )

    assert result["route"] == "FINISH"
    assert result["academic_intent"] == "clarify"
    assert result["needs_clarification"] is True


def test_explicit_visual_mode_remains_authoritative_over_explain_wording() -> None:
    async def router(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": "concept_explainer_specialist",
            "completion_mode": "concept_explanation",
            "intent": "concept_explanation",
            "course": "Signals and Systems",
            "topic": "plotted signal",
            "needs_clarification": False,
        }

    node = make_supervisor_node(router)
    state = state_with_safe_defaults(
        {
            "question": (
                "Examine the plotted signal in the Signals and Systems "
                "lecture and explain its behavior."
            ),
            "evidence_mode": "hybrid",
            "evidence_mode_reason": "explicit_visual_request",
        }
    )
    result = asyncio.run(node(state))

    assert result["academic_intent"] == "academic_answer"
    assert result["completion_mode"] == "grounded_answer"
    assert result["route"] == "retrieval_specialist"
    assert result["needs_clarification"] is False


def test_new_turn_resets_academic_diagnostics() -> None:
    state = state_with_safe_defaults(
        {
            "turn_reset_required": True,
            "question": "New question",
            "academic_diagnostics": [{"generation_outcome": "old"}],
        }
    )
    result = initialize_turn_node(state)
    assert result["academic_diagnostics"] == []


def test_new_turn_and_independent_thread_do_not_reuse_concept_routing_state() -> None:
    prior_thread = state_with_safe_defaults(
        {
            "turn_reset_required": True,
            "turn_input_fields": ["question"],
            "question": "What is its definition?",
            "interpreted_course": "Signals and Systems",
            "interpreted_topic": "Laplace transform",
            "academic_intent": "concept_explanation",
            "completion_mode": "concept_explanation",
            "needs_clarification": False,
        }
    )
    independent_thread = state_with_safe_defaults(
        {
            "turn_reset_required": True,
            "turn_input_fields": ["question"],
            "question": "Help me with this.",
        }
    )

    reset_prior = initialize_turn_node(prior_thread)
    reset_independent = initialize_turn_node(independent_thread)

    for result in (reset_prior, reset_independent):
        assert result["interpreted_course"] is None
        assert result["interpreted_topic"] is None
        assert result["academic_intent"] is None
        assert result["needs_clarification"] is False


def test_remote_protocol_failure_uses_existing_bounded_transport_retry() -> None:
    RemoteProtocolError = type("RemoteProtocolError", (Exception,), {})
    error = RemoteProtocolError("private provider transport details")

    assert is_retryable_supervisor_error(error) is True
    assert safe_supervisor_diagnostic(error) == {
        "supervisor_error_type": "RemoteProtocolError",
        "supervisor_error_code": "connection_error",
        "supervisor_error_message": "Gemini supervisor connection failed.",
    }


def test_retrieval_failure_diagnostic_keeps_only_exception_categories() -> None:
    class FakeTool:
        def __init__(self, name: str) -> None:
            self.name = name

        async def ainvoke(self, _: dict[str, Any]) -> Any:
            if self.name == "retrieve_course_evidence":
                raise ExceptionGroup(
                    "private transport details",
                    [RuntimeError("private path"), TimeoutError("secret")],
                )
            return {"status": "not_found", "document": None}

    specialist = make_retrieval_specialist(
        lambda: [
            FakeTool("retrieve_course_evidence"),
            FakeTool("get_document_details"),
        ]
    )
    state = state_with_safe_defaults(
        {
            "question": "Explain the Z-transform.",
            "course": "Signals and Systems",
            "interpreted_topic": "Z-transform",
            "completion_mode": "grounded_answer",
        }
    )
    result = asyncio.run(specialist(state))
    serialized = json.dumps(result["academic_diagnostics"])

    assert result["status"] == "retrieval_error"
    assert "RuntimeError" in serialized
    assert "TimeoutError" in serialized
    assert "private path" not in serialized
    assert "secret" not in serialized


def _settings_for_readiness(tmp_path: Path) -> Settings:
    qdrant = tmp_path / "qdrant"
    qdrant.mkdir()
    (qdrant / "meta.json").write_text(
        json.dumps(
            {
                "collections": {
                    "candidate": {
                        "vectors": {"size": 768, "distance": "Cosine"}
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return Settings(
        qdrant_path=str(qdrant),
        qdrant_collection="candidate",
        tutor_connect_base_url="http://127.0.0.1:8010",
    )


def test_readiness_command_reports_all_dependencies_ready(tmp_path: Path) -> None:
    settings = _settings_for_readiness(tmp_path)

    def json_fetcher(url: str, _: float) -> dict[str, Any]:
        if url.endswith("/.well-known/agent-card.json"):
            return {
                "name": "TutorConnect",
                "skills": [{"id": "find_tutoring_options"}],
            }
        if url.endswith(":8010/health"):
            return {"status": "healthy", "service": "TutorConnect"}
        return {"status": "ok"}

    result = run_readiness(
        settings=settings,
        fastapi_url="http://127.0.0.1:8000",
        streamlit_url="http://127.0.0.1:8501",
        timeout_seconds=1.0,
        root=tmp_path,
        json_fetcher=json_fetcher,
        text_fetcher=lambda *_: "ok",
        mongo_probe=lambda *_: {
            "checkpointer_collections_present": True
        },
        mcp_probe=lambda: {
            "required_tools_present": True,
            "catalog_resource_present": True,
        },
    )

    assert result["status"] == "ready"
    assert len(result["checks"]) == 7
    assert {item["status"] for item in result["checks"]} == {"ready"}
    assert result["side_effects"] == "none"


def test_readiness_distinguishes_not_running_from_contract_defect(
    tmp_path: Path,
) -> None:
    settings = _settings_for_readiness(tmp_path)

    def json_fetcher(url: str, _: float) -> dict[str, Any]:
        if url.endswith(":8000/health"):
            raise ServiceNotRunning("service is not running")
        if url.endswith("/.well-known/agent-card.json"):
            return {"name": "Wrong", "skills": []}
        return {"status": "healthy", "service": "TutorConnect"}

    result = run_readiness(
        settings=settings,
        fastapi_url="http://127.0.0.1:8000",
        streamlit_url="http://127.0.0.1:8501",
        timeout_seconds=1.0,
        root=tmp_path,
        json_fetcher=json_fetcher,
        text_fetcher=lambda *_: "ok",
        mongo_probe=lambda *_: {
            "checkpointer_collections_present": True
        },
        mcp_probe=lambda: {
            "required_tools_present": True,
            "catalog_resource_present": True,
        },
    )
    statuses = {item["name"]: item["status"] for item in result["checks"]}
    assert statuses["fastapi"] == "not_running"
    assert statuses["tutor_connect_agent_card"] == "defect"
    fastapi_check = next(
        item for item in result["checks"] if item["name"] == "fastapi"
    )
    assert "startup_command" not in fastapi_check
    assert result["status"] == "not_ready"


def test_tutor_connect_not_running_reports_exact_startup_command(
    tmp_path: Path,
) -> None:
    settings = _settings_for_readiness(tmp_path)

    def json_fetcher(url: str, _: float) -> dict[str, Any]:
        if ":8010/" in url:
            raise ServiceNotRunning("service is not running")
        return {"status": "ok"}

    result = run_readiness(
        settings=settings,
        fastapi_url="http://127.0.0.1:8000",
        streamlit_url="http://127.0.0.1:8501",
        timeout_seconds=1.0,
        root=tmp_path,
        json_fetcher=json_fetcher,
        text_fetcher=lambda *_: "ok",
        mongo_probe=lambda *_: {
            "checkpointer_collections_present": True
        },
        mcp_probe=lambda: {
            "required_tools_present": True,
            "catalog_resource_present": True,
        },
    )
    tutor_checks = [
        item
        for item in result["checks"]
        if item["name"].startswith("tutor_connect")
    ]
    assert {item["status"] for item in tutor_checks} == {"not_running"}
    assert {
        item["startup_command"] for item in tutor_checks
    } == {
        ".\\.venv\\Scripts\\python.exe -m uvicorn "
        "services.tutor_connect.app.main:app --host 127.0.0.1 --port 8010"
    }
