"""Focused deterministic tests for the grounded Concept Explainer."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.agents.concept_explainer import (
    ConceptPedagogyValidationError,
    ConceptExplanation,
    ConceptExplanationGenerationRequest,
    ConceptExplanationWire,
    SimplerConceptExample,
    format_concept_explanation_markdown,
    format_one_sentence_summary,
    format_simpler_example_markdown,
    is_concept_explanation_request,
    make_concept_explainer_specialist,
    resolve_concept_response_mode,
    resolve_concept_request,
    _concept_repair_feedback,
    _safe_failure_details,
    _validated_explanation,
)
from app.agents.graph import (
    GeminiSupervisorRouter,
    build_coursepilot_agent_graph,
    invoke_coursepilot_agent,
)
from app.agents.session_planner import CANONICAL_COURSES
from app.chat_api import create_chat_app
from app.scheduling import (
    InMemoryBookingRepository,
    TutoringSlot,
    new_booking_workflow,
)
from app.streamlit_client import parse_chat_response
from app.tts import prepare_spoken_answer


def run(value: Any) -> Any:
    return asyncio.run(value)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "A full explanation requires grounded intuition",
            ("pedagogy_missing_intuition", "intuition"),
        ),
        (
            "A full explanation requires one grounded quick check",
            ("pedagogy_missing_quick_check", "quick_check"),
        ),
        (
            "A central equation requires a grounded equation walkthrough",
            ("pedagogy_missing_equation_walkthrough", "equation_walkthrough"),
        ),
        (
            "Explanation takeaway repeats the formal definition",
            ("pedagogy_repeated_takeaway", "summary.text"),
        ),
    ],
)
def test_pedagogy_failures_have_safe_specific_diagnostics(
    message: str,
    expected: tuple[str, str],
) -> None:
    assert _safe_failure_details(
        ConceptPedagogyValidationError(message),
        stage="structured_repair_validation",
    ) == expected


def test_missing_equation_walkthrough_receives_field_specific_repair() -> None:
    feedback = _concept_repair_feedback(
        ConceptPedagogyValidationError(
            "A central equation requires a grounded equation walkthrough"
        )
    )

    assert "contains a central equation" in feedback
    assert "non-null equation_walkthrough" in feedback


class ConceptRouter:
    async def __call__(self, state: dict[str, Any]) -> dict[str, str]:
        if state.get("completion_mode") == "concept_explanation" and state.get("answer"):
            return {"route": "FINISH", "completion_mode": "concept_explanation"}
        return {
            "route": "concept_explainer_specialist",
            "completion_mode": "concept_explanation",
        }


def catalog() -> dict[str, Any]:
    return {"courses": list(CANONICAL_COURSES), "documents": []}


def evidence(course: str = "Signals and Systems") -> dict[str, Any]:
    return {
        "text": (
            "The inverse Z-transform recovers a discrete-time sequence from "
            "its Z-domain representation. A listed method uses partial fractions."
        ),
        "course": course,
        "document_id": "doc-z",
        "filename": "Z Transform Lecture.pdf",
        "citation_unit": "page",
        "authoritative_unit_number": 8,
        "page_number": 8,
        "chunk_id": "doc-z:p0008:c0001",
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
        "retrieval_score": 0.91,
    }


@dataclass
class FakeTool:
    name: str
    result: dict[str, Any]
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(arguments))
        return self.result


def tools(items: list[dict[str, Any]] | None = None) -> tuple[FakeTool, FakeTool]:
    return (
        FakeTool(
            "retrieve_course_evidence",
            {
                "evidence": [evidence()] if items is None else items,
                "routing": {
                    "strategy": "single_corpus_dense",
                    "final_embedding_model": "nomic-embed-text:latest",
                    "queried_backends": [
                        {
                            "collection_name": "coursepilot_corpus_v2_nomic",
                            "embedding_model": "nomic-embed-text:latest",
                        }
                    ],
                },
            },
        ),
        FakeTool(
            "get_document_details",
            {"status": "not_found", "document": None},
        ),
    )


def valid_draft(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
    if request.target_language == "ar":
        draft = {
            "title": "التحويل العكسي Z",
            "definition": {
                "text": "يستعيد التحويل العكسي متتالية زمنية متقطعة من تمثيلها في مجال Z.",
                "source_ids": ["S1"],
            },
            "key_points": [
                {
                    "point": "يبدأ الشرح من التمثيل الموجود في مجال Z.",
                    "source_ids": ["S1"],
                },
                {
                    "point": "يمكن استخدام تحليل الكسور الجزئية وفق المادة.",
                    "source_ids": ["S1"],
                },
            ],
            "example": {
                "text": "توضح المادة تطبيق طريقة الكسور الجزئية لاستعادة المتتالية.",
                "source_ids": ["S1"],
            },
            "summary": {
                "text": "الهدف هو العودة من مجال Z إلى المتتالية الزمنية المتقطعة.",
                "source_ids": ["S1"],
            },
            "limitations": [],
        }
        draft.update(
            {
                "intuition": dict(draft["summary"]),
                "equation_walkthrough": None,
                "quick_check": {
                    "question": dict(draft["definition"]),
                    "self_check_answer": dict(draft["summary"]),
                },
            }
        )
        return draft
    draft = {
        "title": "Inverse Z-transform",
        "definition": {
            "text": "The inverse Z-transform recovers a discrete-time sequence from its Z-domain representation.",
            "source_ids": ["S1"],
        },
        "key_points": [
            {
                "point": "It starts from the available Z-domain representation.",
                "source_ids": ["S1"],
            },
            {
                "point": "The course material lists partial fractions as one method.",
                "source_ids": ["S1"],
            },
        ],
        "example": {
            "text": "The lecture illustrates applying partial fractions before recovering the sequence.",
            "source_ids": ["S1"],
        },
        "summary": {
            "text": "This return step makes a transform-domain result usable as a time-domain sequence.",
            "source_ids": ["S1"],
        },
        "limitations": [],
    }
    draft.update(
        {
            "intuition": {
                "text": "It is the return trip from a Z-domain description to the original discrete-time sequence.",
                "source_ids": ["S1"],
            },
            "equation_walkthrough": None,
            "quick_check": {
                "question": {
                    "text": "What does the inverse Z-transform recover?",
                    "source_ids": ["S1"],
                },
                "self_check_answer": {
                    "text": "It recovers the corresponding discrete-time sequence.",
                    "source_ids": ["S1"],
                },
            },
        }
    )
    return draft


def valid_explanation() -> ConceptExplanation:
    return ConceptExplanation.model_validate(
        {
            "schema_version": "1.0",
            "course": "Signals and Systems",
            "topic": "inverse Z-transform",
            **valid_draft(
                ConceptExplanationGenerationRequest(
                    course="Signals and Systems",
                    topic="inverse Z-transform",
                    question="Explain it",
                    target_language="en",
                    labelled_evidence={"S1": evidence()},
                )
            ),
            "citations": [
                {
                    "source_id": "S1",
                    "course": "Signals and Systems",
                    "document_id": "doc-z",
                    "filename": "Z Transform Lecture.pdf",
                    "citation_unit": "page",
                    "unit_number": 8,
                    "page_number": 8,
                }
            ],
        }
    )


def simpler_example_draft(
    request: ConceptExplanationGenerationRequest,
) -> dict[str, Any]:
    assert request.response_mode == "simpler_example"
    return {
        "title": "A smaller inverse Z-transform example",
        "example": {
            "text": "Start with the simple transform $X(z)=1/(1-az^{-1})$.",
            "source_ids": ["S1"],
        },
        "steps": [
            {
                "point": "Match the expression to the lecture's transform form.",
                "source_ids": ["S1"],
            },
            {
                "point": "Read the corresponding sequence as $a^n u[n]$.",
                "source_ids": ["S1"],
            },
        ],
        "takeaway": {
            "text": "A familiar transform pair can recover the sequence directly.",
            "source_ids": ["S1"],
        },
        "limitation": None,
    }


def test_supervisor_routes_explanations_without_capturing_other_modes() -> None:
    router = ConceptRouter()
    explanation = run(
        router(
            {
                "question": "Explain the inverse Z-transform in Signals and Systems.",
            }
        )
    )
    factual = is_concept_explanation_request("What is the Z-transform?")
    exercise = is_concept_explanation_request(
        "Generate five Z-transform exercises."
    )
    assert explanation == {
        "route": "concept_explainer_specialist",
        "completion_mode": "concept_explanation",
    }
    assert factual is False
    assert exercise is False


@pytest.mark.parametrize(
    "question",
    [
        "Give me a simple example.",
        "Show me another example.",
        "Can you illustrate that?",
        "Give me an easier worked example.",
    ],
)
def test_natural_example_followups_select_compact_concept_mode(
    question: str,
) -> None:
    assert resolve_concept_response_mode(question) == "simpler_example"
    assert is_concept_explanation_request(question, has_context=True) is True


@pytest.mark.parametrize(
    "question",
    [
        "Summarize that in one sentence.",
        "Give me the short version.",
        "Explain it in a single sentence.",
        "One-line summary.",
    ],
)
def test_natural_summary_followups_select_one_sentence_mode(
    question: str,
) -> None:
    assert resolve_concept_response_mode(question) == "one_sentence_summary"
    assert is_concept_explanation_request(question, has_context=True) is True


def test_followup_mode_uses_prior_course_topic_not_generic_interpretation() -> None:
    course, topic = resolve_concept_request(
        {
            "question": "Give me a simple example based on that explanation.",
            "interpreted_course": "Deep Learning",
            "interpreted_topic": "simple example",
            "concept_explanation": valid_explanation().model_dump(mode="json"),
        },
        catalog_loader=catalog,
    )

    assert (course, topic) == ("Signals and Systems", "inverse Z-transform")


def test_explicit_practice_stays_outside_concept_response_modes() -> None:
    for question in (
        "Generate an exercise for me to solve.",
        "Give me three practice problems.",
    ):
        assert resolve_concept_response_mode(question) == "full_explanation"
        assert is_concept_explanation_request(question, has_context=True) is False


@pytest.mark.parametrize("course", CANONICAL_COURSES)
def test_all_canonical_courses_and_exact_aliases_resolve(course: str) -> None:
    resolved, topic = resolve_concept_request(
        {
            "question": f"Explain foundations in {course}.",
            "course": course,
        },
        catalog_loader=catalog,
    )
    assert resolved == course
    assert topic == "foundations"

    for alias, expected in (
        ("Database", "Database Systems"),
        ("LLMs", "Large Language Models"),
    ):
        resolved, _ = resolve_concept_request(
            {"question": "Explain normalization.", "course": alias},
            catalog_loader=catalog,
        )
        assert resolved == expected


def test_valid_explanation_is_grounded_filtered_and_clears_raw_evidence() -> None:
    retrieve, details = tools()
    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=valid_draft,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Explain the inverse Z-transform in Signals and Systems.",
                "course": "Signals and Systems",
                "response_language": "auto",
                "evidence": [{"text": "stale raw evidence"}],
                "activity": [],
            }
        )
    )

    explanation = ConceptExplanation.model_validate(result["concept_explanation"])
    assert result["status"] == "concept_explanation_created"
    assert result["evidence"] == []
    assert explanation.definition.source_ids == ["S1"]
    assert len(explanation.key_points) == 2
    assert explanation.example is not None
    assert explanation.citations[0].filename == "Z Transform Lecture.pdf"
    assert retrieve.calls[0]["course"] == "Signals and Systems"
    assert "stale raw evidence" not in repr(result)


def test_simpler_example_is_compact_and_preserves_full_artifact() -> None:
    retrieve, details = tools()
    prior = valid_explanation().model_dump(mode="json")
    requests: list[ConceptExplanationGenerationRequest] = []

    def generated(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        requests.append(request)
        return simpler_example_draft(request)

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=generated,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Give me a simple example based on that explanation.",
                "concept_explanation": prior,
                "activity": [],
            }
        )
    )

    assert result["status"] == "concept_simpler_example_created"
    assert result["concept_response_mode"] == "simpler_example"
    assert result["concept_explanation_created_this_turn"] is False
    assert "concept_explanation" not in result
    assert requests[0].previous_example == prior["example"]["text"]
    assert "### A smaller inverse Z-transform example" in result["answer"]
    assert result["answer"].count("\n1. ") == 1
    assert result["answer"].count("\n2. ") == 1
    assert "### Definition" not in result["answer"]
    assert "### Key points" not in result["answer"]
    assert "### Sources" not in result["answer"]
    assert "### Limitations" not in result["answer"]
    assert len(retrieve.calls) == 1


def test_duplicate_example_gets_one_bounded_repair_with_same_evidence() -> None:
    retrieve, details = tools()
    prior = valid_explanation().model_dump(mode="json")
    requests: list[ConceptExplanationGenerationRequest] = []

    def duplicate_then_new(
        request: ConceptExplanationGenerationRequest,
    ) -> dict[str, Any]:
        requests.append(request)
        if len(requests) == 1:
            draft = simpler_example_draft(request)
            draft["example"]["text"] = (
                "The lecture shows partial fractions being applied before "
                "the sequence is recovered."
            )
            return draft
        return simpler_example_draft(request)

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=duplicate_then_new,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Show me another example.",
                "concept_explanation": prior,
                "activity": [],
            }
        )
    )

    assert result["status"] == "concept_simpler_example_created"
    assert len(requests) == 2
    assert requests[0].labelled_evidence is requests[1].labelled_evidence
    assert "genuinely different" in str(requests[1].validation_feedback)
    assert len(retrieve.calls) == 1
    assert sum(
        item.get("type") == "repair" for item in result["activity"]
    ) == 1


def test_second_duplicate_stops_truthfully_without_overwriting_prior() -> None:
    retrieve, details = tools()
    prior = valid_explanation().model_dump(mode="json")
    calls = 0

    def always_duplicate(
        request: ConceptExplanationGenerationRequest,
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        draft = simpler_example_draft(request)
        draft["example"]["text"] = prior["example"]["text"]
        return draft

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=always_duplicate,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Give me an easier worked example.",
                "concept_explanation": prior,
                "activity": [],
            }
        )
    )

    assert result["status"] == "concept_explanation_validation_error"
    assert calls == 2
    assert "concept_explanation" not in result
    assert "previous valid explanation remains unchanged" in result["answer"]


def test_unsupported_alternative_example_is_brief_and_truthful() -> None:
    retrieve, details = tools()
    prior = valid_explanation().model_dump(mode="json")

    def unsupported(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        assert request.response_mode == "simpler_example"
        return {
            "title": "Alternative example unavailable",
            "example": None,
            "steps": [],
            "takeaway": None,
            "limitation": (
                "The retrieved CoursePilot evidence does not support a "
                "genuinely different example."
            ),
        }

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=unsupported,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Can you illustrate that?",
                "concept_explanation": prior,
                "activity": [],
            }
        )
    )

    assert result["status"] == "concept_simpler_example_unsupported"
    assert result["answer"] == (
        "The retrieved CoursePilot evidence does not support a genuinely "
        "different example."
    )
    assert result["citations"] == []


def test_one_sentence_summary_uses_prior_artifact_without_tools_or_generator() -> None:
    prior = valid_explanation()
    retrieve, details = tools()
    generator_calls = 0

    def unexpected(_: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        nonlocal generator_calls
        generator_calls += 1
        raise AssertionError("One-sentence summary must not call generation")

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=unexpected,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Summarize that in one sentence.",
                "concept_explanation": prior.model_dump(mode="json"),
                "activity": [],
            }
        )
    )

    answer_without_citation = result["answer"].rsplit(" [S1]", 1)[0]
    assert result["status"] == "concept_one_sentence_summary_created"
    assert result["concept_response_mode"] == "one_sentence_summary"
    assert result["concept_explanation_created_this_turn"] is False
    assert "concept_explanation" not in result
    assert len(answer_without_citation.split()) <= 45
    assert answer_without_citation.count(".") == 1
    assert not any(marker in result["answer"] for marker in ("#", "\n-", "Sources", "Limitations"))
    assert retrieve.calls == []
    assert generator_calls == 0
    assert prior == valid_explanation()


def test_compact_formatters_have_exact_presentation_contracts() -> None:
    explanation = valid_explanation()
    summary = format_one_sentence_summary(explanation)
    compact = SimplerConceptExample.model_validate(
        {
            **simpler_example_draft(
                ConceptExplanationGenerationRequest(
                    course="Signals and Systems",
                    topic="inverse Z-transform",
                    question="Show another example",
                    target_language="en",
                    labelled_evidence={"S1": evidence()},
                    response_mode="simpler_example",
                )
            ),
            "citations": [
                explanation.citations[0].model_dump(mode="json")
            ],
        }
    )
    markdown = format_simpler_example_markdown(compact)

    assert summary == (
        "This return step makes a transform-domain result usable as a "
        "time-domain sequence. [S1]"
    )
    assert markdown.count("### ") == 1
    assert markdown.count("**Takeaway:**") == 1


def test_corpus_course_label_is_canonicalized_before_course_validation() -> None:
    retrieve, details = tools(
        [
            {
                "text": "Pooling reduces the spatial dimensions of a feature map.",
                "course": "Deep learning",
                "document_id": "deep-learning-document",
                "filename": "cnn.pdf",
                "citation_unit": "page",
                "unit_number": 12,
                "page_number": 12,
            }
        ]
    )
    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=valid_draft,
        catalog_loader=catalog,
    )

    result = run(
        node(
            {
                "question": "Explain CNN pooling.",
                "course": "Deep Learning",
                "response_language": "auto",
                "activity": [],
            }
        )
    )

    explanation = ConceptExplanation.model_validate(result["concept_explanation"])
    assert result["status"] == "concept_explanation_created"
    assert explanation.course == "Deep Learning"
    assert explanation.citations[0].course == "Deep Learning"


def test_ambiguous_course_clarifies_before_retrieval() -> None:
    retrieve, details = tools()
    node = make_concept_explainer_specialist(
        lambda: (retrieve, details), generator=valid_draft, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Explain convolution step by step.",
                "activity": [],
            }
        )
    )
    assert result["status"] == "concept_explanation_clarification_required"
    assert retrieve.calls == []


def test_unknown_duplicate_and_fabricated_sources_are_rejected() -> None:
    retrieve, details = tools()
    calls = 0

    def unknown(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        draft = valid_draft(request)
        draft["definition"]["source_ids"] = ["S2"]
        draft["filename"] = "fabricated.pdf"
        return draft

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details), generator=unknown, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Explain inverse Z-transform.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    assert result["status"] == "concept_explanation_validation_error"
    assert "concept_explanation" not in result
    assert calls == 1

    value = valid_explanation().model_dump(mode="json")
    value["citations"].append(dict(value["citations"][0]))
    with pytest.raises(ValidationError, match="citations must be unique"):
        ConceptExplanation.model_validate(value)


def test_unsupported_example_requires_and_accepts_safe_limitation() -> None:
    retrieve, details = tools()

    def no_example(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        draft = valid_draft(request)
        draft["example"] = None
        draft["limitations"] = [
            "The retrieved CoursePilot evidence did not support a grounded example."
        ]
        return draft

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details), generator=no_example, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "Explain inverse Z-transform.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    explanation = ConceptExplanation.model_validate(result["concept_explanation"])
    assert explanation.example is None
    assert "did not support" in explanation.limitations[0]


def test_insufficient_evidence_and_provider_failure_preserve_prior_explanation() -> None:
    empty_retrieve, empty_details = tools([])
    empty_node = make_concept_explainer_specialist(
        lambda: (empty_retrieve, empty_details),
        generator=valid_draft,
        catalog_loader=catalog,
    )
    empty = run(
        empty_node(
            {
                "question": "Explain inverse Z-transform.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )
    assert empty["status"] == "concept_explanation_insufficient_evidence"
    assert "concept_explanation" not in empty

    def failed(_: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        raise RuntimeError("private provider failure")

    retrieve, details = tools()
    failed_node = make_concept_explainer_specialist(
        lambda: (retrieve, details), generator=failed, catalog_loader=catalog
    )
    prior = valid_explanation().model_dump(mode="json")
    result = run(
        failed_node(
            {
                "question": "Explain the second key point more simply.",
                "concept_explanation": prior,
                "activity": [],
            }
        )
    )
    assert result["status"] == "concept_explanation_error"
    assert "concept_explanation" not in result
    assert "private" not in repr(result)


def test_retriable_schema_failure_uses_same_evidence_and_retries_once() -> None:
    retrieve, details = tools()
    requests: list[ConceptExplanationGenerationRequest] = []

    def flaky(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        requests.append(request)
        draft = valid_draft(request)
        if len(requests) == 1:
            draft["key_points"] = draft["key_points"][:1]
        return draft

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=flaky,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Explain the Z-transform time-shift property more simply.",
                "course": "Signals and Systems",
                "interpreted_course": "Signals and Systems",
                "interpreted_topic": "Z-transform time-shift property",
                "activity": [],
            }
        )
    )

    assert result["status"] == "concept_explanation_created"
    assert len(requests) == 2
    assert requests[0].validation_feedback is None
    assert "key_points" in str(requests[1].validation_feedback)
    assert requests[0].labelled_evidence is requests[1].labelled_evidence
    assert len(retrieve.calls) == 1
    assert any(
        item.get("type") == "repair"
        and item.get("retry_count") == 1
        for item in result["activity"]
    )


def test_failed_schema_repair_stops_after_one_and_preserves_prior_state() -> None:
    retrieve, details = tools()
    calls = 0

    def always_short(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        draft = valid_draft(request)
        draft["key_points"] = draft["key_points"][:1]
        return draft

    prior = valid_explanation().model_dump(mode="json")
    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=always_short,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Explain the time-shift property more simply.",
                "course": "Signals and Systems",
                "concept_explanation": prior,
                "activity": [],
            }
        )
    )

    assert result["status"] == "concept_explanation_validation_error"
    assert calls == 2
    assert "concept_explanation" not in result
    assert len(retrieve.calls) == 1


def test_followup_retains_course_and_topic_and_arabic_is_valid() -> None:
    prior = valid_explanation().model_dump(mode="json")
    course, topic = resolve_concept_request(
        {
            "question": "Can you explain the second key point more simply?",
            "concept_explanation": prior,
        },
        catalog_loader=catalog,
    )
    assert (course, topic) == ("Signals and Systems", "inverse Z-transform")

    retrieve, details = tools()
    node = make_concept_explainer_specialist(
        lambda: (retrieve, details), generator=valid_draft, catalog_loader=catalog
    )
    result = run(
        node(
            {
                "question": "اشرح التحويل العكسي Z.",
                "course": "Signals and Systems",
                "response_language": "ar",
                "activity": [],
            }
        )
    )
    assert result["status"] == "concept_explanation_created"
    assert "يستعيد" in result["answer"]


def test_wire_schema_is_gemini_compatible_and_markdown_has_no_mojibake() -> None:
    schema = ConceptExplanationWire.model_json_schema()

    def forbidden(value: Any) -> bool:
        if isinstance(value, dict):
            return "additionalProperties" in value or any(
                forbidden(item) for item in value.values()
            )
        if isinstance(value, list):
            return any(forbidden(item) for item in value)
        return False

    markdown = format_concept_explanation_markdown(valid_explanation())
    assert forbidden(schema) is False
    assert markdown.count("## Concept Explanation: Inverse Z-transform") == 1
    assert markdown.count("### Sources") == 1
    assert markdown.count("Z Transform Lecture.pdf - Page 8") == 1
    for corrupted in ("â€“", "â€”", "Ã¢â‚¬"):
        assert corrupted not in markdown


def test_concept_formatter_preserves_latex_without_empty_limitations() -> None:
    value = valid_explanation().model_dump(mode="json")
    value["definition"]["text"] = (
        r"For $x[n] = n\alpha^n u[n]$, use the Z-transform definition."
    )
    value["key_points"][0]["point"] = (
        r"$-n x[n] \longleftrightarrow z\frac{dX(z)}{dz}$"
    )
    value["summary"]["text"] = (
        r"$\mathcal{Z}\{n\alpha^n u[n]\} = "
        r"\frac{\alpha z}{(z-\alpha)^2}$."
    )
    value["limitations"] = ["No fallback was required."]

    markdown = format_concept_explanation_markdown(
        ConceptExplanation.model_validate(value)
    )

    assert r"$x[n] = n\alpha^n u[n]$" in markdown
    assert r"z\frac{dX(z)}{dz}" in markdown
    assert r"\frac{\alpha z}{(z-\alpha)^2}" in markdown
    assert r"\*" not in markdown
    assert "### Limitations" not in markdown


def test_pedagogy_v1_validates_and_renders_a_grounded_equation_walkthrough() -> None:
    source = {
        **evidence(),
        "text": (
            r"The transform is $X(z)=\sum_{n=-\infty}^{\infty}x[n]z^{-n}$, "
            "where n indexes the samples and z is the transform variable."
        ),
    }
    draft = valid_draft(
        ConceptExplanationGenerationRequest(
            course="Signals and Systems",
            topic="Z-transform",
            question="Explain the Z-transform.",
            target_language="en",
            labelled_evidence={"S1": source},
        )
    )
    draft["equation_walkthrough"] = {
        "text": (
            r"In $X(z)=\sum_{n=-\infty}^{\infty}x[n]z^{-n}$, $x[n]$ is "
            r"the sample at index $n$, $z$ is the transform variable, and the "
            "sum combines every weighted sample into the transform."
        ),
        "source_ids": ["S1"],
    }

    explanation = _validated_explanation(
        draft,
        course="Signals and Systems",
        topic="Z-transform",
        target_language="en",
        labelled={"S1": source},
    )
    markdown = format_concept_explanation_markdown(explanation)

    assert explanation.schema_version == "1.1"
    assert "### Intuition" in markdown
    assert "### Formal definition" in markdown
    assert "### Equation walkthrough" in markdown
    assert "### Quick check" in markdown
    assert "$x[n]$" in markdown and "$n$" in markdown and "$z$" in markdown
    assert all(
        section.source_ids == ["S1"]
        for section in (
            explanation.intuition,
            explanation.definition,
            explanation.equation_walkthrough,
            explanation.quick_check.question,
            explanation.quick_check.self_check_answer,
        )
        if section is not None
    )


def test_synchronous_concept_generator_runs_off_event_loop_thread() -> None:
    retrieve, details = tools()
    event_loop_thread = threading.get_ident()
    generator_threads: list[int] = []

    def generated(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        generator_threads.append(threading.get_ident())
        return valid_draft(request)

    node = make_concept_explainer_specialist(
        lambda: (retrieve, details),
        generator=generated,
        catalog_loader=catalog,
    )
    result = run(
        node(
            {
                "question": "Explain the Z-transform.",
                "course": "Signals and Systems",
                "activity": [],
            }
        )
    )

    assert result["status"] == "concept_explanation_created"
    assert generator_threads
    assert all(thread_id != event_loop_thread for thread_id in generator_threads)


def test_pedagogy_v1_nonmathematical_concept_does_not_force_equation_section() -> None:
    source = {
        **evidence("Software Engineering"),
        "text": "Encapsulation groups related data and behavior behind a clear interface.",
    }
    draft = valid_draft(
        ConceptExplanationGenerationRequest(
            course="Software Engineering",
            topic="encapsulation",
            question="Explain encapsulation.",
            target_language="en",
            labelled_evidence={"S1": source},
        )
    )
    explanation = _validated_explanation(
        draft,
        course="Software Engineering",
        topic="encapsulation",
        target_language="en",
        labelled={"S1": source},
    )
    assert explanation.equation_walkthrough is None
    assert "### Equation walkthrough" not in format_concept_explanation_markdown(
        explanation
    )


def test_program_assignment_does_not_force_mathematical_walkthrough() -> None:
    source = {
        **evidence("Data Structures"),
        "text": (
            "A round-robin queue repeatedly uses e = Q.dequeue(), services "
            "the element, and then calls Q.enqueue(e)."
        ),
    }
    request = ConceptExplanationGenerationRequest(
        course="Data Structures",
        topic="circular queue",
        question="Explain circular queues.",
        target_language="en",
        labelled_evidence={"S1": source},
    )

    explanation = _validated_explanation(
        valid_draft(request),
        course=request.course,
        topic=request.topic,
        target_language="en",
        labelled={"S1": source},
    )

    assert explanation.equation_walkthrough is None


def test_named_enumeration_does_not_force_mathematical_walkthrough() -> None:
    source = {
        **evidence("Database Systems"),
        "text": (
            "A super-key need not be minimal. "
            "Super-key(BRANCH) = {branchNo, street, city, postCode}."
        ),
    }
    request = ConceptExplanationGenerationRequest(
        course="Database Systems",
        topic="composite key",
        question="Explain composite keys.",
        target_language="en",
        labelled_evidence={"S1": source},
    )

    explanation = _validated_explanation(
        valid_draft(request),
        course=request.course,
        topic=request.topic,
        target_language="en",
        labelled={"S1": source},
    )

    assert explanation.equation_walkthrough is None


def test_pedagogy_v1_requires_walkthrough_for_central_equation() -> None:
    source = {**evidence(), "text": r"The central relation is $y[n]=x[n]*h[n]$."}
    request = ConceptExplanationGenerationRequest(
        course="Signals and Systems",
        topic="convolution",
        question="Explain convolution.",
        target_language="en",
        labelled_evidence={"S1": source},
    )
    with pytest.raises(
        ConceptPedagogyValidationError,
        match="central equation",
    ):
        _validated_explanation(
            valid_draft(request),
            course=request.course,
            topic=request.topic,
            target_language="en",
            labelled={"S1": source},
        )


def test_pedagogy_v1_rejects_unknown_quick_check_citation_and_broken_math() -> None:
    request = ConceptExplanationGenerationRequest(
        course="Signals and Systems",
        topic="inverse Z-transform",
        question="Explain it.",
        target_language="en",
        labelled_evidence={"S1": evidence()},
    )
    unknown = valid_draft(request)
    unknown["quick_check"]["self_check_answer"]["source_ids"] = ["S2"]
    with pytest.raises(ValueError, match="outside the retrieved set"):
        _validated_explanation(
            unknown,
            course=request.course,
            topic=request.topic,
            target_language="en",
            labelled=request.labelled_evidence,
        )

    broken = valid_draft(request)
    broken["quick_check"]["self_check_answer"]["text"] = r"Use $z \* X(z)$ safely."
    with pytest.raises(ValueError, match="must not be escaped"):
        _validated_explanation(
            broken,
            course=request.course,
            topic=request.topic,
            target_language="en",
            labelled=request.labelled_evidence,
        )


def test_pedagogy_v1_rejects_a_repeated_takeaway() -> None:
    request = ConceptExplanationGenerationRequest(
        course="Signals and Systems",
        topic="inverse Z-transform",
        question="Explain it.",
        target_language="en",
        labelled_evidence={"S1": evidence()},
    )
    draft = valid_draft(request)
    draft["summary"] = dict(draft["definition"])
    with pytest.raises(
        ConceptPedagogyValidationError,
        match="repeats the formal definition",
    ):
        _validated_explanation(
            draft,
            course=request.course,
            topic=request.topic,
            target_language="en",
            labelled=request.labelled_evidence,
        )


def test_pedagogy_v1_omitted_example_requires_truthful_limitation() -> None:
    request = ConceptExplanationGenerationRequest(
        course="Computer Programming",
        topic="scope",
        question="Explain scope.",
        target_language="en",
        labelled_evidence={"S1": evidence("Computer Programming")},
    )
    draft = valid_draft(request)
    draft["example"] = None
    draft["limitations"] = [
        "The supplied course section does not contain a worked example."
    ]
    explanation = _validated_explanation(
        draft,
        course=request.course,
        topic=request.topic,
        target_language="en",
        labelled=request.labelled_evidence,
    )
    markdown = format_concept_explanation_markdown(explanation)
    assert "### Grounded example" not in markdown
    assert "does not contain a worked example" in markdown


def concept_graph() -> Any:
    retrieve, details = tools()
    return build_coursepilot_agent_graph(
        supervisor_router=ConceptRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        concept_explanation_generator=valid_draft,
        catalog_loader=catalog,
    )


def response_mode_graph() -> tuple[Any, FakeTool, list[str]]:
    retrieve, details = tools()
    calls: list[str] = []

    def mode_generator(
        request: ConceptExplanationGenerationRequest,
    ) -> dict[str, Any]:
        calls.append(request.response_mode)
        if request.response_mode == "simpler_example":
            return simpler_example_draft(request)
        return valid_draft(request)

    graph = build_coursepilot_agent_graph(
        supervisor_router=ConceptRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        concept_explanation_generator=mode_generator,
        catalog_loader=catalog,
    )
    return graph, retrieve, calls


def test_same_thread_modes_reuse_artifact_and_reset_each_turn() -> None:
    graph, retrieve, calls = response_mode_graph()
    config = {"configurable": {"thread_id": "concept-followup-thread"}}

    first = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Explain inverse Z-transform.",
                "course": "Signals and Systems",
            },
            config=config,
        )
    )
    original = dict(first["concept_explanation"])
    second = run(
        invoke_coursepilot_agent(
            graph,
            {"question": "Give me a simple example based on that explanation."},
            config=config,
        )
    )
    third = run(
        invoke_coursepilot_agent(
            graph,
            {"question": "Summarize that in one sentence."},
            config=config,
        )
    )
    fourth = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Explain inverse Z-transform again.",
                "course": "Signals and Systems",
            },
            config=config,
        )
    )

    assert first["concept_response_mode"] == "full_explanation"
    assert second["concept_response_mode"] == "simpler_example"
    assert third["concept_response_mode"] == "one_sentence_summary"
    assert fourth["concept_response_mode"] == "full_explanation"
    assert third["concept_explanation"] == original
    assert calls == ["full_explanation", "simpler_example", "full_explanation"]
    assert len(retrieve.calls) == 3


def test_cross_thread_followup_cannot_reuse_concept_context() -> None:
    graph, retrieve, calls = response_mode_graph()
    result = run(
        invoke_coursepilot_agent(
            graph,
            {"question": "Summarize that in one sentence."},
            config={"configurable": {"thread_id": "different-thread"}},
        )
    )

    assert result["status"] == "concept_explanation_clarification_required"
    assert result["concept_response_mode"] == "one_sentence_summary"
    assert retrieve.calls == []
    assert calls == []


def test_chat_exposes_structured_explanation_and_history_once() -> None:
    api = create_chat_app(graph=concept_graph())
    with TestClient(api) as client:
        response = client.post(
            "/chat",
            json={
                "message": "Explain the inverse Z-transform in Signals and Systems.",
                "course": "Signals and Systems",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        thread_id = payload["thread_id"]
        history = client.get(f"/threads/{thread_id}/messages").json()["messages"]

    assert payload["concept_explanation"]["topic"] == "inverse Z-transform"
    assert payload["answer"].count("Concept Explanation: Inverse Z-transform") == 1
    assistant = [item["content"] for item in history if item["role"] == "assistant"]
    assert len(assistant) == 1
    assert assistant[0].count("Concept Explanation: Inverse Z-transform") == 1
    assert [item["name"] for item in payload["activity"] if item["type"] == "agent"] == [
        "input_guard",
        "supervisor",
        "concept_explainer_specialist",
        "supervisor",
        "output_guard",
    ]


def test_pending_booking_survives_explanation_without_provider_or_tutor_calls() -> None:
    repository = InMemoryBookingRepository()
    slot = TutoringSlot(
        slot_id="pending",
        start_time=datetime(2030, 1, 2, 17, tzinfo=timezone.utc),
        end_time=datetime(2030, 1, 2, 18, tzinfo=timezone.utc),
        timezone="UTC",
    )
    workflow = repository.create_or_get(
        new_booking_workflow(
            student_id="student",
            thread_id="pending-thread",
            tutor_id="synthetic-tutor",
            tutor_display_name="Tutor One (Synthetic)",
            course="Signals and Systems",
            topic="inverse Z-transform",
            objectives=["Explain inverse Z-transform"],
            slot=slot,
            confirmation_email="student@example.edu",
        )
    )
    retrieve, details = tools()
    scheduling_calls: list[str] = []
    tutor_calls: list[str] = []

    def scheduling_loader():
        scheduling_calls.append("called")
        raise AssertionError("Scheduling tools must not load")

    def tutor_factory():
        tutor_calls.append("called")
        raise AssertionError("TutorConnect must not load")

    graph = build_coursepilot_agent_graph(
        supervisor_router=ConceptRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        concept_explanation_generator=valid_draft,
        catalog_loader=catalog,
        scheduling_mcp_tool_loader=scheduling_loader,
        tutor_connect_client_factory=tutor_factory,
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "pending-thread"}}
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Before I confirm, explain the inverse Z-transform.",
                "course": "Signals and Systems",
                "booking_workflow": workflow.model_dump(mode="json"),
                "booking_operation": "create",
                "booking_approval_required": True,
                "scheduling_state": "approval_pending",
            },
            config=config,
        )
    )
    snapshot = run(graph.aget_state(config))

    assert len(result["__interrupt__"]) == 1
    assert result["concept_explanation_created_this_turn"] is True
    assert snapshot.next == ("booking_approval",)
    assert snapshot.values["booking_workflow"]["workflow_id"] == workflow.workflow_id
    assert scheduling_calls == []
    assert tutor_calls == []


def test_pending_booking_survives_compact_example_detour() -> None:
    repository = InMemoryBookingRepository()
    workflow = repository.create_or_get(
        new_booking_workflow(
            student_id="student",
            thread_id="pending-example-thread",
            tutor_id="synthetic-tutor",
            tutor_display_name="Tutor One (Synthetic)",
            course="Signals and Systems",
            topic="inverse Z-transform",
            objectives=["Explain inverse Z-transform"],
            slot=TutoringSlot(
                slot_id="pending-example",
                start_time=datetime(2030, 1, 2, 17, tzinfo=timezone.utc),
                end_time=datetime(2030, 1, 2, 18, tzinfo=timezone.utc),
                timezone="UTC",
            ),
            confirmation_email="student@example.edu",
        )
    )
    retrieve, details = tools()
    graph = build_coursepilot_agent_graph(
        supervisor_router=ConceptRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        concept_explanation_generator=simpler_example_draft,
        catalog_loader=catalog,
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "pending-example-thread"}}
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Give me a simple example based on that explanation.",
                "concept_explanation": valid_explanation().model_dump(mode="json"),
                "booking_workflow": workflow.model_dump(mode="json"),
                "booking_operation": "create",
                "booking_approval_required": True,
                "scheduling_state": "approval_pending",
            },
            config=config,
        )
    )
    snapshot = run(graph.aget_state(config))

    assert len(result["__interrupt__"]) == 1
    assert result["status"] == "concept_simpler_example_created"
    assert snapshot.next == ("booking_approval",)
    assert snapshot.values["booking_workflow"]["workflow_id"] == workflow.workflow_id
    assert snapshot.values["concept_explanation"] == valid_explanation().model_dump(
        mode="json"
    )


def test_failed_pending_detour_preserves_prior_explanation_and_booking() -> None:
    repository = InMemoryBookingRepository()
    workflow = repository.create_or_get(
        new_booking_workflow(
            student_id="student",
            thread_id="failed-concept-detour",
            tutor_id="synthetic-tutor",
            tutor_display_name="Tutor One (Synthetic)",
            course="Signals and Systems",
            topic="Z-transform",
            objectives=["Explain Z-transform"],
            slot=TutoringSlot(
                slot_id="pending-failed",
                start_time=datetime(2030, 1, 2, 17, tzinfo=timezone.utc),
                end_time=datetime(2030, 1, 2, 18, tzinfo=timezone.utc),
                timezone="UTC",
            ),
            confirmation_email="student@example.edu",
        )
    )
    prior = valid_explanation().model_dump(mode="json")
    calls = 0

    def always_short(request: ConceptExplanationGenerationRequest) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        draft = valid_draft(request)
        draft["key_points"] = draft["key_points"][:1]
        return draft

    retrieve, details = tools()
    graph = build_coursepilot_agent_graph(
        supervisor_router=ConceptRouter(),
        mcp_tool_loader=lambda: (retrieve, details),
        concept_explanation_generator=always_short,
        catalog_loader=catalog,
        booking_repository=repository,
    )
    config = {"configurable": {"thread_id": "failed-concept-detour"}}
    result = run(
        invoke_coursepilot_agent(
            graph,
            {
                "question": "Before I confirm, explain the time-shift property.",
                "course": "Signals and Systems",
                "concept_explanation": prior,
                "booking_workflow": workflow.model_dump(mode="json"),
                "booking_operation": "create",
                "booking_approval_required": True,
                "scheduling_state": "approval_pending",
            },
            config=config,
        )
    )
    snapshot = run(graph.aget_state(config))

    assert len(result["__interrupt__"]) == 1
    assert result["status"] == "concept_explanation_validation_error"
    assert calls == 2
    assert snapshot.values["concept_explanation"] == prior
    assert snapshot.values["booking_workflow"]["workflow_id"] == workflow.workflow_id
    assert snapshot.next == ("booking_approval",)


def test_streamlit_renders_explanation_once_across_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explanation = valid_explanation()
    answer = format_concept_explanation_markdown(explanation)
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "POST" and request.url.path == "/chat":
            return httpx.Response(
                200,
                json={
                    "thread_id": "concept-thread",
                    "answer": answer,
                    "citations": [
                        explanation.citations[0].model_dump(mode="json")
                    ],
                    "activity": [],
                    "status": "concept_explanation_created",
                    "concept_explanation": explanation.model_dump(mode="json"),
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.session_state["active_course"] = "Signals and Systems"
    app.session_state["course_status"] = "valid"
    app.run()
    app.chat_input[0].set_value(
        "Explain inverse Z-transform in Signals and Systems."
    ).run()
    app.run()
    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert rendered.count("Concept Explanation: Inverse Z-transform") == 1
    assert rendered.count("Z Transform Lecture.pdf - Page 8") == 1


def test_one_sentence_streamlit_and_tts_presentation_is_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = format_one_sentence_summary(valid_explanation())
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "POST" and request.url.path == "/chat":
            return httpx.Response(
                200,
                json={
                    "thread_id": "summary-thread",
                    "answer": answer,
                    "citations": [
                        valid_explanation().citations[0].model_dump(mode="json")
                    ],
                    "activity": [],
                    "status": "concept_one_sentence_summary_created",
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.session_state["active_course"] = "Signals and Systems"
    app.session_state["course_status"] = "valid"
    app.run()
    app.chat_input[0].set_value("Summarize that in one sentence.").run()
    app.run()
    rendered = "\n".join(str(item.value) for item in app.markdown)

    assert rendered.count(answer) == 1
    assert prepare_spoken_answer(answer) == answer.removesuffix(" [S1]")


def test_restored_thread_renders_explanation_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = format_concept_explanation_markdown(valid_explanation())
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(
                200,
                json={
                    "threads": [
                        {
                            "thread_id": "restored-concept-thread",
                            "title": "Inverse Z-transform",
                            "created_at": "2026-08-10T10:00:00+00:00",
                            "updated_at": "2026-08-10T10:01:00+00:00",
                        }
                    ]
                },
            )
        if (
            request.method == "GET"
            and request.url.path == "/threads/restored-concept-thread/messages"
        ):
            return httpx.Response(
                200,
                json={
                    "thread_id": "restored-concept-thread",
                    "active_course": "Signals and Systems",
                    "course_status": "valid",
                    "messages": [
                        {"role": "user", "content": "Explain inverse Z-transform."},
                        {"role": "assistant", "content": answer},
                    ],
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.run()
    next(
        button for button in app.button if button.label == "Inverse Z-transform"
    ).click().run()
    app.run()
    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert rendered.count("Concept Explanation: Inverse Z-transform") == 1
    assert rendered.count("Z Transform Lecture.pdf - Page 8") == 1


def test_streamlit_parser_preserves_structured_object_without_raw_evidence() -> None:
    explanation = valid_explanation()
    parsed = parse_chat_response(
        {
            "thread_id": "thread-1",
            "answer": format_concept_explanation_markdown(explanation),
            "status": "concept_explanation_created",
            "citations": [explanation.citations[0].model_dump(mode="json")],
            "activity": [],
            "concept_explanation": explanation.model_dump(mode="json"),
            "raw_evidence": "must be discarded",
        }
    )
    assert parsed["concept_explanation"]["topic"] == "inverse Z-transform"
    assert "raw_evidence" not in parsed
