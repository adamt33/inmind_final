from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.agents.multimodal_answer_specialist as multimodal_module
from app.agents.graph import initialize_turn_node
from app.agents.graph import _safe_node_metadata
from app.agents.multimodal_answer_specialist import (
    ATTACHMENT_UNSUPPORTED_ANSWER,
    PreparedVisualEvidence,
    RenderedEvidenceUnit,
    generate_multimodal_answer_from_state,
    make_multimodal_answer_specialist,
)
from app.chat_api import create_chat_app
from app.generation import GenerationOutput
from app.streamlit_client import format_activity_event, sanitize_activity
from app.observability import sanitize_metadata


def run(value):
    return asyncio.run(value)


def course_evidence() -> dict[str, Any]:
    return {
        "text": "Convolution overlap grows, stays constant, then decreases.",
        "course": "Signals and Systems",
        "document_id": "signals-1",
        "filename": "Convolution.pdf",
        "file_type": "pdf",
        "citation_unit": "page",
        "authoritative_unit_number": 1,
        "unit_number": 1,
        "page_number": 1,
        "chunk_id": "signals-1:1",
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
    }


def state(*, mixed: bool = False, **updates: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "question": "Inspect page 1 and explain the plotted convolution.",
        "course": "Signals and Systems",
        "response_language": "en",
        "academic_intent": "academic_answer",
        "completion_mode": "grounded_answer",
        "attachment_id": "attachment-1",
        "attachment": {
            "attachment_id": "attachment-1",
            "thread_id": "thread-1",
            "course": "Signals and Systems",
            "filename": "convolution.pdf",
            "media_type": "application/pdf",
        },
        "attachment_course_grounding_required": mixed,
        "retrieval_attempted_this_turn": mixed,
        "evidence": [course_evidence()] if mixed else [],
        "activity": [],
        "errors": [],
        "input_guard_triggered": False,
        "multimodal_reassessment_attempted": False,
    }
    value.update(updates)
    return value


def prepared() -> PreparedVisualEvidence:
    return PreparedVisualEvidence(
        (
            RenderedEvidenceUnit(
                image_bytes=b"safe-image",
                source_id="U1",
                citation_unit="page",
                unit_number=1,
            ),
        )
    )


def abstention(*, status: str = "canonical_unsupported") -> dict[str, Any]:
    return {
        "answer": ATTACHMENT_UNSUPPORTED_ANSWER,
        "answerable": False,
        "citations": [],
        "_multimodal_generation_status": status,
    }


def upload_citation() -> dict[str, Any]:
    return {
        "source_id": "U1",
        "document_id": "attachment-1",
        "filename": "convolution.pdf",
        "file_type": "pdf",
        "page_number": 1,
        "citation_unit": "page",
        "unit_number": 1,
    }


def course_citation() -> dict[str, Any]:
    return {
        "source_id": "S1",
        "document_id": "signals-1",
        "filename": "Convolution.pdf",
        "file_type": "pdf",
        "page_number": 1,
        "citation_unit": "page",
        "unit_number": 1,
        "chunk_id": "signals-1:1",
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
    }


def answer(*, mixed: bool = False) -> dict[str, Any]:
    citations = [upload_citation()]
    if mixed:
        citations.append(course_citation())
    return {
        "answer": "The visible overlap explains the three regions [U1] [S1].",
        "answerable": True,
        "citations": citations,
        "_multimodal_generation_status": "answered",
        "_generation_usage_metadata": {
            "prompt_token_count": 20,
            "completion_token_count": 10,
            "total_token_count": 30,
        },
    }


def specialist(generator, *, preparation_calls: list[int] | None = None):
    def prepare(_state):
        if preparation_calls is not None:
            preparation_calls.append(1)
        return prepared()

    return make_multimodal_answer_specialist(
        preparer=prepare,
        generator=generator,
        enabled=True,
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_false_abstention_reassesses_once_and_accepts_valid_grounding(mixed: bool) -> None:
    calls: list[dict[str, Any]] = []
    preparation_calls: list[int] = []

    async def generate(current, visual):
        calls.append({"state": dict(current), "visual": visual})
        return abstention() if len(calls) == 1 else answer(mixed=mixed)

    result = run(specialist(generate, preparation_calls=preparation_calls)(state(mixed=mixed)))

    assert len(calls) == 2
    assert len(preparation_calls) == 1
    assert calls[0]["visual"] is calls[1]["visual"]
    assert calls[1]["state"]["multimodal_reassessment_attempted"] is True
    assert result["multimodal_reassessment_outcome"] == "recovered"
    assert result["status"] == "answered"
    assert result["multimodal_reassessment_total_tokens"] == 30
    assert sum(item.get("type") == "reassessment" for item in result["activity"]) == 1


def test_second_unsupported_result_preserves_original_and_never_calls_third_time() -> None:
    calls = 0

    async def generate(_state, _visual):
        nonlocal calls
        calls += 1
        return abstention()

    result = run(specialist(generate)(state()))
    assert calls == 2
    assert result["answer"] == ATTACHMENT_UNSUPPORTED_ANSWER
    assert result["citations"] == []
    assert result["multimodal_reassessment_outcome"] == "remained_unsupported"


@pytest.mark.parametrize(
    "first_update",
    [
        {"_multimodal_generation_status": "invalid_citations"},
        {"_multimodal_generation_status": "invalid_grounded_output"},
        {"answer": "not canonical"},
        {"citations": [upload_citation()]},
    ],
)
def test_invalid_first_result_never_triggers_reassessment(first_update: dict[str, Any]) -> None:
    calls = 0
    first = {**abstention(), **first_update}

    async def generate(_state, _visual):
        nonlocal calls
        calls += 1
        return first

    result = run(specialist(generate)(state()))
    assert calls == 1
    assert result.get("multimodal_reassessment_attempted") is not True


@pytest.mark.parametrize(
    "updates",
    [
        {"input_guard_triggered": True},
        {"academic_intent": "scheduling"},
        {"academic_intent": "tutor_discovery"},
        {"attachment": {"attachment_id": "other", "thread_id": "thread-1"}},
        {"multimodal_reassessment_attempted": True},
    ],
)
def test_ineligible_state_never_triggers_reassessment(updates: dict[str, Any]) -> None:
    calls = 0

    async def generate(_state, _visual):
        nonlocal calls
        calls += 1
        return abstention()

    result = run(specialist(generate)(state(**updates)))
    assert calls == 1
    assert result["answer"] == ATTACHMENT_UNSUPPORTED_ANSWER


@pytest.mark.parametrize(
    "updates",
    [
        {"retrieval_attempted_this_turn": False},
        {"evidence": []},
        {"evidence": [{**course_evidence(), "course": "Deep Learning"}]},
        {"course": None},
    ],
)
def test_mixed_mode_requires_existing_valid_course_evidence(updates: dict[str, Any]) -> None:
    calls = 0

    async def generate(_state, _visual):
        nonlocal calls
        calls += 1
        return abstention()

    result = run(specialist(generate)(state(mixed=True, **updates)))
    assert calls == 1
    assert result["status"] == "attachment_unsupported"


@pytest.mark.parametrize(
    "invalid_recovery",
    [
        {**answer(), "citations": []},
        {**answer(), "citations": [{**upload_citation(), "source_id": "U9"}]},
        {**answer(), "answer": "API_KEY=secret", "citations": [upload_citation()]},
        {**answer(), "_multimodal_generation_status": "invalid_citations"},
    ],
)
def test_invalid_recovery_fails_safely_and_preserves_original(
    invalid_recovery: dict[str, Any],
) -> None:
    calls = 0

    async def generate(_state, _visual):
        nonlocal calls
        calls += 1
        return abstention() if calls == 1 else invalid_recovery

    result = run(specialist(generate)(state()))
    assert calls == 2
    assert result["answer"] == ATTACHMENT_UNSUPPORTED_ANSWER
    assert result["citations"] == []
    assert result["multimodal_reassessment_outcome"] == "failed_safely"


def test_mixed_recovery_requires_both_upload_and_course_citations() -> None:
    calls = 0

    async def generate(_state, _visual):
        nonlocal calls
        calls += 1
        return abstention() if calls == 1 else answer(mixed=False)

    result = run(specialist(generate)(state(mixed=True)))
    assert calls == 2
    assert result["status"] == "attachment_unsupported"
    assert result["multimodal_reassessment_outcome"] == "failed_safely"


def test_provider_failure_has_no_reassessment_and_reassessment_failure_has_no_third_call() -> None:
    primary_calls = 0

    async def primary_failure(_state, _visual):
        nonlocal primary_calls
        primary_calls += 1
        raise TimeoutError("private provider detail")

    first = run(specialist(primary_failure)(state()))
    assert primary_calls == 1
    assert first["status"] == "multimodal_processing_failed"

    retry_calls = 0

    async def retry_failure(_state, _visual):
        nonlocal retry_calls
        retry_calls += 1
        if retry_calls == 1:
            return abstention()
        raise TimeoutError("private provider detail")

    second = run(specialist(retry_failure)(state()))
    assert retry_calls == 2
    assert second["answer"] == ATTACHMENT_UNSUPPORTED_ANSWER
    assert second["multimodal_reassessment_outcome"] == "failed_safely"


def test_reassessment_language_failure_cannot_create_a_third_provider_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_provider(**_kwargs):
        nonlocal calls
        calls += 1
        return type(
            "ProviderResult",
            (),
            {
                "parsed": GenerationOutput(
                    answer="هذا شرح عربي للمخطط [U1].",
                    used_source_ids=["U1"],
                    answerable=True,
                ),
                "usage_metadata": {},
                "provider_name": "terra",
                "model_name": "gpt-5.6-terra",
                "fallback_used": False,
                "primary_failure_category": None,
            },
        )()

    monkeypatch.setattr(
        multimodal_module,
        "generate_structured_academic_content",
        fake_provider,
    )
    monkeypatch.setattr(
        multimodal_module,
        "get_settings",
        lambda: type(
            "Settings",
            (),
            {
                "get_gemini_api_key": lambda self: "fake-key",
                "generation_model": "fake-model",
            },
        )(),
    )
    result = run(
        generate_multimodal_answer_from_state(
            state(multimodal_reassessment_attempted=True), prepared()
        )
    )
    assert calls == 1
    assert result["_multimodal_generation_status"] == "invalid_language"


def test_pending_booking_academic_detour_can_recover_without_side_effects() -> None:
    calls = 0

    async def generate(_state, _visual):
        nonlocal calls
        calls += 1
        return abstention() if calls == 1 else answer()

    result = run(
        specialist(generate)(
            state(
                scheduling_state="approval_pending",
                booking_approval_required=True,
                booking_workflow={"status": "approval_pending"},
            )
        )
    )
    assert calls == 2
    assert result["multimodal_reassessment_outcome"] == "recovered"
    assert "booking_result" not in result


def test_reassessment_fields_reset_on_the_next_turn() -> None:
    reset = initialize_turn_node(
        {
            **state(),
            "turn_reset_required": True,
            "turn_input_fields": ["question", "course"],
            "multimodal_reassessment_attempted": True,
            "multimodal_reassessment_reason": "grounded_visual_false_abstention",
            "multimodal_reassessment_outcome": "recovered",
            "multimodal_reassessment_total_tokens": 30,
        }
    )
    assert reset["multimodal_reassessment_attempted"] is False
    assert reset["multimodal_reassessment_reason"] == "not_applicable"
    assert reset["multimodal_reassessment_outcome"] == "not_attempted"
    assert reset["multimodal_reassessment_total_tokens"] is None


def test_reassessment_activity_is_allowlisted_and_content_free() -> None:
    raw = [
        {
            "type": "reassessment",
            "name": "multimodal_evidence",
            "status": "recovered",
            "prompt": "private",
            "path": "C:/private",
            "evidence": "raw",
        }
    ]
    safe = sanitize_activity(raw)
    assert safe == [
        {
            "type": "reassessment",
            "name": "multimodal_evidence",
            "status": "recovered",
        }
    ]
    assert format_activity_event(safe[0]) == (
        "Multimodal evidence reassessed once using the same evidence."
    )


def test_reassessment_observability_contains_only_safe_operational_metadata() -> None:
    metadata = _safe_node_metadata(
        {
            **state(),
            "multimodal_reassessment_attempted": True,
            "multimodal_reassessment_reason": "grounded_visual_false_abstention",
            "multimodal_reassessment_outcome": "recovered",
            "multimodal_reassessment_latency_ms": 12.5,
            "multimodal_reassessment_prompt_tokens": 20,
            "multimodal_reassessment_completion_tokens": 10,
            "multimodal_reassessment_total_tokens": 30,
            "prompt": "private",
            "raw_evidence": "private",
            "filesystem_path": "C:/private",
        }
    )
    safe = sanitize_metadata(metadata)
    assert safe["reassessment_attempted"] is True
    assert safe["additional_generation_count"] == 1
    assert safe["reassessment_outcome"] == "recovered"
    assert safe["total_token_count"] == 30
    assert "prompt" not in safe
    assert "raw_evidence" not in safe
    assert "filesystem_path" not in safe


class ActivityGraph:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, current, config=None):
        self.calls += 1
        return {
            **current,
            "answer": ATTACHMENT_UNSUPPORTED_ANSWER,
            "citations": [],
            "status": "attachment_unsupported",
            "evidence_mode": "hybrid",
            "activity": [
                {
                    "type": "reassessment",
                    "name": "multimodal_evidence",
                    "status": "remained_unsupported",
                    "raw": "private",
                }
            ],
        }


def test_chat_and_stream_expose_the_same_safe_reassessment_activity() -> None:
    graph = ActivityGraph()
    app = create_chat_app(graph=graph)
    with TestClient(app) as client:
        chat = client.post("/chat", json={"message": "Inspect the upload."})
        stream = client.post("/chat/stream", json={"message": "Inspect the upload."})
    assert chat.status_code == 200
    assert chat.json()["activity"] == [
        {
            "type": "reassessment",
            "name": "multimodal_evidence",
            "status": "remained_unsupported",
        }
    ]
    assert "event: activity" in stream.text
    assert '"name":"multimodal_evidence"' in stream.text
    assert "private" not in stream.text
    assert graph.calls == 2
