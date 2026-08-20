from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest

from app.agents.friendly_conversation import (
    detect_friendly_intent,
    detect_friendly_intent_from_state,
    friendly_conversation_node,
    normalize_conversational_text,
)
from app.agents.graph import (
    SUPERVISOR_COMPLETION_MODES,
    build_coursepilot_agent_graph,
)
from app.chat_api import _safe_activity
from app.streamlit_client import format_activity_event, sanitize_activity


def run(value: Any) -> Any:
    return asyncio.run(value)


@dataclass
class RecordingRouter:
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def __call__(self, state: dict[str, Any]) -> str:
        self.calls.append(dict(state))
        return "FINISH"


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("hi", "greeting"),
        ("  Hello,   there!!! ", "greeting"),
        ("hii", "greeting"),
        ("helo", "greeting"),
        ("Hii there!!", "greeting"),
        ("مرحبا", "greeting"),
        ("أهلاً وسهلاً!", "greeting"),
        ("Thanks!", "thanks"),
        ("thank you very much", "thanks"),
        ("مع السلامة", "farewell"),
        ("What can you do?", "capability_help"),
        (
            "Good evening. Briefly, how can you help me study this course?",
            "capability_help",
        ),
        ("كيف يمكنك مساعدتي؟", "capability_help"),
        ("got it", "acknowledgement"),
    ],
)
def test_bounded_conversational_families(message: str, intent: str) -> None:
    detection = detect_friendly_intent(message)
    assert detection is not None
    assert detection.intent == intent


@pytest.mark.parametrize(
    "message",
    [
        "hello, explain convolution",
        "thanks, now generate exercises",
        "high-pass filter",
        "Thanksgiving",
        "bye-bye stability criterion",
        "Explain graph traversal.",
        "Compare TCP and UDP using the lecture text.",
        "Find the Fourier series coefficients for this periodic signal.",
        "I want to book a tutoring session about Z-transform.",
        "Good evening. How can you help me solve this convolution problem?",
        "confirm",
        "cancel",
        "yes",
        "no",
    ],
)
def test_academic_operational_and_approval_messages_are_not_intercepted(
    message: str,
) -> None:
    assert detect_friendly_intent(message) is None


def test_normalization_is_nfkc_casefolded_and_arabic_punctuation_safe() -> None:
    assert normalize_conversational_text("  ＨＥＬＬＯ， THERE!! ") == "hello there"
    assert normalize_conversational_text("أَهْلًا، وَسَهْلًا!") == "اهلا وسهلا"


def test_attachment_state_never_uses_small_talk_shortcut() -> None:
    state = {
        "question": "hi",
        "attachment_id": "attachment-1",
        "attachment": {"filename": "slide.png"},
    }
    assert detect_friendly_intent_from_state(state) is None


def test_friendly_mode_is_not_a_supervisor_selectable_mode() -> None:
    assert "friendly_conversation" not in SUPERVISOR_COMPLETION_MODES


def test_friendly_node_preserves_pending_booking_and_attachment_fields() -> None:
    original = {
        "question": "thanks",
        "course": "Signals and Systems",
        "booking_approval_required": True,
        "booking_workflow": {"status": "pending_confirmation"},
        "attachment_id": None,
        "activity": [{"type": "approval", "name": "booking_confirmation"}],
    }
    update = friendly_conversation_node(original)
    merged = {**original, **update}
    assert merged["booking_approval_required"] is True
    assert merged["booking_workflow"] == original["booking_workflow"]
    assert update["completion_mode"] == "friendly_conversation"
    assert update["citations"] == []


def test_friendly_response_language_and_active_course_are_deterministic() -> None:
    state = {
        "question": "What can you do?",
        "course": "Deep Learning",
        "response_language": "en",
    }
    first = friendly_conversation_node(state)
    second = friendly_conversation_node(state)
    assert first == second
    assert "Deep Learning" in first["answer"]

    arabic = friendly_conversation_node(
        {"question": "شكرا", "response_language": "auto"}
    )
    assert any("\u0600" <= character <= "\u06ff" for character in arabic["answer"])


def test_pure_small_talk_skips_supervisor_models_tools_and_side_effects() -> None:
    async def forbidden_router(_: dict[str, Any]) -> str:
        raise AssertionError("small talk must not call the supervisor")

    def forbidden_tools() -> Any:
        raise AssertionError("small talk must not load MCP or provider tools")

    graph = build_coursepilot_agent_graph(
        supervisor_router=forbidden_router,
        mcp_tool_loader=forbidden_tools,
        scheduling_mcp_tool_loader=forbidden_tools,
        enable_input_classifier=False,
        enable_intent_classifier_shadow=False,
        enable_evidence_auditor=False,
        enable_conversation_memory=False,
    )
    result = run(graph.ainvoke({"question": "Hello there!"}))

    names = [item.get("name") for item in result["activity"]]
    assert names == ["input_guard", "friendly_conversation", "output_guard"]
    assert result["completion_mode"] == "friendly_conversation"
    assert result["citations"] == []
    assert result["retrieval_attempted_this_turn"] is False
    assert result.get("booking_result") is None
    assert result.get("tutor_options") is None or result.get("tutor_options") == []


def test_natural_capability_question_uses_friendly_boundary() -> None:
    detection = detect_friendly_intent(
        "Hello CoursePilot, briefly tell me what kinds of study help you can "
        "provide in this course."
    )

    assert detection is not None
    assert detection.intent == "capability_help"


@pytest.mark.parametrize(
    "message",
    [
        "Hi, explain convolution using my Signals and Systems lectures.",
        "Thanks, now generate exercises about normalization.",
        "I want to book a tutoring session about Z-transform.",
        "confirm",
        "cancel",
    ],
)
def test_non_pure_messages_continue_to_existing_supervisor(message: str) -> None:
    router = RecordingRouter()
    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        enable_input_classifier=False,
        enable_intent_classifier_shadow=False,
        enable_evidence_auditor=False,
        enable_conversation_memory=False,
    )
    result = run(graph.ainvoke({"question": message}))
    assert len(router.calls) == 1
    assert all(
        item.get("name") != "friendly_conversation"
        for item in result["activity"]
    )


def test_api_and_streamlit_allow_only_safe_friendly_activity() -> None:
    raw = {
        "type": "agent",
        "name": "friendly_conversation",
        "prompt": "must not escape",
        "secret": "must not escape",
    }
    api_events = _safe_activity([raw])
    assert [event.model_dump(exclude_none=True) for event in api_events] == [
        {"type": "agent", "name": "friendly_conversation"}
    ]
    frontend_events = sanitize_activity([raw])
    assert frontend_events == [
        {"type": "agent", "name": "friendly_conversation"}
    ]
    assert format_activity_event(frontend_events[0]) == "→ Friendly conversation"
