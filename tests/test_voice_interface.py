"""Focused deterministic tests for the main-chat voice vertical slice."""

from __future__ import annotations

import io
import json
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.chat_api import create_chat_app
from app.speech.transcription import TranscriptionResult
from app.streamlit_client import (
    NEW_VOICE_THREAD_KEY,
    SpeechSynthesisUnavailable,
    clear_voice_transcript,
    remember_voice_audio,
    remember_voice_transcript,
    restore_chat_thread,
    select_tts_language,
    start_new_chat,
    synthesize_answer_audio,
    voice_audio_for_answer,
    voice_transcript_for_thread,
)
from app.tts import SpeechSynthesisError, prepare_spoken_answer


def _wav_bytes(*, sample: bytes = b"\x04\x00") -> bytes:
    target = io.BytesIO()
    with wave.open(target, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(16_000)
        recording.writeframes(sample * 800)
    return target.getvalue()


@dataclass
class FakeTranscriber:
    calls: list[tuple[bytes, str | None]] = field(default_factory=list)

    def transcribe(
        self,
        wav_audio: bytes,
        *,
        language: str | None = None,
    ) -> TranscriptionResult:
        self.calls.append((wav_audio, language))
        return TranscriptionResult(
            "Explain the inverse Z-transform.",
            "en",
        )


@dataclass
class FakeAnswerSynthesizer:
    wav_audio: bytes = field(default_factory=_wav_bytes)
    calls: list[tuple[str, str]] = field(default_factory=list)
    error: Exception | None = None

    def synthesize_answer(
        self,
        answer_text: str,
        *,
        language: str = "auto",
    ) -> bytes:
        self.calls.append((answer_text, language))
        if self.error is not None:
            raise self.error
        return self.wav_audio


class FakeGraph:
    checkpointer = None

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(
        self,
        state: dict[str, Any],
        *_: Any,
        **__: Any,
    ) -> dict[str, Any]:
        self.calls.append(dict(state))
        return {
            "answer": (
                "## Inverse Z-transform\n"
                "It recovers the sequence from $X(z)$ [S1].\n\n"
                "## Sources\n- private lecture URL https://example.test/source"
            ),
            "citations": [],
            "activity": [],
            "status": "answered",
        }


def _chat_json(*, answer: str = "Grounded answer [S1].") -> dict[str, Any]:
    return {
        "thread_id": "voice-thread",
        "answer": answer,
        "citations": [],
        "activity": [],
        "status": "answered",
        "approval_required": False,
    }


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def test_spoken_text_omits_markdown_sources_citations_urls_and_activity() -> None:
    spoken = prepare_spoken_answer(
        "# Pooling\n"
        "**Pooling** reduces dimensions [S1] and preserves $x[n]$. "
        "See [lecture](https://example.test/page).\n\n"
        "## Sources\n"
        "- https://example.test/private\n\n"
        "## How CoursePilot handled this\nHidden activity"
    )

    assert spoken == "Pooling Pooling reduces dimensions and preserves $x[n]$. See lecture."
    assert "[S1]" not in spoken
    assert "http" not in spoken
    assert "Sources" not in spoken
    assert "handled" not in spoken


def test_synthesis_endpoint_returns_browser_wav_and_sanitizes_input() -> None:
    synthesizer = FakeAnswerSynthesizer()
    api = create_chat_app(
        graph=FakeGraph(),
        answer_speech_synthesizer=synthesizer,
    )

    with TestClient(api) as client:
        response = client.post(
            "/speech/synthesize",
            json={
                "text": "**Answer** [S1].\n\n## Sources\n- secret URL https://x.test",
                "language": "en",
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.headers["cache-control"] == "no-store"
    assert response.content == synthesizer.wav_audio
    assert synthesizer.calls == [("Answer .", "en")]
    assert "secret" not in response.text


def test_synthesis_failure_is_safe_and_text_chat_remains_independent() -> None:
    graph = FakeGraph()
    synthesizer = FakeAnswerSynthesizer(
        error=RuntimeError("secret-key C:/private/provider")
    )
    api = create_chat_app(
        graph=graph,
        answer_speech_synthesizer=synthesizer,
    )

    with TestClient(api) as client:
        chat = client.post("/chat", json={"message": "Explain pooling."})
        speech = client.post(
            "/speech/synthesize",
            json={"text": chat.json()["answer"]},
        )

    assert chat.status_code == 200
    assert speech.status_code == 503
    assert speech.json() == {
        "detail": "CoursePilot could not synthesize this answer safely."
    }
    assert "secret-key" not in speech.text
    assert "private" not in speech.text
    assert len(graph.calls) == 1


def test_voice_state_is_per_thread_and_restoration_never_regenerates_audio() -> None:
    session: dict[str, Any] = {
        "thread_id": "thread-a",
        "messages": [],
        "voice_thread_states": {},
    }
    remember_voice_transcript(
        session,
        thread_id="thread-a",
        transcript="  Reviewed   question ",
        language="en",
    )
    remember_voice_transcript(
        session,
        thread_id="thread-b",
        transcript="Arabic question",
        language="ar",
    )
    remember_voice_audio(
        session,
        thread_id="thread-a",
        answer="Stored answer",
        wav_audio=_wav_bytes(),
    )

    assert voice_transcript_for_thread(session, thread_id="thread-a") == {
        "transcript": "Reviewed question",
        "language": "en",
    }
    clear_voice_transcript(session, thread_id="thread-a")
    assert voice_transcript_for_thread(session, thread_id="thread-a") is None
    assert voice_transcript_for_thread(session, thread_id="thread-b") is not None
    restore_chat_thread(
        session,
        thread_id="thread-a",
        messages=[{"role": "assistant", "content": "Stored answer"}],
    )
    assert session["messages"][0]["voice_audio"] == _wav_bytes()
    assert voice_audio_for_answer(
        session,
        thread_id="thread-a",
        answer="Unknown answer",
    ) is None


def test_new_chat_clears_only_unsent_new_thread_voice_state() -> None:
    session: dict[str, Any] = {
        "thread_id": "old-thread",
        "messages": [{"role": "user", "content": "old"}],
        "booking_resume_in_progress": False,
        "voice_thread_states": {
            NEW_VOICE_THREAD_KEY: {"transcript": "unsent"},
            "old-thread": {"transcript": "preserved"},
        },
    }

    start_new_chat(session)

    assert NEW_VOICE_THREAD_KEY not in session["voice_thread_states"]
    assert session["voice_thread_states"]["old-thread"] == {
        "transcript": "preserved"
    }


def test_tts_language_selection_does_not_change_chat_language() -> None:
    assert select_tts_language(detected_language="ar") == "ar"
    assert select_tts_language(detected_language="en") == "en"
    assert select_tts_language(detected_language="fr") == "auto"


def test_client_rejects_invalid_speech_response_without_exposing_body() -> None:
    def invalid(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"detail": "secret provider path C:/private"},
        )

    with httpx.Client(transport=httpx.MockTransport(invalid)) as client:
        with pytest.raises(SpeechSynthesisUnavailable) as raised:
            synthesize_answer_audio(
                client,
                api_url="http://127.0.0.1:8000",
                answer="Safe answer",
            )

    assert "secret" not in str(raised.value)
    assert "private" not in str(raised.value)


def test_deterministic_fastapi_voice_turn_executes_each_boundary_once() -> None:
    audio = _wav_bytes()
    transcriber = FakeTranscriber()
    synthesizer = FakeAnswerSynthesizer()
    graph = FakeGraph()
    api = create_chat_app(
        graph=graph,
        speech_transcriber=transcriber,
        answer_speech_synthesizer=synthesizer,
    )

    with TestClient(api) as client:
        transcription = client.post(
            "/speech/transcribe",
            data={"language_hint": "auto"},
            files={"audio": ("voice.wav", audio, "audio/wav")},
        )
        reviewed = transcription.json()["transcript"].replace(
            "inverse", "inverse discrete-time"
        )
        chat = client.post(
            "/chat",
            json={
                "message": reviewed,
                "thread_id": "voice-thread",
                "course": "Signals and Systems",
            },
        )
        speech = client.post(
            "/speech/synthesize",
            json={"text": chat.json()["answer"], "language": "en"},
        )

    assert transcription.status_code == chat.status_code == speech.status_code == 200
    assert transcriber.calls == [(audio, None)]
    assert len(graph.calls) == 1
    assert graph.calls[0]["question"] == reviewed
    assert len(synthesizer.calls) == 1
    assert speech.content.startswith(b"RIFF")


def test_streamlit_reviewed_voice_turn_calls_chat_and_tts_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.Client
    calls: dict[str, list[dict[str, Any]]] = {"chat": [], "tts": []}
    wav_audio = _wav_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Deep Learning",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.method == "POST" and request.url.path == "/chat":
            calls["chat"].append(json.loads(request.content))
            return httpx.Response(200, json=_chat_json())
        if request.method == "POST" and request.url.path == "/speech/synthesize":
            calls["tts"].append(json.loads(request.content))
            return httpx.Response(
                200,
                content=wav_audio,
                headers={"content-type": "audio/wav"},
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
    app.session_state["voice_thread_states"] = {
        NEW_VOICE_THREAD_KEY: {
            "transcript": "Explain inverse Z-transform.",
            "language": "en",
        }
    }
    app.session_state["active_course"] = "Signals and Systems"
    app.session_state["course_status"] = "valid"
    app.run()

    assert calls == {"chat": [], "tts": []}
    editor = next(
        item for item in app.text_area if item.label == "Editable voice transcript"
    )
    editor.set_value("Explain the inverse Z-transform.")
    _button(app, "Send voice question").click().run()

    assert calls["chat"] == [
        {
            "message": "Explain the inverse Z-transform.",
            "course": "Signals and Systems",
        }
    ]
    assert calls["tts"] == [
        {"text": "Grounded answer [S1].", "language": "en"}
    ]
    assert app.session_state["thread_id"] == "voice-thread"
    assistant = next(
        item
        for item in app.session_state["messages"]
        if item.get("role") == "assistant"
    )
    assert assistant["voice_audio"] == wav_audio

    app.run()
    assert len(calls["chat"]) == len(calls["tts"]) == 1
    assistant = next(
        item
        for item in app.session_state["messages"]
        if item.get("role") == "assistant"
    )
    assert assistant["voice_audio"] == wav_audio


@pytest.mark.parametrize("decision", ["confirm", "cancel"])
def test_reviewed_voice_booking_decision_uses_resume_only_once(
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
) -> None:
    real_client = httpx.Client
    calls: dict[str, list[dict[str, Any]]] = {
        "chat": [],
        "resume": [],
        "tts": [],
    }
    wav_audio = _wav_bytes()
    workflow = {
        "tutor_display_name": "Tutor Ada",
        "course": "Deep Learning",
        "topic": "pooling",
        "start_time": "2026-08-10T14:00:00+00:00",
        "end_time": "2026-08-10T15:00:00+00:00",
        "timezone": "Asia/Beirut",
        "confirmation_email": "student@example.test",
        "status": "approval_required",
        "email_delivery_status": "not_sent",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Deep Learning"}]}
            )
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Deep Learning",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.url.path == "/chat":
            calls["chat"].append(json.loads(request.content))
            return httpx.Response(500)
        if request.url.path == "/chat/booking-resume":
            calls["resume"].append(json.loads(request.content))
            return httpx.Response(
                200,
                json=_chat_json(answer=f"Booking {decision}ed safely."),
            )
        if request.url.path == "/speech/synthesize":
            calls["tts"].append(json.loads(request.content))
            return httpx.Response(
                200,
                content=wav_audio,
                headers={"content-type": "audio/wav"},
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
    app.session_state["thread_id"] = "voice-thread"
    app.session_state["active_course"] = "Deep Learning"
    app.session_state["course_status"] = "valid"
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Review this booking. Type confirm or cancel.",
            "status": "approval_required",
            "approval_required": True,
            "booking_workflow": workflow,
        }
    ]
    app.session_state["pending_booking_approvals"] = {
        "voice-thread": {
            "thread_id": "voice-thread",
            "action": "booking_confirmation",
            "summary": workflow,
            "state": "pending",
        }
    }
    app.session_state["voice_thread_states"] = {
        "voice-thread": {"transcript": decision, "language": "en"}
    }
    app.run()

    _button(app, "Send voice question").click().run()

    assert calls["chat"] == []
    assert calls["resume"] == [
        {"thread_id": "voice-thread", "decision": decision}
    ]
    assert len(calls["tts"]) == 1
    assert [
        item["content"]
        for item in app.session_state["messages"]
        if item.get("role") == "user"
    ] == [decision]


def test_pending_booking_academic_voice_detour_preserves_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.Client
    calls = {"chat": 0, "resume": 0, "tts": 0}
    workflow = {
        "tutor_display_name": "Tutor Ada",
        "course": "Signals and Systems",
        "topic": "Z-transform",
        "start_time": "2026-08-10T14:00:00+00:00",
        "end_time": "2026-08-10T15:00:00+00:00",
        "timezone": "Asia/Beirut",
        "confirmation_email": "student@example.test",
        "status": "approval_required",
        "email_delivery_status": "not_sent",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Signals and Systems"}]}
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(200, json={"enabled": False, "course": "Signals and Systems", "selection": "explicit_exam_ui_mode"})
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Deep Learning",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.url.path == "/chat":
            calls["chat"] += 1
            body = json.loads(request.content)
            assert body["thread_id"] == "voice-thread"
            return httpx.Response(200, json=_chat_json(answer="Grounded detour [S1]."))
        if request.url.path == "/chat/booking-resume":
            calls["resume"] += 1
            return httpx.Response(500)
        if request.url.path == "/speech/synthesize":
            calls["tts"] += 1
            return httpx.Response(
                200,
                content=_wav_bytes(),
                headers={"content-type": "audio/wav"},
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
    app.session_state["thread_id"] = "voice-thread"
    app.session_state["active_course"] = "Signals and Systems"
    app.session_state["course_status"] = "valid"
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Review this booking.",
            "status": "approval_required",
            "approval_required": True,
            "booking_workflow": workflow,
        }
    ]
    app.session_state["pending_booking_approvals"] = {
        "voice-thread": {
            "thread_id": "voice-thread",
            "action": "booking_confirmation",
            "summary": workflow,
            "state": "pending",
        }
    }
    app.session_state["voice_thread_states"] = {
        "voice-thread": {
            "transcript": "Explain the Z-transform more simply.",
            "language": "en",
        }
    }
    app.run()

    _button(app, "Send voice question").click().run()

    assert calls == {"chat": 1, "resume": 0, "tts": 1}
    assert app.session_state["pending_booking_approvals"]["voice-thread"][
        "state"
    ] == "pending"


def test_ambiguous_reviewed_voice_approval_has_no_side_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.Client
    unexpected: list[str] = []
    workflow = {
        "tutor_display_name": "Tutor Ada",
        "course": "Deep Learning",
        "topic": "pooling",
        "start_time": "2026-08-10T14:00:00+00:00",
        "end_time": "2026-08-10T15:00:00+00:00",
        "timezone": "Asia/Beirut",
        "confirmation_email": "student@example.test",
        "status": "approval_required",
        "email_delivery_status": "not_sent",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Deep Learning"}]}
            )
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Deep Learning",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        unexpected.append(request.url.path)
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.session_state["thread_id"] = "voice-thread"
    app.session_state["active_course"] = "Deep Learning"
    app.session_state["course_status"] = "valid"
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Review this booking.",
            "status": "approval_required",
            "approval_required": True,
            "booking_workflow": workflow,
        }
    ]
    app.session_state["pending_booking_approvals"] = {
        "voice-thread": {
            "thread_id": "voice-thread",
            "action": "booking_confirmation",
            "summary": workflow,
            "state": "pending",
        }
    }
    app.session_state["voice_thread_states"] = {
        "voice-thread": {"transcript": "maybe", "language": "en"}
    }
    app.run()
    _button(app, "Send voice question").click().run()

    assert unexpected == []
    assert app.session_state["pending_booking_approvals"]["voice-thread"][
        "state"
    ] == "pending"
    assert "I did not change the booking" in app.session_state["messages"][-1][
        "content"
    ]


def test_streamlit_tts_failure_preserves_complete_text_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.Client
    calls = {"chat": 0, "tts": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200, json={"courses": [{"name": "Deep Learning"}]}
            )
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Deep Learning",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.url.path == "/chat":
            calls["chat"] += 1
            return httpx.Response(
                200,
                json=_chat_json(answer="Complete grounded text answer [S1]."),
            )
        if request.url.path == "/speech/synthesize":
            calls["tts"] += 1
            return httpx.Response(
                503,
                json={"detail": "private provider failure C:/secret"},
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
    app.session_state["voice_thread_states"] = {
        NEW_VOICE_THREAD_KEY: {
            "transcript": "Explain pooling.",
            "language": "en",
        }
    }
    app.session_state["active_course"] = "Deep Learning"
    app.session_state["course_status"] = "valid"
    app.run()
    _button(app, "Send voice question").click().run()

    assert calls == {"chat": 1, "tts": 1}
    assistant = next(
        item
        for item in app.session_state["messages"]
        if item.get("role") == "assistant"
    )
    assert assistant["content"] == "Complete grounded text answer [S1]."
    assert "voice_audio" not in assistant
    assert all("private" not in error.value for error in app.error)
    assert all("secret" not in error.value for error in app.error)


def test_full_audio_to_reviewed_chat_to_tts_uses_real_fastapi_and_streamlit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio = _wav_bytes()
    transcriber = FakeTranscriber()
    synthesizer = FakeAnswerSynthesizer()
    graph = FakeGraph()
    api = create_chat_app(
        graph=graph,
        speech_transcriber=transcriber,
        answer_speech_synthesizer=synthesizer,
    )
    real_client = httpx.Client

    with TestClient(api) as backend:
        transcription = backend.post(
            "/speech/transcribe",
            data={"language_hint": "auto"},
            files={"audio": ("voice.wav", audio, "audio/wav")},
        )
        assert transcription.status_code == 200

        def handler(request: httpx.Request) -> httpx.Response:
            forwarded = backend.request(
                request.method,
                request.url.path,
                content=request.content,
                headers={
                    "content-type": request.headers.get("content-type", "")
                },
            )
            return httpx.Response(
                forwarded.status_code,
                content=forwarded.content,
                headers=dict(forwarded.headers),
            )

        transport = httpx.MockTransport(handler)

        def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
            kwargs.pop("transport", None)
            return real_client(*args, transport=transport, **kwargs)

        monkeypatch.setattr(httpx, "Client", client_factory)
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
            default_timeout=10,
        )
        app.session_state["voice_thread_states"] = {
            NEW_VOICE_THREAD_KEY: {
                "transcript": transcription.json()["transcript"],
                "language": transcription.json()["language"],
            }
        }
        app.session_state["active_course"] = "Signals and Systems"
        app.session_state["course_status"] = "valid"
        app.run()
        editor = next(
            item
            for item in app.text_area
            if item.label == "Editable voice transcript"
        )
        editor.set_value("Explain the inverse Z-transform using course evidence.")
        _button(app, "Send voice question").click().run()

    assert transcriber.calls == [(audio, None)]
    assert len(graph.calls) == 1
    assert graph.calls[0]["question"] == (
        "Explain the inverse Z-transform using course evidence."
    )
    assert len(synthesizer.calls) == 1
    assistant = next(
        item
        for item in app.session_state["messages"]
        if item.get("role") == "assistant"
    )
    assert assistant["voice_audio"] == synthesizer.wav_audio
