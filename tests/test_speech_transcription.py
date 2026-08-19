"""Focused tests for the bounded speech-to-text input adapter."""

from __future__ import annotations

import io
import sys
import types
import wave
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.chat_api import MAX_SPEECH_AUDIO_BYTES, create_chat_app
from app.speech.transcription import (
    FasterWhisperTranscriber,
    SpeechTranscriptionError,
    TranscriptionResult,
)


def wav_bytes(
    *,
    duration_seconds: float = 0.05,
    sample_rate: int = 16_000,
    sample: bytes = b"\x02\x00",
) -> bytes:
    frame_count = int(duration_seconds * sample_rate)
    target = io.BytesIO()
    with wave.open(target, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(sample_rate)
        recording.writeframes(sample * frame_count)
    return target.getvalue()


@dataclass
class FakeTranscriber:
    result: TranscriptionResult | None = None
    error: Exception | None = None
    calls: list[bytes] = field(default_factory=list)
    languages: list[str | None] = field(default_factory=list)

    def transcribe(
        self,
        wav_audio: bytes,
        *,
        language: str | None = None,
    ) -> TranscriptionResult:
        self.calls.append(wav_audio)
        self.languages.append(language)
        if self.error is not None:
            raise self.error
        return self.result or TranscriptionResult("Explain pooling.", "en")


class CountingGraph:
    checkpointer = None

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, *_: Any, **__: Any) -> dict[str, Any]:
        self.calls += 1
        return {
            "answer": "Safe text answer.",
            "citations": [],
            "activity": [],
            "status": "answered",
        }


def post_wav(
    client: TestClient,
    value: bytes,
    *,
    content_type: str = "audio/wav",
    language_hint: str | None = None,
) -> Any:
    data = (
        {"language_hint": language_hint}
        if language_hint is not None
        else None
    )
    return client.post(
        "/speech/transcribe",
        data=data,
        files={"audio": ("recording.wav", value, content_type)},
    )


def test_valid_wav_uses_fake_transcriber_and_returns_safe_fields() -> None:
    audio = wav_bytes()
    transcriber = FakeTranscriber(
        TranscriptionResult("  Explain   pooling.  ", "EN")
    )
    graph = CountingGraph()
    api = create_chat_app(graph=graph, speech_transcriber=transcriber)

    with TestClient(api) as client:
        response = post_wav(client, audio)

    assert response.status_code == 200
    assert response.json() == {
        "transcript": "Explain pooling.",
        "language": "en",
    }
    assert transcriber.calls == [audio]
    assert transcriber.languages == [None]
    assert graph.calls == 0
    assert "RIFF" not in response.text


@pytest.mark.parametrize(
    ("audio", "content_type", "expected_status"),
    [
        pytest.param(b"", "audio/wav", 422, id="empty"),
        pytest.param(
            b"not-a-wave-file",
            "audio/wav",
            422,
            id="malformed",
        ),
        pytest.param(
            wav_bytes(sample=b"\x00\x00"),
            "audio/wav",
            422,
            id="silent",
        ),
        pytest.param(wav_bytes(), "audio/mpeg", 415, id="unsupported-mime"),
        pytest.param(
            b"x" * (MAX_SPEECH_AUDIO_BYTES + 1),
            "audio/wav",
            413,
            id="oversized",
        ),
        pytest.param(
            wav_bytes(duration_seconds=121, sample_rate=8_000),
            "audio/wav",
            413,
            id="over-duration",
        ),
    ],
)
def test_invalid_audio_is_rejected_before_transcription(
    audio: bytes,
    content_type: str,
    expected_status: int,
) -> None:
    transcriber = FakeTranscriber()
    api = create_chat_app(
        graph=CountingGraph(),
        speech_transcriber=transcriber,
    )

    with TestClient(api) as client:
        response = post_wav(client, audio, content_type=content_type)

    assert response.status_code == expected_status
    assert transcriber.calls == []
    assert transcriber.languages == []


@pytest.mark.parametrize(
    ("language_hint", "expected_language"),
    [
        pytest.param(None, None, id="default-auto"),
        pytest.param("auto", None, id="explicit-auto"),
        pytest.param("en", "en", id="english"),
        pytest.param("ar", "ar", id="arabic"),
    ],
)
def test_language_hint_is_allowlisted_and_passed_to_transcriber(
    language_hint: str | None,
    expected_language: str | None,
) -> None:
    transcriber = FakeTranscriber()
    api = create_chat_app(
        graph=CountingGraph(),
        speech_transcriber=transcriber,
    )

    with TestClient(api) as client:
        response = post_wav(
            client,
            wav_bytes(),
            language_hint=language_hint,
        )

    assert response.status_code == 200
    assert transcriber.languages == [expected_language]


def test_invalid_language_hint_is_rejected_before_transcription() -> None:
    transcriber = FakeTranscriber()
    api = create_chat_app(
        graph=CountingGraph(),
        speech_transcriber=transcriber,
    )

    with TestClient(api) as client:
        response = post_wav(
            client,
            wav_bytes(),
            language_hint="arbitrary-language",
        )

    assert response.status_code == 422
    assert response.json() == {"detail": "Unsupported speech language hint."}
    assert transcriber.calls == []
    assert transcriber.languages == []


def test_transcription_failure_is_sanitized_and_never_invokes_chat() -> None:
    graph = CountingGraph()
    transcriber = FakeTranscriber(
        error=RuntimeError("provider path C:/private/model and secret-token")
    )
    api = create_chat_app(graph=graph, speech_transcriber=transcriber)

    with TestClient(api) as client:
        response = post_wav(client, wav_bytes())

    assert response.status_code == 503
    assert response.json() == {
        "detail": "CoursePilot could not transcribe this recording."
    }
    assert "private" not in response.text
    assert "secret-token" not in response.text
    assert graph.calls == 0


def test_raw_audio_never_enters_chat_response_or_thread_history() -> None:
    class HistoryGraph:
        checkpointer = object()

        def __init__(self) -> None:
            self.messages: list[Any] = []

        async def ainvoke(
            self,
            state: dict[str, Any],
            *_: Any,
            **__: Any,
        ) -> dict[str, Any]:
            transcript = str(state["question"])
            self.messages = [
                HumanMessage(content=transcript),
                AIMessage(content="Safe text answer."),
            ]
            return {
                "answer": "Safe text answer.",
                "citations": [],
                "activity": [],
                "status": "answered",
            }

        async def aget_state(self, *_: Any, **__: Any) -> Any:
            return SimpleNamespace(values={"messages": self.messages})

    audio = bytearray(wav_bytes())
    marker = b"PRIVATE-AUDIO-MARKER"
    audio[-len(marker) :] = marker
    api = create_chat_app(
        graph=HistoryGraph(),
        speech_transcriber=FakeTranscriber(
            TranscriptionResult("Explain pooling.", "en")
        ),
    )

    with TestClient(api) as client:
        transcription = post_wav(client, bytes(audio))
        chat = client.post(
            "/chat",
            json={
                "message": transcription.json()["transcript"],
                "thread_id": "voice-thread",
            },
        )
        history = client.get("/threads/voice-thread/messages")

    assert transcription.status_code == chat.status_code == history.status_code == 200
    assert history.json()["messages"] == [
        {"role": "user", "content": "Explain pooling."},
        {"role": "assistant", "content": "Safe text answer."},
    ]
    for response in (transcription, chat, history):
        assert marker.decode() not in response.text
        assert "C:/" not in response.text


def test_text_chat_never_initializes_the_default_speech_model() -> None:
    graph = CountingGraph()
    api = create_chat_app(graph=graph)
    transcriber = api.state.speech_transcriber

    assert isinstance(transcriber, FasterWhisperTranscriber)
    assert transcriber.model_loaded is False
    with TestClient(api) as client:
        response = client.post("/chat", json={"message": "Explain pooling."})

    assert response.status_code == 200
    assert graph.calls == 1
    assert transcriber.model_loaded is False


def test_faster_whisper_model_is_loaded_once_and_reused(monkeypatch: Any) -> None:
    models: list[Any] = []
    transcription_languages: list[str | None] = []

    class Segment:
        text = "  Explain pooling. "

    class Information:
        language = "en"

    class FakeWhisperModel:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            models.append((args, kwargs, self))

        def transcribe(
            self,
            source: Any,
            *,
            language: str | None = None,
        ) -> tuple[list[Segment], Information]:
            assert source.read(4) == b"RIFF"
            transcription_languages.append(language)
            return [Segment()], Information()

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisperModel),
    )
    transcriber = FasterWhisperTranscriber()

    assert transcriber.model_loaded is False
    first = transcriber.transcribe(b"RIFF-one")
    second = transcriber.transcribe(b"RIFF-two", language="en")
    third = transcriber.transcribe(b"RIFF-three", language="ar")

    assert first == second == third == TranscriptionResult(
        "Explain pooling.", "en"
    )
    assert len(models) == 1
    assert transcription_languages == [None, "en", "ar"]
    args, kwargs, _ = models[0]
    assert args == ("small",)
    assert kwargs == {"device": "cpu", "compute_type": "int8"}
    assert transcriber.model_loaded is True


def test_provider_errors_are_never_preserved_by_transcriber(
    monkeypatch: Any,
) -> None:
    class FailingWhisperModel:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def transcribe(
            self,
            _: Any,
            *,
            language: str | None = None,
        ) -> Any:
            raise RuntimeError("C:/private/model secret-provider-detail")

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FailingWhisperModel),
    )

    with pytest.raises(
        SpeechTranscriptionError,
        match="failed safely",
    ) as raised:
        FasterWhisperTranscriber().transcribe(b"RIFF")

    assert "private" not in str(raised.value)
    assert "secret-provider-detail" not in str(raised.value)
