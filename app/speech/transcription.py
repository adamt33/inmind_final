"""Lazy local Faster-Whisper transcription for bounded WAV recordings."""

from __future__ import annotations

import io
import re
import threading
from dataclasses import dataclass
from typing import Any, Protocol

WHISPER_MODEL_SIZE = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

_LANGUAGE_CODE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")


class SpeechTranscriptionError(RuntimeError):
    """A safe transcription failure with no provider internals."""


@dataclass(frozen=True)
class TranscriptionResult:
    """The only transcription fields exposed to the chat input adapter."""

    transcript: str
    language: str | None = None


class SpeechTranscriber(Protocol):
    """Narrow injectable interface used by the speech endpoint."""

    def transcribe(
        self,
        wav_audio: bytes,
        *,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Return one cleaned transcript for validated in-memory WAV bytes."""


def _clean_transcript(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _safe_language(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    if not cleaned or not _LANGUAGE_CODE.fullmatch(cleaned):
        return None
    return cleaned.lower()


class FasterWhisperTranscriber:
    """Reuse one lazily loaded multilingual Faster-Whisper model."""

    def __init__(
        self,
        *,
        model_size: str = WHISPER_MODEL_SIZE,
        device: str = WHISPER_DEVICE,
        compute_type: str = WHISPER_COMPUTE_TYPE,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def model_loaded(self) -> bool:
        """Report local load state without exposing model paths or internals."""

        return self._model is not None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self._model_size,
                    device=self._device,
                    compute_type=self._compute_type,
                )
        return self._model

    def transcribe(
        self,
        wav_audio: bytes,
        *,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe validated WAV bytes without retaining audio or timestamps."""

        if language not in {None, "en", "ar"}:
            raise SpeechTranscriptionError(
                "Unsupported speech transcription language."
            )
        try:
            model = self._get_model()
            with self._inference_lock:
                segments, information = model.transcribe(
                    io.BytesIO(wav_audio),
                    language=language,
                )
                transcript = _clean_transcript(
                    " ".join(str(segment.text) for segment in segments)
                )
            if not transcript:
                raise SpeechTranscriptionError(
                    "Speech transcription returned no usable text."
                )
            return TranscriptionResult(
                transcript=transcript,
                language=_safe_language(getattr(information, "language", None)),
            )
        except SpeechTranscriptionError:
            raise
        except Exception:
            raise SpeechTranscriptionError(
                "Speech transcription failed safely."
            ) from None
