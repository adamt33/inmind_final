"""Speech input adapters for CoursePilot."""

from app.speech.transcription import (
    FasterWhisperTranscriber,
    SpeechTranscriber,
    SpeechTranscriptionError,
    TranscriptionResult,
)

__all__ = [
    "FasterWhisperTranscriber",
    "SpeechTranscriber",
    "SpeechTranscriptionError",
    "TranscriptionResult",
]
