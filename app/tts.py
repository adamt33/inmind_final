"""Small in-memory text-to-speech adapters for public CoursePilot text."""

from __future__ import annotations

import base64
import io
import re
import wave
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from google import genai

from app.core.config import Settings, get_settings


GEMINI_TTS_MODEL = "gemini-3.1-flash-tts-preview"
GEMINI_TTS_VOICE = "Kore"
TTS_SAMPLE_RATE = 24_000
TTS_CHANNELS = 1
TTS_SAMPLE_WIDTH = 2
MAX_TTS_QUESTION_CHARACTERS = 5_000
MAX_TTS_ANSWER_CHARACTERS = 8_000
SUPPORTED_TTS_LANGUAGES = frozenset({"auto", "en", "ar"})

_SECTION_TO_OMIT = re.compile(
    r"(?im)^\s{0,3}(?:#{1,6}\s*)?"
    r"(?:sources?|how\s+coursepilot\s+handled\s+this)\s*:?[ \t]*$"
)
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_SOURCE_MARKER = re.compile(r"\[(?:S\d+)(?:\s*[,;]\s*S\d+)*\]", re.I)
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_LIST_PREFIX = re.compile(r"(?m)^\s*(?:[-+*]|\d+[.)])\s+")
_HEADING_PREFIX = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BLOCKQUOTE_PREFIX = re.compile(r"(?m)^\s*>\s?")
_EMPHASIS = re.compile(r"(?<!\w)([*_])([^*_\n]+)\1(?!\w)")
_WHITESPACE = re.compile(r"\s+")


class SpeechSynthesisError(RuntimeError):
    """Raised when question speech cannot be produced safely."""


@runtime_checkable
class QuestionSpeechSynthesizer(Protocol):
    """Narrow injectable interface for question-only speech synthesis."""

    def synthesize_question(self, question_text: str) -> bytes:
        """Return an in-memory PCM WAV rendering of the supplied question."""


@runtime_checkable
class AnswerSpeechSynthesizer(Protocol):
    """Narrow injectable interface for sanitized public-answer speech."""

    def synthesize_answer(
        self,
        answer_text: str,
        *,
        language: str = "auto",
    ) -> bytes:
        """Return an in-memory PCM WAV rendering of one public answer."""


def prepare_spoken_answer(value: str) -> str:
    """Convert public answer Markdown to bounded speech text deterministically.

    Sources, UI activity, citation markers, links, images and URLs are omitted.
    Mathematical content is retained rather than guessed or rewritten.
    """

    if not isinstance(value, str) or not value.strip():
        raise SpeechSynthesisError("The assistant answer is unavailable.")
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    omitted_section = _SECTION_TO_OMIT.search(text)
    if omitted_section is not None:
        text = text[: omitted_section.start()]
    text = _MARKDOWN_IMAGE.sub(" ", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _SOURCE_MARKER.sub(" ", text)
    text = _URL.sub(" ", text)
    text = text.replace("```", " ").replace("`", " ")
    text = _HEADING_PREFIX.sub("", text)
    text = _LIST_PREFIX.sub("", text)
    text = _BLOCKQUOTE_PREFIX.sub("", text)
    text = text.replace("**", "").replace("__", "")
    text = _EMPHASIS.sub(r"\2", text)
    text = text.replace("~~", "")
    text = _WHITESPACE.sub(" ", text).strip()
    if not text:
        raise SpeechSynthesisError("The assistant answer has no speakable text.")
    if len(text) > MAX_TTS_ANSWER_CHARACTERS:
        raise SpeechSynthesisError("The assistant answer is too long for speech.")
    return text


def pcm_to_wav(
    pcm_audio: bytes,
    *,
    channels: int = TTS_CHANNELS,
    sample_rate: int = TTS_SAMPLE_RATE,
    sample_width: int = TTS_SAMPLE_WIDTH,
) -> bytes:
    """Wrap raw PCM from Gemini in a standards-compliant in-memory WAV."""

    if not pcm_audio or len(pcm_audio) % sample_width:
        raise SpeechSynthesisError("Question speech returned invalid audio.")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_audio)
    return buffer.getvalue()


class _GeminiSpeechSynthesizer:
    """Shared lazy Google GenAI audio boundary for question and answer speech."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client_factory: Callable[..., Any] = genai.Client,
    ) -> None:
        self.settings = settings or get_settings()
        self._client_factory = client_factory

    def _synthesize_audio(self, input_text: str, *, kind: str) -> bytes:
        api_key = self.settings.get_gemini_api_key()
        label = kind.capitalize()
        if not api_key.strip():
            raise SpeechSynthesisError(f"{label} speech is not configured.")

        client: Any | None = None
        try:
            client = self._client_factory(api_key=api_key)
            interaction = client.interactions.create(
                model=GEMINI_TTS_MODEL,
                input=input_text,
                response_format={"type": "audio"},
                generation_config={
                    "speech_config": [{"voice": GEMINI_TTS_VOICE}]
                },
            )
            output_audio = getattr(interaction, "output_audio", None)
            encoded_audio = getattr(output_audio, "data", None)
            if not isinstance(encoded_audio, str) or not encoded_audio:
                raise SpeechSynthesisError(
                    f"{label} speech returned no audio."
                )
            try:
                pcm_audio = base64.b64decode(encoded_audio, validate=True)
            except (ValueError, TypeError) as error:
                raise SpeechSynthesisError(
                    f"{label} speech returned invalid audio."
                ) from error
            return pcm_to_wav(pcm_audio)
        except SpeechSynthesisError:
            raise
        except Exception:
            raise SpeechSynthesisError(
                f"CoursePilot could not synthesize this {kind} safely."
            ) from None
        finally:
            if client is not None:
                close = getattr(client, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass


class GeminiQuestionSpeechSynthesizer(_GeminiSpeechSynthesizer):
    """Generate one professional spoken question with Gemini's TTS API."""

    def synthesize_question(self, question_text: str) -> bytes:
        """Synthesize the exact current question without persisting any audio."""

        if not isinstance(question_text, str) or not question_text.strip():
            raise SpeechSynthesisError("The current exam question is unavailable.")
        if len(question_text) > MAX_TTS_QUESTION_CHARACTERS:
            raise SpeechSynthesisError("The current exam question is too long.")
        return self._synthesize_audio(
            "Read the following oral-examination question exactly as "
            "written. Use a clear, professional educator voice at a "
            "moderate pace. Do not add, remove, translate, or answer "
            "anything.\n\n"
            f"{question_text}",
            kind="question",
        )


class GeminiAnswerSpeechSynthesizer(_GeminiSpeechSynthesizer):
    """Generate one spoken public answer using the existing Gemini TTS provider."""

    def synthesize_answer(
        self,
        answer_text: str,
        *,
        language: str = "auto",
    ) -> bytes:
        """Synthesize sanitized answer text without retaining any audio."""

        if language not in SUPPORTED_TTS_LANGUAGES:
            raise SpeechSynthesisError("The speech language is unsupported.")
        spoken_text = prepare_spoken_answer(answer_text)
        language_instruction = {
            "auto": "Use the language in which the answer is written.",
            "en": "Read the answer naturally in English.",
            "ar": "Read the answer naturally in Arabic.",
        }[language]

        return self._synthesize_audio(
            "Read the following CoursePilot answer exactly as written. "
            "Use a clear, professional educator voice at a moderate "
            "pace. Do not add, remove, translate, explain, or answer "
            "anything. "
            f"{language_instruction}\n\n{spoken_text}",
            kind="answer",
        )
