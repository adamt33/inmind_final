"""FastAPI wrapper for the process-local conversational CoursePilot graph."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import wave
from contextlib import asynccontextmanager, suppress
from typing import Any, AsyncIterator, Callable, Literal, Mapping
from uuid import uuid4
from uuid import UUID

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Path,
    Request,
    Response,
    UploadFile,
    status,
)
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.responses import StreamingResponse

from app.agents.graph import (
    build_coursepilot_agent_graph,
    invoke_coursepilot_agent,
)
from app.agents.guards import MAX_QUESTION_CHARACTERS
from app.intent_classifier_contract import CoursePilotIntent
from app.agents.session_planner import SessionPlan
from app.agents.session_planner import COURSE_ALIASES, normalize_session_course
from app.agents.concept_explainer import ConceptExplanation
from app.agents.exercise_generator import ExerciseSet
from app.agents.exam_generator import (
    build_production_exam_generator_service,
    ExamGenerationRejected,
    ExamGeneratorService,
    ExamGeneratorUnavailable,
)
from app.core.config import Settings, get_settings
from app.catalog import build_coursepilot_catalog
from app.exam_capabilities import public_exam_capabilities
from app.exam_contracts import (
    ExamArtifactMetadata,
    ExamCapabilitiesResponse,
    ExamGenerationApiRequest,
    ExamRequest,
)
from app.exam_artifacts import (
    AnswerKeyResponse,
    ExamGenerationResponse,
    StudentExamResponse,
)
from app.exam_repository import ExamArtifactNotFound, ExamPdfUnavailable
from app.mastery import MasteryRepository, MasteryStore
from app.mastery_api import router as mastery_router
from app.mongodb_persistence import (
    ChatThreadRepository,
    InMemoryChatThreadRepository,
    MongoPersistenceRuntime,
    PersistenceConfigurationError,
    PersistenceUnavailableError,
    create_mongodb_runtime,
)
from app.oral_exam import OralExamService
from app.oral_exam_api import router as oral_exam_router
from app.speech.transcription import (
    FasterWhisperTranscriber,
    SpeechTranscriber,
    SpeechTranscriptionError,
    TranscriptionResult,
)
from app.tts import (
    AnswerSpeechSynthesizer,
    GeminiAnswerSpeechSynthesizer,
    GeminiQuestionSpeechSynthesizer,
    QuestionSpeechSynthesizer,
    SpeechSynthesisError,
    prepare_spoken_answer,
)
from app.attachments import (
    AttachmentError,
    AttachmentMetadata,
    AttachmentRepository,
    InMemoryAttachmentRepository,
    MAX_ATTACHMENT_BYTES,
)
from app.observability import (
    NoOpObservability,
    Observability,
    create_observability,
    observe_current,
)

LOGGER = logging.getLogger(__name__)
THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
MAX_FILTER_CHARACTERS = 200
MAX_THREAD_TITLE_CHARACTERS = 48
MAX_SPEECH_AUDIO_BYTES = 10 * 1024 * 1024
MAX_SPEECH_DURATION_SECONDS = 120.0
CHAT_STREAM_TIMEOUT_SECONDS = 180.0
CHAT_STREAM_DISCONNECT_POLL_SECONDS = 0.1
SPEECH_SYNTHESIS_TIMEOUT_SECONDS = 90.0
SUPPORTED_WAV_CONTENT_TYPES = frozenset(
    {"audio/wav", "audio/x-wav", "audio/wave"}
)
SPEECH_LANGUAGE_HINTS: dict[str, str | None] = {
    "auto": None,
    "en": "en",
    "ar": "ar",
}
_LANGUAGE_CODE_PATTERN = re.compile(
    r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$"
)


class ChatRequest(BaseModel):
    """One user turn for a process-local CoursePilot conversation."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(max_length=MAX_QUESTION_CHARACTERS)
    thread_id: str | None = Field(default=None, max_length=128)
    course: str | None = Field(default=None, max_length=MAX_FILTER_CHARACTERS)
    document_id: str | None = Field(default=None, max_length=128)
    response_language: Literal["auto", "en", "ar"] = "auto"
    evidence_mode: Literal["text", "hybrid"] | None = None
    attachment_id: str | None = Field(default=None, max_length=36)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must not be blank")
        return cleaned

    @field_validator("thread_id")
    @classmethod
    def validate_optional_thread_id(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return _validated_thread_id(value)

    @field_validator("course", "document_id")
    @classmethod
    def normalize_optional_filter(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("attachment_id")
    @classmethod
    def validate_attachment_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return str(UUID(value.strip()))
        except (AttributeError, ValueError):
            raise ValueError("attachment_id must be a UUID") from None


class ChatCitation(BaseModel):
    """Authoritative citation fields useful to a chat client."""

    source_id: str
    document_id: str | None = None
    filename: str | None = None
    citation_unit: str | None = None
    unit_number: int | str | None = None
    page_number: int | None = None


SafeAgentName = Literal[
    "input_guard",
    "friendly_conversation",
    "supervisor",
    "retrieval_specialist",
    "session_planner_specialist",
    "concept_explainer_specialist",
    "exercise_generator_specialist",
    "tutor_connect_specialist",
    "scheduling_specialist",
    "evidence_auditor",
    "targeted_retrieval",
    "answer_specialist",
    "multimodal_answer_specialist",
    "human_approval",
    "output_guard",
    "FINISH",
]
SafeRouteName = Literal[
    "retrieval_specialist",
    "session_planner_specialist",
    "concept_explainer_specialist",
    "exercise_generator_specialist",
    "tutor_connect_specialist",
    "scheduling_specialist",
    "evidence_auditor",
    "answer_specialist",
    "multimodal_answer_specialist",
    "FINISH",
]
SafeToolName = Literal[
    "retrieve_course_evidence",
    "retrieve_multi_hop_evidence",
    "get_document_details",
    "list_tutoring_slots",
    "create_tutoring_booking",
    "update_tutoring_booking",
    "cancel_tutoring_booking",
    "send_booking_confirmation",
]


class AgentActivity(BaseModel):
    """Allowlisted graph-node activity without model reasoning."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["agent"] = "agent"
    name: SafeAgentName
    destination: SafeRouteName | None = None


class ToolActivity(BaseModel):
    """Allowlisted summary of an MCP tool invocation."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["tool"] = "tool"
    name: SafeToolName
    status: Literal["completed", "failed"]
    result_count: int | None = Field(default=None, ge=0, le=5)
    retrieval_mode: Literal[
        "within_course_multi_hop", "explicit_cross_course_multi_hop"
    ] | None = None
    hop_count: int | None = Field(default=None, ge=0, le=2)
    seed_candidate_count: int | None = Field(default=None, ge=0, le=5)
    expanded_candidate_count: int | None = Field(default=None, ge=0, le=100000)
    scope: Literal["within_course", "explicit_cross_course"] | None = None
    retrieval_strategy: Literal["single_query", "multi_query"] | None = None
    subquery_count: int | None = Field(default=None, ge=1, le=3)
    candidates_fused: int | None = Field(default=None, ge=0, le=15)
    final_evidence_unit_count: int | None = Field(default=None, ge=0, le=5)


class A2AActivity(BaseModel):
    """Allowlisted summary of one TutorConnect network delegation."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["a2a"] = "a2a"
    name: Literal["TutorConnect"]
    status: Literal["completed", "failed"]
    result_count: int | None = Field(default=None, ge=0, le=5)


class ApprovalActivity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["approval"] = "approval"
    name: Literal["booking_confirmation"]
    status: Literal["waiting", "approved", "rejected"]


class MultimodalActivity(BaseModel):
    """Safe count-only record of exact visual evidence inspected."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["multimodal"] = "multimodal"
    name: Literal["visual_evidence"]
    status: Literal["completed", "failed", "unavailable"]
    result_count: int = Field(ge=0, le=5)


class AttachmentActivity(BaseModel):
    """Safe metadata-only attachment lifecycle event."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["attachment"] = "attachment"
    name: Literal["fresh_attachment"]
    status: Literal["validated", "completed", "failed"]
    media_type: Literal["image/png", "image/jpeg", "application/pdf"]
    page_count: int | None = Field(default=None, ge=1, le=10)
    result_count: int = Field(default=0, ge=0, le=5)


class MultimodalReassessmentActivity(BaseModel):
    """Safe lifecycle-only record for the single bounded reassessment."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["reassessment"] = "reassessment"
    name: Literal["multimodal_evidence"]
    status: Literal[
        "recovered", "remained_unsupported", "failed_safely"
    ]


class IntentClassifierActivity(BaseModel):
    """Allowlisted shadow prediction without model internals or context."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["classifier"] = "classifier"
    name: Literal["classify_coursepilot_intent"]
    predicted_intent: CoursePilotIntent
    confidence: float = Field(ge=0.0, le=1.0)
    low_confidence: bool
    model_version: str = Field(min_length=1, max_length=120)
    inference_latency_ms: float = Field(ge=0.0, le=60_000.0)


class CourseSkillActivity(BaseModel):
    """Allowlisted course-capability selection without academic content."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["course_skill"] = "course_skill"
    name: Literal["course_skill"] = "course_skill"
    status: Literal["selected"] = "selected"
    course_skill_id: str = Field(pattern=r"^course-skill-[a-z0-9-]+$")
    course_skill_version: Literal["1.0"]
    discipline_family: Literal[
        "mathematical_engineering",
        "programming_computational",
        "database_structured_systems",
        "conceptual_theoretical",
        "language_humanities",
    ]
    supported_exercise_types: list[
        Literal[
            "conceptual", "calculation", "application", "analysis", "code", "comparison"
        ]
    ] = Field(min_length=1, max_length=6)


class TutorOptionResponse(BaseModel):
    """Safe synthetic tutoring option without contact or task internals."""

    model_config = ConfigDict(extra="forbid")

    tutor_display_name: str = Field(min_length=1, max_length=120)
    synthetic_identity: Literal[True]
    tutor_specialism: str = Field(min_length=1, max_length=200)
    supported_course: str = Field(min_length=1, max_length=120)
    supported_topic: str = Field(min_length=1, max_length=300)
    proposed_duration_minutes: int = Field(ge=15, le=180)
    tutoring_mode: Literal["online", "unspecified"]
    availability_status: Literal["placeholder_unconfirmed"]
    availability_description: str = Field(min_length=1, max_length=300)
    timezone: str = Field(min_length=1, max_length=80)
    match_reasons: list[str] = Field(max_length=5)


class ChatResponse(BaseModel):
    """Safe client-facing result for one chat turn."""

    thread_id: str
    answer: str
    citations: list[ChatCitation]
    activity: list[
        AgentActivity
        | ToolActivity
        | A2AActivity
        | ApprovalActivity
        | MultimodalActivity
        | AttachmentActivity
        | MultimodalReassessmentActivity
        | IntentClassifierActivity
        | CourseSkillActivity
    ]
    status: str
    evidence_mode: Literal["text", "hybrid"] = "text"
    visual_units_used: int = Field(default=0, ge=0, le=5)
    tutor_options: list[TutorOptionResponse] | None = None
    available_slots: list[dict[str, Any]] | None = None
    booking_workflow: dict[str, Any] | None = None
    booking_result: dict[str, Any] | None = None
    approval_required: bool | None = None
    session_plan: SessionPlan | None = None
    concept_explanation: ConceptExplanation | None = None
    exercise_set: ExerciseSet | None = None


class BookingResumeRequest(BaseModel):
    """Strict same-thread decision for one paused booking workflow."""

    model_config = ConfigDict(extra="forbid")
    thread_id: str = Field(min_length=1, max_length=128)
    decision: Literal["confirm", "cancel"]

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str) -> str:
        return _validated_thread_id(value)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ThreadHistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]
    active_course: str | None = None
    course_status: Literal["valid", "missing", "conflicting"]


class ThreadMetadataResponse(BaseModel):
    """Safe discoverable metadata without checkpoint state or messages."""

    thread_id: str
    title: str
    active_course: str | None = None
    created_at: str
    updated_at: str


class ThreadListResponse(BaseModel):
    threads: list[ThreadMetadataResponse]


class PublicCourseOption(BaseModel):
    """One canonical public course identity without corpus internals."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)


class PublicCourseCatalogResponse(BaseModel):
    courses: list[PublicCourseOption]


class CreateCourseThreadRequest(BaseModel):
    """Create one empty immutable course-scoped chat thread."""

    model_config = ConfigDict(extra="forbid")

    course: str = Field(min_length=1, max_length=MAX_FILTER_CHARACTERS)

    @field_validator("course")
    @classmethod
    def normalize_course_text(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("course must not be blank")
        return cleaned


class SpeechTranscriptionResponse(BaseModel):
    """Safe text-only result from one bounded WAV recording."""

    transcript: str
    language: str | None = None


class SpeechSynthesisRequest(BaseModel):
    """One public assistant answer prepared for optional spoken playback."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=8_000)
    language: Literal["auto", "en", "ar"] = "auto"

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned


def _validated_thread_id(value: str) -> str:
    cleaned = value.strip()
    if not THREAD_ID_PATTERN.fullmatch(cleaned):
        raise ValueError("thread_id contains unsupported characters")
    return cleaned


def _graph_from_request(request: Request) -> Any:
    graph = getattr(request.app.state, "coursepilot_graph", None)
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CoursePilot persistence is unavailable.",
        )
    return graph


def _thread_repository(request: Request) -> ChatThreadRepository:
    repository = getattr(request.app.state, "chat_thread_repository", None)
    if not isinstance(repository, ChatThreadRepository):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CoursePilot conversation history is unavailable.",
        )
    return repository


def _thread_title(first_message: str) -> str:
    cleaned = " ".join(first_message.split()) or "New conversation"
    if len(cleaned) <= MAX_THREAD_TITLE_CHARACTERS:
        return cleaned
    return cleaned[: MAX_THREAD_TITLE_CHARACTERS - 3].rstrip(" ,;:-") + "..."


def _public_courses(request: Request) -> tuple[str, ...]:
    """Project only canonical names present in the authoritative catalog."""

    loader = getattr(request.app.state, "course_catalog_loader", None)
    if not callable(loader):
        loader = build_coursepilot_catalog
    try:
        catalog = loader()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CoursePilot course selection is temporarily unavailable.",
        ) from None
    raw_courses = catalog.get("courses") if isinstance(catalog, Mapping) else None
    canonical = {
        resolved
        for item in raw_courses or []
        if isinstance(item, str)
        and (resolved := normalize_session_course(item)) is not None
    }
    if not canonical:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CoursePilot course selection is temporarily unavailable.",
        )
    return tuple(sorted(canonical, key=str.casefold))


def _validated_public_course(value: str | None, request: Request) -> str | None:
    if value is None:
        return None
    course = normalize_session_course(value)
    if course is None or course not in _public_courses(request):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Unsupported CoursePilot course.",
        )
    return course


_COURSE_SCOPE_NOUN = (
    r"(?:courses?|classes?|modules?|lectures?|slides?|notes?|materials?|chats?)"
)
_COURSE_SWITCH_ACTION = r"(?:switch|change|move|start|open|create)"
_MULTI_COURSE_SCOPE = re.compile(
    rf"(?i)\b(?:compare|comparison|contrast|versus|vs|between|both)\b"
    rf".{{0,160}}\b{_COURSE_SCOPE_NOUN}\b"
)


def _catalog_course_mentions(value: str, *, allowed: tuple[str, ...]) -> list[tuple[str, str]]:
    """Return exact catalog aliases with their matched text, longest first."""

    allowed_set = set(allowed)
    mentions: list[tuple[str, str]] = []
    occupied: list[tuple[int, int]] = []
    for alias in sorted(COURSE_ALIASES, key=len, reverse=True):
        course = COURSE_ALIASES[alias]
        if course not in allowed_set:
            continue
        for match in re.finditer(rf"(?i)(?<!\w){re.escape(alias)}(?!\w)", value):
            span = match.span()
            if any(span[0] < end and start < span[1] for start, end in occupied):
                continue
            occupied.append(span)
            mentions.append((match.group(0), course))
    return mentions


def _explicitly_scoped_courses(value: str, *, allowed: tuple[str, ...]) -> set[str]:
    """Resolve course intent only from structural scope or switch language.

    A bare catalog name remains ordinary academic text. This prevents topic
    phrases such as a course name embedded in a technical concept from changing
    an immutable thread scope.
    """

    mentions = _catalog_course_mentions(value, allowed=allowed)
    if not mentions:
        return set()
    all_courses = {course for _, course in mentions}
    if len(all_courses) > 1 and _MULTI_COURSE_SCOPE.search(value):
        return all_courses

    scoped: set[str] = set()
    for matched_alias, course in mentions:
        alias = re.escape(matched_alias)
        course_noun_adjacent = re.search(
            rf"(?i)(?:\b{alias}\b[\s,;:()\-]*(?:{_COURSE_SCOPE_NOUN})\b|"
            rf"\b(?:{_COURSE_SCOPE_NOUN})\b[\s,;:()\-]*"
            rf"(?:(?:for|from|in|of|to|called|named)\s+)?(?:the\s+)?\b{alias}\b)",
            value,
        )
        switch_intent = re.search(
            rf"(?i)\b{_COURSE_SWITCH_ACTION}\b.{{0,48}}\b{alias}\b"
            rf"(?:[\s,;:()\-]*(?:{_COURSE_SCOPE_NOUN})\b)?",
            value,
        )
        if course_noun_adjacent or switch_intent:
            scoped.add(course)
    return scoped


def _checkpoint_course_candidates(values: Any) -> set[str]:
    """Read canonical course identity only, never messages or evidence."""

    if not isinstance(values, Mapping):
        return set()
    candidates: set[str] = set()
    for field in ("course", "interpreted_course", "last_academic_course"):
        value = values.get(field)
        if isinstance(value, str):
            course = normalize_session_course(value)
            if course is not None:
                candidates.add(course)
    for field in (
        "concept_explanation",
        "exercise_set",
        "session_plan",
        "tutor_request",
        "booking_workflow",
    ):
        artifact = values.get(field)
        if isinstance(artifact, Mapping) and isinstance(artifact.get("course"), str):
            course = normalize_session_course(str(artifact["course"]))
            if course is not None:
                candidates.add(course)
    return candidates


async def _thread_scope(
    *, request: Request, thread_id: str
) -> tuple[
    str | None,
    Literal["valid", "missing", "conflicting"],
    bool,
    bool,
]:
    """Resolve immutable metadata first, then read legacy checkpoint state."""

    try:
        repository = _thread_repository(request)
        metadata = (
            repository.get(thread_id)
            if isinstance(repository, InMemoryChatThreadRepository)
            else await asyncio.to_thread(repository.get, thread_id)
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CoursePilot conversation metadata could not be read.",
        ) from None
    config = {"configurable": {"thread_id": thread_id}}
    graph = _graph_from_request(request)
    if not callable(getattr(graph, "aget_state", None)):
        if metadata is not None and metadata.active_course is not None:
            course = normalize_session_course(metadata.active_course)
            return course, "valid" if course else "conflicting", False, True
        return None, "missing", False, False
    try:
        snapshot = await graph.aget_state(config)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CoursePilot thread lookup failed.",
        ) from None
    values = getattr(snapshot, "values", None)
    checkpoint_courses = _checkpoint_course_candidates(values)
    has_history = bool(
        isinstance(values, Mapping) and values.get("messages")
    )
    metadata_course = (
        normalize_session_course(metadata.active_course)
        if metadata is not None and metadata.active_course is not None
        else None
    )
    if metadata_course is not None:
        if checkpoint_courses and checkpoint_courses != {metadata_course}:
            return None, "conflicting", has_history, True
        return metadata_course, "valid", has_history, True
    if len(checkpoint_courses) == 1:
        return next(iter(checkpoint_courses)), "valid", has_history, False
    if len(checkpoint_courses) > 1:
        return None, "conflicting", has_history, False
    return None, "missing", has_history, False


async def _record_scoped_limitation(
    *,
    request: Request,
    thread_id: str,
    course: str,
    question: str,
    answer: str,
    result_status: str,
    persist_course_metadata: bool,
) -> ChatResponse:
    """Persist a safe limitation without invoking retrieval or specialists."""

    graph = _graph_from_request(request)
    config = {"configurable": {"thread_id": thread_id}}
    try:
        await graph.aupdate_state(
            config,
            {
                "messages": [
                    HumanMessage(content=question),
                    AIMessage(content=answer),
                ],
                "question": question,
                "course": course,
                "answer": answer,
                "status": result_status,
                "turn_reset_required": True,
            },
        )
        await asyncio.to_thread(
            _thread_repository(request).upsert,
            thread_id=thread_id,
            title=_thread_title(question),
            active_course=course if persist_course_metadata else None,
        )
    except Exception as error:
        LOGGER.error(
            "CoursePilot scoped limitation persistence failed (%s)",
            type(error).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CoursePilot chat processing failed.",
        ) from None
    return ChatResponse(
        thread_id=thread_id,
        answer=answer,
        citations=[],
        activity=[],
        status=result_status,
    )


def _validate_wav_audio(value: bytes) -> float:
    """Validate bounded PCM WAV bytes and return their duration in seconds."""

    if not value:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The WAV recording is empty.",
        )
    if len(value) > MAX_SPEECH_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="The WAV recording exceeds the size limit.",
        )
    try:
        with wave.open(io.BytesIO(value), "rb") as recording:
            channels = recording.getnchannels()
            sample_width = recording.getsampwidth()
            sample_rate = recording.getframerate()
            frame_count = recording.getnframes()
            compression_type = recording.getcomptype()
            if (
                channels <= 0
                or sample_width <= 0
                or sample_rate <= 0
                or frame_count <= 0
                or compression_type != "NONE"
            ):
                raise wave.Error("invalid WAV parameters")
            expected_bytes = frame_count * channels * sample_width
            frames = recording.readframes(frame_count)
            if len(frames) != expected_bytes:
                raise wave.Error("incomplete WAV frames")
            if sample_width == 1:
                has_signal = any(abs(sample - 128) > 1 for sample in frames)
            elif sample_width in {2, 3, 4}:
                has_signal = any(
                    abs(
                        int.from_bytes(
                            frames[offset : offset + sample_width],
                            byteorder="little",
                            signed=True,
                        )
                    )
                    > 1
                    for offset in range(0, len(frames), sample_width)
                )
            else:
                raise wave.Error("unsupported WAV sample width")
            if not has_signal:
                raise wave.Error("silent WAV recording")
    except (EOFError, wave.Error):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded audio is not a valid PCM WAV recording.",
        ) from None
    duration_seconds = frame_count / sample_rate
    if duration_seconds > MAX_SPEECH_DURATION_SECONDS:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="The WAV recording exceeds the duration limit.",
        )
    return duration_seconds


def _safe_transcription_result(value: Any) -> TranscriptionResult:
    if not isinstance(value, TranscriptionResult):
        raise SpeechTranscriptionError("Speech transcription failed safely.")
    transcript = re.sub(r"\s+", " ", value.transcript).strip()
    if not transcript or len(transcript) > MAX_QUESTION_CHARACTERS:
        raise SpeechTranscriptionError("Speech transcription failed safely.")
    language = value.language
    if not isinstance(language, str) or not _LANGUAGE_CODE_PATTERN.fullmatch(
        language
    ):
        language = None
    return TranscriptionResult(
        transcript=transcript,
        language=language.lower() if language else None,
    )


def _safe_citations(value: Any) -> list[ChatCitation]:
    citations = value if isinstance(value, list) else []
    safe = []
    for citation in citations[:5]:
        if not isinstance(citation, Mapping):
            continue
        source_id = citation.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            continue
        safe.append(
            ChatCitation(
                source_id=source_id,
                document_id=citation.get("document_id"),
                filename=citation.get("filename"),
                citation_unit=citation.get("citation_unit"),
                unit_number=citation.get("unit_number"),
                page_number=citation.get("page_number"),
            )
        )
    return safe


_SAFE_AGENT_NAMES = {
    "input_guard",
    "friendly_conversation",
    "supervisor",
    "retrieval_specialist",
    "session_planner_specialist",
    "concept_explainer_specialist",
    "exercise_generator_specialist",
    "tutor_connect_specialist",
    "scheduling_specialist",
    "evidence_auditor",
    "targeted_retrieval",
    "answer_specialist",
    "multimodal_answer_specialist",
    "human_approval",
    "output_guard",
    "FINISH",
}
_SAFE_ROUTE_NAMES = {
    "retrieval_specialist",
    "session_planner_specialist",
    "concept_explainer_specialist",
    "exercise_generator_specialist",
    "tutor_connect_specialist",
    "scheduling_specialist",
    "evidence_auditor",
    "answer_specialist",
    "multimodal_answer_specialist",
    "FINISH",
}
_SAFE_TOOL_NAMES = {
    "retrieve_course_evidence",
    "retrieve_multi_hop_evidence",
    "get_document_details",
    "list_tutoring_slots",
    "create_tutoring_booking",
    "update_tutoring_booking",
    "cancel_tutoring_booking",
    "send_booking_confirmation",
}


def _safe_activity(
    value: Any,
) -> list[
    AgentActivity
    | ToolActivity
    | A2AActivity
    | ApprovalActivity
    | MultimodalActivity
    | AttachmentActivity
    | MultimodalReassessmentActivity
    | IntentClassifierActivity
    | CourseSkillActivity
]:
    """Copy only compact allowlisted execution fields to the API response."""

    events = value if isinstance(value, list) else []
    safe: list[
        AgentActivity
        | ToolActivity
        | A2AActivity
        | ApprovalActivity
        | MultimodalActivity
        | AttachmentActivity
        | MultimodalReassessmentActivity
        | IntentClassifierActivity
        | CourseSkillActivity
    ] = []
    for event in events:
        if not isinstance(event, Mapping):
            continue
        event_type = event.get("type")
        name = event.get("name")
        if event_type == "course_skill" and name == "course_skill":
            try:
                safe.append(
                    CourseSkillActivity.model_validate(
                        {
                            "type": "course_skill",
                            "name": "course_skill",
                            "status": event.get("status"),
                            "course_skill_id": event.get("course_skill_id"),
                            "course_skill_version": event.get("course_skill_version"),
                            "discipline_family": event.get("discipline_family"),
                            "supported_exercise_types": event.get(
                                "supported_exercise_types"
                            ),
                        }
                    )
                )
            except (TypeError, ValueError):
                pass
            continue
        if event_type == "agent" and name in _SAFE_AGENT_NAMES:
            destination = event.get("destination")
            safe.append(
                AgentActivity(
                    name=name,
                    destination=(
                        destination
                        if destination in _SAFE_ROUTE_NAMES
                        else None
                    ),
                )
            )
            continue
        if (
            event_type == "tool"
            and name in _SAFE_TOOL_NAMES
            and event.get("status") in {"completed", "failed"}
        ):
            result_count = event.get("result_count")
            safe.append(
                ToolActivity(
                    name=name,
                    status=event["status"],
                    result_count=(
                        min(max(result_count, 0), 5)
                        if isinstance(result_count, int)
                        and not isinstance(result_count, bool)
                        else None
                    ),
                    retrieval_mode=(
                        event.get("retrieval_mode")
                        if event.get("retrieval_mode")
                        in {
                            "within_course_multi_hop",
                            "explicit_cross_course_multi_hop",
                        }
                        else None
                    ),
                    hop_count=(
                        min(max(event["hop_count"], 0), 2)
                        if isinstance(event.get("hop_count"), int)
                        else None
                    ),
                    seed_candidate_count=(
                        min(max(event["seed_candidate_count"], 0), 5)
                        if isinstance(event.get("seed_candidate_count"), int)
                        else None
                    ),
                    expanded_candidate_count=(
                        min(max(event["expanded_candidate_count"], 0), 100000)
                        if isinstance(event.get("expanded_candidate_count"), int)
                        else None
                    ),
                    scope=(
                        event.get("scope")
                        if event.get("scope")
                        in {"within_course", "explicit_cross_course"}
                        else None
                    ),
                    retrieval_strategy=(
                        event.get("retrieval_strategy")
                        if event.get("retrieval_strategy")
                        in {"single_query", "multi_query"}
                        else None
                    ),
                    subquery_count=(
                        min(max(event["subquery_count"], 1), 3)
                        if isinstance(event.get("subquery_count"), int)
                        and not isinstance(event.get("subquery_count"), bool)
                        else None
                    ),
                    candidates_fused=(
                        min(max(event["candidates_fused"], 0), 15)
                        if isinstance(event.get("candidates_fused"), int)
                        and not isinstance(event.get("candidates_fused"), bool)
                        else None
                    ),
                    final_evidence_unit_count=(
                        min(max(event["final_evidence_unit_count"], 0), 5)
                        if isinstance(event.get("final_evidence_unit_count"), int)
                        and not isinstance(
                            event.get("final_evidence_unit_count"), bool
                        )
                        else None
                    ),
                )
            )
            continue
        if (
            event_type == "a2a"
            and name == "TutorConnect"
            and event.get("status") in {"completed", "failed"}
        ):
            result_count = event.get("result_count")
            safe.append(
                A2AActivity(
                    name="TutorConnect",
                    status=event["status"],
                    result_count=(
                        min(max(result_count, 0), 5)
                        if isinstance(result_count, int)
                        and not isinstance(result_count, bool)
                        else None
                    ),
                )
            )
            continue
        if (
            event_type == "approval"
            and name == "booking_confirmation"
            and event.get("status") in {"waiting", "approved", "rejected"}
        ):
            safe.append(
                ApprovalActivity(
                    name="booking_confirmation",
                    status=event["status"],
                )
            )
            continue
        if (
            event_type == "multimodal"
            and name == "visual_evidence"
            and event.get("status") in {"completed", "failed", "unavailable"}
        ):
            result_count = event.get("result_count")
            safe.append(
                MultimodalActivity(
                    name="visual_evidence",
                    status=event["status"],
                    result_count=(
                        min(max(result_count, 0), 5)
                        if isinstance(result_count, int)
                        and not isinstance(result_count, bool)
                        else 0
                    ),
                )
            )
            continue
        if (
            event_type == "attachment"
            and name == "fresh_attachment"
            and event.get("status") in {"validated", "completed", "failed"}
            and event.get("media_type")
            in {"image/png", "image/jpeg", "application/pdf"}
        ):
            page_count = event.get("page_count")
            result_count = event.get("result_count")
            safe.append(
                AttachmentActivity(
                    name="fresh_attachment",
                    status=event["status"],
                    media_type=event["media_type"],
                    page_count=(
                        page_count
                        if isinstance(page_count, int)
                        and not isinstance(page_count, bool)
                        and 1 <= page_count <= 10
                        else None
                    ),
                    result_count=(
                        min(max(result_count, 0), 5)
                        if isinstance(result_count, int)
                        and not isinstance(result_count, bool)
                        else 0
                    ),
                )
            )
            continue
        if (
            event_type == "reassessment"
            and name == "multimodal_evidence"
            and event.get("status")
            in {"recovered", "remained_unsupported", "failed_safely"}
        ):
            safe.append(
                MultimodalReassessmentActivity(
                    name="multimodal_evidence",
                    status=event["status"],
                )
            )
            continue
        if (
            event_type == "classifier"
            and name == "classify_coursepilot_intent"
        ):
            try:
                safe.append(
                    IntentClassifierActivity(
                        name="classify_coursepilot_intent",
                        predicted_intent=event.get("predicted_intent"),
                        confidence=round(float(event.get("confidence")), 3),
                        low_confidence=bool(event.get("low_confidence")),
                        model_version=str(event.get("model_version") or ""),
                        inference_latency_ms=round(
                            float(event.get("inference_latency_ms")), 1
                        ),
                    )
                )
            except (TypeError, ValueError):
                pass
    return safe


def _safe_visual_units_used(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        return 0
    return min(max(value, 0), 5)


def _safe_tutor_options(value: Any) -> list[TutorOptionResponse]:
    """Validate the public candidate projection and reject raw A2A data."""

    options = value if isinstance(value, list) else []
    safe: list[TutorOptionResponse] = []
    for item in options[:5]:
        if not isinstance(item, Mapping):
            continue
        try:
            safe.append(
                TutorOptionResponse.model_validate(
                    {
                        key: value
                        for key, value in item.items()
                        if key in TutorOptionResponse.model_fields
                    }
                )
            )
        except ValueError:
            continue
    return safe


def _safe_slots(value: Any) -> list[dict[str, Any]]:
    slots = value if isinstance(value, list) else []
    safe = []
    for index, item in enumerate(slots[:5], 1):
        if not isinstance(item, Mapping):
            continue
        if not all(
            isinstance(item.get(key), str) and item[key].strip()
            for key in ("start_time", "end_time", "timezone")
        ):
            continue
        safe.append(
            {
                "number": index,
                "start_time": item["start_time"],
                "end_time": item["end_time"],
                "timezone": item["timezone"],
            }
        )
    return safe


def _safe_booking_workflow(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    fields = (
        "tutor_display_name",
        "course",
        "topic",
        "start_time",
        "end_time",
        "timezone",
        "confirmation_email",
        "status",
        "email_delivery_status",
    )
    if not all(field in value for field in fields):
        return None
    return {field: value[field] for field in fields}


def _safe_booking_result(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    allowed = {"status", "calendar_status", "email_status"}
    result = {
        key: str(value[key])
        for key in allowed
        if isinstance(value.get(key), str)
    }
    return result or None


def _safe_session_plan(value: Any) -> SessionPlan | None:
    """Validate the checkpoint-safe plan before exposing it to clients."""

    if not isinstance(value, Mapping):
        return None
    try:
        return SessionPlan.model_validate(value)
    except (TypeError, ValueError):
        return None


def _safe_concept_explanation(value: Any) -> ConceptExplanation | None:
    """Validate the structured explanation before exposing it to clients."""

    if not isinstance(value, Mapping):
        return None
    try:
        return ConceptExplanation.model_validate(value)
    except (TypeError, ValueError):
        return None


def _safe_exercise_set(value: Any) -> ExerciseSet | None:
    """Validate the structured exercise set before exposing it to clients."""

    if not isinstance(value, Mapping):
        return None
    try:
        return ExerciseSet.model_validate(value)
    except (TypeError, ValueError):
        return None


def _attachment_repository(request: Request) -> AttachmentRepository:
    return request.app.state.attachment_repository


def _attachment_http_error(error: AttachmentError) -> HTTPException:
    status_code = {
        "file_too_large": status.HTTP_413_CONTENT_TOO_LARGE,
        "pdf_page_limit_exceeded": status.HTTP_413_CONTENT_TOO_LARGE,
        "unsupported_file_type": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        "attachment_thread_mismatch": status.HTTP_403_FORBIDDEN,
        "attachment_not_found": status.HTTP_404_NOT_FOUND,
        "attachment_expired": status.HTTP_404_NOT_FOUND,
    }.get(error.code, status.HTTP_422_UNPROCESSABLE_CONTENT)
    return HTTPException(
        status_code=status_code,
        detail={"code": error.code, "message": str(error)},
    )


def _chat_response_from_result(
    *,
    thread_id: str,
    result: Mapping[str, Any],
) -> ChatResponse:
    """Project one graph result into the safe public chat contract."""

    activity = _safe_activity(result.get("activity"))
    if result.get("__interrupt__"):
        workflow = _safe_booking_workflow(result.get("booking_workflow"))
        return ChatResponse(
            thread_id=thread_id,
            answer=(
                str(result.get("answer") or "").strip()
                or "Review the proposed tutoring booking and explicitly "
                "confirm or cancel it."
                if workflow
                else "This request is paused for human approval before grounded answer generation."
            ),
            citations=_safe_citations(result.get("citations")),
            activity=activity,
            status="approval_required",
            booking_workflow=workflow,
            approval_required=True,
            evidence_mode=(
                "hybrid" if result.get("evidence_mode") == "hybrid" else "text"
            ),
            visual_units_used=_safe_visual_units_used(
                result.get("visual_units_used")
            ),
        )
    current_names = {event.name for event in activity}
    booking_action_names = {
        "create_tutoring_booking",
        "update_tutoring_booking",
        "cancel_tutoring_booking",
    }
    booking_result_names = {
        *booking_action_names,
        "send_booking_confirmation",
    }
    return ChatResponse(
        thread_id=thread_id,
        answer=str(result.get("answer") or ""),
        citations=_safe_citations(result.get("citations")),
        activity=activity,
        status=str(result.get("status") or "partial"),
        evidence_mode=(
            "hybrid" if result.get("evidence_mode") == "hybrid" else "text"
        ),
        visual_units_used=_safe_visual_units_used(
            result.get("visual_units_used")
        ),
        tutor_options=(
            _safe_tutor_options(result.get("tutor_options")) or None
            if "TutorConnect" in current_names
            else None
        ),
        available_slots=(
            _safe_slots(result.get("available_slots")) or None
            if "list_tutoring_slots" in current_names
            else None
        ),
        booking_workflow=(
            _safe_booking_workflow(result.get("booking_workflow"))
            if current_names & booking_action_names
            else None
        ),
        booking_result=(
            _safe_booking_result(result.get("booking_result"))
            if current_names & booking_result_names
            else None
        ),
        approval_required=None,
        session_plan=(
            _safe_session_plan(result.get("session_plan"))
            if result.get("session_plan_created_this_turn") is True
            else None
        ),
        concept_explanation=(
            _safe_concept_explanation(result.get("concept_explanation"))
            if result.get("concept_explanation_created_this_turn") is True
            else None
        ),
        exercise_set=(
            _safe_exercise_set(result.get("exercise_set"))
            if result.get("exercise_set_created_this_turn") is True
            else None
        ),
    )


async def _execute_chat_turn_untraced(
    *,
    payload: ChatRequest,
    request: Request,
    thread_id: str,
) -> ChatResponse:
    """Execute and persist one chat turn for both HTTP response modes."""

    requested_course = _validated_public_course(payload.course, request)
    active_course, course_status, has_history, metadata_course_locked = await _thread_scope(
        request=request,
        thread_id=thread_id,
    )
    if course_status == "conflicting":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "This legacy conversation has conflicting course context. "
                "Start a new course-scoped chat."
            ),
        )
    if active_course is not None:
        if requested_course is not None and requested_course != active_course:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "This chat is already assigned to another course. "
                    "Start a new chat to change courses."
                ),
            )
        resolved_course = active_course
    else:
        resolved_course = requested_course

    attachment_metadata: AttachmentMetadata | None = None
    if payload.attachment_id is not None:
        if resolved_course is None:
            raise _attachment_http_error(
                AttachmentError(
                    "attachment_thread_mismatch",
                    "The attachment requires a valid course conversation.",
                )
            )
        try:
            attachment_record = _attachment_repository(request).require(
                payload.attachment_id,
                thread_id=thread_id,
                course=resolved_course,
            )
            attachment_metadata = attachment_record.metadata
        except AttachmentError as error:
            raise _attachment_http_error(error) from None

    if active_course is not None:
        mentions = _explicitly_scoped_courses(
            payload.message,
            allowed=_public_courses(request),
        )
        if len(mentions) > 1:
            return await _record_scoped_limitation(
                request=request,
                thread_id=thread_id,
                course=active_course,
                question=payload.message,
                answer=(
                    "Cross-course comparisons are not supported in the current "
                    "guided tutoring mode. Please start a separate chat for "
                    "each course."
                ),
                result_status="cross_course_unsupported",
                persist_course_metadata=metadata_course_locked,
            )
        conflicting = mentions - {active_course}
        if conflicting:
            other = sorted(conflicting, key=str.casefold)[0]
            return await _record_scoped_limitation(
                request=request,
                thread_id=thread_id,
                course=active_course,
                question=payload.message,
                answer=(
                    f"This chat remains scoped to {active_course}. Start a new "
                    f"chat to work with {other}."
                ),
                result_status="course_change_required",
                persist_course_metadata=metadata_course_locked,
            )

    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = await invoke_coursepilot_agent(
            _graph_from_request(request),
            {
                "question": payload.message,
                "course": resolved_course,
                "document_id": payload.document_id,
                "response_language": payload.response_language,
                "evidence_mode_override": payload.evidence_mode,
                "attachment_id": payload.attachment_id,
                "attachment": (
                    attachment_metadata.model_dump(mode="json")
                    if attachment_metadata is not None
                    else None
                ),
            },
            config=config,
        )
    except Exception as error:
        LOGGER.error(
            "CoursePilot chat execution failed (%s)",
            type(error).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CoursePilot chat processing failed.",
        ) from None

    try:
        await asyncio.to_thread(
            _thread_repository(request).upsert,
            thread_id=thread_id,
            title=_thread_title(payload.message),
            active_course=(
                resolved_course
                if not has_history or metadata_course_locked
                else None
            ),
        )
    except HTTPException:
        raise
    except Exception as error:
        LOGGER.error(
            "CoursePilot thread metadata update failed (%s)",
            type(error).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CoursePilot conversation metadata could not be stored.",
        ) from None

    return _chat_response_from_result(
        thread_id=thread_id,
        result=result,
    )


async def _execute_chat_turn(
    *,
    payload: ChatRequest,
    request: Request,
    thread_id: str,
    trace_name: str = "coursepilot.chat",
) -> ChatResponse:
    """Execute one turn inside the single privacy-safe request trace."""

    observer: Observability = getattr(
        request.app.state, "observability", NoOpObservability()
    )
    request_settings = getattr(request.app.state, "settings", get_settings())
    mode = "stream" if trace_name == "coursepilot.chat_stream" else "chat"
    with observer.root(
        trace_name,
        session_id=thread_id,
        metadata={
            "app_version": getattr(request.app, "version", request_settings.app_version),
            "environment": request_settings.langfuse_environment,
            "api_route": "/chat/stream" if mode == "stream" else "/chat",
            "request_mode": mode,
            "active_course": payload.course,
            "evidence_mode": payload.evidence_mode,
            "attachment_kind": (
                "attachment" if payload.attachment_id is not None else None
            ),
            "feature_flags": {
                "attachment": payload.attachment_id is not None,
                "streaming": mode == "stream",
            },
        },
    ) as root:
        try:
            response = await _execute_chat_turn_untraced(
                payload=payload,
                request=request,
                thread_id=thread_id,
            )
        except BaseException as error:
            root.record_error(error)
            raise
        root.update(
            {
                "outcome_category": response.status,
                "citation_count": len(response.citations),
                "evidence_mode": response.evidence_mode,
                "visual_unit_count": response.visual_units_used,
                "approval_state": (
                    "pending" if response.approval_required is not None else "none"
                ),
            }
        )
        return response


async def _execute_booking_resume(
    *, payload: BookingResumeRequest, request: Request
) -> ChatResponse:
    """Resume one checkpoint; caller owns the request-level trace."""

    graph = _graph_from_request(request)
    config = {"configurable": {"thread_id": payload.thread_id}}
    try:
        snapshot = await graph.aget_state(config)
        values = getattr(snapshot, "values", None)
        if (
            "booking_approval" not in tuple(getattr(snapshot, "next", ()) or ())
            or not isinstance(values, Mapping)
            or values.get("booking_approval_required") is not True
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No pending booking approval exists for this thread.",
            )
        result = await invoke_coursepilot_agent(
            graph,
            Command(resume={"approved": payload.decision == "confirm"}),
            config=config,
        )
    except HTTPException:
        raise
    except Exception as error:
        LOGGER.error(
            "CoursePilot booking resume failed (%s)",
            type(error).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CoursePilot booking confirmation failed safely.",
        ) from None
    return _chat_response_from_result(thread_id=payload.thread_id, result=result)


def _sse_event(event: str, data: Mapping[str, Any]) -> str:
    """Encode one UTF-8-safe SSE event with a JSON data field."""

    serialized = json.dumps(
        dict(data),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"event: {event}\ndata: {serialized}\n\n"


def _safe_stream_error(error: Exception) -> dict[str, str]:
    """Map execution failures to a fixed public streaming error contract."""

    if isinstance(error, HTTPException) and error.status_code == 503:
        return {
            "category": "service_unavailable",
            "message": "CoursePilot is temporarily unavailable.",
        }
    return {
        "category": "chat_execution_failed",
        "message": "CoursePilot could not complete this chat turn safely.",
    }


async def _chat_sse_events(
    *,
    payload: ChatRequest,
    request: Request,
    thread_id: str,
    timeout_seconds: float = CHAT_STREAM_TIMEOUT_SECONDS,
    disconnect_poll_seconds: float = CHAT_STREAM_DISCONNECT_POLL_SECONDS,
) -> AsyncIterator[str]:
    """Stream safe lifecycle events around exactly one normal chat execution."""

    yield _sse_event("started", {"thread_id": thread_id})
    execution = asyncio.create_task(
        _execute_chat_turn(
            payload=payload,
            request=request,
            thread_id=thread_id,
            trace_name="coursepilot.chat_stream",
        )
    )
    try:
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        while not execution.done():
            if await request.is_disconnected():
                execution.cancel()
                with suppress(asyncio.CancelledError):
                    await execution
                return
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                execution.cancel()
                with suppress(asyncio.CancelledError):
                    await execution
                LOGGER.warning("CoursePilot streaming chat timed out safely.")
                yield _sse_event(
                    "error",
                    {
                        "category": "timeout",
                        "message": (
                            "CoursePilot chat processing timed out safely."
                        ),
                    },
                )
                yield _sse_event(
                    "done", {"thread_id": thread_id, "status": "error"}
                )
                return
            await asyncio.wait(
                {execution},
                timeout=min(disconnect_poll_seconds, remaining),
            )

        try:
            response = execution.result()
        except Exception as error:
            yield _sse_event("error", _safe_stream_error(error))
            yield _sse_event(
                "done", {"thread_id": thread_id, "status": "error"}
            )
            return

        for activity in response.activity:
            yield _sse_event(
                "activity",
                activity.model_dump(mode="json", exclude_none=True),
            )
        yield _sse_event(
            "final",
            response.model_dump(mode="json", exclude_none=True),
        )
        yield _sse_event(
            "done", {"thread_id": thread_id, "status": "completed"}
        )
    except asyncio.CancelledError:
        execution.cancel()
        with suppress(asyncio.CancelledError):
            await execution
        raise
    finally:
        if not execution.done():
            execution.cancel()
            with suppress(asyncio.CancelledError):
                await execution


def _safe_history_messages(value: Any) -> list[HistoryMessage]:
    messages = value if isinstance(value, list) else []
    safe = []
    for message in messages:
        if isinstance(message, HumanMessage) and isinstance(
            message.content, str
        ):
            safe.append(HistoryMessage(role="user", content=message.content))
        elif isinstance(message, AIMessage) and isinstance(
            message.content, str
        ):
            safe.append(
                HistoryMessage(role="assistant", content=message.content)
            )
    return safe


def create_chat_app(
    *,
    graph: Any | None = None,
    speech_transcriber: SpeechTranscriber | None = None,
    oral_exam_service: OralExamService | None = None,
    question_speech_synthesizer: QuestionSpeechSynthesizer | None = None,
    answer_speech_synthesizer: AnswerSpeechSynthesizer | None = None,
    mastery_store: MasteryRepository | None = None,
    chat_thread_repository: ChatThreadRepository | None = None,
    course_catalog_loader: Callable[[], dict[str, Any]] | None = None,
    exam_generator_service: ExamGeneratorService | None = None,
    exam_generator_enabled: bool | None = None,
    attachment_repository: AttachmentRepository | None = None,
    mongodb_runtime_factory: (
        Callable[[Settings], MongoPersistenceRuntime] | None
    ) = None,
    observability: Observability | None = None,
) -> FastAPI:
    """Create one API process around one application-lifetime persistence set."""

    settings = get_settings().model_copy(update={"gemini_api_key": None})
    production_mongodb = graph is None
    runtime_holder: dict[str, MongoPersistenceRuntime] = {}
    selected_attachment_repository = (
        attachment_repository or InMemoryAttachmentRepository()
    )
    injected_observability = observability

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.observability = (
            injected_observability
            if injected_observability is not None
            else create_observability(settings)
        )
        if production_mongodb:
            factory = mongodb_runtime_factory or create_mongodb_runtime
            try:
                runtime = await asyncio.to_thread(factory, settings)
                runtime_holder["runtime"] = runtime
                application.state.coursepilot_graph = (
                    build_coursepilot_agent_graph(
                        enable_evidence_auditor=False,
                        checkpointer=runtime.checkpointer,
                        booking_repository=getattr(runtime, "bookings", None),
                        attachment_repository=selected_attachment_repository,
                    )
                )
                application.state.chat_thread_repository = runtime.chat_threads
                application.state.mastery_store = runtime.mastery
                application.state.oral_exam_service = OralExamService(
                    mastery_store=runtime.mastery
                )
                if application.state.exam_generator_enabled:
                    exam_repository = getattr(runtime, "exams", None)
                    if exam_repository is None:
                        LOGGER.warning(
                            "Optional Exam Generator is unavailable (%s).",
                            "ExamPersistenceUnavailable",
                        )
                    else:
                        try:
                            application.state.exam_generator_service = (
                                build_production_exam_generator_service(
                                    repository=exam_repository
                                )
                            )
                        except ExamGeneratorUnavailable as error:
                            LOGGER.warning(
                                "Optional Exam Generator is unavailable (%s).",
                                type(error).__name__,
                            )
                            application.state.exam_generator_service = (
                                ExamGeneratorService(repository=exam_repository)
                            )
                        else:
                            application.state.exam_generator_configured = True
                            application.state.owns_exam_generator_service = True
            except (
                PersistenceConfigurationError,
                PersistenceUnavailableError,
            ) as error:
                LOGGER.critical(
                    "CoursePilot persistence startup failed (%s).",
                    type(error).__name__,
                )
                raise RuntimeError(
                    "CoursePilot MongoDB persistence could not start safely."
                ) from None
        try:
            yield
        finally:
            if application.state.owns_exam_generator_service:
                await asyncio.to_thread(
                    application.state.exam_generator_service.close
                )
                application.state.owns_exam_generator_service = False
            runtime = runtime_holder.pop("runtime", None)
            if runtime is not None:
                await asyncio.to_thread(runtime.close)
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(
                        application.state.observability.flush_shutdown
                    ),
                    timeout=5.0,
                )
            except Exception as error:
                LOGGER.warning(
                    "CoursePilot observability shutdown failed safely (%s).",
                    type(error).__name__,
                )

    chat_app = FastAPI(
        title=f"{settings.app_name} Chat",
        version=settings.app_version,
        lifespan=lifespan,
    )
    chat_app.state.coursepilot_graph = graph
    chat_app.state.settings = settings
    chat_app.state.observability = injected_observability or NoOpObservability()
    chat_app.state.attachment_repository = selected_attachment_repository
    chat_app.state.speech_transcriber = (
        speech_transcriber
        if speech_transcriber is not None
        else FasterWhisperTranscriber()
    )
    chat_app.state.chat_thread_repository = None
    chat_app.state.course_catalog_loader = (
        course_catalog_loader or build_coursepilot_catalog
    )
    chat_app.state.oral_exam_service = None
    chat_app.state.mastery_store = None
    chat_app.state.exam_generator_enabled = (
        settings.exam_generator_enabled
        if exam_generator_enabled is None
        else bool(exam_generator_enabled)
    )
    chat_app.state.exam_generator_service = (
        exam_generator_service or ExamGeneratorService()
    )
    chat_app.state.exam_generator_configured = bool(
        chat_app.state.exam_generator_enabled and exam_generator_service is not None
    )
    chat_app.state.owns_exam_generator_service = False
    if not production_mongodb:
        if oral_exam_service is None:
            selected_mastery_store = mastery_store or MasteryStore(":memory:")
            selected_oral_exam_service = OralExamService(
                mastery_store=selected_mastery_store
            )
        else:
            selected_oral_exam_service = oral_exam_service
            service_store = oral_exam_service.mastery_store
            if mastery_store is not None and mastery_store is not service_store:
                raise ValueError(
                    "Oral Exam and mastery API must share one mastery store."
                )
            selected_mastery_store = service_store
        chat_app.state.chat_thread_repository = (
            chat_thread_repository or InMemoryChatThreadRepository()
        )
        chat_app.state.oral_exam_service = selected_oral_exam_service
        chat_app.state.mastery_store = selected_mastery_store
    chat_app.state.question_speech_synthesizer = (
        question_speech_synthesizer
        if question_speech_synthesizer is not None
        else GeminiQuestionSpeechSynthesizer()
    )
    chat_app.state.answer_speech_synthesizer = (
        answer_speech_synthesizer
        if answer_speech_synthesizer is not None
        else GeminiAnswerSpeechSynthesizer()
    )
    chat_app.include_router(oral_exam_router)
    chat_app.include_router(mastery_router)

    @chat_app.get("/health")
    async def health() -> dict[str, str | int]:
        return {
            "status": "ok",
            "service": f"{settings.app_name} Chat",
            "version": settings.app_version,
            "corpus_version": settings.corpus_version,
            "corpus_collection": settings.qdrant_collection,
            "corpus_document_count": settings.corpus_document_count,
        }

    @chat_app.get(
        "/courses",
        response_model=PublicCourseCatalogResponse,
    )
    async def public_courses(request: Request) -> PublicCourseCatalogResponse:
        """Return canonical public course names without document metadata."""

        return PublicCourseCatalogResponse(
            courses=[PublicCourseOption(name=name) for name in _public_courses(request)]
        )

    @chat_app.get(
        "/v1/exams/capabilities",
        response_model=ExamCapabilitiesResponse,
    )
    async def exam_capabilities(
        request: Request,
        course: str | None = None,
    ) -> ExamCapabilitiesResponse:
        """Expose safe capabilities for one canonical immutable course."""

        selected = _validated_public_course(course, request)
        if selected is None:
            selected = "Signals and Systems"

        return ExamCapabilitiesResponse.model_validate(
            public_exam_capabilities(
                enabled=bool(chat_app.state.exam_generator_enabled),
                course=selected,
                configured=bool(chat_app.state.exam_generator_configured),
            )
        )

    @chat_app.post(
        "/v1/exams",
        response_model=ExamGenerationResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def generate_exam(
        payload: ExamGenerationApiRequest,
        request: Request,
    ) -> ExamGenerationResponse:
        """Generate only through the explicit, feature-gated exam workflow."""

        if not bool(request.app.state.exam_generator_enabled):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "exam_generator_unavailable",
                    "message": "CoursePilot exam generation is not enabled.",
                },
            )
        if not bool(request.app.state.exam_generator_configured):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "exam_generator_not_configured",
                    "message": "CoursePilot exam generation is not configured yet.",
                },
            )
        try:
            thread_id = _validated_thread_id(payload.thread_id)
            active_course, course_status, _, _ = await _thread_scope(
                request=request,
                thread_id=thread_id,
            )
            if course_status != "valid" or active_course is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "code": "exam_thread_course_unavailable",
                        "message": "Start a valid course chat first.",
                    },
                )
            exam_request = ExamRequest.model_validate(
                payload.model_dump(exclude={"thread_id"})
            )
            with request.app.state.observability.root(
                "coursepilot.exam_generation",
                session_id=thread_id,
                metadata={
                    "app_version": request.app.version,
                    "environment": request.app.state.settings.environment,
                    "api_route": "/v1/exams",
                    "request_mode": "exam",
                    "active_course": active_course,
                    "question_count": exam_request.question_count,
                    "question_type_categories": exam_request.question_types,
                    "total_marks": exam_request.total_marks,
                },
            ) as root:
                response = await request.app.state.exam_generator_service.generate(
                    exam_request,
                    thread_id=thread_id,
                    active_course=active_course,
                )
                diagnostics = response.diagnostics
                root.update(
                    {
                        "outcome_category": "completed",
                        "retrieval_unit_count": diagnostics.unique_evidence_units,
                        "retry_count": diagnostics.technical_retries,
                        "repair_count": (
                            diagnostics.semantic_repairs
                            + diagnostics.replacement_attempts
                        ),
                        "prompt_token_count": diagnostics.prompt_tokens,
                        "completion_token_count": diagnostics.completion_tokens,
                        "total_token_count": diagnostics.total_tokens,
                        "latency_ms": diagnostics.total_latency_ms,
                        "pdf_available": any(
                            value == "available"
                            for value in response.pdf_availability.model_dump().values()
                        ),
                    }
                )
                activity_names = {item.name for item in response.activity}
                for child_name, child_type, trigger in (
                    ("lecture_retrieval", "tool", "exam_evidence_retrieved"),
                    ("blueprint_construction", "span", "exam_blueprint_validated"),
                    ("canonical_validation", "span", "exam_validation_completed"),
                    ("academic_validation", "span", "similarity_check_completed"),
                    ("artifact_persistence", "span", "exam_completed"),
                ):
                    if trigger in activity_names:
                        with observe_current(
                            child_name,
                            as_type=child_type,
                            metadata={"outcome_category": "completed"},
                        ):
                            pass
                for _ in range(diagnostics.generation_requests):
                    with observe_current(
                        "question_generation",
                        as_type="generation",
                        metadata={
                            "provider_name": request.app.state.settings.exam_generator_provider,
                            "model_name": (
                                request.app.state.settings.openai_exam_model
                                if request.app.state.settings.exam_generator_provider == "openai"
                                else request.app.state.settings.generation_model
                            ),
                            "outcome_category": "completed",
                        },
                        model=(
                            request.app.state.settings.openai_exam_model
                            if request.app.state.settings.exam_generator_provider == "openai"
                            else request.app.state.settings.generation_model
                        ),
                    ):
                        pass
                return response
        except HTTPException:
            raise
        except ExamGenerationRejected as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"code": error.code, "message": str(error)},
            ) from None
        except ExamGeneratorUnavailable:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "exam_generator_not_configured",
                    "message": "CoursePilot exam generation is not configured yet.",
                },
            ) from None
        except Exception as error:
            LOGGER.error(
                "CoursePilot exam generation failed safely (%s)",
                type(error).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "code": "exam_generation_failed",
                    "message": "CoursePilot could not create this exam safely.",
                },
            ) from None

    async def _owned_exam_metadata(
        request: Request,
        exam_id: str,
        thread_id: str,
    ) -> ExamArtifactMetadata:
        if not bool(request.app.state.exam_generator_enabled):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="CoursePilot exam generation is not enabled.",
            )
        try:
            cleaned_thread = _validated_thread_id(thread_id)
            return request.app.state.exam_generator_service.repository.metadata(
                exam_id,
                thread_id=cleaned_thread,
            )
        except (ValueError, ExamArtifactNotFound):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Exam artifact was not found.",
            ) from None

    @chat_app.get(
        "/v1/exams/{exam_id}",
        response_model=StudentExamResponse,
    )
    async def student_exam(
        request: Request,
        exam_id: str = Path(min_length=1, max_length=64),
        thread_id: str = "",
    ) -> StudentExamResponse:
        await _owned_exam_metadata(request, exam_id, thread_id)
        try:
            return request.app.state.exam_generator_service.student_view(
                exam_id, thread_id=thread_id
            )
        except ExamArtifactNotFound:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Structured exam artifact was not found.",
            ) from None

    @chat_app.get(
        "/v1/exams/{exam_id}/answer-key",
        response_model=AnswerKeyResponse,
    )
    async def exam_answer_key(
        request: Request,
        exam_id: str = Path(min_length=1, max_length=64),
        thread_id: str = "",
    ) -> AnswerKeyResponse:
        await _owned_exam_metadata(request, exam_id, thread_id)
        try:
            return request.app.state.exam_generator_service.answer_key_view(
                exam_id, thread_id=thread_id
            )
        except ExamArtifactNotFound:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Structured exam artifact was not found.",
            ) from None

    @chat_app.get("/v1/exams/{exam_id}/student.pdf")
    async def student_exam_pdf(
        request: Request,
        exam_id: str = Path(min_length=1, max_length=64),
        thread_id: str = "",
    ) -> Response:
        await _owned_exam_metadata(request, exam_id, thread_id)
        try:
            pdf = request.app.state.exam_generator_service.pdf(
                exam_id, thread_id=thread_id, kind="student"
            )
        except ExamPdfUnavailable:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "pdf_unavailable",
                    "message": "The optional student PDF is unavailable.",
                },
            ) from None
        return Response(
            pdf.content,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{pdf.filename}"'},
        )

    @chat_app.get("/v1/exams/{exam_id}/answer-key.pdf")
    async def answer_key_pdf(
        request: Request,
        exam_id: str = Path(min_length=1, max_length=64),
        thread_id: str = "",
    ) -> Response:
        await _owned_exam_metadata(request, exam_id, thread_id)
        try:
            pdf = request.app.state.exam_generator_service.pdf(
                exam_id, thread_id=thread_id, kind="answer-key"
            )
        except ExamPdfUnavailable:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "pdf_unavailable",
                    "message": "The optional answer-key PDF is unavailable.",
                },
            ) from None
        return Response(
            pdf.content,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{pdf.filename}"'},
        )

    @chat_app.post(
        "/threads",
        response_model=ThreadMetadataResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_course_thread(
        payload: CreateCourseThreadRequest,
        request: Request,
    ) -> ThreadMetadataResponse:
        """Create an empty thread whose canonical course cannot be changed."""

        course = _validated_public_course(payload.course, request)
        assert course is not None
        thread_id = str(uuid4())
        try:
            item = await asyncio.to_thread(
                _thread_repository(request).upsert,
                thread_id=thread_id,
                title=f"{course} chat",
                active_course=course,
            )
        except HTTPException:
            raise
        except Exception as error:
            LOGGER.error(
                "CoursePilot course thread creation failed (%s)",
                type(error).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="CoursePilot could not create this course chat.",
            ) from None
        return ThreadMetadataResponse.model_validate(item.model_dump())

    @chat_app.post(
        "/threads/{thread_id}/attachments",
        response_model=AttachmentMetadata,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_thread_attachment(
        request: Request,
        attachment: UploadFile = File(...),
        thread_id: str = Path(min_length=1, max_length=128),
    ) -> AttachmentMetadata:
        """Validate and retain one bounded upload outside graph state."""

        cleaned_thread = _validated_thread_id(thread_id)
        active_course, course_status, _, _ = await _thread_scope(
            request=request,
            thread_id=cleaned_thread,
        )
        if course_status != "valid" or active_course is None:
            await attachment.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "attachment_thread_mismatch",
                    "message": "Start a valid course conversation before uploading.",
                },
            )
        try:
            content = await attachment.read(MAX_ATTACHMENT_BYTES + 1)
        finally:
            await attachment.close()
        try:
            return await asyncio.to_thread(
                _attachment_repository(request).create,
                thread_id=cleaned_thread,
                course=active_course,
                filename=str(attachment.filename or ""),
                media_type=str(attachment.content_type or ""),
                content=content,
            )
        except AttachmentError as error:
            raise _attachment_http_error(error) from None

    @chat_app.delete(
        "/threads/{thread_id}/attachments/{attachment_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    async def delete_thread_attachment(
        request: Request,
        thread_id: str = Path(min_length=1, max_length=128),
        attachment_id: str = Path(min_length=36, max_length=36),
    ) -> Response:
        """Explicitly discard an unsubmitted or completed attachment."""

        cleaned_thread = _validated_thread_id(thread_id)
        try:
            canonical_id = str(UUID(attachment_id))
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "code": "attachment_not_found",
                    "message": "The attachment was not found.",
                },
            ) from None
        deleted = await asyncio.to_thread(
            _attachment_repository(request).delete,
            canonical_id,
            thread_id=cleaned_thread,
        )
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "code": "attachment_not_found",
                    "message": "The attachment was not found.",
                },
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @chat_app.post(
        "/speech/transcribe",
        response_model=SpeechTranscriptionResponse,
        response_model_exclude_none=False,
    )
    async def transcribe_speech(
        audio: UploadFile = File(...),
        language_hint: str = Form("auto"),
    ) -> SpeechTranscriptionResponse:
        normalized_language_hint = language_hint.strip().casefold()
        if normalized_language_hint not in SPEECH_LANGUAGE_HINTS:
            await audio.close()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Unsupported speech language hint.",
            )
        content_type = str(audio.content_type or "").split(";", 1)[0].casefold()
        if content_type not in SUPPORTED_WAV_CONTENT_TYPES:
            await audio.close()
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Only WAV audio is supported.",
            )
        try:
            wav_audio = await audio.read(MAX_SPEECH_AUDIO_BYTES + 1)
        finally:
            await audio.close()
        _validate_wav_audio(wav_audio)
        try:
            proposed = await asyncio.to_thread(
                chat_app.state.speech_transcriber.transcribe,
                wav_audio,
                language=SPEECH_LANGUAGE_HINTS[normalized_language_hint],
            )
            result = _safe_transcription_result(proposed)
        except SpeechTranscriptionError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="CoursePilot could not transcribe this recording.",
            ) from None
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="CoursePilot could not transcribe this recording.",
            ) from None
        return SpeechTranscriptionResponse(
            transcript=result.transcript,
            language=result.language,
        )

    @chat_app.post(
        "/speech/synthesize",
        response_class=Response,
        summary="Read one public CoursePilot answer aloud",
    )
    async def synthesize_speech(payload: SpeechSynthesisRequest) -> Response:
        """Return transient WAV speech without changing chat or graph state."""

        try:
            spoken_text = prepare_spoken_answer(payload.text)
            wav_audio = await asyncio.wait_for(
                asyncio.to_thread(
                    chat_app.state.answer_speech_synthesizer.synthesize_answer,
                    spoken_text,
                    language=payload.language,
                ),
                timeout=SPEECH_SYNTHESIS_TIMEOUT_SECONDS,
            )
            if not isinstance(wav_audio, bytes):
                raise SpeechSynthesisError(
                    "CoursePilot could not synthesize this answer safely."
                )
            try:
                _validate_wav_audio(wav_audio)
            except HTTPException:
                raise SpeechSynthesisError(
                    "CoursePilot could not synthesize this answer safely."
                ) from None
        except (SpeechSynthesisError, TimeoutError):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="CoursePilot could not synthesize this answer safely.",
            ) from None
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="CoursePilot could not synthesize this answer safely.",
            ) from None
        return Response(
            content=wav_audio,
            media_type="audio/wav",
            headers={
                "Cache-Control": "no-store",
                "X-CoursePilot-Speech-Language": payload.language,
            },
        )

    @chat_app.post(
        "/chat",
        response_model=ChatResponse,
        response_model_exclude_none=True,
    )
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        thread_id = payload.thread_id or str(uuid4())
        return await _execute_chat_turn(
            payload=payload,
            request=request,
            thread_id=thread_id,
        )

    @chat_app.post("/chat/stream")
    async def stream_chat(
        payload: ChatRequest,
        request: Request,
    ) -> StreamingResponse:
        """Execute one chat turn and stream its safe public lifecycle.

        The UTF-8 JSON event order is ``started``, zero or more allowlisted
        ``activity`` events, ``final`` or ``error``, and then ``done``.
        """

        thread_id = payload.thread_id or str(uuid4())
        return StreamingResponse(
            _chat_sse_events(
                payload=payload,
                request=request,
                thread_id=thread_id,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @chat_app.post(
        "/chat/booking-resume",
        response_model=ChatResponse,
        response_model_exclude_none=True,
    )
    async def resume_booking(
        payload: BookingResumeRequest,
        request: Request,
    ) -> ChatResponse:
        """Resume exactly one pending booking approval on the same thread."""

        with request.app.state.observability.root(
            "coursepilot.booking_resume",
            session_id=payload.thread_id,
            metadata={
                "app_version": request.app.version,
                "environment": request.app.state.settings.environment,
                "api_route": "/chat/booking-resume",
                "request_mode": "booking_resume",
                "approval_state": "confirmed" if payload.decision == "confirm" else "cancelled",
            },
        ) as root:
            try:
                response = await _execute_booking_resume(payload=payload, request=request)
            except BaseException as error:
                root.record_error(error)
                raise
            root.update({"outcome_category": response.status})
            return response

    @chat_app.get(
        "/threads",
        response_model=ThreadListResponse,
        response_model_exclude_none=True,
    )
    async def list_threads(request: Request) -> ThreadListResponse:
        """List safe persistent chat metadata, newest first."""

        try:
            threads = await asyncio.to_thread(
                _thread_repository(request).list_threads
            )
        except HTTPException:
            raise
        except Exception as error:
            LOGGER.error(
                "CoursePilot thread list failed (%s)",
                type(error).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="CoursePilot conversation history could not be listed.",
            ) from None
        return ThreadListResponse(
            threads=[
                ThreadMetadataResponse.model_validate(item.model_dump())
                for item in threads
            ]
        )

    @chat_app.get(
        "/threads/{thread_id}/messages",
        response_model=ThreadHistoryResponse,
        response_model_exclude_none=True,
    )
    async def thread_messages(
        request: Request,
        thread_id: str = Path(min_length=1, max_length=128),
    ) -> ThreadHistoryResponse:
        try:
            cleaned_thread_id = _validated_thread_id(thread_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid thread_id.",
            ) from None
        config = {"configurable": {"thread_id": cleaned_thread_id}}
        try:
            snapshot = await _graph_from_request(request).aget_state(config)
        except Exception as error:
            LOGGER.error(
                "CoursePilot thread lookup failed (%s)",
                type(error).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="CoursePilot thread lookup failed.",
            ) from None
        values = getattr(snapshot, "values", None)
        safe_messages = _safe_history_messages(
            values.get("messages") if isinstance(values, Mapping) else None
        )
        try:
            metadata = await asyncio.to_thread(
                _thread_repository(request).get,
                cleaned_thread_id,
            )
            active_course, course_status, _, _ = await _thread_scope(
                request=request,
                thread_id=cleaned_thread_id,
            )
        except HTTPException:
            raise
        if not safe_messages and metadata is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation thread was not found.",
            )
        return ThreadHistoryResponse(
            thread_id=cleaned_thread_id,
            messages=safe_messages,
            active_course=active_course,
            course_status=course_status,
        )

    return chat_app


app = create_chat_app()
