"""Pure, safe helpers for the Streamlit HTTP client."""

from __future__ import annotations

import hashlib
import os
import re
from uuid import UUID
from collections.abc import MutableMapping
from typing import Any, Mapping
from urllib.parse import urlsplit
from zoneinfo import ZoneInfoNotFoundError

import httpx

from app.exam_contracts import CANONICAL_EXAM_COURSES

from app.agents.session_planner import SessionPlan
from app.agents.concept_explainer import ConceptExplanation
from app.agents.exercise_generator import ExerciseSet
from app.scheduling_presentation import format_mapping_time_range

DEFAULT_API_URL = "http://127.0.0.1:8000"
_THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_AGENT_LABELS = {
    "friendly_conversation": "→ Friendly conversation",
    "concept_explainer_specialist": "-> Concept explainer completed",
    "exercise_generator_specialist": "-> Exercise generator completed",
    "input_guard": "✓ Input guard",
    "retrieval_specialist": "→ Retrieval specialist",
    "session_planner_specialist": "→ Session planner completed",
    "tutor_connect_specialist": "→ TutorConnect specialist",
    "scheduling_specialist": "→ Scheduling specialist",
    "evidence_auditor": "→ Evidence auditor",
    "targeted_retrieval": "→ Targeted retrieval",
    "answer_specialist": "→ Answer specialist",
    "multimodal_answer_specialist": "→ Multimodal answer specialist",
    "human_approval": "→ Human approval",
    "output_guard": "✓ Output guard",
    "FINISH": "✓ Finished",
}
_ROUTE_LABELS = {
    "concept_explainer_specialist": "concept explainer",
    "exercise_generator_specialist": "exercise generator",
    "retrieval_specialist": "retrieval specialist",
    "session_planner_specialist": "session planner",
    "tutor_connect_specialist": "tutor connect specialist",
    "scheduling_specialist": "scheduling specialist",
    "evidence_auditor": "evidence auditor",
    "answer_specialist": "answer specialist",
    "multimodal_answer_specialist": "multimodal answer specialist",
    "FINISH": "FINISH",
}
_TOOL_NAMES = {
    "retrieve_course_evidence",
    "retrieve_multi_hop_evidence",
    "get_document_details",
    "list_tutoring_slots",
    "create_tutoring_booking",
    "update_tutoring_booking",
    "cancel_tutoring_booking",
    "send_booking_confirmation",
}
_CLASSIFIER_INTENTS = {
    "grounded_academic_answer",
    "concept_explanation",
    "exercise_generation",
    "session_planning",
    "explicit_visual_question",
    "tutor_discovery",
    "scheduling",
    "clarification_or_unsupported",
}
MAX_THREAD_TITLE_CHARACTERS = 48
SPEECH_LANGUAGE_HINTS = frozenset({"auto", "en", "ar"})
VOICE_THREAD_STATES_KEY = "voice_thread_states"
NEW_VOICE_THREAD_KEY = "__new_chat__"
PENDING_BOOKING_APPROVALS_KEY = "pending_booking_approvals"
BOOKING_CONFIRMATION_PHRASES = frozenset(
    {
        "confirm",
        "yes",
        "yes, confirm",
        "book it",
        "proceed",
        "confirm booking",
    }
)
BOOKING_CANCELLATION_PHRASES = frozenset(
    {
        "cancel",
        "no",
        "no, cancel",
        "stop",
        "do not book",
        "cancel booking",
    }
)
_AMBIGUOUS_APPROVAL_PREFIX = re.compile(
    r"^(?:confirm|yes|book|proceed|cancel|no|stop|do not book|maybe)\b"
)


class ThreadHistoryUnavailable(RuntimeError):
    """Raised when a persisted chat history cannot be loaded safely."""


class ThreadListUnavailable(RuntimeError):
    """Raised when persistent chat metadata cannot be listed safely."""


class CourseCatalogUnavailable(RuntimeError):
    """Raised when canonical course selection cannot be loaded safely."""


class CourseThreadCreationUnavailable(RuntimeError):
    """Raised when a new immutable course thread cannot be created safely."""


class SpeechTranscriptionUnavailable(RuntimeError):
    """Raised when a recording cannot be transcribed safely."""


class SpeechSynthesisUnavailable(RuntimeError):
    """Raised when a public assistant answer cannot be synthesized safely."""


class BookingResumeUnavailable(RuntimeError):
    """Raised when a pending booking cannot be resumed safely."""


class ExamGeneratorUnavailable(RuntimeError):
    """Raised when the explicit Signals exam workflow is unavailable."""


class AttachmentUploadUnavailable(RuntimeError):
    """Raised when a fresh attachment cannot be validated safely."""


def fetch_exam_capabilities(
    client: httpx.Client,
    *,
    api_url: str,
    course: str = "Signals and Systems",
) -> dict[str, Any]:
    try:
        response = client.get(
            f"{api_url.rstrip('/')}/v1/exams/capabilities",
            params={"course": course},
        )
        response.raise_for_status()
        value = response.json()
    except (httpx.HTTPError, ValueError):
        raise ExamGeneratorUnavailable(
            "CoursePilot exam generation is unavailable."
        ) from None
    if (
        not isinstance(value, Mapping)
        or value.get("course") != course
        or value.get("selection") != "explicit_exam_ui_mode"
        or not isinstance(value.get("enabled"), bool)
    ):
        raise ExamGeneratorUnavailable(
            "CoursePilot returned invalid exam capabilities."
        )
    return dict(value)


def build_exam_request(
    *,
    thread_id: str,
    course: str,
    topics: list[str],
    question_count: int,
    difficulty: str,
    question_types: list[str],
    duration_minutes: int,
    total_marks: int | None,
    past_exam_style: bool,
    assignment_style: bool,
) -> dict[str, Any]:
    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("The active conversation ID is invalid")
    if course not in CANONICAL_EXAM_COURSES:
        raise ValueError("The Exam Generator requires a canonical active course")
    cleaned_topics = [" ".join(str(item).split()) for item in topics]
    if not cleaned_topics or any(not item for item in cleaned_topics):
        raise ValueError("Enter at least one exam topic")
    payload: dict[str, Any] = {
        "thread_id": thread_id,
        "course": course,
        "topics": cleaned_topics,
        "question_count": question_count,
        "difficulty": difficulty,
        "question_types": list(question_types),
        "duration_minutes": duration_minutes,
        "total_marks": total_marks,
        "past_exam_style": past_exam_style,
        "assignment_style": assignment_style,
    }
    return payload


def generate_exam(
    client: httpx.Client,
    *,
    api_url: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        response = client.post(
            f"{api_url.rstrip('/')}/v1/exams", json=dict(payload)
        )
        response.raise_for_status()
        value = response.json()
    except (httpx.HTTPError, ValueError):
        raise ExamGeneratorUnavailable(
            "CoursePilot could not create this exam safely."
        ) from None
    exam = value.get("exam") if isinstance(value, Mapping) else None
    student_exam = value.get("student_exam") if isinstance(value, Mapping) else None
    pdf_availability = (
        value.get("pdf_availability") if isinstance(value, Mapping) else None
    )
    if (
        not isinstance(exam, Mapping)
        or not isinstance(student_exam, Mapping)
        or not isinstance(pdf_availability, Mapping)
        or not isinstance(exam.get("exam_id"), str)
        or exam.get("thread_id") != payload.get("thread_id")
        or exam.get("course") != payload.get("course")
        or student_exam.get("exam_id") != exam.get("exam_id")
        or student_exam.get("course") != exam.get("course")
    ):
        raise ExamGeneratorUnavailable(
            "CoursePilot returned invalid exam metadata."
        )
    activity = value.get("activity") if isinstance(value, Mapping) else None
    safe_activity: list[str] = []
    allowed_activity = {
        "exam_request_validated",
        "exam_evidence_retrieved",
        "exam_blueprint_validated",
        "exam_generation_started",
        "exam_validation_completed",
        "similarity_check_completed",
        "exam_repair_attempted",
        "student_pdf_created",
        "answer_key_pdf_created",
        "exam_completed",
    }
    if isinstance(activity, list):
        for item in activity:
            if (
                isinstance(item, Mapping)
                and item.get("type") == "exam"
                and item.get("status") == "completed"
                and item.get("name") in allowed_activity
            ):
                safe_activity.append(str(item["name"]))
    result = {
        "exam": dict(exam),
        "student_exam": dict(student_exam),
        "pdf_availability": dict(pdf_availability),
        "activity": safe_activity,
    }
    return result


def fetch_student_exam(
    client: httpx.Client,
    *,
    api_url: str,
    exam_id: str,
    thread_id: str,
) -> dict[str, Any]:
    return _fetch_structured_exam_projection(
        client,
        api_url=api_url,
        exam_id=exam_id,
        thread_id=thread_id,
        answer_key=False,
    )


def fetch_exam_answer_key(
    client: httpx.Client,
    *,
    api_url: str,
    exam_id: str,
    thread_id: str,
) -> dict[str, Any]:
    return _fetch_structured_exam_projection(
        client,
        api_url=api_url,
        exam_id=exam_id,
        thread_id=thread_id,
        answer_key=True,
    )


def _fetch_structured_exam_projection(
    client: httpx.Client,
    *,
    api_url: str,
    exam_id: str,
    thread_id: str,
    answer_key: bool,
) -> dict[str, Any]:
    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("The active conversation ID is invalid")
    suffix = "/answer-key" if answer_key else ""
    try:
        response = client.get(
            f"{api_url.rstrip('/')}/v1/exams/{exam_id}{suffix}",
            params={"thread_id": thread_id},
        )
        response.raise_for_status()
        value = response.json()
    except (httpx.HTTPError, ValueError):
        raise ExamGeneratorUnavailable(
            "CoursePilot could not load this structured exam safely."
        ) from None
    projection_name = "answer_key" if answer_key else "student_exam"
    exam = value.get("exam") if isinstance(value, Mapping) else None
    projection = value.get(projection_name) if isinstance(value, Mapping) else None
    pdf_availability = (
        value.get("pdf_availability") if isinstance(value, Mapping) else None
    )
    if (
        not isinstance(exam, Mapping)
        or not isinstance(projection, Mapping)
        or not isinstance(pdf_availability, Mapping)
        or exam.get("exam_id") != exam_id
        or exam.get("thread_id") != thread_id
        or projection.get("exam_id") != exam_id
    ):
        raise ExamGeneratorUnavailable(
            "CoursePilot returned an invalid structured exam."
        )
    return {
        "exam": dict(exam),
        projection_name: dict(projection),
        "pdf_availability": dict(pdf_availability),
    }


def download_exam_pdf(
    client: httpx.Client,
    *,
    api_url: str,
    exam_id: str,
    thread_id: str,
    kind: str,
) -> bytes:
    if kind not in {"student", "answer-key"}:
        raise ValueError("The exam artifact kind is invalid")
    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("The active conversation ID is invalid")
    try:
        response = client.get(
            f"{api_url.rstrip('/')}/v1/exams/{exam_id}/{kind}.pdf",
            params={"thread_id": thread_id},
        )
        response.raise_for_status()
    except httpx.HTTPError:
        raise ExamGeneratorUnavailable(
            "CoursePilot could not load this exam artifact."
        ) from None
    if response.headers.get("content-type", "").split(";", 1)[0] != "application/pdf":
        raise ExamGeneratorUnavailable("CoursePilot returned an invalid exam artifact.")
    if not response.content.startswith(b"%PDF-"):
        raise ExamGeneratorUnavailable("CoursePilot returned an invalid exam artifact.")
    return bytes(response.content)


def voice_submission_requested(
    *,
    has_recording: bool,
    send_clicked: bool,
) -> bool:
    """Require an explicit button click for every recorded voice submission."""

    return bool(has_recording and send_clicked)


def thread_title(first_message: str) -> str:
    """Create a deterministic sidebar title from the first user message."""

    cleaned = " ".join(str(first_message).split()) or "New conversation"
    if len(cleaned) <= MAX_THREAD_TITLE_CHARACTERS:
        return cleaned
    return (
        cleaned[: MAX_THREAD_TITLE_CHARACTERS - 3].rstrip(" ,;:-") + "..."
    )


def remember_chat_thread(
    session: MutableMapping[str, Any],
    *,
    thread_id: str,
    first_message: str,
) -> None:
    """Add one session-only thread reference without duplicating it."""

    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("The CoursePilot API returned an invalid thread ID")
    threads = list(session.get("chat_threads") or [])
    if any(
        isinstance(item, Mapping) and item.get("thread_id") == thread_id
        for item in threads
    ):
        return
    threads.append(
        {"thread_id": thread_id, "title": thread_title(first_message)}
    )
    session["chat_threads"] = threads


def start_new_chat(session: MutableMapping[str, Any]) -> None:
    """Clear only the active UI while retaining saved thread references."""

    session["thread_id"] = None
    session["messages"] = []
    session["active_course"] = None
    session["course_status"] = "missing"
    session["course_change_requested"] = False
    session["booking_resume_in_progress"] = False
    session["selected_attachment"] = None
    session["selected_attachment_signature"] = None
    session["attachment_uploader_generation"] = int(
        session.get("attachment_uploader_generation") or 0
    ) + 1
    states = session.get(VOICE_THREAD_STATES_KEY)
    if isinstance(states, Mapping):
        copied = dict(states)
        copied.pop(NEW_VOICE_THREAD_KEY, None)
        session[VOICE_THREAD_STATES_KEY] = copied


def restore_chat_thread(
    session: MutableMapping[str, Any],
    *,
    thread_id: str,
    messages: list[dict[str, str]],
    active_course: str | None = None,
    course_status: str = "missing",
) -> None:
    """Activate messages loaded from the authoritative backend thread."""

    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("The CoursePilot API returned an invalid thread ID")
    session["thread_id"] = thread_id
    if course_status not in {"valid", "missing", "conflicting"}:
        raise ValueError("The CoursePilot thread course status is invalid")
    if course_status == "valid" and not str(active_course or "").strip():
        raise ValueError("The CoursePilot thread course is unavailable")
    session["active_course"] = (
        " ".join(str(active_course).split())
        if course_status == "valid"
        else None
    )
    session["course_status"] = course_status
    session["course_change_requested"] = False
    session["selected_attachment"] = None
    session["selected_attachment_signature"] = None
    session["attachment_uploader_generation"] = int(
        session.get("attachment_uploader_generation") or 0
    ) + 1
    restored = [dict(message) for message in messages]
    answer_occurrences: dict[str, int] = {}
    for message in restored:
        if message.get("role") != "assistant":
            continue
        answer = str(message.get("content") or "")
        occurrence = answer_occurrences.get(answer, 0) + 1
        answer_occurrences[answer] = occurrence
        audio = voice_audio_for_answer(
            session,
            thread_id=thread_id,
            answer=answer,
            occurrence=occurrence,
        )
        if audio is not None:
            message["voice_audio"] = audio
    session["messages"] = restored


def _voice_thread_key(thread_id: str | None) -> str:
    if thread_id is None:
        return NEW_VOICE_THREAD_KEY
    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("The saved conversation ID is invalid")
    return thread_id


def _voice_states(session: Mapping[str, Any]) -> dict[str, Any]:
    value = session.get(VOICE_THREAD_STATES_KEY)
    return dict(value) if isinstance(value, Mapping) else {}


def remember_voice_transcript(
    session: MutableMapping[str, Any],
    *,
    thread_id: str | None,
    transcript: str,
    language: str | None,
) -> None:
    """Store reviewed text only; microphone bytes never enter UI history/state."""

    cleaned = " ".join(str(transcript).split())
    if not cleaned:
        raise ValueError("The voice transcript is unavailable")
    safe_language = language if language in {"en", "ar"} else None
    key = _voice_thread_key(thread_id)
    states = _voice_states(session)
    current = states.get(key)
    state = dict(current) if isinstance(current, Mapping) else {}
    state["transcript"] = cleaned
    state["language"] = safe_language
    states[key] = state
    session[VOICE_THREAD_STATES_KEY] = states


def voice_transcript_for_thread(
    session: Mapping[str, Any],
    *,
    thread_id: str | None,
) -> dict[str, str | None] | None:
    """Return the editable transcript associated with only the active thread."""

    state = _voice_states(session).get(_voice_thread_key(thread_id))
    if not isinstance(state, Mapping):
        return None
    transcript = state.get("transcript")
    language = state.get("language")
    if not isinstance(transcript, str) or not transcript.strip():
        return None
    return {
        "transcript": transcript,
        "language": language if language in {"en", "ar"} else None,
    }


def clear_voice_transcript(
    session: MutableMapping[str, Any],
    *,
    thread_id: str | None,
) -> None:
    """Clear one submitted draft without touching other threads or audio."""

    key = _voice_thread_key(thread_id)
    states = _voice_states(session)
    current = states.get(key)
    if not isinstance(current, Mapping):
        return
    state = dict(current)
    state.pop("transcript", None)
    state.pop("language", None)
    states[key] = state
    session[VOICE_THREAD_STATES_KEY] = states


def move_new_voice_state_to_thread(
    session: MutableMapping[str, Any],
    *,
    thread_id: str,
) -> None:
    """Move a first-turn draft to the API-assigned thread without duplication."""

    key = _voice_thread_key(thread_id)
    states = _voice_states(session)
    new_state = states.pop(NEW_VOICE_THREAD_KEY, None)
    if isinstance(new_state, Mapping):
        merged = dict(states.get(key) or {})
        merged.update(dict(new_state))
        states[key] = merged
    session[VOICE_THREAD_STATES_KEY] = states


def _answer_audio_key(answer: str, occurrence: int) -> str:
    return hashlib.sha256(
        f"{occurrence}\0{answer}".encode("utf-8")
    ).hexdigest()


def remember_voice_audio(
    session: MutableMapping[str, Any],
    *,
    thread_id: str,
    answer: str,
    wav_audio: bytes,
    occurrence: int = 1,
) -> None:
    """Associate transient WAV bytes with one exact public assistant answer."""

    if (
        not isinstance(wav_audio, bytes)
        or len(wav_audio) < 12
        or wav_audio[:4] != b"RIFF"
        or wav_audio[8:12] != b"WAVE"
    ):
        raise ValueError("The answer audio is invalid")
    key = _voice_thread_key(thread_id)
    states = _voice_states(session)
    state = dict(states.get(key) or {})
    audio = dict(state.get("audio_by_answer") or {})
    if (
        isinstance(occurrence, bool)
        or not isinstance(occurrence, int)
        or occurrence < 1
    ):
        raise ValueError("The answer occurrence is invalid")
    audio[_answer_audio_key(answer, occurrence)] = wav_audio
    state["audio_by_answer"] = audio
    states[key] = state
    session[VOICE_THREAD_STATES_KEY] = states


def voice_audio_for_answer(
    session: Mapping[str, Any],
    *,
    thread_id: str,
    answer: str,
    occurrence: int = 1,
) -> bytes | None:
    """Return already-generated audio only; restored history never regenerates it."""

    state = _voice_states(session).get(_voice_thread_key(thread_id))
    if not isinstance(state, Mapping):
        return None
    audio_by_answer = state.get("audio_by_answer")
    if not isinstance(audio_by_answer, Mapping):
        return None
    if (
        isinstance(occurrence, bool)
        or not isinstance(occurrence, int)
        or occurrence < 1
    ):
        return None
    audio = audio_by_answer.get(_answer_audio_key(answer, occurrence))
    return audio if isinstance(audio, bytes) else None


def select_tts_language(
    *,
    detected_language: str | None,
) -> str:
    """Use only safe detected language, never the ASR selector or chat state."""

    if detected_language in {"en", "ar"}:
        return str(detected_language)
    return "auto"


def build_chat_payload(
    message: str,
    *,
    thread_id: str | None,
    course: str | None,
    attachment_id: str | None = None,
) -> dict[str, str]:
    """Build one chat request while preserving a restored thread ID."""

    payload = {"message": message}
    if thread_id:
        if not _THREAD_ID_PATTERN.fullmatch(thread_id):
            raise ValueError("The saved conversation ID is invalid")
        payload["thread_id"] = thread_id
    cleaned_course = str(course or "").strip()
    if cleaned_course:
        payload["course"] = cleaned_course
    if attachment_id:
        try:
            payload["attachment_id"] = str(UUID(attachment_id))
        except ValueError:
            raise ValueError("The selected attachment ID is invalid") from None
    return payload


def upload_chat_attachment(
    client: httpx.Client,
    *,
    api_url: str,
    thread_id: str,
    filename: str,
    media_type: str,
    content: bytes,
) -> dict[str, Any]:
    """Upload one file and retain only the documented safe metadata."""

    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise AttachmentUploadUnavailable("The conversation is unavailable.")
    if not content:
        raise AttachmentUploadUnavailable("The selected attachment is empty.")
    try:
        response = client.post(
            f"{api_url.rstrip('/')}/threads/{thread_id}/attachments",
            files={"attachment": (filename, content, media_type)},
        )
        if response.status_code >= 400:
            detail = response.json().get("detail")
            message = detail.get("message") if isinstance(detail, Mapping) else None
            raise AttachmentUploadUnavailable(
                str(message or "CoursePilot rejected this attachment safely.")
            )
        value = response.json()
    except AttachmentUploadUnavailable:
        raise
    except (httpx.HTTPError, ValueError):
        raise AttachmentUploadUnavailable(
            "CoursePilot could not validate this attachment."
        ) from None
    if not isinstance(value, Mapping):
        raise AttachmentUploadUnavailable(
            "CoursePilot returned invalid attachment metadata."
        )
    try:
        attachment_id = str(UUID(str(value.get("attachment_id") or "")))
    except ValueError:
        raise AttachmentUploadUnavailable(
            "CoursePilot returned invalid attachment metadata."
        ) from None
    safe = {
        "attachment_id": attachment_id,
        "thread_id": str(value.get("thread_id") or ""),
        "course": str(value.get("course") or ""),
        "filename": _display_filename(value.get("filename")),
        "media_type": value.get("media_type"),
        "byte_size": value.get("byte_size"),
        "page_count": value.get("page_count"),
        "image_width": value.get("image_width"),
        "image_height": value.get("image_height"),
        "processing_status": value.get("processing_status"),
    }
    if (
        safe["thread_id"] != thread_id
        or safe["filename"] is None
        or safe["media_type"] not in {"image/png", "image/jpeg", "application/pdf"}
        or not isinstance(safe["byte_size"], int)
        or safe["processing_status"] != "validated"
    ):
        raise AttachmentUploadUnavailable(
            "CoursePilot returned invalid attachment metadata."
        )
    return safe


def delete_chat_attachment(
    client: httpx.Client,
    *,
    api_url: str,
    thread_id: str,
    attachment_id: str,
) -> None:
    """Discard one selected attachment without exposing its content."""

    try:
        canonical_id = str(UUID(attachment_id))
        response = client.delete(
            f"{api_url.rstrip('/')}/threads/{thread_id}/attachments/{canonical_id}"
        )
        response.raise_for_status()
    except (httpx.HTTPError, ValueError):
        raise AttachmentUploadUnavailable(
            "CoursePilot could not remove this attachment safely."
        ) from None


def build_booking_resume_payload(
    *,
    thread_id: str,
    decision: str,
) -> dict[str, str]:
    """Build the only accepted booking-resume command shape."""

    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("The saved conversation ID is invalid")
    if decision not in {"confirm", "cancel"}:
        raise ValueError("The booking decision is invalid")
    return {"thread_id": thread_id, "decision": decision}


def classify_booking_approval_text(value: str) -> str:
    """Classify a complete typed turn without an LLM or fuzzy approval."""

    normalized = " ".join(str(value).strip().casefold().split())
    if normalized in BOOKING_CONFIRMATION_PHRASES:
        return "confirm"
    if normalized in BOOKING_CANCELLATION_PHRASES:
        return "cancel"
    if normalized == "i think so" or _AMBIGUOUS_APPROVAL_PREFIX.match(normalized):
        return "ambiguous"
    return "academic"


def booking_approval_pending(message: Any) -> bool:
    """Return whether the latest safe assistant message needs a decision."""

    return bool(
        isinstance(message, Mapping)
        and message.get("approval_required") is True
        and message.get("status") == "approval_required"
    )


def remember_pending_booking_approval(
    session: MutableMapping[str, Any],
    *,
    response: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist only the safe UI fields needed to render a booking decision."""

    thread_id = response.get("thread_id")
    if (
        not isinstance(thread_id, str)
        or not _THREAD_ID_PATTERN.fullmatch(thread_id)
        or response.get("status") != "approval_required"
    ):
        raise ValueError("The booking approval response is invalid")
    summary = sanitize_booking_workflow(response.get("booking_workflow"))
    if summary is None:
        raise ValueError("The booking approval summary is unavailable")
    approval = {
        "thread_id": thread_id,
        "action": "booking_confirmation",
        "summary": summary,
        "state": "pending",
    }
    existing = session.get(PENDING_BOOKING_APPROVALS_KEY)
    approvals = dict(existing) if isinstance(existing, Mapping) else {}
    approvals[thread_id] = approval
    session[PENDING_BOOKING_APPROVALS_KEY] = approvals
    return dict(approval)


def pending_booking_approval_for_thread(
    session: Mapping[str, Any],
    *,
    thread_id: str | None,
) -> dict[str, Any] | None:
    """Return one safe pending UI record for the active conversation."""

    if not isinstance(thread_id, str) or not _THREAD_ID_PATTERN.fullmatch(thread_id):
        return None
    approvals = session.get(PENDING_BOOKING_APPROVALS_KEY)
    if not isinstance(approvals, Mapping):
        return None
    approval = approvals.get(thread_id)
    if (
        not isinstance(approval, Mapping)
        or approval.get("thread_id") != thread_id
        or approval.get("action") != "booking_confirmation"
        or approval.get("state") != "pending"
    ):
        return None
    summary = sanitize_booking_workflow(approval.get("summary"))
    if summary is None:
        return None
    return {
        "thread_id": thread_id,
        "action": "booking_confirmation",
        "summary": summary,
        "state": "pending",
    }


def resolve_pending_booking_approval(
    session: MutableMapping[str, Any],
    *,
    thread_id: str,
) -> None:
    """Mark one UI approval resolved after a successful backend resume."""

    approvals = session.get(PENDING_BOOKING_APPROVALS_KEY)
    if not isinstance(approvals, Mapping):
        return
    approval = approvals.get(thread_id)
    if not isinstance(approval, Mapping):
        return
    updated = dict(approval)
    updated["state"] = "resolved"
    copied = dict(approvals)
    copied[thread_id] = updated
    session[PENDING_BOOKING_APPROVALS_KEY] = copied


def resume_booking_approval(
    client: httpx.Client,
    *,
    api_url: str,
    thread_id: str,
    decision: str,
) -> dict[str, Any]:
    """Resume a paused booking without creating a chat HumanMessage."""

    payload = build_booking_resume_payload(
        thread_id=thread_id,
        decision=decision,
    )
    try:
        response = client.post(
            f"{api_url.rstrip('/')}/chat/booking-resume",
            json=payload,
        )
        response.raise_for_status()
        return parse_chat_response(response.json())
    except (httpx.HTTPError, ValueError):
        raise BookingResumeUnavailable(
            "CoursePilot could not apply this booking decision safely."
        ) from None


def _parse_thread_history(
    value: Any,
    *,
    expected_thread_id: str,
) -> list[dict[str, str]]:
    if not isinstance(value, Mapping):
        raise ThreadHistoryUnavailable("The conversation history is unavailable.")
    if value.get("thread_id") != expected_thread_id:
        raise ThreadHistoryUnavailable("The conversation history is unavailable.")
    raw_messages = value.get("messages")
    if not isinstance(raw_messages, list):
        raise ThreadHistoryUnavailable("The conversation history is unavailable.")
    messages = []
    for message in raw_messages:
        if not isinstance(message, Mapping):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            messages.append({"role": role, "content": content})
    if not messages:
        raise ThreadHistoryUnavailable("The conversation history is unavailable.")
    return messages


def fetch_thread_history(
    client: httpx.Client,
    *,
    api_url: str,
    thread_id: str,
) -> list[dict[str, str]]:
    """Load one backend thread without retaining a second history store."""

    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ThreadHistoryUnavailable("The saved conversation ID is invalid.")
    try:
        response = client.get(f"{api_url}/threads/{thread_id}/messages")
        if response.status_code == 404:
            raise ThreadHistoryUnavailable(
                "This conversation expired after the CoursePilot backend restarted."
            )
        response.raise_for_status()
        return _parse_thread_history(
            response.json(),
            expected_thread_id=thread_id,
        )
    except ThreadHistoryUnavailable:
        raise
    except (httpx.HTTPError, ValueError):
        raise ThreadHistoryUnavailable(
            "CoursePilot could not load this conversation."
        ) from None


def fetch_thread_snapshot(
    client: httpx.Client,
    *,
    api_url: str,
    thread_id: str,
) -> dict[str, Any]:
    """Load messages plus the backend-authoritative course projection."""

    if not _THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ThreadHistoryUnavailable("The saved conversation ID is invalid.")
    try:
        response = client.get(f"{api_url.rstrip('/')}/threads/{thread_id}/messages")
        if response.status_code == 404:
            raise ThreadHistoryUnavailable(
                "This conversation is no longer available. Start a new course chat."
            )
        response.raise_for_status()
        value = response.json()
    except ThreadHistoryUnavailable:
        raise
    except (httpx.HTTPError, ValueError):
        raise ThreadHistoryUnavailable(
            "CoursePilot could not load this conversation."
        ) from None
    if not isinstance(value, Mapping) or value.get("thread_id") != thread_id:
        raise ThreadHistoryUnavailable("The conversation history is unavailable.")
    course_status = value.get("course_status")
    active_course = value.get("active_course")
    if course_status not in {"valid", "missing", "conflicting"}:
        raise ThreadHistoryUnavailable("The conversation course is unavailable.")
    raw_messages = value.get("messages")
    if not isinstance(raw_messages, list):
        raise ThreadHistoryUnavailable("The conversation history is unavailable.")
    messages = [
        {"role": item["role"], "content": item["content"]}
        for item in raw_messages
        if isinstance(item, Mapping)
        and item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
    ]
    return {
        "thread_id": thread_id,
        "messages": messages,
        "active_course": (
            " ".join(active_course.split())
            if course_status == "valid" and isinstance(active_course, str)
            else None
        ),
        "course_status": course_status,
    }


def fetch_course_catalog(
    client: httpx.Client,
    *,
    api_url: str,
) -> list[str]:
    """Load canonical names from FastAPI without a frontend course list."""

    try:
        response = client.get(f"{api_url.rstrip('/')}/courses")
        response.raise_for_status()
        value = response.json()
    except (httpx.HTTPError, ValueError):
        raise CourseCatalogUnavailable(
            "CoursePilot could not load the supported courses."
        ) from None
    raw = value.get("courses") if isinstance(value, Mapping) else None
    if not isinstance(raw, list):
        raise CourseCatalogUnavailable(
            "CoursePilot could not load the supported courses."
        )
    courses = [
        " ".join(str(item["name"]).split())
        for item in raw
        if isinstance(item, Mapping)
        and isinstance(item.get("name"), str)
        and str(item["name"]).strip()
    ]
    if not courses or len(courses) != len(set(courses)):
        raise CourseCatalogUnavailable(
            "CoursePilot could not load the supported courses."
        )
    return courses


def create_course_thread(
    client: httpx.Client,
    *,
    api_url: str,
    course: str,
) -> dict[str, str]:
    """Create one backend-authoritative immutable course chat."""

    cleaned = " ".join(str(course).split())
    if not cleaned:
        raise CourseThreadCreationUnavailable("Select one supported course.")
    try:
        response = client.post(
            f"{api_url.rstrip('/')}/threads",
            json={"course": cleaned},
        )
        response.raise_for_status()
        value = response.json()
    except (httpx.HTTPError, ValueError):
        raise CourseThreadCreationUnavailable(
            "CoursePilot could not create this course chat."
        ) from None
    thread_id = value.get("thread_id") if isinstance(value, Mapping) else None
    active_course = value.get("active_course") if isinstance(value, Mapping) else None
    if (
        not isinstance(thread_id, str)
        or not _THREAD_ID_PATTERN.fullmatch(thread_id)
        or active_course != cleaned
    ):
        raise CourseThreadCreationUnavailable(
            "CoursePilot returned an invalid course chat."
        )
    return {"thread_id": thread_id, "active_course": cleaned}


def fetch_chat_threads(
    client: httpx.Client,
    *,
    api_url: str,
) -> list[dict[str, str]]:
    """Load allowlisted persistent thread metadata from FastAPI."""

    try:
        response = client.get(f"{api_url}/threads")
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        raise ThreadListUnavailable(
            "CoursePilot could not load previous chats."
        ) from None
    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("threads"), list
    ):
        raise ThreadListUnavailable(
            "CoursePilot could not load previous chats."
        )
    safe: list[dict[str, str]] = []
    for item in payload["threads"][:200]:
        if not isinstance(item, Mapping):
            continue
        thread_id = item.get("thread_id")
        title = item.get("title")
        created_at = item.get("created_at")
        updated_at = item.get("updated_at")
        active_course = item.get("active_course")
        if (
            isinstance(thread_id, str)
            and _THREAD_ID_PATTERN.fullmatch(thread_id)
            and isinstance(title, str)
            and title.strip()
            and isinstance(created_at, str)
            and created_at.strip()
            and isinstance(updated_at, str)
            and updated_at.strip()
        ):
            safe.append(
                {
                    "thread_id": thread_id,
                    "title": " ".join(title.split()),
                    "created_at": created_at,
                    "updated_at": updated_at,
                    **(
                        {"active_course": " ".join(active_course.split())}
                        if isinstance(active_course, str) and active_course.strip()
                        else {}
                    ),
                }
            )
    return safe


def transcribe_wav_audio(
    client: httpx.Client,
    *,
    api_url: str,
    wav_audio: bytes,
    language_hint: str = "auto",
) -> dict[str, str | None]:
    """Post one in-memory WAV recording and parse only safe transcript fields."""

    if not isinstance(wav_audio, bytes) or not wav_audio:
        raise SpeechTranscriptionUnavailable(
            "The voice recording is empty or unavailable."
        )
    if language_hint not in SPEECH_LANGUAGE_HINTS:
        raise SpeechTranscriptionUnavailable(
            "The speech language selection is unsupported."
        )
    try:
        response = client.post(
            f"{api_url}/speech/transcribe",
            data={"language_hint": language_hint},
            files={
                "audio": (
                    "coursepilot-voice.wav",
                    wav_audio,
                    "audio/wav",
                )
            },
        )
        response.raise_for_status()
        value = response.json()
    except (httpx.HTTPError, ValueError):
        raise SpeechTranscriptionUnavailable(
            "CoursePilot could not transcribe this recording."
        ) from None
    if not isinstance(value, Mapping):
        raise SpeechTranscriptionUnavailable(
            "CoursePilot returned an invalid transcription."
        )
    transcript = value.get("transcript")
    language = value.get("language")
    if not isinstance(transcript, str) or not transcript.strip():
        raise SpeechTranscriptionUnavailable(
            "CoursePilot returned an invalid transcription."
        )
    if not isinstance(language, str) or not language.strip():
        language = None
    return {
        "transcript": " ".join(transcript.split()),
        "language": language,
    }


def synthesize_answer_audio(
    client: httpx.Client,
    *,
    api_url: str,
    answer: str,
    language: str = "auto",
) -> bytes:
    """Request one transient WAV rendering of a public assistant answer."""

    if not isinstance(answer, str) or not answer.strip():
        raise SpeechSynthesisUnavailable(
            "The CoursePilot answer is unavailable for speech."
        )
    if language not in SPEECH_LANGUAGE_HINTS:
        raise SpeechSynthesisUnavailable(
            "The answer speech language is unsupported."
        )
    try:
        response = client.post(
            f"{api_url}/speech/synthesize",
            json={"text": answer, "language": language},
        )
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith(
            "audio/wav"
        ):
            raise ValueError("Invalid answer audio response")
        wav_audio = response.content
        if (
            len(wav_audio) < 12
            or wav_audio[:4] != b"RIFF"
            or wav_audio[8:12] != b"WAVE"
        ):
            raise ValueError("Invalid answer audio response")
        return wav_audio
    except (httpx.HTTPError, ValueError):
        raise SpeechSynthesisUnavailable(
            "CoursePilot could not prepare spoken playback for this answer."
        ) from None


def get_api_url(value: str | None = None) -> str:
    """Return one credential-free backend URL for local or deployed use."""

    selected = value
    if selected is None:
        selected = os.getenv("COURSEPILOT_API_URL", DEFAULT_API_URL)
    cleaned = str(selected).strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("COURSEPILOT_API_URL must be a safe HTTP(S) URL")
    return cleaned


def _display_filename(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().replace("\\", "/").rsplit("/", 1)[-1]


def format_citation(citation: Mapping[str, Any]) -> str | None:
    """Format only useful citation metadata and strip any stored path."""

    filename = _display_filename(citation.get("filename"))
    if filename is None:
        return None
    source_id = str(citation.get("source_id") or "")
    unit = citation.get("unit_number")
    citation_unit = str(citation.get("citation_unit") or "").strip()
    if unit is None:
        unit = citation.get("page_number")
        citation_unit = "page"
    if unit is None:
        if source_id.startswith("U"):
            return f"[{source_id}] Uploaded image"
        return filename
    label = citation_unit.capitalize() if citation_unit else "Page"
    if source_id.startswith("U"):
        if citation_unit == "image":
            return f"[{source_id}] Uploaded image"
        return f"[{source_id}] Uploaded PDF - {label} {unit}"
    return f"{filename} — {label} {unit}"


def format_booking_time_range(value: Mapping[str, Any]) -> str | None:
    """Render aware booking instants in the declared IANA timezone."""

    try:
        return format_mapping_time_range(value)
    except (KeyError, TypeError, ValueError, ZoneInfoNotFoundError):
        return None


def sanitize_activity(value: Any) -> list[dict[str, Any]]:
    """Retain only the documented safe activity event fields."""

    events = value if isinstance(value, list) else []
    safe: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, Mapping):
            continue
        event_type = event.get("type")
        name = event.get("name")
        if event_type == "course_skill" and name == "course_skill":
            family = event.get("discipline_family")
            skill_id = event.get("course_skill_id")
            version = event.get("course_skill_version")
            supported = event.get("supported_exercise_types")
            allowed_families = {
                "mathematical_engineering",
                "programming_computational",
                "database_structured_systems",
                "conceptual_theoretical",
                "language_humanities",
            }
            allowed_types = {
                "conceptual", "calculation", "application", "analysis", "code", "comparison"
            }
            if (
                event.get("status") == "selected"
                and isinstance(skill_id, str)
                and re.fullmatch(r"course-skill-[a-z0-9-]+", skill_id)
                and version == "1.0"
                and family in allowed_families
                and isinstance(supported, list)
                and 1 <= len(supported) <= 6
                and all(item in allowed_types for item in supported)
            ):
                safe.append(
                    {
                        "type": "course_skill",
                        "name": "course_skill",
                        "status": "selected",
                        "course_skill_id": skill_id,
                        "course_skill_version": version,
                        "discipline_family": family,
                        "supported_exercise_types": list(supported),
                    }
                )
            continue
        if event_type == "agent":
            if name == "supervisor":
                destination = event.get("destination")
                if destination in _ROUTE_LABELS:
                    safe.append(
                        {
                            "type": "agent",
                            "name": "supervisor",
                            "destination": destination,
                        }
                    )
            elif name in _AGENT_LABELS:
                safe.append({"type": "agent", "name": name})
            continue
        if (
            event_type == "tool"
            and name in _TOOL_NAMES
            and event.get("status") in {"completed", "failed"}
        ):
            clean_event: dict[str, Any] = {
                "type": "tool",
                "name": name,
                "status": event["status"],
            }
            result_count = event.get("result_count")
            if isinstance(result_count, int) and not isinstance(
                result_count, bool
            ):
                clean_event["result_count"] = min(
                    max(result_count, 0), 5
                )
            if name == "retrieve_course_evidence":
                retrieval_strategy = event.get("retrieval_strategy")
                if retrieval_strategy in {"single_query", "multi_query"}:
                    clean_event["retrieval_strategy"] = retrieval_strategy
                subquery_count = event.get("subquery_count")
                if isinstance(subquery_count, int) and not isinstance(
                    subquery_count, bool
                ):
                    clean_event["subquery_count"] = min(max(subquery_count, 1), 3)
                candidates_fused = event.get("candidates_fused")
                if isinstance(candidates_fused, int) and not isinstance(
                    candidates_fused, bool
                ):
                    clean_event["candidates_fused"] = min(
                        max(candidates_fused, 0), 15
                    )
                final_count = event.get("final_evidence_unit_count")
                if isinstance(final_count, int) and not isinstance(
                    final_count, bool
                ):
                    clean_event["final_evidence_unit_count"] = min(
                        max(final_count, 0), 5
                    )
            if name == "retrieve_multi_hop_evidence":
                retrieval_mode = event.get("retrieval_mode")
                if retrieval_mode in {
                    "within_course_multi_hop",
                    "explicit_cross_course_multi_hop",
                }:
                    clean_event["retrieval_mode"] = retrieval_mode
                hop_count = event.get("hop_count")
                if isinstance(hop_count, int) and not isinstance(
                    hop_count, bool
                ):
                    clean_event["hop_count"] = min(max(hop_count, 0), 2)
                seed_count = event.get("seed_candidate_count")
                if isinstance(seed_count, int) and not isinstance(
                    seed_count, bool
                ):
                    clean_event["seed_candidate_count"] = min(
                        max(seed_count, 0), 5
                    )
                expanded_count = event.get("expanded_candidate_count")
                if isinstance(expanded_count, int) and not isinstance(
                    expanded_count, bool
                ):
                    clean_event["expanded_candidate_count"] = min(
                        max(expanded_count, 0), 100000
                    )
                scope = event.get("scope")
                if scope in {"within_course", "explicit_cross_course"}:
                    clean_event["scope"] = scope
            safe.append(clean_event)
            continue
        if (
            event_type == "approval"
            and name == "booking_confirmation"
            and event.get("status") in {"approved", "rejected", "waiting"}
        ):
            safe.append(
                {
                    "type": "approval",
                    "name": "booking_confirmation",
                    "status": event["status"],
                }
            )
            continue
        if (
            event_type == "a2a"
            and name == "TutorConnect"
            and event.get("status") in {"completed", "failed"}
        ):
            clean_event = {
                "type": "a2a",
                "name": "TutorConnect",
                "status": event["status"],
            }
            result_count = event.get("result_count")
            if isinstance(result_count, int) and not isinstance(
                result_count, bool
            ):
                clean_event["result_count"] = min(max(result_count, 0), 5)
            safe.append(clean_event)
            continue
        if (
            event_type == "multimodal"
            and name == "visual_evidence"
            and event.get("status") in {"completed", "failed", "unavailable"}
        ):
            result_count = event.get("result_count")
            safe.append(
                {
                    "type": "multimodal",
                    "name": "visual_evidence",
                    "status": event["status"],
                    "result_count": (
                        min(max(result_count, 0), 5)
                        if isinstance(result_count, int)
                        and not isinstance(result_count, bool)
                        else 0
                    ),
                }
            )
            continue
        if (
            event_type == "attachment"
            and name == "fresh_attachment"
            and event.get("status") in {"validated", "completed", "failed"}
            and event.get("media_type")
            in {"image/png", "image/jpeg", "application/pdf"}
        ):
            clean_event = {
                "type": "attachment",
                "name": "fresh_attachment",
                "status": event["status"],
                "media_type": event["media_type"],
                "result_count": min(max(event.get("result_count", 0), 0), 5)
                if isinstance(event.get("result_count", 0), int)
                and not isinstance(event.get("result_count", 0), bool)
                else 0,
            }
            page_count = event.get("page_count")
            if isinstance(page_count, int) and 1 <= page_count <= 10:
                clean_event["page_count"] = page_count
            safe.append(clean_event)
            continue
        if (
            event_type == "reassessment"
            and name == "multimodal_evidence"
            and event.get("status")
            in {"recovered", "remained_unsupported", "failed_safely"}
        ):
            safe.append(
                {
                    "type": "reassessment",
                    "name": "multimodal_evidence",
                    "status": event["status"],
                }
            )
            continue
        if (
            event_type == "classifier"
            and name == "classify_coursepilot_intent"
            and event.get("predicted_intent") in _CLASSIFIER_INTENTS
        ):
            confidence = event.get("confidence")
            latency = event.get("inference_latency_ms")
            version = str(event.get("model_version") or "")[:120]
            if (
                isinstance(confidence, (int, float))
                and not isinstance(confidence, bool)
                and 0 <= float(confidence) <= 1
                and isinstance(latency, (int, float))
                and not isinstance(latency, bool)
                and 0 <= float(latency) <= 60_000
                and version
            ):
                safe.append(
                    {
                        "type": "classifier",
                        "name": "classify_coursepilot_intent",
                        "predicted_intent": event["predicted_intent"],
                        "confidence": round(float(confidence), 3),
                        "low_confidence": bool(event.get("low_confidence")),
                        "model_version": version,
                        "inference_latency_ms": round(float(latency), 1),
                    }
                )
    return safe


def format_activity_event(event: Mapping[str, Any]) -> str | None:
    """Create one compact display line from a sanitized activity event."""

    event_type = event.get("type")
    name = event.get("name")
    if event_type == "course_skill" and name == "course_skill":
        label = {
            "mathematical_engineering": "mathematical/engineering",
            "programming_computational": "programming/computational",
            "database_structured_systems": "database/structured systems",
            "conceptual_theoretical": "conceptual/theoretical",
            "language_humanities": "language/humanities",
        }.get(str(event.get("discipline_family")))
        return f"Course skill: {label}" if label else None
    if event_type == "classifier" and name == "classify_coursepilot_intent":
        confidence = event.get("confidence")
        latency = event.get("inference_latency_ms")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            return None
        if not isinstance(latency, (int, float)) or isinstance(latency, bool):
            return None
        qualifier = "low confidence" if event.get("low_confidence") else "advisory"
        return (
            "Classifier tool: "
            f"{event.get('predicted_intent')} "
            f"({float(confidence):.3f}, {qualifier}, {float(latency):.1f} ms)"
        )
    if event_type == "agent" and name == "supervisor":
        destination = event.get("destination")
        label = _ROUTE_LABELS.get(str(destination))
        return f"→ Supervisor → {label}" if label else None
    if event_type == "agent":
        return _AGENT_LABELS.get(str(name))
    if event_type == "a2a" and name == "TutorConnect":
        if event.get("status") == "failed":
            return "⚠ A2A: TutorConnect failed safely"
        count = event.get("result_count")
        if event.get("status") == "completed" and isinstance(count, int):
            suffix = "option" if count == 1 else "options"
            return f"⇄ A2A: TutorConnect — received {count} tutoring {suffix}"
        return None
    if event_type == "approval" and name == "booking_confirmation":
        return {
            "waiting": "⏸ Waiting for booking confirmation",
            "approved": "✓ Booking action confirmed",
            "rejected": "✓ Booking action cancelled",
        }.get(str(event.get("status")))
    if event_type == "multimodal" and name == "visual_evidence":
        status = event.get("status")
        count = event.get("result_count")
        if status == "completed" and isinstance(count, int):
            suffix = "unit" if count == 1 else "units"
            return f"✓ Multimodal evidence — inspected {count} retrieved {suffix}"
        if status in {"failed", "unavailable"}:
            return "⚠ Multimodal evidence was unavailable"
        return None
    if event_type == "attachment" and name == "fresh_attachment":
        if event.get("status") == "validated":
            page_count = event.get("page_count")
            suffix = f" ({page_count} pages)" if isinstance(page_count, int) else ""
            return f"Attachment validated{suffix}"
        if event.get("status") == "completed":
            count = event.get("result_count")
            return f"Uploaded material inspected ({count} visual unit(s))"
        if event.get("status") == "failed":
            return "Uploaded material inspection failed safely"
        return None
    if event_type == "reassessment" and name == "multimodal_evidence":
        return "Multimodal evidence reassessed once using the same evidence."
    if event_type != "tool" or name not in _TOOL_NAMES:
        return None
    status = event.get("status")
    if status == "failed":
        return f"⚠ MCP tool failed safely: {name}"
    if status != "completed":
        return None
    count = event.get("result_count")
    if name in {
        "retrieve_course_evidence",
        "retrieve_multi_hop_evidence",
    } and isinstance(count, int):
        if name == "retrieve_multi_hop_evidence":
            hop_count = event.get("hop_count")
            scope = {
                "within_course": "within-course",
                "explicit_cross_course": "explicit cross-course",
            }.get(str(event.get("scope")), "bounded")
            hop_label = (
                f", {hop_count} hop(s)" if isinstance(hop_count, int) else ""
            )
            return (
                f"🔧 MCP tool: {name} — retrieved {count} evidence "
                f"source(s), {scope}{hop_label}"
            )
        if event.get("retrieval_strategy") == "multi_query":
            subqueries = event.get("subquery_count")
            fused = event.get("candidates_fused")
            final_count = event.get("final_evidence_unit_count", count)
            if all(
                isinstance(value, int)
                for value in (subqueries, fused, final_count)
            ):
                return (
                    f"MCP tool: {name} - multi-query retrieval; "
                    f"{subqueries} subqueries, {fused} candidates fused, "
                    f"{final_count} final evidence unit(s)"
                )
        return f"🔧 MCP tool: {name} — retrieved {count} evidence source(s)"
    return f"🔧 MCP tool: {name} — completed"


def sanitize_session_plan(value: Any) -> dict[str, Any] | None:
    """Retain only a fully validated safe plan from the chat response."""

    if not isinstance(value, Mapping):
        return None
    try:
        return SessionPlan.model_validate(value).model_dump(mode="json")
    except (TypeError, ValueError):
        return None


def sanitize_concept_explanation(value: Any) -> dict[str, Any] | None:
    """Retain only a fully validated structured explanation."""

    if not isinstance(value, Mapping):
        return None
    try:
        return ConceptExplanation.model_validate(value).model_dump(mode="json")
    except (TypeError, ValueError):
        return None


def sanitize_exercise_set(value: Any) -> dict[str, Any] | None:
    """Retain only a fully validated structured exercise set."""

    if not isinstance(value, Mapping):
        return None
    try:
        return ExerciseSet.model_validate(value).model_dump(mode="json")
    except (TypeError, ValueError):
        return None


def parse_chat_response(value: Any) -> dict[str, Any]:
    """Validate a backend response and discard any undocumented fields."""

    if not isinstance(value, Mapping):
        raise ValueError("The CoursePilot API returned an invalid response")
    thread_id = value.get("thread_id")
    answer = value.get("answer")
    status = value.get("status")
    if (
        not isinstance(thread_id, str)
        or not _THREAD_ID_PATTERN.fullmatch(thread_id)
        or not isinstance(answer, str)
        or not isinstance(status, str)
    ):
        raise ValueError("The CoursePilot API returned an invalid response")
    citations = []
    raw_citations = value.get("citations")
    if isinstance(raw_citations, list):
        for citation in raw_citations[:5]:
            if not isinstance(citation, Mapping):
                continue
            label = format_citation(citation)
            if label:
                citations.append(label)
    return {
        "thread_id": thread_id,
        "answer": answer,
        "citations": citations,
        "activity": sanitize_activity(value.get("activity")),
        "status": status,
        "evidence_mode": (
            "hybrid" if value.get("evidence_mode") == "hybrid" else "text"
        ),
        "visual_units_used": (
            min(max(value.get("visual_units_used"), 0), 5)
            if isinstance(value.get("visual_units_used"), int)
            and not isinstance(value.get("visual_units_used"), bool)
            else 0
        ),
        "tutor_options": sanitize_tutor_options(value.get("tutor_options")),
        "available_slots": sanitize_available_slots(value.get("available_slots")),
        "booking_workflow": sanitize_booking_workflow(value.get("booking_workflow")),
        "booking_result": sanitize_booking_result(value.get("booking_result")),
        "approval_required": value.get("approval_required") is True,
        "session_plan": sanitize_session_plan(value.get("session_plan")),
        "concept_explanation": sanitize_concept_explanation(
            value.get("concept_explanation")
        ),
        "exercise_set": sanitize_exercise_set(value.get("exercise_set")),
    }


def sanitize_available_slots(value: Any) -> list[dict[str, Any]]:
    items = value if isinstance(value, list) else []
    safe = []
    for item in items[:5]:
        if not isinstance(item, Mapping):
            continue
        if all(isinstance(item.get(key), str) for key in ("start_time", "end_time", "timezone")) and isinstance(item.get("number"), int):
            safe.append({key: item[key] for key in ("number", "start_time", "end_time", "timezone")})
    return safe


def sanitize_booking_workflow(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    fields = (
        "tutor_display_name", "course", "topic", "start_time", "end_time",
        "timezone", "confirmation_email", "status", "email_delivery_status",
    )
    return {field: value[field] for field in fields} if all(field in value for field in fields) else None


def sanitize_booking_result(value: Any) -> dict[str, str] | None:
    if not isinstance(value, Mapping):
        return None
    result = {key: value[key] for key in ("status", "calendar_status", "email_status") if isinstance(value.get(key), str)}
    return result or None


def sanitize_tutor_options(value: Any) -> list[dict[str, Any]]:
    """Retain only public synthetic tutor fields from the chat response."""

    items = value if isinstance(value, list) else []
    safe: list[dict[str, Any]] = []
    required_strings = (
        "tutor_display_name",
        "tutor_specialism",
        "supported_course",
        "supported_topic",
        "availability_description",
        "timezone",
    )
    for item in items[:5]:
        if (
            not isinstance(item, Mapping)
            or item.get("synthetic_identity") is not True
        ):
            continue
        if not all(
            isinstance(item.get(key), str) and item[key].strip()
            for key in required_strings
        ):
            continue
        duration = item.get("proposed_duration_minutes")
        mode = item.get("tutoring_mode")
        availability = item.get("availability_status")
        if (
            not isinstance(duration, int)
            or isinstance(duration, bool)
            or not 15 <= duration <= 180
            or mode not in {"online", "unspecified"}
            or availability != "placeholder_unconfirmed"
        ):
            continue
        reasons = item.get("match_reasons")
        clean_reasons = [
            " ".join(reason.split())
            for reason in reasons or []
            if isinstance(reason, str) and reason.strip()
        ][:5]
        safe.append(
            {
                key: " ".join(str(item[key]).split())
                for key in required_strings
            }
            | {
                "synthetic_identity": True,
                "proposed_duration_minutes": duration,
                "tutoring_mode": mode,
                "availability_status": availability,
                "match_reasons": clean_reasons,
            }
        )
    return safe


def format_tutor_option(option: Mapping[str, Any]) -> str:
    """Format one already-sanitized synthetic tutoring option."""

    reasons = "; ".join(option.get("match_reasons") or []) or "Course/topic match"
    return (
        f"**{option['tutor_display_name']}** — {option['tutor_specialism']}  \n"
        f"Course/topic: {option['supported_course']} / "
        f"{option['supported_topic']}  \n"
        f"Session: {option['proposed_duration_minutes']} minutes, "
        f"{option['tutoring_mode']}  \n"
        f"Availability: {option['availability_description']} "
        f"({option['timezone']})  \n"
        f"Fit: {reasons}"
    )
