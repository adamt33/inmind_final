"""Safe HTTP and session helpers for the separate Oral Exam Streamlit app."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any, Mapping

import httpx

from app.mastery import validate_student_id
from app.streamlit_client import format_citation

MAX_EXAM_QUESTIONS = 8
ORAL_EXAM_SESSION_DEFAULTS: dict[str, Any] = {
    "oral_exam_student_id": "",
    "oral_exam_id": None,
    "oral_exam_question": None,
    "oral_exam_answer_text": "",
    "oral_exam_grading": None,
    "oral_exam_progress": None,
    "oral_exam_final_report": None,
    "oral_exam_transcription_language": None,
    "oral_exam_question_audio": None,
    "oral_exam_question_audio_identity": None,
    "oral_exam_mastery": None,
}


class OralExamApiUnavailable(RuntimeError):
    """Raised when the oral-exam API cannot return a safe valid response."""


def initialize_oral_exam_state(session: MutableMapping[str, Any]) -> None:
    """Initialize only namespaced Oral Exam UI state."""

    for key, default in ORAL_EXAM_SESSION_DEFAULTS.items():
        if key not in session:
            session[key] = default


def reset_oral_exam_state(session: MutableMapping[str, Any]) -> None:
    """Clear the active exam UI without touching normal chat state."""

    for key, default in ORAL_EXAM_SESSION_DEFAULTS.items():
        session[key] = default
    for key in list(session):
        if str(key).startswith("oral_exam_answer_editor_") or str(key).startswith(
            "oral_exam_confirmed_"
        ):
            del session[key]


def apply_transcription_to_exam_state(
    session: MutableMapping[str, Any],
    *,
    transcript: str,
    language: str | None,
    question_number: int,
) -> None:
    """Stage editable ASR text without grading or making an answer request."""

    cleaned = " ".join(str(transcript).split())
    if not cleaned:
        raise ValueError("The transcription is blank")
    session["oral_exam_answer_text"] = cleaned
    session[f"oral_exam_answer_editor_{question_number}"] = cleaned
    session["oral_exam_transcription_language"] = (
        language.strip() if isinstance(language, str) and language.strip() else None
    )


def build_start_exam_payload(
    *,
    student_id: str,
    course: str,
    topic: str,
    question_count: int,
) -> dict[str, Any]:
    """Build the bounded start request used by the oral-exam endpoint."""

    cleaned_course = " ".join(str(course).split())
    cleaned_topic = " ".join(str(topic).split())
    if not cleaned_course or not cleaned_topic:
        raise ValueError("Course and topic are required")
    if (
        isinstance(question_count, bool)
        or not isinstance(question_count, int)
        or not 1 <= question_count <= MAX_EXAM_QUESTIONS
    ):
        raise ValueError("Question count must be from 1 to 8")
    return {
        "student_id": validate_student_id(student_id),
        "course": cleaned_course,
        "topic": cleaned_topic,
        "question_count": question_count,
    }


def build_confirmed_answer_payload(
    *,
    question_number: int,
    answer_text: str,
    confirmed: bool,
) -> dict[str, Any]:
    """Build an answer request only after explicit student confirmation."""

    if confirmed is not True:
        raise ValueError("The student must confirm the reviewed answer")
    if (
        isinstance(question_number, bool)
        or not isinstance(question_number, int)
        or not 1 <= question_number <= MAX_EXAM_QUESTIONS
    ):
        raise ValueError("Invalid oral-exam question number")
    cleaned = " ".join(str(answer_text).split())
    if not cleaned:
        raise ValueError("The confirmed answer is blank")
    return {
        "question_number": question_number,
        "answer_text": cleaned,
        "confirmed": True,
    }


def _safe_string_list(value: Any, *, maximum: int = 20) -> list[str]:
    if not isinstance(value, list):
        return []
    return [
        cleaned
        for item in value[:maximum]
        if isinstance(item, str) and (cleaned := " ".join(item.split()))
    ]


def _safe_citations(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    safe = []
    for citation in value[:25]:
        if not isinstance(citation, Mapping):
            continue
        label = format_citation(citation)
        document_id = citation.get("document_id")
        if label is None or not isinstance(document_id, str) or not document_id.strip():
            continue
        safe.append(
            {
                "label": label,
                "document_id": document_id.strip(),
                "course": str(citation.get("course") or "").strip(),
                "source_id": str(citation.get("source_id") or "").strip(),
            }
        )
    return safe


def _parse_question(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Invalid oral-exam question")
    number = value.get("question_number")
    question_text = value.get("question_text")
    if (
        not isinstance(number, int)
        or isinstance(number, bool)
        or not 1 <= number <= MAX_EXAM_QUESTIONS
        or not isinstance(question_text, str)
        or not question_text.strip()
    ):
        raise ValueError("Invalid oral-exam question")
    return {
        "question_number": number,
        "question_text": " ".join(question_text.split()),
        "topic": str(value.get("topic") or "").strip(),
        "concept": str(value.get("concept") or "").strip(),
        "citations": _safe_citations(value.get("citations")),
        "adaptive_follow_up": value.get("adaptive_follow_up") is True,
        "adaptive_source_question_number": (
            value.get("adaptive_source_question_number")
            if isinstance(value.get("adaptive_source_question_number"), int)
            and not isinstance(value.get("adaptive_source_question_number"), bool)
            else None
        ),
        "adaptive_target_concepts": _safe_string_list(
            value.get("adaptive_target_concepts"),
            maximum=8,
        ),
        "adaptive_recovery_successful": (
            value.get("adaptive_recovery_successful")
            if isinstance(value.get("adaptive_recovery_successful"), bool)
            else None
        ),
    }


def _question_audio_identity(
    *,
    exam_id: str,
    question: Mapping[str, Any],
) -> tuple[str, int, str]:
    parsed = _parse_question(question)
    cleaned_exam_id = str(exam_id).strip()
    if not cleaned_exam_id:
        raise ValueError("Invalid oral-exam identifier")
    return (
        cleaned_exam_id,
        parsed["question_number"],
        parsed["question_text"],
    )


def clear_question_audio(session: MutableMapping[str, Any]) -> None:
    """Discard transient question audio without touching academic exam state."""

    session["oral_exam_question_audio"] = None
    session["oral_exam_question_audio_identity"] = None


def set_current_exam_question(
    session: MutableMapping[str, Any],
    question: Mapping[str, Any] | None,
) -> None:
    """Store a question and invalidate audio whenever its identity changes."""

    current = session.get("oral_exam_question")
    if current != question:
        clear_question_audio(session)
    session["oral_exam_question"] = question


def store_question_audio(
    session: MutableMapping[str, Any],
    *,
    exam_id: str,
    question: Mapping[str, Any],
    wav_audio: bytes,
) -> None:
    """Attach validated transient WAV bytes to one exact displayed question."""

    if (
        not isinstance(wav_audio, bytes)
        or len(wav_audio) < 12
        or wav_audio[:4] != b"RIFF"
        or wav_audio[8:12] != b"WAVE"
    ):
        raise ValueError("Invalid question audio")
    session["oral_exam_question_audio"] = wav_audio
    session["oral_exam_question_audio_identity"] = _question_audio_identity(
        exam_id=exam_id,
        question=question,
    )


def get_question_audio(
    session: MutableMapping[str, Any],
    *,
    exam_id: str,
    question: Mapping[str, Any],
) -> bytes | None:
    """Return audio only when it belongs to the exact current question."""

    expected = _question_audio_identity(exam_id=exam_id, question=question)
    if session.get("oral_exam_question_audio_identity") != expected:
        return None
    audio = session.get("oral_exam_question_audio")
    return audio if isinstance(audio, bytes) else None


def _parse_progress(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError("Invalid oral-exam progress")
    keys = (
        "answered_questions",
        "generated_questions",
        "requested_questions",
        "hard_question_cap",
    )
    result: dict[str, int] = {}
    for key in keys:
        item = value.get(key)
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError("Invalid oral-exam progress")
        result[key] = item
    if (
        not 1 <= result["requested_questions"] <= MAX_EXAM_QUESTIONS
        or result["hard_question_cap"] != MAX_EXAM_QUESTIONS
        or result["answered_questions"] > result["generated_questions"]
        or result["generated_questions"] > result["requested_questions"]
    ):
        raise ValueError("Invalid oral-exam progress")
    return result


def _parse_scores(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError("Invalid oral-exam score")
    bounds = {
        "factual_accuracy": 4,
        "completeness": 3,
        "conceptual_understanding": 3,
    }
    scores: dict[str, int] = {}
    for key, maximum in bounds.items():
        score = value.get(key)
        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or not 0 <= score <= maximum
        ):
            raise ValueError("Invalid oral-exam score")
        scores[key] = score
    return scores


def _parse_grading(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Invalid oral-exam grading")
    scores = _parse_scores(value.get("scores"))
    total = value.get("total_score")
    feedback = value.get("improvement_feedback")
    if (
        not isinstance(total, int)
        or isinstance(total, bool)
        or total != sum(scores.values())
        or not isinstance(feedback, str)
        or not feedback.strip()
    ):
        raise ValueError("Invalid oral-exam grading")
    return {
        "scores": scores,
        "total_score": total,
        "correct_points": _safe_string_list(value.get("correct_points")),
        "missing_or_incorrect_points": _safe_string_list(
            value.get("missing_or_incorrect_points")
        ),
        "misconceptions": _safe_string_list(value.get("misconceptions")),
        "improvement_feedback": " ".join(feedback.split()),
        "demonstrated_concepts": _safe_string_list(
            value.get("demonstrated_concepts")
        ),
        "weak_concepts": _safe_string_list(value.get("weak_concepts")),
        "needs_follow_up": value.get("needs_follow_up") is True,
        "citations": _safe_citations(value.get("citations")),
    }


def _parse_final_report(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Invalid final oral-exam report")
    overall = value.get("overall_score_percent")
    maximum = value.get("maximum_score_per_question")
    feedback = value.get("overall_feedback")
    if (
        not isinstance(overall, (int, float))
        or isinstance(overall, bool)
        or not 0 <= float(overall) <= 100
        or maximum != 10
        or not isinstance(feedback, str)
        or not feedback.strip()
    ):
        raise ValueError("Invalid final oral-exam report")

    per_question = []
    raw_per_question = value.get("per_question")
    if isinstance(raw_per_question, list):
        for item in raw_per_question[:MAX_EXAM_QUESTIONS]:
            if not isinstance(item, Mapping):
                continue
            number = item.get("question_number")
            score = item.get("score")
            if (
                isinstance(number, int)
                and not isinstance(number, bool)
                and isinstance(score, int)
                and not isinstance(score, bool)
                and 1 <= number <= MAX_EXAM_QUESTIONS
                and 0 <= score <= 10
            ):
                per_question.append(
                    {
                        "question_number": number,
                        "concept": str(item.get("concept") or "").strip(),
                        "score": score,
                        "adaptive_follow_up": item.get("adaptive_followup") is True,
                        "triggered_adaptive_follow_up": (
                            item.get("triggered_adaptive_followup") is True
                        ),
                    }
                )

    adaptation_history = []
    raw_adaptation = value.get("adaptation_history")
    if isinstance(raw_adaptation, list):
        for item in raw_adaptation[:MAX_EXAM_QUESTIONS]:
            if isinstance(item, Mapping) and isinstance(
                item.get("question_number"), int
            ):
                adaptation_history.append(
                    {
                        "question_number": item["question_number"],
                        "adaptive_follow_up": item.get("adaptive_followup") is True,
                        "triggered_adaptive_follow_up": (
                            item.get("triggered_adaptive_followup") is True
                        ),
                        "adaptive_source_question_number": (
                            item.get("adaptive_source_question_number")
                            if isinstance(
                                item.get("adaptive_source_question_number"), int
                            )
                            and not isinstance(
                                item.get("adaptive_source_question_number"), bool
                            )
                            else None
                        ),
                        "adaptive_target_concepts": _safe_string_list(
                            item.get("adaptive_target_concepts"),
                            maximum=8,
                        ),
                        "recovery_status": (
                            item.get("recovery_status")
                            if item.get("recovery_status")
                            in {"recovered", "not_recovered"}
                            else None
                        ),
                    }
                )

    weak_observed = _safe_string_list(value.get("weak_concepts_observed"))
    recovered = _safe_string_list(value.get("recovered_concepts"))
    remaining = _safe_string_list(value.get("remaining_weak_concepts"))
    legacy_weak = _safe_string_list(value.get("weak_concepts"))
    if (
        any(concept not in weak_observed for concept in recovered)
        or any(concept not in weak_observed for concept in remaining)
        or legacy_weak != remaining
    ):
        raise ValueError("Invalid final oral-exam report")

    return {
        "overall_score_percent": float(overall),
        "maximum_score_per_question": 10,
        "per_question": per_question,
        "concepts_demonstrated": _safe_string_list(
            value.get("concepts_demonstrated")
        ),
        "weak_concepts_observed": weak_observed,
        "recovered_concepts": recovered,
        "remaining_weak_concepts": remaining,
        "weak_concepts": legacy_weak,
        "misconceptions": _safe_string_list(value.get("misconceptions")),
        "adaptation_history": adaptation_history,
        "citations": _safe_citations(value.get("citations")),
        "overall_feedback": " ".join(feedback.split()),
    }


def parse_start_exam_response(value: Any) -> dict[str, Any]:
    """Parse only fields required to render a newly started exam."""

    if not isinstance(value, Mapping):
        raise ValueError("Invalid oral-exam response")
    exam_id = value.get("exam_id")
    student_id = value.get("student_id")
    if (
        not isinstance(exam_id, str)
        or not exam_id.strip()
        or not isinstance(student_id, str)
        or value.get("status") != "in_progress"
    ):
        raise ValueError("Invalid oral-exam response")
    return {
        "exam_id": exam_id.strip(),
        "student_id": validate_student_id(student_id),
        "status": "in_progress",
        "course": str(value.get("course") or "").strip(),
        "topic": str(value.get("topic") or "").strip(),
        "question": _parse_question(value.get("question")),
        "progress": _parse_progress(value.get("progress")),
    }


def parse_answer_response(value: Any) -> dict[str, Any]:
    """Parse safe grading, next-question, progress, and report fields."""

    if not isinstance(value, Mapping):
        raise ValueError("Invalid oral-exam response")
    exam_id = value.get("exam_id")
    student_id = value.get("student_id")
    status = value.get("status")
    if (
        not isinstance(exam_id, str)
        or not exam_id.strip()
        or not isinstance(student_id, str)
        or status not in {"in_progress", "completed"}
    ):
        raise ValueError("Invalid oral-exam response")
    next_value = value.get("next_question")
    report_value = value.get("final_report")
    return {
        "exam_id": exam_id.strip(),
        "student_id": validate_student_id(student_id),
        "status": status,
        "grading": _parse_grading(value.get("grading")),
        "next_question": (
            _parse_question(next_value) if next_value is not None else None
        ),
        "progress": _parse_progress(value.get("progress")),
        "final_report": (
            _parse_final_report(report_value) if report_value is not None else None
        ),
    }


def start_oral_exam(
    client: httpx.Client,
    *,
    api_url: str,
    student_id: str,
    course: str,
    topic: str,
    question_count: int,
) -> dict[str, Any]:
    """Start one exam and convert all backend failures to a safe UI error."""

    payload = build_start_exam_payload(
        student_id=student_id,
        course=course,
        topic=topic,
        question_count=question_count,
    )
    try:
        response = client.post(f"{api_url}/oral-exams", json=payload)
        response.raise_for_status()
        return parse_start_exam_response(response.json())
    except (httpx.HTTPError, ValueError):
        raise OralExamApiUnavailable(
            "CoursePilot could not start the oral exam. Please try again."
        ) from None


def submit_confirmed_answer(
    client: httpx.Client,
    *,
    api_url: str,
    exam_id: str,
    question_number: int,
    answer_text: str,
    confirmed: bool,
) -> dict[str, Any]:
    """Submit reviewed text only; false confirmation never reaches HTTP."""

    try:
        payload = build_confirmed_answer_payload(
            question_number=question_number,
            answer_text=answer_text,
            confirmed=confirmed,
        )
    except ValueError as error:
        raise OralExamApiUnavailable(str(error)) from None
    try:
        response = client.post(
            f"{api_url}/oral-exams/{exam_id}/answers",
            json=payload,
        )
        response.raise_for_status()
        return parse_answer_response(response.json())
    except (httpx.HTTPError, ValueError):
        raise OralExamApiUnavailable(
            "CoursePilot could not grade the confirmed answer. Please try again."
        ) from None


def parse_student_mastery_response(value: Any) -> dict[str, Any]:
    """Parse only the allowlisted mastery projection fields used by the UI."""

    if not isinstance(value, Mapping):
        raise ValueError("Invalid student mastery response")
    student_id = value.get("student_id")
    concepts_value = value.get("concepts")
    if not isinstance(student_id, str) or not isinstance(concepts_value, list):
        raise ValueError("Invalid student mastery response")
    concepts: list[dict[str, Any]] = []
    valid_statuses = {
        "INSUFFICIENT_EVIDENCE",
        "WEAK",
        "DEVELOPING",
        "MASTERED",
    }
    for item in concepts_value[:200]:
        if not isinstance(item, Mapping):
            raise ValueError("Invalid student mastery response")
        concept = item.get("concept")
        estimate = item.get("mastery_estimate")
        status_value = item.get("status")
        observations = item.get("observation_count")
        last_assessed = item.get("last_assessed_at")
        recovered = item.get("recovered")
        misconception_count = item.get("misconception_count")
        if (
            not isinstance(concept, str)
            or not concept.strip()
            or not isinstance(estimate, (int, float))
            or isinstance(estimate, bool)
            or not 0 <= float(estimate) <= 1
            or status_value not in valid_statuses
            or not isinstance(observations, int)
            or isinstance(observations, bool)
            or observations < 1
            or not isinstance(last_assessed, str)
            or not last_assessed.strip()
            or not isinstance(recovered, bool)
            or not isinstance(misconception_count, int)
            or isinstance(misconception_count, bool)
            or misconception_count < 0
        ):
            raise ValueError("Invalid student mastery response")
        concepts.append(
            {
                "concept": " ".join(concept.split()),
                "mastery_estimate": float(estimate),
                "status": status_value,
                "observation_count": observations,
                "last_assessed_at": last_assessed.strip(),
                "recovered": recovered,
                "misconception_count": misconception_count,
            }
        )
    return {
        "student_id": validate_student_id(student_id),
        "concepts": concepts,
    }


def get_student_mastery(
    client: httpx.Client,
    *,
    api_url: str,
    student_id: str,
) -> dict[str, Any]:
    """Read deterministic mastery state without exposing persistence details."""

    safe_student_id = validate_student_id(student_id)
    try:
        response = client.get(
            f"{api_url}/students/{safe_student_id}/mastery"
        )
        response.raise_for_status()
        return parse_student_mastery_response(response.json())
    except (httpx.HTTPError, ValueError):
        raise OralExamApiUnavailable(
            "CoursePilot could not load updated mastery right now."
        ) from None


def synthesize_question_audio(
    client: httpx.Client,
    *,
    api_url: str,
    exam_id: str,
    question_number: int,
) -> bytes:
    """Request speech for the server-known current question, never arbitrary text."""

    cleaned_exam_id = str(exam_id).strip()
    if not cleaned_exam_id:
        raise ValueError("Invalid oral-exam identifier")
    if (
        isinstance(question_number, bool)
        or not isinstance(question_number, int)
        or not 1 <= question_number <= MAX_EXAM_QUESTIONS
    ):
        raise ValueError("Invalid oral-exam question number")
    try:
        response = client.post(
            f"{api_url}/oral-exams/{cleaned_exam_id}/questions/"
            f"{question_number}/speech"
        )
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith("audio/wav"):
            raise ValueError("Invalid question audio response")
        if response.headers.get("x-coursepilot-question-number") != str(
            question_number
        ):
            raise ValueError("Mismatched question audio response")
        wav_audio = response.content
        if (
            len(wav_audio) < 12
            or wav_audio[:4] != b"RIFF"
            or wav_audio[8:12] != b"WAVE"
        ):
            raise ValueError("Invalid question audio response")
        return wav_audio
    except (httpx.HTTPError, ValueError):
        raise OralExamApiUnavailable(
            "CoursePilot could not read this question aloud. "
            "You can continue using the written question."
        ) from None
