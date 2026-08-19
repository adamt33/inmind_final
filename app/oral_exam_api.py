"""FastAPI contracts for the isolated CoursePilot oral-examination workflow."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Path, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.chunking import validate_course
from app.oral_exam import (
    MAX_EXAM_QUESTION_COUNT,
    DEFAULT_EXAM_QUESTION_COUNT,
    ExamCitation,
    ExamQuestionRecord,
    OralExamConflictError,
    OralExamExecutionError,
    OralExamNotFoundError,
    OralExamService,
    OralExamState,
    RubricScores,
)
from app.tts import QuestionSpeechSynthesizer, SpeechSynthesisError
from app.mastery import validate_student_id


router = APIRouter(prefix="/oral-exams", tags=["oral-exams"])
LOGGER = logging.getLogger(__name__)


class StartOralExamRequest(BaseModel):
    """Start a bounded, evidence-grounded oral examination."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    student_id: Annotated[str, Field(min_length=1, max_length=64)]
    course: Annotated[str, Field(min_length=1, max_length=200)]
    topic: Annotated[str, Field(min_length=1, max_length=500)]
    question_count: Annotated[
        int,
        Field(ge=1, le=MAX_EXAM_QUESTION_COUNT),
    ] = DEFAULT_EXAM_QUESTION_COUNT

    @field_validator("course")
    @classmethod
    def validate_known_course(cls, value: str) -> str:
        """Use the same canonical course validation as production retrieval."""

        return validate_course(value)

    @field_validator("student_id")
    @classmethod
    def validate_safe_student_id(cls, value: str) -> str:
        """Keep student identity separate from exam and chat identifiers."""

        return validate_student_id(value)


class SubmitOralExamAnswerRequest(BaseModel):
    """Submit student-reviewed text; raw audio and provisional ASR are rejected."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question_number: Annotated[int, Field(ge=1, le=MAX_EXAM_QUESTION_COUNT)]
    answer_text: Annotated[str, Field(min_length=1, max_length=10_000)]
    confirmed: Literal[True]


class OralExamQuestionResponse(BaseModel):
    """A student-facing oral-exam question and its authoritative citations."""

    model_config = ConfigDict(extra="forbid")

    question_number: int
    question_text: str
    topic: str
    concept: str
    citations: list[ExamCitation]
    adaptive_follow_up: bool
    adaptive_source_question_number: int | None
    adaptive_target_concepts: list[str]
    adaptive_recovery_successful: bool | None


class OralExamGradingResponse(BaseModel):
    """Bounded evidence-only grading for one confirmed student answer."""

    model_config = ConfigDict(extra="forbid")

    scores: RubricScores
    total_score: int
    correct_points: list[str]
    missing_or_incorrect_points: list[str]
    improvement_feedback: str
    demonstrated_concepts: list[str]
    weak_concepts: list[str]
    misconceptions: list[str]
    needs_follow_up: bool
    citations: list[ExamCitation]


class OralExamProgressResponse(BaseModel):
    """Safe progress counters for a bounded examination."""

    model_config = ConfigDict(extra="forbid")

    answered_questions: int
    generated_questions: int
    requested_questions: int
    hard_question_cap: int


class OralExamQuestionHistoryResponse(OralExamQuestionResponse):
    """A completed or pending question without hidden retrieval text."""

    confirmed_answer: str | None
    grading: OralExamGradingResponse | None


class OralExamFinalReportResponse(BaseModel):
    """Structured student-facing summary produced after the final question."""

    model_config = ConfigDict(extra="forbid")

    overall_score_percent: float
    maximum_score_per_question: int
    per_question: list[dict[str, Any]]
    concepts_demonstrated: list[str]
    weak_concepts_observed: list[str]
    recovered_concepts: list[str]
    remaining_weak_concepts: list[str]
    weak_concepts: list[str]
    misconceptions: list[str]
    adaptation_history: list[dict[str, Any]]
    citations: list[ExamCitation]
    overall_feedback: str


class OralExamStartResponse(BaseModel):
    """Response returned when an examination and its first question are ready."""

    model_config = ConfigDict(extra="forbid")

    exam_id: str
    student_id: str
    status: Literal["in_progress"]
    course: str
    topic: str
    question: OralExamQuestionResponse
    progress: OralExamProgressResponse


class OralExamAnswerResponse(BaseModel):
    """Result of grading one confirmed answer and selecting the next step."""

    model_config = ConfigDict(extra="forbid")

    exam_id: str
    student_id: str
    status: Literal["in_progress", "completed"]
    grading: OralExamGradingResponse
    next_question: OralExamQuestionResponse | None
    progress: OralExamProgressResponse
    final_report: OralExamFinalReportResponse | None


class OralExamResponse(BaseModel):
    """Current process-local examination state exposed without raw evidence."""

    model_config = ConfigDict(extra="forbid")

    exam_id: str
    student_id: str
    status: Literal["in_progress", "completed"]
    course: str
    topic: str
    questions: list[OralExamQuestionHistoryResponse]
    progress: OralExamProgressResponse
    final_report: OralExamFinalReportResponse | None


def _service(request: Request) -> OralExamService:
    service = getattr(request.app.state, "oral_exam_service", None)
    if not isinstance(service, OralExamService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "oral_exam_unavailable", "message": "Oral examination is unavailable."},
        )
    return service


def _question_speech_synthesizer(request: Request) -> QuestionSpeechSynthesizer:
    synthesizer = getattr(request.app.state, "question_speech_synthesizer", None)
    if not isinstance(synthesizer, QuestionSpeechSynthesizer):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "oral_exam_speech_unavailable",
                "message": "Spoken questions are unavailable.",
            },
        )
    return synthesizer


def _question_response(
    question: ExamQuestionRecord,
    *,
    topic: str,
) -> OralExamQuestionResponse:
    return OralExamQuestionResponse(
        question_number=question.question_number,
        question_text=question.question_text,
        topic=topic,
        concept=question.concept,
        citations=question.citations,
        adaptive_follow_up=question.adaptive_followup,
        adaptive_source_question_number=question.adaptive_source_question_number,
        adaptive_target_concepts=question.adaptive_target_concepts,
        adaptive_recovery_successful=question.adaptive_recovery_successful,
    )


def _grading_response(question: ExamQuestionRecord) -> OralExamGradingResponse | None:
    grading = question.grading
    if grading is None:
        return None
    citation_by_id = {citation.source_id: citation for citation in question.citations}
    citations = [
        citation_by_id[source_id]
        for source_id in grading.used_source_ids
        if source_id in citation_by_id
    ]
    return OralExamGradingResponse(
        scores=grading.scores,
        total_score=grading.scores.total,
        correct_points=grading.correct_points,
        missing_or_incorrect_points=grading.missing_or_wrong,
        improvement_feedback=grading.improvement_suggestion,
        demonstrated_concepts=grading.concepts_demonstrated,
        weak_concepts=grading.weak_concepts,
        misconceptions=grading.misconceptions,
        needs_follow_up=grading.needs_followup,
        citations=citations,
    )


def _progress(state: OralExamState) -> OralExamProgressResponse:
    return OralExamProgressResponse(
        answered_questions=sum(question.grading is not None for question in state.questions),
        generated_questions=len(state.questions),
        requested_questions=state.requested_question_count,
        hard_question_cap=MAX_EXAM_QUESTION_COUNT,
    )


def _final_report(state: OralExamState) -> OralExamFinalReportResponse | None:
    if state.final_report is None:
        return None
    return OralExamFinalReportResponse.model_validate(state.final_report)


def _raise_safe_exam_error(exc: Exception) -> None:
    if isinstance(exc, OralExamNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "oral_exam_not_found", "message": "Oral examination was not found."},
        ) from None
    if isinstance(exc, OralExamConflictError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "oral_exam_conflict", "message": str(exc)},
        ) from None
    safe_traceback_exception = RuntimeError(
        f"{type(exc).__name__}: oral-exam execution failed"
    )
    safe_message = (
        str(exc)
        if isinstance(exc, OralExamExecutionError)
        else "Unexpected internal oral-exam failure."
    )
    LOGGER.error(
        "Oral-exam execution failed safely (%s): %s",
        type(exc).__name__,
        safe_message,
        exc_info=(
            RuntimeError,
            safe_traceback_exception,
            exc.__traceback__,
        ),
    )
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "code": "oral_exam_execution_failed",
            "message": "CoursePilot could not complete the oral-exam step safely.",
        },
    ) from None


def _raise_safe_speech_error(exc: Exception) -> None:
    if isinstance(exc, (OralExamNotFoundError, OralExamConflictError)):
        _raise_safe_exam_error(exc)
    LOGGER.error(
        "Oral-exam question speech failed safely (%s).",
        type(exc).__name__,
    )
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "code": "oral_exam_speech_unavailable",
            "message": "CoursePilot could not read this question aloud.",
        },
    ) from None


@router.post(
    "",
    response_model=OralExamStartResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start an evidence-grounded oral examination",
)
async def start_oral_exam(
    payload: StartOralExamRequest,
    request: Request,
) -> OralExamStartResponse:
    """Create a process-local exam and return its first grounded question."""

    try:
        state = await _service(request).start_exam(
            student_id=payload.student_id,
            course=payload.course,
            topic=payload.topic,
            question_count=payload.question_count,
        )
    except Exception as exc:
        _raise_safe_exam_error(exc)
    return OralExamStartResponse(
        exam_id=state.exam_id,
        student_id=state.student_id,
        status="in_progress",
        course=state.course,
        topic=state.topic,
        question=_question_response(state.questions[-1], topic=state.topic),
        progress=_progress(state),
    )


@router.post(
    "/{exam_id}/answers",
    response_model=OralExamAnswerResponse,
    summary="Grade a student-confirmed oral-exam answer",
)
async def submit_oral_exam_answer(
    exam_id: str,
    payload: SubmitOralExamAnswerRequest,
    request: Request,
) -> OralExamAnswerResponse:
    """Grade confirmed text only, then produce a follow-up or final report."""

    try:
        state = await _service(request).submit_confirmed_answer(
            exam_id=exam_id,
            question_number=payload.question_number,
            answer_text=payload.answer_text,
        )
    except Exception as exc:
        _raise_safe_exam_error(exc)

    graded_question = next(
        question
        for question in reversed(state.questions)
        if question.grading is not None
    )

    grading = _grading_response(graded_question)
    if grading is None:  # Defensive: the service contract requires a grading result.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "oral_exam_execution_failed", "message": "Grading was unavailable."},
        )
    next_question = (
        _question_response(state.questions[-1], topic=state.topic)
        if state.status == "awaiting_answer" and state.questions[-1].grading is None
        else None
    )
    return OralExamAnswerResponse(
        exam_id=state.exam_id,
        student_id=state.student_id,
        status="completed" if state.status == "completed" else "in_progress",
        grading=grading,
        next_question=next_question,
        progress=_progress(state),
        final_report=_final_report(state),
    )


@router.get(
    "/{exam_id}",
    response_model=OralExamResponse,
    summary="Read the current oral-examination state",
)
async def get_oral_exam(exam_id: str, request: Request) -> OralExamResponse:
    """Return questions, confirmed answers, grades, and a final report when ready."""

    try:
        state = await _service(request).get_exam(exam_id)
    except Exception as exc:
        _raise_safe_exam_error(exc)
    questions = [
        OralExamQuestionHistoryResponse(
            **_question_response(question, topic=state.topic).model_dump(),
            confirmed_answer=question.confirmed_answer,
            grading=_grading_response(question),
        )
        for question in state.questions
    ]
    return OralExamResponse(
        exam_id=state.exam_id,
        student_id=state.student_id,
        status="completed" if state.status == "completed" else "in_progress",
        course=state.course,
        topic=state.topic,
        questions=questions,
        progress=_progress(state),
        final_report=_final_report(state),
    )


@router.post(
    "/{exam_id}/questions/{question_number}/speech",
    response_class=Response,
    summary="Read the current oral-examination question aloud",
)
async def synthesize_current_question(
    exam_id: str,
    question_number: Annotated[int, Path(ge=1, le=MAX_EXAM_QUESTION_COUNT)],
    request: Request,
) -> Response:
    """Return WAV speech for the server-known current question only."""

    try:
        state = await _service(request).get_exam(exam_id)
        current_question = state.questions[-1]
        if (
            state.status != "awaiting_answer"
            or current_question.grading is not None
            or current_question.question_number != question_number
        ):
            raise OralExamConflictError(
                "Only the current unanswered question can be read aloud."
            )
        wav_audio = await asyncio.to_thread(
            _question_speech_synthesizer(request).synthesize_question,
            current_question.question_text,
        )
        if (
            not isinstance(wav_audio, bytes)
            or len(wav_audio) < 12
            or wav_audio[:4] != b"RIFF"
            or wav_audio[8:12] != b"WAVE"
        ):
            raise SpeechSynthesisError("Question speech returned invalid audio.")
    except Exception as exc:
        _raise_safe_speech_error(exc)
    return Response(
        content=wav_audio,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-CoursePilot-Question-Number": str(question_number),
        },
    )
