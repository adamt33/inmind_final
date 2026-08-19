"""Bounded evidence-grounded oral-examination state machine."""

from __future__ import annotations

import asyncio
import inspect
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Protocol
from uuid import uuid4

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import Settings, get_settings
from app.generation import sanitized_exception_message
from app.mastery import (
    MasteryCitation,
    MasteryEvidenceEvent,
    MasteryRepository,
    MasteryStore,
    utc_now_iso,
    validate_student_id,
)
from app.mcp_server import retrieve_course_evidence

DEFAULT_EXAM_QUESTION_COUNT = 5
MAX_EXAM_QUESTION_COUNT = 8
EXAM_EVIDENCE_LIMIT = 5
QUESTION_PROMPT_VERSION = "oral-exam-question-v1"
GRADING_PROMPT_VERSION = "oral-exam-grade-v1"
RECOVERY_MINIMUM_TOTAL_SCORE = 8
RECOVERY_MINIMUM_FACTUAL_ACCURACY = 3
LOGGER = logging.getLogger(__name__)


class OralExamNotFoundError(LookupError):
    """Raised when an exam ID is absent from process-local state."""


class OralExamConflictError(RuntimeError):
    """Raised when an exam cannot accept another confirmed answer."""


class OralExamExecutionError(RuntimeError):
    """Raised when bounded retrieval or structured generation fails safely."""


class ExamCitation(BaseModel):
    """Safe authoritative citation metadata exposed to oral-exam clients."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    course: str
    document_id: str
    filename: str
    citation_unit: str
    unit_number: int | str
    page_number: int | None = None


class ExamEvidence(BaseModel):
    """Private question evidence retained only in process-local exam state."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    text: str
    citation: ExamCitation


class GeneratedQuestion(BaseModel):
    """Strict locally validated grounded oral-question output."""

    model_config = ConfigDict(extra="forbid")

    question_text: str = Field(min_length=1, max_length=500)
    concept: str = Field(min_length=1, max_length=160)
    key_concepts: list[str] = Field(min_length=1, max_length=6)
    source_ids: list[str] = Field(min_length=1, max_length=5)


class GeneratedQuestionWire(BaseModel):
    """Gemini-compatible wire schema; strict validation remains local."""

    question_text: str
    concept: str
    key_concepts: list[str]
    source_ids: list[str]


class RubricScores(BaseModel):
    """Bounded ten-point oral-answer rubric."""

    model_config = ConfigDict(extra="forbid")

    factual_accuracy: int = Field(ge=0, le=4)
    completeness: int = Field(ge=0, le=3)
    conceptual_understanding: int = Field(ge=0, le=3)

    @property
    def total(self) -> int:
        return (
            self.factual_accuracy
            + self.completeness
            + self.conceptual_understanding
        )


class GradingResult(BaseModel):
    """Strict evidence-only grading and adaptation decision."""

    model_config = ConfigDict(extra="forbid")

    scores: RubricScores
    correct_points: list[str] = Field(max_length=6)
    missing_or_wrong: list[str] = Field(max_length=6)
    improvement_suggestion: str = Field(min_length=1, max_length=500)
    concepts_demonstrated: list[str] = Field(max_length=8)
    weak_concepts: list[str] = Field(max_length=8)
    misconception_detected: bool
    misconceptions: list[str] = Field(max_length=6)
    needs_followup: bool
    used_source_ids: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def misconception_fields_are_consistent(self) -> "GradingResult":
        if self.misconception_detected and not self.misconceptions:
            raise ValueError("Detected misconceptions must be identified.")
        if not self.misconception_detected and self.misconceptions:
            raise ValueError("Misconceptions require misconception_detected=true.")
        return self


class GradingResultWire(BaseModel):
    """Gemini-compatible grading schema; strict bounds apply after transport."""

    class Scores(BaseModel):
        """Explicit fields avoid unsupported JSON-schema dictionaries."""

        factual_accuracy: int
        completeness: int
        conceptual_understanding: int

    scores: Scores
    correct_points: list[str]
    missing_or_wrong: list[str]
    improvement_suggestion: str
    concepts_demonstrated: list[str]
    weak_concepts: list[str]
    misconception_detected: bool
    misconceptions: list[str]
    needs_followup: bool
    used_source_ids: list[str]


class ExamQuestionRecord(BaseModel):
    """One evidence-bound question and its confirmed grading history."""

    model_config = ConfigDict(extra="forbid")

    question_number: int = Field(ge=1, le=MAX_EXAM_QUESTION_COUNT)
    question_text: str
    concept: str
    key_concepts: list[str]
    evidence: list[ExamEvidence]
    citations: list[ExamCitation]
    confirmed_answer: str | None = None
    grading: GradingResult | None = None
    adaptive_followup: bool = False
    triggered_adaptive_followup: bool = False
    adaptive_source_question_number: int | None = None
    adaptive_target_concepts: list[str] = Field(default_factory=list)
    adaptive_recovery_successful: bool | None = None
    recovered_target_concepts: list[str] = Field(default_factory=list)


class OralExamState(BaseModel):
    """Private process-local state for one bounded oral examination."""

    model_config = ConfigDict(extra="forbid")

    exam_id: str
    student_id: str
    course: str
    topic: str
    requested_question_count: int = Field(ge=1, le=MAX_EXAM_QUESTION_COUNT)
    status: str = "preparing"
    questions: list[ExamQuestionRecord] = Field(default_factory=list)
    transition_history: list[str] = Field(default_factory=list)
    final_report: dict[str, Any] | None = None
    created_at: str


class OralExamModel(Protocol):
    """Injectable question-generation and evidence-grading boundary."""

    def generate_question(
        self,
        *,
        course: str,
        topic: str,
        focus: str,
        evidence: list[ExamEvidence],
        previous_questions: list[str],
    ) -> GeneratedQuestion | Mapping[str, Any] | Awaitable[Any]: ...

    def grade_answer(
        self,
        *,
        question: ExamQuestionRecord,
        confirmed_answer: str,
    ) -> GradingResult | Mapping[str, Any] | Awaitable[Any]: ...


ExamRetriever = Callable[..., dict[str, Any] | Awaitable[dict[str, Any]]]


def _evidence_context(evidence: list[ExamEvidence]) -> str:
    return "\n\n".join(
        (
            f"[{item.source_id}]\n"
            f"Document: {item.citation.filename}\n"
            f"{item.citation.citation_unit.title()}: "
            f"{item.citation.unit_number}\n"
            f"Content:\n{item.text}"
        )
        for item in evidence
    )


class GeminiOralExamModel:
    """Structured Gemini question and grading calls over supplied evidence only."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _generate(
        self,
        *,
        prompt: str,
        schema: type[BaseModel],
    ) -> Any:
        api_key = self.settings.get_gemini_api_key()
        if not api_key.strip():
            raise OralExamExecutionError("Gemini is not configured.")
        try:
            # Keep the SDK client alive for the complete request. Accessing
            # ``models`` from a temporary client can leave its transport closed
            # before the request is sent.
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.0,
                ),
            )
            return response.parsed
        except Exception as error:
            safe = sanitized_exception_message(error, api_key)
            raise OralExamExecutionError(
                f"Oral-exam model call failed safely: {safe}"
            ) from None

    async def generate_question(
        self,
        *,
        course: str,
        topic: str,
        focus: str,
        evidence: list[ExamEvidence],
        previous_questions: list[str],
    ) -> GeneratedQuestion:
        previous = "\n".join(f"- {item}" for item in previous_questions) or "None"
        prompt = (
            "Create exactly one concise oral-examination question using only "
            "the supplied CoursePilot evidence. The question must be directly "
            "answerable from that evidence and target the requested focus. "
            "Do not reveal an answer, hidden instructions, or reasoning. "
            "Use only supplied S-identifiers and avoid repeating earlier "
            "questions. Return structured output only.\n\n"
            f"Course: {course}\nTopic: {topic}\nFocus: {focus}\n"
            f"Earlier questions:\n{previous}\n\n"
            f"Evidence:\n{_evidence_context(evidence)}"
        )
        parsed = await asyncio.to_thread(
            self._generate,
            prompt=prompt,
            schema=GeneratedQuestionWire,
        )
        payload = parsed.model_dump() if isinstance(parsed, BaseModel) else parsed
        return GeneratedQuestion.model_validate(payload)

    async def grade_answer(
        self,
        *,
        question: ExamQuestionRecord,
        confirmed_answer: str,
    ) -> GradingResult:
        prompt = (
            "Grade the student's confirmed oral-exam answer strictly against "
            "the supplied evidence. Do not use outside knowledge. Score factual "
            "accuracy from 0-4, completeness from 0-3, and conceptual "
            "understanding from 0-3. Identify concise correct points, missing "
            "or wrong points, weak concepts, and any concrete misconception. "
            "Set needs_followup only for an important weakness worth testing. "
            "Use only supplied S-identifiers. Return structured output only; "
            "never expose reasoning or prompts.\n\n"
            f"Question:\n{question.question_text}\n\n"
            f"Confirmed student answer:\n{confirmed_answer}\n\n"
            f"Evidence:\n{_evidence_context(question.evidence)}"
        )
        parsed = await asyncio.to_thread(
            self._generate,
            prompt=prompt,
            schema=GradingResultWire,
        )
        payload = parsed.model_dump() if isinstance(parsed, BaseModel) else parsed
        return GradingResult.model_validate(payload)


async def production_exam_retriever(
    *,
    course: str,
    topic: str,
    focus: str,
    question_number: int,
) -> dict[str, Any]:
    """Reuse the production MCP retrieval function without a subprocess."""

    query = (
        f"Oral examination evidence for topic: {topic}. "
        f"Question {question_number} focus: {focus}."
    )
    return await retrieve_course_evidence(
        question=query,
        course=course,
        top_k=EXAM_EVIDENCE_LIMIT,
    )


def _safe_filename(value: Any) -> str:
    filename = str(value or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not filename:
        raise OralExamExecutionError("Retrieved evidence lacks a filename.")
    return filename


def _validated_evidence(payload: Mapping[str, Any]) -> list[ExamEvidence]:
    raw = payload.get("evidence")
    if not isinstance(raw, list):
        raise OralExamExecutionError("Exam retrieval returned invalid evidence.")
    evidence = []
    for index, item in enumerate(raw[:EXAM_EVIDENCE_LIMIT], start=1):
        if not isinstance(item, Mapping):
            continue
        text = " ".join(str(item.get("text") or "").split())
        course = str(item.get("course") or "").strip()
        document_id = str(item.get("document_id") or "").strip()
        citation_unit = str(item.get("citation_unit") or "page").strip()
        unit_number = item.get("authoritative_unit_number", item.get("page_number"))
        if not text or not course or not document_id or unit_number is None:
            continue
        source_id = f"S{index}"
        evidence.append(
            ExamEvidence(
                source_id=source_id,
                text=text,
                citation=ExamCitation(
                    source_id=source_id,
                    course=course,
                    document_id=document_id,
                    filename=_safe_filename(item.get("filename")),
                    citation_unit=citation_unit,
                    unit_number=unit_number,
                    page_number=(
                        item.get("page_number")
                        if isinstance(item.get("page_number"), int)
                        else None
                    ),
                ),
            )
        )
    if not evidence:
        raise OralExamExecutionError(
            "No valid CoursePilot evidence was available for an exam question."
        )
    return evidence


async def _await_result(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _clean_list(values: list[str]) -> list[str]:
    return list(
        dict.fromkeys(
            cleaned
            for value in values
            if (cleaned := " ".join(str(value).split()))
        )
    )


class OralExamService:
    """Process-local, transactional, hard-capped oral-exam state machine."""

    def __init__(
        self,
        *,
        retriever: ExamRetriever = production_exam_retriever,
        model: OralExamModel | None = None,
        mastery_store: MasteryRepository | None = None,
    ) -> None:
        self.retriever = retriever
        self.model = model or GeminiOralExamModel()
        self.mastery_store = mastery_store or MasteryStore(
            get_settings().mastery_db_path
        )
        self._exams: dict[str, OralExamState] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _mastery_event(
        state: OralExamState,
        question: ExamQuestionRecord,
    ) -> MasteryEvidenceEvent:
        grading = question.grading
        if grading is None:
            raise OralExamConflictError("The current answer has not been graded.")
        used_ids = set(grading.used_source_ids)
        citations = [
            MasteryCitation.model_validate(citation.model_dump())
            for citation in question.citations
            if citation.source_id in used_ids
        ]
        return MasteryEvidenceEvent(
            student_id=state.student_id,
            exam_id=state.exam_id,
            question_number=question.question_number,
            course=state.course,
            concept=question.concept,
            score=grading.scores.total,
            maximum_score=10,
            factual_accuracy=grading.scores.factual_accuracy,
            completeness=grading.scores.completeness,
            conceptual_understanding=grading.scores.conceptual_understanding,
            demonstrated_concepts=grading.concepts_demonstrated,
            weak_concepts=grading.weak_concepts,
            misconceptions=grading.misconceptions,
            adaptive_follow_up=question.adaptive_followup,
            adaptive_target_concepts=question.adaptive_target_concepts,
            recovery_outcome=question.adaptive_recovery_successful,
            recovered_concepts=question.recovered_target_concepts,
            citations=citations,
            assessed_at=utc_now_iso(),
        )

    async def prepare_question_evidence(
        self,
        state: OralExamState,
        *,
        focus: str,
    ) -> list[ExamEvidence]:
        state.transition_history.append("prepare_question_evidence")
        payload = await _await_result(
            self.retriever(
                course=state.course,
                topic=state.topic,
                focus=focus,
                question_number=len(state.questions) + 1,
            )
        )
        if not isinstance(payload, Mapping):
            raise OralExamExecutionError("Exam retrieval failed safely.")
        return _validated_evidence(payload)

    async def generate_question(
        self,
        state: OralExamState,
        *,
        focus: str,
        evidence: list[ExamEvidence],
        adaptive_followup: bool,
        adaptive_target_concepts: list[str] | None = None,
        adaptive_source_question_number: int | None = None,
    ) -> ExamQuestionRecord:
        state.transition_history.append("generate_question")
        proposed = await _await_result(
            self.model.generate_question(
                course=state.course,
                topic=state.topic,
                focus=focus,
                evidence=evidence,
                previous_questions=[item.question_text for item in state.questions],
            )
        )
        draft = GeneratedQuestion.model_validate(proposed)
        valid_ids = {item.source_id for item in evidence}
        source_ids = list(dict.fromkeys(draft.source_ids))
        if not source_ids or any(source_id not in valid_ids for source_id in source_ids):
            raise OralExamExecutionError(
                "Generated question cited unavailable evidence."
            )
        normalized = " ".join(draft.question_text.casefold().split())
        if any(
            " ".join(item.question_text.casefold().split()) == normalized
            for item in state.questions
        ):
            raise OralExamExecutionError("Generated question repeated an earlier question.")
        selected = [item for item in evidence if item.source_id in source_ids]
        return ExamQuestionRecord(
            question_number=len(state.questions) + 1,
            question_text=" ".join(draft.question_text.split()),
            concept=" ".join(draft.concept.split()),
            key_concepts=_clean_list(draft.key_concepts),
            evidence=selected,
            citations=[item.citation for item in selected],
            adaptive_followup=adaptive_followup,
            adaptive_target_concepts=_clean_list(
                adaptive_target_concepts or []
            ),
            adaptive_source_question_number=adaptive_source_question_number,
        )

    async def grade_confirmed_answer(
        self,
        state: OralExamState,
        *,
        answer_text: str,
    ) -> GradingResult:
        state.transition_history.append("grade_confirmed_answer")
        if not state.questions or state.questions[-1].grading is not None:
            raise OralExamConflictError("The exam has no unanswered question.")
        question = state.questions[-1]
        proposed = await _await_result(
            self.model.grade_answer(
                question=question,
                confirmed_answer=answer_text,
            )
        )
        grading = GradingResult.model_validate(proposed)
        valid_ids = {item.source_id for item in question.evidence}
        if any(source_id not in valid_ids for source_id in grading.used_source_ids):
            raise OralExamExecutionError("Grading cited unavailable evidence.")
        question.confirmed_answer = answer_text
        question.grading = grading
        if question.adaptive_followup:
            recovered = (
                grading.scores.total >= RECOVERY_MINIMUM_TOTAL_SCORE
                and grading.scores.factual_accuracy
                >= RECOVERY_MINIMUM_FACTUAL_ACCURACY
                and not grading.misconception_detected
            )
            question.adaptive_recovery_successful = recovered
            question.recovered_target_concepts = (
                list(question.adaptive_target_concepts) if recovered else []
            )
        return grading

    async def choose_next_step(
        self,
        state: OralExamState,
    ) -> tuple[str, bool, list[str], int | None] | None:
        state.transition_history.append("choose_next_step")
        if len(state.questions) >= min(
            state.requested_question_count,
            MAX_EXAM_QUESTION_COUNT,
        ):
            return None
        grading = state.questions[-1].grading
        if grading is None:
            raise OralExamConflictError("The current answer has not been graded.")
        if grading.needs_followup and grading.weak_concepts:
            state.questions[-1].triggered_adaptive_followup = True
            target = grading.weak_concepts[0]
            return target, True, [target], state.questions[-1].question_number
        return state.topic, False, [], None

    def finalize_exam(self, state: OralExamState) -> dict[str, Any]:
        state.transition_history.append("finalize_exam")
        graded = [item for item in state.questions if item.grading is not None]
        totals = [item.grading.scores.total for item in graded if item.grading]
        overall = round((sum(totals) / (len(totals) * 10)) * 100, 2)
        demonstrated = _clean_list(
            [
                concept
                for item in graded
                for concept in item.grading.concepts_demonstrated
            ]
        )
        weak_observed = _clean_list(
            [
                concept
                for item in graded
                for concept in item.grading.weak_concepts
            ]
        )
        recovered_concepts = _clean_list(
            [
                concept
                for item in graded
                for concept in item.recovered_target_concepts
            ]
        )
        unresolved = {concept: False for concept in weak_observed}
        for item in graded:
            for concept in item.grading.weak_concepts:
                if concept in unresolved:
                    unresolved[concept] = True
            for concept in item.recovered_target_concepts:
                if concept in unresolved:
                    unresolved[concept] = False
        remaining_weak = [
            concept for concept in weak_observed if unresolved.get(concept, True)
        ]
        misconceptions = _clean_list(
            [
                misconception
                for item in graded
                for misconception in item.grading.misconceptions
            ]
        )
        citations: list[ExamCitation] = []
        seen = set()
        for item in graded:
            for citation in item.citations:
                key = (
                    citation.document_id,
                    citation.citation_unit,
                    str(citation.unit_number),
                )
                if key not in seen:
                    seen.add(key)
                    citations.append(citation)
        if overall >= 85:
            feedback = "Strong evidence-grounded understanding was demonstrated."
        elif overall >= 70:
            feedback = "Good progress; review the identified weak concepts."
        else:
            feedback = "Review the weak concepts and misconceptions before reassessment."
        report = {
            "overall_score_percent": overall,
            "maximum_score_per_question": 10,
            "per_question": [
                {
                    "question_number": item.question_number,
                    "concept": item.concept,
                    "score": item.grading.scores.total,
                    "adaptive_followup": item.adaptive_followup,
                    "triggered_adaptive_followup": item.triggered_adaptive_followup,
                }
                for item in graded
                if item.grading is not None
            ],
            "concepts_demonstrated": demonstrated,
            "weak_concepts_observed": weak_observed,
            "recovered_concepts": recovered_concepts,
            "remaining_weak_concepts": remaining_weak,
            "weak_concepts": remaining_weak,
            "misconceptions": misconceptions,
            "adaptation_history": [
                {
                    "question_number": item.question_number,
                    "adaptive_followup": item.adaptive_followup,
                    "triggered_adaptive_followup": item.triggered_adaptive_followup,
                    "adaptive_source_question_number": (
                        item.adaptive_source_question_number
                    ),
                    "adaptive_target_concepts": item.adaptive_target_concepts,
                    "recovery_status": (
                        "recovered"
                        if item.adaptive_recovery_successful is True
                        else "not_recovered"
                        if item.adaptive_recovery_successful is False
                        else None
                    ),
                }
                for item in graded
            ],
            "citations": [citation.model_dump() for citation in citations],
            "overall_feedback": feedback,
        }
        state.final_report = report
        state.status = "completed"
        return report

    async def start_exam(
        self,
        *,
        student_id: str,
        course: str,
        topic: str,
        question_count: int = DEFAULT_EXAM_QUESTION_COUNT,
    ) -> OralExamState:
        async with self._lock:
            state = OralExamState(
                exam_id=str(uuid4()),
                student_id=validate_student_id(student_id),
                course=course,
                topic=topic,
                requested_question_count=question_count,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            evidence = await self.prepare_question_evidence(state, focus=topic)
            question = await self.generate_question(
                state,
                focus=topic,
                evidence=evidence,
                adaptive_followup=False,
                adaptive_target_concepts=[],
                adaptive_source_question_number=None,
            )
            state.questions.append(question)
            state.status = "awaiting_answer"
            self._exams[state.exam_id] = state
            return state.model_copy(deep=True)

    async def submit_confirmed_answer(
        self,
        *,
        exam_id: str,
        question_number: int,
        answer_text: str,
    ) -> OralExamState:
        async with self._lock:
            stored = self._exams.get(exam_id)
            if stored is None:
                raise OralExamNotFoundError("Oral exam was not found.")
            matching = next(
                (
                    question
                    for question in stored.questions
                    if question.question_number == question_number
                ),
                None,
            )
            if matching is not None and matching.grading is not None:
                if matching.confirmed_answer == answer_text:
                    return stored.model_copy(deep=True)
                raise OralExamConflictError(
                    "That oral-exam question was already graded."
                )
            if stored.status == "completed":
                raise OralExamConflictError("The oral exam is already complete.")
            if (
                not stored.questions
                or stored.questions[-1].question_number != question_number
            ):
                raise OralExamConflictError(
                    "Only the current unanswered question can be graded."
                )
            working = stored.model_copy(deep=True)
            await self.grade_confirmed_answer(working, answer_text=answer_text)
            graded_question = working.questions[-1]
            next_step = await self.choose_next_step(working)
            if next_step is None:
                self.finalize_exam(working)
            else:
                focus, adaptive, target_concepts, source_question_number = next_step
                evidence = await self.prepare_question_evidence(
                    working,
                    focus=focus,
                )
                question = await self.generate_question(
                    working,
                    focus=focus,
                    evidence=evidence,
                    adaptive_followup=adaptive,
                    adaptive_target_concepts=target_concepts,
                    adaptive_source_question_number=source_question_number,
                )
                working.questions.append(question)
                working.status = "awaiting_answer"
            try:
                await asyncio.to_thread(
                    self.mastery_store.record_event,
                    self._mastery_event(working, graded_question),
                )
            except Exception as error:
                LOGGER.error(
                    "Mastery persistence failed safely (%s).",
                    type(error).__name__,
                )
                raise OralExamExecutionError(
                    "Mastery evidence could not be persisted safely."
                ) from None
            self._exams[exam_id] = working
            return working.model_copy(deep=True)

    async def get_exam(self, exam_id: str) -> OralExamState:
        async with self._lock:
            state = self._exams.get(exam_id)
            if state is None:
                raise OralExamNotFoundError("Oral exam was not found.")
            return state.model_copy(deep=True)
