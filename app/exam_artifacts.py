"""Safe structured Exam Generator persistence and public-view contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from app.exam_contracts import (
    AnswerKey,
    ExamActivity,
    ExamArtifactMetadata,
    ExamRequest,
    ExamRunDiagnostics,
    StrictModel,
    StudentExam,
    StyleMetadata,
)
from app.exam_parts_contracts import AnswerKeyV2, StudentExamV2


StudentExamArtifact = StudentExam | StudentExamV2
AnswerKeyArtifact = AnswerKey | AnswerKeyV2
PdfStatus = Literal["not_requested", "available", "unavailable"]


class ExamPdfAvailability(StrictModel):
    """Safe status only; PDF bytes remain separate optional attachments."""

    student: PdfStatus = "not_requested"
    answer_key: PdfStatus = "not_requested"


class CanonicalExamRecord(StrictModel):
    """The complete validated exam, persisted atomically before any PDF work."""

    metadata: ExamArtifactMetadata
    request: ExamRequest
    style_metadata: StyleMetadata
    student_exam: StudentExamArtifact
    answer_key: AnswerKeyArtifact
    validation_status: Literal["passed"] = "passed"
    created_at: datetime
    pdf_availability: ExamPdfAvailability = Field(
        default_factory=ExamPdfAvailability
    )

    @model_validator(mode="after")
    def preserve_separation_and_identity(self) -> "CanonicalExamRecord":
        exam_id = self.metadata.exam_id
        if self.student_exam.exam_id != exam_id or self.answer_key.exam_id != exam_id:
            raise ValueError("canonical exam identifiers must match")
        if (
            self.request.course != self.metadata.course
            or self.student_exam.course != self.metadata.course
            or self.answer_key.course != self.metadata.course
        ):
            raise ValueError("canonical exam courses must match")
        if self.student_exam.topics != self.request.topics:
            raise ValueError("canonical exam topics must match the request")
        if len(self.student_exam.questions) != self.metadata.question_count:
            raise ValueError("canonical exam question count must match metadata")
        if (
            self.student_exam.total_marks != self.metadata.total_marks
            or self.answer_key.total_marks != self.metadata.total_marks
        ):
            raise ValueError("canonical exam marks must match metadata")
        if isinstance(self.student_exam, StudentExamV2) != isinstance(
            self.answer_key, AnswerKeyV2
        ):
            raise ValueError("student and answer-key schema versions must match")
        return self


class StudentExamResponse(StrictModel):
    """Public student projection; it cannot contain answer-key fields."""

    exam: ExamArtifactMetadata
    student_exam: StudentExamArtifact
    pdf_availability: ExamPdfAvailability


class AnswerKeyResponse(StrictModel):
    """Explicit protected projection returned only by the answer-key endpoint."""

    exam: ExamArtifactMetadata
    answer_key: AnswerKeyArtifact
    pdf_availability: ExamPdfAvailability


class ExamGenerationResponse(StudentExamResponse):
    activity: list[ExamActivity]
    diagnostics: ExamRunDiagnostics
