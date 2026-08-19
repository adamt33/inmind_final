"""Thread-isolated storage for canonical exams and optional PDF attachments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Protocol
from uuid import UUID

from bson.binary import Binary
from pymongo import ASCENDING
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.exam_artifacts import CanonicalExamRecord, ExamPdfAvailability
from app.exam_contracts import ExamArtifactMetadata
from app.exam_pdf_contracts import RenderedPdf


class ExamArtifactNotFound(LookupError):
    """Raised without revealing whether another thread owns an artifact."""


class ExamArtifactConflict(RuntimeError):
    """Raised when an exam identifier has already been published."""


class ExamRepositoryUnavailable(RuntimeError):
    """Sanitized durable-persistence failure."""


class ExamPdfUnavailable(RuntimeError):
    """A canonical exam exists but its optional PDF attachment is unavailable."""


@dataclass(frozen=True)
class StoredExamArtifacts:
    metadata: ExamArtifactMetadata
    student_pdf: RenderedPdf | None = None
    answer_key_pdf: RenderedPdf | None = None
    canonical: CanonicalExamRecord | None = None


class ExamArtifactRepository(Protocol):
    def save_atomic(self, artifacts: StoredExamArtifacts) -> None: ...

    def metadata(self, exam_id: str, *, thread_id: str) -> ExamArtifactMetadata: ...

    def canonical(self, exam_id: str, *, thread_id: str) -> CanonicalExamRecord: ...

    def pdf_availability(
        self, exam_id: str, *, thread_id: str
    ) -> ExamPdfAvailability: ...

    def save_pdfs_atomic(
        self,
        exam_id: str,
        *,
        thread_id: str,
        student_pdf: RenderedPdf,
        answer_key_pdf: RenderedPdf,
    ) -> None: ...

    def mark_pdfs_unavailable(self, exam_id: str, *, thread_id: str) -> None: ...

    def pdf(self, exam_id: str, *, thread_id: str, kind: str) -> RenderedPdf: ...


class InMemoryExamArtifactRepository:
    """Deterministic process-local repository used by Phase 2B.1 and tests."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._items: dict[str, StoredExamArtifacts] = {}

    def save_atomic(self, artifacts: StoredExamArtifacts) -> None:
        _validated_exam_id(artifacts.metadata.exam_id)
        _validate_stored_artifacts(artifacts)
        with self._lock:
            if artifacts.metadata.exam_id in self._items:
                raise ExamArtifactConflict("The exam artifact already exists.")
            self._items[artifacts.metadata.exam_id] = artifacts

    def metadata(self, exam_id: str, *, thread_id: str) -> ExamArtifactMetadata:
        return self._owned(exam_id, thread_id=thread_id).metadata.model_copy(deep=True)

    def canonical(self, exam_id: str, *, thread_id: str) -> CanonicalExamRecord:
        item = self._owned(exam_id, thread_id=thread_id)
        if item.canonical is None:
            raise ExamArtifactNotFound("Structured exam artifact was not found.")
        return item.canonical.model_copy(deep=True)

    def pdf_availability(
        self, exam_id: str, *, thread_id: str
    ) -> ExamPdfAvailability:
        item = self._owned(exam_id, thread_id=thread_id)
        if item.canonical is not None:
            return item.canonical.pdf_availability.model_copy(deep=True)
        status = "available" if item.student_pdf and item.answer_key_pdf else "unavailable"
        return ExamPdfAvailability(student=status, answer_key=status)

    def pdf(self, exam_id: str, *, thread_id: str, kind: str) -> RenderedPdf:
        item = self._owned(exam_id, thread_id=thread_id)
        if kind == "student":
            selected = item.student_pdf
        elif kind == "answer-key":
            selected = item.answer_key_pdf
        else:
            raise ExamArtifactNotFound("Exam artifact was not found.")
        if selected is None:
            raise ExamPdfUnavailable("The optional exam PDF is unavailable.")
        return RenderedPdf(
            content=bytes(selected.content),
            filename=selected.filename,
            page_count=selected.page_count,
        )

    def save_pdfs_atomic(
        self,
        exam_id: str,
        *,
        thread_id: str,
        student_pdf: RenderedPdf,
        answer_key_pdf: RenderedPdf,
    ) -> None:
        _validate_pdf_pair(student_pdf, answer_key_pdf)
        with self._lock:
            item = self._owned_unlocked(exam_id, thread_id=thread_id)
            _validate_pdf_filenames(item.metadata, student_pdf, answer_key_pdf)
            if item.student_pdf is not None and item.answer_key_pdf is not None:
                return
            canonical = item.canonical
            if canonical is not None:
                canonical = canonical.model_copy(
                    update={
                        "pdf_availability": ExamPdfAvailability(
                            student="available", answer_key="available"
                        )
                    }
                )
            self._items[exam_id] = replace(
                item,
                student_pdf=student_pdf,
                answer_key_pdf=answer_key_pdf,
                canonical=canonical,
            )

    def mark_pdfs_unavailable(self, exam_id: str, *, thread_id: str) -> None:
        with self._lock:
            item = self._owned_unlocked(exam_id, thread_id=thread_id)
            if item.student_pdf is not None and item.answer_key_pdf is not None:
                return
            canonical = item.canonical
            if canonical is not None:
                canonical = canonical.model_copy(
                    update={
                        "pdf_availability": ExamPdfAvailability(
                            student="unavailable", answer_key="unavailable"
                        )
                    }
                )
            self._items[exam_id] = replace(item, canonical=canonical)

    def _owned(self, exam_id: str, *, thread_id: str) -> StoredExamArtifacts:
        try:
            _validated_exam_id(exam_id)
        except ValueError:
            raise ExamArtifactNotFound("Exam artifact was not found.") from None
        with self._lock:
            return self._owned_unlocked(exam_id, thread_id=thread_id)

    def _owned_unlocked(self, exam_id: str, *, thread_id: str) -> StoredExamArtifacts:
        try:
            _validated_exam_id(exam_id)
        except ValueError:
            raise ExamArtifactNotFound("Exam artifact was not found.") from None
        item = self._items.get(exam_id)
        if item is None or item.metadata.thread_id != thread_id:
            raise ExamArtifactNotFound("Exam artifact was not found.")
        return item

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._items)


class MongoExamArtifactRepository:
    """Atomically publish canonical exams, then attach validated PDFs lazily."""

    def __init__(self, collection: Collection[dict[str, Any]]) -> None:
        self._collection = collection
        try:
            self._collection.create_index(
                [("thread_id", ASCENDING), ("created_at", ASCENDING)]
            )
            self._collection.create_index("exam_id", unique=True)
        except PyMongoError:
            raise ExamRepositoryUnavailable(
                "Exam artifact storage could not be initialized."
            ) from None

    def save_atomic(self, artifacts: StoredExamArtifacts) -> None:
        _validated_exam_id(artifacts.metadata.exam_id)
        _validate_stored_artifacts(artifacts)
        document = {
            "_id": artifacts.metadata.exam_id,
            "exam_id": artifacts.metadata.exam_id,
            "thread_id": artifacts.metadata.thread_id,
            "course": artifacts.metadata.course,
            "publish_status": "completed",
            "metadata": artifacts.metadata.model_dump(mode="json"),
            "canonical": (
                artifacts.canonical.model_dump(mode="json")
                if artifacts.canonical is not None
                else None
            ),
            "created_at": datetime.now(timezone.utc),
        }
        if artifacts.student_pdf is not None and artifacts.answer_key_pdf is not None:
            document["student"] = _pdf_document(artifacts.student_pdf)
            document["answer_key"] = _pdf_document(artifacts.answer_key_pdf)
        try:
            self._collection.insert_one(document)
        except DuplicateKeyError:
            raise ExamArtifactConflict("The exam artifact already exists.") from None
        except PyMongoError:
            raise ExamRepositoryUnavailable(
                "Exam artifacts could not be published atomically."
            ) from None

    def metadata(self, exam_id: str, *, thread_id: str) -> ExamArtifactMetadata:
        document = self._owned_document(
            exam_id,
            thread_id=thread_id,
            projection={"_id": 0, "metadata": 1},
        )
        try:
            return ExamArtifactMetadata.model_validate(document["metadata"])
        except (KeyError, ValueError):
            raise ExamRepositoryUnavailable(
                "Stored exam metadata is invalid."
            ) from None

    def canonical(self, exam_id: str, *, thread_id: str) -> CanonicalExamRecord:
        document = self._owned_document(
            exam_id,
            thread_id=thread_id,
            projection={"_id": 0, "canonical": 1},
        )
        value = document.get("canonical")
        if not isinstance(value, dict):
            raise ExamArtifactNotFound("Structured exam artifact was not found.")
        try:
            return CanonicalExamRecord.model_validate(value)
        except ValueError:
            raise ExamRepositoryUnavailable("Stored structured exam is invalid.") from None

    def pdf_availability(
        self, exam_id: str, *, thread_id: str
    ) -> ExamPdfAvailability:
        document = self._owned_document(
            exam_id,
            thread_id=thread_id,
            projection={"_id": 0, "canonical.pdf_availability": 1, "student": 1, "answer_key": 1},
        )
        canonical = document.get("canonical")
        if isinstance(canonical, dict) and isinstance(canonical.get("pdf_availability"), dict):
            try:
                return ExamPdfAvailability.model_validate(canonical["pdf_availability"])
            except ValueError:
                raise ExamRepositoryUnavailable("Stored PDF status is invalid.") from None
        status = "available" if isinstance(document.get("student"), dict) and isinstance(document.get("answer_key"), dict) else "unavailable"
        return ExamPdfAvailability(student=status, answer_key=status)

    def pdf(self, exam_id: str, *, thread_id: str, kind: str) -> RenderedPdf:
        field = "student" if kind == "student" else "answer_key" if kind == "answer-key" else None
        if field is None:
            raise ExamArtifactNotFound("Exam artifact was not found.")
        document = self._owned_document(
            exam_id,
            thread_id=thread_id,
            projection={"_id": 0, field: 1},
        )
        value = document.get(field)
        if not isinstance(value, dict):
            raise ExamPdfUnavailable("The optional exam PDF is unavailable.")
        content = value.get("content")
        filename = value.get("filename")
        page_count = value.get("page_count")
        if (
            not isinstance(content, (bytes, Binary))
            or not isinstance(filename, str)
            or isinstance(page_count, bool)
            or not isinstance(page_count, int)
            or page_count < 1
        ):
            raise ExamRepositoryUnavailable("Stored exam artifact is invalid.")
        rendered = RenderedPdf(
            content=bytes(content), filename=filename, page_count=page_count
        )
        _validate_pdf(rendered)
        return rendered

    def save_pdfs_atomic(
        self,
        exam_id: str,
        *,
        thread_id: str,
        student_pdf: RenderedPdf,
        answer_key_pdf: RenderedPdf,
    ) -> None:
        _validated_exam_id(exam_id)
        _validate_pdf_pair(student_pdf, answer_key_pdf)
        metadata = self.metadata(exam_id, thread_id=thread_id)
        _validate_pdf_filenames(metadata, student_pdf, answer_key_pdf)
        try:
            result = self._collection.update_one(
                {
                    "exam_id": exam_id,
                    "thread_id": thread_id,
                    "publish_status": "completed",
                },
                {
                    "$set": {
                        "student": _pdf_document(student_pdf),
                        "answer_key": _pdf_document(answer_key_pdf),
                        "canonical.pdf_availability": {
                            "student": "available",
                            "answer_key": "available",
                        },
                    }
                },
            )
        except PyMongoError:
            raise ExamRepositoryUnavailable("Exam PDFs could not be published.") from None
        if getattr(result, "matched_count", 0) != 1:
            raise ExamArtifactNotFound("Exam artifact was not found.")

    def mark_pdfs_unavailable(self, exam_id: str, *, thread_id: str) -> None:
        _validated_exam_id(exam_id)
        try:
            result = self._collection.update_one(
                {
                    "exam_id": exam_id,
                    "thread_id": thread_id,
                    "publish_status": "completed",
                    "student": {"$exists": False},
                },
                {
                    "$set": {
                        "canonical.pdf_availability": {
                            "student": "unavailable",
                            "answer_key": "unavailable",
                        }
                    }
                },
            )
        except PyMongoError:
            raise ExamRepositoryUnavailable("Exam PDF status could not be stored.") from None
        if getattr(result, "matched_count", 0) not in {0, 1}:
            raise ExamRepositoryUnavailable("Exam PDF status could not be stored.")

    def _owned_document(
        self,
        exam_id: str,
        *,
        thread_id: str,
        projection: dict[str, int],
    ) -> dict[str, Any]:
        try:
            _validated_exam_id(exam_id)
            document = self._collection.find_one(
                {
                    "exam_id": exam_id,
                    "thread_id": thread_id,
                    "publish_status": "completed",
                },
                projection,
            )
        except ValueError:
            raise ExamArtifactNotFound("Exam artifact was not found.") from None
        except PyMongoError:
            raise ExamRepositoryUnavailable(
                "Exam artifacts could not be read."
            ) from None
        if not isinstance(document, dict):
            raise ExamArtifactNotFound("Exam artifact was not found.")
        return document


def _validate_stored_artifacts(artifacts: StoredExamArtifacts) -> None:
    has_student = artifacts.student_pdf is not None
    has_key = artifacts.answer_key_pdf is not None
    if has_student != has_key:
        raise ValueError("Exam PDF attachments must be published as a pair.")
    if artifacts.canonical is None and not has_student:
        raise ValueError("A canonical exam or complete legacy PDF pair is required.")
    if artifacts.canonical is not None and artifacts.canonical.metadata != artifacts.metadata:
        raise ValueError("Canonical metadata differs from the repository metadata.")
    if has_student and has_key:
        assert artifacts.student_pdf is not None and artifacts.answer_key_pdf is not None
        _validate_pdf_pair(artifacts.student_pdf, artifacts.answer_key_pdf)
        _validate_pdf_filenames(
            artifacts.metadata, artifacts.student_pdf, artifacts.answer_key_pdf
        )


def _validate_pdf_pair(student_pdf: RenderedPdf, answer_key_pdf: RenderedPdf) -> None:
    _validate_pdf(student_pdf)
    _validate_pdf(answer_key_pdf)


def _validate_pdf(pdf: RenderedPdf) -> None:
    from app.exam_rendering import validate_pdf_artifact

    validate_pdf_artifact(pdf)


def _validate_pdf_filenames(
    metadata: ExamArtifactMetadata,
    student_pdf: RenderedPdf,
    answer_key_pdf: RenderedPdf,
) -> None:
    if (
        metadata.student_filename != student_pdf.filename
        or metadata.answer_key_filename != answer_key_pdf.filename
    ):
        raise ValueError("Exam PDF metadata differs from the artifacts.")


def _pdf_document(pdf: RenderedPdf) -> dict[str, Any]:
    return {
        "filename": pdf.filename,
        "page_count": pdf.page_count,
        "content": Binary(pdf.content),
    }


def _validated_exam_id(value: str) -> str:
    try:
        parsed = UUID(value)
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Exam identifiers must be UUIDs.") from None
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError("Exam identifiers must be canonical UUIDv4 values.")
    return value
