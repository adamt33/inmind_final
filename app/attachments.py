"""Bounded, thread-scoped fresh attachment validation and storage."""

from __future__ import annotations

import io
import re
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import PurePath
from typing import Callable, Literal, Protocol
from uuid import UUID, uuid4

import fitz
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field


MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 10
MAX_IMAGE_PIXELS = 25_000_000
ATTACHMENT_TTL_SECONDS = 60 * 60
SUPPORTED_MEDIA_TYPES = frozenset(
    {"image/png", "image/jpeg", "application/pdf"}
)
_EXTENSION_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".pdf": "application/pdf",
}
_OFFICE_EXTENSIONS = frozenset({".doc", ".docx", ".ppt", ".pptx"})
_OFFICE_MEDIA_TYPES = frozenset(
    {
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.ms-powerpoint",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    }
)
_COURSE_GROUNDING_REQUEST = re.compile(
    r"(?i)(?:\b(?:course|lecture)\s+(?:materials?|notes?|sources?|evidence)\b|"
    r"\busing\b.{0,80}\b(?:course|lecture|materials?|notes?|sources?|evidence)\b)"
)


def requests_course_grounding(question: str) -> bool:
    """Detect an explicit request to combine an upload with course sources."""

    return bool(_COURSE_GROUNDING_REQUEST.search(str(question or "")))


class AttachmentError(RuntimeError):
    """A sanitized attachment boundary failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class AttachmentMetadata(BaseModel):
    """Safe metadata that may cross the HTTP and graph boundaries."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: UUID
    thread_id: str = Field(min_length=1, max_length=128)
    course: str = Field(min_length=1, max_length=120)
    filename: str = Field(min_length=1, max_length=120)
    media_type: Literal["image/png", "image/jpeg", "application/pdf"]
    byte_size: int = Field(gt=0, le=MAX_ATTACHMENT_BYTES)
    page_count: int | None = Field(default=None, ge=1, le=MAX_PDF_PAGES)
    image_width: int | None = Field(default=None, ge=1)
    image_height: int | None = Field(default=None, ge=1)
    created_at: datetime
    processing_status: Literal[
        "validated", "processing", "completed", "failed", "expired"
    ] = "validated"


@dataclass(frozen=True)
class AttachmentRecord:
    metadata: AttachmentMetadata
    content: bytes


class AttachmentRepository(Protocol):
    def create(
        self,
        *,
        thread_id: str,
        course: str,
        filename: str,
        media_type: str,
        content: bytes,
    ) -> AttachmentMetadata: ...

    def require(
        self,
        attachment_id: str,
        *,
        thread_id: str,
        course: str,
    ) -> AttachmentRecord: ...

    def set_status(
        self,
        attachment_id: str,
        *,
        thread_id: str,
        course: str,
        status: Literal["processing", "completed", "failed"],
    ) -> AttachmentMetadata: ...

    def delete(self, attachment_id: str, *, thread_id: str) -> bool: ...


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", str(value or ""))
    cleaned = PurePath(cleaned.replace("\\", "/")).name.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        raise AttachmentError("unsupported_file_type", "The uploaded filename is invalid.")
    return cleaned[:120]


def _extension(value: str) -> str:
    return PurePath(value).suffix.casefold()


def _validate_declared_type(filename: str, media_type: str) -> str:
    extension = _extension(filename)
    normalized = str(media_type or "").split(";", 1)[0].strip().casefold()
    if extension in _OFFICE_EXTENSIONS or normalized in _OFFICE_MEDIA_TYPES:
        raise AttachmentError(
            "unsupported_file_type",
            "Export this file as a PDF and upload it again.",
        )
    expected = _EXTENSION_MEDIA_TYPES.get(extension)
    if expected is None or normalized not in SUPPORTED_MEDIA_TYPES:
        raise AttachmentError(
            "unsupported_file_type",
            "Only PNG, JPEG, and PDF attachments are supported.",
        )
    if normalized != expected:
        raise AttachmentError(
            "unsupported_file_type",
            "The filename and media type do not match.",
        )
    return normalized


def _validate_image(content: bytes, media_type: str) -> tuple[bytes, int, int]:
    if media_type == "image/png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AttachmentError("invalid_image", "The uploaded image is invalid.")
    if media_type == "image/jpeg" and not content.startswith(b"\xff\xd8"):
        raise AttachmentError("invalid_image", "The uploaded image is invalid.")
    try:
        with Image.open(io.BytesIO(content)) as candidate:
            expected_format = "PNG" if media_type == "image/png" else "JPEG"
            if candidate.format != expected_format or getattr(candidate, "n_frames", 1) != 1:
                raise AttachmentError("invalid_image", "The uploaded image is invalid.")
            width, height = candidate.size
            if width * height > MAX_IMAGE_PIXELS:
                raise AttachmentError(
                    "image_too_large",
                    "The decoded image exceeds the 25-megapixel limit.",
                )
            candidate.verify()
        with Image.open(io.BytesIO(content)) as decoded:
            decoded.load()
            normalized = ImageOps.exif_transpose(decoded).convert("RGB")
            output = io.BytesIO()
            normalized.save(output, format="PNG", optimize=False, compress_level=6)
    except AttachmentError:
        raise
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError, ValueError):
        raise AttachmentError("invalid_image", "The uploaded image is invalid.") from None
    return output.getvalue(), width, height


def _validate_pdf(content: bytes) -> int:
    if not content.startswith(b"%PDF-"):
        raise AttachmentError("invalid_pdf", "The uploaded PDF is invalid.")
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            if document.needs_pass or document.is_encrypted:
                raise AttachmentError(
                    "encrypted_pdf",
                    "Encrypted or password-protected PDFs are not supported.",
                )
            page_count = document.page_count
            if page_count < 1:
                raise AttachmentError("invalid_pdf", "The uploaded PDF is empty.")
            if page_count > MAX_PDF_PAGES:
                raise AttachmentError(
                    "pdf_page_limit_exceeded",
                    "The uploaded PDF exceeds the 10-page limit.",
                )
            for page_number in range(page_count):
                page = document.load_page(page_number)
                if page.rect.is_empty or page.rect.is_infinite:
                    raise AttachmentError("invalid_pdf", "The uploaded PDF is invalid.")
            return page_count
    except AttachmentError:
        raise
    except (RuntimeError, ValueError, fitz.FileDataError):
        raise AttachmentError("invalid_pdf", "The uploaded PDF is invalid.") from None


class InMemoryAttachmentRepository:
    """Process-local attachment bytes, isolated from graph and message state."""

    def __init__(
        self,
        *,
        ttl_seconds: int = ATTACHMENT_TTL_SECONDS,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._records: dict[str, AttachmentRecord] = {}
        self._lock = threading.RLock()

    def create(
        self,
        *,
        thread_id: str,
        course: str,
        filename: str,
        media_type: str,
        content: bytes,
    ) -> AttachmentMetadata:
        safe_name = _safe_filename(filename)
        normalized_type = _validate_declared_type(safe_name, media_type)
        if not content:
            code = "invalid_pdf" if normalized_type == "application/pdf" else "invalid_image"
            raise AttachmentError(code, "The uploaded attachment is empty.")
        if len(content) > MAX_ATTACHMENT_BYTES:
            raise AttachmentError(
                "file_too_large", "The attachment exceeds the 10 MiB limit."
            )
        page_count = width = height = None
        stored = content
        if normalized_type == "application/pdf":
            page_count = _validate_pdf(content)
        else:
            stored, width, height = _validate_image(content, normalized_type)
        metadata = AttachmentMetadata(
            attachment_id=uuid4(),
            thread_id=thread_id,
            course=course,
            filename=safe_name,
            media_type=normalized_type,
            byte_size=len(content),
            page_count=page_count,
            image_width=width,
            image_height=height,
            created_at=self._now(),
        )
        with self._lock:
            self._records[str(metadata.attachment_id)] = AttachmentRecord(
                metadata=metadata,
                content=stored,
            )
        return metadata

    def require(
        self,
        attachment_id: str,
        *,
        thread_id: str,
        course: str,
    ) -> AttachmentRecord:
        try:
            canonical_id = str(UUID(str(attachment_id)))
        except ValueError:
            raise AttachmentError("attachment_not_found", "The attachment was not found.") from None
        with self._lock:
            record = self._records.get(canonical_id)
            if record is None:
                raise AttachmentError("attachment_not_found", "The attachment was not found.")
            if self._now() - record.metadata.created_at > self._ttl:
                self._records.pop(canonical_id, None)
                raise AttachmentError("attachment_expired", "The attachment has expired.")
            if record.metadata.thread_id != thread_id:
                raise AttachmentError(
                    "attachment_thread_mismatch",
                    "The attachment does not belong to this conversation.",
                )
            if record.metadata.course != course:
                raise AttachmentError(
                    "attachment_thread_mismatch",
                    "The attachment does not belong to this course conversation.",
                )
            return record

    def set_status(
        self,
        attachment_id: str,
        *,
        thread_id: str,
        course: str,
        status: Literal["processing", "completed", "failed"],
    ) -> AttachmentMetadata:
        with self._lock:
            record = self.require(
                attachment_id, thread_id=thread_id, course=course
            )
            metadata = record.metadata.model_copy(update={"processing_status": status})
            self._records[str(metadata.attachment_id)] = replace(
                record, metadata=metadata
            )
            return metadata

    def delete(self, attachment_id: str, *, thread_id: str) -> bool:
        try:
            canonical_id = str(UUID(str(attachment_id)))
        except ValueError:
            return False
        with self._lock:
            record = self._records.get(canonical_id)
            if record is None or record.metadata.thread_id != thread_id:
                return False
            self._records.pop(canonical_id, None)
            return True
