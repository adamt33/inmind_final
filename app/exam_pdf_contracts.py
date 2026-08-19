"""Lightweight optional-PDF contracts with no rendering-library imports."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RenderedPdf:
    content: bytes
    filename: str
    page_count: int


class ExamPdfError(RuntimeError):
    """Raised when deterministic math or PDF output cannot be validated."""
