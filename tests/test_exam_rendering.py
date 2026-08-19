"""PDF separation and validation tests for Phase 2B.1."""

from __future__ import annotations

import fitz

from app.exam_rendering import (
    render_answer_key_pdf,
    render_student_exam_pdf,
    validate_pdf_artifact,
)
from tests.test_exam_generator import candidate


def _text(value: bytes) -> str:
    with fitz.open(stream=value, filetype="pdf") as document:
        return "\n".join(page.get_text() for page in document)


def test_student_and_answer_key_pdfs_are_valid_readable_and_separate() -> None:
    proposed = candidate("exam-render")
    student = render_student_exam_pdf(proposed.student_exam)
    key = render_answer_key_pdf(proposed.answer_key)
    validate_pdf_artifact(student)
    validate_pdf_artifact(key)
    student_text = _text(student.content)
    key_text = _text(key.content)
    assert "Question 1" in student_text
    assert "Page 1 of" in student_text
    assert "Final answer:" not in student_text
    assert "Correct option:" not in student_text
    assert "ANSWER KEY" in key_text
    assert "Final answer:" in key_text
    assert "Correct option: A" in key_text
    assert "Signals_Lecture_01.pdf, page 4" in key_text


def test_latex_is_rendered_in_answer_key_without_raw_markup() -> None:
    proposed = candidate("exam-math")
    rendered = render_answer_key_pdf(proposed.answer_key)
    text = _text(rendered.content)
    assert "$" not in text
    assert "\\frac" not in text
    assert "\\*" not in text
    with fitz.open(stream=rendered.content, filetype="pdf") as document:
        # SVG MathText is embedded as crisp PDF vector drawing instructions.
        assert sum(len(page.get_drawings()) for page in document) >= 1
