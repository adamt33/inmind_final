"""Professional, deterministic PDF rendering for exam artifacts."""

from __future__ import annotations

import base64
import html
import io
import re
from functools import lru_cache
from typing import Iterable

import fitz
from matplotlib import mathtext

from app.exam_contracts import AnswerKey, StudentExam
from app.exam_pdf_contracts import ExamPdfError, RenderedPdf
from app.exam_parts_contracts import AnswerKeyV2, StudentExamV2


PAGE_WIDTH = 595
PAGE_HEIGHT = 842
CONTENT_RECT = fitz.Rect(48, 50, 547, 790)
_MATH_REGION = re.compile(r"\$\$(.+?)\$\$|(?<!\$)\$(.+?)\$(?!\$)", re.DOTALL)
_RAW_LATEX = re.compile(r"\\[A-Za-z]+")
_UNSAFE_HTML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def safe_exam_filename(exam_id: str, kind: str) -> str:
    cleaned_id = re.sub(r"[^A-Za-z0-9_-]+", "-", exam_id).strip("-_")
    if not cleaned_id or kind not in {"student-exam", "answer-key"}:
        raise ExamPdfError("A safe exam filename could not be created.")
    return f"coursepilot-{cleaned_id}-{kind}.pdf"


def validate_math_markup(values: Iterable[str]) -> None:
    """Require balanced, renderable LaTeX and reject raw commands in prose."""

    for value in values:
        if value.count("$") % 2:
            raise ExamPdfError("Mathematical delimiters are unbalanced.")
        cursor = 0
        for match in _MATH_REGION.finditer(value):
            if _RAW_LATEX.search(value[cursor : match.start()]):
                raise ExamPdfError("A LaTeX command appears outside math delimiters.")
            expression = match.group(1) or match.group(2) or ""
            _render_math_svg(expression)
            cursor = match.end()
        if _RAW_LATEX.search(value[cursor:]):
            raise ExamPdfError("A LaTeX command appears outside math delimiters.")


def render_student_exam_pdf(exam: StudentExam | StudentExamV2) -> RenderedPdf:
    if isinstance(exam, StudentExamV2):
        return _render_student_exam_parts_pdf(exam)
    math_values: list[str] = []
    body = [
        _document_header(
            title=exam.title,
            label="STUDENT EXAM",
            course=exam.course,
            topics=exam.topics,
            duration=exam.duration_minutes,
            total_marks=exam.total_marks,
        ),
        '<section class="instructions"><h2>Instructions</h2><ul>',
        *[f"<li>{_rich_text(item, math_values)}</li>" for item in exam.instructions],
        "</ul></section>",
    ]
    for index, question in enumerate(exam.questions, start=1):
        type_label = question.question_type.value.replace("_", " ").title()
        body.extend(
            [
                '<section class="question keep-together">',
                '<div class="question-heading">',
                f"<h2>Question {index}</h2>",
                f'<div class="question-meta">{html.escape(type_label)} &middot; '
                f"{html.escape(question.difficulty.title())}</div>",
                f'<div class="marks">{question.marks} marks</div>',
                "</div>",
                f'<div class="prompt">{_rich_text(question.prompt, math_values)}</div>',
            ]
        )
        if question.options:
            body.append('<ol class="options" type="A">')
            body.extend(
                f"<li>{_rich_text(option.text, math_values)}</li>"
                for option in question.options
            )
            body.append("</ol>")
        if question.provided_formulas_data and question.provided_formulas_data != [
            question.prompt
        ]:
            body.append('<div class="provided"><strong>Provided formulas/data</strong><ul>')
            body.extend(
                f"<li>{_rich_text(item, math_values)}</li>"
                for item in question.provided_formulas_data
            )
            body.append("</ul></div>")
        answer_lines = 2 if question.options else min(7, max(3, question.marks // 5))
        body.append('<div class="answer-label">Answer / working space</div>')
        body.extend('<div class="answer-line"></div>' for _ in range(answer_lines))
        body.append("</section>")
    validate_math_markup(math_values)
    return _render_html(
        "".join(body),
        filename=safe_exam_filename(exam.exam_id, "student-exam"),
        footer_label="Student exam",
    )


def render_answer_key_pdf(
    answer_key: AnswerKey | AnswerKeyV2,
    student_exam: StudentExam | StudentExamV2 | None = None,
) -> RenderedPdf:
    if isinstance(answer_key, AnswerKeyV2):
        if student_exam is not None and not isinstance(student_exam, StudentExamV2):
            raise ExamPdfError("The answer key and student exam schemas differ.")
        return _render_answer_key_parts_pdf(answer_key, student_exam)
    question_by_id = {
        question.question_id: question for question in (student_exam.questions if student_exam else [])
    }
    topics = student_exam.topics if student_exam else []
    duration = student_exam.duration_minutes if student_exam else None
    math_values: list[str] = []
    body = [
        _document_header(
            title=answer_key.title,
            label="PROTECTED ANSWER KEY",
            course=answer_key.course,
            topics=topics,
            duration=duration,
            total_marks=answer_key.total_marks,
        ),
        '<p class="key-notice">For marking use only. This document is separate from the student exam.</p>',
    ]
    for index, solution in enumerate(answer_key.solutions, start=1):
        question = question_by_id.get(solution.question_id)
        type_label = (
            question.question_type.value.replace("_", " ").title()
            if question is not None
            else "Solution"
        )
        marks = question.marks if question is not None else None
        body.extend(
            [
                '<section class="solution">',
                '<div class="solution-lead keep-together">',
                '<div class="question-heading">',
                f"<h2>Question {index}</h2>",
                f'<div class="question-meta">{html.escape(type_label)}</div>',
                f'<div class="marks">{marks} marks</div>' if marks is not None else "",
                "</div>",
            ]
        )
        if question is not None:
            body.append(f'<div class="question-recap">{_rich_text(question.prompt, math_values)}</div>')
        body.extend(
            [
                '<h3>Final answer:</h3>',
                f'<div class="final-answer">{_rich_text(solution.final_answer, math_values)}</div>',
                "</div>",
                '<h3 class="keep-with-next">Worked solution:</h3>',
                '<ol class="worked-steps">',
            ]
        )
        body.extend(
            f'<li class="worked-step">{_rich_text(step, math_values)}</li>'
            for step in solution.worked_steps
        )
        body.append("</ol>")
        if solution.correct_option_id is not None:
            body.append(
                f'<p class="correct-option"><strong>Correct option:</strong> '
                f"{html.escape(solution.correct_option_id)}</p>"
            )
        body.append('<div class="mark-block keep-together"><h3>Mark allocation</h3><ul>')
        body.extend(f"<li>{html.escape(item)}</li>" for item in solution.mark_allocation)
        body.append("</ul></div>")
        body.append('<div class="citations keep-together"><h3>Lecture evidence</h3><ul>')
        for citation in solution.citations:
            body.append(
                f"<li>[{html.escape(citation.source_id)}] {html.escape(citation.filename)}, "
                f"{html.escape(citation.citation_unit)} {citation.unit_number}</li>"
            )
        body.append("</ul></div>")
        for heading, values in (
            ("Assumptions", solution.assumptions),
            ("Limitations", solution.limitations),
        ):
            if values:
                body.append(f'<div class="keep-together"><h3>{heading}</h3><ul>')
                body.extend(f"<li>{_rich_text(item, math_values)}</li>" for item in values)
                body.append("</ul></div>")
        body.append("</section>")
    validate_math_markup(math_values)
    return _render_html(
        "".join(body),
        filename=safe_exam_filename(answer_key.exam_id, "answer-key"),
        footer_label="Protected answer key",
    )


def _render_student_exam_parts_pdf(exam: StudentExamV2) -> RenderedPdf:
    math_values: list[str] = []
    body = [
        _document_header(
            title=exam.title,
            label="STUDENT EXAM",
            course=exam.course,
            topics=exam.topics,
            duration=exam.duration_minutes,
            total_marks=exam.total_marks,
        ),
        '<section class="instructions"><h2>Instructions</h2><ul>',
        *[f"<li>{_rich_text(item, math_values)}</li>" for item in exam.instructions],
        "</ul></section>",
    ]
    for index, question in enumerate(exam.questions, start=1):
        type_label = question.question_type.value.replace("_", " ").title()
        body.extend(
            [
                '<section class="question">',
                '<div class="question-heading">',
                f"<h2>Question {index}</h2>",
                f'<div class="question-meta">{html.escape(type_label)} &middot; {html.escape(question.difficulty.title())}</div>',
                f'<div class="marks">{question.marks} marks</div>',
                "</div>",
                f'<div class="question-recap">{_rich_text(question.shared_stem, math_values)}</div>',
            ]
        )
        for offset, part in enumerate(question.parts):
            label = chr(ord("a") + offset)
            body.extend(
                [
                    '<div class="question-part">',
                    f'<div class="part-heading"><strong>({label})</strong><span>{part.marks} marks</span></div>',
                    f'<div class="prompt">{_rich_text(part.prompt, math_values)}</div>',
                ]
            )
            if part.options:
                body.append('<ol class="options" type="A">')
                body.extend(
                    f"<li>{_rich_text(option.text, math_values)}</li>"
                    for option in part.options
                )
                body.append("</ol>")
            lines = 2 if part.options else min(7, max(2, part.marks // 3))
            body.append('<div class="answer-label">Answer / working space</div>')
            body.extend('<div class="answer-line"></div>' for _ in range(lines))
            body.append("</div>")
        body.append("</section>")
    validate_math_markup(math_values)
    return _render_html(
        "".join(body),
        filename=safe_exam_filename(exam.exam_id, "student-exam"),
        footer_label="Student exam",
    )


def _render_answer_key_parts_pdf(
    answer_key: AnswerKeyV2,
    student_exam: StudentExamV2 | None,
) -> RenderedPdf:
    student_by_key = {
        question.question_key: question
        for question in (student_exam.questions if student_exam else [])
    }
    math_values: list[str] = []
    body = [
        _document_header(
            title=answer_key.title,
            label="PROTECTED ANSWER KEY",
            course=answer_key.course,
            topics=(student_exam.topics if student_exam else []),
            duration=(student_exam.duration_minutes if student_exam else None),
            total_marks=answer_key.total_marks,
        ),
        '<p class="key-notice">For marking use only. This document is separate from the student exam.</p>',
    ]
    for index, question_solution in enumerate(answer_key.solutions, start=1):
        student_question = student_by_key.get(question_solution.question_key)
        body.extend(
            [
                '<section class="solution">',
                '<div class="question-heading">',
                f"<h2>Question {index}</h2>",
                f'<div class="question-meta">{html.escape(question_solution.question_type.value.replace("_", " ").title())}</div>',
                f'<div class="marks">{question_solution.marks} marks</div>',
                "</div>",
                f'<div class="question-recap">{_rich_text(question_solution.shared_stem, math_values)}</div>',
            ]
        )
        student_parts = {
            part.part_key: part for part in (student_question.parts if student_question else [])
        }
        for offset, part in enumerate(question_solution.parts):
            student_part = student_parts.get(part.part_key)
            label = chr(ord("a") + offset)
            body.extend(
                [
                    '<div class="solution-part">',
                    f'<div class="part-heading"><strong>({label})</strong><span>{part.marks} marks</span></div>',
                ]
            )
            if student_part is not None:
                body.append(f'<div class="question-recap">{_rich_text(student_part.prompt, math_values)}</div>')
            body.extend(
                [
                    '<h3>Correct answer:</h3>',
                    f'<div class="final-answer">{_rich_text(part.correct_answer, math_values)}</div>',
                    '<h3 class="keep-with-next">Worked solution:</h3>',
                    '<ol class="worked-steps">',
                    *[
                        f'<li class="worked-step">{_rich_text(step, math_values)}</li>'
                        for step in part.worked_steps
                    ],
                    "</ol>",
                ]
            )
            if part.correct_option_id is not None:
                body.append(f'<p class="correct-option"><strong>Correct option:</strong> {html.escape(part.correct_option_id)}</p>')
            body.append('<div class="mark-block keep-together"><h3>Mark allocation</h3><ul>')
            body.extend(f"<li>{html.escape(item)}</li>" for item in part.mark_allocation)
            body.append('</ul></div><div class="citations keep-together"><h3>Lecture evidence</h3><ul>')
            for citation in part.citations:
                body.append(
                    f"<li>[{html.escape(citation.source_id)}] {html.escape(citation.filename)}, "
                    f"{html.escape(citation.citation_unit)} {citation.unit_number}</li>"
                )
            body.append("</ul></div></div>")
        body.append("</section>")
    validate_math_markup(math_values)
    return _render_html(
        "".join(body),
        filename=safe_exam_filename(answer_key.exam_id, "answer-key"),
        footer_label="Protected answer key",
    )


def validate_pdf_artifact(pdf: RenderedPdf) -> None:
    if not pdf.content.startswith(b"%PDF-") or not pdf.content:
        raise ExamPdfError("The rendered exam is not a valid PDF.")
    try:
        with fitz.open(stream=pdf.content, filetype="pdf") as document:
            if document.page_count < 1 or document.page_count != pdf.page_count:
                raise ExamPdfError("The rendered exam page count is invalid.")
            if not any(page.get_text().strip() for page in document):
                raise ExamPdfError("The rendered exam contains no readable text.")
            for page in document:
                text = page.get_text()
                if "$" in text or _RAW_LATEX.search(text):
                    raise ExamPdfError("Raw mathematical markup leaked into the PDF.")
                blocks = [block for block in page.get_text("blocks") if str(block[4]).strip()]
                images = page.get_images(full=True)
                if not blocks and not images:
                    raise ExamPdfError("The rendered exam contains an empty page.")
    except ExamPdfError:
        raise
    except Exception:
        raise ExamPdfError("The rendered exam PDF could not be validated.") from None


def _document_header(
    *,
    title: str,
    label: str,
    course: str,
    topics: list[str],
    duration: int | None,
    total_marks: int,
) -> str:
    cells = [
        ("Course", course),
        ("Duration", f"{duration} minutes" if duration is not None else "Not specified"),
        ("Total marks", str(total_marks)),
    ]
    metadata = "".join(
        f'<div class="meta-cell"><span>{html.escape(key)}</span><strong>{html.escape(value)}</strong></div>'
        for key, value in cells
    )
    topics_html = (
        f'<p class="topics"><strong>Topics:</strong> {html.escape(", ".join(topics))}</p>'
        if topics
        else ""
    )
    return (
        '<header class="document-header">'
        f'<div class="document-label">{html.escape(label)}</div>'
        f"<h1>{html.escape(title)}</h1>"
        f'<div class="metadata">{metadata}</div>{topics_html}'
        "</header>"
    )


def _rich_text(value: str, math_values: list[str]) -> str:
    validate_math_markup([value])
    clean = (
        _UNSAFE_HTML.sub("", value)
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    pieces: list[str] = []
    cursor = 0
    for match in _MATH_REGION.finditer(clean):
        pieces.append(html.escape(clean[cursor : match.start()]).replace("\n", "<br>"))
        expression = match.group(1) or match.group(2) or ""
        math_values.append(f"${expression}$")
        uri = _render_math_svg(expression)
        css_class = "math-display" if match.group(1) is not None else "math-inline"
        if css_class == "math-display":
            pieces.append(f'<div class="math-display"><img src="{uri}"></div>')
        else:
            pieces.append(f'<img class="math-inline" src="{uri}">')
        cursor = match.end()
    pieces.append(html.escape(clean[cursor:]).replace("\n", "<br>"))
    return "".join(pieces)


@lru_cache(maxsize=512)
def _render_math_svg(expression: str) -> str:
    normalized = _normalize_supported_math(expression)
    if not normalized.strip() or len(normalized) > 4000:
        raise ExamPdfError("A mathematical expression is empty or too large.")
    target = io.BytesIO()
    try:
        mathtext.math_to_image(
            f"${normalized}$",
            target,
            format="svg",
            dpi=180,
            color="#111827",
        )
    except Exception:
        raise ExamPdfError("A mathematical expression could not be rendered safely.") from None
    encoded = base64.b64encode(target.getvalue()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _normalize_supported_math(expression: str) -> str:
    value = expression.strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    value = value.replace("\\lvert", "\\left|").replace("\\rvert", "\\right|")
    cases = re.search(r"\\begin\{cases\}(.+?)\\end\{cases\}", value, re.DOTALL)
    if cases:
        rows = []
        for row in re.split(r"\\\\", cases.group(1)):
            columns = [part.strip() for part in row.split("&") if part.strip()]
            if not columns:
                raise ExamPdfError("A piecewise expression is malformed.")
            rows.append(r"\quad ".join(columns))
        replacement = r"\left\{\substack{" + r"\\".join(rows) + r"}\right."
        value = value[: cases.start()] + replacement + value[cases.end() :]
    if re.search(r"\\begin\{|\\end\{", value):
        raise ExamPdfError("An unsupported mathematical environment was supplied.")
    return value


_PDF_CSS = """
@page { size: A4; margin: 0; }
body { font-family: sans-serif; font-size: 10.2pt; line-height: 1.42; color: #172033; }
h1, h2, h3, p { margin-top: 0; }
h1 { color: #17365d; font-size: 22pt; margin-bottom: 10pt; }
h2 { color: #17365d; font-size: 13.5pt; margin: 0; page-break-after: avoid; }
h3 { color: #274c77; font-size: 10.5pt; margin: 9pt 0 3pt; page-break-after: avoid; }
ul, ol { margin: 4pt 0 6pt 18pt; padding: 0; }
li { margin-bottom: 3pt; }
.document-header { border-bottom: 2pt solid #2f6690; padding-bottom: 11pt; margin-bottom: 14pt; }
.document-label { color: #2f6690; font-size: 8.5pt; font-weight: bold; letter-spacing: 1.2pt; }
.metadata { display: flex; background: #edf4f8; padding: 8pt 10pt; border-radius: 4pt; }
.meta-cell { width: 33%; }
.meta-cell span { display: block; color: #526579; font-size: 8pt; text-transform: uppercase; }
.meta-cell strong { display: block; color: #172033; font-size: 10pt; margin-top: 2pt; }
.topics { margin: 8pt 0 0; }
.instructions { background: #f7f9fb; border-left: 3pt solid #6b98b8; padding: 8pt 11pt; margin-bottom: 16pt; page-break-inside: avoid; }
.question, .solution { border-top: 1pt solid #c8d5df; padding-top: 10pt; margin: 0 0 17pt; }
.question { page-break-inside: avoid; }
.question-heading { display: flex; align-items: baseline; margin-bottom: 7pt; page-break-after: avoid; }
.question-heading h2 { width: 34%; }
.question-meta { width: 42%; color: #526579; font-size: 8.8pt; text-align: center; }
.marks { width: 24%; color: #17365d; font-weight: bold; text-align: right; }
.prompt, .question-recap { margin-bottom: 7pt; }
.question-recap { background: #f7f9fb; padding: 7pt 9pt; border-left: 2pt solid #8aa8bd; }
.question-part, .solution-part { page-break-inside: avoid; margin: 9pt 0 13pt; padding-left: 7pt; border-left: 1.5pt solid #c8d5df; }
.part-heading { display: flex; justify-content: space-between; color: #17365d; margin-bottom: 5pt; page-break-after: avoid; }
.options { page-break-inside: avoid; margin-left: 24pt; }
.provided { page-break-inside: avoid; background: #f7f9fb; padding: 6pt 8pt; }
.answer-label { color: #657789; font-size: 8pt; font-weight: bold; margin-top: 9pt; }
.answer-line { border-bottom: .6pt solid #ccd5dc; height: 14pt; }
.key-notice { background: #fff5d9; border-left: 3pt solid #d7a928; padding: 7pt 10pt; page-break-inside: avoid; }
.solution-lead, .keep-together, .mark-block, .citations { page-break-inside: avoid; }
.keep-with-next { page-break-after: avoid; }
.final-answer { background: #edf7ed; border-left: 3pt solid #4b8b57; padding: 7pt 9pt; font-weight: bold; }
.worked-step { page-break-inside: avoid; margin-bottom: 6pt; }
.correct-option { page-break-inside: avoid; color: #234f2a; }
.mark-block { background: #f7f9fb; padding: 6pt 9pt; margin-top: 8pt; }
.citations { color: #526579; font-size: 8.7pt; margin-top: 8pt; }
.math-inline { height: 1.25em; vertical-align: -0.32em; margin: 0 1pt; }
.math-display { text-align: center; margin: 8pt 0; page-break-inside: avoid; }
.math-display img { max-width: 96%; height: auto; }
"""


def _render_html(content: str, *, filename: str, footer_label: str) -> RenderedPdf:
    stream = io.BytesIO()
    writer = fitz.DocumentWriter(stream)
    story = fitz.Story(html=f"<html><body>{content}</body></html>", user_css=_PDF_CSS)
    more = 1
    while more:
        device = writer.begin_page(fitz.Rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT))
        more, _ = story.place(CONTENT_RECT)
        story.draw(device)
        writer.end_page()
    writer.close()
    document = fitz.open(stream=stream.getvalue(), filetype="pdf")
    total = document.page_count
    for index, page in enumerate(document, start=1):
        page.draw_line((48, 805), (547, 805), color=(0.75, 0.8, 0.84), width=0.5)
        page.insert_text(
            (48, 823),
            f"{footer_label} | Page {index} of {total}",
            fontsize=8,
            fontname="helv",
            color=(0.30, 0.36, 0.42),
        )
    target = io.BytesIO()
    document.save(target, garbage=4, deflate=True)
    document.close()
    rendered = RenderedPdf(target.getvalue(), filename, total)
    validate_pdf_artifact(rendered)
    return rendered
