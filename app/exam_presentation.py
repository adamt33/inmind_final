"""Canonical Markdown rendering for validated structured exam projections."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.exam_contracts import AnswerKey, CitationMetadata, StudentExam
from app.exam_parts_contracts import AnswerKeyV2, StudentExamV2


def format_student_exam_markdown(value: Mapping[str, Any]) -> str:
    """Render only student-safe fields while preserving validated LaTeX."""

    if value.get("schema_version") == "2.0":
        exam = StudentExamV2.model_validate(value)
        return _student_v2(exam)
    exam = StudentExam.model_validate(value)
    return _student_v1(exam)


def format_answer_key_markdown(value: Mapping[str, Any]) -> str:
    """Render the protected answer projection after explicit retrieval."""

    if value.get("schema_version") == "2.0":
        answer_key = AnswerKeyV2.model_validate(value)
        return _answer_v2(answer_key)
    answer_key = AnswerKey.model_validate(value)
    return _answer_v1(answer_key)


def _exam_header(
    *, title: str, course: str, topics: list[str], duration: int | None, marks: int
) -> list[str]:
    values = [
        f"# {title}",
        "",
        f"**Course:** {course}",
        f"**Topics:** {', '.join(topics)}",
        f"**Duration:** {duration} minutes" if duration is not None else "**Duration:** Not specified",
        f"**Total marks:** {marks}",
    ]
    return values


def _student_v1(exam: StudentExam) -> str:
    lines = _exam_header(
        title=exam.title,
        course=exam.course,
        topics=exam.topics,
        duration=exam.duration_minutes,
        marks=exam.total_marks,
    )
    lines.extend(["", "## Instructions", *[f"- {item}" for item in exam.instructions]])
    for index, question in enumerate(exam.questions, start=1):
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Question {index} ({question.marks} marks)",
                f"*{question.question_type.value.replace('_', ' ').title()} - {question.difficulty.title()}*",
                "",
                question.prompt,
            ]
        )
        if question.options:
            lines.extend(
                [f"- **{option.option_id}.** {option.text}" for option in question.options]
            )
        if question.provided_formulas_data and question.provided_formulas_data != [question.prompt]:
            lines.extend(
                ["", "**Provided formulas/data**", *[f"- {item}" for item in question.provided_formulas_data]]
            )
    return "\n".join(lines).strip() + "\n"


def _student_v2(exam: StudentExamV2) -> str:
    lines = _exam_header(
        title=exam.title,
        course=exam.course,
        topics=exam.topics,
        duration=exam.duration_minutes,
        marks=exam.total_marks,
    )
    lines.extend(["", "## Instructions", *[f"- {item}" for item in exam.instructions]])
    for index, question in enumerate(exam.questions, start=1):
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Question {index} ({question.marks} marks)",
                f"*{question.question_type.value.replace('_', ' ').title()} - {question.difficulty.title()}*",
                "",
                question.shared_stem,
            ]
        )
        for offset, part in enumerate(question.parts):
            label = chr(ord("a") + offset)
            lines.extend(["", f"**({label}) ({part.marks} marks)**", part.prompt])
            if part.options:
                lines.extend(
                    [f"- **{option.option_id}.** {option.text}" for option in part.options]
                )
    return "\n".join(lines).strip() + "\n"


def _answer_v1(answer_key: AnswerKey) -> str:
    lines = [
        f"# {answer_key.title}",
        "",
        "**Protected answer key**",
        f"**Course:** {answer_key.course}",
        f"**Total marks:** {answer_key.total_marks}",
    ]
    for index, solution in enumerate(answer_key.solutions, start=1):
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Question {index}",
                "",
                "**Correct answer**",
                solution.final_answer,
                "",
                "**Worked solution**",
                *[f"{step_index}. {step}" for step_index, step in enumerate(solution.worked_steps, start=1)],
                "",
                "**Mark allocation**",
                *[f"- {item}" for item in solution.mark_allocation],
                "",
                "**Lecture citations**",
                *[f"- {_citation_label(item)}" for item in solution.citations],
            ]
        )
        if solution.correct_option_id is not None:
            lines.extend(["", f"**Correct option:** {solution.correct_option_id}"])
    return "\n".join(lines).strip() + "\n"


def _answer_v2(answer_key: AnswerKeyV2) -> str:
    lines = [
        f"# {answer_key.title}",
        "",
        "**Protected answer key**",
        f"**Course:** {answer_key.course}",
        f"**Total marks:** {answer_key.total_marks}",
    ]
    for index, question in enumerate(answer_key.solutions, start=1):
        lines.extend(["", "---", "", f"## Question {index}", "", question.shared_stem])
        for offset, part in enumerate(question.parts):
            label = chr(ord("a") + offset)
            lines.extend(
                [
                    "",
                    f"### Part ({label}) ({part.marks} marks)",
                    "",
                    "**Correct answer**",
                    part.correct_answer,
                    "",
                    "**Worked solution**",
                    *[f"{step_index}. {step}" for step_index, step in enumerate(part.worked_steps, start=1)],
                    "",
                    "**Mark allocation**",
                    *[f"- {item}" for item in part.mark_allocation],
                    "",
                    "**Lecture citations**",
                    *[f"- {_citation_label(item)}" for item in part.citations],
                ]
            )
            if part.correct_option_id is not None:
                lines.extend(["", f"**Correct option:** {part.correct_option_id}"])
    return "\n".join(lines).strip() + "\n"


def _citation_label(citation: CitationMetadata) -> str:
    return (
        f"[{citation.source_id}] {citation.filename}, "
        f"{citation.citation_unit} {citation.unit_number}"
    )
