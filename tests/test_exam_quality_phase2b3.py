"""Deterministic Phase 2B.3 academic-quality and PDF-rendering gates."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from app.exam_blueprint import allocate_question_marks, build_exam_blueprint
from app.exam_contracts import QuestionType
from app.exam_rendering import (
    ExamPdfError,
    render_answer_key_pdf,
    render_student_exam_pdf,
    validate_math_markup,
)
from app.exam_similarity import DIVERSITY_RULE_VERSION, compare_within_exam
from app.exam_validation import validate_generated_question_bundle
from tests.test_exam_generator import candidate, citation, request_model


def _render_and_inspect_every_page(value: bytes, folder: Path, prefix: str) -> list[str]:
    texts: list[str] = []
    with fitz.open(stream=value, filetype="pdf") as document:
        assert document.page_count >= 1
        for index, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
            target = folder / f"{prefix}-{index}.png"
            pixmap.save(target)
            assert target.read_bytes().startswith(b"\x89PNG")
            text = page.get_text()
            texts.append(text)
            # Count non-white raster samples so a footer-only overflow page cannot pass.
            samples = pixmap.samples
            nonwhite = sum(1 for value in samples if value < 245)
            assert nonwhite / len(samples) > 0.002
    return texts


def test_math_is_typeset_and_all_fixture_pages_render_cleanly(tmp_path: Path) -> None:
    proposed = candidate("phase2b3-math")
    first = proposed.answer_key.solutions[0].model_copy(
        update={
            "final_answer": (
                r"$X(s)=\frac{1}{s+\alpha}$, $\lvert X(j\omega)\rvert="
                r"\sqrt{1/(\alpha^2+\omega^2)}$, and "
                r"$\angle X(j\omega)=-\tan^{-1}(\omega/\alpha)$."
            ),
            "worked_steps": [
                r"Use $X(s)=\int_{0}^{\infty}e^{-(s+\alpha)t}\,dt$.",
                r"For $x(t)=\begin{cases}1 & 0\leq t<T\\0 & \text{otherwise}\end{cases}$, apply the stated interval.",
                r"Therefore $X(s)=\frac{1}{s+\alpha}$ with $\operatorname{ROC}: \Re(s)>-\alpha$.",
            ],
            "mark_allocation": [
                "Method or governing principle: 3 marks",
                "Substantive working step 2: 4 marks",
                "Final result and conclusion: 3 marks",
            ],
        }
    )
    answer_key = proposed.answer_key.model_copy(
        update={"solutions": [first, proposed.answer_key.solutions[1]]}
    )
    student = render_student_exam_pdf(proposed.student_exam)
    key = render_answer_key_pdf(answer_key, proposed.student_exam)
    student_texts = _render_and_inspect_every_page(
        student.content, tmp_path, "student"
    )
    key_texts = _render_and_inspect_every_page(key.content, tmp_path, "key")
    extracted = "\n".join(student_texts + key_texts)
    for marker in ("$", r"\frac", r"\sum", r"\infty", r"\mathcal", r"\text"):
        assert marker not in extracted
    assert "Final answer:" not in "\n".join(student_texts)
    assert "Final answer:" in "\n".join(key_texts)


def test_question_and_mcq_options_stay_on_the_same_page(tmp_path: Path) -> None:
    rendered = render_student_exam_pdf(candidate("phase2b3-layout").student_exam)
    pages = _render_and_inspect_every_page(rendered.content, tmp_path, "layout")
    page = next(text for text in pages if "Question 2" in text)
    assert "It combines shifted signal values." in page
    assert "It only changes signal amplitude." in page


def test_unsupported_math_fails_before_pdf_publication() -> None:
    with pytest.raises(ExamPdfError):
        validate_math_markup([r"$$\begin{aligned}x&=1\\y&=2\end{aligned}$$"])
    with pytest.raises(ExamPdfError):
        validate_math_markup([r"Raw \frac{1}{2} in prose"])


def test_generic_diversity_rejects_duplicate_tasks_not_shared_formulas() -> None:
    assert DIVERSITY_RULE_VERSION == "signals-within-exam-diversity-v3"
    assert 1 in compare_within_exam(
        ["Calculate the requested value for 2.", "Calculate the requested value for 3."],
        required_outputs=["one numeric value", "one numeric value"],
    )
    assert 1 not in compare_within_exam(
        ["Derive $Y=XH$ for the first system.", "Interpret $Y=XH$ for a second system."],
        required_outputs=["one derivation", "one interpretation"],
    )


def _validated_bundle(*, question_update: dict, solution_update: dict):
    proposed = candidate("phase2b3-validation")
    question = proposed.generated_questions[0].model_copy(update=question_update)
    solution = proposed.answer_key.solutions[0].model_copy(update=solution_update)
    specification = proposed.blueprint.question_specs[0].model_copy(
        update={
            "question_type": question.question_type,
            "marks": question.marks,
            "requires_derivation_steps": question.question_type
            is QuestionType.DERIVATION,
        }
    )
    return validate_generated_question_bundle(
        specification,
        question,
        solution,
        allowed_evidence={"S1": citation()},
    )


def test_symbolically_equivalent_reversed_equation_is_accepted() -> None:
    result = _validated_bundle(
        question_update={
            "question_type": QuestionType.CALCULATION,
            "prompt": "Calculate $x$ from the stated equality.",
            "provided_formulas_data": ["The equality is $x=1$."],
        },
        solution_update={
            "final_answer": "$x=1$.",
            "worked_steps": ["Substitute the data.", "Therefore $1=x$."],
        },
    )
    assert result.valid


def test_ambiguous_symbolic_equivalence_and_self_correction_fail_safely() -> None:
    mismatch = _validated_bundle(
        question_update={
            "question_type": QuestionType.CALCULATION,
            "prompt": "Calculate $x$ from the stated equality.",
            "provided_formulas_data": ["Use the stated equality."],
        },
        solution_update={
            "final_answer": "$x=a$.",
            "worked_steps": ["Substitute the data.", "Therefore $x=b$."],
        },
    )
    contradiction = _validated_bundle(
        question_update={},
        solution_update={
            "worked_steps": [
                "State the cited principle.",
                "Wait, checking the sign; instead, the answer is different.",
            ]
        },
    )
    assert "final_answer_solution_contradiction" in {
        item.code for item in mismatch.issues
    }
    assert "unresolved_solution_self_correction" in {
        item.code for item in contradiction.issues
    }


def test_generated_topic_nouns_do_not_define_outputs_and_mcq_disagreement_fails() -> None:
    incomplete = _validated_bundle(
        question_update={"prompt": "State the magnitude and phase of the coefficient."},
        solution_update={
            "final_answer": r"The phase is $-\pi/2$.",
            "worked_steps": [
                "Use the coefficient definition.",
                r"The phase is $-\pi/2$.",
            ],
        },
    )
    proposed = candidate("phase2b3-mcq")
    specification = proposed.blueprint.question_specs[1]
    question = proposed.generated_questions[1]
    solution = proposed.answer_key.solutions[1].model_copy(
        update={
            "final_answer": "It only changes signal amplitude.",
            "worked_steps": ["Therefore option B is correct."],
        }
    )
    mcq = validate_generated_question_bundle(
        specification,
        question,
        solution,
        allowed_evidence={"S1": citation()},
    )
    assert "incomplete_multi_part_answer" not in {
        item.code for item in incomplete.issues
    }
    assert "mcq_answer_text_mismatch" in {item.code for item in mcq.issues}


def test_weighted_marks_are_stable_and_blueprint_covers_types_and_topics() -> None:
    types = [
        QuestionType.MCQ,
        QuestionType.CONCEPTUAL,
        QuestionType.CALCULATION,
        QuestionType.DERIVATION,
        QuestionType.MCQ,
    ]
    difficulties = ["introductory", "intermediate", "advanced", "introductory", "intermediate"]
    marks = allocate_question_marks(types, difficulties, total_marks=100)
    assert sum(marks) == 100
    assert marks[0] < marks[1] < marks[2]
    assert marks[4] < marks[3]
    request = request_model(
        topics=["Fourier series", "Laplace transform"],
        question_count=5,
        question_types=["mcq", "conceptual", "calculation", "derivation"],
        total_marks=100,
    )
    blueprint = build_exam_blueprint(
        request,
        exam_id="phase2b3-blueprint",
        topic_source_ids={
            "Fourier series": ("S1",),
            "Laplace transform": ("S2",),
        },
    )
    assert {item.question_type for item in blueprint.question_specs} == set(types)
    assert {item.topic for item in blueprint.question_specs} == set(request.topics)
    assert sum(item.marks for item in blueprint.question_specs) == 100
