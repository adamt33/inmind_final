"""Strict layered validation for versioned explicit-part exams."""

from __future__ import annotations

import re
from typing import Mapping

from app.exam_contracts import (
    BlueprintQuestionSpecification,
    CitationMetadata,
    ExamRequest,
    GeneratedQuestion,
    QuestionType,
    ValidationIssue,
    ValidationResult,
    WorkedSolution,
)
from app.exam_parts_contracts import (
    BlueprintQuestionSpecificationV2,
    GeneratedExamCandidateV2,
    GeneratedQuestionPart,
    StudentQuestionPart,
    WorkedSolutionPart,
)
from app.exam_parts_wire import GeneratedQuestionPartsBundle
from app.exam_similarity import compare_within_exam
from app.exam_validation import validate_generated_question_bundle


_TASK_ACTION = re.compile(
    r"\b(?:calculate|compute|derive|determine|evaluate|find|identify|interpret|"
    r"plot|prove|show|sketch|state|verify|compare|explain|select|describe)\b",
    re.IGNORECASE,
)
_ANSWER_LEAK = re.compile(
    r"(?:\[\s*correct\s*\]|\bcorrect\s+(?:choice|option)\s*[:=])",
    re.IGNORECASE,
)


class SharedStemNormalizationError(ValueError):
    """A provider-owned task cannot be relocated without ambiguity."""


def _issue(code: str, message: str, field: str | None = None) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, field=field)


def _result(issues: list[ValidationIssue]) -> ValidationResult:
    return ValidationResult(valid=not issues, issues=issues)


def validate_parts_question_bundle(
    specification: BlueprintQuestionSpecificationV2,
    bundle: GeneratedQuestionPartsBundle,
    *,
    allowed_evidence: Mapping[str, CitationMetadata],
) -> ValidationResult:
    """Validate every part first and then its immutable parent question."""

    issues: list[ValidationIssue] = []
    question = bundle.question
    solution = bundle.solution
    expected_keys = [part.part_key for part in specification.parts]
    if question.question_key != specification.question_key or solution.question_key != specification.question_key:
        issues.append(_issue("question_blueprint_mismatch", "Question keys must match the blueprint.", "question_key"))
    if question.question_type != specification.question_type or question.difficulty != specification.difficulty or question.marks != specification.marks:
        issues.append(_issue("question_blueprint_mismatch", "Question metadata must match the blueprint.", specification.question_key))
    if [part.part_key for part in question.parts] != expected_keys:
        issues.append(_issue("part_order_mismatch", "Question parts must match blueprint order.", f"{specification.question_key}.parts"))
    if [part.part_key for part in solution.parts] != expected_keys:
        issues.append(_issue("answer_part_order_mismatch", "Answer parts must match blueprint order.", f"{specification.question_key}.solutions"))
    if sum(part.marks for part in question.parts) != specification.marks or sum(part.marks for part in solution.parts) != specification.marks:
        issues.append(_issue("part_marks_sum_mismatch", "Part marks must equal question marks.", f"{specification.question_key}.marks"))
    if _TASK_ACTION.search(question.shared_stem):
        issues.append(_issue("unassigned_stem_output", "The shared stem must contain context only; every task belongs to a part.", f"{specification.question_key}.shared_stem"))
    if _ANSWER_LEAK.search(question.shared_stem):
        issues.append(_issue("student_answer_leak", "The student stem contains answer metadata.", f"{specification.question_key}.shared_stem"))
    question_parts = {part.part_key: part for part in question.parts}
    solution_parts = {part.part_key: part for part in solution.parts}
    for part_spec in specification.parts:
        part = question_parts.get(part_spec.part_key)
        answer = solution_parts.get(part_spec.part_key)
        if part is None or answer is None:
            issues.append(_issue("missing_part", "Every blueprint part requires question and answer content.", part_spec.part_key))
            continue
        issues.extend(_validate_part(specification, part_spec, question.shared_stem, part, answer, allowed_evidence))
    if _has_exact_duplicate([part.prompt for part in question.parts]):
        issues.append(_issue("duplicate_question_part", "Question parts must represent distinct tasks.", f"{specification.question_key}.parts"))
    return _result(issues)


def _validate_part(
    question_spec: BlueprintQuestionSpecificationV2,
    part_spec,
    shared_stem: str,
    part: GeneratedQuestionPart,
    answer: WorkedSolutionPart,
    allowed_evidence: Mapping[str, CitationMetadata],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not part.prompt.strip():
        issues.append(
            _issue(
                "missing_required_output",
                "Every exam part requires a substantive student task.",
                f"{part_spec.part_key}.prompt",
            )
        )
    if not answer.correct_answer.strip() or any(
        not step.strip() for step in answer.worked_steps
    ):
        issues.append(
            _issue(
                "missing_required_output",
                "Every exam part requires a substantive answer and worked solution.",
                f"{part_spec.part_key}.solution",
            )
        )
    if part.required_output != part_spec.required_output or part.marks != part_spec.marks or answer.marks != part_spec.marks:
        issues.append(_issue("part_blueprint_mismatch", "Generated part metadata must match its blueprint.", part_spec.part_key))
    if _ANSWER_LEAK.search(part.prompt) or any(_ANSWER_LEAK.search(option.text) for option in part.options):
        issues.append(_issue("student_answer_leak", "A student part contains answer metadata.", part_spec.part_key))
    try:
        legacy_question = GeneratedQuestion(
            question_id=question_spec.question_key,
            question_type=question_spec.question_type,
            difficulty=question_spec.difficulty,
            prompt=part.prompt,
            marks=part.marks,
            options=part.options,
            provided_formulas_data=(
                [shared_stem, part.prompt]
                if question_spec.question_type in {QuestionType.CALCULATION, QuestionType.VISUAL_INTERPRETATION}
                else []
            ),
            citations=part.citations,
        )
        legacy_solution = WorkedSolution(
            question_id=question_spec.question_key,
            final_answer=answer.correct_answer,
            worked_steps=answer.worked_steps,
            mark_allocation=answer.mark_allocation,
            citations=answer.citations,
            correct_option_id=answer.correct_option_id,
        )
        legacy_spec = BlueprintQuestionSpecification(
            question_id=question_spec.question_key,
            question_type=question_spec.question_type,
            difficulty=question_spec.difficulty,
            topic=question_spec.topic,
            marks=part_spec.marks,
            source_ids=part_spec.source_ids,
            mcq_option_count=(question_spec.mcq_option_count if question_spec.question_type is QuestionType.MCQ else None),
            requires_derivation_steps=(question_spec.question_type is QuestionType.DERIVATION and part_spec.cognitive_purpose == "derive_result"),
        )
        result = validate_generated_question_bundle(
            legacy_spec,
            legacy_question,
            legacy_solution,
            allowed_evidence=allowed_evidence,
            required_output=part_spec.required_output,
        )
    except ValueError:
        issues.append(_issue("invalid_part_structure", "Part content could not form a canonical answer.", part_spec.part_key))
        return issues
    for issue in result.issues:
        location = issue.field
        if location and location.startswith(question_spec.question_key):
            location = part_spec.part_key + location[len(question_spec.question_key):]
        elif location in {"question_text", "correct_answer"} or (location or "").startswith("solution_steps"):
            location = f"{part_spec.part_key}.{location}"
        else:
            location = part_spec.part_key
        issues.append(_issue(issue.code, issue.message, location))
    return issues


def validate_parts_candidate(
    request: ExamRequest,
    candidate: GeneratedExamCandidateV2,
    *,
    allowed_evidence: Mapping[str, CitationMetadata],
    expected_style_metadata,
) -> ValidationResult:
    issues: list[ValidationIssue] = []
    blueprint = candidate.blueprint
    expected_keys = [f"Q{index}" for index in range(1, request.question_count + 1)]
    if (
        blueprint.course != request.course
        or blueprint.topics != request.topics
        or blueprint.duration_minutes != request.duration_minutes
        or blueprint.total_marks != (request.total_marks or request.question_count * 10)
    ):
        issues.append(_issue("blueprint_request_mismatch", "Blueprint differs from the immutable request.", "blueprint"))
    if [item.question_key for item in blueprint.question_specs] != expected_keys:
        issues.append(_issue("unstable_question_ids", "Question keys must remain sequential.", "question_specs"))
    if sum(item.marks for item in blueprint.question_specs) != blueprint.total_marks:
        issues.append(_issue("marks_sum_mismatch", "Question marks must equal exam marks.", "total_marks"))
    if candidate.style_metadata != expected_style_metadata:
        issues.append(_issue("style_metadata_mismatch", "Style metadata differs from the frozen profile.", "style_metadata"))
    if candidate.student_exam.exam_id != blueprint.exam_id or candidate.answer_key.exam_id != blueprint.exam_id:
        issues.append(_issue("exam_id_mismatch", "All exam artifacts require one exam identifier.", "exam_id"))
    if (
        candidate.student_exam.course != request.course
        or candidate.answer_key.course != request.course
    ):
        issues.append(_issue("course_mismatch", "All exam artifacts must remain scoped to the immutable course.", "course"))
    expected_types = [
        request.question_types[index % len(request.question_types)]
        for index in range(request.question_count)
    ]
    if [item.question_type for item in blueprint.question_specs] != expected_types:
        issues.append(_issue("question_type_distribution_mismatch", "Blueprint question types differ from the immutable request.", "question_specs"))
    for values, field in (
        ([item.question_key for item in candidate.generated_questions], "generated_questions"),
        ([item.question_key for item in candidate.student_exam.questions], "student_questions"),
        ([item.question_key for item in candidate.answer_key.solutions], "answer_key"),
    ):
        if values != expected_keys:
            issues.append(_issue("question_order_mismatch", "Exam question order must match the blueprint.", field))
    by_question = {item.question_key: item for item in candidate.generated_questions}
    by_solution = {item.question_key: item for item in candidate.answer_key.solutions}
    by_student = {item.question_key: item for item in candidate.student_exam.questions}
    for spec in blueprint.question_specs:
        question = by_question.get(spec.question_key)
        solution = by_solution.get(spec.question_key)
        student = by_student.get(spec.question_key)
        if question is None or solution is None or student is None:
            continue
        projection = question.model_dump()
        projection["parts"] = [part.model_dump(exclude={"citations"}) for part in question.parts]
        if student.model_dump() != projection:
            issues.append(_issue("student_question_projection_mismatch", "Student question differs from validated generated content.", spec.question_key))
        issues.extend(
            validate_parts_question_bundle(
                spec,
                GeneratedQuestionPartsBundle(question=question, solution=solution),
                allowed_evidence=allowed_evidence,
            ).issues
        )
    combined_prompts = [
        " ".join([item.shared_stem, *[part.prompt for part in item.parts]])
        for item in candidate.generated_questions
    ]
    if _has_exact_duplicate(combined_prompts):
        issues.append(_issue("within_exam_duplicate", "Exam questions must be distinct.", "questions"))
    if candidate.student_exam.total_marks != blueprint.total_marks or candidate.answer_key.total_marks != blueprint.total_marks:
        issues.append(_issue("marks_sum_mismatch", "Rendered artifact totals must match the blueprint.", "total_marks"))
    return _result(issues)


def normalize_shared_stem_task(
    specification: BlueprintQuestionSpecificationV2,
    bundle: GeneratedQuestionPartsBundle,
) -> GeneratedQuestionPartsBundle:
    """Relocate an unambiguous provider task from a shared stem unchanged.

    This is structural normalization only.  It never edits the task wording or
    any answer, citation, mark, key, order, or unaffected part.
    """

    stem = bundle.question.shared_stem
    if not _TASK_ACTION.search(stem):
        return bundle
    sentences = [item for item in re.split(r"(?<=[.!?])\s+", stem) if item]
    task_sentences = [item for item in sentences if _TASK_ACTION.search(item)]
    context_sentences = [item for item in sentences if item not in task_sentences]
    if not task_sentences or not context_sentences:
        raise SharedStemNormalizationError("ambiguous_shared_stem_task")
    target = _unique_stem_target(specification, task_sentences)
    if target is None:
        raise SharedStemNormalizationError("ambiguous_shared_stem_task")
    moved_task = " ".join(task_sentences).strip()
    context = " ".join(context_sentences).strip()
    if not moved_task or not context:
        raise SharedStemNormalizationError("ambiguous_shared_stem_task")
    updated_parts: list[GeneratedQuestionPart] = []
    for part in bundle.question.parts:
        if part.part_key != target:
            updated_parts.append(part)
            continue
        # When the provider already duplicated the task in the part, the moved
        # authoritative task replaces that duplicate.  Otherwise it is appended.
        prompt = moved_task if _TASK_ACTION.search(part.prompt) else f"{part.prompt} {moved_task}".strip()
        updated_parts.append(part.model_copy(update={"prompt": prompt}))
    return GeneratedQuestionPartsBundle(
        question=bundle.question.model_copy(
            update={"shared_stem": context, "parts": updated_parts}
        ),
        solution=bundle.solution.model_copy(update={"shared_stem": context}),
    )


def _unique_stem_target(
    specification: BlueprintQuestionSpecificationV2,
    task_sentences: list[str],
) -> str | None:
    if len(specification.parts) == 1:
        return specification.parts[0].part_key
    labels = {
        match.group(1).casefold()
        for sentence in task_sentences
        for match in re.finditer(r"(?:part\s*)?\(([a-z])\)", sentence, re.I)
    }
    if len(labels) != 1:
        return None
    candidate = f"{specification.question_key}.{next(iter(labels))}"
    return candidate if any(part.part_key == candidate for part in specification.parts) else None


def _has_exact_duplicate(values: list[str]) -> bool:
    normalized = [" ".join(re.findall(r"[a-z0-9]+", value.casefold())) for value in values]
    return len(normalized) != len(set(normalized))
