"""Deterministic validators for Signals exam requests and artifacts."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Literal, Mapping
from uuid import UUID

from sympy import simplify
from sympy.core.relational import Equality
from sympy.parsing.latex import parse_latex

from app.exam_contracts import (
    AnswerKey,
    BlueprintQuestionSpecification,
    CitationMetadata,
    Difficulty,
    ExamBlueprint,
    ExamArtifactMetadata,
    ExamRequest,
    GeneratedExamCandidate,
    GeneratedQuestion,
    QuestionType,
    StyleMetadata,
    StudentExam,
    ValidationIssue,
    ValidationResult,
    WorkedSolution,
)
from app.exam_capabilities import supported_question_types
from app.exam_similarity import PrivateQuestionInventory, compare_within_exam


_LEAK_MARKERS = re.compile(
    r"(?:\[\s*correct\s*\]|\bcorrect\s+(?:choice|option)\s*[:=]|[✓✔])",
    re.IGNORECASE,
)
_UNSAFE_MATH = re.compile(r"\\\*")
_SAFE_PDF_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.pdf$")
_SAFE_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SELF_CORRECTION = re.compile(
    r"\b(?:wait|checking|let\s+(?:me|us)\s+(?:check|ensure)|on second thought|"
    r"actually,?\s+the answer|instead,?\s+the answer)\b",
    re.IGNORECASE,
)
_NUMERIC_RELATIVE_TOLERANCE = 1e-6


def _issue(code: str, message: str, field: str | None = None) -> ValidationIssue:
    return ValidationIssue(code=code, field=field, message=message)


def _result(issues: list[ValidationIssue]) -> ValidationResult:
    return ValidationResult(valid=not issues, issues=issues)


def validate_exam_request(
    request: ExamRequest,
    *,
    active_course: str,
) -> ValidationResult:
    issues: list[ValidationIssue] = []
    if request.course != active_course:
        issues.append(
            _issue(
                "exam_course_mismatch",
                "The exam course must match the active immutable course.",
                "course",
            )
        )
    if len(request.question_types) > request.question_count:
        issues.append(
            _issue(
                "question_type_balance_impossible",
                "Question count must allow every requested question type to appear.",
                "question_types",
            )
        )
    if len(request.topics) > request.question_count:
        issues.append(
            _issue(
                "topic_coverage_impossible",
                "Question count must allow every requested topic to appear.",
                "topics",
            )
        )
    allowed_types = set(supported_question_types(request.course))
    if any(item not in allowed_types for item in request.question_types):
        issues.append(
            _issue(
                "unsupported_question_type",
                "A requested question type is not enabled for this course.",
                "question_types",
            )
        )
    if request.course != "Signals and Systems" and (
        request.past_exam_style or request.assignment_style
    ):
        issues.append(
            _issue(
                "unsupported_style_option",
                "Past-exam and assignment style controls are available only for Signals and Systems.",
                "past_exam_style",
            )
        )
    if request.total_marks is not None and request.total_marks < request.question_count:
        issues.append(
            _issue(
                "marks_distribution_impossible",
                "Total marks must allow at least one mark per question.",
                "total_marks",
            )
        )
    if request.duration_minutes < request.question_count:
        issues.append(
            _issue(
                "duration_too_short",
                "Requested duration must allow at least one minute per question.",
                "duration_minutes",
            )
        )
    if request.duration_minutes > request.question_count * 120:
        issues.append(
            _issue(
                "duration_implausible",
                "Requested duration exceeds the bounded per-question duration policy.",
                "duration_minutes",
            )
        )
    return _result(issues)


def validate_blueprint(
    request: ExamRequest,
    blueprint: ExamBlueprint,
) -> ValidationResult:
    issues: list[ValidationIssue] = []
    specs = blueprint.question_specs
    ids = [item.question_id for item in specs]
    if blueprint.course != request.course:
        issues.append(_issue("course_mismatch", "Blueprint course differs from the request.", "course"))
    if blueprint.topics != request.topics:
        issues.append(_issue("topic_mismatch", "Blueprint topics differ from the request.", "topics"))
    if blueprint.duration_minutes != request.duration_minutes:
        issues.append(_issue("duration_mismatch", "Blueprint duration differs from the request.", "duration_minutes"))
    if len(specs) != request.question_count:
        issues.append(_issue("question_count_mismatch", "Blueprint question count differs from the request.", "question_specs"))
    if len(ids) != len(set(ids)):
        issues.append(_issue("duplicate_question_id", "Blueprint question identifiers must be unique.", "question_specs"))
    if ids != [f"Q{index}" for index in range(1, len(ids) + 1)]:
        issues.append(_issue("unstable_question_ids", "Question identifiers must be sequential and stable.", "question_specs"))
    requested_types = set(request.question_types)
    actual_types = {item.question_type for item in specs}
    if actual_types != requested_types:
        issues.append(_issue("question_type_distribution_mismatch", "Blueprint must use every and only requested question type.", "question_specs"))
    if {item.topic for item in specs} != set(request.topics):
        issues.append(
            _issue(
                "topic_distribution_mismatch",
                "Blueprint must cover every and only requested topic.",
                "question_specs",
            )
        )
    if request.difficulty is not Difficulty.MIXED:
        if any(item.difficulty != request.difficulty.value for item in specs):
            issues.append(_issue("difficulty_mismatch", "Blueprint difficulty differs from the request.", "question_specs"))
    elif len(specs) > 1 and len({item.difficulty for item in specs}) < 2:
        issues.append(_issue("mixed_difficulty_unbalanced", "Mixed difficulty requires at least two represented levels.", "question_specs"))
    marks = sum(item.marks for item in specs)
    if marks != blueprint.total_marks:
        issues.append(_issue("marks_sum_mismatch", "Question marks do not sum to blueprint total marks.", "total_marks"))
    if request.total_marks is not None and blueprint.total_marks != request.total_marks:
        issues.append(_issue("requested_marks_mismatch", "Blueprint total marks differ from the request.", "total_marks"))
    return _result(issues)


def validate_generated_candidate(
    request: ExamRequest,
    candidate: GeneratedExamCandidate,
    *,
    allowed_evidence: Mapping[str, CitationMetadata],
    private_inventory: PrivateQuestionInventory | None = None,
    expected_style_metadata: StyleMetadata | None = None,
    check_internal_duplicates: bool = True,
) -> ValidationResult:
    issues = list(validate_blueprint(request, candidate.blueprint).issues)
    student = candidate.student_exam
    key = candidate.answer_key
    specs = candidate.blueprint.question_specs
    spec_by_id = {item.question_id: item for item in specs}
    student_question_by_id = {item.question_id: item for item in student.questions}
    question_by_id = {
        item.question_id: item for item in candidate.generated_questions
    }
    solution_by_id = {item.question_id: item for item in key.solutions}
    expected_ids = list(spec_by_id)

    if (
        expected_style_metadata is not None
        and candidate.style_metadata != expected_style_metadata
    ):
        issues.append(
            _issue(
                "style_metadata_mismatch",
                "Generated style metadata differs from the audited request profile.",
                "style_metadata",
            )
        )

    if student.exam_id != candidate.blueprint.exam_id or key.exam_id != candidate.blueprint.exam_id:
        issues.append(_issue("exam_id_mismatch", "All exam artifacts must share one exam identifier.", "exam_id"))
    if student.course != request.course or key.course != request.course:
        issues.append(_issue("course_mismatch", "All exam artifacts must remain scoped to the requested course.", "course"))
    if student.topics != request.topics:
        issues.append(_issue("topic_mismatch", "Student exam topics differ from the request.", "topics"))
    if student.total_marks != candidate.blueprint.total_marks or key.total_marks != candidate.blueprint.total_marks:
        issues.append(_issue("marks_sum_mismatch", "Student and answer-key totals must match the blueprint.", "total_marks"))
    if [item.question_id for item in student.questions] != expected_ids:
        issues.append(_issue("student_question_mismatch", "Student questions must match blueprint order and identifiers.", "questions"))
    if [item.question_id for item in key.solutions] != expected_ids:
        issues.append(_issue("answer_key_question_mismatch", "Answer-key items must match blueprint order and identifiers.", "solutions"))
    if [item.question_id for item in candidate.generated_questions] != expected_ids:
        issues.append(_issue("generated_question_mismatch", "Generated questions must match blueprint order and identifiers.", "generated_questions"))

    duplicate_decisions = (
        compare_within_exam([item.prompt for item in student.questions])
        if check_internal_duplicates
        else {}
    )
    if check_internal_duplicates and duplicate_decisions:
        issues.append(_issue("within_exam_duplicate", "Generated questions must be distinct.", "questions"))

    for question_id in expected_ids:
        spec = spec_by_id[question_id]
        student_question = student_question_by_id.get(question_id)
        question = question_by_id.get(question_id)
        solution = solution_by_id.get(question_id)
        if question is None or student_question is None or solution is None:
            continue
        if student_question.model_dump() != question.model_dump(
            exclude={"citations"}
        ):
            issues.append(_issue("student_question_projection_mismatch", "Student question differs from its validated generated question.", question_id))
        if question.question_type != spec.question_type or question.difficulty != spec.difficulty or question.marks != spec.marks:
            issues.append(_issue("question_blueprint_mismatch", "Generated question does not match its blueprint specification.", question_id))
        if _LEAK_MARKERS.search(question.prompt) or any(_LEAK_MARKERS.search(option.text) for option in question.options):
            issues.append(_issue("student_answer_leak", "Student questions must not mark a correct answer.", question_id))
        if _unsafe_markup([question.prompt, *question.provided_formulas_data]):
            issues.append(_issue("unsafe_math_markup", "Mathematical Markdown is malformed or escaped unsafely.", question_id))
        if _unsafe_markup([solution.final_answer, *solution.worked_steps]):
            issues.append(_issue("unsafe_math_markup", "Answer-key mathematical Markdown is malformed or escaped unsafely.", question_id))
        _validate_answer_consistency(question, solution, issues)
        _validate_solution_quality(question, solution, issues)
        if question.question_type in {
            QuestionType.CALCULATION,
            QuestionType.VISUAL_INTERPRETATION,
        } and not question.provided_formulas_data:
            issues.append(
                _issue(
                    "missing_required_data",
                    "Calculation and visual questions must provide the data or formula needed to solve them.",
                    question_id,
                )
            )
        if (
            spec.requires_derivation_steps
            and len(solution.worked_steps) < 2
        ):
            issues.append(
                _issue(
                    "insufficient_worked_steps",
                    "A derivation question requires more than one explicit worked step.",
                    question_id,
                )
            )
        _validate_citations(question.citations, allowed_evidence, question_id, issues)
        _validate_citations(solution.citations, allowed_evidence, question_id, issues)
        question_sources = {item.source_id for item in question.citations}
        solution_sources = {item.source_id for item in solution.citations}
        if not set(spec.source_ids).issubset(question_sources & solution_sources):
            issues.append(_issue("solution_support_mismatch", "Question and solution must share their blueprint lecture support.", question_id))
        option_ids = {item.option_id for item in question.options}
        if question.question_type is QuestionType.MCQ:
            if solution.correct_option_id not in option_ids:
                issues.append(_issue("mcq_correct_option_invalid", "MCQ answer key must identify exactly one supplied option.", question_id))
            if spec.mcq_option_count != len(question.options):
                issues.append(_issue("mcq_option_count_mismatch", "MCQ option count differs from its blueprint.", question_id))
        elif solution.correct_option_id is not None:
            issues.append(_issue("unexpected_correct_option", "Only MCQ solutions may identify a correct option.", question_id))
        if private_inventory is not None:
            decision = private_inventory.compare(question.prompt)
            if not decision.accepted:
                issues.append(_issue("historical_similarity_rejected", "A generated question failed the private similarity policy.", question_id))
    return _result(issues)


def validate_generated_question_bundle(
    specification: BlueprintQuestionSpecification,
    question: GeneratedQuestion,
    solution: WorkedSolution,
    *,
    allowed_evidence: Mapping[str, CitationMetadata],
    required_output: str | None = None,
) -> ValidationResult:
    """Apply canonical question-level rules before whole-exam assembly."""

    issues: list[ValidationIssue] = []
    question_id = specification.question_id
    if question.question_id != question_id or solution.question_id != question_id:
        issues.append(
            _issue(
                "question_blueprint_mismatch",
                "Generated question identifiers must match the blueprint.",
                "question_id",
            )
        )
    if (
        question.question_type != specification.question_type
        or question.difficulty != specification.difficulty
        or question.marks != specification.marks
    ):
        issues.append(
            _issue(
                "question_blueprint_mismatch",
                "Generated question metadata must match the blueprint.",
                question_id,
            )
        )
    if _LEAK_MARKERS.search(question.prompt) or any(
        _LEAK_MARKERS.search(option.text) for option in question.options
    ):
        issues.append(
            _issue(
                "student_answer_leak",
                "Student questions must not mark a correct answer.",
                question_id,
            )
        )
    unsafe_locations: list[str] = []
    if _unsafe_markup([question.prompt]):
        unsafe_locations.append("question_text")
    if _unsafe_markup([solution.final_answer]):
        unsafe_locations.append("correct_answer")
    unsafe_locations.extend(
        f"solution_steps[{index}]"
        for index, step in enumerate(solution.worked_steps)
        if _unsafe_markup([step])
    )
    for location in unsafe_locations:
        issues.append(
            _issue(
                "unsafe_math_markup",
                "Mathematical Markdown is malformed or escaped unsafely.",
                location,
            )
        )
    _validate_answer_consistency(
        question,
        solution,
        issues,
        required_output=required_output,
    )
    _validate_solution_quality(question, solution, issues)
    if question.question_type in {
        QuestionType.CALCULATION,
        QuestionType.VISUAL_INTERPRETATION,
    } and not question.provided_formulas_data:
        issues.append(
            _issue(
                "missing_required_data",
                "Calculation and visual questions require stated data.",
                question_id,
            )
        )
    if specification.requires_derivation_steps and len(solution.worked_steps) < 2:
        issues.append(
            _issue(
                "insufficient_worked_steps",
                "A derivation question requires explicit worked steps.",
                question_id,
            )
        )
    _validate_citations(question.citations, allowed_evidence, question_id, issues)
    _validate_citations(solution.citations, allowed_evidence, question_id, issues)
    question_sources = {item.source_id for item in question.citations}
    solution_sources = {item.source_id for item in solution.citations}
    if not set(specification.source_ids).issubset(question_sources & solution_sources):
        issues.append(
            _issue(
                "solution_support_mismatch",
                "Question and solution must share blueprint lecture support.",
                question_id,
            )
        )
    option_ids = {item.option_id for item in question.options}
    if question.question_type is QuestionType.MCQ:
        if solution.correct_option_id not in option_ids:
            issues.append(
                _issue(
                    "mcq_correct_option_invalid",
                    "MCQ answer key must identify one supplied option.",
                    question_id,
                )
            )
        if specification.mcq_option_count != len(question.options):
            issues.append(
                _issue(
                    "mcq_option_count_mismatch",
                    "MCQ option count differs from its blueprint.",
                    question_id,
                )
            )
    elif solution.correct_option_id is not None:
        issues.append(
            _issue(
                "unexpected_correct_option",
                "Only MCQ solutions may identify a correct option.",
                question_id,
            )
        )
    return _result(issues)


def validate_student_answer_separation(
    student: StudentExam,
    answer_key: AnswerKey,
) -> ValidationResult:
    issues: list[ValidationIssue] = []
    if _LEAK_MARKERS.search("\n".join(question.prompt for question in student.questions)):
        issues.append(_issue("student_answer_leak", "Student exam contains a correct-choice marker.", "questions"))
    if {item.question_id for item in answer_key.solutions} != {item.question_id for item in student.questions}:
        issues.append(_issue("answer_key_question_mismatch", "Answer key does not match the student exam.", "solutions"))
    return _result(issues)


def validate_artifact_metadata(
    metadata: ExamArtifactMetadata,
) -> ValidationResult:
    issues: list[ValidationIssue] = []
    try:
        parsed = UUID(metadata.exam_id)
        valid_exam_id = parsed.version == 4 and str(parsed) == metadata.exam_id
    except (ValueError, TypeError, AttributeError):
        valid_exam_id = False
    if not valid_exam_id:
        issues.append(
            _issue(
                "unsafe_exam_id",
                "Exam identifier must be a canonical public UUIDv4 value.",
                "exam_id",
            )
        )
    if not _SAFE_THREAD_ID.fullmatch(metadata.thread_id):
        issues.append(
            _issue(
                "unsafe_thread_id",
                "Exam ownership requires a valid thread identifier.",
                "thread_id",
            )
        )
    for field, filename in (
        ("student_filename", metadata.student_filename),
        ("answer_key_filename", metadata.answer_key_filename),
    ):
        if not _SAFE_PDF_FILENAME.fullmatch(filename):
            issues.append(
                _issue(
                    "unsafe_artifact_filename",
                    "Exam artifact filename is not safe.",
                    field,
                )
            )
    if metadata.student_filename == metadata.answer_key_filename:
        issues.append(
            _issue(
                "artifact_separation_failed",
                "Student and answer-key artifacts require distinct filenames.",
                "answer_key_filename",
            )
        )
    return _result(issues)


def _validate_citations(
    citations: list[CitationMetadata],
    allowed: Mapping[str, CitationMetadata],
    field: str,
    issues: list[ValidationIssue],
) -> None:
    for citation in citations:
        authority = allowed.get(citation.source_id)
        if authority is None:
            issues.append(_issue("unknown_lecture_citation", "Citation is not in the supplied lecture evidence set.", field))
        elif citation != authority:
            issues.append(_issue("citation_metadata_mismatch", "Citation metadata differs from supplied lecture evidence.", field))


def _unsafe_markup(values: list[str]) -> bool:
    for value in values:
        if _UNSAFE_MATH.search(value) or value.count("$") % 2:
            return True
    return False


def _validate_answer_consistency(
    question: GeneratedQuestion,
    solution: WorkedSolution,
    issues: list[ValidationIssue],
    *,
    required_output: str | None = None,
) -> None:
    question_id = question.question_id
    combined_steps = "\n".join(solution.worked_steps)
    if _SELF_CORRECTION.search(combined_steps):
        issues.append(
            _issue(
                "unresolved_solution_self_correction",
                "Worked solutions cannot contain self-correction or competing conclusions.",
                question_id,
            )
        )
    if question.question_type is QuestionType.MCQ:
        option_by_id = {item.option_id: item.text for item in question.options}
        selected = option_by_id.get(solution.correct_option_id or "")
        if selected is None:
            return
        if not _answers_equivalent(solution.final_answer, selected):
            issues.append(
                _issue(
                    "mcq_answer_text_mismatch",
                    "The MCQ final answer does not match the declared option.",
                    question_id,
                )
            )
        if not (
            _answers_equivalent(
                combined_steps,
                selected,
            )
            or re.search(
                rf"\b(?:option|choice)\s*{re.escape(solution.correct_option_id or '')}\b",
                combined_steps,
                re.IGNORECASE,
            )
        ):
            issues.append(
                _issue(
                    "mcq_solution_conclusion_mismatch",
                    "The MCQ solution conclusion does not match the declared option.",
                    question_id,
                )
            )
        _validate_numeric_mcq_uniqueness(question, solution, issues)
    elif (
        question.question_type in {QuestionType.CALCULATION, QuestionType.DERIVATION}
        or _math_expressions(solution.final_answer)
    ) and _answer_solution_agreement(
        solution.final_answer,
        combined_steps,
        allow_prose_equivalence=question.question_type is QuestionType.CONCEPTUAL,
    ) == "contradicted":
        issues.append(
            _issue(
                "final_answer_solution_contradiction",
                "The final answer contradicts an explicit result in the worked solution.",
                question_id,
            )
        )


def _answer_supported_by_worked_solution(
    answer: str,
    worked_solution: str,
    *,
    allow_prose_equivalence: bool = False,
) -> bool:
    """Return whether deterministic comparison proves agreement.

    Canonical validation distinguishes contradictions from undecidable semantic
    comparisons. This Boolean wrapper remains for callers that need proof only.
    """

    return _answer_solution_agreement(
        answer,
        worked_solution,
        allow_prose_equivalence=allow_prose_equivalence,
    ) == "supported"


def _answer_solution_agreement(
    answer: str,
    worked_solution: str,
    *,
    allow_prose_equivalence: bool = False,
) -> Literal["supported", "contradicted", "uncertain"]:
    """Compare an answer with the complete solution without topic rules.

    Explicitly incompatible assignments, quantities, or numeric conclusions are
    contradictions. Proven textual/symbolic equivalence is support. Everything
    else is deferred to provider-independent academic review. Numeric comparison
    uses a documented relative tolerance of ``1e-6``.
    """

    if _answers_equivalent(answer, worked_solution):
        return "supported"
    answer_units = _quantity_signatures(answer)
    solution_units = _quantity_signatures(worked_solution)
    if answer_units and solution_units and not _quantities_compatible(
        answer_units, solution_units
    ):
        return "contradicted"
    if answer_units and solution_units and _quantities_compatible(
        answer_units, solution_units
    ):
        prose_outside_math = re.sub(
            r"\$\$.+?\$\$|(?<!\$)\$.+?\$(?!\$)",
            " ",
            answer,
            flags=re.DOTALL,
        )
        if not re.search(r"[A-Za-z]", prose_outside_math):
            return "supported"
    if not (answer_units and solution_units) and _has_conflicting_assignments(
        answer, worked_solution
    ):
        return "contradicted"
    answer_numbers = _numeric_signatures(answer)
    solution_numbers = _numeric_signatures(worked_solution)
    if (
        not allow_prose_equivalence
        and not (answer_units and solution_units)
        and answer_numbers
        and solution_numbers
        and not _numbers_covered(answer_numbers, solution_numbers)
    ):
        return "contradicted"
    answer_math = _math_expressions(answer)
    solution_math = _math_expressions(worked_solution)
    for expected in answer_math:
        if allow_prose_equivalence:
            continue
        if not any(
            _math_equivalent(expected, observed)
            or _normalized_math(expected) in _normalized_math(observed)
            or _normalized_math(observed) in _normalized_math(expected)
            or _equation_chain_supported(expected, observed)
            for observed in solution_math
        ):
            expected_tokens = set(_semantic_tokens(expected))
            solution_tokens = set(_semantic_tokens(worked_solution))
            overlap = len(expected_tokens & solution_tokens) / max(1, len(expected_tokens))
            if overlap < 0.8 or not _operator_signature(expected).issubset(
                _operator_signature(worked_solution)
            ):
                return "uncertain"
    fragments = _answer_fragments(answer)
    if not fragments:
        return "uncertain"
    solution_tokens = set(_semantic_tokens(worked_solution))
    covered = 0
    for fragment in fragments:
        tokens = set(_semantic_tokens(fragment))
        if not tokens:
            continue
        overlap = len(tokens & solution_tokens) / len(tokens)
        if overlap >= 0.55:
            covered += 1
    return "supported" if covered == len(fragments) else "uncertain"


def _numbers_covered(expected: set[Fraction], observed: set[Fraction]) -> bool:
    return all(
        any(
            abs(float(left - right))
            <= _NUMERIC_RELATIVE_TOLERANCE
            * max(1.0, abs(float(left)), abs(float(right)))
            for right in observed
        )
        for left in expected
    )


def _quantities_compatible(
    expected: set[tuple[Fraction, str]],
    observed: set[tuple[Fraction, str]],
) -> bool:
    return all(
        any(
            left_unit == right_unit
            and _numbers_covered({left_value}, {right_value})
            for right_value, right_unit in observed
        )
        for left_value, left_unit in expected
    )


def _answer_fragments(value: str) -> list[str]:
    return [
        item.strip()
        for item in re.split(r"\s*(?:;|(?<!\\),(?=\s*[A-Za-z\\])|\band\b|\bwhereas\b)\s*", value)
        if item.strip()
    ]


_SEMANTIC_STOPWORDS = {
    "a", "an", "and", "as", "be", "by", "for", "from", "has", "having",
    "in", "is", "it", "of", "on", "or", "that", "the", "their", "this",
    "to", "with", "where", "whereas",
}


def _semantic_tokens(value: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", value.casefold())
        if token not in _SEMANTIC_STOPWORDS
    ]


def _numeric_signatures(value: str) -> set[Fraction]:
    signatures: set[Fraction] = set()
    for raw in re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?", value):
        try:
            if "/" in raw:
                numerator, denominator = raw.replace(" ", "").split("/", 1)
                signatures.add(Fraction(numerator) / Fraction(denominator))
            else:
                signatures.add(Fraction(raw))
        except (ValueError, ZeroDivisionError):
            continue
    return signatures


def _quantity_signatures(value: str) -> set[tuple[Fraction, str]]:
    result: set[tuple[Fraction, str]] = set()
    pattern = re.compile(
        r"(?<![A-Za-z])([-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)\s*"
        r"(?:\\text\{\s*)?(Hz|kHz|MHz|s|ms|V|mV|A|mA|W|J|rad/s)(?:\s*\})?\b",
        re.IGNORECASE,
    )
    for number, unit in pattern.findall(value):
        values = _numeric_signatures(number)
        if values:
            normalized_unit = unit.casefold()
            scale = {
                "khz": Fraction(1_000),
                "mhz": Fraction(1_000_000),
                "ms": Fraction(1, 1_000),
                "mv": Fraction(1, 1_000),
                "ma": Fraction(1, 1_000),
            }.get(normalized_unit, Fraction(1))
            base_unit = {
                "khz": "hz",
                "mhz": "hz",
                "ms": "s",
                "mv": "v",
                "ma": "a",
            }.get(normalized_unit, normalized_unit)
            result.add((next(iter(values)) * scale, base_unit))
    return result


def _normalized_math(value: str) -> str:
    value = value.casefold().replace("\\left", "").replace("\\right", "")
    value = value.replace("\\cdot", "").replace("\\,", "")
    # Presentation wrappers do not change an equation's academic meaning.
    value = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\text\{([^{}]*)\}", r"\1", value)
    return re.sub(r"\s+", "", value).strip("$.")


def _equation_chain_supported(expected: str, observed: str) -> bool:
    expected_terms = [
        _normalized_math(item) for item in expected.split("=") if item.strip()
    ]
    observed_terms = [
        _normalized_math(item) for item in observed.split("=") if item.strip()
    ]
    if len(expected_terms) < 2 or len(observed_terms) < 2:
        return False
    return expected_terms[0] == observed_terms[0] and expected_terms[-1] == observed_terms[-1]


def _operator_signature(value: str) -> set[str]:
    normalized = _normalized_math(value)
    return set(re.findall(r"(?:>=|<=|>|<|=|\+|-|\*|/|\\frac|\\cdot)", normalized))


def _has_conflicting_assignments(answer: str, worked_solution: str) -> bool:
    def assignments(value: str) -> dict[str, set[Fraction]]:
        found: dict[str, set[Fraction]] = {}
        for name, raw in re.findall(
            r"([A-Za-z][A-Za-z0-9_]*(?:\[[^\]]+\]|\([^)]*\))?)\s*=\s*"
            r"([-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)",
            value,
        ):
            numbers = _numeric_signatures(raw)
            if numbers:
                found.setdefault(_normalized_math(name), set()).update(numbers)
        return found

    answer_values = assignments(answer)
    solution_values = assignments(worked_solution)
    if any(
        name in solution_values
        and not _numbers_covered(values, solution_values[name])
        for name, values in answer_values.items()
    ):
        return True

    def symbolic_assignments(value: str) -> dict[str, set[str]]:
        found: dict[str, set[str]] = {}
        for expression in _math_expressions(value):
            terms = [
                item.strip()
                for item in expression.split("=")
                if item.strip()
            ]
            if len(terms) >= 2:
                found.setdefault(_normalized_math(terms[0]), set()).add(terms[-1])
        return found

    answer_symbols = symbolic_assignments(answer)
    solution_symbols = symbolic_assignments(worked_solution)
    return any(
        name in solution_symbols
        and not any(
            _normalized_math(left) == _normalized_math(right)
            or _math_equivalent(left, right)
            for left in values
            for right in solution_symbols[name]
        )
        for name, values in answer_symbols.items()
    )


def _validate_numeric_mcq_uniqueness(
    question: GeneratedQuestion,
    solution: WorkedSolution,
    issues: list[ValidationIssue],
) -> None:
    """Reject a numeric threshold MCQ when more than one option satisfies it."""

    if re.search(r"\b(?:minimum|maximum|closest|exact)\b", question.prompt, re.I):
        return
    relation = re.search(r"(?:\\geq|>=|â‰¥|\\leq|<=|â‰¤)", question.prompt)
    selected_number = next(iter(_numeric_signatures(solution.final_answer)), None)
    if relation is None or selected_number is None:
        return
    option_values: list[Fraction] = []
    for option in question.options:
        values = _numeric_signatures(option.text)
        if len(values) != 1:
            return
        option_values.append(next(iter(values)))
    if relation.group(0) in {"\\geq", ">=", "â‰¥"}:
        valid = [value for value in option_values if value >= selected_number]
    else:
        valid = [value for value in option_values if value <= selected_number]
    if len(valid) > 1:
        issues.append(
            _issue(
                "ambiguous_mcq_options",
                "More than one numeric option satisfies the stated threshold.",
                question.question_id,
            )
        )


def _validate_solution_quality(
    question: GeneratedQuestion,
    solution: WorkedSolution,
    issues: list[ValidationIssue],
) -> None:
    """Validate deterministic mark totals and reject artificial repeated steps."""

    allocations: list[int] = []
    for item in solution.mark_allocation:
        match = re.search(r":\s*(\d+)\s*(?:mark(?:s|\(s\))?)?\s*$", item, re.I)
        if match is None:
            issues.append(
                _issue(
                    "invalid_mark_allocation",
                    "Every mark-allocation item must end with an explicit mark value.",
                    question.question_id,
                )
            )
            return
        allocations.append(int(match.group(1)))
    if not allocations or any(mark < 1 for mark in allocations):
        issues.append(
            _issue(
                "invalid_mark_allocation",
                "Every mark-allocation item must award at least one mark.",
                question.question_id,
            )
        )
    elif sum(allocations) != question.marks:
        issues.append(
            _issue(
                "mark_allocation_sum_mismatch",
                "Worked-solution allocations must total the immutable question marks.",
                question.question_id,
            )
        )
    normalized_steps = [_normalized_answer(item) for item in solution.worked_steps]
    for index, step in enumerate(normalized_steps):
        for prior in normalized_steps[:index]:
            if step and prior and (step == prior or min(len(step), len(prior)) >= 12 and (step in prior or prior in step)):
                issues.append(
                    _issue(
                        "duplicate_worked_step",
                        "Worked-solution steps must represent distinct academic work.",
                        question.question_id,
                    )
                )
                return


def _answers_equivalent(left: str, right: str) -> bool:
    left_normalized = _normalized_answer(left)
    right_normalized = _normalized_answer(right)
    if not left_normalized or not right_normalized:
        return False
    if left_normalized == right_normalized:
        return True
    if left_normalized in right_normalized or right_normalized in left_normalized:
        return min(len(left_normalized), len(right_normalized)) >= 4
    left_math = _math_expressions(left)
    right_math = _math_expressions(right)
    if not left_math or not right_math:
        return False
    return all(
        any(_math_equivalent(expected, observed) for observed in right_math)
        for expected in left_math
    )


def _math_equivalent(left: str, right: str) -> bool:
    try:
        left_expr = parse_latex(left)
        right_expr = parse_latex(right)
        if isinstance(left_expr, Equality) and isinstance(right_expr, Equality):
            left_difference = simplify(left_expr.lhs - left_expr.rhs)
            right_difference = simplify(right_expr.lhs - right_expr.rhs)
            return bool(
                simplify(left_difference - right_difference) == 0
                or simplify(left_difference + right_difference) == 0
            )
        return bool(simplify(left_expr - right_expr) == 0)
    except Exception:
        return False


def _normalized_answer(value: str) -> str:
    value = re.sub(
        r"\b(?:option|choice)\s+[A-D]\b\s*[:=-]?",
        " ",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"\b(?:final answer|therefore|thus|hence)\b\s*[:=-]?", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"\$+", "", value)
    return " ".join(re.findall(r"[a-z0-9\\^{}+\-*/=|]+", value.casefold()))


def _math_expressions(value: str) -> list[str]:
    return [
        (match.group(1) or match.group(2) or "").strip()
        for match in re.finditer(r"\$\$(.+?)\$\$|(?<!\$)\$(.+?)\$(?!\$)", value, re.DOTALL)
    ]
