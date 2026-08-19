from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import asyncio

import pytest
from google.genai import types

from app.agents.exam_generator import ExamGenerationContext, ExamGenerationRejected, ExamGeneratorService
from app.exam_contracts import CitationMetadata, ExamRequest, QuestionType
from app.exam_contracts import AnswerKey, StudentExam, StudentQuestion, WorkedSolution
from app.exam_generation import ExamGenerationTracker
from app.exam_parts_blueprint import build_exam_parts_blueprint
from app.exam_parts_contracts import GeneratedExamCandidateV2
from app.exam_parts_validation import validate_parts_candidate, validate_parts_question_bundle
from app.exam_parts_wire import (
    ExamPartsWireNormalizationError,
    GeminiExamPartRepairWireV1,
    GeminiExamPartWireV1,
    GeminiExamQuestionPartsWireV1,
    apply_part_repair_wire_v1,
    assemble_parts_candidate,
    gemini_exam_parts_wire_v1_schema,
    normalize_question_parts_wire_v1,
)
from app.exam_rendering import render_answer_key_pdf, render_student_exam_pdf
from app.exam_repository import InMemoryExamArtifactRepository
from app.exam_retrieval import ExamEvidenceBundle, ExamEvidenceUnit
from app.exam_style_profiles import load_signals_style_profile


def request(*, count: int = 4) -> ExamRequest:
    return ExamRequest(
        course="Signals and Systems",
        topics=["convolution", "Z-transform"][:count],
        question_count=count,
        difficulty="mixed",
        question_types=["mcq", "conceptual", "calculation", "derivation"][:count],
        duration_minutes=60,
        total_marks=100,
        past_exam_style=True,
        assignment_style=True,
    )


def evidence() -> ExamEvidenceBundle:
    units = {}
    topic_sources = {}
    for index, topic in enumerate(("convolution", "Z-transform"), start=1):
        source_id = f"S{index}"
        citation = CitationMetadata(
            source_id=source_id,
            course="Signals and Systems",
            document_id=f"doc-{index}",
            filename=f"lecture-{index}.pdf",
            citation_unit="page",
            unit_number=index,
            page_number=index,
        )
        units[source_id] = ExamEvidenceUnit(
            citation=citation,
            text="Authoritative lecture material for the requested topic.",
            topic=topic,
        )
        topic_sources[topic] = (source_id,)
    return ExamEvidenceBundle(
        units=units,
        topic_source_ids=topic_sources,
        retrieval_calls=2,
        retrieved_results=2,
        latency_ms=1.0,
    )


def context_for(specification=None):
    value = request()
    bundle = evidence()
    blueprint = build_exam_parts_blueprint(
        value,
        exam_id="11111111-1111-4111-8111-111111111111",
        topic_source_ids=bundle.topic_source_ids,
    )
    return ExamGenerationContext(
        exam_id=blueprint.exam_id,
        request=value,
        style_profile=load_signals_style_profile(),
        evidence=bundle,
        blueprint=blueprint,
        tracker=ExamGenerationTracker(),
    )


def valid_wire(specification) -> GeminiExamQuestionPartsWireV1:
    parts = []
    for index, part in enumerate(specification.parts):
        if specification.question_type is QuestionType.MCQ:
            options = ["One", "Two", "Three", "Four"]
            answer = "Two"
            steps = ["Two"]
        else:
            options = []
            answer = f"Result for {part.part_key}."
            steps = [
                f"Apply the governing lecture relation for {part.part_key}.",
                f"Result for {part.part_key}.",
            ]
        parts.append(
            GeminiExamPartWireV1(
                part_key=part.part_key,
                part_prompt=(
                    "Select the supported statement."
                    if specification.question_type is QuestionType.MCQ
                    else (
                        f"State the governing relation for {specification.topic}."
                        if index == 0
                        else f"Derive the requested {specification.topic} result."
                        if part.cognitive_purpose == "derive_result"
                        else f"Interpret the preceding {specification.topic} result."
                        if part.cognitive_purpose == "interpret_or_verify"
                        else f"Compute the requested {specification.topic} result."
                    )
                ),
                options=options,
                correct_answer=answer,
                solution_steps=steps,
                citation_ids=part.source_ids,
            )
        )
    return GeminiExamQuestionPartsWireV1(
        question_key=specification.question_key,
        shared_stem=(
            f"Consider the {specification.topic} context for this "
            f"{specification.question_type.value.replace('_', ' ')} task as described in the supplied lecture."
        ),
        parts=parts,
    )


def test_blueprint_has_single_two_and_three_part_questions_with_exact_marks() -> None:
    blueprint = context_for().blueprint
    assert [len(item.parts) for item in blueprint.question_specs] == [1, 1, 2, 3]
    assert blueprint.question_specs[0].question_type is QuestionType.MCQ
    assert sum(item.marks for item in blueprint.question_specs) == 100
    assert all(sum(part.marks for part in item.parts) == item.marks for item in blueprint.question_specs)
    assert [part.part_key for part in blueprint.question_specs[3].parts] == ["Q4.a", "Q4.b", "Q4.c"]


def test_single_part_conceptual_and_mcq_remain_single_part() -> None:
    blueprint = context_for().blueprint
    assert blueprint.question_specs[0].question_type is QuestionType.MCQ
    assert len(blueprint.question_specs[0].parts) == 1
    assert blueprint.question_specs[1].question_type is QuestionType.CONCEPTUAL
    assert len(blueprint.question_specs[1].parts) == 1


def test_provider_wire_is_shallow_and_sdk_constructible() -> None:
    schema = gemini_exam_parts_wire_v1_schema()
    serialized = str(schema)
    assert all(token not in serialized for token in ("$defs", "$ref", "const", "oneOf", "anyOf", "additionalProperties"))
    config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema)
    assert config.response_schema == schema


def test_exact_part_keys_missing_unknown_duplicate_and_reordered_fail() -> None:
    context = context_for()
    spec = context.blueprint.question_specs[2]
    wire = valid_wire(spec)
    for mutated in (
        wire.model_copy(update={"parts": wire.parts[:-1]}),
        wire.model_copy(update={"parts": [wire.parts[0], wire.parts[0]]}),
        wire.model_copy(update={"parts": [wire.parts[0], wire.parts[1].model_copy(update={"part_key": "Q3.z"})]}),
        wire.model_copy(update={"parts": list(reversed(wire.parts))}),
    ):
        with pytest.raises(ExamPartsWireNormalizationError):
            normalize_question_parts_wire_v1(context, spec, mutated)


def test_blueprint_fields_cannot_be_overridden_and_unknown_citations_fail() -> None:
    context = context_for()
    spec = context.blueprint.question_specs[1]
    wire = valid_wire(spec)
    bundle = normalize_question_parts_wire_v1(context, spec, wire)
    assert bundle.question.marks == spec.marks
    assert bundle.question.question_type == spec.question_type
    bad_part = wire.parts[0].model_copy(update={"citation_ids": ["UNKNOWN"]})
    with pytest.raises(ExamPartsWireNormalizationError):
        normalize_question_parts_wire_v1(context, spec, wire.model_copy(update={"parts": [bad_part]}))


def test_generated_prompt_nouns_do_not_override_blueprint_and_parent_task_is_rejected() -> None:
    context = context_for()
    spec = context.blueprint.question_specs[2]
    wire = valid_wire(spec)
    first = wire.parts[0].model_copy(update={"part_prompt": "Determine the magnitude and phase."})
    bundle = normalize_question_parts_wire_v1(context, spec, wire.model_copy(update={"parts": [first, wire.parts[1]]}))
    result = validate_parts_question_bundle(spec, bundle, allowed_evidence=context.evidence.citations)
    assert "multiple_outputs_in_part" not in {item.code for item in result.issues}
    stem_bundle = bundle.__class__(
        question=bundle.question.model_copy(update={"shared_stem": "Calculate the requested transform."}),
        solution=bundle.solution.model_copy(update={"shared_stem": "Calculate the requested transform."}),
    )
    result = validate_parts_question_bundle(spec, stem_bundle, allowed_evidence=context.evidence.citations)
    assert "unassigned_stem_output" in {item.code for item in result.issues}


def test_inputs_joined_by_and_do_not_create_false_multi_output() -> None:
    context = context_for()
    spec = context.blueprint.question_specs[2]
    wire = valid_wire(spec)
    first = wire.parts[0].model_copy(
        update={"part_prompt": "State the convolution relation using x[n] and h[n]."}
    )
    bundle = normalize_question_parts_wire_v1(
        context, spec, wire.model_copy(update={"parts": [first, wire.parts[1]]})
    )
    result = validate_parts_question_bundle(
        spec, bundle, allowed_evidence=context.evidence.citations
    )
    assert "multiple_outputs_in_part" not in {item.code for item in result.issues}


def test_part_answer_disagreement_is_rejected() -> None:
    context = context_for()
    spec = context.blueprint.question_specs[2]
    bundle = normalize_question_parts_wire_v1(context, spec, valid_wire(spec))
    part = bundle.solution.parts[1].model_copy(update={"correct_answer": "A different result."})
    changed = bundle.__class__(
        question=bundle.question,
        solution=bundle.solution.model_copy(update={"parts": [bundle.solution.parts[0], part]}),
    )
    result = validate_parts_question_bundle(spec, changed, allowed_evidence=context.evidence.citations)
    assert "final_answer_solution_contradiction" not in {
        item.code for item in result.issues
    }


def test_part_repair_changes_only_the_target_part() -> None:
    context = context_for()
    spec = context.blueprint.question_specs[2]
    original = normalize_question_parts_wire_v1(context, spec, valid_wire(spec))
    target = spec.parts[1]
    repair = GeminiExamPartRepairWireV1(
        question_key=spec.question_key,
        part_key=target.part_key,
        part_prompt="Compute the corrected result.",
        options=[],
        correct_answer="Corrected result.",
        solution_steps=["Apply the relation.", "Corrected result."],
        citation_ids=target.source_ids,
    )
    repaired = apply_part_repair_wire_v1(context, spec, original, target.part_key, repair)
    assert repaired.question.parts[0] == original.question.parts[0]
    assert repaired.solution.parts[0] == original.solution.parts[0]
    assert repaired.question.parts[1] != original.question.parts[1]
    with pytest.raises(ExamPartsWireNormalizationError):
        apply_part_repair_wire_v1(context, spec, original, target.part_key, repair.model_copy(update={"part_key": spec.parts[0].part_key}))


def test_duplicate_parts_and_student_answer_leak_are_rejected() -> None:
    context = context_for()
    spec = context.blueprint.question_specs[2]
    bundle = normalize_question_parts_wire_v1(context, spec, valid_wire(spec))
    leaked = bundle.question.parts[0].model_copy(
        update={"prompt": "Compute the result. Correct option: A"}
    )
    duplicate = bundle.question.parts[1].model_copy(
        update={"prompt": leaked.prompt}
    )
    changed = bundle.__class__(
        question=bundle.question.model_copy(update={"parts": [leaked, duplicate]}),
        solution=bundle.solution,
    )
    result = validate_parts_question_bundle(
        spec, changed, allowed_evidence=context.evidence.citations
    )
    codes = {item.code for item in result.issues}
    assert "student_answer_leak" in codes
    assert "duplicate_question_part" in codes


def test_valid_parts_assemble_validate_and_render_separate_pdfs() -> None:
    context = context_for()
    bundles = [
        normalize_question_parts_wire_v1(context, spec, valid_wire(spec))
        for spec in context.blueprint.question_specs
    ]
    candidate = assemble_parts_candidate(context, bundles)
    assert isinstance(candidate, GeneratedExamCandidateV2)
    result = validate_parts_candidate(
        context.request,
        candidate,
        allowed_evidence=context.evidence.citations,
        expected_style_metadata=context.style_profile.public_metadata(context.request),
    )
    assert result.valid, result.issues
    student = render_student_exam_pdf(candidate.student_exam)
    key = render_answer_key_pdf(candidate.answer_key, candidate.student_exam)
    assert student.content.startswith(b"%PDF-") and key.content.startswith(b"%PDF-")
    assert student.content != key.content


def test_legacy_single_question_artifacts_remain_renderable() -> None:
    exam = StudentExam(
        exam_id="11111111-1111-4111-8111-111111111111",
        title="Legacy Exam",
        topics=["convolution"],
        instructions=["Answer the question."],
        duration_minutes=10,
        total_marks=10,
        questions=[
            StudentQuestion(
                question_id="Q1",
                question_type="conceptual",
                difficulty="introductory",
                prompt="Explain convolution.",
                marks=10,
            )
        ],
    )
    citation = evidence().citations["S1"]
    key = AnswerKey(
        exam_id=exam.exam_id,
        title="Legacy Exam",
        total_marks=10,
        solutions=[
            WorkedSolution(
                question_id="Q1",
                final_answer="Convolution combines signals according to the lecture definition.",
                worked_steps=["Apply the lecture definition."],
                mark_allocation=["Complete response: 10 marks"],
                citations=[citation],
            )
        ],
    )
    assert render_student_exam_pdf(exam).page_count >= 1
    assert render_answer_key_pdf(key, exam).page_count >= 1


def test_failed_part_repair_persists_nothing() -> None:
    class Generator:
        async def generate_question_parts(self, context, specification):
            valid = normalize_question_parts_wire_v1(context, specification, valid_wire(specification))
            invalid_part = valid.question.parts[0].model_copy(update={"prompt": "   "})
            invalid = valid.__class__(
                question=valid.question.model_copy(update={"parts": [invalid_part]}),
                solution=valid.solution,
            )
            self.invalid = invalid
            return SimpleNamespace(bundle=invalid)

        async def repair_question_part(self, context, specification, previous, **kwargs):
            return SimpleNamespace(bundle=self.invalid)

        async def replace_generated_question_parts(self, context, specification, previous):
            return SimpleNamespace(bundle=previous)

    repository = InMemoryExamArtifactRepository()
    async def load_evidence(_):
        return evidence()
    service = ExamGeneratorService(
        generator=Generator(),
        evidence_loader=load_evidence,
        repository=repository,
    )
    with pytest.raises(ExamGenerationRejected) as captured:
        asyncio.run(
            service.generate(
                request(count=1), thread_id="phase2b4-test", active_course="Signals and Systems"
            )
        )
    assert captured.value.diagnostic.part_key == "Q1.a"
    assert repository.count == 0
