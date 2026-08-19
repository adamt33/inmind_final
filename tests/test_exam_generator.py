"""Deterministic tests for the Phase 2B.1 Signals Exam Generator foundation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agents.exam_generator import (
    ExamGenerationContext,
    ExamGenerationRejected,
    ExamGeneratorService,
)
from app.chat_api import create_chat_app
from app.core.config import Settings
from app.exam_capabilities import (
    CONTRACT_SHA256,
    load_exam_generator_contract,
    public_exam_capabilities,
)
from app.exam_contracts import (
    AnswerKey,
    BlueprintQuestionSpecification,
    CitationMetadata,
    Difficulty,
    ExamBlueprint,
    ExamRequest,
    GeneratedExamCandidate,
    GeneratedQuestion,
    MCQOption,
    QuestionType,
    StudentExam,
    StudentQuestion,
    WorkedSolution,
)
from app.exam_repository import (
    ExamArtifactNotFound,
    ExamPdfUnavailable,
    InMemoryExamArtifactRepository,
)
from app.exam_generation import ExamGenerationAttempt
from app.exam_retrieval import ExamEvidenceBundle, ExamEvidenceUnit
from app.exam_similarity import (
    CALIBRATION_PATH,
    PrivateQuestionInventory,
    RULE_VERSION,
    compare_within_exam,
)
from app.exam_style_profiles import load_signals_style_profile
from app.exam_validation import (
    validate_artifact_metadata,
    validate_blueprint,
    validate_exam_request,
    validate_generated_candidate,
)
from app.mongodb_persistence import InMemoryChatThreadRepository


def citation() -> CitationMetadata:
    return CitationMetadata(
        source_id="S1",
        course="Signals and Systems",
        document_id="signals-lecture-1",
        filename="Signals_Lecture_01.pdf",
        citation_unit="page",
        unit_number=4,
        page_number=4,
    )


def request_model(**updates: Any) -> ExamRequest:
    values: dict[str, Any] = {
        "course": "Signals and Systems",
        "topics": ["convolution"],
        "question_count": 2,
        "difficulty": "mixed",
        "question_types": ["conceptual", "mcq"],
        "duration_minutes": 60,
        "total_marks": 20,
        "past_exam_style": True,
        "assignment_style": True,
    }
    values.update(updates)
    return ExamRequest.model_validate(values)


def candidate(exam_id: str, *, duplicate: bool = False) -> GeneratedExamCandidate:
    cite = citation()
    prompts = [
        "Explain the role of convolution in an LTI system.",
        "Which statement best describes convolution?",
    ]
    if duplicate:
        prompts[1] = prompts[0]
    blueprint = ExamBlueprint(
        exam_id=exam_id,
        course="Signals and Systems",
        topics=["convolution"],
        duration_minutes=60,
        total_marks=20,
        question_specs=[
            BlueprintQuestionSpecification(
                question_id="Q1",
                question_type="conceptual",
                difficulty="introductory",
                topic="convolution",
                marks=10,
                source_ids=["S1"],
            ),
            BlueprintQuestionSpecification(
                question_id="Q2",
                question_type="mcq",
                difficulty="advanced",
                topic="convolution",
                marks=10,
                source_ids=["S1"],
                mcq_option_count=2,
            ),
        ],
    )
    generated_questions = [
        GeneratedQuestion(
            question_id="Q1",
            question_type="conceptual",
            difficulty="introductory",
            prompt=prompts[0],
            marks=10,
            citations=[cite],
        ),
        GeneratedQuestion(
            question_id="Q2",
            question_type="mcq",
            difficulty="advanced",
            prompt=prompts[1],
            marks=10,
            options=[
                MCQOption(option_id="A", text="It combines shifted signal values."),
                MCQOption(option_id="B", text="It only changes signal amplitude."),
            ],
            citations=[cite],
        ),
    ]
    student = StudentExam(
        exam_id=exam_id,
        title="Signals and Systems Practice Exam",
        course="Signals and Systems",
        topics=["convolution"],
        instructions=["Show all required working."],
        duration_minutes=60,
        total_marks=20,
        questions=[
            StudentQuestion.model_validate(
                item.model_dump(exclude={"citations"})
            )
            for item in generated_questions
        ],
    )
    key = AnswerKey(
        exam_id=exam_id,
        title=student.title,
        course="Signals and Systems",
        total_marks=20,
        solutions=[
            WorkedSolution(
                question_id="Q1",
                final_answer="Convolution computes the LTI output from input and impulse response.",
                worked_steps=["Use $y(t)=x(t)*h(t)$.", "Apply the lecture convention."],
                mark_allocation=["Definition: 4", "Explanation: 6"],
                citations=[cite],
            ),
            WorkedSolution(
                question_id="Q2",
                final_answer="Option A: It combines shifted signal values.",
                worked_steps=[
                    "Compare each option with the lecture definition; therefore, "
                    "option A: It combines shifted signal values."
                ],
                mark_allocation=["Correct selection: 10"],
                citations=[cite],
                correct_option_id="A",
            ),
        ],
    )
    return GeneratedExamCandidate(
        blueprint=blueprint,
        generated_questions=generated_questions,
        student_exam=student,
        answer_key=key,
        style_metadata=load_signals_style_profile().public_metadata(request_model()),
    )


@dataclass
class FakeGenerator:
    duplicate_first: bool = False
    generate_calls: int = 0
    replacements: list[str] = field(default_factory=list)

    async def generate(self, context: ExamGenerationContext) -> GeneratedExamCandidate:
        self.generate_calls += 1
        return ExamGenerationAttempt(
            candidate(context.exam_id, duplicate=self.duplicate_first)
        )

    async def repair(
        self,
        context: ExamGenerationContext,
        proposed: GeneratedExamCandidate | None,
        validation_codes: tuple[str, ...],
    ) -> ExamGenerationAttempt:
        return ExamGenerationAttempt(candidate(context.exam_id))

    async def replace_question(
        self,
        context: ExamGenerationContext,
        proposed: GeneratedExamCandidate,
        question_id: str,
    ) -> ExamGenerationAttempt:
        self.replacements.append(question_id)
        return ExamGenerationAttempt(candidate(context.exam_id))


async def evidence_loader(_: ExamRequest) -> ExamEvidenceBundle:
    return ExamEvidenceBundle(
        units={
            "S1": ExamEvidenceUnit(
                citation=citation(),
                text="Convolution determines an LTI system output.",
                topic="convolution",
            )
        },
        topic_source_ids={"convolution": ("S1",)},
        retrieval_calls=1,
        retrieved_results=1,
        latency_ms=1.0,
    )


class EmptyGraph:
    async def aget_state(self, config: dict[str, Any]) -> Any:
        return SimpleNamespace(values={}, next=())


def test_v2_contract_hash_scope_and_all_capabilities() -> None:
    contract = load_exam_generator_contract()
    assert CONTRACT_SHA256 == "90468b74abf01f9e656898007a7dfdc4a9098f0ab0ee4a1099c37a4bd922aace"
    assert contract["implementation_scope"]["production_v1_courses"] == [
        "Signals and Systems"
    ]
    assert len(contract["capability_matrix"]) == 11
    assert public_exam_capabilities(enabled=False)["generator_status"] == "disabled"


def test_feature_is_disabled_by_default_and_env_example_matches() -> None:
    assert Settings(_env_file=None).exam_generator_enabled is False
    assert "EXAM_GENERATOR_ENABLED=false" in Path(".env.example").read_text(
        encoding="utf-8"
    )


def test_request_is_strict_and_accepts_only_canonical_courses() -> None:
    deep = ExamRequest.model_validate(
        {
            **request_model().model_dump(mode="json"),
            "course": "Deep Learning",
            "past_exam_style": False,
            "assignment_style": False,
        }
    )
    assert deep.course == "Deep Learning"
    with pytest.raises(ValidationError):
        ExamRequest.model_validate(
            {**request_model().model_dump(mode="json"), "course": "Unknown"}
        )
    with pytest.raises(ValidationError):
        ExamRequest.model_validate(
            {**request_model().model_dump(mode="json"), "unexpected": True}
        )


@pytest.mark.parametrize(
    ("updates", "code"),
    [
        ({"question_count": 1, "question_types": ["mcq", "conceptual"]}, "question_type_balance_impossible"),
        ({"question_count": 3, "total_marks": 2}, "marks_distribution_impossible"),
        ({"question_count": 3, "duration_minutes": 2}, "duration_too_short"),
        ({"question_types": ["code_or_structured_response"]}, "unsupported_question_type"),
    ],
)
def test_impossible_requests_return_structured_codes(
    updates: dict[str, Any], code: str
) -> None:
    result = validate_exam_request(
        request_model(**updates), active_course="Signals and Systems"
    )
    assert not result.valid
    assert code in {item.code for item in result.issues}


def test_non_signals_active_thread_rejected_without_switching() -> None:
    result = validate_exam_request(request_model(), active_course="Deep Learning")
    assert not result.valid
    assert result.issues[0].code == "exam_course_mismatch"


def test_blueprint_exact_counts_types_marks_and_difficulty() -> None:
    proposed = candidate("exam-placeholder").blueprint
    result = validate_blueprint(request_model(), proposed)
    assert result.valid
    changed = proposed.model_copy(update={"total_marks": 21})
    invalid = validate_blueprint(request_model(), changed)
    assert {item.code for item in invalid.issues} >= {
        "marks_sum_mismatch",
        "requested_marks_mismatch",
    }


def test_citations_mcq_and_answer_separation_are_enforced() -> None:
    proposed = candidate("exam-placeholder")
    assert validate_generated_candidate(
        request_model(), proposed, allowed_evidence={"S1": citation()}
    ).valid
    bad_citation = citation().model_copy(update={"document_id": "other"})
    bad_question = proposed.generated_questions[0].model_copy(
        update={"citations": [bad_citation]}
    )
    invalid = validate_generated_candidate(
        request_model(),
        proposed.model_copy(
            update={
                "generated_questions": [
                    bad_question,
                    proposed.generated_questions[1],
                ]
            }
        ),
        allowed_evidence={"S1": citation()},
    )
    assert "citation_metadata_mismatch" in {item.code for item in invalid.issues}
    public_student_fields = set(StudentExam.model_json_schema()["properties"])
    assert not public_student_fields & {
        "answer",
        "worked_solution",
        "correct_option",
        "rubric",
    }
    student_question_fields = set(StudentQuestion.model_json_schema()["properties"])
    assert "citations" not in student_question_fields


def test_similarity_exact_near_copy_number_substitution_and_duplicates() -> None:
    inventory = PrivateQuestionInventory(
        [("Calculate the convolution of x(t)=2u(t) and h(t)=3u(t).", "past_exam")]
    )
    assert inventory.compare(
        "Calculate the convolution of x(t)=2u(t) and h(t)=3u(t)."
    ).category == "exact_match"
    assert not inventory.compare(
        "Calculate the convolution of x(t)=4u(t) and h(t)=7u(t)."
    ).accepted
    assert inventory.compare(
        "Explain why sampling frequency affects aliasing."
    ).accepted
    assert compare_within_exam(["Find the output signal.", "Find the output signal."])[
        1
    ].category == "within_exam_duplicate"


def test_similarity_does_not_reject_shared_mathematical_structure_alone() -> None:
    inventory = PrivateQuestionInventory(
        [("Derive $Y(z)=X(z)H(z)$ for the stated system.", "past_exam")]
    )
    decision = inventory.compare(
        "Using the supplied values, calculate $Y(z)=X(z)H(z)$ for this case."
    )
    assert decision.category == "none"
    assert decision.accepted is True
    assert set(decision.model_dump()) == {
        "category",
        "score",
        "safe_band",
        "accepted",
        "rule_version",
    }
    calibration = CALIBRATION_PATH.read_text(encoding="utf-8")
    assert RULE_VERSION == "signals-anticopy-calibration-v2"
    assert '"historical_text_included": false' in calibration


def test_style_profile_contains_aggregates_and_no_private_text() -> None:
    profile = load_signals_style_profile()
    assert profile.formal_problem_count_range == (8, 12)
    assert profile.assignment_exercise_count_range == (4, 23)
    value = repr(profile).casefold()
    assert "@" not in value
    assert "c:\\users" not in value
    assert profile.factual_authority == "Signals and Systems lecture evidence only"


def test_artifact_metadata_validator_returns_safe_failure_codes() -> None:
    proposed = candidate("exam-placeholder")
    from app.exam_contracts import ExamArtifactMetadata

    metadata = ExamArtifactMetadata(
        exam_id="not-a-uuid",
        thread_id="signals-thread",
        course="Signals and Systems",
        title=proposed.student_exam.title,
        question_count=2,
        total_marks=20,
        duration_minutes=60,
        student_filename="same.pdf",
        answer_key_filename="same.pdf",
    )
    result = validate_artifact_metadata(metadata)
    assert {item.code for item in result.issues} == {
        "unsafe_exam_id",
        "artifact_separation_failed",
    }


def test_service_replaces_one_duplicate_then_persists_atomically() -> None:
    repository = InMemoryExamArtifactRepository()
    generator = FakeGenerator(duplicate_first=True)
    service = ExamGeneratorService(
        generator=generator,
        evidence_loader=evidence_loader,
        repository=repository,
    )
    result = asyncio.run(
        service.generate(
            request_model(),
            thread_id="signals-thread",
            active_course="Signals and Systems",
        )
    )
    assert generator.generate_calls == 1
    assert generator.replacements == ["Q2"]
    assert repository.count == 1
    assert result.exam.thread_id == "signals-thread"
    stored = repository.canonical(
        result.exam.exam_id, thread_id="signals-thread"
    )
    assert stored.student_exam == result.student_exam
    assert stored.answer_key.exam_id == result.exam.exam_id
    assert result.pdf_availability.student == "not_requested"
    with pytest.raises(ExamArtifactNotFound):
        repository.canonical(result.exam.exam_id, thread_id="other-thread")


def test_invalid_candidate_is_never_persisted() -> None:
    class InvalidGenerator(FakeGenerator):
        async def generate(self, context: ExamGenerationContext) -> ExamGenerationAttempt:
            value = candidate(context.exam_id)
            return ExamGenerationAttempt(
                value.model_copy(
                    update={
                        "blueprint": value.blueprint.model_copy(
                            update={"total_marks": 21}
                        )
                    }
                )
            )

        async def repair(
            self,
            context: ExamGenerationContext,
            proposed: GeneratedExamCandidate | None,
            validation_codes: tuple[str, ...],
        ) -> ExamGenerationAttempt:
            assert proposed is not None
            return ExamGenerationAttempt(proposed)

    repository = InMemoryExamArtifactRepository()
    service = ExamGeneratorService(
        generator=InvalidGenerator(),
        evidence_loader=evidence_loader,
        repository=repository,
    )
    with pytest.raises(ExamGenerationRejected):
        asyncio.run(
            service.generate(
                request_model(),
                thread_id="signals-thread",
                active_course="Signals and Systems",
            )
        )
    assert repository.count == 0


def test_second_similarity_failure_stops_after_one_replacement() -> None:
    historical = (
        "Calculate the convolution of x(t)=2u(t) and h(t)=3u(t)."
    )

    class StillCopiedGenerator(FakeGenerator):
        async def generate(self, context: ExamGenerationContext) -> ExamGenerationAttempt:
            value = candidate(context.exam_id)
            copied = value.student_exam.questions[0].model_copy(
                update={"prompt": historical}
            )
            generated = value.generated_questions[0].model_copy(
                update={"prompt": historical}
            )
            return ExamGenerationAttempt(
                value.model_copy(
                    update={
                        "generated_questions": [generated, value.generated_questions[1]],
                        "student_exam": value.student_exam.model_copy(
                            update={
                                "questions": [copied, value.student_exam.questions[1]]
                            }
                        )
                    }
                )
            )

        async def replace_question(
            self,
            context: ExamGenerationContext,
            proposed: GeneratedExamCandidate,
            question_id: str,
        ) -> ExamGenerationAttempt:
            self.replacements.append(question_id)
            return ExamGenerationAttempt(proposed)

    generator = StillCopiedGenerator()
    repository = InMemoryExamArtifactRepository()
    service = ExamGeneratorService(
        generator=generator,
        evidence_loader=evidence_loader,
        repository=repository,
        private_inventory=PrivateQuestionInventory([(historical, "past_exam")]),
    )
    with pytest.raises(ExamGenerationRejected) as captured:
        asyncio.run(
            service.generate(
                request_model(),
                thread_id="signals-thread",
                active_course="Signals and Systems",
            )
        )
    assert captured.value.code == "similarity_replacement_failed"
    assert generator.replacements == ["Q1"]
    assert repository.count == 0


def test_api_is_disabled_safely_and_chat_contract_is_unchanged() -> None:
    api = create_chat_app(graph=EmptyGraph(), exam_generator_enabled=False)
    with TestClient(api) as client:
        capabilities = client.get("/v1/exams/capabilities")
        unavailable = client.post(
            "/v1/exams",
            json={"thread_id": "thread-1", **request_model().model_dump(mode="json")},
        )
    assert capabilities.status_code == 200
    assert capabilities.json()["enabled"] is False
    assert unavailable.status_code == 503
    assert unavailable.json()["detail"]["code"] == "exam_generator_unavailable"


def test_enabled_api_uses_active_thread_and_separate_downloads() -> None:
    service = ExamGeneratorService(
        generator=FakeGenerator(), evidence_loader=evidence_loader
    )
    api = create_chat_app(
        graph=EmptyGraph(),
        exam_generator_service=service,
        exam_generator_enabled=True,
        chat_thread_repository=InMemoryChatThreadRepository(),
        course_catalog_loader=lambda: {
            "courses": ["Signals and Systems"]
        },
    )
    with TestClient(api) as client:
        created = client.post("/threads", json={"course": "Signals and Systems"})
        assert created.status_code == 201
        thread_id = created.json()["thread_id"]
        generated = client.post(
            "/v1/exams",
            json={"thread_id": thread_id, **request_model().model_dump(mode="json")},
        )
        assert generated.status_code == 201
        generated_body = generated.json()
        exam = generated_body["exam"]
        student_view = client.get(
            f"/v1/exams/{exam['exam_id']}", params={"thread_id": thread_id}
        )
        protected_view = client.get(
            f"/v1/exams/{exam['exam_id']}/answer-key",
            params={"thread_id": thread_id},
        )
        student = client.get(
            f"/v1/exams/{exam['exam_id']}/student.pdf",
            params={"thread_id": thread_id},
        )
        answer_key = client.get(
            f"/v1/exams/{exam['exam_id']}/answer-key.pdf",
            params={"thread_id": thread_id},
        )
        wrong_thread = client.get(
            f"/v1/exams/{exam['exam_id']}/answer-key",
            params={"thread_id": "different-thread"},
        )
    assert "answer_key" not in generated_body
    assert "final_answer" not in str(generated_body)
    assert student_view.status_code == 200
    assert "answer_key" not in student_view.json()
    assert "final_answer" not in str(student_view.json())
    assert protected_view.status_code == 200
    assert protected_view.json()["answer_key"]["solutions"]
    assert student.status_code == answer_key.status_code == 200
    assert student.content != answer_key.content
    assert wrong_thread.status_code == 404
    assert "Final answer" not in student.content.decode("latin-1", errors="ignore")


def test_optional_pdf_failure_does_not_invalidate_structured_exam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = ExamGeneratorService(
        generator=FakeGenerator(), evidence_loader=evidence_loader
    )
    repository = service.repository
    response = asyncio.run(
        service.generate(
            request_model(),
            thread_id="signals-thread",
            active_course="Signals and Systems",
        )
    )

    def fail_pdf(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("private renderer detail")

    monkeypatch.setattr("app.exam_rendering.render_student_exam_pdf", fail_pdf)
    with pytest.raises(ExamPdfUnavailable):
        service.pdf(
            response.exam.exam_id,
            thread_id="signals-thread",
            kind="student",
        )
    assert repository.canonical(
        response.exam.exam_id, thread_id="signals-thread"
    ).student_exam == response.student_exam
    status = repository.pdf_availability(
        response.exam.exam_id, thread_id="signals-thread"
    )
    assert status.student == status.answer_key == "unavailable"
