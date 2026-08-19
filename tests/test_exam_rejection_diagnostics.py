"""Sanitized Exam Generator rejection propagation tests."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from app.agents.exam_generator import ExamGenerationRejected, ExamGeneratorService
from app.exam_contracts import ExamRejectionDiagnostic
from app.exam_generation import (
    ExamStructuredOutputError,
    ProviderFailureCategory,
    ProviderFailureDiagnostic,
    ProviderValidationIssue,
)
from app.exam_repository import InMemoryExamArtifactRepository
from tests.test_exam_generator import evidence_loader, request_model


def _runner_module():
    path = Path("evaluation/run_exam_generator_phase2b3_acceptance.py")
    spec = importlib.util.spec_from_file_location("phase2b3_acceptance_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ProviderRejectingGenerator:
    async def generate_question(self, context, specification):
        trace = context.tracker.trace(specification.question_id)
        context.tracker.requests = 2
        context.tracker.primary_requests = 1
        context.tracker.technical_retries = 1
        trace.primary_requests = 1
        trace.technical_retries = 1
        diagnostic = ProviderFailureDiagnostic(
            failure_category=ProviderFailureCategory.SCHEMA,
            exception_class="ValidationError",
            request_stage="provider_wire_validation",
            http_status=200,
            request_sent=True,
            retryable=False,
            response_content_present=True,
            latency_ms=12.5,
            attempt_count=2,
            validation_errors=[
                ProviderValidationIssue(
                    location="solution_steps.0",
                    error_code="string_too_long",
                )
            ],
        )
        raise ExamStructuredOutputError(diagnostic)

    async def repair_question(self, context, specification, *args, **kwargs):
        context.tracker.trace(specification.question_id).semantic_repairs = 1
        diagnostic = ProviderFailureDiagnostic(
            failure_category=ProviderFailureCategory.REQUEST_REJECTED,
            exception_class="ClientError",
            request_stage="provider_request",
            http_status=400,
            provider_error_code="INVALID_ARGUMENT",
            request_sent=True,
            retryable=False,
            response_content_present=False,
            latency_ms=8.0,
            attempt_count=1,
        )
        raise ExamStructuredOutputError(diagnostic)

    async def replace_generated_question(self, *args, **kwargs):
        raise AssertionError("provider failure cannot enter replacement")


def test_provider_rejection_preserves_safe_question_stage_and_attempt_metadata() -> None:
    repository = InMemoryExamArtifactRepository()
    service = ExamGeneratorService(
        generator=_ProviderRejectingGenerator(),
        evidence_loader=evidence_loader,
        repository=repository,
    )
    try:
        asyncio.run(
            service.generate(
                request_model(),
                thread_id="diagnostic-thread",
                active_course="Signals and Systems",
            )
        )
    except ExamGenerationRejected as error:
        diagnostic = error.diagnostic.model_dump(mode="json", exclude_none=True)
    else:
        raise AssertionError("expected rejection")
    assert diagnostic == {
        "schema_version": "1.0",
        "failure_stage": "provider_request",
        "validation_code": "provider_request_rejected",
        "question_key": "Q1",
        "generation_requests": 2,
        "primary_requests": 1,
        "technical_retries": 1,
        "semantic_repairs": 1,
        "replacement_attempts": 0,
        "question_primary_requests": 1,
        "question_technical_retries": 1,
        "question_semantic_repairs": 1,
        "question_similarity_replacements": 0,
        "question_formatting_repairs": 0,
        "provider_failure_category": "provider_request_rejected",
        "provider_attempt_count": 1,
        "provider_http_status": 400,
        "provider_error_code": "INVALID_ARGUMENT",
        "provider_request_sent": True,
        "provider_retryable": False,
    }
    assert repository.count == 0


def test_runner_serializes_only_safe_rejection_structure() -> None:
    runner = _runner_module()
    error = ExamGenerationRejected(
        "unknown_citation",
        "private provider text must never be serialized",
        diagnostic=ExamRejectionDiagnostic(
            failure_stage="canonical_question_validation",
            validation_code="unknown_citation",
            validation_field="Q3.citations",
            question_key="Q3",
            generation_requests=4,
            primary_requests=3,
            semantic_repairs=1,
        ),
    )
    value = runner.sanitized_failure(error)
    serialized = str(value)
    assert value["failure_category"] == "ExamGenerationRejected"
    assert value["rejection"]["question_key"] == "Q3"
    assert value["rejection"]["validation_code"] == "unknown_citation"
    assert "private provider text" not in serialized
    assert "message" not in value


def test_plain_rejection_retains_backward_compatible_sanitized_default() -> None:
    error = ExamGenerationRejected("safe_failure", "safe public message")
    assert error.code == "safe_failure"
    assert str(error) == "safe public message"
    assert error.diagnostic.failure_stage == "unspecified"
    assert error.diagnostic.validation_code == "safe_failure"


def test_http_public_contract_does_not_include_internal_diagnostic() -> None:
    source = Path("app/chat_api.py").read_text(encoding="utf-8")
    assert 'detail={"code": error.code, "message": str(error)}' in source
    assert '"diagnostic": error.diagnostic' not in source


def test_previous_acceptance_artifact_cannot_recover_discarded_details() -> None:
    import json

    value = json.loads(
        Path(
            "evaluation/results/exam_generator_phase_2b3_acceptance_v1.json"
        ).read_text(encoding="utf-8")
    )
    assert value["failure_category"] == "ExamGenerationRejected"
    assert "rejection" not in value
    assert "validation_code" not in value
    assert "question_key" not in value
