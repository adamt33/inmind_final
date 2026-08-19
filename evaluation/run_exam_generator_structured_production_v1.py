"""One bounded production-path evaluation of structured CoursePilot exams."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.exam_generator import ExamGeneratorService
from app.agents.session_planner import normalize_session_course
from app.catalog import build_coursepilot_catalog
from app.chat_api import create_chat_app
from app.core.config import Settings, get_settings
from app.exam_capabilities import supported_question_types
from app.exam_contracts import ExamRequest
from app.exam_openai import (
    OpenAIExamProvider,
    OpenAIExamRuntimeConfig,
    OpenAIProviderFailure,
    OpenAIProviderResult,
    OpenAIProviderUsage,
    OpenAIStructuredExamGenerator,
    estimated_openai_cost_usd,
)
from app.exam_parts_contracts import AnswerKeyQuestionV2, GeneratedQuestionV2
from app.exam_parts_wire import GeneratedQuestionPartsBundle
from app.exam_repository import InMemoryExamArtifactRepository
from app.exam_retrieval import ProductionCourseEvidenceLoader
from app.exam_generation import ProviderFailureDiagnostic
from app.mongodb_persistence import InMemoryChatThreadRepository
from evaluation.exam_provider_comparison import atomic_write_json


DATASET = Path(
    "evaluation/datasets/exam_generator_structured_production_v1.json"
)
CHECKPOINT = Path(
    "evaluation/results/exam_generator_structured_production_v1_checkpoint.json"
)
GENERATION = Path(
    "evaluation/results/exam_generator_structured_production_v1_generation.json"
)
EVALUATION_ID = "coursepilot-exam-generator-structured-production-v1"


class _EmptyGraph:
    async def aget_state(self, _config: dict[str, Any]) -> Any:
        return SimpleNamespace(values={}, next=())


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


class AtomicStructuredExamCheckpoint:
    """Persist normalized provider results and completed cases atomically."""

    def __init__(self, path: Path, *, dataset_sha256: str) -> None:
        self.path = path
        if path.exists():
            self.state = json.loads(path.read_text(encoding="utf-8"))
            if (
                self.state.get("evaluation_id") != EVALUATION_ID
                or self.state.get("dataset_sha256") != dataset_sha256
            ):
                raise RuntimeError("structured_exam_checkpoint_mismatch")
        else:
            self.state = {
                "schema_version": "exam-generator-structured-production-checkpoint-v1",
                "evaluation_id": EVALUATION_ID,
                "dataset_sha256": dataset_sha256,
                "provider_events": {},
                "cases": {},
            }
            self._save()

    def _save(self) -> None:
        atomic_write_json(self.path, self.state)

    def provider_event(self, key: str) -> dict[str, Any] | None:
        value = self.state["provider_events"].get(key)
        return dict(value) if isinstance(value, dict) else None

    def record_provider_result(
        self,
        key: str,
        *,
        case_id: str,
        question_key: str,
        attempt_type: str,
        result: OpenAIProviderResult,
    ) -> None:
        event = {
            "case_id": case_id,
            "question_key": question_key,
            "attempt_type": attempt_type,
            "status": "normalized_response_received",
            "request_count": result.calls,
            "technical_retry_count": result.technical_retries,
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "total_tokens": result.usage.total_tokens,
            "latency_ms": round(result.latency_ms, 3),
            "estimated_cost_usd": estimated_openai_cost_usd(result.usage),
            "normalized_bundle": {
                "question": result.bundle.question.model_dump(mode="json"),
                "solution": result.bundle.solution.model_dump(mode="json"),
            },
        }
        existing = self.state["provider_events"].get(key)
        if existing is not None and existing != event:
            raise RuntimeError("structured_exam_provider_event_conflict")
        self.state["provider_events"][key] = event
        self._save()

    def record_provider_failure(
        self,
        key: str,
        *,
        case_id: str,
        question_key: str,
        attempt_type: str,
        error: OpenAIProviderFailure,
    ) -> None:
        event = {
            "case_id": case_id,
            "question_key": question_key,
            "attempt_type": attempt_type,
            "status": "provider_failure",
            "request_count": error.calls,
            "technical_retry_count": error.technical_retries,
            "prompt_tokens": error.usage.prompt_tokens,
            "completion_tokens": error.usage.completion_tokens,
            "total_tokens": error.usage.total_tokens,
            "latency_ms": round(error.latency_ms, 3),
            "estimated_cost_usd": estimated_openai_cost_usd(error.usage),
            "diagnostic": error.diagnostic.model_dump(mode="json"),
        }
        existing = self.state["provider_events"].get(key)
        if existing is not None and existing != event:
            raise RuntimeError("structured_exam_provider_event_conflict")
        self.state["provider_events"][key] = event
        self._save()

    def case(self, case_id: str) -> dict[str, Any] | None:
        value = self.state["cases"].get(case_id)
        return dict(value) if isinstance(value, dict) else None

    def record_case(self, case_id: str, value: dict[str, Any]) -> None:
        existing = self.state["cases"].get(case_id)
        if existing is not None and existing != value:
            raise RuntimeError("structured_exam_completed_case_conflict")
        self.state["cases"][case_id] = value
        self._save()


class CheckpointedProductionProvider:
    """Replay normalized results so paid completed calls are never repeated."""

    name = "openai"

    def __init__(
        self,
        inner: OpenAIExamProvider,
        checkpoint: AtomicStructuredExamCheckpoint,
    ) -> None:
        self.inner = inner
        self.checkpoint = checkpoint
        self.case_id: str | None = None
        self.model = inner.model

    def select_case(self, case_id: str) -> None:
        self.case_id = case_id

    def _key(self, question_key: str, attempt_type: str) -> str:
        if self.case_id is None:
            raise RuntimeError("structured_exam_case_not_selected")
        return f"{self.case_id}:{question_key}:{attempt_type}"

    def _replay(self, key: str) -> OpenAIProviderResult | None:
        event = self.checkpoint.provider_event(key)
        if event is None:
            return None
        if event.get("status") == "provider_failure":
            raise OpenAIProviderFailure(
                ProviderFailureDiagnostic.model_validate(event["diagnostic"]),
                calls=int(event["request_count"]),
                technical_retries=int(event["technical_retry_count"]),
                usage=OpenAIProviderUsage(
                    prompt_tokens=int(event["prompt_tokens"]),
                    completion_tokens=int(event["completion_tokens"]),
                    total_tokens=int(event["total_tokens"]),
                ),
                latency_ms=float(event["latency_ms"]),
            )
        if event.get("status") != "normalized_response_received":
            raise RuntimeError("structured_exam_provider_event_invalid")
        normalized = event["normalized_bundle"]
        return OpenAIProviderResult(
            bundle=GeneratedQuestionPartsBundle(
                question=GeneratedQuestionV2.model_validate(normalized["question"]),
                solution=AnswerKeyQuestionV2.model_validate(normalized["solution"]),
            ),
            latency_ms=float(event["latency_ms"]),
            usage=OpenAIProviderUsage(
                prompt_tokens=int(event["prompt_tokens"]),
                completion_tokens=int(event["completion_tokens"]),
                total_tokens=int(event["total_tokens"]),
            ),
            calls=int(event["request_count"]),
            technical_retries=int(event["technical_retry_count"]),
        )

    def generate(self, context: Any, specification: Any, instruction: str, previous=None):
        attempt_type = "similarity_replacement" if previous is not None else "primary"
        key = self._key(specification.question_key, attempt_type)
        replayed = self._replay(key)
        if replayed is not None:
            return replayed
        assert self.case_id is not None
        try:
            result = self.inner.generate(
                context, specification, instruction, previous=previous
            )
        except OpenAIProviderFailure as error:
            self.checkpoint.record_provider_failure(
                key,
                case_id=self.case_id,
                question_key=specification.question_key,
                attempt_type=attempt_type,
                error=error,
            )
            raise
        self.checkpoint.record_provider_result(
            key,
            case_id=self.case_id,
            question_key=specification.question_key,
            attempt_type=attempt_type,
            result=result,
        )
        return result

    def repair(
        self,
        context: Any,
        specification: Any,
        previous: GeneratedQuestionPartsBundle,
        *,
        part_key: str,
        validation_code: str,
        validation_field: str | None,
    ) -> OpenAIProviderResult:
        attempt_type = f"semantic_repair:{part_key}"
        key = self._key(specification.question_key, attempt_type)
        replayed = self._replay(key)
        if replayed is not None:
            return replayed
        assert self.case_id is not None
        try:
            result = self.inner.repair(
                context,
                specification,
                previous,
                part_key=part_key,
                validation_code=validation_code,
                validation_field=validation_field,
            )
        except OpenAIProviderFailure as error:
            self.checkpoint.record_provider_failure(
                key,
                case_id=self.case_id,
                question_key=specification.question_key,
                attempt_type=attempt_type,
                error=error,
            )
            raise
        self.checkpoint.record_provider_result(
            key,
            case_id=self.case_id,
            question_key=specification.question_key,
            attempt_type=attempt_type,
            result=result,
        )
        return result

    def close(self) -> None:
        self.inner.close()


def load_frozen_dataset() -> dict[str, Any]:
    value = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = value.get("cases")
    if (
        value.get("evaluation_id") != EVALUATION_ID
        or not isinstance(cases, list)
        or len(cases) != 6
        or len({case.get("case_id") for case in cases if isinstance(case, dict)}) != 6
    ):
        raise RuntimeError("structured_exam_dataset_invalid")
    catalog = build_coursepilot_catalog()
    catalog_courses = {
        resolved
        for item in catalog.get("courses", [])
        if isinstance(item, str)
        and (resolved := normalize_session_course(item)) is not None
    }
    for case in cases:
        request = ExamRequest.model_validate(
            {key: value for key, value in case.items() if key != "case_id" and key != "topic_basis"}
        )
        if request.course not in catalog_courses:
            raise RuntimeError("structured_exam_course_not_in_catalog")
        allowed = set(supported_question_types(request.course))
        if any(item not in allowed for item in request.question_types):
            raise RuntimeError("structured_exam_question_type_unsupported")
    return value


def preflight() -> dict[str, Any]:
    dataset = load_frozen_dataset()
    settings = get_settings()
    key_loaded = bool(
        settings.openai_api_key
        and settings.openai_api_key.get_secret_value().strip()
    )
    result = {
        "dataset_cases": len(dataset["cases"]),
        "provider": settings.exam_generator_provider,
        "model": settings.openai_exam_model,
        "api_key_loaded": key_loaded,
        "repository_default_enabled": Settings.model_fields[
            "exam_generator_enabled"
        ].default,
        "repository_default_provider": Settings.model_fields[
            "exam_generator_provider"
        ].default,
        "structured_without_pdf": True,
        "student_answer_separation": True,
        "answer_key_separate_endpoint": True,
    }
    if (
        not key_loaded
        or settings.exam_generator_provider != "openai"
        or settings.openai_exam_model != "gpt-5.6-sol"
        or result["repository_default_enabled"] is not False
        or result["repository_default_provider"] != "openai"
    ):
        raise RuntimeError("structured_exam_preflight_failed")
    return result


def _contains_forbidden_student_key(value: Any) -> bool:
    forbidden = {
        "answer_key",
        "solutions",
        "final_answer",
        "correct_answer",
        "worked_steps",
        "mark_allocation",
        "correct_option_id",
        "citations",
    }
    if isinstance(value, dict):
        return any(
            key in forbidden or _contains_forbidden_student_key(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_student_key(item) for item in value)
    return False


def _citation_rows(answer_key: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for solution in answer_key.get("solutions", []):
        parts = solution.get("parts") if isinstance(solution, dict) else None
        if isinstance(parts, list):
            for part in parts:
                rows.extend(part.get("citations", []))
        elif isinstance(solution, dict):
            rows.extend(solution.get("citations", []))
    return [dict(item) for item in rows if isinstance(item, dict)]


def _answer_key_complete(student: dict[str, Any], answer_key: dict[str, Any]) -> bool:
    questions = student.get("questions", [])
    solutions = answer_key.get("solutions", [])
    if len(questions) != len(solutions):
        return False
    for question, solution in zip(questions, solutions, strict=True):
        question_key = question.get("question_key", question.get("question_id"))
        solution_key = solution.get("question_key", solution.get("question_id"))
        if question_key != solution_key:
            return False
        student_parts = question.get("parts")
        key_parts = solution.get("parts")
        if isinstance(student_parts, list):
            if not isinstance(key_parts, list) or len(student_parts) != len(key_parts):
                return False
            for student_part, key_part in zip(student_parts, key_parts, strict=True):
                if (
                    student_part.get("part_key") != key_part.get("part_key")
                    or not key_part.get("correct_answer")
                    or not key_part.get("worked_steps")
                    or not key_part.get("mark_allocation")
                ):
                    return False
        elif not solution.get("final_answer") or not solution.get("worked_steps"):
            return False
    return True


def _case_result(
    case: dict[str, Any],
    *,
    created: dict[str, Any],
    student_view: dict[str, Any],
    answer_key_view: dict[str, Any],
) -> dict[str, Any]:
    student = student_view["student_exam"]
    answer_key = answer_key_view["answer_key"]
    citations = _citation_rows(answer_key)
    question_types = [item["question_type"] for item in student["questions"]]
    deterministic = {
        "generation_success": True,
        "structural_validity": True,
        "canonical_persisted": True,
        "student_view_retrieved": True,
        "answer_key_retrieved_separately": True,
        "pdf_requested": False,
        "question_count_adherence": len(student["questions"]) == case["question_count"],
        "question_type_adherence": question_types == case["question_types"],
        "total_mark_adherence": student["total_marks"] == case["total_marks"],
        "answer_key_completeness": _answer_key_complete(student, answer_key),
        # Inspect only the canonical student projection.  The surrounding public
        # response also contains the safe availability label ``answer_key``,
        # which is not answer content and must not count as leakage.
        "student_answer_leakage_absent": not _contains_forbidden_student_key(student),
        "citation_validity": bool(citations),
        "cross_course_evidence_leakage_absent": bool(citations)
        and all(item.get("course") == case["course"] for item in citations),
    }
    diagnostics = created.get("diagnostics", {})
    return {
        "case_id": case["case_id"],
        "course": case["course"],
        "topics": case["topics"],
        "request": {
            key: case[key]
            for key in (
                "question_count",
                "difficulty",
                "question_types",
                "duration_minutes",
                "total_marks",
                "past_exam_style",
                "assignment_style",
            )
        },
        "status": "generated",
        "deterministic_checks": deterministic,
        "academic_review": {"status": "pending"},
        "student_exam": student,
        "answer_key": answer_key,
        "safe_citation_labels": [
            {
                "source_id": item.get("source_id"),
                "course": item.get("course"),
                "document_id": item.get("document_id"),
                "filename": item.get("filename"),
                "citation_unit": item.get("citation_unit"),
                "unit_number": item.get("unit_number"),
            }
            for item in citations
        ],
        "accounting": {
            "provider_calls": int(diagnostics.get("generation_requests", 0)),
            "technical_retries": int(diagnostics.get("technical_retries", 0)),
            "semantic_repairs": int(diagnostics.get("semantic_repairs", 0)),
            "similarity_replacements": int(
                diagnostics.get("replacement_attempts", 0)
            ),
            "prompt_tokens": int(diagnostics.get("prompt_tokens", 0)),
            "completion_tokens": int(diagnostics.get("completion_tokens", 0)),
            "total_tokens": int(diagnostics.get("total_tokens", 0)),
            "retrieval_latency_ms": float(
                diagnostics.get("retrieval_latency_ms", 0.0)
            ),
            "generation_latency_ms": float(
                diagnostics.get("generation_latency_ms", 0.0)
            ),
            "total_latency_ms": float(diagnostics.get("total_latency_ms", 0.0)),
        },
    }


def _failure_result(case: dict[str, Any], response: Any) -> dict[str, Any]:
    detail: Any = None
    try:
        detail = response.json().get("detail")
    except Exception:
        pass
    code = detail.get("code") if isinstance(detail, dict) else "request_failed"
    if not isinstance(code, str) or len(code) > 100:
        code = "request_failed"
    return {
        "case_id": case["case_id"],
        "course": case["course"],
        "topics": case["topics"],
        "request": {
            key: case[key]
            for key in (
                "question_count",
                "difficulty",
                "question_types",
                "duration_minutes",
                "total_marks",
                "past_exam_style",
                "assignment_style",
            )
        },
        "status": "failed",
        "failure_category": code,
        "http_status": int(response.status_code),
        "deterministic_checks": {
            "generation_success": False,
            "structural_validity": False,
            "student_answer_leakage_absent": True,
            "cross_course_evidence_leakage_absent": True,
        },
        "academic_review": {"status": "not_applicable"},
    }


def _summary(
    dataset_sha256: str,
    cases: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    account = [case.get("accounting", {}) for case in cases]
    latencies = sorted(
        float(item.get("total_latency_ms", 0.0))
        for item in account
        if item
    )
    total_usage = OpenAIProviderUsage(
        prompt_tokens=sum(int(item.get("prompt_tokens", 0)) for item in events),
        completion_tokens=sum(int(item.get("completion_tokens", 0)) for item in events),
        total_tokens=sum(int(item.get("total_tokens", 0)) for item in events),
    )
    return {
        "schema_version": "exam-generator-structured-production-generation-v1",
        "evaluation_id": EVALUATION_ID,
        "dataset_sha256": dataset_sha256,
        "provider": "openai",
        "model": "gpt-5.6-sol",
        "reasoning_effort": "high",
        "pdf_in_acceptance_gate": False,
        "case_count": 6,
        "generated_cases": sum(item.get("status") == "generated" for item in cases),
        "failed_cases": sum(item.get("status") == "failed" for item in cases),
        "academic_review_status": "pending",
        "accounting": {
            "provider_calls": sum(int(item.get("request_count", 0)) for item in events),
            "technical_retries": sum(
                int(item.get("technical_retry_count", 0)) for item in events
            ),
            "semantic_repairs": sum(
                int(item.get("semantic_repairs", 0)) for item in account
            ),
            "similarity_replacements": sum(
                int(item.get("similarity_replacements", 0)) for item in account
            ),
            "prompt_tokens": total_usage.prompt_tokens,
            "completion_tokens": total_usage.completion_tokens,
            "total_tokens": total_usage.total_tokens,
            "estimated_cost_usd": estimated_openai_cost_usd(total_usage),
            "mean_latency_ms": (
                round(sum(latencies) / len(latencies), 3) if latencies else None
            ),
            "median_latency_ms": (
                round(latencies[len(latencies) // 2], 3) if latencies else None
            ),
        },
        "cases": cases,
    }


def run() -> dict[str, Any]:
    preflight()
    dataset_sha256 = _sha256(DATASET)
    dataset = load_frozen_dataset()
    checkpoint = AtomicStructuredExamCheckpoint(
        CHECKPOINT, dataset_sha256=dataset_sha256
    )
    settings = get_settings().model_copy(
        update={
            "exam_generator_enabled": True,
            "exam_generator_provider": "openai",
            "openai_exam_model": "gpt-5.6-sol",
        }
    )
    assert settings.openai_api_key is not None
    config = OpenAIExamRuntimeConfig(
        api_key=settings.openai_api_key,
        model=settings.openai_exam_model,
        reasoning_effort=settings.openai_exam_reasoning_effort,
        timeout_seconds=settings.openai_exam_timeout_seconds,
        max_technical_retries=settings.openai_exam_max_retries,
    )
    inner = OpenAIExamProvider(config)
    provider = CheckpointedProductionProvider(inner, checkpoint)
    generator = OpenAIStructuredExamGenerator(provider=provider)  # type: ignore[arg-type]
    repository = InMemoryExamArtifactRepository()
    service = ExamGeneratorService(
        generator=generator,
        evidence_loader=ProductionCourseEvidenceLoader(),
        repository=repository,
    )
    app = create_chat_app(
        graph=_EmptyGraph(),
        exam_generator_service=service,
        exam_generator_enabled=True,
        chat_thread_repository=InMemoryChatThreadRepository(),
    )
    try:
        with TestClient(app) as client:
            for case in dataset["cases"]:
                case_id = case["case_id"]
                if checkpoint.case(case_id) is not None:
                    continue
                provider.select_case(case_id)
                thread = client.post("/threads", json={"course": case["course"]})
                if thread.status_code != 201:
                    checkpoint.record_case(case_id, _failure_result(case, thread))
                    continue
                thread_id = thread.json()["thread_id"]
                payload = {
                    "thread_id": thread_id,
                    **{
                        key: value
                        for key, value in case.items()
                        if key not in {"case_id", "topic_basis"}
                    },
                }
                generated = client.post("/v1/exams", json=payload)
                if generated.status_code != 201:
                    checkpoint.record_case(
                        case_id, _failure_result(case, generated)
                    )
                    continue
                created = generated.json()
                exam_id = created["exam"]["exam_id"]
                student = client.get(
                    f"/v1/exams/{exam_id}", params={"thread_id": thread_id}
                )
                answer_key = client.get(
                    f"/v1/exams/{exam_id}/answer-key",
                    params={"thread_id": thread_id},
                )
                if student.status_code != 200 or answer_key.status_code != 200:
                    failed = student if student.status_code != 200 else answer_key
                    checkpoint.record_case(
                        case_id, _failure_result(case, failed)
                    )
                    continue
                checkpoint.record_case(
                    case_id,
                    _case_result(
                        case,
                        created=created,
                        student_view=student.json(),
                        answer_key_view=answer_key.json(),
                    ),
                )
    finally:
        provider.close()
    ordered = [checkpoint.case(case["case_id"]) for case in dataset["cases"]]
    if any(item is None for item in ordered):
        raise RuntimeError("structured_exam_case_checkpoint_incomplete")
    events = [
        dict(value)
        for value in checkpoint.state["provider_events"].values()
        if isinstance(value, dict)
    ]
    result = _summary(
        dataset_sha256,
        [item for item in ordered if item is not None],
        events,
    )
    atomic_write_json(GENERATION, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    status = preflight()
    print(json.dumps(status, indent=2))
    if not args.execute:
        return 0
    result = run()
    print(json.dumps({"generated_cases": result["generated_cases"], "failed_cases": result["failed_cases"], "accounting": result["accounting"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
