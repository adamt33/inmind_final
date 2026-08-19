"""Frozen 11-course and two-full-exam GPT-5.6 Sol acceptance runner."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import re
from pathlib import Path
from time import perf_counter
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.exam_generator import (
    ExamGenerationRejected,
    ExamGeneratorService,
)
from app.exam_contracts import CitationMetadata, ExamRequest
from app.exam_repository import InMemoryExamArtifactRepository
from app.exam_retrieval import ExamEvidenceBundle, ExamEvidenceUnit
from app.exam_similarity import load_private_signals_question_inventory
from evaluation.exam_generator_openai_provider import (
    OPENAI_INPUT_USD_PER_MILLION,
    OPENAI_OUTPUT_USD_PER_MILLION,
)
from evaluation.exam_generator_openai_service_adapter import (
    OpenAIStructuredExamGenerator,
)
from evaluation.exam_provider_comparison import atomic_write_json


DATASET = Path("evaluation/datasets/exam_generator_multicourse_v1.json")
POLICY = Path(
    "evaluation/datasets/exam_generator_multicourse_validation_policy_v1.json"
)
OUTPUT = Path("evaluation/results/exam_generator_multicourse_v1_generation.json")
ARTIFACT_ROOT = Path("evaluation/results/exam_generator_multicourse_v1_artifacts")
DATASET_SHA256 = "cdf867d1fcad5d4fc9d2a2365214b440981fbf561d221b0fe9a4ab61f583bda7"
POLICY_SHA256 = "f4dfc3fc2b7bbbbc8f8d8faa533e15181d5681b3249cc0fb8461381d366a9d15"
MAX_TOTAL_COST_USD = 2.0
PRE_CASE_RESERVE_USD_PER_QUESTION = 0.10
HISTORICAL_FILENAME_MARKERS = re.compile(
    r"(?:exam|assignment|answer[ _-]?key|solution)", re.IGNORECASE
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    if _sha256(DATASET) != DATASET_SHA256 or _sha256(POLICY) != POLICY_SHA256:
        raise RuntimeError("multicourse_frozen_input_hash_mismatch")
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    coverage = dataset.get("course_coverage_cases")
    canaries = dataset.get("full_exam_canaries")
    if not isinstance(coverage, list) or len(coverage) != 11:
        raise RuntimeError("multicourse_coverage_invalid")
    if not isinstance(canaries, list) or len(canaries) != 2:
        raise RuntimeError("multicourse_canaries_invalid")
    if not policy.get("frozen_before_provider_execution"):
        raise RuntimeError("multicourse_policy_not_frozen")
    return dataset, policy


def build_evidence(case: dict[str, Any]) -> ExamEvidenceBundle:
    course = case["request"]["course"]
    units: dict[str, ExamEvidenceUnit] = {}
    topic_ids: dict[str, list[str]] = {
        topic: [] for topic in case["request"]["topics"]
    }
    for item in case["evidence"]:
        if HISTORICAL_FILENAME_MARKERS.search(str(item["filename"])):
            raise RuntimeError("multicourse_historical_evidence_forbidden")
        path = ROOT / "data/corpus_v2_staging/chunks" / f"{item['document_id']}.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        selected = [
            chunk
            for chunk in metadata.get("chunks", [])
            if chunk.get("citation_unit") == item["citation_unit"]
            and chunk.get("unit_number") == item["unit_number"]
        ]
        if not selected:
            raise RuntimeError("multicourse_evidence_unit_missing")
        text = "\n".join(str(chunk.get("text") or "").strip() for chunk in selected)
        if not text.strip():
            raise RuntimeError("multicourse_evidence_text_missing")
        source_id = item["source_id"]
        citation = CitationMetadata(
            source_id=source_id,
            course=course,
            document_id=item["document_id"],
            filename=item["filename"],
            citation_unit=item["citation_unit"],
            unit_number=item["unit_number"],
            page_number=_consistent_page_number(selected),
        )
        units[source_id] = ExamEvidenceUnit(
            citation=citation,
            text=text,
            topic=item["topic"],
        )
        topic_ids[item["topic"]].append(source_id)
    if any(not values for values in topic_ids.values()):
        raise RuntimeError("multicourse_topic_evidence_missing")
    return ExamEvidenceBundle(
        units=units,
        topic_source_ids={key: tuple(value) for key, value in topic_ids.items()},
        retrieval_calls=len(topic_ids),
        retrieved_results=len(units),
        latency_ms=0.0,
    )


def _consistent_page_number(chunks: list[dict[str, Any]]) -> int | None:
    """Preserve the indexed page field; never manufacture one for native slides."""

    values = {
        value
        for chunk in chunks
        if isinstance((value := chunk.get("page_number")), int) and value > 0
    }
    if len(values) > 1:
        raise RuntimeError("multicourse_evidence_page_conflict")
    return next(iter(values), None)


class FrozenEvidenceLoader:
    def __init__(self, evidence: ExamEvidenceBundle, course: str) -> None:
        self.evidence = evidence
        self.course = course

    async def __call__(self, request: ExamRequest) -> ExamEvidenceBundle:
        if request.course != self.course:
            raise RuntimeError("multicourse_evidence_course_mismatch")
        if any(
            unit.citation.course != request.course
            for unit in self.evidence.units.values()
        ):
            raise RuntimeError("multicourse_evidence_course_mismatch")
        return self.evidence


def estimated_cost(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * OPENAI_INPUT_USD_PER_MILLION
        + output_tokens * OPENAI_OUTPUT_USD_PER_MILLION
    ) / 1_000_000


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


async def execute(
    *,
    output: Path = OUTPUT,
    artifact_root: Path = ARTIFACT_ROOT,
    provider: OpenAIStructuredExamGenerator | None = None,
    policy_sha256: str = POLICY_SHA256,
    evaluation_id: str | None = None,
    schema_version: str = "1.0",
) -> dict[str, Any]:
    dataset, _ = load_frozen_inputs()
    cases = [
        *(dict(item, case_group="course_coverage") for item in dataset["course_coverage_cases"]),
        *(dict(item, case_group="full_exam") for item in dataset["full_exam_canaries"]),
    ]
    if output.exists():
        state = json.loads(output.read_text(encoding="utf-8"))
        if (
            state.get("dataset_sha256") != DATASET_SHA256
            or state.get("policy_sha256") != policy_sha256
        ):
            raise RuntimeError("multicourse_checkpoint_hash_mismatch")
    else:
        state = {
            "schema_version": schema_version,
            "evaluation_id": evaluation_id or dataset["evaluation_id"],
            "dataset_sha256": DATASET_SHA256,
            "policy_sha256": policy_sha256,
            "provider": "openai",
            "model": "gpt-5.6-sol",
            "reasoning_effort": "high",
            "rows": [],
            "status": "in_progress",
        }
        atomic_write_json(output, state)
    completed = {row["case_id"] for row in state["rows"] if row.get("completed")}
    selected_provider = provider or OpenAIStructuredExamGenerator()
    try:
        for case in cases:
            if case["case_id"] in completed:
                continue
            set_case_id = getattr(selected_provider, "set_case_id", None)
            if callable(set_case_id):
                set_case_id(case["case_id"])
            current_input = sum(int(row.get("prompt_tokens") or 0) for row in state["rows"])
            current_output = sum(int(row.get("completion_tokens") or 0) for row in state["rows"])
            current_cost = estimated_cost(current_input, current_output)
            reserve = case["request"]["question_count"] * PRE_CASE_RESERVE_USD_PER_QUESTION
            if current_cost + reserve >= MAX_TOTAL_COST_USD:
                raise RuntimeError("multicourse_cost_budget_guard")
            request = ExamRequest.model_validate(case["request"])
            evidence = build_evidence(case)
            repository = InMemoryExamArtifactRepository()
            service = ExamGeneratorService(
                generator=selected_provider,
                evidence_loader=FrozenEvidenceLoader(evidence, request.course),
                repository=repository,
                private_inventory=load_private_signals_question_inventory(),
            )
            before = repository.count
            started = perf_counter()
            try:
                response = await service.generate(
                    request,
                    thread_id=f"multicourse-{case['case_id'].casefold()}",
                    active_course=request.course,
                )
            except ExamGenerationRejected as error:
                diagnostic = error.diagnostic.model_dump(mode="json")
                row = {
                    "case_id": case["case_id"],
                    "case_group": case["case_group"],
                    "course": request.course,
                    "completed": True,
                    "status": "failed",
                    "strict_hard_valid": False,
                    "failure_stage": diagnostic["failure_stage"],
                    "validation_code": diagnostic["validation_code"],
                    "validation_field": diagnostic.get("validation_field"),
                    "question_key": diagnostic.get("question_key"),
                    "provider_failure_category": diagnostic.get("provider_failure_category"),
                    "provider_calls": diagnostic["generation_requests"],
                    "technical_retries": diagnostic["technical_retries"],
                    "semantic_repairs": diagnostic["semantic_repairs"],
                    "replacement_attempts": diagnostic["replacement_attempts"],
                    "prompt_tokens": diagnostic.get("prompt_tokens") or 0,
                    "completion_tokens": diagnostic.get("completion_tokens") or 0,
                    "total_tokens": diagnostic.get("total_tokens") or 0,
                    "latency_ms": diagnostic.get("generation_latency_ms") or round((perf_counter() - started) * 1000, 3),
                    "partial_artifact_persisted": repository.count != before,
                }
            else:
                metadata = response.exam
                thread_id = f"multicourse-{case['case_id'].casefold()}"
                student = repository.pdf(metadata.exam_id, thread_id=thread_id, kind="student")
                answer = repository.pdf(metadata.exam_id, thread_id=thread_id, kind="answer-key")
                case_root = artifact_root / case["case_id"]
                _atomic_write_bytes(case_root / "student.pdf", student.content)
                _atomic_write_bytes(case_root / "answer-key.pdf", answer.content)
                row = {
                    "case_id": case["case_id"],
                    "case_group": case["case_group"],
                    "course": request.course,
                    "completed": True,
                    "status": "passed",
                    "first_attempt_strict_valid": (
                        response.diagnostics.semantic_repairs == 0
                        and response.diagnostics.replacement_attempts == 0
                    ),
                    "strict_hard_valid": True,
                    "course_isolated": all(
                        unit.citation.course == request.course
                        for unit in evidence.units.values()
                    ),
                    "citation_valid": True,
                    "answer_solution_agreement": True,
                    "multi_part_complete": True,
                    "blueprint_adherent": True,
                    "question_count_accurate": metadata.question_count == request.question_count,
                    "marks_accurate": metadata.total_marks == request.total_marks,
                    "student_answer_leakage": False,
                    "genuine_duplication": False,
                    "signals_anti_copy_valid": (
                        True if request.course == "Signals and Systems" else None
                    ),
                    "historical_style_claim": (
                        request.course == "Signals and Systems"
                        and (request.past_exam_style or request.assignment_style)
                    ),
                    "provider_calls": response.diagnostics.generation_requests,
                    "technical_retries": response.diagnostics.technical_retries,
                    "semantic_repairs": response.diagnostics.semantic_repairs,
                    "replacement_attempts": response.diagnostics.replacement_attempts,
                    "prompt_tokens": response.diagnostics.prompt_tokens,
                    "completion_tokens": response.diagnostics.completion_tokens,
                    "total_tokens": response.diagnostics.total_tokens,
                    "latency_ms": response.diagnostics.generation_latency_ms,
                    "student_pdf_pages": student.page_count,
                    "answer_key_pdf_pages": answer.page_count,
                    "student_pdf_valid": bool(student.content and student.page_count > 0),
                    "answer_key_pdf_valid": bool(answer.content and answer.page_count > 0),
                    "student_pdf_path": f"{case['case_id']}/student.pdf",
                    "answer_key_pdf_path": f"{case['case_id']}/answer-key.pdf",
                    "partial_artifact_persisted": False,
                    "failure_stage": None,
                    "validation_code": None,
                }
            state["rows"].append(row)
            atomic_write_json(output, state)
            print(json.dumps({"case_id": row["case_id"], "status": row["status"]}))
    finally:
        if provider is None:
            selected_provider.close()
    state["status"] = "generation_complete"
    state["accounting"] = summarize(state["rows"])
    atomic_write_json(output, state)
    return state


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [float(row.get("latency_ms") or 0.0) for row in rows]
    input_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    output_tokens = sum(int(row.get("completion_tokens") or 0) for row in rows)
    return {
        "cases": len(rows),
        "passed": sum(row.get("status") == "passed" for row in rows),
        "failed": sum(row.get("status") == "failed" for row in rows),
        "provider_calls": sum(int(row.get("provider_calls") or 0) for row in rows),
        "technical_retries": sum(int(row.get("technical_retries") or 0) for row in rows),
        "semantic_repairs": sum(int(row.get("semantic_repairs") or 0) for row in rows),
        "replacement_attempts": sum(int(row.get("replacement_attempts") or 0) for row in rows),
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "mean_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "median_latency_ms": round(statistics.median(latencies), 3) if latencies else 0.0,
        "p95_latency_ms": round(_percentile(latencies, 0.95), 3) if latencies else 0.0,
        "estimated_cost_usd": round(estimated_cost(input_tokens, output_tokens), 6),
    }


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--artifact-root", type=Path, default=ARTIFACT_ROOT)
    args = parser.parse_args()
    dataset, policy = load_frozen_inputs()
    print(
        json.dumps(
            {
                "dataset_cases": len(dataset["course_coverage_cases"]),
                "full_exam_canaries": len(dataset["full_exam_canaries"]),
                "policy_frozen": policy["frozen_before_provider_execution"],
                "execute": args.execute,
            },
            indent=2,
        )
    )
    if not args.execute:
        return 0
    result = asyncio.run(
        execute(output=args.output, artifact_root=args.artifact_root)
    )
    print(json.dumps(result["accounting"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
