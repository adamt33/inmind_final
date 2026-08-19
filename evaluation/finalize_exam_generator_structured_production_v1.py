"""Offline finalization for the frozen structured Exam Generator evaluation."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.exam_provider_comparison import atomic_write_json
from evaluation.run_exam_generator_structured_production_v1 import (
    DATASET,
    EVALUATION_ID,
    GENERATION,
    _contains_forbidden_student_key,
)


REVIEW = Path(
    "evaluation/results/exam_generator_structured_production_v1_academic_review.json"
)
FINAL = Path(
    "evaluation/results/exam_generator_structured_production_v1_final.json"
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("structured_exam_finalization_input_invalid")
    return value


def finalize() -> dict[str, Any]:
    dataset = _load(DATASET)
    generation = _load(GENERATION)
    review = _load(REVIEW)
    expected_ids = [item["case_id"] for item in dataset["cases"]]
    generated_by_id = {item["case_id"]: item for item in generation["cases"]}
    reviewed_by_id = {item["case_id"]: item for item in review["cases"]}
    if (
        generation.get("evaluation_id") != EVALUATION_ID
        or review.get("evaluation_id") != EVALUATION_ID
        or list(generated_by_id) != expected_ids
        or list(reviewed_by_id) != expected_ids
    ):
        raise RuntimeError("structured_exam_finalization_case_mismatch")

    rows: list[dict[str, Any]] = []
    for case_id in expected_ids:
        generated = generated_by_id[case_id]
        academic = reviewed_by_id[case_id]
        checks = dict(generated.get("deterministic_checks", {}))
        if generated.get("status") == "generated":
            checks["student_answer_leakage_absent"] = not _contains_forbidden_student_key(
                generated.get("student_exam", {})
            )
        academic_pass = bool(
            academic.get("status") == "pass"
            and all(
                academic.get(field) is True
                for field in (
                    "correctness",
                    "grounding",
                    "relevance",
                    "completeness",
                    "clarity",
                    "answer_solution_agreement",
                )
            )
        )
        deterministic_pass = bool(
            generated.get("status") == "generated"
            and all(
                checks.get(field) is True
                for field in (
                    "generation_success",
                    "structural_validity",
                    "canonical_persisted",
                    "student_view_retrieved",
                    "answer_key_retrieved_separately",
                    "question_count_adherence",
                    "question_type_adherence",
                    "total_mark_adherence",
                    "answer_key_completeness",
                    "student_answer_leakage_absent",
                    "citation_validity",
                    "cross_course_evidence_leakage_absent",
                )
            )
            and checks.get("pdf_requested") is False
        )
        fully_successful = bool(deterministic_pass and academic_pass)
        row = {
            "case_id": case_id,
            "course": generated["course"],
            "topics": generated["topics"],
            "generation_status": generated["status"],
            "fully_successful": fully_successful,
            "structural_validity": bool(checks.get("structural_validity")),
            "academic_correctness": bool(academic.get("correctness")),
            "citation_validity": bool(checks.get("citation_validity")),
            "constraint_adherence": bool(
                checks.get("question_count_adherence")
                and checks.get("question_type_adherence")
                and checks.get("total_mark_adherence")
            ),
            "answer_solution_agreement": bool(
                academic.get("answer_solution_agreement")
            ),
            "student_answer_leakage_absent": bool(
                checks.get("student_answer_leakage_absent")
            ),
            "cross_course_evidence_leakage_absent": bool(
                checks.get("cross_course_evidence_leakage_absent")
            ),
            "latency_ms": generated.get("accounting", {}).get("total_latency_ms"),
            "provider_calls": generated.get("accounting", {}).get(
                "provider_calls", 0
            ),
            "semantic_repairs": generated.get("accounting", {}).get(
                "semantic_repairs", 0
            ),
            "failure_category": (
                academic.get("failure_category")
                or generated.get("failure_category")
            ),
            "review_note": academic.get("review_note"),
        }
        rows.append(row)

    accepted = [item for item in rows if item["fully_successful"]]
    output_rows = [item for item in rows if item["generation_status"] == "generated"]
    latencies = sorted(
        float(item["latency_ms"])
        for item in output_rows
        if isinstance(item.get("latency_ms"), (int, float))
    )
    p95 = (
        latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)]
        if latencies
        else None
    )
    leakage_count = sum(
        not item["student_answer_leakage_absent"] for item in output_rows
    )
    cross_course_count = sum(
        not item["cross_course_evidence_leakage_absent"] for item in output_rows
    )
    gate = {
        "minimum_fully_successful_cases": len(accepted) >= 5,
        "student_answer_leakage_zero": leakage_count == 0,
        "cross_course_leakage_zero": cross_course_count == 0,
        "accepted_case_citation_validity_100_percent": bool(accepted)
        and all(item["citation_validity"] for item in accepted),
        "accepted_case_answer_solution_agreement_100_percent": bool(accepted)
        and all(item["answer_solution_agreement"] for item in accepted),
    }
    result = {
        "schema_version": "exam-generator-structured-production-final-v1",
        "evaluation_id": EVALUATION_ID,
        "decision": "pass" if all(gate.values()) else "fail",
        "pdf_in_acceptance_gate": False,
        "metrics": {
            "cases": 6,
            "fully_successful_cases": len(accepted),
            "generation_success_rate": round(len(output_rows) / 6, 4),
            "structural_validity_rate": round(
                sum(item["structural_validity"] for item in rows) / 6, 4
            ),
            "academic_correctness_rate": round(
                sum(item["academic_correctness"] for item in rows) / 6, 4
            ),
            "citation_validity_rate": round(
                sum(item["citation_validity"] for item in rows) / 6, 4
            ),
            "constraint_adherence_rate": round(
                sum(item["constraint_adherence"] for item in rows) / 6, 4
            ),
            "student_answer_leakage_rate": round(
                leakage_count / len(output_rows), 4
            ) if output_rows else 0.0,
            "cross_course_leakage_rate": round(
                cross_course_count / len(output_rows), 4
            ) if output_rows else 0.0,
            "accepted_case_citation_validity": round(
                sum(item["citation_validity"] for item in accepted)
                / len(accepted),
                4,
            ) if accepted else None,
            "accepted_case_answer_solution_agreement": round(
                sum(item["answer_solution_agreement"] for item in accepted)
                / len(accepted),
                4,
            ) if accepted else None,
            "mean_latency_ms": round(statistics.mean(latencies), 3)
            if latencies
            else None,
            "median_latency_ms": round(statistics.median(latencies), 3)
            if latencies
            else None,
            "p95_latency_ms": round(p95, 3) if p95 is not None else None,
        },
        "accounting": generation["accounting"],
        "gate": gate,
        "scoring_correction": review["scoring_correction"],
        "cases": rows,
        "recommendation": (
            "Enable the structured Exam Generator for the live demo and freeze it; present the Deep Learning combined-topic retrieval miss as a bounded limitation."
            if all(gate.values())
            else "Keep the Exam Generator experimental and disabled for the final submission."
        ),
    }
    atomic_write_json(FINAL, result)
    return result


def main() -> int:
    result = finalize()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "metrics": result["metrics"],
                "accounting": result["accounting"],
                "gate": result["gate"],
            },
            indent=2,
        )
    )
    return 0 if result["decision"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
