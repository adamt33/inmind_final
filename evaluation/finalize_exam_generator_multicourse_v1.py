"""Finalize the frozen multi-course run with provider-independent review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.exam_provider_comparison import ComparisonError, atomic_write_json
from evaluation.run_exam_generator_multicourse_v1 import (
    DATASET_SHA256,
    MAX_TOTAL_COST_USD,
    POLICY_SHA256,
    load_frozen_inputs,
)


GENERATION = Path("evaluation/results/exam_generator_multicourse_v1_generation.json")
REVIEW = Path("evaluation/results/exam_generator_multicourse_v1_academic_review.json")
FINAL = Path("evaluation/results/exam_generator_multicourse_v1_final.json")

REVIEW_METHOD = (
    "manual anchored review against frozen reference claims and cited lecture units"
)
ACADEMIC_FIELDS = (
    "academically_correct",
    "answer_solution_agreement",
    "multi_part_complete",
    "blueprint_adherent",
    "citation_valid",
    "student_answer_leakage_absent",
    "genuine_duplication_absent",
    "pdf_valid",
)


def finalize(
    *,
    generation_path: Path = GENERATION,
    review_path: Path = REVIEW,
    output_path: Path = FINAL,
    policy_sha256: str = POLICY_SHA256,
) -> dict[str, Any]:
    dataset, _ = load_frozen_inputs()
    generation = json.loads(generation_path.read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    expected = [
        *[item["case_id"] for item in dataset["course_coverage_cases"]],
        *[item["case_id"] for item in dataset["full_exam_canaries"]],
    ]
    if generation.get("dataset_sha256") != DATASET_SHA256:
        raise ComparisonError("multicourse_generation_dataset_mismatch")
    if generation.get("policy_sha256") != policy_sha256:
        raise ComparisonError("multicourse_generation_policy_mismatch")
    rows = generation.get("rows")
    if not isinstance(rows, list) or [item.get("case_id") for item in rows] != expected:
        raise ComparisonError("multicourse_generation_rows_invalid")
    reviewed = _validate_review(review, expected)
    merged: list[dict[str, Any]] = []
    for row in rows:
        academic = reviewed[row["case_id"]]
        item = dict(row)
        item["academic_review"] = {
            field: academic[field] for field in ACADEMIC_FIELDS
        }
        item["soft_warning_codes"] = academic["soft_warning_codes"]
        item["academic_failure_codes"] = academic["failure_codes"]
        item["joint_hard_valid_and_academic"] = bool(
            row.get("strict_hard_valid") and academic["academically_correct"]
        )
        merged.append(item)

    count = len(merged)
    accepted = [row for row in merged if row.get("strict_hard_valid")]
    coverage = [row for row in merged if row.get("case_group") == "course_coverage"]
    full = [row for row in merged if row.get("case_group") == "full_exam"]
    accounting = generation.get("accounting") or {}

    def rate(numerator: int, denominator: int = count) -> float:
        return round(numerator / denominator, 4) if denominator else 0.0

    metrics = {
        "case_count": count,
        "course_isolation_accuracy": rate(
            sum(bool(row.get("course_isolated")) for row in coverage), len(coverage)
        ),
        "strict_hard_validation_rate": rate(
            sum(bool(row.get("strict_hard_valid")) for row in merged)
        ),
        "academic_correctness_rate": rate(
            sum(row["academic_review"]["academically_correct"] for row in merged)
        ),
        "joint_hard_valid_and_academic_rate": rate(
            sum(row["joint_hard_valid_and_academic"] for row in merged)
        ),
        "citation_validity_rate_among_accepted": rate(
            sum(row["academic_review"]["citation_valid"] for row in accepted),
            len(accepted),
        ),
        "answer_solution_agreement_rate_among_accepted": rate(
            sum(
                row["academic_review"]["answer_solution_agreement"]
                for row in accepted
            ),
            len(accepted),
        ),
        "multi_part_completeness_rate_among_accepted": rate(
            sum(row["academic_review"]["multi_part_complete"] for row in accepted),
            len(accepted),
        ),
        "blueprint_adherence_rate": rate(
            sum(row["academic_review"]["blueprint_adherent"] for row in merged)
        ),
        "question_count_accuracy": rate(
            sum(bool(row.get("question_count_accurate")) for row in full), len(full)
        ),
        "marks_accuracy": rate(
            sum(bool(row.get("marks_accurate")) for row in full), len(full)
        ),
        "student_answer_leakage_rate": rate(
            sum(
                not row["academic_review"]["student_answer_leakage_absent"]
                for row in merged
            )
        ),
        "genuine_duplication_rate": rate(
            sum(
                not row["academic_review"]["genuine_duplication_absent"]
                for row in merged
            )
        ),
        "soft_warning_rate": rate(
            sum(bool(row["soft_warning_codes"]) for row in merged)
        ),
        "provider_failure_rate": rate(
            sum(row.get("status") == "failed" for row in merged)
        ),
        "repair_rate": rate(
            sum(int(row.get("semantic_repairs") or 0) > 0 for row in merged)
        ),
        "retry_rate": rate(
            sum(int(row.get("technical_retries") or 0) > 0 for row in merged)
        ),
        "pdf_validity_rate": rate(
            sum(row["academic_review"]["pdf_valid"] for row in merged)
        ),
        **accounting,
    }
    signals = next((row for row in full if row.get("course") == "Signals and Systems"), None)
    deep = next((row for row in full if row.get("course") == "Deep Learning"), None)
    gate = {
        "all_11_courses_isolated": metrics["course_isolation_accuracy"] == 1.0,
        "citation_validity_100_percent": metrics[
            "citation_validity_rate_among_accepted"
        ]
        == 1.0,
        "academic_correctness_at_least_85_percent": metrics[
            "academic_correctness_rate"
        ]
        >= 0.85,
        "hard_structural_validity_at_least_85_percent": metrics[
            "strict_hard_validation_rate"
        ]
        >= 0.85,
        "joint_rate_at_least_80_percent": metrics[
            "joint_hard_valid_and_academic_rate"
        ]
        >= 0.8,
        "full_exam_counts_and_marks_exact": bool(
            len(full) == 2
            and all(
                row.get("question_count_accurate") and row.get("marks_accurate")
                for row in full
            )
        ),
        "full_exam_student_pdfs_have_no_answers": bool(
            len(full) == 2
            and all(
                row.get("strict_hard_valid")
                and row["academic_review"]["pdf_valid"]
                and row["academic_review"]["student_answer_leakage_absent"]
                for row in full
            )
        ),
        "signals_anti_copy_passes": bool(
            signals and signals.get("signals_anti_copy_valid")
        ),
        "deep_learning_has_no_historical_style_claim": bool(
            deep and not deep.get("historical_style_claim")
        ),
        "other_courses_have_no_historical_style_claim": all(
            not row.get("historical_style_claim")
            for row in merged
            if row.get("course") != "Signals and Systems"
        ),
        "no_partial_artifacts": all(
            not row.get("partial_artifact_persisted") for row in merged
        ),
        "provider_failure_rate_at_most_5_percent": metrics[
            "provider_failure_rate"
        ]
        <= 0.05,
        "cost_below_two_usd": float(metrics.get("estimated_cost_usd") or 0.0)
        < MAX_TOTAL_COST_USD,
        "stable_regressions_passed": review.get("stable_regressions_passed") is True,
    }
    result = {
        "schema_version": "1.0-final",
        "evaluation_id": generation["evaluation_id"],
        "provider": generation["provider"],
        "model": generation["model"],
        "reasoning_effort": generation["reasoning_effort"],
        "metrics": metrics,
        "gate": gate,
        "passed": all(gate.values()),
        "cases": merged,
        "feature_default_enabled": False,
    }
    atomic_write_json(output_path, result)
    return result


def _validate_review(
    review: dict[str, Any], expected: list[str]
) -> dict[str, dict[str, Any]]:
    if review.get("review_method") != REVIEW_METHOD:
        raise ComparisonError("multicourse_review_method_invalid")
    rows = review.get("cases")
    if not isinstance(rows, list) or [row.get("case_id") for row in rows] != expected:
        raise ComparisonError("multicourse_review_rows_invalid")
    for row in rows:
        if any(not isinstance(row.get(field), bool) for field in ACADEMIC_FIELDS):
            raise ComparisonError("multicourse_review_field_invalid")
        if not isinstance(row.get("soft_warning_codes"), list):
            raise ComparisonError("multicourse_review_field_invalid")
        if not isinstance(row.get("failure_codes"), list):
            raise ComparisonError("multicourse_review_field_invalid")
    return {row["case_id"]: row for row in rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=Path, default=GENERATION)
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--output", type=Path, default=FINAL)
    args = parser.parse_args()
    result = finalize(
        generation_path=args.generation,
        review_path=args.review,
        output_path=args.output,
    )
    print(json.dumps({"passed": result["passed"], "metrics": result["metrics"], "gate": result["gate"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
