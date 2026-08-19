"""Compute mandatory retrieval metrics from frozen saved rankings only.

This runner performs no retrieval and imports no application/model clients. It
validates every frozen input hash before scoring the stored top-10 rankings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = ROOT / "evaluation/results/mandatory_evaluation_audit.json"
DEFAULT_PLAN = ROOT / "docs/evaluation_execution_plan.md"
DEFAULT_DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
DEFAULT_RANKINGS = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline.json"
DEFAULT_SCORED = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline_scored.json"
DEFAULT_POLICY = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_scoring_policy.json"
DEFAULT_METRICS_OUTPUT = ROOT / "evaluation/results/coursepilot_v2_mandatory_retrieval_metrics.json"
DEFAULT_COMPARISONS_OUTPUT = ROOT / "evaluation/results/coursepilot_v2_configuration_comparisons.json"

EXPECTED_HASHES = {
    "audit": "5de5cd9160dfe867743ca273cba7c91aa000a1f26437e9bc47ceec0417ba9671",
    "plan": "d1cca4a347ac4b3915843d6e80e1242ad014f1c61d683c209e4a6bea3af3809f",
    "dataset": "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
    "rankings": "e34dd1e4434a9897da5bde1e06bc9fa30f5d183d2d4d5916b1b8459557c9d2b0",
    "scored": "fbe5e24d341851686226b4eb049ad64341b93471a6a45133f46a00a57a57d6b8",
    "policy": "303fcab9bcb2b44de0016913778ff74b6383cad604fa122d3cd786a78e185a0b",
}
CUTOFFS = (3, 5)


class MandatoryRetrievalMetricsError(RuntimeError):
    """Raised when frozen inputs or stored rankings are unsafe to score."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> str:
    if not path.is_file():
        raise MandatoryRetrievalMetricsError(f"Missing frozen input: {path.name}")
    actual = sha256_file(path)
    if actual != expected:
        raise MandatoryRetrievalMetricsError(
            f"Frozen input hash mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MandatoryRetrievalMetricsError(
            f"Malformed JSON input: {path.name}"
        ) from exc
    if not isinstance(value, dict):
        raise MandatoryRetrievalMetricsError(f"Expected JSON object: {path.name}")
    return value


def _unit_identity(unit: dict[str, Any]) -> tuple[str, str, int]:
    try:
        return (
            str(unit["document_id"]),
            str(unit["citation_unit"]),
            int(unit["unit_number"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise MandatoryRetrievalMetricsError("Malformed citation unit metadata") from exc


def _deduplicate_expected(units: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for unit in units:
        identity = _unit_identity(unit)
        if identity not in seen:
            seen.add(identity)
            unique.append(unit)
    return unique


def citations_equivalent(
    expected: dict[str, Any],
    retrieved: dict[str, Any],
    verified_normalized_ppt_ids: set[str],
) -> bool:
    """Apply exact relevance plus the one frozen page-to-slide equivalence."""
    expected_id, expected_kind, expected_number = _unit_identity(expected)
    retrieved_id, retrieved_kind, retrieved_number = _unit_identity(retrieved)
    if expected_id != retrieved_id or expected_number != retrieved_number:
        return False
    if expected_kind == retrieved_kind:
        return True
    return bool(
        expected_id in verified_normalized_ppt_ids
        and expected_kind == "page"
        and retrieved_kind == "slide"
    )


def _validated_verified_ids(policy: dict[str, Any]) -> set[str]:
    if policy.get("strict_default") is not True:
        raise MandatoryRetrievalMetricsError("Scoring policy is not strict by default")
    ids: set[str] = set()
    for record in policy.get("verified_documents", []):
        if not (
            record.get("original_extension") == ".ppt"
            and record.get("conversion_status") == "success"
            and record.get("slide_page_count_match") is True
            and isinstance(record.get("source_slide_count"), int)
            and record.get("source_slide_count") == record.get("normalized_page_count")
        ):
            raise MandatoryRetrievalMetricsError(
                "Unverified document found in provenance equivalence policy"
            )
        document_id = str(record.get("document_id", ""))
        if not document_id or document_id in ids:
            raise MandatoryRetrievalMetricsError(
                "Missing or duplicate document in provenance policy"
            )
        ids.add(document_id)
    return ids


def score_ranking(
    *,
    required_units: Sequence[dict[str, Any]],
    retrieved: Sequence[dict[str, Any]],
    verified_normalized_ppt_ids: set[str],
    cutoff: int,
) -> dict[str, Any]:
    """Score one ranking while giving each required unit credit at most once."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    expected = _deduplicate_expected(required_units)
    claimed: set[int] = set()
    relevant_count = 0
    duplicate_relevant_results = 0

    for result in list(retrieved)[:cutoff]:
        all_matches = [
            index
            for index, unit in enumerate(expected)
            if citations_equivalent(unit, result, verified_normalized_ppt_ids)
        ]
        fresh = next((index for index in all_matches if index not in claimed), None)
        if fresh is not None:
            claimed.add(fresh)
            relevant_count += 1
        elif all_matches:
            duplicate_relevant_results += 1

    required_count = len(expected)
    precision = relevant_count / cutoff
    recall = relevant_count / required_count if required_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "cutoff": cutoff,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "required_evidence_count": required_count,
        "retrieved_relevant_unique_count": relevant_count,
        "retrieved_result_count": min(cutoff, len(retrieved)),
        "duplicate_relevant_result_count": duplicate_relevant_results,
        "complete_evidence_success": bool(required_count and relevant_count == required_count),
    }


def reciprocal_rank(
    required_units: Sequence[dict[str, Any]],
    retrieved: Sequence[dict[str, Any]],
    verified_normalized_ppt_ids: set[str],
    limit: int = 10,
) -> float:
    expected = _deduplicate_expected(required_units)
    for rank, result in enumerate(list(retrieved)[:limit], start=1):
        if any(
            citations_equivalent(unit, result, verified_normalized_ppt_ids)
            for unit in expected
        ):
            return 1.0 / rank
    return 0.0


def _source_scope(case: dict[str, Any]) -> str:
    if case["cross_course"]:
        return "cross_course"
    if case["multi_document"]:
        return "within_course_multi_document"
    return "single_source"


def _validate_rankings(
    dataset: dict[str, Any], rankings: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    questions = dataset.get("questions")
    saved_rows = rankings.get("per_query_results")
    if not isinstance(questions, list) or len(questions) != 60:
        raise MandatoryRetrievalMetricsError("Frozen dataset must contain exactly 60 questions")
    if not isinstance(saved_rows, list) or len(saved_rows) != 60:
        raise MandatoryRetrievalMetricsError("Saved rankings must contain exactly 60 rows")

    question_ids = [str(row.get("query_id", "")) for row in questions]
    result_ids = [str(row.get("query_id", "")) for row in saved_rows]
    if len(set(question_ids)) != 60 or len(set(result_ids)) != 60:
        raise MandatoryRetrievalMetricsError("Duplicate or missing query IDs")
    if set(question_ids) != set(result_ids):
        raise MandatoryRetrievalMetricsError("Dataset/ranking query IDs do not match")

    by_id = {str(row["query_id"]): row for row in saved_rows}
    for case in questions:
        required = case.get("required_units")
        if not isinstance(required, list) or not required:
            raise MandatoryRetrievalMetricsError(
                f"Question {case.get('query_id')} has no authoritative units"
            )
        _deduplicate_expected(required)
        saved = by_id[str(case["query_id"])]
        for condition in ("global", "course_scoped"):
            value = saved.get(condition)
            if condition == "course_scoped" and case.get("cross_course"):
                if value is not None:
                    raise MandatoryRetrievalMetricsError(
                        "Cross-course question unexpectedly has scoped rankings"
                    )
                continue
            if not isinstance(value, dict):
                raise MandatoryRetrievalMetricsError(
                    f"Missing {condition} ranking for {case['query_id']}"
                )
            results = value.get("top_10_results")
            if not isinstance(results, list) or len(results) > 10:
                raise MandatoryRetrievalMetricsError(
                    f"Malformed top-10 ranking for {case['query_id']}"
                )
            ranks = [item.get("rank") for item in results]
            if ranks != list(range(1, len(results) + 1)):
                raise MandatoryRetrievalMetricsError(
                    f"Non-contiguous ranks for {case['query_id']}"
                )
            for item in results:
                _unit_identity(item)
    return questions, by_id


def _evaluate_row(
    case: dict[str, Any],
    saved_condition: dict[str, Any],
    condition: str,
    verified_ids: set[str],
) -> dict[str, Any]:
    retrieved = saved_condition["top_10_results"]
    expected_courses = list(case["expected_courses"])
    expected_course_keys = {str(course).casefold() for course in expected_courses}
    top_five = retrieved[:5]
    wrong_course_count = sum(
        1
        for result in top_five
        if str(result.get("course", "")).casefold() not in expected_course_keys
    )
    purity = (
        sum(
            1
            for result in top_five
            if str(result.get("course", "")).casefold() in expected_course_keys
        )
        / len(top_five)
        if top_five
        else 0.0
    )
    return {
        "query_id": case["query_id"],
        "condition": condition,
        "expected_courses": expected_courses,
        "question_type": case["question_type"],
        "difficulty": case["difficulty"],
        "source_scope": _source_scope(case),
        "visual_dependency": bool(case["visual_dependency"]),
        "at_3": score_ranking(
            required_units=case["required_units"],
            retrieved=retrieved,
            verified_normalized_ppt_ids=verified_ids,
            cutoff=3,
        ),
        "at_5": score_ranking(
            required_units=case["required_units"],
            retrieved=retrieved,
            verified_normalized_ppt_ids=verified_ids,
            cutoff=5,
        ),
        "reciprocal_rank_at_10": reciprocal_rank(
            case["required_units"], retrieved, verified_ids, 10
        ),
        "course_purity_at_5": purity,
        "wrong_course_result_count_at_5": wrong_course_count,
        "latency_seconds": float(saved_condition.get("latency_seconds", 0.0)),
        "top_10_safe_metadata": [
            {
                "rank": result["rank"],
                "course": result.get("course"),
                "document_id": result["document_id"],
                "citation_unit": result["citation_unit"],
                "unit_number": int(result["unit_number"]),
            }
            for result in retrieved
        ],
    }


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "query_count": 0,
            "precision_at_3": 0.0,
            "precision_at_5": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "f1_at_3": 0.0,
            "f1_at_5": 0.0,
            "mrr_at_10": 0.0,
            "complete_evidence_success_at_3": 0.0,
            "complete_evidence_success_at_5": 0.0,
            "average_retrieved_results_at_3": 0.0,
            "average_retrieved_results_at_5": 0.0,
            "course_purity_at_5": 0.0,
            "wrong_course_result_count_at_5": 0,
            "mean_latency_seconds": 0.0,
            "total_required_evidence": 0,
            "micro_precision_at_3": 0.0,
            "micro_precision_at_5": 0.0,
            "micro_recall_at_3": 0.0,
            "micro_recall_at_5": 0.0,
            "micro_f1_at_3": 0.0,
            "micro_f1_at_5": 0.0,
        }

    result: dict[str, Any] = {"query_count": len(rows)}
    total_required = sum(row["at_3"]["required_evidence_count"] for row in rows)
    result["total_required_evidence"] = total_required
    for cutoff in CUTOFFS:
        key = f"at_{cutoff}"
        result[f"precision_at_{cutoff}"] = mean(row[key]["precision"] for row in rows)
        result[f"recall_at_{cutoff}"] = mean(row[key]["recall"] for row in rows)
        result[f"f1_at_{cutoff}"] = mean(row[key]["f1"] for row in rows)
        result[f"complete_evidence_success_at_{cutoff}"] = mean(
            float(row[key]["complete_evidence_success"]) for row in rows
        )
        result[f"average_retrieved_results_at_{cutoff}"] = mean(
            row[key]["retrieved_result_count"] for row in rows
        )
        result[f"total_unique_relevant_retrieved_at_{cutoff}"] = sum(
            row[key]["retrieved_relevant_unique_count"] for row in rows
        )
        result[f"total_duplicate_relevant_results_at_{cutoff}"] = sum(
            row[key]["duplicate_relevant_result_count"] for row in rows
        )
        total_retrieved_relevant = result[f"total_unique_relevant_retrieved_at_{cutoff}"]
        micro_precision = total_retrieved_relevant / (len(rows) * cutoff)
        micro_recall = (
            total_retrieved_relevant / total_required if total_required else 0.0
        )
        result[f"micro_precision_at_{cutoff}"] = micro_precision
        result[f"micro_recall_at_{cutoff}"] = micro_recall
        result[f"micro_f1_at_{cutoff}"] = (
            2 * micro_precision * micro_recall / (micro_precision + micro_recall)
            if micro_precision + micro_recall
            else 0.0
        )
    result["mrr_at_10"] = mean(row["reciprocal_rank_at_10"] for row in rows)
    result["course_purity_at_5"] = mean(row["course_purity_at_5"] for row in rows)
    result["wrong_course_result_count_at_5"] = sum(
        row["wrong_course_result_count_at_5"] for row in rows
    )
    result["mean_latency_seconds"] = mean(row["latency_seconds"] for row in rows)
    return result


def _group_breakdowns(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}

    courses: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for course in row["expected_courses"]:
            courses[course].append(row)
    result["by_course"] = {
        key: aggregate(value) for key, value in sorted(courses.items())
    }

    for field in ("source_scope", "question_type", "difficulty"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row[field])].append(row)
        result[f"by_{field}"] = {
            key: aggregate(value) for key, value in sorted(groups.items())
        }

    visual_groups = {
        "visual_dependent": [row for row in rows if row["visual_dependency"]],
        "non_visual": [row for row in rows if not row["visual_dependency"]],
    }
    result["by_visual_dependency"] = {
        key: aggregate(value) for key, value in visual_groups.items()
    }
    return result


def _failure_entry(row: dict[str, Any], metric: str) -> dict[str, Any]:
    at_five = row["at_5"]
    expected_count = at_five["required_evidence_count"]
    relevant_count = at_five["retrieved_relevant_unique_count"]
    top_five = row["top_10_safe_metadata"][:5]
    expected_courses = {str(course).casefold() for course in row["expected_courses"]}
    wrong_course = sum(
        1
        for item in top_five
        if str(item["course"]).casefold() not in expected_courses
    )
    expected_document_in_top_ten = any(
        item["document_id"]
        in {
            unit["document_id"]
            for unit in row.get("required_units_for_diagnosis", [])
        }
        for item in row["top_10_safe_metadata"]
    )

    if row["source_scope"] != "single_source" and relevant_count < expected_count:
        diagnosis = (
            f"Stored top five recovered {relevant_count}/{expected_count} unique required "
            "units; this is a multi-document coverage limitation."
        )
    elif wrong_course:
        diagnosis = (
            f"{wrong_course} of the stored top-five results came from outside the expected "
            "course set, reducing precision."
        )
    elif expected_document_in_top_ten and relevant_count < expected_count:
        diagnosis = (
            "The expected document appears in the stored top ten, but the authoritative unit "
            "is missing from the top five; this is unit-level ranking/chunk coverage failure."
        )
    elif row["visual_dependency"] and relevant_count < expected_count:
        diagnosis = (
            "Visual-dependent authoritative evidence is absent from the top five. The saved "
            "ranking alone cannot distinguish extraction loss from semantic ranking failure."
        )
    elif relevant_count < expected_count:
        diagnosis = (
            "The authoritative unit is absent from the stored top five; saved rankings alone "
            "cannot distinguish semantic mismatch from chunking/extraction limitations."
        )
    else:
        diagnosis = "Required evidence was recovered; low precision is due to additional non-relevant units."
    return {
        "query_id": row["query_id"],
        "metric": metric,
        "expected_courses": row["expected_courses"],
        "category": row["question_type"],
        "source_scope": row["source_scope"],
        "visual_dependency": row["visual_dependency"],
        "expected_evidence_count": expected_count,
        "retrieved_relevant_count_at_5": relevant_count,
        "precision_at_5": at_five["precision"],
        "recall_at_5": at_five["recall"],
        "reciprocal_rank_at_10": row["reciprocal_rank_at_10"],
        "diagnosis": diagnosis,
    }


def _lowest(
    rows: Sequence[dict[str, Any]], metric: str, limit: int = 10
) -> list[dict[str, Any]]:
    accessors = {
        "precision_at_5": lambda row: row["at_5"]["precision"],
        "recall_at_5": lambda row: row["at_5"]["recall"],
        "reciprocal_rank_at_10": lambda row: row["reciprocal_rank_at_10"],
        "multi_document_coverage_at_5": lambda row: row["at_5"]["recall"],
    }
    selected = list(rows)
    if metric == "multi_document_coverage_at_5":
        selected = [row for row in selected if row["source_scope"] != "single_source"]
    selected.sort(key=lambda row: (accessors[metric](row), row["query_id"]))
    return [_failure_entry(row, metric) for row in selected[:limit]]


def _paired_counts(
    global_rows: Sequence[dict[str, Any]], scoped_rows: Sequence[dict[str, Any]], metric: str
) -> dict[str, int]:
    scoped = {row["query_id"]: row for row in scoped_rows}
    wins = ties = losses = 0
    for global_row in global_rows:
        scoped_row = scoped[global_row["query_id"]]
        if metric.startswith("at_3."):
            global_value = global_row["at_3"][metric.split(".")[1]]
            scoped_value = scoped_row["at_3"][metric.split(".")[1]]
        elif metric.startswith("at_5."):
            global_value = global_row["at_5"][metric.split(".")[1]]
            scoped_value = scoped_row["at_5"][metric.split(".")[1]]
        else:
            global_value = global_row[metric]
            scoped_value = scoped_row[metric]
        if scoped_value > global_value:
            wins += 1
        elif scoped_value < global_value:
            losses += 1
        else:
            ties += 1
    return {"course_filtered_wins": wins, "ties": ties, "course_filtered_losses": losses}


def _metric_deltas(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    keys = (
        "precision_at_3",
        "precision_at_5",
        "recall_at_3",
        "recall_at_5",
        "f1_at_3",
        "f1_at_5",
        "mrr_at_10",
        "course_purity_at_5",
        "mean_latency_seconds",
    )
    return {key: after[key] - before[key] for key in keys}


def build_outputs(
    dataset: dict[str, Any],
    rankings: dict[str, Any],
    policy: dict[str, Any],
    input_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    questions, saved_by_id = _validate_rankings(dataset, rankings)
    verified_ids = _validated_verified_ids(policy)

    global_rows: list[dict[str, Any]] = []
    scoped_rows: list[dict[str, Any]] = []
    for case in questions:
        saved = saved_by_id[str(case["query_id"])]
        global_row = _evaluate_row(case, saved["global"], "global", verified_ids)
        global_row["required_units_for_diagnosis"] = case["required_units"]
        global_rows.append(global_row)
        if not case["cross_course"]:
            scoped_row = _evaluate_row(
                case, saved["course_scoped"], "course_scoped", verified_ids
            )
            scoped_row["required_units_for_diagnosis"] = case["required_units"]
            scoped_rows.append(scoped_row)

    safe_global_rows = [
        {key: value for key, value in row.items() if key != "required_units_for_diagnosis"}
        for row in global_rows
    ]
    safe_scoped_rows = [
        {key: value for key, value in row.items() if key != "required_units_for_diagnosis"}
        for row in scoped_rows
    ]

    metrics = {
        "schema_version": "1.0",
        "purpose": "Mandatory Phase 4B offline unit-level retrieval metrics",
        "execution": {
            "mode": "offline_saved_rankings_only",
            "retrieval_calls": 0,
            "model_calls": 0,
            "external_calls": 0,
            "deterministic": True,
        },
        "input_hashes": input_hashes,
        "metric_policy": {
            "relevance": "Unique exact authoritative document/unit matches plus only the frozen verified page-to-slide equivalence.",
            "precision_denominator": "K for every query; missing returned ranks count as non-relevant.",
            "recall_denominator": "Number of unique required authoritative units for that query.",
            "aggregation": "Macro mean over every applicable query; zero scores are retained.",
            "micro_metrics": "Also reported from total unique relevant hits divided by total K slots or total required units; this preserves the earlier Corpus v2 aggregate-recall denominator.",
            "duplicates": "A required unit receives credit at most once; duplicate chunks/units do not increase precision or recall.",
            "zero_relevant_evidence": "Returns precision=recall=F1=MRR=0 without division failure; the frozen benchmark itself has no such row.",
            "cross_course": "Included in global metrics and cross-course breakdown; excluded from course-scoped paired comparison.",
            "mrr_limit": 10,
            "ndcg": "not_applicable_no_reranked_condition_or_graded_relevance",
        },
        "overall_global_60": aggregate(global_rows),
        "course_scoped_55": aggregate(scoped_rows),
        "breakdowns": {
            "global": _group_breakdowns(global_rows),
            "course_scoped": _group_breakdowns(scoped_rows),
        },
        "failure_diagnosis": {
            "lowest_precision_at_5": _lowest(global_rows, "precision_at_5"),
            "lowest_recall_at_5": _lowest(global_rows, "recall_at_5"),
            "lowest_reciprocal_rank": _lowest(global_rows, "reciprocal_rank_at_10"),
            "lowest_multi_document_coverage_at_5": _lowest(
                global_rows, "multi_document_coverage_at_5"
            ),
        },
        "per_query": {"global": safe_global_rows, "course_scoped": safe_scoped_rows},
    }

    global_metrics = aggregate(global_rows)
    k3_f1 = global_metrics["f1_at_3"]
    k5_f1 = global_metrics["f1_at_5"]
    if k5_f1 > k3_f1:
        k_winner = "K=5"
    elif k3_f1 > k5_f1:
        k_winner = "K=3"
    else:
        k_winner = "tie"

    global_paired = [row for row in global_rows if row["source_scope"] != "cross_course"]
    global_paired_metrics = aggregate(global_paired)
    scoped_metrics = aggregate(scoped_rows)

    per_course_comparison: dict[str, Any] = {}
    for course in sorted({row["expected_courses"][0] for row in scoped_rows}):
        global_course = [row for row in global_paired if row["expected_courses"] == [course]]
        scoped_course = [row for row in scoped_rows if row["expected_courses"] == [course]]
        before = aggregate(global_course)
        after = aggregate(scoped_course)
        per_course_comparison[course] = {
            "global": before,
            "course_filtered": after,
            "delta_course_filtered_minus_global": _metric_deltas(before, after),
        }

    comparisons = {
        "schema_version": "1.0",
        "purpose": "Mandatory Phase 4B controlled retrieval configuration comparisons",
        "input_hashes": input_hashes,
        "k_3_vs_k_5": {
            "population": "same 60 global saved rankings",
            "controlled_variable": "ranking cutoff only",
            "k_3": {
                "precision": global_metrics["precision_at_3"],
                "recall": global_metrics["recall_at_3"],
                "f1": global_metrics["f1_at_3"],
                "micro_precision": global_metrics["micro_precision_at_3"],
                "micro_recall": global_metrics["micro_recall_at_3"],
                "micro_f1": global_metrics["micro_f1_at_3"],
                "complete_evidence_success": global_metrics[
                    "complete_evidence_success_at_3"
                ],
                "average_retrieved_results": global_metrics[
                    "average_retrieved_results_at_3"
                ],
            },
            "k_5": {
                "precision": global_metrics["precision_at_5"],
                "recall": global_metrics["recall_at_5"],
                "f1": global_metrics["f1_at_5"],
                "micro_precision": global_metrics["micro_precision_at_5"],
                "micro_recall": global_metrics["micro_recall_at_5"],
                "micro_f1": global_metrics["micro_f1_at_5"],
                "complete_evidence_success": global_metrics[
                    "complete_evidence_success_at_5"
                ],
                "average_retrieved_results": global_metrics[
                    "average_retrieved_results_at_5"
                ],
            },
            "delta_k5_minus_k3": {
                "precision": global_metrics["precision_at_5"]
                - global_metrics["precision_at_3"],
                "recall": global_metrics["recall_at_5"]
                - global_metrics["recall_at_3"],
                "f1": global_metrics["f1_at_5"] - global_metrics["f1_at_3"],
                "micro_precision": global_metrics["micro_precision_at_5"]
                - global_metrics["micro_precision_at_3"],
                "micro_recall": global_metrics["micro_recall_at_5"]
                - global_metrics["micro_recall_at_3"],
                "micro_f1": global_metrics["micro_f1_at_5"]
                - global_metrics["micro_f1_at_3"],
                "complete_evidence_success": global_metrics[
                    "complete_evidence_success_at_5"
                ]
                - global_metrics["complete_evidence_success_at_3"],
                "average_retrieved_results": global_metrics[
                    "average_retrieved_results_at_5"
                ]
                - global_metrics["average_retrieved_results_at_3"],
            },
            "winner_by_macro_f1": k_winner,
            "recommended_coursepilot_cutoff": "K=5",
            "recommendation_reason": "K=5 recovers more required evidence and more complete evidence sets. CoursePilot prioritizes grounded coverage within its existing five-citation limit; K=3 remains more precise and has the higher macro F1.",
            "latency_or_cost_difference": None,
            "latency_note": "K=3 and K=5 are prefixes of the same saved top-10 call; no cutoff-specific latency or cost was measured.",
        },
        "global_vs_course_filtered": {
            "population": "same 55 non-cross-course questions",
            "cross_course_excluded": 5,
            "controlled_variable": "authoritative course metadata filter only",
            "global": global_paired_metrics,
            "course_filtered": scoped_metrics,
            "delta_course_filtered_minus_global": _metric_deltas(
                global_paired_metrics, scoped_metrics
            ),
            "wrong_course_result_count_delta": scoped_metrics[
                "wrong_course_result_count_at_5"
            ]
            - global_paired_metrics["wrong_course_result_count_at_5"],
            "paired_outcomes": {
                "precision_at_3": _paired_counts(
                    global_paired, scoped_rows, "at_3.precision"
                ),
                "precision_at_5": _paired_counts(
                    global_paired, scoped_rows, "at_5.precision"
                ),
                "recall_at_3": _paired_counts(global_paired, scoped_rows, "at_3.recall"),
                "recall_at_5": _paired_counts(global_paired, scoped_rows, "at_5.recall"),
                "f1_at_3": _paired_counts(global_paired, scoped_rows, "at_3.f1"),
                "f1_at_5": _paired_counts(global_paired, scoped_rows, "at_5.f1"),
                "mrr_at_10": _paired_counts(
                    global_paired, scoped_rows, "reciprocal_rank_at_10"
                ),
            },
            "per_course": per_course_comparison,
            "winner": "course_filtered"
            if scoped_metrics["f1_at_5"] > global_paired_metrics["f1_at_5"]
            else "global"
            if scoped_metrics["f1_at_5"] < global_paired_metrics["f1_at_5"]
            else "tie",
        },
        "ndcg": {
            "applicable": False,
            "reason": "The saved baseline has no reranked condition and no graded relevance labels."
        },
    }
    return metrics, comparisons


def _canonical_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(_canonical_bytes(value))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--rankings", type=Path, default=DEFAULT_RANKINGS)
    parser.add_argument("--scored", type=Path, default=DEFAULT_SCORED)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS_OUTPUT)
    parser.add_argument(
        "--comparisons-output", type=Path, default=DEFAULT_COMPARISONS_OUTPUT
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = {
        "audit": args.audit,
        "plan": args.plan,
        "dataset": args.dataset,
        "rankings": args.rankings,
        "scored": args.scored,
        "policy": args.policy,
    }
    input_hashes = {
        name: verify_sha256(path, EXPECTED_HASHES[name]) for name, path in paths.items()
    }

    audit = _load_json(args.audit)
    recorded = audit.get("frozen_artifact_hashes_verified_during_audit", {})
    required_recorded = {
        "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json": EXPECTED_HASHES[
            "dataset"
        ],
        "evaluation/results/coursepilot_corpus_v2_retrieval_baseline.json": EXPECTED_HASHES[
            "rankings"
        ],
        "evaluation/results/coursepilot_corpus_v2_retrieval_baseline_scored.json": EXPECTED_HASHES[
            "scored"
        ],
        "evaluation/results/coursepilot_corpus_v2_retrieval_scoring_policy.json": EXPECTED_HASHES[
            "policy"
        ],
    }
    if any(recorded.get(path) != digest for path, digest in required_recorded.items()):
        raise MandatoryRetrievalMetricsError(
            "Mandatory audit does not record the required frozen input hashes"
        )

    dataset = _load_json(args.dataset)
    rankings = _load_json(args.rankings)
    _load_json(args.scored)  # Hash/schema readability check; no rescoring input mutation.
    policy = _load_json(args.policy)
    if policy.get("dataset_sha256") != EXPECTED_HASHES["dataset"]:
        raise MandatoryRetrievalMetricsError("Scoring policy dataset hash mismatch")

    metrics, comparisons = build_outputs(dataset, rankings, policy, input_hashes)
    atomic_write_json(args.metrics_output, metrics)
    atomic_write_json(args.comparisons_output, comparisons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
