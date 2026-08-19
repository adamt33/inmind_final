"""Rescore the saved development retrieval with one useful-evidence Precision@5.

This is an offline, versioned relevance-label correction. It never calls
retrieval, embeddings, Qdrant, or a model, and it never mutates frozen inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_corrected_development_v1.json"
SAVED_RANKINGS = ROOT / "evaluation/results/hybrid_bm25_v1_cases.json"
SOURCE_AUDIT = ROOT / "evaluation/results/benchmark_quality_audit_v1.json"
LOCALIZATION = ROOT / "evaluation/results/retrieval_failure_localization_v1_hybrid_comparison.json"
LABELS_OUTPUT = ROOT / "evaluation/results/coursepilot_corpus_v2_development_relevance_v2_labels.json"
METRICS_OUTPUT = ROOT / "evaluation/results/coursepilot_corpus_v2_development_precision_v2.json"

EXPECTED_DATASET_SHA256 = "006085cb718bd4a935170a7bce5506a7c729f0b4ef855db42d97eb21602d5d77"
EXPECTED_CASES_SHA256 = "a8ef2f301945923f5eca2b9c280b1284dfcaf5d6cf4530c6b2fc1ce1cf8cff10"
EXPECTED_AUDIT_SHA256 = "21a05381993c4b9c87e0c828c8f484fb5d80110498e25be4271c76c89d41e7ce"
EXPECTED_TEXT_CASES = 59
FINAL_K = 5
EXCLUDED_CASE = "CV2-F-EL-01"

# These were the only three current dense top-five units absent from the earlier
# source-content audit. The two NumberFormat slides directly demonstrate a
# method invoked through a class name, which is necessary explanatory context
# for why Math static methods need no object. The concatenation slide does not.
COMPLETION_REVIEW: dict[tuple[str, str], tuple[str, str]] = {
    (
        "CV2-F-CP-02",
        "cp2-f8fe8f6c-9c0e-51d9-b280-049c0047c4ba:slide:0003",
    ): (
        "relevant",
        "Demonstrates a method invoked through its class name, directly supporting the static-method calling pattern.",
    ),
    (
        "CV2-F-CP-02",
        "cp2-2aaf95bc-fd4a-5eda-aadf-d303b771412d:slide:0013",
    ): (
        "relevant",
        "Demonstrates a method invoked through its class name, directly supporting the static-method calling pattern.",
    ),
    (
        "CV2-F-CP-02",
        "cp2-93a53ac8-0f91-54eb-85c7-03642dfb79e5:slide:0024",
    ): (
        "irrelevant",
        "Explains string concatenation and does not support why a class method can be called without an object.",
    ),
}


class DevelopmentPrecisionError(ValueError):
    """Raised when a frozen input or scoring invariant is violated."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def verify_inputs() -> dict[str, str]:
    expected = {
        DATASET: EXPECTED_DATASET_SHA256,
        SAVED_RANKINGS: EXPECTED_CASES_SHA256,
        SOURCE_AUDIT: EXPECTED_AUDIT_SHA256,
    }
    actual = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in expected}
    for path, required_hash in expected.items():
        if actual[path.relative_to(ROOT).as_posix()] != required_hash:
            raise DevelopmentPrecisionError(f"frozen input hash mismatch: {path.name}")
    actual[LOCALIZATION.relative_to(ROOT).as_posix()] = sha256_file(LOCALIZATION)
    return actual


def _audit_unit_coverage(audit: Mapping[str, Any]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    rows = audit["retrieval_candidate_audit"]["per_query"]
    for row in rows:
        query_id = str(row["query_id"])
        result[query_id] = {
            f"{item['document_id']}:{item['citation_unit']}:{int(item['unit_number']):04d}"
            for item in row["candidates"]
        }
    return result


def normalize_decision(
    *, query_id: str, item: Mapping[str, Any], audit_covered: bool
) -> dict[str, Any]:
    unit_id = str(item["canonical_unit_id"])
    completion = COMPLETION_REVIEW.get((query_id, unit_id))
    if completion is not None:
        label, reason = completion
        basis = "manual_completion_of_three_units_missing_from_source_audit"
    else:
        classification = str(item.get("classification") or "")
        if not audit_covered:
            raise DevelopmentPrecisionError(
                f"{query_id} has an unaudited candidate without a completion decision"
            )
        if classification in {"required", "supporting"}:
            label = "relevant"
            reason = (
                "Directly supports a required fact."
                if classification == "required"
                else "Provides source-audited explanatory context needed to answer the question."
            )
        elif classification == "irrelevant":
            label = "irrelevant"
            reason = "Does not support a required fact or necessary answer-forming context."
        else:
            raise DevelopmentPrecisionError(f"{query_id} has an unknown audited label")
        basis = "existing_source_content_audit"
    return {
        "rank": int(item["dense_rank"]),
        "canonical_unit_id": unit_id,
        "document_id": item["document_id"],
        "filename": item["filename"],
        "citation_unit": item["citation_unit"],
        "unit_number": int(item["unit_number"]),
        "relevant": label == "relevant",
        "label": label,
        "reason": reason,
        "label_basis": basis,
    }


def aggregate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    values = list(rows)
    if not values:
        return {"questions": 0}
    return {
        "questions": len(values),
        "precision_at_5": statistics.fmean(float(row["precision_at_5"]) for row in values),
        "useful_result_count": sum(int(row["useful_result_count"]) for row in values),
        "evaluated_positions": len(values) * FINAL_K,
        "returned_result_count": sum(int(row["returned_result_count"]) for row in values),
        "result_fill_rate_at_5": statistics.fmean(
            float(row["result_fill_rate_at_5"]) for row in values
        ),
    }


def build_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    source_hashes = verify_inputs()
    dataset = load_json(DATASET)
    rankings = load_json(SAVED_RANKINGS)
    audit = load_json(SOURCE_AUDIT)
    localization = load_json(LOCALIZATION)

    questions = dataset.get("questions") or dataset.get("cases")
    if not isinstance(questions, list) or len(questions) != 60:
        raise DevelopmentPrecisionError("corrected development benchmark must contain 60 cases")
    question_by_id = {str(row["query_id"]): row for row in questions}
    if len(question_by_id) != 60:
        raise DevelopmentPrecisionError("development benchmark IDs are missing or duplicated")

    rows = rankings.get("per_case_results")
    if not isinstance(rows, list) or len(rows) != EXPECTED_TEXT_CASES:
        raise DevelopmentPrecisionError("saved dense rankings must contain 59 text-eligible cases")
    if rankings.get("excluded_case", {}).get("excluded_query_id") != EXCLUDED_CASE:
        raise DevelopmentPrecisionError("the known visual text-extraction exclusion changed")

    audited_units = _audit_unit_coverage(audit)
    label_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    completion_seen: set[tuple[str, str]] = set()
    for row in rows:
        query_id = str(row["query_id"])
        if query_id in seen_ids or query_id not in question_by_id:
            raise DevelopmentPrecisionError("saved ranking IDs are unknown or duplicated")
        seen_ids.add(query_id)
        question = question_by_id[query_id]
        items = row["arms"]["dense"]["classified"]["items"]
        if len(items) > FINAL_K:
            raise DevelopmentPrecisionError(f"{query_id} contains more than five final results")
        decisions = []
        for item in items:
            unit_id = str(item["canonical_unit_id"])
            completion_key = (query_id, unit_id)
            if completion_key in COMPLETION_REVIEW:
                completion_seen.add(completion_key)
            decisions.append(
                normalize_decision(
                    query_id=query_id,
                    item=item,
                    audit_covered=unit_id in audited_units.get(query_id, set()),
                )
            )
        useful = sum(decision["relevant"] for decision in decisions)
        metadata = {
            "query_id": query_id,
            "course": question.get("primary_course") or question.get("expected_courses", [None])[0],
            "difficulty": question["difficulty"],
            "source_scope": question["source_scope"],
            "language": question["language"],
            "visual_dependency": bool(question["visual_dependency"]),
        }
        label_rows.append({**metadata, "decisions": decisions})
        metric_rows.append(
            {
                **metadata,
                "useful_result_count": useful,
                "returned_result_count": len(decisions),
                "precision_at_5": useful / FINAL_K,
                "result_fill_rate_at_5": len(decisions) / FINAL_K,
            }
        )

    if completion_seen != set(COMPLETION_REVIEW):
        raise DevelopmentPrecisionError("manual completion decisions do not match saved rankings")
    if len(seen_ids) != EXPECTED_TEXT_CASES or EXCLUDED_CASE in seen_ids:
        raise DevelopmentPrecisionError("text-only development population changed")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        groups["overall"].append(row)
        groups[f"scope:{row['source_scope']}"] .append(row)
        groups[f"language:{row['language']}"] .append(row)
        groups[f"difficulty:{row['difficulty']}"] .append(row)
        groups["visual" if row["visual_dependency"] else "non_visual"].append(row)

    labels = {
        "schema_version": "coursepilot-development-useful-evidence-labels-v2",
        "metric_name": "Precision@5",
        "relevance_rule": (
            "A returned unit is relevant when it directly supports a required fact or "
            "provides necessary definitional, explanatory, or derivational context for the answer."
        ),
        "population": {
            "integrity_cases": 60,
            "text_retrieval_eligible_cases": EXPECTED_TEXT_CASES,
            "excluded_case": EXCLUDED_CASE,
            "excluded_reason": "required visual relationships are absent from indexed text",
        },
        "source_hashes": source_hashes,
        "external_calls": 0,
        "retrieval_rerun": False,
        "cases": label_rows,
    }
    historical = localization["metrics"]["dense"]
    metrics = {
        "schema_version": "coursepilot-development-precision-v2",
        "metric_name": "Precision@5",
        "plain_language_definition": (
            "Of the five retrieval positions, how many contain evidence that genuinely helps answer the question?"
        ),
        "population": labels["population"],
        "overall": aggregate(metric_rows),
        "splits": {name: aggregate(values) for name, values in sorted(groups.items())},
        "companion_coverage_metrics_from_unchanged_saved_rankings": {
            "required_fact_recall_at_5": historical["recall_at_5"],
            "complete_evidence_rate": historical["complete_evidence_rate"],
            "mrr_at_10": historical["mrr_at_10"],
        },
        "audit_completion": {
            "returned_top_five_units": sum(len(row["decisions"]) for row in label_rows),
            "already_source_audited_units": sum(len(row["decisions"]) for row in label_rows)
            - len(COMPLETION_REVIEW),
            "manually_completed_units": len(COMPLETION_REVIEW),
            "manually_completed_relevant": sum(
                label == "relevant" for label, _reason in COMPLETION_REVIEW.values()
            ),
            "manually_completed_irrelevant": sum(
                label == "irrelevant" for label, _reason in COMPLETION_REVIEW.values()
            ),
        },
        "source_hashes": source_hashes,
        "external_calls": 0,
        "retrieval_rerun": False,
        "frozen_inputs_modified": False,
    }
    return labels, metrics


def main() -> None:
    labels, metrics = build_artifacts()
    atomic_json(LABELS_OUTPUT, labels)
    atomic_json(METRICS_OUTPUT, metrics)
    print(
        json.dumps(
            {
                "status": "completed",
                "questions": metrics["overall"]["questions"],
                "precision_at_5": metrics["overall"]["precision_at_5"],
                "useful_results": metrics["overall"]["useful_result_count"],
                "evaluated_positions": metrics["overall"]["evaluated_positions"],
                "external_calls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
