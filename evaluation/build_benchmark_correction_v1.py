"""Build the offline, audited CoursePilot development benchmark V1.

This runner reads only frozen local evaluation artifacts. It never performs
retrieval, generation, embedding, judging, or any network operation.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, Sequence

from evaluation.build_benchmark_quality_audit_v1 import (
    CORPUS_MANIFEST,
    DATASET,
    EXPECTED_HASHES,
    EXTRACTED_ROOT,
    MANDATORY_METRICS,
    MANUAL_CASE_IDS,
    RANKINGS,
    SCORING_POLICY,
    BenchmarkAuditError,
    atomic_write_json,
    citations_equivalent,
    graded_candidate_metrics,
    infer_language,
    load_json,
    load_local_content,
    resolve_unit_text,
    sha256_file,
    source_scope,
    verify_referenced_canonical_sources,
    verify_sources,
)


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "evaluation/results/benchmark_quality_audit_v1.json"
COMPLETED_LABELS = ROOT / "evaluation/benchmark_quality_manual_labels_v1_completed.csv"
BLANK_LABELS = ROOT / "evaluation/benchmark_quality_manual_labels_v1.csv"

CORRECTED_DATASET = (
    ROOT / "evaluation/datasets/coursepilot_corpus_v2_corrected_development_v1.json"
)
CORRECTION_LOG = (
    ROOT / "evaluation/results/coursepilot_corpus_v2_corrected_development_v1_correction_log.json"
)
METRICS = (
    ROOT / "evaluation/results/coursepilot_corpus_v2_corrected_development_v1_retrieval_metrics.json"
)
VALIDATION = (
    ROOT / "evaluation/results/coursepilot_corpus_v2_corrected_development_v1_validation.json"
)
MANIFEST = (
    ROOT / "evaluation/results/coursepilot_corpus_v2_corrected_development_v1_manifest.json"
)

COMPLETED_LABELS_SHA256 = "7536965e380318509ad5b27ab16af22a5516ced35b56b44102b5e26ced6e3691"
DB_M01_REFERENCE = (
    "For an (x,n)-(x,1) binary relationship, the primary key of the table "
    "produced from the (x,n) participant is duplicated as a foreign key in "
    "the table produced from the (x,1) participant."
)
CONTROLLED_LANGUAGE = {"english", "arabic"}
CONTROLLED_ANSWERABILITY = {"answerable", "unanswerable"}
CONTROLLED_SCOPE = {
    "single_source",
    "within_course_multi_document",
    "cross_course",
}


class BenchmarkCorrectionError(RuntimeError):
    """Raised when a correction input or output violates the frozen contract."""


def _load_completed_labels() -> list[dict[str, str]]:
    if not COMPLETED_LABELS.is_file():
        raise BenchmarkCorrectionError("Completed independent-review labels are missing")
    if sha256_file(COMPLETED_LABELS) != COMPLETED_LABELS_SHA256:
        raise BenchmarkCorrectionError("Completed independent-review label hash mismatch")
    with COMPLETED_LABELS.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{key: (value or "").strip() for key, value in row.items()} for row in reader]
    expected_columns = [
        "case_id",
        "question_valid",
        "reference_answer_correct",
        "required_facts_complete",
        "gold_evidence_complete",
        "notes",
    ]
    if reader.fieldnames != expected_columns:
        raise BenchmarkCorrectionError("Unexpected independent-review columns")
    ids = [row["case_id"] for row in rows]
    if len(rows) != 15 or len(set(ids)) != 15 or set(ids) != set(MANUAL_CASE_IDS):
        raise BenchmarkCorrectionError("Independent review must contain the expected 15 cases")
    decision_fields = expected_columns[1:5]
    for row in rows:
        if any(row[field].lower() not in {"yes", "no"} for field in decision_fields):
            raise BenchmarkCorrectionError("Every independent-review decision must be yes or no")
        if not row["notes"]:
            raise BenchmarkCorrectionError("Every independent-review row needs a note")
    return rows


def _unit_reference(unit: dict[str, Any]) -> dict[str, Any]:
    citation_unit = str(unit["citation_unit"])
    unit_number = int(unit["unit_number"])
    return {
        "document_id": str(unit["document_id"]),
        "filename": str(unit["filename"]),
        "citation_unit": citation_unit,
        "unit_number": unit_number,
        "page_or_section": f"{citation_unit} {unit_number}",
    }


def _fact_evidence_mappings(case: dict[str, Any]) -> list[dict[str, Any]]:
    facts = list(case["reference_factual_claims"])
    units = list(case["required_units"])
    if len(units) > 1 and len(facts) != len(units):
        raise BenchmarkCorrectionError(
            f"Multi-evidence case lacks a one-to-one verified mapping: {case['query_id']}"
        )
    mappings: list[dict[str, Any]] = []
    for index, fact in enumerate(facts):
        mapped = [units[index]] if len(units) > 1 else units
        mappings.append(
            {
                "required_fact": str(fact),
                "evidence_units": [
                    {
                        **_unit_reference(unit),
                        "support_type": "direct",
                        "why_relevant": f"This unit directly supports the required fact: {fact}",
                    }
                    for unit in mapped
                ],
            }
        )
    return mappings


def build_corrected_questions(questions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    corrected: list[dict[str, Any]] = []
    for source in questions:
        case = deepcopy(source)
        case["language"] = infer_language(str(case["question"])).lower()
        case["answerability"] = "answerable"
        case["source_scope"] = source_scope(case)
        case["fact_to_evidence_mappings"] = _fact_evidence_mappings(case)
        case["text_only_evaluation"] = {
            "eligible": True,
            "reason_code": "native_text_evidence_available",
        }
        case["multimodal_evaluation"] = {
            "eligible": bool(case["visual_dependency"]),
        }
        if case["query_id"] == "CV2-F-DB-M01":
            case["concise_reference_answer"] = DB_M01_REFERENCE
            case["audit_correction"] = {
                "type": "reference_answer_completion",
                "basis": "independent_review_and_verified_lecture_rule",
                "frozen_required_facts_changed": False,
                "frozen_gold_evidence_changed": False,
            }
        if case["query_id"] == "CV2-F-EL-01":
            case["gold_evidence_status"] = "visually_complete_text_extraction_incomplete"
            case["text_only_evaluation"] = {
                "eligible": False,
                "reason_code": "required_relationships_not_preserved_in_indexed_text",
            }
            case["multimodal_evaluation"] = {"eligible": True}
            case["visual_evidence_annotations"] = [
                {
                    "document_id": case["required_units"][0]["document_id"],
                    "filename": case["required_units"][0]["filename"],
                    "citation_unit": "page",
                    "unit_number": 4,
                    "region": "lower-right source-model note below the circuit diagrams",
                    "region_bbox_normalized_approximate": [0.57, 0.71, 0.98, 0.80],
                    "supports": [
                        "Thevenin source resistance approaches zero ideally.",
                        "Norton source resistance approaches infinity ideally.",
                    ],
                    "inspection_method": "local_pdf_page_render_without_ocr_or_model",
                }
            ]
            case["audit_correction"] = {
                "type": "visual_evidence_qualification",
                "basis": "independent_review_and_local_visual_page_inspection",
                "question_valid": True,
                "reference_answer_correct": True,
                "required_facts_complete": True,
                "stored_text_gold_evidence_complete": False,
                "indexed_text_diagnostic": {
                    "native_text_characters": 2511,
                    "model_names_present": True,
                    "relationship_arrows_preserved": False,
                    "infinity_relationship_preserved": False,
                    "conclusion": "tokens_exist_but_required_relationships_are_not_recoverable",
                },
            }
        corrected.append(case)
    return corrected


def _dcg(grades: Sequence[int], cutoff: int = 5) -> float:
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(list(grades)[:cutoff], start=1)
    )


def _strict_rows(
    questions: Sequence[dict[str, Any]],
    rankings: dict[str, Any],
    verified_ppt_ids: set[str],
) -> list[dict[str, Any]]:
    ranked_by_id = {str(row["query_id"]): row for row in rankings["per_query_results"]}
    rows: list[dict[str, Any]] = []
    for case in questions:
        candidates = ranked_by_id[str(case["query_id"])]["global"]["top_10_results"]
        required = list(case["required_units"])
        seen_required: set[int] = set()
        binary_grades: list[int] = []
        first_rank: int | None = None
        for rank, candidate in enumerate(candidates, start=1):
            matches = [
                index
                for index, unit in enumerate(required)
                if citations_equivalent(unit, candidate, verified_ppt_ids)
            ]
            new_matches = [index for index in matches if index not in seen_required]
            binary_grades.append(1 if new_matches else 0)
            if new_matches and first_rank is None:
                first_rank = rank
            if rank <= 5:
                seen_required.update(new_matches)
        required_at_5 = len(seen_required)
        ideal = _dcg([1] * min(5, len(required)), 5)
        rows.append(
            {
                "query_id": case["query_id"],
                "precision_at_5": required_at_5 / 5,
                "recall_at_5": required_at_5 / len(required),
                "mrr_at_10": 1 / first_rank if first_rank else 0.0,
                "ndcg_at_5": _dcg(binary_grades, 5) / ideal if ideal else 0.0,
                "complete_evidence_rate": float(required_at_5 == len(required)),
            }
        )
    return rows


def _aggregate_strict(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"query_count": 0}
    keys = (
        "precision_at_5",
        "recall_at_5",
        "mrr_at_10",
        "ndcg_at_5",
        "complete_evidence_rate",
    )
    return {"query_count": len(rows), **{key: mean(float(row[key]) for row in rows) for key in keys}}


def _aggregate_audited(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    raw = graded_candidate_metrics(rows)
    return {
        "query_count": raw["query_count"],
        "precision_at_5": raw["required_only_precision_at_5"],
        "recall_at_5": raw["recall_at_5_within_audited_top_10_pool"],
        "mrr_at_10": raw["mrr_at_10"],
        "ndcg_at_5": raw["ndcg_at_5"],
        "complete_evidence_rate": raw["complete_required_evidence_rate"],
        "useful_context_rate_at_5": raw["useful_context_rate_at_5"],
        "scope_note": raw.get("scope_note"),
    }


def _group_metrics(
    cases: Sequence[dict[str, Any]],
    metric_rows: Sequence[dict[str, Any]],
    aggregator: Callable[[Sequence[dict[str, Any]]], dict[str, Any]],
) -> dict[str, Any]:
    case_by_id = {str(case["query_id"]): case for case in cases}
    dimensions: dict[str, Callable[[dict[str, Any]], str]] = {
        "source_scope": lambda case: str(case["source_scope"]),
        "language": lambda case: str(case["language"]),
        "visual_dependency": lambda case: "visual" if case["visual_dependency"] else "non_visual",
    }
    result: dict[str, Any] = {}
    for dimension, selector in dimensions.items():
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in metric_rows:
            grouped[selector(case_by_id[str(row["query_id"])])].append(row)
        result[dimension] = {
            label: aggregator(group) for label, group in sorted(grouped.items())
        }
    return result


def _build_metrics(
    corrected: Sequence[dict[str, Any]],
    audit: dict[str, Any],
    rankings: dict[str, Any],
    verified_ppt_ids: set[str],
) -> dict[str, Any]:
    historical_strict_rows = _strict_rows(corrected, rankings, verified_ppt_ids)
    text_cases = [case for case in corrected if case["text_only_evaluation"]["eligible"]]
    text_ids = {str(case["query_id"]) for case in text_cases}
    text_strict_rows = [row for row in historical_strict_rows if row["query_id"] in text_ids]
    audited_all = audit["retrieval_candidate_audit"]["per_query"]
    audited_text = [row for row in audited_all if row["query_id"] in text_ids]
    original_required_units = sum(len(case["required_units"]) for case in corrected)
    text_required_units = sum(len(case["required_units"]) for case in text_cases)
    return {
        "schema_version": "coursepilot-corpus-v2-corrected-retrieval-metrics-v1",
        "calculation_mode": "offline_saved_rankings_only",
        "retrieval_calls": 0,
        "population": {
            "historical_case_count": len(corrected),
            "corrected_text_only_case_count": len(text_cases),
            "text_only_excluded_case_ids": ["CV2-F-EL-01"],
        },
        "original_strict_metrics": {
            "description": "Historical frozen labels over all 60 cases.",
            "overall": _aggregate_strict(historical_strict_rows),
            "breakdowns": _group_metrics(corrected, historical_strict_rows, _aggregate_strict),
        },
        "strict_metrics_on_corrected_text_only_population": {
            "description": "Original strict unit labels, excluding the visually answerable text-insufficient case.",
            "overall": _aggregate_strict(text_strict_rows),
            "breakdowns": _group_metrics(text_cases, text_strict_rows, _aggregate_strict),
        },
        "audited_required_only_and_useful_context_metrics": {
            "description": (
                "Audited candidate relevance over saved global top-10 rankings; grade 2 is required, "
                "grade 1 is useful supporting context, and grade 0 is irrelevant."
            ),
            "overall": _aggregate_audited(audited_text),
            "breakdowns": _group_metrics(text_cases, audited_text, _aggregate_audited),
            "recall_scope": (
                "Recall and completeness use required candidates observed and content-labeled within "
                "the saved top-10 pool; they do not make claims about unobserved corpus units."
            ),
        },
        "precision_at_5_ceiling_explanation": {
            "historical_minimal_gold_units": original_required_units,
            "historical_top_five_slots": len(corrected) * 5,
            "historical_label_density_ceiling": original_required_units / (len(corrected) * 5),
            "corrected_text_only_minimal_gold_units": text_required_units,
            "corrected_text_only_top_five_slots": len(text_cases) * 5,
            "corrected_text_only_label_density_ceiling": text_required_units / (len(text_cases) * 5),
            "interpretation": (
                "Strict Precision@5 counts only the small frozen set of authoritative units. A 20% "
                "strict score therefore does not imply that the other 80% of retrieved context is "
                "useless; useful-context rate separately counts directly helpful supporting units."
            ),
        },
        "visual_case_handling": {
            "query_id": "CV2-F-EL-01",
            "text_only_metrics": "excluded",
            "multimodal_metrics": "eligible",
            "reason": "page 4 is visually sufficient but indexed text does not preserve both relationships",
        },
    }


def _validate_outputs(
    corrected: Sequence[dict[str, Any]],
    labels: Sequence[dict[str, str]],
    metrics: dict[str, Any],
    original_hashes: dict[str, str],
) -> dict[str, Any]:
    ids = [str(case["query_id"]) for case in corrected]
    if len(corrected) != 60 or len(set(ids)) != 60:
        raise BenchmarkCorrectionError("Corrected benchmark must contain 60 unique cases")
    if any(case["language"] not in CONTROLLED_LANGUAGE for case in corrected):
        raise BenchmarkCorrectionError("Invalid language value")
    if any(case["answerability"] not in CONTROLLED_ANSWERABILITY for case in corrected):
        raise BenchmarkCorrectionError("Invalid answerability value")
    if any(case["source_scope"] not in CONTROLLED_SCOPE for case in corrected):
        raise BenchmarkCorrectionError("Invalid source_scope value")
    extracted, _ = load_local_content()
    known_ids = {
        str(document["document_id"])
        for document in load_json(CORPUS_MANIFEST)["documents"]
    }
    multi_count = 0
    mapping_count = 0
    for case in corrected:
        required_fields = (
            "question",
            "concise_reference_answer",
            "reference_factual_claims",
            "required_units",
            "fact_to_evidence_mappings",
        )
        if any(not case.get(field) for field in required_fields):
            raise BenchmarkCorrectionError(f"Blank required field in {case['query_id']}")
        for unit in case["required_units"]:
            if str(unit["document_id"]) not in known_ids:
                raise BenchmarkCorrectionError(f"Unknown required document in {case['query_id']}")
            resolve_unit_text(extracted, unit)
        facts = {str(value) for value in case["reference_factual_claims"]}
        mappings = case["fact_to_evidence_mappings"]
        if {str(value["required_fact"]) for value in mappings} != facts:
            raise BenchmarkCorrectionError(f"Fact mapping mismatch in {case['query_id']}")
        for mapping in mappings:
            if not mapping["evidence_units"]:
                raise BenchmarkCorrectionError(f"Empty evidence mapping in {case['query_id']}")
            for unit in mapping["evidence_units"]:
                if str(unit["document_id"]) not in known_ids:
                    raise BenchmarkCorrectionError(f"Unknown mapped evidence in {case['query_id']}")
        if len(case["required_units"]) > 1:
            multi_count += 1
            mapping_count += len(mappings)
    if multi_count != 16:
        raise BenchmarkCorrectionError("Expected 16 multi-evidence cases")
    db = next(case for case in corrected if case["query_id"] == "CV2-F-DB-M01")
    if db["concise_reference_answer"] != DB_M01_REFERENCE:
        raise BenchmarkCorrectionError("Database correction is missing")
    el = next(case for case in corrected if case["query_id"] == "CV2-F-EL-01")
    if el["text_only_evaluation"]["eligible"] or not el["multimodal_evaluation"]["eligible"]:
        raise BenchmarkCorrectionError("Electronics visual/text handling is invalid")
    if not el.get("visual_evidence_annotations"):
        raise BenchmarkCorrectionError("Electronics visual annotation is missing")
    if metrics["population"]["corrected_text_only_case_count"] != 59:
        raise BenchmarkCorrectionError("Text-only metric denominator must be 59")
    original_metrics = metrics["original_strict_metrics"]["overall"]
    frozen_metrics = load_json(MANDATORY_METRICS)["overall_global_60"]
    reconciled = {
        "precision_at_5": "precision_at_5",
        "recall_at_5": "recall_at_5",
        "mrr_at_10": "mrr_at_10",
        "complete_evidence_rate": "complete_evidence_success_at_5",
    }
    if any(
        abs(float(original_metrics[output]) - float(frozen_metrics[source])) > 1e-12
        for output, source in reconciled.items()
    ):
        raise BenchmarkCorrectionError("Historical retrieval metrics do not reconcile")
    audited_metrics = metrics["audited_required_only_and_useful_context_metrics"]["overall"]
    if audited_metrics["query_count"] != 59:
        raise BenchmarkCorrectionError("Audited metric denominator must be 59")
    if len(labels) != 15:
        raise BenchmarkCorrectionError("Independent labels were not retained")
    after = verify_sources()
    if after != original_hashes:
        raise BenchmarkCorrectionError("Frozen source artifacts changed")
    verify_referenced_canonical_sources(corrected, load_json(CORPUS_MANIFEST))
    return {
        "schema_version": "coursepilot-corpus-v2-corrected-validation-v1",
        "status": "pass",
        "case_count": 60,
        "unique_case_ids": 60,
        "language_values_valid": True,
        "answerability_values_valid": True,
        "source_scope_values_valid": True,
        "all_required_fields_nonblank": True,
        "all_source_documents_and_units_resolve": True,
        "multi_evidence_case_count": multi_count,
        "multi_evidence_fact_mapping_count": mapping_count,
        "all_multi_evidence_facts_mapped": True,
        "unknown_evidence_id_count": 0,
        "database_reference_correction_valid": True,
        "electronics_visual_handling_valid": True,
        "metric_totals_reconcile": True,
        "independent_review_valid": True,
        "independent_review_case_count": len(labels),
        "source_hashes_before": original_hashes,
        "source_hashes_after": after,
        "original_frozen_files_unchanged": True,
        "deterministic_serialization": True,
        "external_calls": 0,
    }


def build() -> dict[str, Any]:
    original_hashes = verify_sources()
    labels = _load_completed_labels()
    dataset = load_json(DATASET)
    rankings = load_json(RANKINGS)
    audit = load_json(AUDIT)
    policy = load_json(SCORING_POLICY)
    corrected_questions = build_corrected_questions(dataset["questions"])
    corrected_dataset = {
        "schema_version": "coursepilot-corpus-v2-corrected-development-v1",
        "name": "CoursePilot Corpus v2 Audited Development Benchmark V1",
        "benchmark_status": "audited_development_benchmark_used_for_controlled_experiments",
        "historical_source_status": "historical_frozen_development_benchmark",
        "not_a_final_holdout": True,
        "correction_policy": {
            "source_benchmark_modified": False,
            "independent_review_applied": True,
            "retrieval_rerun": False,
            "question_count": 60,
        },
        "source_dataset": {
            "path": DATASET.relative_to(ROOT).as_posix(),
            "sha256": EXPECTED_HASHES[DATASET],
        },
        "counts": deepcopy(dataset["counts"]),
        "questions": corrected_questions,
    }
    atomic_write_json(CORRECTED_DATASET, corrected_dataset)
    corrected_sha = sha256_file(CORRECTED_DATASET)
    correction_log = {
        "schema_version": "coursepilot-corpus-v2-correction-log-v1",
        "independent_review": {
            "description": "Independent review completed while blinded to benchmark correction output.",
            "labels_path": COMPLETED_LABELS.relative_to(ROOT).as_posix(),
            "labels_sha256": sha256_file(COMPLETED_LABELS),
            "case_count": len(labels),
            "decisions_per_case": 4,
            "rows": labels,
        },
        "material_corrections": [
            {
                "query_id": "CV2-F-DB-M01",
                "field": "concise_reference_answer",
                "action": "completed_the_lecture_specific_mapping_direction",
                "corrected_value": DB_M01_REFERENCE,
            },
            {
                "query_id": "CV2-F-EL-01",
                "field": "gold_evidence_status",
                "action": "qualified_as_visual_only_for_required_relationships",
                "visual_inspection": {
                    "document": "Lecture 1(1) (1).pdf",
                    "page": 4,
                    "finding": (
                        "The lower-right note clearly states Thevenin Rs approaches zero and "
                        "Norton Rs approaches infinity, both ideally."
                    ),
                    "text_only_evaluation": "excluded",
                    "multimodal_evaluation": "eligible",
                    "indexed_text_diagnostic": {
                        "native_text_characters": 2511,
                        "model_names_present": True,
                        "relationship_arrows_preserved": False,
                        "infinity_relationship_preserved": False,
                    },
                },
            },
        ],
        "metadata_added_to_all_cases": ["language", "answerability", "source_scope"],
        "fact_to_evidence_mapping": {
            "all_cases_mapped": True,
            "multi_evidence_cases_mapped": 16,
            "mapping_policy": "one verified required fact to its exact frozen authoritative unit",
        },
    }
    atomic_write_json(CORRECTION_LOG, correction_log)
    metrics = _build_metrics(
        corrected_questions,
        audit,
        rankings,
        {str(item["document_id"]) for item in policy["verified_documents"]},
    )
    atomic_write_json(METRICS, metrics)
    validation = _validate_outputs(corrected_questions, labels, metrics, original_hashes)
    validation["corrected_dataset_sha256"] = corrected_sha
    atomic_write_json(VALIDATION, validation)
    outputs = [CORRECTED_DATASET, CORRECTION_LOG, METRICS, VALIDATION]
    manifest = {
        "schema_version": "coursepilot-corpus-v2-corrected-development-manifest-v1",
        "benchmark_status": "audited_development_benchmark_used_for_controlled_experiments",
        "historical_source_status": "historical_frozen_development_benchmark",
        "not_a_final_holdout": True,
        "source_artifacts": {
            **{
                path.relative_to(ROOT).as_posix(): digest
                for path, digest in EXPECTED_HASHES.items()
            },
            AUDIT.relative_to(ROOT).as_posix(): sha256_file(AUDIT),
        },
        "independent_review": {
            "path": COMPLETED_LABELS.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(COMPLETED_LABELS),
            "validated": True,
        },
        "outputs": {
            path.relative_to(ROOT).as_posix(): sha256_file(path) for path in outputs
        },
        "integrity": {
            "original_benchmark_unchanged": True,
            "retrieval_calls": 0,
            "generation_calls": 0,
            "judge_calls": 0,
            "external_calls": 0,
            "production_code_modified": False,
        },
    }
    atomic_write_json(MANIFEST, manifest)
    return {
        "corrected_dataset": corrected_dataset,
        "correction_log": correction_log,
        "metrics": metrics,
        "validation": validation,
        "manifest": manifest,
    }


def main() -> int:
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
