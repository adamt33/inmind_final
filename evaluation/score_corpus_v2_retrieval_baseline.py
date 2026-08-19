"""Rescore saved Corpus v2 retrieval output with frozen provenance equivalence."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

if __package__:
    from evaluation.run_corpus_v2_retrieval_baseline import (
        _aggregate,
        _evaluate_condition,
        _failure_record,
        _grouped_breakdown,
    )
else:
    from run_corpus_v2_retrieval_baseline import (
        _aggregate,
        _evaluate_condition,
        _failure_record,
        _grouped_breakdown,
    )

DATASET_SHA256 = (
    "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b"
)
BASELINE_SHA256 = (
    "e34dd1e4434a9897da5bde1e06bc9fa30f5d183d2d4d5916b1b8459557c9d2b0"
)
CUTOFFS = (1, 3, 5, 10)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_legacy_ppt_record(record: dict[str, Any]) -> bool:
    """Return whether provenance proves slide N equals normalized PDF page N."""
    return bool(
        str(record.get("original_extension", "")).casefold() == ".ppt"
        and record.get("conversion_status") == "success"
        and record.get("source_hash_unchanged") is True
        and record.get("pdf_readable") is True
        and record.get("slide_page_count_match") is True
        and isinstance(record.get("source_slide_count"), int)
        and record.get("source_slide_count") > 0
        and record.get("source_slide_count") == record.get("pdf_page_count")
        and bool(record.get("original_sha256"))
        and bool(record.get("normalized_pdf_sha256"))
    )


def citations_equivalent(
    expected: dict[str, Any],
    retrieved: dict[str, Any],
    verified_documents: dict[str, dict[str, Any]],
) -> bool:
    """Match strictly, except for verified legacy-PPT page-to-slide provenance."""
    if str(expected.get("document_id")) != str(retrieved.get("document_id")):
        return False
    if int(expected.get("unit_number", 0)) != int(
        retrieved.get("unit_number", 0)
    ):
        return False
    expected_unit = str(expected.get("citation_unit", ""))
    retrieved_unit = str(retrieved.get("citation_unit", ""))
    if expected_unit == retrieved_unit:
        return True
    document_id = str(expected.get("document_id"))
    provenance = verified_documents.get(document_id)
    return bool(
        expected_unit == "page"
        and retrieved_unit == "slide"
        and provenance is not None
        and verified_legacy_ppt_record(provenance)
    )


def build_verified_documents(
    dataset: dict[str, Any], normalization_manifest: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Map benchmark document IDs to exact verified conversion provenance."""
    normalized_records: dict[tuple[str, str], dict[str, Any]] = {}
    for record in normalization_manifest.get("records", []):
        if not verified_legacy_ppt_record(record):
            continue
        key = (
            str(record["course"]).casefold(),
            Path(str(record["normalized_relative_path"])).name.casefold(),
        )
        if key in normalized_records:
            raise ValueError("Duplicate verified normalization provenance")
        normalized_records[key] = record

    verified: dict[str, dict[str, Any]] = {}
    for case in dataset.get("questions", []):
        for unit in case.get("required_units", []):
            key = (
                str(unit.get("source_course", unit.get("course", ""))).casefold(),
                str(unit.get("filename", "")).casefold(),
            )
            record = normalized_records.get(key)
            if record is None:
                continue
            document_id = str(unit["document_id"])
            previous = verified.get(document_id)
            if previous is not None and previous != record:
                raise ValueError("Document ID maps to conflicting provenance")
            verified[document_id] = record
    return verified


def build_policy(
    *,
    dataset_sha256: str,
    normalization_manifest_sha256: str,
    verified_documents: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    documents = []
    for document_id, record in sorted(verified_documents.items()):
        documents.append(
            {
                "document_id": document_id,
                "course": record["course"],
                "original_relative_path": record["original_relative_path"],
                "normalized_relative_path": record["normalized_relative_path"],
                "original_extension": record["original_extension"],
                "original_sha256": record["original_sha256"],
                "normalized_pdf_sha256": record["normalized_pdf_sha256"],
                "source_slide_count": record["source_slide_count"],
                "normalized_page_count": record["pdf_page_count"],
                "slide_page_count_match": record["slide_page_count_match"],
                "conversion_status": record["conversion_status"],
            }
        )
    return {
        "schema_version": 1,
        "policy_name": "coursepilot_corpus_v2_provenance_aware_unit_scoring",
        "dataset_sha256": dataset_sha256,
        "normalization_manifest_sha256": normalization_manifest_sha256,
        "strict_default": True,
        "equivalence_rule": {
            "scope": "verified normalized legacy PPT-to-PDF documents only",
            "requirements": [
                "same document_id",
                "same integer unit number N",
                "benchmark citation_unit is page",
                "retrieved citation_unit is slide",
                "original extension is .ppt",
                "conversion status is success",
                "source hash remained unchanged",
                "normalized PDF is readable",
                "source slide count equals normalized PDF page count",
            ],
            "equivalent_pair": {"benchmark": "page N", "candidate": "slide N"},
            "does_not_apply_to": [
                "native PDFs",
                "native PPTX files",
                "different document IDs",
                "different unit numbers",
                "unverified or failed conversions",
                "fuzzy citation matches",
            ],
        },
        "verified_documents": documents,
    }


def _normalized_case(
    case: dict[str, Any], verified_documents: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    normalized = copy.deepcopy(case)
    applied = []
    for unit in normalized["required_units"]:
        document_id = str(unit["document_id"])
        provenance = verified_documents.get(document_id)
        if (
            unit.get("citation_unit") == "page"
            and provenance is not None
            and verified_legacy_ppt_record(provenance)
        ):
            applied.append(
                {
                    "document_id": document_id,
                    "filename": unit["filename"],
                    "unit_number": int(unit["unit_number"]),
                    "raw_citation_unit": "page",
                    "official_citation_unit": "slide",
                }
            )
            unit["citation_unit"] = "slide"
    return normalized, applied


def _with_group_fields(
    result: dict[str, Any], case: dict[str, Any]
) -> dict[str, Any]:
    result.update(
        {
            "query_id": case["query_id"],
            "expected_courses": case["expected_courses"],
            "difficulty": case["difficulty"],
            "question_type": case["question_type"],
            "source_scope": (
                "cross_course"
                if case["cross_course"]
                else "within_course_multi_document"
                if case["multi_document"]
                else "single_source"
            ),
            "visual_dependency": case["visual_dependency"],
        }
    )
    return result


def _rescore_condition(
    case: dict[str, Any], saved: dict[str, Any]
) -> dict[str, Any]:
    return _with_group_fields(
        _evaluate_condition(
            case=case,
            condition=saved["condition"],
            matches=saved["top_10_results"],
            embedding_latency=float(saved["embedding_latency_seconds"]),
            search_latency=float(saved["search_latency_seconds"]),
        ),
        case,
    )


def _course_selection(
    global_records: list[dict[str, Any]], scoped_records: list[dict[str, Any]]
) -> dict[str, Any]:
    global_single_course = [r for r in global_records if len(r["expected_courses"]) == 1]
    global_single = [r for r in global_single_course if r["source_scope"] == "single_source"]
    scoped_single = [r for r in scoped_records if r["source_scope"] == "single_source"]
    global_metrics = _aggregate(global_single)
    scoped_metrics = _aggregate(scoped_single)
    global_single_metrics = global_metrics["single_source"]
    scoped_single_metrics = scoped_metrics["single_source"]
    return {
        "comparison_population": "44 single-source questions with one authoritative course",
        "global": global_single_metrics,
        "course_scoped": scoped_single_metrics,
        "absolute_change": {
            f"strict_unit_hit_at_{cutoff}": scoped_single_metrics[
                "strict_required_unit_hit_at"
            ][str(cutoff)]
            - global_single_metrics["strict_required_unit_hit_at"][str(cutoff)]
            for cutoff in (1, 3, 5)
        }
        | {
            "mrr_at_10": scoped_single_metrics["mrr_at_10"]
            - global_single_metrics["mrr_at_10"],
            "wrong_course_results_at_5": scoped_metrics[
                "wrong_course_result_count_at_5"
            ]
            - global_metrics["wrong_course_result_count_at_5"],
        },
        "within_course_multi_document": {
            "global": _aggregate(
                [
                    r
                    for r in global_single_course
                    if r["source_scope"] == "within_course_multi_document"
                ]
            ).get("multi_document"),
            "course_scoped": _aggregate(
                [
                    r
                    for r in scoped_records
                    if r["source_scope"] == "within_course_multi_document"
                ]
            ).get("multi_document"),
        },
    }


def rescore_saved_baseline(
    dataset: dict[str, Any],
    baseline: dict[str, Any],
    verified_documents: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cases = {case["query_id"]: case for case in dataset["questions"]}
    records: dict[str, list[dict[str, Any]]] = {"global": [], "course_scoped": []}
    per_query = []
    affected_queries: dict[str, list[dict[str, Any]]] = {}
    for saved_row in baseline["per_query_results"]:
        case = cases[saved_row["query_id"]]
        normalized_case, applied = _normalized_case(case, verified_documents)
        official_global = _rescore_condition(normalized_case, saved_row["global"])
        records["global"].append(official_global)
        official_scoped = None
        if saved_row.get("course_scoped") is not None:
            official_scoped = _rescore_condition(
                normalized_case, saved_row["course_scoped"]
            )
            records["course_scoped"].append(official_scoped)
        if applied:
            affected_queries[case["query_id"]] = applied
        per_query.append(
            {
                "query_id": case["query_id"],
                "equivalence_eligible_units": applied,
                "raw_frozen_label": {
                    "global": saved_row["global"],
                    "course_scoped": saved_row.get("course_scoped"),
                },
                "provenance_normalized_official": {
                    "global": official_global,
                    "course_scoped": official_scoped,
                },
            }
        )

    metrics = {condition: _aggregate(values) for condition, values in records.items()}
    breakdowns = {
        condition: {
            "by_course": _grouped_breakdown(values, "expected_courses"),
            "by_difficulty": _grouped_breakdown(values, "difficulty"),
            "by_question_type": _grouped_breakdown(values, "question_type"),
            "by_source_scope": _grouped_breakdown(values, "source_scope"),
            "by_visual_dependency": _grouped_breakdown(values, "visual_dependency"),
        }
        for condition, values in records.items()
    }
    scoped_by_id = {r["query_id"]: r for r in records["course_scoped"]}
    failures = []
    for condition, condition_records in records.items():
        for result in condition_records:
            if not result["metrics_at_k"]["5"]["all_required_units_recovered"]:
                failures.append(
                    _failure_record(
                        case=_normalized_case(cases[result["query_id"]], verified_documents)[0],
                        result=result,
                        scoped_result=(
                            scoped_by_id.get(result["query_id"])
                            if condition == "global"
                            else None
                        ),
                    )
                )
    return {
        "metrics_by_condition": metrics,
        "breakdowns": breakdowns,
        "course_selection_analysis": _course_selection(
            records["global"], records["course_scoped"]
        ),
        "failure_analysis": failures,
        "affected_queries": [
            {"query_id": query_id, "equivalence_eligible_units": units}
            for query_id, units in sorted(affected_queries.items())
        ],
        "per_query_results": per_query,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--expected-dataset-sha256", required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--expected-baseline-sha256", required=True)
    parser.add_argument("--normalization-manifest", type=Path, required=True)
    parser.add_argument("--policy-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_sha = sha256_file(args.dataset)
    baseline_sha = sha256_file(args.baseline)
    normalization_sha = sha256_file(args.normalization_manifest)
    if args.expected_dataset_sha256 != DATASET_SHA256 or dataset_sha != DATASET_SHA256:
        raise RuntimeError("Frozen dataset SHA-256 mismatch")
    if args.expected_baseline_sha256 != BASELINE_SHA256 or baseline_sha != BASELINE_SHA256:
        raise RuntimeError("Frozen baseline SHA-256 mismatch")
    if args.policy_output.exists() or args.output.exists():
        raise RuntimeError("Refusing to overwrite an existing scoring artifact")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    normalization = json.loads(
        args.normalization_manifest.read_text(encoding="utf-8")
    )
    verified_documents = build_verified_documents(dataset, normalization)
    policy = build_policy(
        dataset_sha256=dataset_sha,
        normalization_manifest_sha256=normalization_sha,
        verified_documents=verified_documents,
    )
    args.policy_output.parent.mkdir(parents=True, exist_ok=True)
    args.policy_output.write_text(
        json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    policy_sha = sha256_file(args.policy_output)

    official = rescore_saved_baseline(dataset, baseline, verified_documents)
    artifact = {
        "schema_version": 1,
        "purpose": "Provenance-normalized official scoring of the saved Corpus v2 retrieval baseline.",
        "source_artifacts": {
            "dataset_path": args.dataset.as_posix(),
            "dataset_sha256": dataset_sha,
            "baseline_path": args.baseline.as_posix(),
            "baseline_sha256": baseline_sha,
            "normalization_manifest_path": args.normalization_manifest.as_posix(),
            "normalization_manifest_sha256": normalization_sha,
            "scoring_policy_path": args.policy_output.as_posix(),
            "scoring_policy_sha256": policy_sha,
        },
        "retrieval_calls": 0,
        "model_calls": 0,
        "raw_frozen_label": {
            "metrics_by_condition": baseline["metrics_by_condition"],
            "breakdowns": baseline["breakdowns"],
            "course_selection_analysis": baseline["course_selection_analysis"],
            "failure_analysis": baseline["failure_analysis"],
        },
        "provenance_normalized_official": official,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Policy SHA-256: {policy_sha}")
    print(f"Affected queries: {len(official['affected_queries'])}")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
