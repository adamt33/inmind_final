"""Run the frozen, plain-dense Corpus v2 formal retrieval baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from qdrant_client import QdrantClient

from app.chunking import normalize_course
from app.core.config import get_settings
from app.vector_store import (
    QUERY_PREFIX,
    collapse_to_unique_pages,
    embed_texts,
    retrieve_dense_matches,
)

EXPECTED_DATASET_SHA256 = (
    "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b"
)
EXPECTED_MANIFEST_SHA256 = (
    "51b5fc84da9fbcadbf4d31d022801c771ae9bee8c4ee59498e16eb27ffbaa598"
)
EXPECTED_COLLECTION = "coursepilot_corpus_v2_nomic"
EXPECTED_EMBEDDING_MODEL = "nomic-embed-text:latest"
INTERNAL_CANDIDATE_LIMIT = 100
EVALUATION_DEPTH = 10
CUTOFFS = (1, 3, 5, 10)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _unit_key(record: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(record.get("document_id")),
        str(record.get("citation_unit")),
        int(record.get("unit_number", 0)),
    )


def _document_key(record: dict[str, Any]) -> str:
    return str(record.get("document_id"))


def _safe_result(match: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "score": match.get("score"),
        "course": match.get("course"),
        "source_course": match.get("source_course"),
        "filename": match.get("filename"),
        "document_id": match.get("document_id"),
        "citation_unit": match.get("citation_unit"),
        "unit_number": match.get("unit_number"),
        "page_number": match.get("page_number"),
        "chunk_id": match.get("chunk_id"),
        "text_excerpt": " ".join(str(match.get("text", "")).split())[:600],
    }


def _search_unique_units(
    *,
    client: QdrantClient,
    question: str,
    query_vector: list[float],
    qdrant_path: Path,
    collection: str,
    ollama_base_url: str,
    batch_size: int,
    course: str | None,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    raw = retrieve_dense_matches(
        question=question,
        limit=INTERNAL_CANDIDATE_LIMIT,
        qdrant_path=str(qdrant_path),
        collection_name=collection,
        ollama_base_url=ollama_base_url,
        model=EXPECTED_EMBEDDING_MODEL,
        batch_size=batch_size,
        course_key=normalize_course(course) if course else None,
        query_prefix=QUERY_PREFIX,
        query_vector=query_vector,
        qdrant_client=client,
    )
    unique = collapse_to_unique_pages(raw, INTERNAL_CANDIDATE_LIMIT)
    return unique[:EVALUATION_DEPTH], time.perf_counter() - started


def _evaluate_condition(
    *,
    case: dict[str, Any],
    condition: str,
    matches: list[dict[str, Any]],
    embedding_latency: float,
    search_latency: float,
) -> dict[str, Any]:
    required_units = case["required_units"]
    required_unit_keys = [_unit_key(unit) for unit in required_units]
    required_document_ids = list(dict.fromkeys(case["expected_document_ids"]))
    required_courses = list(dict.fromkeys(case["expected_courses"]))
    unit_ranks = {
        key: next(
            (
                rank
                for rank, match in enumerate(matches, start=1)
                if _unit_key(match) == key
            ),
            None,
        )
        for key in required_unit_keys
    }
    document_ranks = {
        document_id: next(
            (
                rank
                for rank, match in enumerate(matches, start=1)
                if _document_key(match) == document_id
            ),
            None,
        )
        for document_id in required_document_ids
    }
    result_courses = [
        normalize_course(str(match.get("course", ""))) for match in matches
    ]
    expected_course_keys = {normalize_course(course) for course in required_courses}
    metrics_at_k: dict[str, Any] = {}
    for cutoff in CUTOFFS:
        recovered_units = sum(
            rank is not None and rank <= cutoff for rank in unit_ranks.values()
        )
        recovered_documents = sum(
            rank is not None and rank <= cutoff for rank in document_ranks.values()
        )
        represented_courses = {
            course_key for course_key in result_courses[:cutoff] if course_key
        }
        recovered_courses = len(expected_course_keys & represented_courses)
        metrics_at_k[str(cutoff)] = {
            "required_unit_count": len(required_unit_keys),
            "required_units_recovered": recovered_units,
            "required_unit_coverage": recovered_units / len(required_unit_keys),
            "all_required_units_recovered": recovered_units
            == len(required_unit_keys),
            "required_document_count": len(required_document_ids),
            "required_documents_recovered": recovered_documents,
            "required_document_coverage": recovered_documents
            / len(required_document_ids),
            "all_required_documents_recovered": recovered_documents
            == len(required_document_ids),
            "required_course_count": len(expected_course_keys),
            "required_courses_recovered": recovered_courses,
            "required_course_coverage": recovered_courses
            / len(expected_course_keys),
            "all_required_courses_represented": recovered_courses
            == len(expected_course_keys),
        }
    top_five = matches[:5]
    correct_course_results = sum(
        normalize_course(str(match.get("course", ""))) in expected_course_keys
        for match in top_five
    )
    wrong_course_results = len(top_five) - correct_course_results
    first_unit_rank = min(
        (rank for rank in unit_ranks.values() if rank is not None),
        default=None,
    )
    first_document_rank = min(
        (rank for rank in document_ranks.values() if rank is not None),
        default=None,
    )
    expected_unit_ranks = []
    for unit, key in zip(required_units, required_unit_keys, strict=True):
        expected_unit_ranks.append(
            {
                **unit,
                "rank_within_10": unit_ranks[key],
            }
        )
    expected_document_ranks = []
    for document_id, filename in zip(
        required_document_ids,
        case["expected_filenames"],
        strict=True,
    ):
        expected_document_ranks.append(
            {
                "document_id": document_id,
                "filename": filename,
                "rank_within_10": document_ranks[document_id],
            }
        )
    return {
        "condition": condition,
        "top_10_results": [
            _safe_result(match, rank)
            for rank, match in enumerate(matches, start=1)
        ],
        "expected_unit_ranks": expected_unit_ranks,
        "expected_document_ranks": expected_document_ranks,
        "first_required_unit_rank": first_unit_rank,
        "first_required_document_rank": first_document_rank,
        "reciprocal_rank_first_required_unit_at_10": (
            1.0 / first_unit_rank if first_unit_rank is not None else 0.0
        ),
        "reciprocal_rank_first_required_document_at_10": (
            1.0 / first_document_rank if first_document_rank is not None else 0.0
        ),
        "metrics_at_k": metrics_at_k,
        "course_purity_at_5": (
            correct_course_results / len(top_five) if top_five else 0.0
        ),
        "wrong_course_result_count_at_5": wrong_course_results,
        "returned_result_count": len(matches),
        "embedding_latency_seconds": embedding_latency,
        "search_latency_seconds": search_latency,
        "latency_seconds": embedding_latency + search_latency,
    }


def _source_scope(case: dict[str, Any]) -> str:
    if case["cross_course"]:
        return "cross_course"
    if case["multi_document"]:
        return "within_course_multi_document"
    return "single_source"


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"query_count": 0}
    latencies = [record["latency_seconds"] for record in records]
    aggregate: dict[str, Any] = {
        "query_count": len(records),
        "mean_latency_seconds": statistics.mean(latencies),
        "median_latency_seconds": statistics.median(latencies),
        "p95_latency_seconds": _percentile_95(latencies),
        "mean_course_purity_at_5": statistics.mean(
            record["course_purity_at_5"] for record in records
        ),
        "wrong_course_result_count_at_5": sum(
            record["wrong_course_result_count_at_5"] for record in records
        ),
        "mean_first_required_unit_mrr_at_10": statistics.mean(
            record["reciprocal_rank_first_required_unit_at_10"]
            for record in records
        ),
        "mean_first_required_document_mrr_at_10": statistics.mean(
            record["reciprocal_rank_first_required_document_at_10"]
            for record in records
        ),
        "cutoffs": {},
    }
    for cutoff in CUTOFFS:
        key = str(cutoff)
        total_units = sum(
            record["metrics_at_k"][key]["required_unit_count"]
            for record in records
        )
        recovered_units = sum(
            record["metrics_at_k"][key]["required_units_recovered"]
            for record in records
        )
        total_documents = sum(
            record["metrics_at_k"][key]["required_document_count"]
            for record in records
        )
        recovered_documents = sum(
            record["metrics_at_k"][key]["required_documents_recovered"]
            for record in records
        )
        aggregate["cutoffs"][key] = {
            "required_unit_recall": recovered_units / total_units,
            "required_document_recall": recovered_documents / total_documents,
            "complete_required_unit_success_rate": statistics.mean(
                record["metrics_at_k"][key]["all_required_units_recovered"]
                for record in records
            ),
            "complete_required_document_success_rate": statistics.mean(
                record["metrics_at_k"][key]["all_required_documents_recovered"]
                for record in records
            ),
            "mean_required_unit_coverage": statistics.mean(
                record["metrics_at_k"][key]["required_unit_coverage"]
                for record in records
            ),
            "mean_required_document_coverage": statistics.mean(
                record["metrics_at_k"][key]["required_document_coverage"]
                for record in records
            ),
            "mean_required_course_coverage": statistics.mean(
                record["metrics_at_k"][key]["required_course_coverage"]
                for record in records
            ),
            "all_required_courses_success_rate": statistics.mean(
                record["metrics_at_k"][key]["all_required_courses_represented"]
                for record in records
            ),
        }
    single = [record for record in records if record["source_scope"] == "single_source"]
    if single:
        aggregate["single_source"] = {
            "query_count": len(single),
            "strict_required_unit_hit_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "all_required_units_recovered"
                    ]
                    for record in single
                )
                for cutoff in CUTOFFS
            },
            "expected_document_hit_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "all_required_documents_recovered"
                    ]
                    for record in single
                )
                for cutoff in CUTOFFS
            },
            "mrr_at_10": statistics.mean(
                record["reciprocal_rank_first_required_unit_at_10"]
                for record in single
            ),
        }
    multi = [record for record in records if record["source_scope"] != "single_source"]
    if multi:
        aggregate["multi_document"] = {
            "query_count": len(multi),
            "required_unit_coverage_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)]["required_unit_coverage"]
                    for record in multi
                )
                for cutoff in (3, 5, 10)
            },
            "required_document_coverage_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "required_document_coverage"
                    ]
                    for record in multi
                )
                for cutoff in (3, 5, 10)
            },
            "all_required_evidence_success_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "all_required_units_recovered"
                    ]
                    for record in multi
                )
                for cutoff in (3, 5, 10)
            },
            "all_required_documents_success_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "all_required_documents_recovered"
                    ]
                    for record in multi
                )
                for cutoff in (3, 5, 10)
            },
            "mean_required_sources_recovered_at_10": statistics.mean(
                record["metrics_at_k"]["10"]["required_units_recovered"]
                for record in multi
            ),
        }
    cross = [record for record in records if record["source_scope"] == "cross_course"]
    if cross:
        aggregate["cross_course"] = {
            "query_count": len(cross),
            "required_course_coverage_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "required_course_coverage"
                    ]
                    for record in cross
                )
                for cutoff in (3, 5, 10)
            },
            "required_document_coverage_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "required_document_coverage"
                    ]
                    for record in cross
                )
                for cutoff in (3, 5, 10)
            },
            "all_expected_courses_represented_at": {
                str(cutoff): statistics.mean(
                    record["metrics_at_k"][str(cutoff)][
                        "all_required_courses_represented"
                    ]
                    for record in cross
                )
                for cutoff in (3, 5, 10)
            },
        }
    return aggregate


def _grouped_breakdown(
    records: list[dict[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        value = record[key]
        values: Iterable[Any] = value if isinstance(value, list) else [value]
        for group_value in values:
            groups[str(group_value)].append(record)
    return {
        group_value: _aggregate(group_records)
        for group_value, group_records in sorted(groups.items())
    }


def _classify_failure(
    *,
    case: dict[str, Any],
    condition_result: dict[str, Any],
    scoped_result: dict[str, Any] | None,
) -> tuple[str, str]:
    top_five_metrics = condition_result["metrics_at_k"]["5"]
    top_ten_metrics = condition_result["metrics_at_k"]["10"]
    expected_units_by_document_and_number = {
        (unit["document_id"], int(unit["unit_number"])): unit["citation_unit"]
        for unit in case["required_units"]
    }
    citation_label_mismatches = [
        {
            "document_id": result["document_id"],
            "unit_number": int(result["unit_number"]),
            "expected_citation_unit": expected_units_by_document_and_number[
                (result["document_id"], int(result["unit_number"]))
            ],
            "retrieved_citation_unit": result["citation_unit"],
        }
        for result in condition_result["top_10_results"][:5]
        if (result["document_id"], int(result["unit_number"]))
        in expected_units_by_document_and_number
        and expected_units_by_document_and_number[
            (result["document_id"], int(result["unit_number"]))
        ]
        != result["citation_unit"]
    ]
    if citation_label_mismatches:
        return (
            "other",
            "The exact expected document and unit number was retrieved, but the frozen benchmark labels the normalized legacy PowerPoint unit as page while the candidate's verified citation overlay labels it as slide.",
        )
    if (
        condition_result["condition"] == "global"
        and condition_result["wrong_course_result_count_at_5"] > 0
        and scoped_result is not None
        and scoped_result["metrics_at_k"]["5"]["required_unit_coverage"]
        > top_five_metrics["required_unit_coverage"]
    ):
        return (
            "wrong-course confusion",
            "Course filtering removed globally competitive evidence from unrelated courses and improved required-unit coverage.",
        )
    if case["multi_document"] and not top_five_metrics[
        "all_required_documents_recovered"
    ]:
        return (
            "multi-document coverage limitation",
            "The plain single-vector query did not place every required document in the top five.",
        )
    if (
        top_five_metrics["all_required_documents_recovered"]
        and not top_five_metrics["all_required_units_recovered"]
    ):
        return (
            "chunking problem",
            "The required document was retrieved, but the authoritative required page/slide/section was not selected within the top five.",
        )
    if case["visual_dependency"] and not top_ten_metrics[
        "all_required_units_recovered"
    ]:
        return (
            "layout/text-extraction problem",
            "The required diagram/equation/layout-dependent unit was absent from the top ten under native-text-only retrieval.",
        )
    if top_ten_metrics["all_required_units_recovered"]:
        return (
            "semantic ambiguity",
            "The required evidence was semantically retrievable but ranked between positions 6 and 10 rather than in the top five.",
        )
    return (
        "semantic ambiguity",
        "The raw dense query did not rank all required evidence within the first ten unique citation units.",
    )


def _failure_record(
    *,
    case: dict[str, Any],
    result: dict[str, Any],
    scoped_result: dict[str, Any] | None,
) -> dict[str, Any]:
    failure_class, diagnosis = _classify_failure(
        case=case,
        condition_result=result,
        scoped_result=scoped_result,
    )
    return {
        "query_id": case["query_id"],
        "condition": result["condition"],
        "question": case["question"],
        "expected_evidence": result["expected_unit_ranks"],
        "expected_documents": result["expected_document_ranks"],
        "retrieved_evidence_top_5": result["top_10_results"][:5],
        "failure_class": failure_class,
        "diagnosis": diagnosis,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--qdrant-path", type=Path, required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_path = args.dataset.resolve()
    manifest_path = args.manifest.resolve()
    qdrant_path = args.qdrant_path.resolve()
    output_path = args.output.resolve()
    dataset_sha = _sha256(dataset_path)
    manifest_sha = _sha256(manifest_path)
    if args.expected_sha256.casefold() != EXPECTED_DATASET_SHA256:
        raise RuntimeError("The supplied expected dataset SHA-256 is not frozen value")
    if dataset_sha != EXPECTED_DATASET_SHA256:
        raise RuntimeError("Frozen formal dataset SHA-256 mismatch")
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError("Frozen Corpus v2 manifest SHA-256 mismatch")
    if args.collection != EXPECTED_COLLECTION:
        raise RuntimeError("Unexpected candidate collection")
    if args.embedding_model != EXPECTED_EMBEDDING_MODEL:
        raise RuntimeError("Unexpected embedding model")
    if output_path.exists():
        raise RuntimeError("Refusing to overwrite an existing baseline result")

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if len(dataset.get("questions", [])) != 60:
        raise RuntimeError("Formal dataset must contain exactly 60 questions")
    settings = get_settings()
    per_query = []
    condition_records: dict[str, list[dict[str, Any]]] = {
        "global": [],
        "course_scoped": [],
    }
    client = QdrantClient(path=str(qdrant_path))
    try:
        if not client.collection_exists(args.collection):
            raise RuntimeError("Candidate collection does not exist")
        collection_info = client.get_collection(args.collection)
        point_count_before = client.count(
            collection_name=args.collection, exact=True
        ).count
        for index, case in enumerate(dataset["questions"], start=1):
            embed_started = time.perf_counter()
            query_vector = embed_texts(
                [case["question"]],
                model=args.embedding_model,
                ollama_base_url=settings.ollama_base_url,
                prefix=QUERY_PREFIX,
                batch_size=settings.embedding_batch_size,
            )[0]
            embedding_latency = time.perf_counter() - embed_started
            global_matches, global_search_latency = _search_unique_units(
                client=client,
                question=case["question"],
                query_vector=query_vector,
                qdrant_path=qdrant_path,
                collection=args.collection,
                ollama_base_url=settings.ollama_base_url,
                batch_size=settings.embedding_batch_size,
                course=None,
            )
            global_result = _evaluate_condition(
                case=case,
                condition="global",
                matches=global_matches,
                embedding_latency=embedding_latency,
                search_latency=global_search_latency,
            )
            global_result.update(
                {
                    "query_id": case["query_id"],
                    "expected_courses": case["expected_courses"],
                    "difficulty": case["difficulty"],
                    "question_type": case["question_type"],
                    "source_scope": _source_scope(case),
                    "visual_dependency": case["visual_dependency"],
                }
            )
            condition_records["global"].append(global_result)

            scoped_result = None
            if len(case["expected_courses"]) == 1:
                scoped_matches, scoped_search_latency = _search_unique_units(
                    client=client,
                    question=case["question"],
                    query_vector=query_vector,
                    qdrant_path=qdrant_path,
                    collection=args.collection,
                    ollama_base_url=settings.ollama_base_url,
                    batch_size=settings.embedding_batch_size,
                    course=case["expected_courses"][0],
                )
                scoped_result = _evaluate_condition(
                    case=case,
                    condition="course_scoped",
                    matches=scoped_matches,
                    embedding_latency=embedding_latency,
                    search_latency=scoped_search_latency,
                )
                scoped_result.update(
                    {
                        "query_id": case["query_id"],
                        "expected_courses": case["expected_courses"],
                        "difficulty": case["difficulty"],
                        "question_type": case["question_type"],
                        "source_scope": _source_scope(case),
                        "visual_dependency": case["visual_dependency"],
                    }
                )
                condition_records["course_scoped"].append(scoped_result)
            per_query.append(
                {
                    "query_id": case["query_id"],
                    "question": case["question"],
                    "question_type": case["question_type"],
                    "expected_courses": case["expected_courses"],
                    "expected_document_ids": case["expected_document_ids"],
                    "expected_filenames": case["expected_filenames"],
                    "required_units": case["required_units"],
                    "visual_dependency": case["visual_dependency"],
                    "multi_document": case["multi_document"],
                    "cross_course": case["cross_course"],
                    "difficulty": case["difficulty"],
                    "global": global_result,
                    "course_scoped": scoped_result,
                }
            )
            scoped_rank = (
                scoped_result["first_required_unit_rank"] if scoped_result else "n/a"
            )
            print(
                f"[{index:02d}/60] {case['query_id']}: "
                f"global={global_result['first_required_unit_rank']} "
                f"scoped={scoped_rank} embed={embedding_latency:.3f}s",
                flush=True,
            )
        point_count_after = client.count(
            collection_name=args.collection, exact=True
        ).count
    finally:
        client.close()

    metrics = {
        condition: _aggregate(records)
        for condition, records in condition_records.items()
    }
    breakdowns = {}
    for condition, records in condition_records.items():
        breakdowns[condition] = {
            "by_course": _grouped_breakdown(records, "expected_courses"),
            "by_difficulty": _grouped_breakdown(records, "difficulty"),
            "by_question_type": _grouped_breakdown(records, "question_type"),
            "by_source_scope": _grouped_breakdown(records, "source_scope"),
            "by_visual_dependency": _grouped_breakdown(
                records, "visual_dependency"
            ),
        }

    single_course_global = [
        record
        for record in condition_records["global"]
        if len(record["expected_courses"]) == 1
    ]
    single_course_scoped = condition_records["course_scoped"]
    global_single = [
        record
        for record in single_course_global
        if record["source_scope"] == "single_source"
    ]
    scoped_single = [
        record
        for record in single_course_scoped
        if record["source_scope"] == "single_source"
    ]
    global_single_metrics = _aggregate(global_single)["single_source"]
    scoped_single_metrics = _aggregate(scoped_single)["single_source"]
    course_selection = {
        "comparison_population": "44 single-source questions with one authoritative course",
        "global": global_single_metrics,
        "course_scoped": scoped_single_metrics,
        "absolute_change": {
            "strict_unit_hit_at_1": scoped_single_metrics[
                "strict_required_unit_hit_at"
            ]["1"]
            - global_single_metrics["strict_required_unit_hit_at"]["1"],
            "strict_unit_hit_at_3": scoped_single_metrics[
                "strict_required_unit_hit_at"
            ]["3"]
            - global_single_metrics["strict_required_unit_hit_at"]["3"],
            "strict_unit_hit_at_5": scoped_single_metrics[
                "strict_required_unit_hit_at"
            ]["5"]
            - global_single_metrics["strict_required_unit_hit_at"]["5"],
            "mrr_at_10": scoped_single_metrics["mrr_at_10"]
            - global_single_metrics["mrr_at_10"],
            "wrong_course_results_at_5": _aggregate(scoped_single)[
                "wrong_course_result_count_at_5"
            ]
            - _aggregate(global_single)["wrong_course_result_count_at_5"],
        },
        "within_course_multi_document": {
            "global": _aggregate(
                [
                    record
                    for record in single_course_global
                    if record["source_scope"] == "within_course_multi_document"
                ]
            ).get("multi_document"),
            "course_scoped": _aggregate(
                [
                    record
                    for record in single_course_scoped
                    if record["source_scope"] == "within_course_multi_document"
                ]
            ).get("multi_document"),
        },
    }

    by_id = {case["query_id"]: case for case in dataset["questions"]}
    scoped_by_id = {
        record["query_id"]: record
        for record in condition_records["course_scoped"]
    }
    failures = []
    for condition, records in condition_records.items():
        for result in records:
            if not result["metrics_at_k"]["5"]["all_required_units_recovered"]:
                failures.append(
                    _failure_record(
                        case=by_id[result["query_id"]],
                        result=result,
                        scoped_result=(
                            scoped_by_id.get(result["query_id"])
                            if condition == "global"
                            else None
                        ),
                    )
                )

    citation_label_mismatch_query_ids = sorted(
        {
            failure["query_id"]
            for failure in failures
            if failure["failure_class"] == "other"
            and "frozen benchmark labels" in failure["diagnosis"]
        }
    )

    artifact = {
        "schema_version": 1,
        "purpose": "First frozen formal plain-dense retrieval baseline for CoursePilot Corpus v2.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": {
            "global": "Raw frozen question searched over the entire candidate collection.",
            "course_scoped": "The same raw question searched with the benchmark-supplied authoritative course metadata filter for the 55 single-course questions.",
            "cross_course": "The five cross-course questions use global retrieval only.",
            "query_expansion": False,
            "self_query": False,
            "multi_hop": False,
            "knowledge_graph": False,
            "reranking": False,
            "vision": False,
            "ocr": False,
            "answer_generation": False,
            "citation_unit_deduplication": True,
            "internal_dense_candidate_limit": INTERNAL_CANDIDATE_LIMIT,
            "evaluation_depth": EVALUATION_DEPTH,
            "shared_query_embedding_between_conditions": True,
            "latency_definition": "Local query-embedding latency plus condition-specific Qdrant search and citation-unit collapse latency.",
        },
        "frozen_inputs": {
            "dataset_path": str(args.dataset.as_posix()),
            "dataset_sha256": dataset_sha,
            "required_dataset_sha256": EXPECTED_DATASET_SHA256,
            "corpus_manifest_path": str(args.manifest.as_posix()),
            "corpus_manifest_sha256": manifest_sha,
        },
        "evaluation_integrity_notes": {
            "frozen_citation_label_mismatch": {
                "query_ids": citation_label_mismatch_query_ids,
                "diagnosis": "The frozen manifest/dataset labels normalized legacy PPT-to-PDF units as page; candidate ingestion correctly overlays those citations as slide while retaining the same document ID and unit number. Strict frozen unit metrics are preserved without correction.",
                "headline_metrics_adjusted": False,
            }
        },
        "candidate": {
            "qdrant_path": str(args.qdrant_path.as_posix()),
            "collection": args.collection,
            "point_count_before": point_count_before,
            "point_count_after": point_count_after,
            "qdrant_status": str(collection_info.status),
            "vector_dimension": getattr(collection_info.config.params.vectors, "size", None),
            "distance_metric": str(
                getattr(collection_info.config.params.vectors, "distance", "")
            ),
            "embedding_model": args.embedding_model,
        },
        "metrics_by_condition": metrics,
        "breakdowns": breakdowns,
        "course_selection_analysis": course_selection,
        "failure_analysis": failures,
        "per_query_results": per_query,
        "call_counts": {
            "local_nomic_query_embedding_calls": len(dataset["questions"]),
            "global_qdrant_searches": len(condition_records["global"]),
            "course_scoped_qdrant_searches": len(
                condition_records["course_scoped"]
            ),
            "document_embedding_calls": 0,
            "gemini_calls": 0,
            "qwen_calls": 0,
            "vision_calls": 0,
            "ocr_calls": 0,
            "generation_calls": 0,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
