"""Run the frozen read-only Hybrid Dense + BM25 Retrieval V1 experiment.

The runner builds an in-memory lexical index over the same canonical evidence
units represented by the promoted Qdrant collections.  It performs one local
query embedding and one read-only dense retrieval per eligible benchmark case,
then evaluates dense, BM25, and fixed RRF rankings without changing production.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.chunking import normalize_course
from app.core.config import get_settings
from app.qdrant_connection import create_qdrant_client
from app.vector_store import embed_texts, retrieve_dense_matches
from evaluation.hybrid_bm25_v1 import (
    BM25_B,
    BM25_CANDIDATE_LIMIT,
    BM25_EPSILON,
    BM25_K1,
    DENSE_CANDIDATE_LIMIT,
    FINAL_TOP_K,
    RRF_CONSTANT,
    SCHEMA_VERSION,
    CanonicalBM25Index,
    HybridValidationError,
    aggregate_rows,
    arm_metrics,
    classify_ranking,
    compare_hybrid,
    dense_unit_ranking,
    lexical_tokens,
    reciprocal_rank_fusion,
)
from evaluation.parent_neighbor_expansion_v1 import (
    ARABIC_COLLECTION,
    ARABIC_MODEL,
    NOMIC_COLLECTION,
    NOMIC_MODEL,
    build_hierarchy_catalog,
    canonical_unit_id,
    route_for_case,
)


DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_corrected_development_v1.json"
CORPUS_MANIFEST = ROOT / "evaluation/results/coursepilot_corpus_v2_manifest.json"
CORRECTED_MANIFEST = ROOT / "evaluation/results/coursepilot_corpus_v2_corrected_development_v1_manifest.json"
CORRECTION_LOG = ROOT / "evaluation/results/coursepilot_corpus_v2_corrected_development_v1_correction_log.json"
CORRECTED_VALIDATION = ROOT / "evaluation/results/coursepilot_corpus_v2_corrected_development_v1_validation.json"
NORMALIZATION_MANIFEST = ROOT / "evaluation/results/corpus_normalization_manifest.json"
AUDIT_LABELS = ROOT / "evaluation/results/benchmark_quality_audit_v1.json"
GENERATION_OUTPUTS = ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl"
EXTRACTED_DIR = ROOT / "data/corpus_v2_staging/extracted"
CHUNKS_DIR = ROOT / "data/corpus_v2_staging/chunks"
RESULTS = ROOT / "evaluation/results"

PARENT_ARTIFACTS = tuple(sorted(RESULTS.glob("parent_neighbor_expansion_v1_*.json")))

CONFIG_ARTIFACT = RESULTS / "hybrid_bm25_v1_configuration.json"
BM25_MANIFEST_ARTIFACT = RESULTS / "hybrid_bm25_v1_bm25_corpus_manifest.json"
SOURCE_HASHES_ARTIFACT = RESULTS / "hybrid_bm25_v1_source_hashes.json"
CHECKPOINT_ARTIFACT = RESULTS / "hybrid_bm25_v1_checkpoint.json"
CASES_ARTIFACT = RESULTS / "hybrid_bm25_v1_cases.json"
AGGREGATE_ARTIFACT = RESULTS / "hybrid_bm25_v1_aggregate_comparison.json"
SPLITS_ARTIFACT = RESULTS / "hybrid_bm25_v1_split_metrics.json"
CONTRIBUTION_ARTIFACT = RESULTS / "hybrid_bm25_v1_contribution_analysis.json"
FAILURE_ARTIFACT = RESULTS / "hybrid_bm25_v1_failure_analysis.json"
LATENCY_COST_ARTIFACT = RESULTS / "hybrid_bm25_v1_latency_cost.json"
DECISION_ARTIFACT = RESULTS / "hybrid_bm25_v1_final_decision.json"

EXCLUDED_CASE_ID = "CV2-F-EL-01"
RAW_DENSE_POINT_LIMIT = 50
MAX_ADDED_MEAN_LATENCY_MS = 250.0
HISTORICAL_ABSTENTION_IDS = {
    "CV2-F-AR-02",
    "CV2-F-AR-03",
    "CV2-F-AR-04",
    "CV2-F-EL-04",
    "CV2-F-EL-M01",
    "CV2-F-SS-04",
    "CV2-F-XC-01",
    "CV2-F-XC-04",
    "CV2-F-XC-05",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def directory_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(path.glob("*.json")):
        digest.update(file_path.name.encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(file_path)))
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_documents(path: Path) -> list[dict[str, Any]]:
    return [load_json(item) for item in sorted(path.glob("*.json"))]


def source_hashes() -> dict[str, str]:
    paths = (
        DATASET,
        CORPUS_MANIFEST,
        CORRECTED_MANIFEST,
        CORRECTION_LOG,
        CORRECTED_VALIDATION,
        NORMALIZATION_MANIFEST,
        AUDIT_LABELS,
        GENERATION_OUTPUTS,
        *PARENT_ARTIFACTS,
    )
    result = {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in paths
    }
    result["data/corpus_v2_staging/extracted/*.json"] = directory_fingerprint(EXTRACTED_DIR)
    result["data/corpus_v2_staging/chunks/*.json"] = directory_fingerprint(CHUNKS_DIR)
    return dict(sorted(result.items()))


def load_population() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = load_json(DATASET)
    rows = source.get("questions")
    if not isinstance(rows, list) or len(rows) != 60:
        raise HybridValidationError("corrected benchmark must contain exactly 60 cases")
    identifiers = [str(row.get("query_id") or "") for row in rows]
    if not all(identifiers) or len(set(identifiers)) != 60:
        raise HybridValidationError("corrected benchmark IDs are missing or duplicated")
    excluded = next((row for row in rows if row["query_id"] == EXCLUDED_CASE_ID), None)
    if excluded is None:
        raise HybridValidationError("the visual-only exclusion is missing")
    if (excluded.get("text_only_evaluation") or {}).get("eligible") is not False:
        raise HybridValidationError("the visual-only case is not excluded from text metrics")
    if (excluded.get("multimodal_evaluation") or {}).get("eligible") is not True:
        raise HybridValidationError("the excluded text case lost multimodal eligibility")
    eligible = [
        row
        for row in rows
        if (row.get("text_only_evaluation") or {}).get("eligible") is True
    ]
    if len(eligible) != 59 or EXCLUDED_CASE_ID in {row["query_id"] for row in eligible}:
        raise HybridValidationError("text evaluation population must be exactly 59 cases")
    for row in eligible:
        for field in ("language", "source_scope", "difficulty", "expected_courses"):
            if not row.get(field):
                raise HybridValidationError(f"eligible case is missing {field}")
    return eligible, {
        "full_corrected_development_benchmark_count": 60,
        "text_only_population_count": 59,
        "excluded_query_id": EXCLUDED_CASE_ID,
        "excluded_reason_code": excluded["text_only_evaluation"]["reason_code"],
        "multimodal_evaluation_preserved": True,
    }


def pending_population(
    population: Sequence[Mapping[str, Any]],
    completed_cases: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    expected = {str(row["query_id"]) for row in population}
    if set(completed_cases) - expected:
        raise HybridValidationError("checkpoint contains an unknown case ID")
    return [row for row in population if row["query_id"] not in completed_cases]


def collection_fingerprint(client: Any, collection_name: str) -> dict[str, Any]:
    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors
    rows: list[dict[str, Any]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            rows.append(
                {
                    "point_id": str(point.id),
                    "chunk_id": payload.get("chunk_id"),
                    "document_id": payload.get("document_id"),
                    "course": payload.get("course"),
                    "citation_unit": payload.get("citation_unit"),
                    "unit_number": payload.get("unit_number"),
                    "canonical_sha256": payload.get("canonical_sha256"),
                    "text_sha256": hashlib.sha256(
                        str(payload.get("text") or "").encode("utf-8")
                    ).hexdigest(),
                }
            )
        if offset is None:
            break
    rows.sort(key=lambda row: (str(row["point_id"]), str(row["chunk_id"])))
    return {
        "collection_name": collection_name,
        "point_count": int(info.points_count or 0),
        "vector_dimension": int(getattr(vectors, "size", 0)),
        "distance": str(getattr(vectors, "distance", "")),
        "safe_payload_fingerprint_sha256": sha256_json(rows),
        "canonical_unit_ids": sorted(
            {
                canonical_unit_id(
                    str(row["document_id"] or ""),
                    str(row["citation_unit"] or ""),
                    int(row["unit_number"] or 0),
                )
                for row in rows
            }
        ),
    }


def validate_corpus_alignment(
    *,
    catalog: Any,
    index: CanonicalBM25Index,
    collections: Mapping[str, Any],
) -> dict[str, Any]:
    indexed = set(catalog.chunks_by_unit)
    bm25_ids = {document.canonical_unit_id for document in index.documents}
    nomic_ids = set(collections[NOMIC_COLLECTION]["canonical_unit_ids"])
    arabic_ids = set(collections[ARABIC_COLLECTION]["canonical_unit_ids"])
    expected_arabic = {
        unit_id
        for unit_id in indexed
        if catalog.units[unit_id].course == "Arabic Narrative Elements"
    }
    checks = {
        "one_unique_bm25_item_per_indexed_canonical_unit": bm25_ids == indexed,
        "nomic_collection_covers_all_indexed_canonical_units": nomic_ids == indexed,
        "arabic_collection_matches_exact_arabic_units": arabic_ids == expected_arabic,
        "nomic_dimension_is_768": collections[NOMIC_COLLECTION]["vector_dimension"] == 768,
        "arabic_dimension_is_1024": collections[ARABIC_COLLECTION]["vector_dimension"] == 1024,
        "bm25_no_duplicate_canonical_ids": len(bm25_ids) == len(index.documents),
        "every_bm25_course_matches_authoritative_unit": all(
            document.course == catalog.units[document.canonical_unit_id].course
            for document in index.documents
        ),
    }
    if not all(checks.values()):
        raise HybridValidationError("BM25 and dense canonical evidence populations disagree")
    return {
        "checks": checks,
        "indexed_canonical_unit_count": len(indexed),
        "arabic_canonical_unit_count": len(expected_arabic),
        "nomic_point_count": collections[NOMIC_COLLECTION]["point_count"],
        "arabic_point_count": collections[ARABIC_COLLECTION]["point_count"],
    }


def audited_unit_labels(catalog: Any) -> dict[str, dict[str, str]]:
    source = (load_json(AUDIT_LABELS).get("retrieval_candidate_audit") or {}).get("per_query")
    if not isinstance(source, list):
        raise HybridValidationError("audited relevance labels are unavailable")
    priority = {"irrelevant": 0, "supporting": 1, "required": 2}
    result: dict[str, dict[str, str]] = {}
    for row in source:
        query_id = str(row.get("query_id") or "")
        labels: dict[str, str] = {}
        for candidate in row.get("candidates") or []:
            chunk_id = str(candidate.get("chunk_id") or "")
            if chunk_id not in catalog.chunks:
                continue
            unit_id = str(catalog.chunks[chunk_id]["canonical_unit_id"])
            label = str(candidate.get("audited_label") or "")
            if label in priority and priority[label] > priority.get(labels.get(unit_id, ""), -1):
                labels[unit_id] = label
        result[query_id] = labels
    return result


def safe_ranking(ranking: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    allowed = {
        "canonical_unit_id",
        "document_id",
        "course",
        "filename",
        "file_type",
        "citation_unit",
        "unit_number",
        "page_number",
        "canonical_sha256",
        "source_sha256",
        "original_filename",
        "original_extension",
        "normalization_status",
        "content_sha256",
        "character_count",
        "token_count",
        "chunk_id",
        "score",
        "dense_rank",
        "bm25_rank",
        "rrf_score",
        "retrieval_sources",
        "citation_valid",
    }
    return [
        {key: value for key, value in item.items() if key in allowed}
        for item in ranking
    ]


def case_contract(case: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "required_units": case["required_units"],
        "fact_to_evidence_mappings": case["fact_to_evidence_mappings"],
    }


def execute_case(
    *,
    case: Mapping[str, Any],
    catalog: Any,
    bm25_index: CanonicalBM25Index,
    audited_labels: Mapping[str, str],
    settings: Any,
) -> dict[str, Any]:
    route = route_for_case(case["expected_courses"])
    course_filter = route["course_filter"]
    course_key = normalize_course(course_filter) if course_filter else None

    dense_started = time.perf_counter()
    vector = embed_texts(
        [str(case["question"])],
        model=route["embedding_model"],
        ollama_base_url=settings.ollama_base_url,
        prefix=route["query_prefix"],
        batch_size=settings.embedding_batch_size,
    )[0]
    if len(vector) != route["vector_dimension"]:
        raise HybridValidationError("query vector has the wrong route dimension")
    matches = retrieve_dense_matches(
        question=str(case["question"]),
        limit=RAW_DENSE_POINT_LIMIT,
        qdrant_path=settings.qdrant_path,
        collection_name=route["collection_name"],
        ollama_base_url=settings.ollama_base_url,
        model=route["embedding_model"],
        batch_size=settings.embedding_batch_size,
        course_key=course_key,
        query_prefix=route["query_prefix"],
        query_vector=vector,
        qdrant_url=settings.qdrant_url,
        qdrant_timeout_seconds=settings.qdrant_timeout_seconds,
    )
    dense, dense_duplicates = dense_unit_ranking(matches, catalog)
    dense_ms = (time.perf_counter() - dense_started) * 1000

    bm25_started = time.perf_counter()
    bm25 = bm25_index.search(
        str(case["question"]),
        limit=BM25_CANDIDATE_LIMIT,
        course_filter=course_filter,
    )
    bm25_ms = (time.perf_counter() - bm25_started) * 1000

    fusion_started = time.perf_counter()
    hybrid = reciprocal_rank_fusion(dense, bm25)
    fusion_ms = (time.perf_counter() - fusion_started) * 1000

    arm_rows: dict[str, Any] = {}
    for name, ranking in (("dense", dense), ("bm25", bm25), ("hybrid", hybrid)):
        safe = safe_ranking(ranking)
        classified = classify_ranking(
            case=case,
            ranking=safe,
            audited_unit_labels=audited_labels,
        )
        arm_rows[name] = {
            "ranking": safe,
            "classified": classified,
            "metrics": arm_metrics(case=case, ranking=safe, classified=classified),
        }

    return {
        "schema_version": f"{SCHEMA_VERSION}-case",
        "query_id": case["query_id"],
        "expected_courses": case["expected_courses"],
        "language": case["language"],
        "source_scope": case["source_scope"],
        "difficulty": case["difficulty"],
        "visual_but_text_answerable": bool(case.get("visual_dependency")),
        "historical_answerable_abstention": case["query_id"] in HISTORICAL_ABSTENTION_IDS,
        "case_contract": case_contract(case),
        "route": {key: value for key, value in route.items() if key != "query_prefix"},
        "calls": {
            "query_embedding_calls": 1,
            "dense_retrieval_calls": 1,
            "bm25_searches": 1,
            "generation_calls": 0,
        },
        "retrieval": {
            "raw_dense_point_count": len(matches),
            "dense_unique_unit_count": len(dense),
            "dense_duplicate_points_collapsed": dense_duplicates,
            "bm25_unique_unit_count": len(bm25),
            "hybrid_unique_unit_count": len(hybrid),
        },
        "arms": arm_rows,
        "latency_ms": {
            "dense": round(dense_ms, 3),
            "bm25": round(bm25_ms, 3),
            "rrf_fusion": round(fusion_ms, 3),
            "hybrid": round(dense_ms + bm25_ms + fusion_ms, 3),
        },
    }


def split_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups = {
        "overall": list(rows),
        "single_source": [row for row in rows if row["source_scope"] == "single_source"],
        "within_course_multi_document": [row for row in rows if row["source_scope"] == "within_course_multi_document"],
        "cross_course": [row for row in rows if row["source_scope"] == "cross_course"],
        "english": [row for row in rows if row["language"] == "english"],
        "arabic": [row for row in rows if row["language"] == "arabic"],
        "visual_but_text_answerable": [row for row in rows if row["visual_but_text_answerable"]],
        "non_visual": [row for row in rows if not row["visual_but_text_answerable"]],
        "historical_answerable_abstentions": [row for row in rows if row["historical_answerable_abstention"]],
        "easy": [row for row in rows if row["difficulty"] == "easy"],
        "medium": [row for row in rows if row["difficulty"] == "medium"],
        "hard": [row for row in rows if row["difficulty"] == "hard"],
    }
    return {name: aggregate_rows(group) for name, group in groups.items()}


def _lexicographic_primary(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        float(metrics["complete_evidence_cases"]),
        float(metrics["recall_at_5"]),
        float(metrics["mrr_at_10"]),
        float(metrics["ndcg_at_5"]),
    )


def evaluate_gates(
    *,
    rows: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Any],
    source_integrity: bool,
    qdrant_integrity: bool,
    deterministic_replay: bool,
) -> dict[str, Any]:
    overall = splits["overall"]
    dense = overall["dense"]
    bm25 = overall["bm25"]
    hybrid = overall["hybrid"]
    multi = splits["within_course_multi_document"]
    deltas = {
        name: float(hybrid[name]) - float(dense[name])
        for name in (
            "recall_at_5",
            "mrr_at_10",
            "ndcg_at_5",
            "complete_evidence_rate",
            "useful_context_rate_at_5",
        )
    }
    added_latency = (
        float(hybrid["latency_ms"]["mean"])
        - float(dense["latency_ms"]["mean"])
    )
    comparison = compare_hybrid(rows)
    improvements_supported = all(
        bool(item["required_units_added"])
        for item in comparison["changed_cases"]
        if item["status"] == "improved"
    )
    safety = {
        "course_purity_remains_100_percent": hybrid["course_purity"] == 1.0,
        "cross_course_leakage_remains_zero": hybrid["cross_course_leakage"] == 0,
        "all_citations_resolve_to_canonical_units": hybrid["citation_provenance_validity"] == 1.0,
        "frozen_sources_unchanged": source_integrity,
        "qdrant_unchanged": qdrant_integrity,
        "deterministic_under_frozen_configuration": deterministic_replay,
        "mean_added_latency_at_most_250_ms": added_latency <= MAX_ADDED_MEAN_LATENCY_MS,
        "useful_context_drop_at_most_0_03": deltas["useful_context_rate_at_5"] >= -0.03,
        "recall_drop_at_most_0_01": deltas["recall_at_5"] >= -0.01,
        "mrr_drop_at_most_0_01": deltas["mrr_at_10"] >= -0.01,
        "ndcg_drop_at_most_0_01": deltas["ndcg_at_5"] >= -0.01,
        "complete_evidence_rate_drop_at_most_0_01": deltas["complete_evidence_rate"] >= -0.01,
    }
    material = {
        "at_least_two_additional_complete_evidence_cases": (
            hybrid["complete_evidence_cases"] - dense["complete_evidence_cases"] >= 2
        ),
        "recall_improves_at_least_0_03": deltas["recall_at_5"] >= 0.03,
        "mrr_improves_at_least_0_03": deltas["mrr_at_10"] >= 0.03,
        "ndcg_improves_at_least_0_03": deltas["ndcg_at_5"] >= 0.03,
    }
    additional = {
        "hybrid_outperforms_bm25_only_overall": _lexicographic_primary(hybrid) > _lexicographic_primary(bm25),
        "within_course_multi_document_recall_does_not_regress": (
            multi["hybrid"]["recall_at_5"] >= multi["dense"]["recall_at_5"]
        ),
        "within_course_multi_document_complete_rate_does_not_regress": (
            multi["hybrid"]["complete_evidence_rate"] >= multi["dense"]["complete_evidence_rate"]
        ),
        "apparent_improvements_have_canonical_required_evidence": improvements_supported,
    }
    passed = all(safety.values()) and any(material.values()) and all(additional.values())
    return {
        "schema_version": f"{SCHEMA_VERSION}-decision-gates",
        "decision": "PASS_FOR_GENERATION_EVALUATION" if passed else "REJECT",
        "safety_gates": safety,
        "material_quality_gates": material,
        "additional_gates": additional,
        "dense_to_hybrid_deltas": deltas,
        "mean_added_latency_ms": added_latency,
        "generation_evaluation_authorized": passed,
    }


def deterministic_replay_check(rows: Sequence[Mapping[str, Any]]) -> bool:
    for row in rows:
        dense = row["arms"]["dense"]["ranking"]
        bm25 = row["arms"]["bm25"]["ranking"]
        expected = row["arms"]["hybrid"]["ranking"]
        replay = reciprocal_rank_fusion(dense, bm25)
        left = [
            (item["canonical_unit_id"], round(float(item["rrf_score"]), 15))
            for item in expected
        ]
        right = [
            (item["canonical_unit_id"], round(float(item["rrf_score"]), 15))
            for item in replay
        ]
        if left != right:
            return False
    return True


def experiment_configuration(
    *,
    hashes: Mapping[str, str],
    collections: Mapping[str, Any],
    exclusion: Mapping[str, Any],
    alignment: Mapping[str, Any],
) -> dict[str, Any]:
    parent_final = load_json(RESULTS / "parent_neighbor_expansion_v1_final.json")
    body = {
        "schema_version": f"{SCHEMA_VERSION}-configuration",
        "parent_neighbor_sequencing": {
            "completed_before_hybrid": True,
            "decision": parent_final.get("decision"),
            "artifacts_preserved": True,
            "combined_with_hybrid": False,
        },
        "population": dict(exclusion),
        "frozen_source_hashes": dict(hashes),
        "collection_fingerprints_before": {
            name: {key: value for key, value in state.items() if key != "canonical_unit_ids"}
            for name, state in collections.items()
        },
        "canonical_population_alignment": dict(alignment),
        "dense": {
            "raw_point_limit": RAW_DENSE_POINT_LIMIT,
            "canonical_candidate_limit": DENSE_CANDIDATE_LIMIT,
            "evaluated_top_k": FINAL_TOP_K,
            "query_text": "frozen benchmark question unchanged",
            "single_course_filter": "exact production canonical course_key",
            "cross_course_filter": None,
            "arabic_route": route_for_case(["Arabic Narrative Elements"]),
            "other_course_route": route_for_case(["Deep Learning"]),
            "dense_retrievals_per_case": 1,
            "query_embeddings_per_case": 1,
        },
        "bm25": {
            "implementation": "rank_bm25.BM25Okapi 0.2.2, evaluation-only in-memory index",
            "candidate_limit": BM25_CANDIDATE_LIMIT,
            "k1": BM25_K1,
            "b": BM25_B,
            "epsilon": BM25_EPSILON,
            "stop_words": False,
            "stemming": False,
            "translation": False,
            "tokenizer": (
                "Unicode NFKC, casefold, whitespace collapse, Arabic punctuation/diacritic/"
                "tatweel normalization, Unicode words plus code-like separators and operators"
            ),
        },
        "fusion": {
            "method": "reciprocal_rank_fusion",
            "rrf_constant": RRF_CONSTANT,
            "dense_weight": 1.0,
            "bm25_weight": 1.0,
            "canonical_id_deduplication": True,
            "candidate_limit_per_arm": 20,
            "final_top_k": 5,
            "tie_breaking": "rrf_score, best source rank, dense rank, bm25 rank, canonical ID",
        },
        "relevance_policy": {
            "required": "corrected fact-to-evidence mappings and required units",
            "supporting": "non-gold units explicitly labelled required/supporting by saved audit",
            "unseen_non_gold": "irrelevant (conservative; no post-result relevance invention)",
        },
        "predeclared_gate_thresholds": {
            "max_mean_added_latency_ms": 250,
            "max_useful_context_drop": 0.03,
            "max_primary_metric_drop": 0.01,
            "material_complete_case_gain": 2,
            "material_recall_gain": 0.03,
            "material_mrr_gain": 0.03,
            "material_ndcg_gain": 0.03,
        },
        "prohibited_features": [
            "parent_neighbor_expansion",
            "multi_query",
            "query_rewriting",
            "reranking",
            "semantic_chunking",
            "contextual_retrieval",
            "hyde",
        ],
        "production_feature_enabled": False,
        "qdrant_mutation": False,
    }
    return {**body, "configuration_sha256": sha256_json(body)}


def write_bm25_manifest(index: CanonicalBM25Index, hashes: Mapping[str, str]) -> dict[str, Any]:
    documents = [document.safe_metadata() for document in index.documents]
    body = {
        "schema_version": f"{SCHEMA_VERSION}-bm25-corpus-manifest",
        "canonical_unit_count": len(documents),
        "unique_canonical_unit_count": len({row["canonical_unit_id"] for row in documents}),
        "course_counts": dict(sorted(Counter(row["course"] for row in documents).items())),
        "tokenizer_configuration": {
            "nfkc": True,
            "casefold": True,
            "whitespace_normalization": True,
            "arabic_diacritics_removed": True,
            "arabic_tatweel_removed": True,
            "arabic_punctuation_normalized": True,
            "stemming": False,
            "stop_word_removal": False,
            "translation": False,
        },
        "bm25_parameters": {"k1": BM25_K1, "b": BM25_B, "epsilon": BM25_EPSILON},
        "source_hashes": dict(hashes),
        "documents": documents,
        "raw_evidence_text_persisted": False,
    }
    body["manifest_sha256"] = sha256_json(body)
    atomic_json(BM25_MANIFEST_ARTIFACT, body)
    return body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the authorized 59 local embedding/read-only retrieval calls after preflight.",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

    parent_final_path = RESULTS / "parent_neighbor_expansion_v1_final.json"
    if not parent_final_path.exists():
        raise HybridValidationError("Parent/Neighbor V1 final artifact is missing")
    parent_decision = load_json(parent_final_path).get("decision")
    if parent_decision not in {"PASS", "REJECT", "INCONCLUSIVE"}:
        raise HybridValidationError("Parent/Neighbor V1 did not end with a valid decision")

    settings = get_settings()
    if settings.multi_query_retrieval_enabled:
        raise HybridValidationError("rejected multi-query retrieval must remain disabled")
    if settings.qdrant_collection != NOMIC_COLLECTION or settings.ollama_embed_model != NOMIC_MODEL:
        raise HybridValidationError("the promoted Nomic route does not match the frozen configuration")
    if not settings.arabic_bge_m3_enabled or settings.arabic_bge_m3_collection != ARABIC_COLLECTION:
        raise HybridValidationError("the adopted Arabic BGE-M3 route is unavailable")

    hashes_before = source_hashes()
    population, exclusion = load_population()
    catalog = build_hierarchy_catalog(
        extracted_documents=load_documents(EXTRACTED_DIR),
        chunk_documents=load_documents(CHUNKS_DIR),
    )
    index_started = time.perf_counter()
    bm25_index = CanonicalBM25Index.from_catalog(catalog)
    index_build_ms = (time.perf_counter() - index_started) * 1000

    client = create_qdrant_client(
        path=settings.qdrant_path,
        url=settings.qdrant_url,
        timeout_seconds=settings.qdrant_timeout_seconds,
    )
    try:
        collection_before = {
            name: collection_fingerprint(client, name)
            for name in (NOMIC_COLLECTION, ARABIC_COLLECTION)
        }
    finally:
        client.close()
    alignment = validate_corpus_alignment(
        catalog=catalog,
        index=bm25_index,
        collections=collection_before,
    )
    bm25_manifest = write_bm25_manifest(bm25_index, hashes_before)
    config = experiment_configuration(
        hashes=hashes_before,
        collections=collection_before,
        exclusion=exclusion,
        alignment=alignment,
    )
    if CONFIG_ARTIFACT.exists() and load_json(CONFIG_ARTIFACT).get("configuration_sha256") != config["configuration_sha256"]:
        raise HybridValidationError("a different Hybrid V1 configuration already exists")
    atomic_json(CONFIG_ARTIFACT, config)
    atomic_json(
        SOURCE_HASHES_ARTIFACT,
        {
            "schema_version": f"{SCHEMA_VERSION}-source-hashes",
            "recorded_before_execution": hashes_before,
            "parent_neighbor_decision": parent_decision,
            "parent_neighbor_artifact_count": len(PARENT_ARTIFACTS),
        },
    )
    if not args.execute:
        print(
            f"Hybrid V1 preflight PASS: {len(population)} text cases, "
            f"{bm25_manifest['canonical_unit_count']} BM25 units. Use --execute."
        )
        return 0

    fingerprint = sha256_json(
        {
            "configuration_sha256": config["configuration_sha256"],
            "bm25_manifest_sha256": bm25_manifest["manifest_sha256"],
            "query_ids": [row["query_id"] for row in population],
        }
    )
    checkpoint: dict[str, Any] = {
        "schema_version": f"{SCHEMA_VERSION}-checkpoint",
        "experiment_fingerprint_sha256": fingerprint,
        "completed_cases": {},
        "dense_retrieval_calls": 0,
        "query_embedding_calls": 0,
        "bm25_searches": 0,
        "generation_calls": 0,
    }
    if CHECKPOINT_ARTIFACT.exists():
        checkpoint = load_json(CHECKPOINT_ARTIFACT)
        if checkpoint.get("experiment_fingerprint_sha256") != fingerprint:
            raise HybridValidationError("checkpoint is incompatible with the frozen experiment")
    completed = checkpoint["completed_cases"]
    labels = audited_unit_labels(catalog)
    ordinal = {row["query_id"]: index for index, row in enumerate(population, start=1)}
    for case in pending_population(population, completed):
        query_id = str(case["query_id"])
        row = execute_case(
            case=case,
            catalog=catalog,
            bm25_index=bm25_index,
            audited_labels=labels.get(query_id, {}),
            settings=settings,
        )
        completed[query_id] = row
        checkpoint["dense_retrieval_calls"] += 1
        checkpoint["query_embedding_calls"] += 1
        checkpoint["bm25_searches"] += 1
        checkpoint["last_completed_query_id"] = query_id
        checkpoint["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(CHECKPOINT_ARTIFACT, checkpoint)
        print(f"completed {ordinal[query_id]}/59: {query_id}")

    expected_ids = [row["query_id"] for row in population]
    if set(completed) != set(expected_ids):
        raise HybridValidationError("checkpoint is incomplete after execution")
    rows = [completed[query_id] for query_id in expected_ids]
    atomic_json(
        CASES_ARTIFACT,
        {
            "schema_version": f"{SCHEMA_VERSION}-cases",
            "population_count": len(rows),
            "excluded_case": exclusion,
            "per_case_results": rows,
        },
    )

    aggregate = aggregate_rows(rows)
    splits = split_metrics(rows)
    comparison = compare_hybrid(rows)
    atomic_json(
        AGGREGATE_ARTIFACT,
        {
            "schema_version": f"{SCHEMA_VERSION}-aggregate-comparison",
            "population_count": len(rows),
            "metrics": aggregate,
        },
    )
    atomic_json(
        SPLITS_ARTIFACT,
        {"schema_version": f"{SCHEMA_VERSION}-split-metrics", "splits": splits},
    )
    atomic_json(
        CONTRIBUTION_ARTIFACT,
        {"schema_version": f"{SCHEMA_VERSION}-contributions", **comparison},
    )
    regressions = [row for row in comparison["changed_cases"] if row["status"] == "worsened"]
    atomic_json(
        FAILURE_ARTIFACT,
        {
            "schema_version": f"{SCHEMA_VERSION}-failure-analysis",
            "hybrid_regression_count": len(regressions),
            "regressions": [
                {
                    **row,
                    "diagnosis": (
                        "Fixed equal-weight RRF displaced canonical required evidence from the "
                        "dense top five; no post-result relevance or query tuning was applied."
                    ),
                }
                for row in regressions
            ],
        },
    )

    hashes_after = source_hashes()
    source_integrity = hashes_after == hashes_before
    client = create_qdrant_client(
        path=settings.qdrant_path,
        url=settings.qdrant_url,
        timeout_seconds=settings.qdrant_timeout_seconds,
    )
    try:
        collection_after = {
            name: collection_fingerprint(client, name)
            for name in (NOMIC_COLLECTION, ARABIC_COLLECTION)
        }
    finally:
        client.close()
    qdrant_integrity = collection_after == collection_before
    replay_ok = deterministic_replay_check(rows)
    decision = evaluate_gates(
        rows=rows,
        splits=splits,
        source_integrity=source_integrity,
        qdrant_integrity=qdrant_integrity,
        deterministic_replay=replay_ok,
    )
    decision.update(
        {
            "parent_neighbor_v1_decision": parent_decision,
            "conditional_generation_evaluation": (
                "AUTHORIZED_NOT_EXECUTED_BY_RETRIEVAL_RUNNER"
                if decision["generation_evaluation_authorized"]
                else "NOT_RUN_RETRIEVAL_GATE_FAILED"
            ),
            "production_enabled": False,
        }
    )
    atomic_json(DECISION_ARTIFACT, decision)
    atomic_json(
        LATENCY_COST_ARTIFACT,
        {
            "schema_version": f"{SCHEMA_VERSION}-latency-cost",
            "bm25_index_build_latency_ms": round(index_build_ms, 3),
            "per_arm_latency_ms": {
                arm: aggregate[arm]["latency_ms"] for arm in ("dense", "bm25", "hybrid")
            },
            "mean_added_hybrid_latency_over_dense_ms": decision["mean_added_latency_ms"],
            "local_query_embedding_calls": checkpoint["query_embedding_calls"],
            "read_only_qdrant_calls": checkpoint["dense_retrieval_calls"],
            "bm25_searches": checkpoint["bm25_searches"],
            "generation_calls": checkpoint["generation_calls"],
            "external_provider_calls": 0,
            "actual_external_cost_usd": 0.0,
        },
    )
    source_hash_artifact = load_json(SOURCE_HASHES_ARTIFACT)
    source_hash_artifact.update(
        {
            "recorded_after_execution": hashes_after,
            "source_integrity_pass": source_integrity,
            "qdrant_fingerprints_before": {
                name: {key: value for key, value in state.items() if key != "canonical_unit_ids"}
                for name, state in collection_before.items()
            },
            "qdrant_fingerprints_after": {
                name: {key: value for key, value in state.items() if key != "canonical_unit_ids"}
                for name, state in collection_after.items()
            },
            "qdrant_integrity_pass": qdrant_integrity,
        }
    )
    atomic_json(SOURCE_HASHES_ARTIFACT, source_hash_artifact)
    print(f"Hybrid V1 decision: {decision['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
