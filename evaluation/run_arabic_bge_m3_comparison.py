"""Run the frozen Nomic-versus-BGE-M3 Arabic retrieval comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from app.arabic_bge_m3 import (
    ARABIC_BGE_COLLECTION,
    ARABIC_BGE_DIMENSION,
    ARABIC_BGE_MODEL,
    ARABIC_COURSE,
)
from app.chunking import normalize_course
from app.qdrant_connection import create_qdrant_client
from app.vector_store import QUERY_PREFIX, collapse_to_unique_pages, retrieve_dense_matches

DEFAULT_DATASET = Path(
    "evaluation/datasets/coursepilot_arabic_bge_m3_comparison_v1.json"
)
DEFAULT_OUTPUT = Path(
    "evaluation/results/coursepilot_arabic_bge_m3_comparison_v1.json"
)
NOMIC_COLLECTION = "coursepilot_corpus_v2_nomic"
NOMIC_MODEL = "nomic-embed-text:latest"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unit_key(value: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(value.get("document_id") or ""),
        str(value.get("citation_unit") or "page"),
        int(value.get("unit_number", value.get("page_number") or 0)),
    )


def score_ranking(case: dict[str, Any], ranking: list[dict[str, Any]]) -> dict[str, Any]:
    expected = {_unit_key(unit) for unit in case["expected_units"]}
    unique_ranking: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for item in ranking:
        key = _unit_key(item)
        if key in seen:
            continue
        seen.add(key)
        unique_ranking.append(item)
    top5 = unique_ranking[:5]
    relevant_top5 = sum(_unit_key(item) in expected for item in top5)
    first_rank = next(
        (index for index, item in enumerate(unique_ranking[:10], start=1) if _unit_key(item) in expected),
        None,
    )
    found = {_unit_key(item) for item in top5} & expected
    wrong_course = sum(item.get("course") != ARABIC_COURSE for item in top5)
    citations_valid = all(
        item.get("document_id")
        and item.get("citation_unit")
        and isinstance(item.get("unit_number", item.get("page_number")), int)
        and item.get("course") == ARABIC_COURSE
        for item in top5
    )
    return {
        "precision_at_5": relevant_top5 / len(top5) if top5 else 0.0,
        "recall_at_5": len(found) / len(expected) if expected else 0.0,
        "reciprocal_rank_at_10": 1.0 / first_rank if first_rank else 0.0,
        "complete_evidence_success": found == expected,
        "course_purity": 1.0 - (wrong_course / len(top5)) if top5 else 0.0,
        "wrong_course_count": wrong_course,
        "citation_metadata_valid": citations_valid,
        "first_relevant_rank": first_rank,
        "top_10": [
            {
                "rank": index,
                "document_id": item.get("document_id"),
                "filename": item.get("filename"),
                "course": item.get("course"),
                "citation_unit": item.get("citation_unit"),
                "unit_number": item.get("unit_number", item.get("page_number")),
                "score": item.get("score"),
            }
            for index, item in enumerate(unique_ranking[:10], start=1)
        ],
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [float(row["latency_ms"]) for row in rows]
    ordered = sorted(latencies)
    p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999999) - 1))
    metrics = {}
    for key in ("precision_at_5", "recall_at_5", "reciprocal_rank_at_10", "course_purity"):
        metrics[key] = sum(float(row[key]) for row in rows) / len(rows)
    metrics.update(
        {
            "complete_evidence_success_rate": sum(bool(row["complete_evidence_success"]) for row in rows) / len(rows),
            "wrong_course_count": sum(int(row["wrong_course_count"]) for row in rows),
            "citation_metadata_valid_rate": sum(bool(row["citation_metadata_valid"]) for row in rows) / len(rows),
            "mean_latency_ms": statistics.fmean(latencies),
            "p95_latency_ms": ordered[p95_index],
            "case_count": len(rows),
        }
    )
    for language in ("ar", "en"):
        selected = [row for row in rows if row["query_language"] == language]
        metrics[f"{language}_mrr_at_10"] = (
            sum(float(row["reciprocal_rank_at_10"]) for row in selected) / len(selected)
            if selected
            else None
        )
    return metrics


def evaluate_backend(
    *,
    cases: list[dict[str, Any]],
    collection: str,
    model: str,
    query_prefix: str,
    qdrant_path: str,
    qdrant_url: str | None,
    ollama_base_url: str,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for case in cases:
        started = time.perf_counter()
        matches = retrieve_dense_matches(
            question=case["question"],
            limit=10,
            qdrant_path=qdrant_path,
            qdrant_url=qdrant_url,
            collection_name=collection,
            ollama_base_url=ollama_base_url,
            model=model,
            batch_size=batch_size,
            course_key=normalize_course(ARABIC_COURSE),
            query_prefix=query_prefix,
        )
        ranking = collapse_to_unique_pages(matches, top_k=10)
        rows.append(
            {
                "query_id": case["query_id"],
                "query_language": case["query_language"],
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                **score_ranking(case, ranking),
            }
        )
    return rows, aggregate(rows)


def apply_gate(nomic: dict[str, Any], bge: dict[str, Any]) -> dict[str, Any]:
    improvements = {
        "overall_mrr_delta": bge["reciprocal_rank_at_10"] - nomic["reciprocal_rank_at_10"],
        "arabic_mrr_delta": bge["ar_mrr_at_10"] - nomic["ar_mrr_at_10"],
        "english_over_arabic_mrr_delta": bge["en_mrr_at_10"] - nomic["en_mrr_at_10"],
    }
    requirements = {
        "recall_not_decreased": bge["recall_at_5"] >= nomic["recall_at_5"],
        "complete_evidence_not_decreased": bge["complete_evidence_success_rate"] >= nomic["complete_evidence_success_rate"],
        "course_purity_100_percent": bge["course_purity"] == 1.0,
        "no_wrong_course_leakage": bge["wrong_course_count"] == 0,
        "citation_metadata_valid": bge["citation_metadata_valid_rate"] == 1.0,
        "meaningful_improvement": (
            improvements["overall_mrr_delta"] >= 0.03
            or improvements["arabic_mrr_delta"] >= 0.05
            or improvements["english_over_arabic_mrr_delta"] >= 0.10
        ),
    }
    return {
        "requirements": requirements,
        "deltas": improvements,
        "passed": all(requirements.values()),
        "decision": "adopt" if all(requirements.values()) else "reject",
    }


def _collection_metadata(
    client: QdrantClient, collection: str, expected_dimension: int
) -> dict[str, Any]:
    info = client.get_collection(collection)
    vectors = info.config.params.vectors
    count = client.count(collection_name=collection, exact=True).count
    return {
        "collection_name": collection,
        "point_count": count,
        "vector_dimension": vectors.size,
        "distance": str(vectors.distance),
        "dimension_valid": vectors.size == expected_dimension,
    }


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--expected-dataset-sha256", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--qdrant-path", default="./data/qdrant_corpus_v2_staging")
    parser.add_argument("--qdrant-url")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    actual_hash = sha256_file(args.dataset)
    if actual_hash != args.expected_dataset_sha256.lower():
        raise RuntimeError("Frozen Arabic comparison dataset hash mismatch")
    frozen = json.loads(args.dataset.read_text(encoding="utf-8"))
    if len(frozen.get("cases", [])) < 6:
        raise RuntimeError("Frozen Arabic comparison set is incomplete")
    for source in frozen["source_artifacts"]:
        if sha256_file(Path(source["path"])) != source["sha256"]:
            raise RuntimeError("A frozen comparison source artifact changed")

    client = create_qdrant_client(path=args.qdrant_path, url=args.qdrant_url)
    try:
        collection_metadata = {
            "nomic": _collection_metadata(client, NOMIC_COLLECTION, 768),
            "bge_m3": _collection_metadata(client, ARABIC_BGE_COLLECTION, ARABIC_BGE_DIMENSION),
        }
    finally:
        client.close()
    nomic_rows, nomic_metrics = evaluate_backend(
        cases=frozen["cases"], collection=NOMIC_COLLECTION, model=NOMIC_MODEL,
        query_prefix=QUERY_PREFIX, qdrant_path=args.qdrant_path,
        qdrant_url=args.qdrant_url, ollama_base_url=args.ollama_base_url,
        batch_size=args.batch_size,
    )
    bge_rows, bge_metrics = evaluate_backend(
        cases=frozen["cases"], collection=ARABIC_BGE_COLLECTION, model=ARABIC_BGE_MODEL,
        query_prefix="", qdrant_path=args.qdrant_path, qdrant_url=args.qdrant_url,
        ollama_base_url=args.ollama_base_url, batch_size=args.batch_size,
    )
    output = {
        "schema_version": "coursepilot-arabic-bge-m3-comparison-result-v1",
        "dataset": {"path": args.dataset.as_posix(), "sha256": actual_hash},
        "fixed_course": ARABIC_COURSE,
        "collection_metadata": collection_metadata,
        "models": {
            "nomic": {"model": NOMIC_MODEL, "collection": NOMIC_COLLECTION, "metrics": nomic_metrics, "rows": nomic_rows},
            "bge_m3": {"model": ARABIC_BGE_MODEL, "collection": ARABIC_BGE_COLLECTION, "metrics": bge_metrics, "rows": bge_rows},
        },
        "adoption_gate": apply_gate(nomic_metrics, bge_metrics),
    }
    _atomic_write(args.output, output)
    print(json.dumps({"status": "complete", "decision": output["adoption_gate"]["decision"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
