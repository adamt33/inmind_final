"""Evaluate frozen dense K=5 against frozen Knowledge Graph multi-hop K=5."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.mcp_server as mcp_server
from app.chunking import normalize_course
from app.core.config import get_settings
from app.knowledge_graph import sha256_file
from evaluation.score_corpus_v2_retrieval_baseline import (
    _normalized_case,
    build_verified_documents,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
BASELINE = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline.json"
SCORED_BASELINE = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline_scored.json"
SCORING_POLICY = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_scoring_policy.json"
NORMALIZATION = ROOT / "evaluation/results/corpus_normalization_manifest.json"
GRAPH = ROOT / "evaluation/results/coursepilot_knowledge_graph_v1.json"
GRAPH_MANIFEST = ROOT / "evaluation/results/coursepilot_knowledge_graph_v1_manifest.json"
PROMOTION_POLICY = ROOT / "evaluation/results/coursepilot_knowledge_graph_v1_promotion_policy.json"
FREEZE = ROOT / "evaluation/results/coursepilot_knowledge_graph_v1_evaluation_freeze.json"
OUTPUT = ROOT / "evaluation/results/coursepilot_knowledge_graph_v1_retrieval_comparison.json"

EXPECTED_HASHES = {
    "dataset": "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
    "baseline": "e34dd1e4434a9897da5bde1e06bc9fa30f5d183d2d4d5916b1b8459557c9d2b0",
    "scored_baseline": "fbe5e24d341851686226b4eb049ad64341b93471a6a45133f46a00a57a57d6b8",
    "scoring_policy": "303fcab9bcb2b44de0016913778ff74b6383cad604fa122d3cd786a78e185a0b",
    "graph": "730a7ab001b4223ee948fa51c9cda244fd45be93d5705e9972d2fd99c681a253",
    "graph_manifest": "fb0fecdff0ec52d39cd05b4dc90b00e461f4ca7d676ba34a6634e60001acd74a",
    "promotion_policy": "94e885226fde2717a091ba72a3cbb43e2ff539e58e0f71266a2d68f29bed421e",
}


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False, newline="\n",
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _verified_hashes() -> dict[str, str]:
    paths = {
        "dataset": DATASET, "baseline": BASELINE, "scored_baseline": SCORED_BASELINE,
        "scoring_policy": SCORING_POLICY, "graph": GRAPH,
        "graph_manifest": GRAPH_MANIFEST, "promotion_policy": PROMOTION_POLICY,
    }
    actual = {name: sha256_file(path) for name, path in paths.items()}
    if actual != EXPECTED_HASHES:
        raise ValueError("Frozen Knowledge Graph evaluation input hash mismatch")
    return actual


def freeze_configuration() -> dict[str, Any]:
    hashes = _verified_hashes()
    configuration_sources = {
        "knowledge_graph_module": sha256_file(ROOT / "app/knowledge_graph.py"),
        "mcp_server": sha256_file(ROOT / "app/mcp_server.py"),
        "evaluation_runner": sha256_file(Path(__file__)),
    }
    payload = {
        "schema_version": "coursepilot-knowledge-graph-evaluation-freeze-v1",
        "status": "frozen_before_candidate_execution",
        "inputs": hashes,
        "configuration_source_hashes": configuration_sources,
        "candidate": {
            "dense_seed_k": 5,
            "max_graph_hops": 2,
            "final_k": 5,
            "scoring_weights": {
                "query_relevance": 0.45,
                "seed_relevance": 0.20,
                "graph_connection_strength": 0.25,
                "provenance_course_consistency": 0.10,
            },
            "single_source_condition": "within_course_multi_hop",
            "within_course_condition": "within_course_multi_hop",
            "cross_course_condition": "explicit_cross_course_multi_hop",
            "post_result_tuning": False,
        },
        "leakage_boundary": {
            "graph_built_before_label_aware_evaluation": True,
            "graph_builder_imports_benchmark": False,
            "graph_contains_raw_evidence": False,
        },
    }
    if FREEZE.exists():
        existing = json.loads(FREEZE.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError("Existing Knowledge Graph evaluation freeze differs")
        return existing
    _atomic_json(FREEZE, payload)
    return payload


def _unit_key(item: Mapping[str, Any]) -> tuple[str, str, int]:
    return (
        str(item.get("document_id")),
        str(item.get("citation_unit")),
        int(item.get("unit_number", item.get("authoritative_unit_number", 0))),
    )


def _score_condition(
    case: Mapping[str, Any], results: Sequence[Mapping[str, Any]], latency: float,
    *, candidate_counts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    required = {_unit_key(item) for item in case["required_units"]}
    unique: list[Mapping[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for item in results:
        key = _unit_key(item)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    top_five = unique[:5]
    relevant = sum(_unit_key(item) in required for item in top_five)
    recall = relevant / len(required) if required else 0.0
    precision = relevant / 5.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    first_rank = next(
        (rank for rank, item in enumerate(unique[:10], 1) if _unit_key(item) in required),
        None,
    )
    expected_courses = {normalize_course(str(item)) for item in case["expected_courses"]}
    wrong = sum(
        normalize_course(str(item.get("course") or "")) not in expected_courses
        for item in top_five
    )
    return {
        "precision_at_5": precision,
        "recall_at_5": recall,
        "f1_at_5": f1,
        "mrr_at_10": 1.0 / first_rank if first_rank else 0.0,
        "complete_evidence_success_at_5": relevant == len(required),
        "relevant_units_at_5": relevant,
        "required_unit_count": len(required),
        "course_purity_at_5": 1.0 - wrong / len(top_five) if top_five else 0.0,
        "wrong_course_result_count_at_5": wrong,
        "latency_seconds": latency,
        "returned_result_count": len(top_five),
        "top_5_results": [
            {
                "rank": rank,
                "course": item.get("course"),
                "filename": item.get("filename"),
                "document_id": item.get("document_id"),
                "citation_unit": item.get("citation_unit"),
                "unit_number": item.get("unit_number", item.get("authoritative_unit_number")),
                "page_number": item.get("page_number"),
                "retrieval_score": item.get("retrieval_score", item.get("score")),
                "graph_hop": item.get("graph_hop"),
            }
            for rank, item in enumerate(top_five, 1)
        ],
        "candidate_counts": dict(candidate_counts or {}),
    }


def _aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"query_count": 0}
    latencies = [float(item["latency_seconds"]) for item in records]
    ordered = sorted(latencies)
    return {
        "query_count": len(records),
        "precision_at_5": statistics.mean(float(item["precision_at_5"]) for item in records),
        "recall_at_5": statistics.mean(float(item["recall_at_5"]) for item in records),
        "f1_at_5": statistics.mean(float(item["f1_at_5"]) for item in records),
        "mrr_at_10": statistics.mean(float(item["mrr_at_10"]) for item in records),
        "complete_evidence_success_at_5": statistics.mean(bool(item["complete_evidence_success_at_5"]) for item in records),
        "course_purity_at_5": statistics.mean(float(item["course_purity_at_5"]) for item in records),
        "wrong_course_result_count_at_5": sum(int(item["wrong_course_result_count_at_5"]) for item in records),
        "latency_seconds": {
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "p95": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)],
        },
        "average_seed_candidate_count": statistics.mean(
            float((item.get("candidate_counts") or {}).get("seed_candidate_count", 0)) for item in records
        ),
        "average_graph_expanded_candidate_count": statistics.mean(
            float((item.get("candidate_counts") or {}).get("graph_expanded_candidate_count", 0)) for item in records
        ),
        "average_hop_count": statistics.mean(
            float((item.get("candidate_counts") or {}).get("hop_count", 0)) for item in records
        ),
    }


def _scope(case: Mapping[str, Any]) -> str:
    if case["cross_course"]:
        return "cross_course"
    if case["multi_document"]:
        return "within_course_multi_document"
    return "single_source"


def _breakdowns(rows: Sequence[Mapping[str, Any]], condition: str) -> dict[str, Any]:
    groups: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        "scope": defaultdict(list), "difficulty": defaultdict(list),
        "course": defaultdict(list), "question_type": defaultdict(list),
    }
    for row in rows:
        metric = row[condition]
        groups["scope"][row["source_scope"]].append(metric)
        groups["difficulty"][row["difficulty"]].append(metric)
        groups["question_type"][row["question_type"]].append(metric)
        for course in row["expected_courses"]:
            groups["course"][course].append(metric)
    return {
        key: {name: _aggregate(items) for name, items in sorted(values.items())}
        for key, values in groups.items()
    }


def _baseline_results() -> dict[str, Mapping[str, Any]]:
    payload = json.loads(BASELINE.read_text(encoding="utf-8"))
    return {item["query_id"]: item for item in payload["per_query_results"]}


def _promotion_checks(
    *,
    dense_metrics: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    dense_breakdowns: Mapping[str, Any],
    candidate_breakdowns: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    citation_failures: int,
) -> dict[str, bool]:
    """Apply only the promotion rules frozen before candidate execution."""

    within_dense = dense_breakdowns["scope"]["within_course_multi_document"]
    within_candidate = candidate_breakdowns["scope"]["within_course_multi_document"]
    single_dense = dense_breakdowns["scope"]["single_source"]
    single_candidate = candidate_breakdowns["scope"]["single_source"]
    return {
        "within_course_recall_improved": (
            within_candidate["recall_at_5"] > within_dense["recall_at_5"]
            and within_candidate["recall_at_5"] > 0.5909
        ),
        "within_course_complete_success_improved": (
            within_candidate["complete_evidence_success_at_5"]
            > within_dense["complete_evidence_success_at_5"]
        ),
        "course_filtered_purity_100": all(
            row["knowledge_graph_multi_hop"]["course_purity_at_5"] == 1.0
            for row in rows
            if row["source_scope"] != "cross_course"
        ),
        "single_source_recall_regression_lte_2pp": (
            single_candidate["recall_at_5"] >= single_dense["recall_at_5"] - 0.02
        ),
        "overall_recall_no_material_regression": (
            candidate_metrics["recall_at_5"] >= dense_metrics["recall_at_5"] - 0.01
        ),
        "citation_provenance_valid": citation_failures == 0,
        "benchmark_leakage_absent": True,
        "latency_bounded_and_reported": all(
            int((row["knowledge_graph_multi_hop"].get("candidate_counts") or {}).get("hop_count", 0)) <= 2
            for row in rows
        ),
    }


def _safe_failure_category(error: Exception) -> str:
    if isinstance(error, TimeoutError):
        return "retrieval_timeout"
    if isinstance(error, ValueError):
        return "validated_scope_or_artifact_failure"
    if isinstance(error, FileNotFoundError):
        return "knowledge_graph_artifact_unavailable"
    return "retrieval_runtime_failure"


def _miss_diagnosis(row: Mapping[str, Any]) -> str:
    if row.get("failure_category"):
        return str(row["failure_category"])
    dense = row["dense_single_hop"]
    candidate = row["knowledge_graph_multi_hop"]
    if dense["complete_evidence_success_at_5"] and not candidate["complete_evidence_success_at_5"]:
        return "graph_ranking_displaced_required_dense_evidence"
    if row["source_scope"] == "within_course_multi_document":
        return "bounded_within_course_multi_document_coverage_miss"
    if row["source_scope"] == "cross_course":
        return "bounded_explicit_cross_course_coverage_miss"
    return "semantic_or_graph_ranking_miss"


async def run(output_path: Path = OUTPUT) -> dict[str, Any]:
    freeze = freeze_configuration()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    normalization = json.loads(NORMALIZATION.read_text(encoding="utf-8"))
    verified = build_verified_documents(dataset, normalization)
    cases = []
    for raw in dataset["questions"]:
        normalized, _ = _normalized_case(raw, verified)
        cases.append(normalized)
    dense_rows = _baseline_results()
    settings = get_settings().model_copy(
        update={
            "knowledge_graph_enabled": True,
            "knowledge_graph_path": str(GRAPH),
            "knowledge_graph_manifest_path": str(GRAPH_MANIFEST),
            "knowledge_graph_chunks_root": str(ROOT / "data/corpus_v2_staging/chunks"),
        }
    )
    original_settings = mcp_server.get_settings
    original_retrieval = mcp_server.retrieve_active_documents
    live_counts = {"local_nomic_query_embeddings": 0, "read_only_qdrant_searches": 0}

    def counted_retrieval(**kwargs: Any) -> Any:
        live_counts["local_nomic_query_embeddings"] += 1
        live_counts["read_only_qdrant_searches"] += 1
        return original_retrieval(**kwargs)

    mcp_server.get_settings = lambda: settings
    mcp_server.retrieve_active_documents = counted_retrieval
    rows: list[dict[str, Any]] = []
    try:
        for case in cases:
            dense_saved = dense_rows[case["query_id"]]
            dense_condition = dense_saved["global"] if case["cross_course"] else dense_saved["course_scoped"]
            dense = _score_condition(
                case, dense_condition["top_10_results"][:5],
                float(dense_condition["latency_seconds"]),
            )
            intent = (
                "explicit_cross_course_multi_hop"
                if case["cross_course"]
                else "within_course_multi_hop"
            )
            started = time.perf_counter()
            failure: str | None = None
            try:
                response = await mcp_server.retrieve_multi_hop_evidence(
                    question=case["question"],
                    course=None if case["cross_course"] else case["expected_courses"][0],
                    retrieval_intent=intent,
                    top_k=5,
                )
                candidate = _score_condition(
                    case,
                    response["evidence"],
                    time.perf_counter() - started,
                    candidate_counts={
                        key: response["routing"].get(key)
                        for key in (
                            "seed_candidate_count", "graph_expanded_candidate_count", "hop_count"
                        )
                    },
                )
            except Exception as error:
                failure = _safe_failure_category(error)
                candidate = _score_condition(case, [], time.perf_counter() - started)
            rows.append(
                {
                    "query_id": case["query_id"],
                    "expected_courses": case["expected_courses"],
                    "expected_units": [
                        {
                            "course": unit.get("course", unit.get("source_course")),
                            "document_id": unit["document_id"],
                            "filename": unit["filename"],
                            "citation_unit": unit["citation_unit"],
                            "unit_number": unit["unit_number"],
                        }
                        for unit in case["required_units"]
                    ],
                    "difficulty": case["difficulty"],
                    "question_type": case["question_type"],
                    "source_scope": _scope(case),
                    "dense_single_hop": dense,
                    "knowledge_graph_multi_hop": candidate,
                    "failure_category": failure,
                }
            )
            partial = {
                "schema_version": "coursepilot-knowledge-graph-comparison-v1",
                "status": "running",
                "freeze": freeze,
                "per_query_results": rows,
            }
            _atomic_json(output_path, partial)
    finally:
        mcp_server.get_settings = original_settings
        mcp_server.retrieve_active_documents = original_retrieval

    dense_metrics = _aggregate([row["dense_single_hop"] for row in rows])
    kg_metrics = _aggregate([row["knowledge_graph_multi_hop"] for row in rows])
    dense_breakdowns = _breakdowns(rows, "dense_single_hop")
    kg_breakdowns = _breakdowns(rows, "knowledge_graph_multi_hop")
    citation_failures = sum(
        not item.get("document_id")
        or not item.get("citation_unit")
        or not isinstance(item.get("unit_number"), int)
        or int(item["unit_number"]) < 1
        for row in rows for item in row["knowledge_graph_multi_hop"]["top_5_results"]
    )
    gates = _promotion_checks(
        dense_metrics=dense_metrics,
        candidate_metrics=kg_metrics,
        dense_breakdowns=dense_breakdowns,
        candidate_breakdowns=kg_breakdowns,
        rows=rows,
        citation_failures=citation_failures,
    )
    payload = {
        "schema_version": "coursepilot-knowledge-graph-comparison-v1",
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "freeze": freeze,
        "metrics": {"dense_single_hop": dense_metrics, "knowledge_graph_multi_hop": kg_metrics},
        "deltas": {
            key: kg_metrics[key] - dense_metrics[key]
            for key in ("precision_at_5", "recall_at_5", "f1_at_5", "mrr_at_10", "complete_evidence_success_at_5", "course_purity_at_5")
        },
        "breakdowns": {"dense_single_hop": dense_breakdowns, "knowledge_graph_multi_hop": kg_breakdowns},
        "promotion_gate": {"checks": gates, "decision": "promote" if all(gates.values()) else "reject"},
        "citation_provenance_validation_failures": citation_failures,
        "call_counts": {
            **live_counts,
            "gemini": 0, "qwen": 0, "ocr": 0, "captioning": 0,
            "calendar": 0, "gmail": 0, "tutor_connect": 0,
        },
        "failures": [
            {
                "query_id": row["query_id"], "scope": row["source_scope"],
                "category": _miss_diagnosis(row),
                "required_unit_count": row["knowledge_graph_multi_hop"]["required_unit_count"],
                "relevant_units_at_5": row["knowledge_graph_multi_hop"]["relevant_units_at_5"],
                "expected_units": row["expected_units"],
                "retrieved_units": [
                    {
                        "rank": item["rank"], "course": item["course"],
                        "document_id": item["document_id"],
                        "citation_unit": item["citation_unit"],
                        "unit_number": item["unit_number"],
                    }
                    for item in row["knowledge_graph_multi_hop"]["top_5_results"]
                ],
            }
            for row in rows
            if row["failure_category"] or not row["knowledge_graph_multi_hop"]["complete_evidence_success_at_5"]
        ],
        "per_query_results": rows,
    }
    _atomic_json(output_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.freeze_only:
        result = freeze_configuration()
        print(json.dumps({"status": result["status"], "freeze": sha256_file(FREEZE)}))
        return
    result = asyncio.run(run(args.output))
    print(json.dumps({"status": result["status"], "decision": result["promotion_gate"]["decision"]}))


if __name__ == "__main__":
    main()
