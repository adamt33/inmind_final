"""Collect frozen Corpus v2 generation outputs for later judging.

The production-equivalent seam is exactly the pair used by ``/query``:
``retrieve_active_documents`` followed by
``generate_language_controlled_answer_from_evidence``. Using the seam directly
allows the exact supplied contexts to be captured without a second retrieval,
and avoids any production MongoDB/checkpointer persistence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = ROOT / "evaluation/results/mandatory_evaluation_audit.json"
DEFAULT_PLAN = ROOT / "docs/evaluation_execution_plan.md"
DEFAULT_METRICS = ROOT / "evaluation/results/coursepilot_v2_mandatory_retrieval_metrics.json"
DEFAULT_COMPARISONS = ROOT / "evaluation/results/coursepilot_v2_configuration_comparisons.json"
DEFAULT_DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
DEFAULT_JSONL = ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl"
DEFAULT_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_generation_run_summary.json"

EXPECTED_PRIMARY_HASHES = {
    "audit": "5de5cd9160dfe867743ca273cba7c91aa000a1f26437e9bc47ceec0417ba9671",
    "plan": "d1cca4a347ac4b3915843d6e80e1242ad014f1c61d683c209e4a6bea3af3809f",
    "metrics": "e12dac26d614bc89ddae814bd5de9230431d77877430264d756dbefb3653b430",
    "comparisons": "eb57a815dd2cdcedc685cebad092a6ccdc87d085ff18d71188bbac5421cbda9a",
    "dataset": "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
}
EXPECTED_AUDIT_FROZEN_HASHES = {
    "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json": "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
    "evaluation/results/coursepilot_corpus_v2_retrieval_baseline.json": "e34dd1e4434a9897da5bde1e06bc9fa30f5d183d2d4d5916b1b8459557c9d2b0",
    "evaluation/results/coursepilot_corpus_v2_retrieval_baseline_scored.json": "fbe5e24d341851686226b4eb049ad64341b93471a6a45133f46a00a57a57d6b8",
    "evaluation/results/coursepilot_corpus_v2_retrieval_scoring_policy.json": "303fcab9bcb2b44de0016913778ff74b6383cad604fa122d3cd786a78e185a0b",
    "evaluation/datasets/agent_mcp_ten_queries.json": "b28844414ef5f2355ae3a01336e84164bc36057c37b9d69064e109f7f116f73b",
    "evaluation/results/agent_mcp_iteration1.json": "a217efe78248ab067fc239f9595b585bf2bcc87de7433f7b33ad6deddd131965",
    "evaluation/datasets/supervisor_interpretation_paraphrases.json": "fe4714226bf07a0612b81f3af9f1e3776c264091beb319ad8b351150be5393f2",
    "evaluation/results/supervisor_interpretation_paraphrase_eval.json": "f0117c7887b6dd557014e2f2daf43ca595227ea5b5c233be1eb9a0582375f633",
    "evaluation/results/framework_comparison_google_adk.json": "142bfcc6edd6c74d1cecacd690060980712f9cde4491c337ec0a19c2788103ca",
}
TOP_K = 5
EXPECTED_ROWS = 60


class GenerationCollectionError(RuntimeError):
    """Raised when immutable inputs or production configuration are unsafe."""


RetrieveCallable = Callable[
    [str, str | None, int, dict[str, Any]],
    tuple[list[dict[str, Any]], dict[str, Any]],
]
GenerateCallable = Callable[
    [str, list[dict[str, Any]], dict[str, Any], dict[str, Any]],
    dict[str, Any],
]


@dataclass(frozen=True)
class EvaluationDependencies:
    retrieve: RetrieveCallable
    generate: GenerateCallable


@dataclass(frozen=True)
class SafeProductionConfig:
    corpus_version: str
    corpus_document_count: int
    collection: str
    embedding_model: str
    generation_model: str
    qdrant_path_label: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> str:
    if not path.is_file():
        raise GenerationCollectionError(f"Missing immutable input: {path.name}")
    actual = sha256_file(path)
    if actual != expected:
        raise GenerationCollectionError(
            f"Immutable input hash mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GenerationCollectionError(f"Malformed JSON input: {path.name}") from exc
    if not isinstance(value, dict):
        raise GenerationCollectionError(f"Expected JSON object: {path.name}")
    return value


def validate_all_inputs(paths: dict[str, Path]) -> dict[str, str]:
    hashes = {
        name: verify_sha256(paths[name], expected)
        for name, expected in EXPECTED_PRIMARY_HASHES.items()
    }
    audit = _load_json(paths["audit"])
    recorded = audit.get("frozen_artifact_hashes_verified_during_audit")
    if recorded != EXPECTED_AUDIT_FROZEN_HASHES:
        raise GenerationCollectionError("Audit frozen-input hash ledger changed")
    for relative_path, expected in EXPECTED_AUDIT_FROZEN_HASHES.items():
        verify_sha256(ROOT / relative_path, expected)
    metrics = _load_json(paths["metrics"])
    comparisons = _load_json(paths["comparisons"])
    for artifact in (metrics, comparisons):
        recorded_inputs = artifact.get("input_hashes", {})
        for name in ("audit", "plan", "dataset"):
            if recorded_inputs.get(name) != EXPECTED_PRIMARY_HASHES[name]:
                raise GenerationCollectionError(
                    f"Phase 4B artifact has a mismatched {name} hash"
                )
    return hashes


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    + "\n"
                )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError
            rows.append(value)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise GenerationCollectionError(
            f"Malformed resumable JSONL at line {line_number if 'line_number' in locals() else 0}"
        ) from exc
    ids = [str(row.get("query_id", "")) for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise GenerationCollectionError("JSONL contains missing or duplicate query IDs")
    return rows


def _safe_context(source: dict[str, Any], rank: int) -> dict[str, Any]:
    text = str(source.get("text", ""))
    metadata = {
        "source_id": f"S{rank}",
        "rank": rank,
        "score": source.get("score"),
        "course": source.get("course"),
        "source_course": source.get("source_course"),
        "filename": source.get("filename"),
        "document_id": source.get("document_id"),
        "file_type": source.get("file_type"),
        "page_number": source.get("page_number"),
        "entry_marker": source.get("entry_marker"),
        "citation_unit": source.get("citation_unit"),
        "unit_number": source.get("unit_number", source.get("page_number")),
        "section_heading": source.get("section_heading"),
        "slide_title": source.get("slide_title"),
        "chunk_id": source.get("chunk_id"),
        "collection_name": source.get("collection_name"),
        "embedding_model": source.get("embedding_model"),
        "content_type": source.get("content_type"),
        "matched_content_types": source.get("matched_content_types", []),
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    metadata["context_fingerprint_sha256"] = _fingerprint(metadata)
    return metadata


def _failure_category(exc: Exception, stage: str) -> str:
    name = type(exc).__name__.casefold()
    if "timeout" in name:
        reason = "timeout"
    elif "validation" in name or "value" in name:
        reason = "validation"
    elif "connection" in name or "connect" in name:
        reason = "connection"
    elif "rate" in name or "resourceexhausted" in name:
        reason = "rate_limit"
    else:
        reason = "execution"
    return f"{stage}_{reason}"


def _input_fingerprint(
    case: dict[str, Any], course_filter: str | None, input_hashes: dict[str, str]
) -> str:
    return _fingerprint(
        {
            "query_id": case["query_id"],
            "question": case["question"],
            "course_filter": course_filter,
            "top_k": TOP_K,
            "condition": "global" if case["cross_course"] else "course_filtered",
            "input_hashes": input_hashes,
        }
    )


def collect_one(
    *,
    case: dict[str, Any],
    dependencies: EvaluationDependencies,
    config: SafeProductionConfig,
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    """Collect one isolated question with no graph/checkpointer persistence."""
    course_filter = None if case["cross_course"] else str(case["expected_courses"][0])
    condition = "global" if course_filter is None else "course_filtered"
    turn_state: dict[str, Any] = {
        "evaluation_query_id": case["query_id"],
        "messages": [],
        "checkpointer": None,
        "thread_id": f"phase4c-{case['query_id']}",
    }
    row: dict[str, Any] = {
        "schema_version": "1.0",
        "query_id": case["query_id"],
        "question": case["question"],
        "expected_courses": case["expected_courses"],
        "answerability_expected": "answerable",
        "condition": condition,
        "course_filter": course_filter,
        "top_k": TOP_K,
        "isolated_state_id": turn_state["thread_id"],
        "input_fingerprint_sha256": _input_fingerprint(case, course_filter, input_hashes),
        "status": "failed",
        "failure_category": None,
        "answer": None,
        "answerable": None,
        "citations": [],
        "contexts": [],
        "context_set_fingerprint_sha256": None,
        "route": None,
        "safe_trajectory": [],
        "provider": {
            "generation_model": config.generation_model,
            "embedding_model": config.embedding_model,
            "collection": config.collection,
            "corpus_version": config.corpus_version,
            "corpus_document_count": config.corpus_document_count,
        },
        "calls": {
            "query_embedding_calls": 0,
            "generation_calls": 0,
            "language_repair_calls": 0,
            "retries": 0,
        },
        "latency_seconds": {
            "retrieval": None,
            "generation": None,
            "total": None,
        },
    }

    total_started = time.perf_counter()
    retrieval_started = time.perf_counter()
    try:
        retrieved, routing = dependencies.retrieve(
            case["question"], course_filter, TOP_K, turn_state
        )
    except Exception as exc:
        row["failure_category"] = _failure_category(exc, "retrieval")
        row["latency_seconds"]["retrieval"] = time.perf_counter() - retrieval_started
        row["latency_seconds"]["total"] = time.perf_counter() - total_started
        row["safe_trajectory"] = [
            {"component": "production_retrieval", "status": "failed"}
        ]
        return row

    retrieval_seconds = time.perf_counter() - retrieval_started
    contexts = [_safe_context(source, rank) for rank, source in enumerate(retrieved[:TOP_K], 1)]
    row["contexts"] = contexts
    row["context_set_fingerprint_sha256"] = _fingerprint(contexts)
    row["route"] = routing.get("strategy")
    embedding_calls = routing.get("first_stage_query_embedding_count")
    row["calls"]["query_embedding_calls"] = (
        int(embedding_calls) if isinstance(embedding_calls, int) else None
    )
    row["latency_seconds"]["retrieval"] = retrieval_seconds
    row["safe_trajectory"] = [
        {
            "component": "production_retrieval",
            "status": "completed",
            "strategy": routing.get("strategy"),
            "course_filtered": course_filter is not None,
            "result_count": len(contexts),
        }
    ]

    generation_started = time.perf_counter()
    row["calls"]["generation_calls"] = 1
    try:
        generated = dependencies.generate(
            case["question"], retrieved[:TOP_K], routing, turn_state
        )
    except Exception as exc:
        row["failure_category"] = _failure_category(exc, "generation")
        row["latency_seconds"]["generation"] = time.perf_counter() - generation_started
        row["latency_seconds"]["total"] = time.perf_counter() - total_started
        row["safe_trajectory"].append(
            {"component": "production_generation", "status": "failed"}
        )
        return row

    generation_seconds = time.perf_counter() - generation_started
    language = generated.get("_language_control") or {}
    repair_calls = int(language.get("repair_attempt_count", 0))
    row["calls"]["language_repair_calls"] = repair_calls
    row["calls"]["generation_calls"] += repair_calls
    row["answer"] = generated.get("answer")
    row["answerable"] = bool(generated.get("answerable"))
    row["citations"] = list(generated.get("citations") or [])
    row["status"] = "success"
    row["latency_seconds"]["generation"] = generation_seconds
    row["latency_seconds"]["total"] = time.perf_counter() - total_started
    row["safe_trajectory"].extend(
        [
            {
                "component": "production_generation",
                "status": "completed",
                "model": config.generation_model,
                "answerable": row["answerable"],
            },
            {"component": "finish", "status": "completed"},
        ]
    )
    return row


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize(
    rows: Sequence[dict[str, Any]], input_hashes: dict[str, str], config: SafeProductionConfig
) -> dict[str, Any]:
    successes = [row for row in rows if row.get("status") == "success"]
    failures = [row for row in rows if row.get("status") == "failed"]
    latencies = [
        float(row["latency_seconds"]["total"])
        for row in rows
        if isinstance(row.get("latency_seconds", {}).get("total"), (int, float))
    ]
    route_distribution: dict[str, int] = {}
    failure_categories: dict[str, int] = {}
    for row in rows:
        route = str(row.get("route") or "unavailable")
        route_distribution[route] = route_distribution.get(route, 0) + 1
        if row.get("failure_category"):
            category = str(row["failure_category"])
            failure_categories[category] = failure_categories.get(category, 0) + 1
    answerable = [row for row in successes if row.get("answerable") is True]
    refusals = [row for row in successes if row.get("answerable") is False]
    citations_present = [row for row in answerable if row.get("citations")]
    return {
        "schema_version": "1.0",
        "purpose": "Phase 4C frozen generation-output collection summary",
        "fixed_condition": {
            "single_course": "authoritative course-filtered retrieval at K=5",
            "cross_course": "global retrieval at K=5",
            "cross_course_rows": 5,
            "corpus_version": config.corpus_version,
            "corpus_document_count": config.corpus_document_count,
            "collection": config.collection,
            "embedding_model": config.embedding_model,
            "generation_model": config.generation_model,
            "production_seam": "retrieve_active_documents -> generate_language_controlled_answer_from_evidence",
            "mongo_persistence": False,
        },
        "immutable_input_hashes": input_hashes,
        "expected_rows": EXPECTED_ROWS,
        "rows_in_denominator": len(rows),
        "completed_rows": len(successes),
        "failed_rows": len(failures),
        "answerable_rows": len(answerable),
        "refusal_or_no_answer_rows": len(refusals),
        "citation_presence": {
            "answerable_rows_with_citations": len(citations_present),
            "answerable_rows": len(answerable),
            "coverage": len(citations_present) / len(answerable) if answerable else 0.0,
        },
        "context": {
            "total_contexts": sum(len(row.get("contexts", [])) for row in rows),
            "mean_contexts_per_completed_row": (
                mean(len(row.get("contexts", [])) for row in successes)
                if successes
                else 0.0
            ),
        },
        "latency_seconds": {
            "mean": mean(latencies) if latencies else 0.0,
            "median": median(latencies) if latencies else 0.0,
            "p95": _percentile(latencies, 0.95),
        },
        "route_distribution": dict(sorted(route_distribution.items())),
        "calls": {
            "generation": sum(
                int(row.get("calls", {}).get("generation_calls") or 0) for row in rows
            ),
            "query_embedding": sum(
                int(row.get("calls", {}).get("query_embedding_calls") or 0)
                for row in rows
            ),
            "language_repair": sum(
                int(row.get("calls", {}).get("language_repair_calls") or 0)
                for row in rows
            ),
            "retries": sum(
                int(row.get("calls", {}).get("retries") or 0) for row in rows
            ),
            "unknown_query_embedding_count_rows": sum(
                row.get("calls", {}).get("query_embedding_calls") is None for row in rows
            ),
        },
        "sanitized_failure_categories": dict(sorted(failure_categories.items())),
        "judge_calls": 0,
        "qwen_calls": 0,
        "unrelated_external_calls": 0,
    }


def run_collection(
    *,
    dataset: dict[str, Any],
    dependencies: EvaluationDependencies,
    config: SafeProductionConfig,
    input_hashes: dict[str, str],
    jsonl_path: Path,
    summary_path: Path,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    questions = dataset.get("questions")
    if not isinstance(questions, list) or len(questions) != EXPECTED_ROWS:
        raise GenerationCollectionError("Frozen dataset must contain exactly 60 questions")
    ids = [str(case.get("query_id", "")) for case in questions]
    if not all(ids) or len(ids) != len(set(ids)):
        raise GenerationCollectionError("Frozen dataset query IDs are invalid")

    existing = load_jsonl(jsonl_path)
    allowed_ids = set(ids)
    if any(str(row["query_id"]) not in allowed_ids for row in existing):
        raise GenerationCollectionError("JSONL contains a query outside the frozen dataset")
    by_id = {str(row["query_id"]): row for row in existing}

    for index, case in enumerate(questions, start=1):
        course_filter = None if case["cross_course"] else str(case["expected_courses"][0])
        expected_fingerprint = _input_fingerprint(case, course_filter, input_hashes)
        saved = by_id.get(str(case["query_id"]))
        if saved is not None:
            if saved.get("input_fingerprint_sha256") != expected_fingerprint:
                raise GenerationCollectionError(
                    f"Resume fingerprint mismatch for {case['query_id']}"
                )
            if progress:
                progress(index, EXPECTED_ROWS, "resumed")
            continue

        row = collect_one(
            case=case,
            dependencies=dependencies,
            config=config,
            input_hashes=input_hashes,
        )
        by_id[str(case["query_id"])] = row
        ordered = [by_id[query_id] for query_id in ids if query_id in by_id]
        atomic_write_jsonl(jsonl_path, ordered)
        atomic_write_json(summary_path, summarize(ordered, input_hashes, config))
        if progress:
            progress(index, EXPECTED_ROWS, row["status"])

    ordered = [by_id[query_id] for query_id in ids]
    atomic_write_jsonl(jsonl_path, ordered)
    atomic_write_json(summary_path, summarize(ordered, input_hashes, config))
    return ordered


def production_dependencies() -> tuple[EvaluationDependencies, SafeProductionConfig]:
    from app.core.config import get_settings
    from app.document_routing import retrieve_active_documents
    from app.generation import generate_language_controlled_answer_from_evidence

    settings = get_settings()
    if settings.corpus_version != "v2" or settings.corpus_document_count != 141:
        raise GenerationCollectionError("Promoted Corpus v2 is not active")
    if settings.qdrant_collection != "coursepilot_corpus_v2_nomic":
        raise GenerationCollectionError("Unexpected production Corpus v2 collection")
    if settings.ollama_embed_model != "nomic-embed-text:latest":
        raise GenerationCollectionError("Unexpected embedding model")
    if not settings.get_gemini_api_key().strip():
        raise GenerationCollectionError("Gemini generation is not configured")

    def retrieve(
        question: str, course: str | None, top_k: int, _state: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return retrieve_active_documents(
            question=question,
            course=course,
            top_k=top_k,
            settings=settings,
            retrieval_strategy="dense",
            document_id=None,
        )

    def generate(
        question: str,
        retrieved: list[dict[str, Any]],
        routing: dict[str, Any],
        _state: dict[str, Any],
    ) -> dict[str, Any]:
        return generate_language_controlled_answer_from_evidence(
            question=question,
            retrieved=retrieved,
            routing=routing,
            settings=settings,
            document_id=None,
            explicit_override="auto",
        )

    config = SafeProductionConfig(
        corpus_version=settings.corpus_version,
        corpus_document_count=settings.corpus_document_count,
        collection=settings.qdrant_collection,
        embedding_model=settings.ollama_embed_model,
        generation_model=settings.generation_model,
        qdrant_path_label="promoted_corpus_v2_local",
    )
    return EvaluationDependencies(retrieve=retrieve, generate=generate), config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--comparisons", type=Path, default=DEFAULT_COMPARISONS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = {
        "audit": args.audit,
        "plan": args.plan,
        "metrics": args.metrics,
        "comparisons": args.comparisons,
        "dataset": args.dataset,
    }
    input_hashes = validate_all_inputs(paths)
    dataset = _load_json(args.dataset)
    dependencies, config = production_dependencies()

    def progress(index: int, total: int, status: str) -> None:
        print(f"[{index:02d}/{total}] {status}", flush=True)

    run_collection(
        dataset=dataset,
        dependencies=dependencies,
        config=config,
        input_hashes=input_hashes,
        jsonl_path=args.output,
        summary_path=args.summary,
        progress=progress,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
