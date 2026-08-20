"""Final frozen Terra generation evaluation against saved Phase 4C contexts.

This runner changes only the academic generation provider.  It never queries
retrieval or Qdrant.  Every Terra answer receives the exact context previously
supplied to the frozen Gemini Phase 4C answer for the same benchmark question.
The existing independent Qwen wire adapter and anchored rubric are reused for
the versioned judgment run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median
from typing import Any

from evaluation.evaluation_environment import load_qwen_evaluation_environment
from evaluation.judges.qwen_generation_judge import (
    QwenGenerationJudge,
    QwenJudgeConfig,
)
from evaluation.run_corpus_v2_generation_judge import (
    _load_json as load_json_object,
    atomic_write_json,
    atomic_write_jsonl,
    join_inputs,
    judge_row,
    load_jsonl,
    run_judging,
    summarize_judgments,
)
from evaluation.run_corpus_v2_generation_judge_repair_v4 import (
    ConciseReasonJudge,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
GEMINI_OUTPUTS = ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl"
GEMINI_GENERATION_SUMMARY = (
    ROOT / "evaluation/results/coursepilot_v2_generation_run_summary.json"
)
GEMINI_JUDGMENTS = (
    ROOT / "evaluation/results/coursepilot_v2_generation_judgments_v4.jsonl"
)
GEMINI_JUDGE_SUMMARY = (
    ROOT / "evaluation/results/coursepilot_v2_generation_judge_summary_v4.json"
)
PLAN = ROOT / "docs/evaluation_execution_plan.md"

TERRA_OUTPUTS = (
    ROOT / "evaluation/results/coursepilot_terra_final_generation_outputs_v1.jsonl"
)
TERRA_GENERATION_SUMMARY = (
    ROOT / "evaluation/results/coursepilot_terra_final_generation_summary_v1.json"
)
FAILED_TERRA_JUDGMENTS_V1 = (
    ROOT / "evaluation/results/coursepilot_terra_final_generation_judgments_v1.jsonl"
)
FAILED_TERRA_JUDGE_SUMMARY_V1 = (
    ROOT / "evaluation/results/coursepilot_terra_final_generation_judge_summary_v1.json"
)
TERRA_JUDGMENTS = (
    ROOT / "evaluation/results/coursepilot_terra_final_generation_judgments_v1_1.jsonl"
)
TERRA_JUDGE_SUMMARY = (
    ROOT / "evaluation/results/coursepilot_terra_final_generation_judge_summary_v1_1.json"
)
FINAL_COMPARISON = (
    ROOT / "evaluation/results/coursepilot_terra_vs_gemini_final_generation_v1_1.json"
)

EXPECTED_HASHES = {
    "dataset": "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
    "gemini_outputs": "87b610d7fff2c17b3753a5929ebfba79dcd9d58fcabf9deb3ccc1c659d687802",
    "gemini_generation_summary": "fd7c0be73d71eee23432017e490ba82261090d244f767f6e2cc2bae48b765cdc",
    "gemini_judgments": "1aa77395ef8e166f26843b86173950cbb220eed8dc3a22c22b8ee5188377821d",
    "gemini_judge_summary": "32d2b9b7e48c0fd81f7d0f30a559e2d8ae28af3f86de127b330e21ebe8cb8928",
    "plan": "d1cca4a347ac4b3915843d6e80e1242ad014f1c61d683c209e4a6bea3af3809f",
}
EXPECTED_ROWS = 60
TERRA_INPUT_USD_PER_MILLION = 2.0
TERRA_OUTPUT_USD_PER_MILLION = 12.0
FAILED_V1_HASHES = {
    "judgments": "68ae87e81949fe5186d72eb1686bd100060a28bda2198dfe595919b94e3f1872",
    "summary": "2e4d4587d5d55e7d1c5b503f3fe886d12fdcda4f90525dc405133e398f093f1f",
}


class TerraFinalEvaluationError(RuntimeError):
    """Raised when immutable inputs or resumable state are unsafe."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_inputs() -> dict[str, str]:
    paths = {
        "dataset": DATASET,
        "gemini_outputs": GEMINI_OUTPUTS,
        "gemini_generation_summary": GEMINI_GENERATION_SUMMARY,
        "gemini_judgments": GEMINI_JUDGMENTS,
        "gemini_judge_summary": GEMINI_JUDGE_SUMMARY,
        "plan": PLAN,
    }
    actual: dict[str, str] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise TerraFinalEvaluationError(f"Missing frozen input: {path.name}")
        digest = sha256_file(path)
        if digest != EXPECTED_HASHES[name]:
            raise TerraFinalEvaluationError(
                f"Frozen input hash mismatch: {path.name}"
            )
        actual[name] = digest

    dataset = load_json_object(DATASET)
    questions = dataset.get("questions")
    gemini_rows = load_jsonl(GEMINI_OUTPUTS)
    gemini_judgments = load_jsonl(GEMINI_JUDGMENTS)
    if not isinstance(questions, list) or len(questions) != EXPECTED_ROWS:
        raise TerraFinalEvaluationError("Frozen benchmark is not 60 rows")
    expected_ids = [str(row.get("query_id", "")) for row in questions]
    if len(set(expected_ids)) != EXPECTED_ROWS or not all(expected_ids):
        raise TerraFinalEvaluationError("Frozen benchmark IDs are invalid")
    for label, rows in (
        ("Gemini generation", gemini_rows),
        ("Gemini judgment", gemini_judgments),
    ):
        ids = [str(row.get("query_id", "")) for row in rows]
        if ids != expected_ids:
            raise TerraFinalEvaluationError(
                f"{label} rows do not match frozen benchmark order"
            )
    if any(row.get("status") != "success" for row in gemini_rows):
        raise TerraFinalEvaluationError("Frozen Gemini generation is incomplete")
    if any(row.get("status") != "valid" for row in gemini_judgments):
        raise TerraFinalEvaluationError("Frozen Gemini judgments are incomplete")
    return actual


def verify_failed_v1_preserved() -> dict[str, str]:
    result: dict[str, str] = {}
    for name, path in (
        ("judgments", FAILED_TERRA_JUDGMENTS_V1),
        ("summary", FAILED_TERRA_JUDGE_SUMMARY_V1),
    ):
        if not path.is_file() or sha256_file(path) != FAILED_V1_HASHES[name]:
            raise TerraFinalEvaluationError(
                f"Failed V1 judge artifact changed: {path.name}"
            )
        result[name] = FAILED_V1_HASHES[name]
    return result


def _canonical_fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def generation_input_fingerprint(
    source_row: dict[str, Any], input_hashes: dict[str, str]
) -> str:
    return _canonical_fingerprint(
        {
            "query_id": source_row["query_id"],
            "question": source_row["question"],
            "context_set_fingerprint_sha256": source_row[
                "context_set_fingerprint_sha256"
            ],
            "dataset_sha256": input_hashes["dataset"],
            "gemini_outputs_sha256": input_hashes["gemini_outputs"],
            "model": "gpt-5.6-terra",
            "reasoning_effort": "high",
        }
    )


def prepare_saved_contexts(source_row: dict[str, Any]) -> list[dict[str, Any]]:
    """Restore production-only ranking fields without changing saved evidence."""
    contexts = source_row.get("contexts")
    if not isinstance(contexts, list) or not 1 <= len(contexts) <= 5:
        raise TerraFinalEvaluationError(
            "Saved Phase 4C context count is outside the frozen top-five bound"
        )
    prepared: list[dict[str, Any]] = []
    for expected_rank, context in enumerate(contexts, 1):
        if not isinstance(context, dict):
            raise TerraFinalEvaluationError("Saved context is malformed")
        if int(context.get("rank", 0)) != expected_rank:
            raise TerraFinalEvaluationError("Saved context rank changed")
        text = context.get("text")
        if not isinstance(text, str) or not text.strip():
            raise TerraFinalEvaluationError("Saved context text is empty")
        expected_text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if context.get("text_sha256") != expected_text_hash:
            raise TerraFinalEvaluationError("Saved context text hash changed")
        score = context.get("score")
        if not isinstance(score, (int, float)):
            raise TerraFinalEvaluationError("Saved context score is missing")
        prepared.append(
            {
                **context,
                "backend_rank": expected_rank,
                "backend_score": float(score),
                "original_backend_score": float(score),
                "retrieval_sources": ["frozen_phase4c_dense"],
            }
        )
    return prepared


def _routing_from_saved(source_row: dict[str, Any]) -> dict[str, Any]:
    provider = source_row.get("provider") or {}
    return {
        "strategy": source_row.get("route") or "frozen_phase4c_dense",
        "reason": "frozen Phase 4C context replay; retrieval was not executed",
        "final_embedding_model": provider.get("embedding_model"),
        "queried_backends": [
            {
                "collection_name": provider.get("collection"),
                "embedding_model": provider.get("embedding_model"),
            }
        ],
    }


def _citation_validity(
    citations: Sequence[dict[str, Any]], contexts: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_source = {str(item["source_id"]): item for item in contexts}
    invalid: list[str] = []
    for citation in citations:
        source_id = str(citation.get("source_id", ""))
        source = by_source.get(source_id)
        if source is None:
            invalid.append(source_id or "missing_source_id")
            continue
        for field in ("document_id", "chunk_id", "citation_unit", "unit_number"):
            if citation.get(field) != source.get(field):
                invalid.append(f"{source_id}:{field}")
    return {
        "valid": not invalid,
        "citation_count": len(citations),
        "invalid_references": invalid,
    }


@contextmanager
def capture_provider_calls() -> Any:
    """Capture safe provider accounting while retaining the production seam."""
    import app.generation as generation_module

    original = generation_module.generate_structured_academic_content
    calls: list[dict[str, Any]] = []

    def wrapped(**kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            result = original(**kwargs)
        except Exception as exc:
            calls.append(
                {
                    "capability": kwargs.get("capability"),
                    "status": "failed",
                    "failure_category": type(exc).__name__,
                    "latency_seconds": round(time.perf_counter() - started, 6),
                }
            )
            raise
        raw_usage = result.usage_metadata
        normalized_usage = {
            "input_tokens": int(
                raw_usage.get(
                    "input_tokens", raw_usage.get("prompt_token_count", 0)
                )
                or 0
            ),
            "output_tokens": int(
                raw_usage.get(
                    "output_tokens", raw_usage.get("completion_token_count", 0)
                )
                or 0
            ),
            "total_tokens": int(
                raw_usage.get(
                    "total_tokens", raw_usage.get("total_token_count", 0)
                )
                or 0
            ),
        }
        calls.append(
            {
                "capability": kwargs.get("capability"),
                "status": "completed",
                "provider": result.provider_name,
                "model": result.model_name,
                "fallback_used": result.fallback_used,
                "primary_failure_category": result.primary_failure_category,
                "usage": normalized_usage,
                "usage_captured": bool(raw_usage),
                "latency_seconds": round(time.perf_counter() - started, 6),
            }
        )
        return result

    generation_module.generate_structured_academic_content = wrapped
    try:
        yield calls
    finally:
        generation_module.generate_structured_academic_content = original


GenerateCallable = Callable[
    [str, list[dict[str, Any]], dict[str, Any]], dict[str, Any]
]


def generate_one(
    source_row: dict[str, Any],
    *,
    generate: GenerateCallable,
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    contexts = prepare_saved_contexts(source_row)
    routing = _routing_from_saved(source_row)
    fingerprint = generation_input_fingerprint(source_row, input_hashes)
    row = {
        key: source_row.get(key)
        for key in (
            "query_id",
            "question",
            "expected_courses",
            "answerability_expected",
            "condition",
            "course_filter",
            "top_k",
            "contexts",
            "context_set_fingerprint_sha256",
            "route",
        )
    }
    row.update(
        {
            "schema_version": "1.0",
            "evaluation_version": "terra-final-generation-v1",
            "status": "failed",
            "failure_category": None,
            "input_fingerprint_sha256": fingerprint,
            "answer": None,
            "answerable": None,
            "citations": [],
            "citation_validation": None,
            "provider": {
                "generation_model": "gpt-5.6-terra",
                "reasoning_effort": "high",
                "fallback_model": "gemini-3.5-flash-lite",
                "saved_context_source": "frozen_phase4c",
            },
            "provider_trace": [],
            "calls": {
                "retrieval": 0,
                "query_embedding": 0,
                "academic_generation": 0,
                "terra": 0,
                "gemini_fallback": 0,
                "language_repair": 0,
            },
            "latency_seconds": {"generation": None},
        }
    )
    started = time.perf_counter()
    try:
        with capture_provider_calls() as trace:
            generated = generate(source_row["question"], contexts, routing)
        row["provider_trace"] = trace
        row["answer"] = generated.get("answer")
        row["answerable"] = bool(generated.get("answerable"))
        row["citations"] = list(generated.get("citations") or [])
        row["citation_validation"] = _citation_validity(
            row["citations"], contexts
        )
        row["calls"] = {
            "retrieval": 0,
            "query_embedding": 0,
            "academic_generation": len(trace),
            "terra": sum(
                call.get("provider") == "terra" for call in trace
            ),
            "gemini_fallback": sum(
                call.get("provider") == "gemini" and call.get("fallback_used")
                for call in trace
            ),
            "language_repair": sum(
                call.get("capability") == "language_repair" for call in trace
            ),
        }
        diagnostics = generated.get("_generation_diagnostics") or {}
        row["generation_diagnostics"] = {
            key: diagnostics.get(key)
            for key in (
                "generation_outcome",
                "support_reassessment_attempted",
                "support_reassessment_succeeded",
                "fallback_used",
                "provider_name",
                "model_name",
                "provider_primary_failure_category",
            )
        }
        row["status"] = "success"
    except Exception as exc:
        row["failure_category"] = type(exc).__name__
        if "trace" in locals():
            row["provider_trace"] = trace
    row["latency_seconds"]["generation"] = round(
        time.perf_counter() - started, 6
    )
    return row


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) * percentile) - 1)))
    return ordered[index]


def summarize_generation(
    rows: Sequence[dict[str, Any]], input_hashes: dict[str, str]
) -> dict[str, Any]:
    success = [row for row in rows if row.get("status") == "success"]
    failures = [row for row in rows if row.get("status") != "success"]
    traces = [
        call
        for row in rows
        for call in row.get("provider_trace", [])
        if call.get("status") == "completed"
    ]
    usage = {
        key: sum(int(call.get("usage", {}).get(key, 0) or 0) for call in traces)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    usage_capture_complete = bool(traces) and all(
        call.get("usage_captured") is True for call in traces
    )
    cost = None
    if usage_capture_complete:
        cost = (
            usage["input_tokens"] / 1_000_000 * TERRA_INPUT_USD_PER_MILLION
            + usage["output_tokens"] / 1_000_000 * TERRA_OUTPUT_USD_PER_MILLION
        )
    latencies = [
        float(row["latency_seconds"]["generation"])
        for row in rows
        if isinstance(row.get("latency_seconds", {}).get("generation"), (int, float))
    ]
    failure_categories: dict[str, int] = {}
    for row in failures:
        category = str(row.get("failure_category") or "unknown")
        failure_categories[category] = failure_categories.get(category, 0) + 1
    answered = [row for row in success if row.get("answerable")]
    abstained = [row for row in success if not row.get("answerable")]
    valid_citations = [
        row
        for row in success
        if row.get("citation_validation", {}).get("valid") is True
    ]
    return {
        "schema_version": "1.0",
        "evaluation_id": "coursepilot-terra-final-generation-v1",
        "status": (
            "complete" if len(rows) == EXPECTED_ROWS and not failures else "partial"
        ),
        "fixed_condition": {
            "benchmark_rows": EXPECTED_ROWS,
            "context_source": "exact frozen Phase 4C top-five contexts",
            "retrieval_executed": False,
            "primary_model": "gpt-5.6-terra",
            "reasoning_effort": "high",
            "production_generation_seam": (
                "generate_language_controlled_answer_from_evidence"
            ),
            "gemini_fallback_enabled": True,
        },
        "immutable_input_hashes": input_hashes,
        "expected_rows": EXPECTED_ROWS,
        "rows_in_denominator": len(rows),
        "completed_rows": len(success),
        "failed_rows": len(failures),
        "answerable_rows": len(answered),
        "abstention_rows": len(abstained),
        "strict_output_success_rate": len(success) / EXPECTED_ROWS,
        "citation_validation": {
            "valid_rows": len(valid_citations),
            "completed_rows": len(success),
            "rate": len(valid_citations) / len(success) if success else 0.0,
        },
        "calls": {
            "academic_generation": sum(
                int(row.get("calls", {}).get("academic_generation", 0))
                for row in rows
            ),
            "terra": sum(int(row.get("calls", {}).get("terra", 0)) for row in rows),
            "gemini_fallback": sum(
                int(row.get("calls", {}).get("gemini_fallback", 0)) for row in rows
            ),
            "language_repair": sum(
                int(row.get("calls", {}).get("language_repair", 0)) for row in rows
            ),
            "retrieval": 0,
            "query_embedding": 0,
            "qdrant": 0,
            "qwen": 0,
        },
        "token_usage": usage if usage_capture_complete else "not captured",
        "usage_capture_complete": usage_capture_complete,
        "estimated_cost": {
            "value": round(cost, 8) if cost is not None else None,
            "currency": "USD",
            "pricing_basis": {
                "input_usd_per_million_tokens": TERRA_INPUT_USD_PER_MILLION,
                "output_usd_per_million_tokens": TERRA_OUTPUT_USD_PER_MILLION,
                "discounts_or_free_quota_applied": False,
            },
            "note": (
                None
                if usage_capture_complete
                else "Provider usage aliases were not retained in the completed run; cost is not estimated."
            ),
        },
        "latency_seconds": {
            "count": len(latencies),
            "mean": mean(latencies) if latencies else None,
            "median": median(latencies) if latencies else None,
            "p95": _percentile(latencies, 0.95),
        },
        "sanitized_failure_categories": dict(sorted(failure_categories.items())),
    }


def run_generation(
    *,
    source_rows: Sequence[dict[str, Any]],
    generate: GenerateCallable,
    input_hashes: dict[str, str],
    output_path: Path,
    summary_path: Path,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    existing = load_jsonl(output_path)
    source_ids = [str(row["query_id"]) for row in source_rows]
    if [str(row["query_id"]) for row in existing] != source_ids[: len(existing)]:
        raise TerraFinalEvaluationError("Terra resume order does not match benchmark")
    by_id = {str(row["query_id"]): row for row in existing}
    for index, source in enumerate(source_rows, 1):
        query_id = str(source["query_id"])
        if query_id in by_id:
            if by_id[query_id].get("input_fingerprint_sha256") != (
                generation_input_fingerprint(source, input_hashes)
            ):
                raise TerraFinalEvaluationError(
                    f"Terra resume fingerprint mismatch: {query_id}"
                )
            if progress:
                progress(index, EXPECTED_ROWS, "resumed")
            continue
        result = generate_one(source, generate=generate, input_hashes=input_hashes)
        by_id[query_id] = result
        ordered = [by_id[item] for item in source_ids if item in by_id]
        atomic_write_jsonl(output_path, ordered)
        atomic_write_json(summary_path, summarize_generation(ordered, input_hashes))
        if progress:
            progress(index, EXPECTED_ROWS, result["status"])
        if index == 1 and result["status"] != "success":
            raise TerraFinalEvaluationError("Terra generation canary failed")
        if index == 1 and result.get("calls", {}).get("terra", 0) < 1:
            raise TerraFinalEvaluationError("Terra generation canary used only fallback")
    final = [by_id[item] for item in source_ids]
    atomic_write_jsonl(output_path, final)
    summary = summarize_generation(final, input_hashes)
    summary["generation_outputs_sha256"] = sha256_file(output_path)
    atomic_write_json(summary_path, summary)
    return final


def production_generator() -> GenerateCallable:
    from app.core.config import get_settings
    from app.generation import generate_language_controlled_answer_from_evidence

    settings = get_settings()
    if settings.academic_generation_provider != "terra":
        raise TerraFinalEvaluationError("Terra is not the active academic provider")
    if settings.openai_academic_model != "gpt-5.6-terra":
        raise TerraFinalEvaluationError("Unexpected Terra model")
    if settings.openai_academic_reasoning_effort != "high":
        raise TerraFinalEvaluationError("Unexpected Terra reasoning effort")
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
        raise TerraFinalEvaluationError("OpenAI academic provider is not configured")

    def generate(
        question: str,
        contexts: list[dict[str, Any]],
        routing: dict[str, Any],
    ) -> dict[str, Any]:
        return generate_language_controlled_answer_from_evidence(
            question=question,
            retrieved=contexts,
            routing=routing,
            settings=settings,
            document_id=None,
            explicit_override="auto",
        )

    return generate


def _join_terra_rows(
    dataset: dict[str, Any], terra_rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    if len(terra_rows) != EXPECTED_ROWS or any(
        row.get("status") != "success" for row in terra_rows
    ):
        raise TerraFinalEvaluationError(
            "All 60 Terra generation rows must succeed before judging"
        )
    joined = join_inputs(dataset, terra_rows)
    return [{**row, "concise_reason_limit": True} for row in joined]


def run_qwen_judging(
    *,
    dataset: dict[str, Any],
    terra_rows: Sequence[dict[str, Any]],
    input_hashes: dict[str, str],
    output_path: Path,
    summary_path: Path,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    failed_v1_hashes = verify_failed_v1_preserved()
    generation_summary = load_json_object(TERRA_GENERATION_SUMMARY)
    outputs_hash = sha256_file(TERRA_OUTPUTS)
    if generation_summary.get("generation_outputs_sha256") != outputs_hash:
        raise TerraFinalEvaluationError("Terra generation output hash changed")
    joined = _join_terra_rows(dataset, terra_rows)
    judge_hashes = {
        **input_hashes,
        "terra_generation_outputs": outputs_hash,
        "terra_generation_summary": sha256_file(TERRA_GENERATION_SUMMARY),
    }
    existing = load_jsonl(output_path)
    values = load_qwen_evaluation_environment()
    config = QwenJudgeConfig.from_environment(values)
    with QwenGenerationJudge(config) as delegate:
        judge = ConciseReasonJudge(delegate)
        if not existing:
            first = judge_row(judge, joined[0])
            atomic_write_jsonl(output_path, [first])
            atomic_write_json(
                summary_path,
                summarize_judgments(
                    [first],
                    joined,
                    judge_hashes,
                    configuration_status="running_canary",
                    model=config.model,
                ),
            )
            if progress:
                progress(1, EXPECTED_ROWS, first["status"])
            if first.get("status") != "valid":
                raise TerraFinalEvaluationError("Qwen judgment canary failed")
            existing = [first]
        final = run_judging(
            judge=judge,
            joined_rows=joined,
            existing=existing,
            output_path=output_path,
            summary_path=summary_path,
            input_hashes=judge_hashes,
            model=config.model,
            progress=progress,
        )
    summary = summarize_judgments(
        final,
        joined,
        judge_hashes,
        configuration_status="complete",
        model=config.model,
    )
    summary["evaluation_id"] = "coursepilot-terra-final-generation-judge-v1.1"
    summary["preserved_failed_v1_hashes"] = failed_v1_hashes
    summary["judgments_sha256"] = sha256_file(output_path)
    atomic_write_json(summary_path, summary)
    return final


def _scores(rows: Sequence[dict[str, Any]], dimension: str) -> list[int]:
    return [int(row["judgment"][dimension]["score"]) for row in rows]


def build_comparison(
    *,
    terra_rows: Sequence[dict[str, Any]],
    terra_judgments: Sequence[dict[str, Any]],
    input_hashes: dict[str, str],
    terra_judgments_path: Path = TERRA_JUDGMENTS,
    terra_judge_summary_path: Path = TERRA_JUDGE_SUMMARY,
) -> dict[str, Any]:
    gemini_rows = load_jsonl(GEMINI_OUTPUTS)
    gemini_judgments = load_jsonl(GEMINI_JUDGMENTS)
    if any(row.get("status") != "valid" for row in terra_judgments):
        raise TerraFinalEvaluationError("Terra judgments are not 60/60 valid")
    terra_by_id = {row["query_id"]: row for row in terra_judgments}
    gemini_by_id = {row["query_id"]: row for row in gemini_judgments}
    dimensions: dict[str, Any] = {}
    for dimension in ("faithfulness", "correctness", "relevance"):
        terra_scores = _scores(terra_judgments, dimension)
        gemini_scores = _scores(gemini_judgments, dimension)
        wins = ties = losses = 0
        for query_id in terra_by_id:
            terra_score = int(
                terra_by_id[query_id]["judgment"][dimension]["score"]
            )
            gemini_score = int(
                gemini_by_id[query_id]["judgment"][dimension]["score"]
            )
            if terra_score > gemini_score:
                wins += 1
            elif terra_score < gemini_score:
                losses += 1
            else:
                ties += 1
        dimensions[dimension] = {
            "gemini_mean": mean(gemini_scores),
            "terra_mean": mean(terra_scores),
            "terra_minus_gemini": mean(terra_scores) - mean(gemini_scores),
            "paired_wins": wins,
            "paired_ties": ties,
            "paired_losses": losses,
            "gemini_distribution": {
                str(score): gemini_scores.count(score) for score in range(1, 6)
            },
            "terra_distribution": {
                str(score): terra_scores.count(score) for score in range(1, 6)
            },
        }

    terra_generation_summary = load_json_object(TERRA_GENERATION_SUMMARY)
    terra_judge_summary = load_json_object(terra_judge_summary_path)
    gemini_generation_summary = load_json_object(GEMINI_GENERATION_SUMMARY)
    gemini_judge_summary = load_json_object(GEMINI_JUDGE_SUMMARY)
    gemini_generation_latencies = [
        float(row["latency_seconds"]["generation"])
        for row in gemini_rows
        if isinstance(row.get("latency_seconds", {}).get("generation"), (int, float))
    ]
    terra_abstentions = sum(not bool(row.get("answerable")) for row in terra_rows)
    gemini_abstentions = sum(not bool(row.get("answerable")) for row in gemini_rows)
    return {
        "schema_version": "1.0",
        "evaluation_id": "coursepilot-terra-vs-gemini-final-generation-v1.1",
        "status": "complete",
        "population": {
            "rows": EXPECTED_ROWS,
            "questions": "identical frozen benchmark",
            "contexts": "identical saved Phase 4C top-five contexts",
            "retrieval_calls": 0,
        },
        "immutable_input_hashes": input_hashes,
        "preserved_failed_judge_v1_hashes": verify_failed_v1_preserved(),
        "new_artifact_hashes": {
            "terra_generation_outputs": sha256_file(TERRA_OUTPUTS),
            "terra_generation_summary": sha256_file(TERRA_GENERATION_SUMMARY),
            "terra_judgments": sha256_file(terra_judgments_path),
            "terra_judge_summary": sha256_file(terra_judge_summary_path),
        },
        "dimensions": dimensions,
        "generation": {
            "gemini": {
                "strict_output_success_rate": (
                    gemini_generation_summary["completed_rows"] / EXPECTED_ROWS
                ),
                "abstention_count": gemini_abstentions,
                "abstention_rate": gemini_abstentions / EXPECTED_ROWS,
                "citation_presence_rate": gemini_generation_summary[
                    "citation_presence"
                ]["coverage"],
                "generation_latency_seconds": {
                    "mean": mean(gemini_generation_latencies),
                    "median": median(gemini_generation_latencies),
                    "p95": _percentile(gemini_generation_latencies, 0.95),
                },
                "generation_cost_usd": "not captured",
            },
            "terra": {
                "strict_output_success_rate": terra_generation_summary[
                    "strict_output_success_rate"
                ],
                "abstention_count": terra_abstentions,
                "abstention_rate": terra_abstentions / EXPECTED_ROWS,
                "citation_validity_rate": terra_generation_summary[
                    "citation_validation"
                ]["rate"],
                "generation_latency_seconds": terra_generation_summary[
                    "latency_seconds"
                ],
                "generation_cost_usd": terra_generation_summary[
                    "estimated_cost"
                ],
                "calls": terra_generation_summary["calls"],
            },
        },
        "judging": {
            "gemini_answer_qwen_summary_hash": input_hashes[
                "gemini_judge_summary"
            ],
            "terra_answer_qwen_calls": terra_judge_summary["calls"]["qwen"],
            "terra_answer_qwen_retries": terra_judge_summary["calls"]["retries"],
            "terra_answer_qwen_cost_usd": terra_judge_summary["estimated_cost"],
            "gemini_baseline_dimensions": gemini_judge_summary["dimensions"],
        },
        "decision": {
            "terra_preserves_or_improves_correctness": (
                dimensions["correctness"]["terra_mean"]
                >= dimensions["correctness"]["gemini_mean"]
            ),
            "terra_preserves_or_improves_relevance": (
                dimensions["relevance"]["terra_mean"]
                >= dimensions["relevance"]["gemini_mean"]
            ),
            "terra_faithfulness_regression": (
                dimensions["faithfulness"]["terra_mean"]
                < dimensions["faithfulness"]["gemini_mean"] - 0.1
            ),
            "citation_validity_100_percent": (
                terra_generation_summary["citation_validation"]["rate"] == 1.0
            ),
            "all_rows_strictly_valid": (
                terra_generation_summary["completed_rows"] == EXPECTED_ROWS
                and terra_judge_summary["valid_judged_rows"] == EXPECTED_ROWS
            ),
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("generation", "judge", "compare", "all"),
        default="all",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_hashes = verify_frozen_inputs()
    dataset = load_json_object(DATASET)
    source_rows = load_jsonl(GEMINI_OUTPUTS)

    def progress(prefix: str) -> Callable[[int, int, str], None]:
        def report(index: int, total: int, status: str) -> None:
            print(f"{prefix} [{index:02d}/{total}] {status}", flush=True)

        return report

    terra_rows = load_jsonl(TERRA_OUTPUTS)
    if args.stage in ("generation", "all"):
        terra_rows = run_generation(
            source_rows=source_rows,
            generate=production_generator(),
            input_hashes=input_hashes,
            output_path=TERRA_OUTPUTS,
            summary_path=TERRA_GENERATION_SUMMARY,
            progress=progress("generation"),
        )
    if args.stage == "generation":
        return 0
    if len(terra_rows) != EXPECTED_ROWS:
        raise TerraFinalEvaluationError("Terra generation is not complete")

    judgments = load_jsonl(TERRA_JUDGMENTS)
    if args.stage in ("judge", "all"):
        judgments = run_qwen_judging(
            dataset=dataset,
            terra_rows=terra_rows,
            input_hashes=input_hashes,
            output_path=TERRA_JUDGMENTS,
            summary_path=TERRA_JUDGE_SUMMARY,
            progress=progress("judge"),
        )
    if args.stage == "judge":
        return 0
    if len(judgments) != EXPECTED_ROWS:
        raise TerraFinalEvaluationError("Terra judgments are not complete")

    comparison = build_comparison(
        terra_rows=terra_rows,
        terra_judgments=judgments,
        input_hashes=input_hashes,
    )
    atomic_write_json(FINAL_COMPARISON, comparison)
    print("comparison complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
