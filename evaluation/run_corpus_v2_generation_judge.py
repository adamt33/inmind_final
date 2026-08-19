"""Judge frozen Phase 4C outputs and prepare blinded human calibration data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Sequence

from evaluation.evaluation_environment import load_qwen_evaluation_environment

from evaluation.judges.qwen_generation_judge import (
    GenerationJudge,
    JudgeConfigurationError,
    QwenGenerationJudge,
    QwenJudgeConfig,
    RUBRIC,
    TechnicalJudgeError,
    WIRE_ADAPTER_VERSION,
)


ROOT = Path(__file__).resolve().parents[1]
GENERATION_OUTPUTS = ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl"
GENERATION_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_generation_run_summary.json"
DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
PLAN = ROOT / "docs/evaluation_execution_plan.md"
CALIBRATION_SAMPLE = ROOT / "evaluation/datasets/coursepilot_v2_human_calibration_sample.json"
JUDGMENTS = ROOT / "evaluation/results/coursepilot_v2_generation_judgments.jsonl"
JUDGE_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_generation_judge_summary.json"

EXPECTED_HASHES = {
    "generation_outputs": "87b610d7fff2c17b3753a5929ebfba79dcd9d58fcabf9deb3ccc1c659d687802",
    "generation_summary": "fd7c0be73d71eee23432017e490ba82261090d244f767f6e2cc2bae48b765cdc",
    "dataset": "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
    "plan": "d1cca4a347ac4b3915843d6e80e1242ad014f1c61d683c209e4a6bea3af3809f",
}
EXPECTED_ROWS = 60
MAX_TOTAL_ATTEMPTS_PER_ROW = 2
QWEN_INPUT_USD_PER_MILLION = 0.4
QWEN_OUTPUT_USD_PER_MILLION = 1.6


class GenerationJudgeRunError(RuntimeError):
    """Raised when frozen inputs or resumable artifacts are invalid."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> str:
    if not path.is_file():
        raise GenerationJudgeRunError(f"Missing frozen input: {path.name}")
    actual = sha256_file(path)
    if actual != expected:
        raise GenerationJudgeRunError(
            f"Frozen input hash mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GenerationJudgeRunError(f"Malformed JSON: {path.name}") from exc
    if not isinstance(value, dict):
        raise GenerationJudgeRunError(f"Expected JSON object: {path.name}")
    return value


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
        raise GenerationJudgeRunError(
            f"Malformed JSONL at line {line_number if 'line_number' in locals() else 0}"
        ) from exc
    ids = [str(row.get("query_id", "")) for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise GenerationJudgeRunError("JSONL has missing or duplicate query IDs")
    return rows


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


def validate_inputs(paths: dict[str, Path]) -> dict[str, str]:
    hashes = {
        name: verify_sha256(paths[name], expected)
        for name, expected in EXPECTED_HASHES.items()
    }
    generation_summary = _load_json(paths["generation_summary"])
    if generation_summary.get("expected_rows") != EXPECTED_ROWS:
        raise GenerationJudgeRunError("Generation summary expected-row count changed")
    if generation_summary.get("rows_in_denominator") != EXPECTED_ROWS:
        raise GenerationJudgeRunError("Generation denominator is not 60")
    recorded = generation_summary.get("immutable_input_hashes", {})
    if recorded.get("dataset") != EXPECTED_HASHES["dataset"]:
        raise GenerationJudgeRunError("Generation summary dataset hash changed")
    if recorded.get("plan") != EXPECTED_HASHES["plan"]:
        raise GenerationJudgeRunError("Generation summary plan hash changed")
    return hashes


def _scope(case: dict[str, Any]) -> str:
    if case["cross_course"]:
        return "cross_course"
    if case["multi_document"]:
        return "within_course_multi_document"
    return "single_source"


def join_inputs(
    dataset: dict[str, Any], outputs: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    questions = dataset.get("questions")
    if not isinstance(questions, list) or len(questions) != EXPECTED_ROWS:
        raise GenerationJudgeRunError("Frozen benchmark must have 60 questions")
    output_by_id = {str(row["query_id"]): row for row in outputs}
    if len(output_by_id) != EXPECTED_ROWS:
        raise GenerationJudgeRunError("Generation outputs must contain 60 unique rows")
    joined: list[dict[str, Any]] = []
    for order, case in enumerate(questions):
        generated = output_by_id.get(str(case["query_id"]))
        if generated is None:
            raise GenerationJudgeRunError(f"Missing generation row {case['query_id']}")
        if generated.get("status") != "success":
            raise GenerationJudgeRunError(
                f"Generation row {case['query_id']} is not terminally successful"
            )
        joined.append(
            {
                "order": order,
                "query_id": case["query_id"],
                "question": case["question"],
                "answerability": bool(generated["answerable"]),
                "retrieved_contexts": generated["contexts"],
                "generated_answer": generated["answer"],
                "concise_reference_answer": case["concise_reference_answer"],
                "reference_factual_checklist": case["reference_factual_claims"],
                "expected_courses": case["expected_courses"],
                "difficulty": case["difficulty"],
                "question_type": case["question_type"],
                "source_scope": _scope(case),
                "visual_dependency": bool(case["visual_dependency"]),
                "abstention_source_flag": not bool(generated["answerable"]),
            }
        )
    return joined


def _calibration_selection(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 30 without score access: all abstentions, then greedy strata."""
    selected: list[dict[str, Any]] = [row for row in rows if row["abstention_source_flag"]]
    selected_ids = {row["query_id"] for row in selected}
    target_courses = sorted(
        {course for row in rows for course in row["expected_courses"]}
    )
    represented = {course for row in selected for course in row["expected_courses"]}
    for course in target_courses:
        if course in represented:
            continue
        candidate = next(
            row
            for row in rows
            if row["query_id"] not in selected_ids
            and course in row["expected_courses"]
        )
        selected.append(candidate)
        selected_ids.add(candidate["query_id"])
        represented.update(candidate["expected_courses"])

    def counts() -> dict[tuple[str, str], int]:
        result: dict[tuple[str, str], int] = defaultdict(int)
        for row in selected:
            for course in row["expected_courses"]:
                result[("course", course)] += 1
            result[("difficulty", row["difficulty"])] += 1
            result[("scope", row["source_scope"])] += 1
            result[("visual", str(row["visual_dependency"]))] += 1
            result[("answer", str(row["abstention_source_flag"]))] += 1
        return result

    while len(selected) < 30:
        current = counts()

        def priority(row: dict[str, Any]) -> tuple[float, int]:
            strata = [
                *(("course", course) for course in row["expected_courses"]),
                ("difficulty", row["difficulty"]),
                ("scope", row["source_scope"]),
                ("visual", str(row["visual_dependency"])),
                ("answer", str(row["abstention_source_flag"])),
            ]
            rarity = sum(1.0 / (1 + current[stratum]) for stratum in strata)
            return (-rarity, row["order"])

        candidate = min(
            (row for row in rows if row["query_id"] not in selected_ids),
            key=priority,
        )
        selected.append(candidate)
        selected_ids.add(candidate["query_id"])
    return sorted(selected, key=lambda row: row["order"])


def build_calibration_artifact(
    rows: Sequence[dict[str, Any]], input_hashes: dict[str, str]
) -> dict[str, Any]:
    selected = _calibration_selection(rows)
    return {
        "schema_version": "1.0",
        "purpose": "Blinded 30-row human calibration sample for Phase 4D",
        "status": "awaiting_human_labels",
        "selection_policy": "All ten abstentions plus deterministic greedy coverage of course, difficulty, source scope, visual dependency, and successful answers; no judge scores were read.",
        "immutable_input_hashes": input_hashes,
        "rubric": RUBRIC,
        "sample_count": len(selected),
        "rows": [
            {
                "query_id": row["query_id"],
                "question": row["question"],
                "contexts": row["retrieved_contexts"],
                "generated_answer": row["generated_answer"],
                "reference_answer": row["concise_reference_answer"],
                "fact_checklist": row["reference_factual_checklist"],
                "strata": {
                    "expected_courses": row["expected_courses"],
                    "difficulty": row["difficulty"],
                    "source_scope": row["source_scope"],
                    "visual_dependency": row["visual_dependency"],
                    "abstention": row["abstention_source_flag"],
                },
                "human_labels": {
                    "faithfulness": {"score": None, "reason": ""},
                    "correctness": {"score": None, "reason": ""},
                    "relevance": {"score": None, "reason": ""},
                },
            }
            for row in selected
        ],
    }


def _judge_payload(row: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "query_id": row["query_id"],
        "question": row["question"],
        "answerability": row["answerability"],
        "retrieved_contexts": row["retrieved_contexts"],
        "generated_answer": row["generated_answer"],
        "concise_reference_answer": row["concise_reference_answer"],
        "reference_factual_checklist": row["reference_factual_checklist"],
    }
    if row.get("concise_reason_limit") is True:
        payload["concise_reason_limit"] = True
    return payload


def judge_row(
    judge: GenerationJudge,
    row: dict[str, Any],
    *,
    prior_attempts: int = 0,
) -> dict[str, Any]:
    started = time.perf_counter()
    attempts = prior_attempts
    last_category: str | None = None
    last_validation_errors: list[dict[str, Any]] = []
    last_provider_model: str | None = None
    last_finish_reason: str | None = None
    last_provider_shape_variant: str | None = None
    accumulated_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    while attempts < MAX_TOTAL_ATTEMPTS_PER_ROW:
        attempts += 1
        try:
            result = judge.judge(_judge_payload(row))
            judgment = result.judgment
            if judgment.abstention_detected != row["abstention_source_flag"]:
                raise TechnicalJudgeError(
                    "schema_abstention_mismatch",
                    usage=result.usage,
                    provider_model=result.provider_model,
                    finish_reason=result.finish_reason,
                    provider_shape_variant=result.provider_shape_variant,
                )
            values = judgment.model_dump()
            accumulated_usage["input_tokens"] += result.usage.input_tokens
            accumulated_usage["output_tokens"] += result.usage.output_tokens
            accumulated_usage["total_tokens"] += result.usage.total_tokens
            overall = mean(
                [
                    judgment.faithfulness.score,
                    judgment.correctness.score,
                    judgment.relevance.score,
                ]
            )
            return {
                "schema_version": "2.0",
                "wire_adapter_version": WIRE_ADAPTER_VERSION,
                "query_id": row["query_id"],
                "status": "valid",
                "attempt_count": attempts,
                "retry_count": max(0, attempts - 1),
                "technical_failure_category": None,
                "judgment": values,
                "arithmetic_overall_score": overall,
                "usage": accumulated_usage,
                "technical_diagnostics": None,
                "latency_seconds": round(time.perf_counter() - started, 6),
                "provider_model": result.provider_model,
                "finish_reason": result.finish_reason,
                "provider_shape_variant": result.provider_shape_variant,
                "score_reason_present": result.score_reason_present,
            }
        except TechnicalJudgeError as exc:
            last_category = exc.category
            accumulated_usage["input_tokens"] += exc.usage.input_tokens
            accumulated_usage["output_tokens"] += exc.usage.output_tokens
            accumulated_usage["total_tokens"] += exc.usage.total_tokens
            last_validation_errors = list(exc.validation_errors)
            last_provider_model = exc.provider_model
            last_finish_reason = exc.finish_reason
            last_provider_shape_variant = exc.provider_shape_variant
        except Exception:
            last_category = "judge_client_execution"
    return {
        "schema_version": "2.0",
        "wire_adapter_version": WIRE_ADAPTER_VERSION,
        "query_id": row["query_id"],
        "status": "invalid",
        "attempt_count": attempts,
        "retry_count": max(0, attempts - 1),
        "technical_failure_category": last_category or "unknown_technical_failure",
        "judgment": None,
        "arithmetic_overall_score": None,
        "usage": accumulated_usage,
        "technical_diagnostics": {
            "validation_errors": last_validation_errors,
        },
        "latency_seconds": round(time.perf_counter() - started, 6),
        "provider_model": last_provider_model,
        "finish_reason": last_finish_reason,
        "provider_shape_variant": last_provider_shape_variant,
        "score_reason_present": False,
    }


def _dimension_summary(rows: Sequence[dict[str, Any]], dimension: str) -> dict[str, Any]:
    valid = [row for row in rows if row.get("status") == "valid"]
    scores = [int(row["judgment"][dimension]["score"]) for row in valid]
    distribution = {str(score): scores.count(score) for score in range(1, 6)}
    return {
        "valid_count": len(scores),
        "mean": mean(scores) if scores else None,
        "distribution": distribution,
    }


def _group_summary(
    judgment_rows: Sequence[dict[str, Any]], joined_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    dimensions = ("faithfulness", "correctness", "relevance")

    def summarize_ids(ids: Sequence[str]) -> dict[str, Any]:
        subset = [row for row in judgment_rows if row["query_id"] in set(ids)]
        return {
            dimension: _dimension_summary(subset, dimension)
            for dimension in dimensions
        }

    groups: dict[str, dict[str, list[str]]] = {
        "course": defaultdict(list),
        "source_scope": defaultdict(list),
        "visual_dependency": defaultdict(list),
        "difficulty": defaultdict(list),
        "question_type": defaultdict(list),
    }
    for query_id, row in joined_by_id.items():
        for course in row["expected_courses"]:
            groups["course"][course].append(query_id)
        groups["source_scope"][row["source_scope"]].append(query_id)
        groups["visual_dependency"][
            "visual" if row["visual_dependency"] else "non_visual"
        ].append(query_id)
        groups["difficulty"][row["difficulty"]].append(query_id)
        groups["question_type"][row["question_type"]].append(query_id)
    return {
        group_name: {
            key: summarize_ids(ids) for key, ids in sorted(values.items())
        }
        for group_name, values in groups.items()
    }


def summarize_judgments(
    judgments: Sequence[dict[str, Any]],
    joined_rows: Sequence[dict[str, Any]],
    input_hashes: dict[str, str],
    *,
    configuration_status: str,
    model: str,
) -> dict[str, Any]:
    valid = [row for row in judgments if row.get("status") == "valid"]
    invalid = [row for row in judgments if row.get("status") == "invalid"]
    joined_by_id = {row["query_id"]: row for row in joined_rows}
    judgment_by_id = {row["query_id"]: row for row in judgments}
    dimensions = ("faithfulness", "correctness", "relevance")

    abstention_groups: dict[str, list[dict[str, Any]]] = {"abstention": [], "non_abstention": []}
    for row in valid:
        source = joined_by_id[row["query_id"]]
        key = "abstention" if source["abstention_source_flag"] else "non_abstention"
        abstention_groups[key].append(row)

    lowest: dict[str, list[dict[str, Any]]] = {}
    for dimension in dimensions:
        ordered = sorted(
            valid,
            key=lambda row: (
                row["judgment"][dimension]["score"],
                row["query_id"],
            ),
        )[:10]
        lowest[dimension] = [
            {
                "query_id": row["query_id"],
                "score": row["judgment"][dimension]["score"],
                "reason": row["judgment"][dimension]["reason"],
            }
            for row in ordered
        ]

    failures: dict[str, int] = {}
    for row in invalid:
        category = str(row.get("technical_failure_category") or "unknown")
        failures[category] = failures.get(category, 0) + 1
    missing_ids = [row["query_id"] for row in joined_rows if row["query_id"] not in judgment_by_id]
    total_usage = {
        key: sum(int(row.get("usage", {}).get(key, 0) or 0) for row in judgments)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    total_attempts = sum(int(row.get("attempt_count", 0)) for row in judgments)
    provider_shapes: dict[str, int] = {}
    for row in judgments:
        shape = str(row.get("provider_shape_variant") or "unavailable")
        provider_shapes[shape] = provider_shapes.get(shape, 0) + 1
    latencies = sorted(
        float(row["latency_seconds"])
        for row in judgments
        if isinstance(row.get("latency_seconds"), (int, float))
    )
    estimated_cost = (
        total_usage["input_tokens"] / 1_000_000 * QWEN_INPUT_USD_PER_MILLION
        + total_usage["output_tokens"] / 1_000_000 * QWEN_OUTPUT_USD_PER_MILLION
    )
    return {
        "schema_version": "2.0",
        "purpose": "Phase 4D independent anchored generation-judge summary",
        "status": (
            "complete"
            if len(judgments) == EXPECTED_ROWS and not invalid
            else configuration_status
            if not judgments
            else "partial_or_invalid"
        ),
        "provider": {
            "name": "Alibaba Cloud Model Studio / Qwen",
            "api": "OpenAI-compatible Chat Completions",
            "model": model,
            "thinking": False,
            "temperature": 0,
            "structured_json": True,
            "tools_or_web_search": False,
            "wire_adapter_version": WIRE_ADAPTER_VERSION,
        },
        "immutable_input_hashes": input_hashes,
        "expected_rows": EXPECTED_ROWS,
        "rows_in_denominator": EXPECTED_ROWS,
        "valid_judged_rows": len(valid),
        "technical_invalid_rows": len(invalid),
        "pending_rows": len(missing_ids),
        "pending_query_ids": missing_ids,
        "dimensions": {
            dimension: _dimension_summary(judgments, dimension)
            for dimension in dimensions
        },
        "abstention_analysis": {
            key: {
                "row_count": len(rows),
                **{
                    dimension: _dimension_summary(rows, dimension)
                    for dimension in dimensions
                },
                "appropriate_count": sum(
                    bool(row["judgment"]["abstention_appropriate"])
                    for row in rows
                ),
            }
            for key, rows in abstention_groups.items()
        },
        "breakdowns": _group_summary(judgments, joined_by_id),
        "lowest_scoring_rows": lowest,
        "unsupported_claim_count": sum(
            len(row["judgment"]["faithfulness"]["unsupported_claims"])
            for row in valid
        ),
        "missing_or_incorrect_fact_count": sum(
            len(row["judgment"]["correctness"]["missing_or_incorrect_facts"])
            for row in valid
        ),
        "optional_arithmetic_overall_mean": (
            mean(float(row["arithmetic_overall_score"]) for row in valid)
            if valid
            else None
        ),
        "calls": {
            "qwen": total_attempts,
            "retries": sum(int(row.get("retry_count", 0)) for row in judgments),
            "gemini": 0,
            "retrieval": 0,
            "qdrant": 0,
        },
        "token_usage": total_usage,
        "provider_shape_distribution": dict(sorted(provider_shapes.items())),
        "latency_seconds": {
            "count": len(latencies),
            "mean": mean(latencies) if latencies else None,
            "median": (
                (latencies[(len(latencies) - 1) // 2] + latencies[len(latencies) // 2]) / 2
                if latencies
                else None
            ),
            "p95": (
                latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)]
                if latencies
                else None
            ),
        },
        "estimated_cost": {
            "value": round(estimated_cost, 8),
            "currency": "USD",
            "pricing_basis": {
                "region": "Singapore",
                "input_usd_per_million_tokens": QWEN_INPUT_USD_PER_MILLION,
                "output_usd_per_million_tokens": QWEN_OUTPUT_USD_PER_MILLION,
                "discounts_or_free_quota_applied": False,
            },
        },
        "sanitized_failure_categories": dict(sorted(failures.items())),
    }


def run_judging(
    *,
    judge: GenerationJudge,
    joined_rows: Sequence[dict[str, Any]],
    existing: Sequence[dict[str, Any]],
    output_path: Path,
    summary_path: Path,
    input_hashes: dict[str, str],
    model: str,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    by_id = {str(row["query_id"]): row for row in existing}
    allowed = {row["query_id"] for row in joined_rows}
    if set(by_id) - allowed:
        raise GenerationJudgeRunError("Judgment JSONL contains an unknown query")
    for index, source in enumerate(joined_rows, 1):
        saved = by_id.get(source["query_id"])
        if saved and (
            saved.get("status") == "valid"
            or int(saved.get("attempt_count", 0)) >= MAX_TOTAL_ATTEMPTS_PER_ROW
        ):
            if progress:
                progress(index, EXPECTED_ROWS, "resumed")
            continue
        prior_attempts = int(saved.get("attempt_count", 0)) if saved else 0
        result = judge_row(judge, source, prior_attempts=prior_attempts)
        by_id[source["query_id"]] = result
        ordered = [by_id[row["query_id"]] for row in joined_rows if row["query_id"] in by_id]
        atomic_write_jsonl(output_path, ordered)
        atomic_write_json(
            summary_path,
            summarize_judgments(
                ordered,
                joined_rows,
                input_hashes,
                configuration_status="running",
                model=model,
            ),
        )
        if progress:
            progress(index, EXPECTED_ROWS, result["status"])
    return [by_id[row["query_id"]] for row in joined_rows if row["query_id"] in by_id]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-outputs", type=Path, default=GENERATION_OUTPUTS)
    parser.add_argument("--generation-summary", type=Path, default=GENERATION_SUMMARY)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--calibration-sample", type=Path, default=CALIBRATION_SAMPLE)
    parser.add_argument("--output", type=Path, default=JUDGMENTS)
    parser.add_argument("--summary", type=Path, default=JUDGE_SUMMARY)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = {
        "generation_outputs": args.generation_outputs,
        "generation_summary": args.generation_summary,
        "dataset": args.dataset,
        "plan": args.plan,
    }
    input_hashes = validate_inputs(paths)
    dataset = _load_json(args.dataset)
    outputs = load_jsonl(args.generation_outputs)
    joined = join_inputs(dataset, outputs)

    calibration = build_calibration_artifact(joined, input_hashes)
    if args.calibration_sample.exists():
        existing_calibration = _load_json(args.calibration_sample)
        if existing_calibration != calibration:
            raise GenerationJudgeRunError("Frozen calibration sample changed")
    else:
        atomic_write_json(args.calibration_sample, calibration)

    existing_judgments = load_jsonl(args.output)
    if not args.output.exists():
        atomic_write_jsonl(args.output, [])

    environment = load_qwen_evaluation_environment()
    try:
        config = QwenJudgeConfig.from_environment(environment)
    except JudgeConfigurationError as exc:
        summary = summarize_judgments(
            existing_judgments,
            joined,
            input_hashes,
            configuration_status="blocked_configuration",
            model=str(environment.get("QWEN_JUDGE_MODEL") or "not_configured"),
        )
        summary["configuration_blocker"] = str(exc)
        atomic_write_json(args.summary, summary)
        print("Qwen judge configuration is incomplete; no live calls were made.")
        return 2

    def progress(index: int, total: int, status: str) -> None:
        print(f"[{index:02d}/{total}] {status}", flush=True)

    with QwenGenerationJudge(config) as judge:
        final = run_judging(
            judge=judge,
            joined_rows=joined,
            existing=existing_judgments,
            output_path=args.output,
            summary_path=args.summary,
            input_hashes=input_hashes,
            model=config.model,
            progress=progress,
        )
    atomic_write_json(
        args.summary,
        summarize_judgments(
            final,
            joined,
            input_hashes,
            configuration_status="complete",
            model=config.model,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
