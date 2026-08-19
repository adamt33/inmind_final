"""Bounded repair of the sole invalid Phase 4D V3 judgment."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from evaluation.evaluation_environment import load_qwen_evaluation_environment

from evaluation.judges.qwen_generation_judge import (
    GenerationJudge,
    JudgeResult,
    QwenGenerationJudge,
    QwenJudgeConfig,
    TechnicalJudgeError,
    WIRE_ADAPTER_VERSION,
)
from evaluation.run_corpus_v2_generation_judge import (
    DATASET,
    GENERATION_OUTPUTS,
    GENERATION_SUMMARY,
    PLAN,
    ROOT,
    QWEN_INPUT_USD_PER_MILLION,
    QWEN_OUTPUT_USD_PER_MILLION,
    _load_json,
    atomic_write_json,
    atomic_write_jsonl,
    join_inputs,
    judge_row,
    load_jsonl,
    summarize_judgments,
    validate_inputs,
)


TARGET_QUERY_ID = "CV2-F-DS-02"
V3_JUDGMENTS = ROOT / "evaluation/results/coursepilot_v2_generation_judgments_v3.jsonl"
V3_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_generation_judge_summary_v3.json"
HUMAN_SAMPLE = ROOT / "evaluation/datasets/coursepilot_v2_human_calibration_sample.json"
REPAIR_ARTIFACT = ROOT / "evaluation/results/coursepilot_v2_generation_judge_repair_v4.json"
V4_JUDGMENTS = ROOT / "evaluation/results/coursepilot_v2_generation_judgments_v4.jsonl"
V4_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_generation_judge_summary_v4.json"

PRESERVED_HASHES = {
    V3_JUDGMENTS: "b3bb8fbe728b8bcbc7eee954cf0651fdab9834d7a0b94337fa9c620a8c8e2cb8",
    V3_SUMMARY: "12659b831d01195d1fcb32ee22c58486e98ff239c67821d62d57a8f6cb2d31a5",
    HUMAN_SAMPLE: "3ba4a8058b4b7ad1781b301713a1f3b734f7bb94ba6e24f1c4cd7d71c48a51a8",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_preserved() -> dict[str, str]:
    result: dict[str, str] = {}
    for path, expected in PRESERVED_HASHES.items():
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(f"Preserved artifact hash mismatch: {path.name}")
        result[path.name] = actual
    return result


def sentence_count(value: str) -> int:
    """Count non-empty sentence segments without modifying provider text."""
    return len(
        [
            segment
            for segment in re.split(r"(?<=[.!?؟])\s+", value.strip())
            if segment.strip()
        ]
    )


class ConciseReasonJudge:
    """Validate repair-only reason limits around the unchanged judge adapter."""

    def __init__(self, delegate: GenerationJudge) -> None:
        self.delegate = delegate

    def judge(self, item: dict[str, Any]) -> JudgeResult:
        result = self.delegate.judge(item)
        for dimension in ("faithfulness", "correctness", "relevance"):
            reason = getattr(result.judgment, dimension).reason
            if len(reason) > 400:
                raise TechnicalJudgeError(
                    "repair_reason_too_long",
                    usage=result.usage,
                    provider_model=result.provider_model,
                    finish_reason=result.finish_reason,
                    provider_shape_variant=result.provider_shape_variant,
                )
            if sentence_count(reason) > 2:
                raise TechnicalJudgeError(
                    "repair_reason_too_many_sentences",
                    usage=result.usage,
                    provider_model=result.provider_model,
                    finish_reason=result.finish_reason,
                    provider_shape_variant=result.provider_shape_variant,
                )
        return result


def assemble_v4_rows(
    v3_rows: list[dict[str, Any]], recovered: dict[str, Any]
) -> list[dict[str, Any]]:
    if recovered.get("query_id") != TARGET_QUERY_ID or recovered.get("status") != "valid":
        raise RuntimeError("Recovered row is not a valid target judgment")
    invalid = [row for row in v3_rows if row.get("status") != "valid"]
    if [row.get("query_id") for row in invalid] != [TARGET_QUERY_ID]:
        raise RuntimeError("V3 no longer has exactly the expected invalid row")
    result = [recovered if row["query_id"] == TARGET_QUERY_ID else row for row in v3_rows]
    if len(result) != 60 or len({row["query_id"] for row in result}) != 60:
        raise RuntimeError("V4 row assembly changed the frozen denominator")
    unchanged = [
        before == after
        for before, after in zip(v3_rows, result, strict=True)
        if before["query_id"] != TARGET_QUERY_ID
    ]
    if len(unchanged) != 59 or not all(unchanged):
        raise RuntimeError("A valid V3 row changed during V4 assembly")
    return result


def main() -> int:
    if REPAIR_ARTIFACT.exists() or V4_JUDGMENTS.exists() or V4_SUMMARY.exists():
        raise RuntimeError("V4 repair output already exists; refusing to overwrite")
    preserved = verify_preserved()
    paths = {
        "generation_outputs": GENERATION_OUTPUTS,
        "generation_summary": GENERATION_SUMMARY,
        "dataset": DATASET,
        "plan": PLAN,
    }
    input_hashes = validate_inputs(paths)
    joined = join_inputs(_load_json(DATASET), load_jsonl(GENERATION_OUTPUTS))
    source = next(row for row in joined if row["query_id"] == TARGET_QUERY_ID)
    source = {**source, "concise_reason_limit": True}
    v3_rows = load_jsonl(V3_JUDGMENTS)
    values = load_qwen_evaluation_environment()
    config = QwenJudgeConfig.from_environment(values)
    with QwenGenerationJudge(config) as delegate:
        recovered = judge_row(ConciseReasonJudge(delegate), source)
    usage = recovered["usage"]
    incremental_cost = (
        usage["input_tokens"] / 1_000_000 * QWEN_INPUT_USD_PER_MILLION
        + usage["output_tokens"] / 1_000_000 * QWEN_OUTPUT_USD_PER_MILLION
    )
    repair = {
        "schema_version": "4.0",
        "purpose": "Bounded recovery of the sole invalid V3 judgment",
        "query_id": TARGET_QUERY_ID,
        "wire_adapter_version": WIRE_ADAPTER_VERSION,
        "reason_constraint": {
            "maximum_characters": 400,
            "maximum_sentences": 2,
            "provider_output_truncated": False,
        },
        "immutable_input_hashes": input_hashes,
        "preserved_artifact_hashes": preserved,
        "result": recovered,
        "incremental_calls": recovered["attempt_count"],
        "incremental_retries": recovered["retry_count"],
        "incremental_token_usage": usage,
        "incremental_estimated_cost": {
            "value": round(incremental_cost, 8),
            "currency": "USD",
            "pricing_basis": {
                "region": "Singapore",
                "input_usd_per_million_tokens": QWEN_INPUT_USD_PER_MILLION,
                "output_usd_per_million_tokens": QWEN_OUTPUT_USD_PER_MILLION,
                "discounts_or_free_quota_applied": False,
            },
        },
        "raw_provider_response_persisted": False,
        "credential_persisted": False,
    }
    atomic_write_json(REPAIR_ARTIFACT, repair)
    if recovered["status"] != "valid":
        print(
            f"V4 repair remained invalid: {recovered['technical_failure_category']}"
        )
        return 2
    v4_rows = assemble_v4_rows(v3_rows, recovered)
    atomic_write_jsonl(V4_JUDGMENTS, v4_rows)
    summary = summarize_judgments(
        v4_rows,
        joined,
        input_hashes,
        configuration_status="complete",
        model=config.model,
    )
    summary["version"] = "v4"
    summary["source_v3_artifacts"] = preserved
    summary["bounded_repair"] = {
        "query_id": TARGET_QUERY_ID,
        "calls": recovered["attempt_count"],
        "retries": recovered["retry_count"],
        "token_usage": usage,
        "estimated_cost": repair["incremental_estimated_cost"],
    }
    atomic_write_json(V4_SUMMARY, summary)
    print(
        f"V4 repair valid: calls={recovered['attempt_count']}, "
        f"retries={recovered['retry_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
