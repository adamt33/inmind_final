"""One-row formatting recovery for the final Terra generation judge run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.evaluation_environment import load_qwen_evaluation_environment
from evaluation.judges.qwen_generation_judge import (
    QwenGenerationJudge,
    QwenJudgeConfig,
    WIRE_ADAPTER_VERSION,
)
from evaluation.run_corpus_v2_generation_judge import (
    atomic_write_json,
    atomic_write_jsonl,
    join_inputs,
    judge_row,
    load_jsonl,
    summarize_judgments,
)
from evaluation.run_corpus_v2_generation_judge_repair_v4 import (
    ConciseReasonJudge,
)
from evaluation.run_terra_final_generation_evaluation_v1 import (
    DATASET,
    EXPECTED_ROWS,
    FAILED_V1_HASHES,
    FAILED_TERRA_JUDGE_SUMMARY_V1,
    FAILED_TERRA_JUDGMENTS_V1,
    FINAL_COMPARISON,
    ROOT,
    TERRA_GENERATION_SUMMARY,
    TERRA_JUDGE_SUMMARY,
    TERRA_JUDGMENTS,
    TERRA_OUTPUTS,
    build_comparison,
    load_json_object,
    sha256_file,
    verify_frozen_inputs,
)


TARGET_QUERY_ID = "CV2-F-SE-M01"
V1_1_HASHES = {
    "judgments": "739f78ac53d5d927e8912fad517102322e12622e27993ec7f722fe9c96634929",
    "summary": "b52767dffd141f8abd66431004b0fb21cba6256f0dddaacce89698d7e9af1f0e",
}
REPAIR_ARTIFACT = (
    ROOT
    / "evaluation/results/coursepilot_terra_final_generation_judge_repair_v1_2.json"
)
V1_2_JUDGMENTS = (
    ROOT
    / "evaluation/results/coursepilot_terra_final_generation_judgments_v1_2.jsonl"
)
V1_2_SUMMARY = (
    ROOT
    / "evaluation/results/coursepilot_terra_final_generation_judge_summary_v1_2.json"
)
V1_2_COMPARISON = (
    ROOT
    / "evaluation/results/coursepilot_terra_vs_gemini_final_generation_v1_2.json"
)
QWEN_INPUT_USD_PER_MILLION = 0.4
QWEN_OUTPUT_USD_PER_MILLION = 1.6


def verify_preserved_judge_artifacts() -> dict[str, str]:
    expected = {
        "failed_v1_judgments": (FAILED_TERRA_JUDGMENTS_V1, FAILED_V1_HASHES["judgments"]),
        "failed_v1_summary": (FAILED_TERRA_JUDGE_SUMMARY_V1, FAILED_V1_HASHES["summary"]),
        "v1_1_judgments": (TERRA_JUDGMENTS, V1_1_HASHES["judgments"]),
        "v1_1_summary": (TERRA_JUDGE_SUMMARY, V1_1_HASHES["summary"]),
    }
    result: dict[str, str] = {}
    for name, (path, digest) in expected.items():
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"Preserved judge artifact changed: {path.name}")
        result[name] = digest
    return result


def assemble_v1_2_rows(
    v1_1_rows: list[dict[str, Any]], recovered: dict[str, Any]
) -> list[dict[str, Any]]:
    if recovered.get("query_id") != TARGET_QUERY_ID:
        raise RuntimeError("Recovered query ID is incorrect")
    if recovered.get("status") != "valid":
        raise RuntimeError("Recovered judgment is not valid")
    invalid = [row for row in v1_1_rows if row.get("status") != "valid"]
    if [row.get("query_id") for row in invalid] != [TARGET_QUERY_ID]:
        raise RuntimeError("V1.1 does not have exactly the expected invalid row")
    final = [
        recovered if row["query_id"] == TARGET_QUERY_ID else row
        for row in v1_1_rows
    ]
    if len(final) != EXPECTED_ROWS or len({row["query_id"] for row in final}) != EXPECTED_ROWS:
        raise RuntimeError("V1.2 assembly changed the denominator")
    unchanged = [
        before == after
        for before, after in zip(v1_1_rows, final, strict=True)
        if before["query_id"] != TARGET_QUERY_ID
    ]
    if len(unchanged) != 59 or not all(unchanged):
        raise RuntimeError("A valid V1.1 judgment changed")
    return final


def _cost(usage: dict[str, int]) -> float:
    return (
        int(usage.get("input_tokens", 0)) / 1_000_000 * QWEN_INPUT_USD_PER_MILLION
        + int(usage.get("output_tokens", 0)) / 1_000_000 * QWEN_OUTPUT_USD_PER_MILLION
    )


def main() -> int:
    for path in (REPAIR_ARTIFACT, V1_2_JUDGMENTS, V1_2_SUMMARY, V1_2_COMPARISON):
        if path.exists():
            raise RuntimeError(f"V1.2 output already exists: {path.name}")
    input_hashes = verify_frozen_inputs()
    preserved = verify_preserved_judge_artifacts()
    dataset = load_json_object(DATASET)
    terra_rows = load_jsonl(TERRA_OUTPUTS)
    joined = join_inputs(dataset, terra_rows)
    source = next(row for row in joined if row["query_id"] == TARGET_QUERY_ID)
    source = {**source, "concise_reason_limit": True}

    config = QwenJudgeConfig.from_environment(load_qwen_evaluation_environment())
    with QwenGenerationJudge(config) as delegate:
        recovered = judge_row(ConciseReasonJudge(delegate), source)

    repair_cost = _cost(recovered["usage"])
    repair = {
        "schema_version": "1.2",
        "purpose": "One-row concise-reason formatting recovery",
        "query_id": TARGET_QUERY_ID,
        "wire_adapter_version": WIRE_ADAPTER_VERSION,
        "rubric_changed": False,
        "evidence_or_answer_changed": False,
        "reason_constraint": {
            "maximum_characters": 400,
            "maximum_sentences": 2,
            "provider_output_truncated": False,
        },
        "immutable_input_hashes": input_hashes,
        "preserved_judge_artifact_hashes": preserved,
        "result": recovered,
        "incremental_calls": recovered["attempt_count"],
        "incremental_retries": recovered["retry_count"],
        "incremental_token_usage": recovered["usage"],
        "incremental_estimated_cost_usd": round(repair_cost, 8),
        "raw_provider_response_persisted": False,
        "credentials_persisted": False,
    }
    atomic_write_json(REPAIR_ARTIFACT, repair)
    if recovered.get("status") != "valid":
        print(
            "V1.2 recovery remained invalid: "
            + str(recovered.get("technical_failure_category"))
        )
        return 2

    final = assemble_v1_2_rows(load_jsonl(TERRA_JUDGMENTS), recovered)
    atomic_write_jsonl(V1_2_JUDGMENTS, final)
    final_hashes = {
        **input_hashes,
        "terra_generation_outputs": sha256_file(TERRA_OUTPUTS),
        "terra_generation_summary": sha256_file(TERRA_GENERATION_SUMMARY),
    }
    summary = summarize_judgments(
        final,
        [{**row, "concise_reason_limit": True} for row in joined],
        final_hashes,
        configuration_status="complete",
        model=config.model,
    )
    v1_1_summary = load_json_object(TERRA_JUDGE_SUMMARY)
    failed_v1_summary = load_json_object(FAILED_TERRA_JUDGE_SUMMARY_V1)
    prior_cost = float(v1_1_summary["estimated_cost"]["value"])
    failed_v1_cost = float(failed_v1_summary["estimated_cost"]["value"])
    complete_token_usage = {
        key: (
            int(failed_v1_summary["token_usage"][key])
            + int(v1_1_summary["token_usage"][key])
            + int(recovered["usage"][key])
        )
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    summary.update(
        {
            "evaluation_id": "coursepilot-terra-final-generation-judge-v1.2",
            "version": "v1.2",
            "judgments_sha256": sha256_file(V1_2_JUDGMENTS),
            "preserved_judge_artifact_hashes": preserved,
            "bounded_repair": {
                "query_id": TARGET_QUERY_ID,
                "calls": recovered["attempt_count"],
                "retries": recovered["retry_count"],
                "token_usage": recovered["usage"],
                "estimated_cost_usd": round(repair_cost, 8),
            },
            "complete_evaluation_accounting": {
                "failed_v1_canary_calls": failed_v1_summary["calls"]["qwen"],
                "v1_1_calls": v1_1_summary["calls"]["qwen"],
                "v1_2_repair_calls": recovered["attempt_count"],
                "total_qwen_calls": (
                    failed_v1_summary["calls"]["qwen"]
                    + v1_1_summary["calls"]["qwen"]
                    + recovered["attempt_count"]
                ),
                "total_qwen_retries": (
                    failed_v1_summary["calls"]["retries"]
                    + v1_1_summary["calls"]["retries"]
                    + recovered["retry_count"]
                ),
                "total_qwen_token_usage": complete_token_usage,
                "total_estimated_cost_usd": round(
                    failed_v1_cost + prior_cost + repair_cost, 8
                ),
            },
        }
    )
    atomic_write_json(V1_2_SUMMARY, summary)
    comparison = build_comparison(
        terra_rows=terra_rows,
        terra_judgments=final,
        input_hashes=input_hashes,
        terra_judgments_path=V1_2_JUDGMENTS,
        terra_judge_summary_path=V1_2_SUMMARY,
    )
    comparison["evaluation_id"] = (
        "coursepilot-terra-vs-gemini-final-generation-v1.2"
    )
    comparison["complete_qwen_accounting"] = summary[
        "complete_evaluation_accounting"
    ]
    atomic_write_json(V1_2_COMPARISON, comparison)
    print(
        f"V1.2 recovery valid: calls={recovered['attempt_count']} "
        f"retries={recovered['retry_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
