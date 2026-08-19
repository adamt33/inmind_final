"""Build the paired text-only versus multimodal CoursePilot comparison."""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT_BOOTSTRAP = Path(__file__).resolve().parents[1]
if str(ROOT_BOOTSTRAP) not in sys.path:
    sys.path.insert(0, str(ROOT_BOOTSTRAP))

from evaluation.multimodal_candidate import ROOT, sha256_file
from evaluation.run_multimodal_candidate_evaluation import (
    BASELINE_METADATA,
    CANARY_ARTIFACT,
    CONTROL_ARTIFACT,
    DATASET,
    OUTPUTS,
    SUMMARY as GEMINI_SUMMARY,
    TEXT_JUDGMENTS,
    TEXT_OUTPUTS,
    VISUAL_MANIFEST,
    atomic_json,
)
from evaluation.run_multimodal_generation_judge import (
    QWEN_CANARY,
    QWEN_INPUT_USD_PER_MILLION,
    QWEN_JUDGMENTS,
    QWEN_OUTPUT_USD_PER_MILLION,
    QWEN_SUMMARY,
)


SCORED_RETRIEVAL = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline_scored.json"
COMPARISON = ROOT / "evaluation/results/coursepilot_v2_text_vs_multimodal_comparison.json"
RUN_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_multimodal_final_summary.json"
ATTEMPT1_OUTPUTS = ROOT / "evaluation/results/coursepilot_v2_multimodal_outputs_attempt1.jsonl"
ATTEMPT1_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_multimodal_run_summary_attempt1.json"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _dimension(rows: Sequence[dict[str, Any]], name: str) -> float:
    return statistics.mean(row["judgment"][name]["score"] for row in rows)


def _citation_valid(row: dict[str, Any], contexts: Sequence[dict[str, Any]]) -> bool:
    if row.get("answerable") is False:
        return not row.get("citations")
    if not row.get("citations"):
        return False
    valid = {
        (
            item.get("document_id"),
            item.get("citation_unit"),
            item.get("unit_number", item.get("page_number")),
        )
        for item in contexts
    }
    return all(
        (
            item.get("document_id"),
            item.get("citation_unit"),
            item.get("unit_number", item.get("page_number")),
        )
        in valid
        for item in row["citations"]
    )


def build_comparison() -> dict[str, Any]:
    questions = {item["query_id"]: item for item in _json(DATASET)["questions"]}
    visual_ids = [item["query_id"] for item in questions.values() if item["visual_dependency"]]
    text_outputs = {item["query_id"]: item for item in _jsonl(TEXT_OUTPUTS)}
    candidate_outputs = {item["query_id"]: item for item in _jsonl(OUTPUTS)}
    text_judgments = {item["query_id"]: item for item in _jsonl(TEXT_JUDGMENTS)}
    candidate_judgments = {item["query_id"]: item for item in _jsonl(QWEN_JUDGMENTS)}
    if not all(
        len(source) >= len(visual_ids)
        for source in (text_outputs, candidate_outputs, text_judgments, candidate_judgments)
    ):
        raise RuntimeError("Paired artifacts are incomplete")

    paired = []
    for query_id in visual_ids:
        text_output = text_outputs[query_id]
        candidate_output = candidate_outputs[query_id]
        text_judge = text_judgments[query_id]
        candidate_judge = candidate_judgments[query_id]
        if text_judge["status"] != "valid" or candidate_judge["status"] != "valid":
            raise RuntimeError("Paired strict judgment is invalid")
        scores = {}
        for dimension in ("faithfulness", "correctness", "relevance"):
            before = text_judge["judgment"][dimension]["score"]
            after = candidate_judge["judgment"][dimension]["score"]
            scores[dimension] = {
                "text_only": before,
                "multimodal": after,
                "delta": after - before,
                "outcome": "win" if after > before else "loss" if after < before else "tie",
            }
        contexts = text_output["contexts"]
        paired.append(
            {
                "query_id": query_id,
                "courses": questions[query_id]["expected_courses"],
                "scores": scores,
                "text_only_abstention": text_output["answerable"] is False,
                "multimodal_abstention": candidate_output["answerable"] is False,
                "text_only_citation_valid": _citation_valid(text_output, contexts),
                "multimodal_citation_valid": _citation_valid(candidate_output, contexts),
                "visual_grounding_success": (
                    candidate_output["answerable"] is True
                    and _citation_valid(candidate_output, contexts)
                    and candidate_judge["judgment"]["faithfulness"]["score"] >= 4
                    and candidate_output["image_count"] > 0
                ),
                "text_only_latency_seconds": text_output["latency_seconds"]["generation"],
                "multimodal_latency_seconds": candidate_output["latency_seconds"],
            }
        )

    dimension_summary = {}
    for dimension in ("faithfulness", "correctness", "relevance"):
        before = [item["scores"][dimension]["text_only"] for item in paired]
        after = [item["scores"][dimension]["multimodal"] for item in paired]
        outcomes = [item["scores"][dimension]["outcome"] for item in paired]
        dimension_summary[dimension] = {
            "text_only_mean": statistics.mean(before),
            "multimodal_mean": statistics.mean(after),
            "delta": statistics.mean(after) - statistics.mean(before),
            "wins": outcomes.count("win"),
            "ties": outcomes.count("tie"),
            "losses": outcomes.count("loss"),
        }

    scored = _json(SCORED_RETRIEVAL)["provenance_normalized_official"]["per_query_results"]
    scored_by_id = {item["query_id"]: item for item in scored}
    recall_values = []
    for query_id in visual_ids:
        case = questions[query_id]
        condition = "global" if case["cross_course"] else "course_scoped"
        recall_values.append(
            scored_by_id[query_id]["provenance_normalized_official"][condition]["metrics_at_k"]["5"]["required_unit_coverage"]
        )

    per_course: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in paired:
        for course in item["courses"]:
            per_course[course].append(item)
    course_summary = {}
    for course, rows in sorted(per_course.items()):
        course_summary[course] = {
            dimension: {
                "text_only": statistics.mean(row["scores"][dimension]["text_only"] for row in rows),
                "multimodal": statistics.mean(row["scores"][dimension]["multimodal"] for row in rows),
            }
            for dimension in ("faithfulness", "correctness", "relevance")
        }
        course_summary[course]["row_count"] = len(rows)

    text_judge_rows = [text_judgments[item] for item in visual_ids]
    candidate_judge_rows = [candidate_judgments[item] for item in visual_ids]
    text_qwen_tokens = {
        key: sum(row["usage"][key] for row in text_judge_rows)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    candidate_qwen_tokens = {
        key: sum(row["usage"][key] for row in candidate_judge_rows)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    qwen_cost = lambda usage: (
        usage["input_tokens"] / 1_000_000 * QWEN_INPUT_USD_PER_MILLION
        + usage["output_tokens"] / 1_000_000 * QWEN_OUTPUT_USD_PER_MILLION
    )
    text_latencies = [float(item["text_only_latency_seconds"]) for item in paired]
    candidate_latencies = [float(item["multimodal_latency_seconds"]) for item in paired]
    controls = _json(CONTROL_ARTIFACT)
    return {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "paired_row_count": len(paired),
        "retrieval_rankings_held_constant": True,
        "recall_at_5_unchanged": statistics.mean(recall_values),
        "dimensions": dimension_summary,
        "abstentions": {
            "text_only_count": sum(item["text_only_abstention"] for item in paired),
            "multimodal_count": sum(item["multimodal_abstention"] for item in paired),
            "text_only_rate": sum(item["text_only_abstention"] for item in paired) / len(paired),
            "multimodal_rate": sum(item["multimodal_abstention"] for item in paired) / len(paired),
        },
        "answerable_success_rate": {
            "text_only": sum(
                not item["text_only_abstention"] and item["scores"]["correctness"]["text_only"] >= 3
                for item in paired
            ) / len(paired),
            "multimodal": sum(
                not item["multimodal_abstention"] and item["scores"]["correctness"]["multimodal"] >= 3
                for item in paired
            ) / len(paired),
        },
        "citation_validity": {
            "text_only": sum(item["text_only_citation_valid"] for item in paired) / len(paired),
            "multimodal": sum(item["multimodal_citation_valid"] for item in paired) / len(paired),
        },
        "visual_grounding_success_rate": sum(item["visual_grounding_success"] for item in paired) / len(paired),
        "latency_seconds": {
            "text_only": {
                "mean": statistics.mean(text_latencies),
                "median": statistics.median(text_latencies),
                "p95": sorted(text_latencies)[max(0, int(len(text_latencies) * 0.95 + 0.999) - 1)],
            },
            "multimodal": {
                "mean": statistics.mean(candidate_latencies),
                "median": statistics.median(candidate_latencies),
                "p95": sorted(candidate_latencies)[max(0, int(len(candidate_latencies) * 0.95 + 0.999) - 1)],
            },
        },
        "tokens_and_cost": {
            "gemini_text_only": "not recorded by frozen Phase 4C",
            "gemini_multimodal": _json(GEMINI_SUMMARY)["usage"],
            "gemini_multimodal_estimated_cost_usd": _json(GEMINI_SUMMARY)["estimated_gemini_cost_usd"],
            "qwen_text_only": text_qwen_tokens,
            "qwen_text_only_estimated_cost_usd": round(qwen_cost(text_qwen_tokens), 8),
            "qwen_multimodal": candidate_qwen_tokens,
            "qwen_multimodal_estimated_cost_usd": round(qwen_cost(candidate_qwen_tokens), 8),
        },
        "routing_sensitivity": controls["metrics"],
        "per_course": course_summary,
        "failure_cases": [
            {
                "query_id": item["query_id"],
                "score_losses": [
                    dimension
                    for dimension in ("faithfulness", "correctness", "relevance")
                    if item["scores"][dimension]["outcome"] == "loss"
                ],
                "multimodal_abstention": item["multimodal_abstention"],
                "citation_valid": item["multimodal_citation_valid"],
                "expected_documents": questions[item["query_id"]]["expected_filenames"],
                "retrieved_visual_units": [
                    {
                        "filename": unit["filename"],
                        "citation_unit": unit["citation_unit"],
                        "unit_number": unit["unit_number"],
                    }
                    for unit in candidate_outputs[item["query_id"]]["visual_evidence"]
                ],
            }
            for item in paired
            if item["multimodal_abstention"]
            or not item["multimodal_citation_valid"]
            or any(item["scores"][dimension]["outcome"] == "loss" for dimension in ("faithfulness", "correctness", "relevance"))
        ],
        "per_query": paired,
    }


def main() -> int:
    comparison = build_comparison()
    atomic_json(COMPARISON, comparison)
    artifact_paths = [
        BASELINE
        for BASELINE in (
            BASELINE_METADATA,
            CANARY_ARTIFACT,
            CONTROL_ARTIFACT,
            VISUAL_MANIFEST,
            ATTEMPT1_OUTPUTS,
            ATTEMPT1_SUMMARY,
            OUTPUTS,
            GEMINI_SUMMARY,
            QWEN_CANARY,
            QWEN_JUDGMENTS,
            QWEN_SUMMARY,
            COMPARISON,
        )
    ]
    summary = {
        "schema_version": "1.0",
        "candidate": "retrieved-unit text_plus_image generation",
        "production_promoted": False,
        "adoption_gate": {
            "correctness_or_relevance_improved": (
                comparison["dimensions"]["correctness"]["delta"] > 0
                or comparison["dimensions"]["relevance"]["delta"] > 0
            ),
            "faithfulness_remains_strong": comparison["dimensions"]["faithfulness"]["multimodal_mean"] >= 4,
            "abstentions_not_materially_worse": comparison["abstentions"]["multimodal_rate"] <= comparison["abstentions"]["text_only_rate"] + 0.05,
            "citations_remain_valid": comparison["citation_validity"]["multimodal"] == 1.0,
            "nonvisual_processing_avoided": comparison["routing_sensitivity"]["unnecessary_visual_invocation_rate"] <= 0.10,
            "visual_detection_coverage_acceptable": comparison["routing_sensitivity"]["visual_sensitivity"] >= 0.80,
            "latency_and_cost_acceptable": None,
        },
        "recommendation": "do_not_promote_yet",
        "artifacts": {
            path.relative_to(ROOT).as_posix(): sha256_file(path) for path in artifact_paths
        },
    }
    atomic_json(RUN_SUMMARY, summary)
    print(
        json.dumps(
            {
                "comparison": COMPARISON.relative_to(ROOT).as_posix(),
                "summary": RUN_SUMMARY.relative_to(ROOT).as_posix(),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
