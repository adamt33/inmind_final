"""Compute Reviewer Agreement Calibration V1 from frozen local artifacts.

This runner is deliberately offline. It validates the completed blinded labels,
joins them to the authoritative Qwen V4 judgments by case ID, and writes only
the requested descriptive agreement measurements.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "evaluation" / "human_calibration_v1"
RESULTS = ROOT / "evaluation" / "results"

MANIFEST_PATH = PACK / "sample_manifest.json"
BLIND_CASES_PATH = PACK / "blind_cases.json"
LABELS_PATH = PACK / "human_labels.csv"
QWEN_PATH = RESULTS / "coursepilot_v2_generation_judgments_v4.jsonl"
OUTPUT_JSON = RESULTS / "reviewer_agreement_v1.json"
OUTPUT_MD = RESULTS / "reviewer_agreement_v1.md"

DIMENSIONS = ("faithfulness", "correctness", "relevance")
EXPECTED_LABEL_COLUMNS = (
    "case_id",
    "human_faithfulness",
    "human_correctness",
    "human_relevance",
    "human_notes",
)

# These interpretation bands were recorded before the completed ratings were
# inspected. They prevent choosing an agreement description after seeing the
# result. The first matching band is used.
INTERPRETATION_POLICY = {
    "strong practical agreement": {
        "overall_exact_agreement_min_percent": 70.0,
        "overall_within_one_min_percent": 95.0,
        "overall_mean_absolute_difference_max": 0.35,
        "overall_major_disagreement_max_percent": 5.0,
        "each_dimension_within_one_min_percent": 90.0,
    },
    "acceptable agreement with identifiable differences": {
        "overall_exact_agreement_min_percent": 40.0,
        "overall_within_one_min_percent": 80.0,
        "overall_mean_absolute_difference_max": 0.75,
        "overall_major_disagreement_max_percent": 15.0,
        "each_dimension_within_one_min_percent": 70.0,
    },
}

# The sole major disagreement plus three deterministic one-point examples.
# The latter are explicitly described as minor disagreements in the report.
REPRESENTATIVE_CASES = (
    "CV2-F-XC-02",
    "CV2-F-EL-03",
    "CV2-F-NET-03",
    "CV2-F-LLM-03",
)

REPRESENTATIVE_ANALYSES = {
    "CV2-F-XC-02": {
        "classification": "major disagreement",
        "focus": (
            "The answer correctly contrasted PCA's linear principal components "
            "with an autoencoder's nonlinear bottleneck, but it omitted the "
            "required fact that the encoder and decoder learn that representation "
            "by minimizing reconstruction error."
        ),
        "strictness": (
            "Qwen appears more lenient on correctness: it awarded 5 while Reviewer "
            "2 awarded 3 for the missing training mechanism."
        ),
        "conclusion_impact": (
            "This is the only two-point disagreement in all 90 rating pairs, so it "
            "does not change the overall agreement conclusion. It does show that "
            "Qwen may under-penalize an omitted required fact in a two-part answer."
        ),
    },
    "CV2-F-EL-03": {
        "classification": "one-point disagreement",
        "focus": (
            "The response gave the correct same-polarity output result, but did not "
            "state that the two diodes conduct on alternate half-cycles, which was "
            "an explicit required fact and was visible in the retrieved evidence."
        ),
        "strictness": (
            "Reviewer 2 was stricter on correctness and relevance, while Qwen was "
            "slightly stricter on faithfulness. The differences are all one point."
        ),
        "conclusion_impact": (
            "This identifies a small difference in how completeness is weighted; "
            "it does not overturn the shared judgment that the response was useful "
            "but incomplete."
        ),
    },
    "CV2-F-NET-03": {
        "classification": "one-point disagreement",
        "focus": (
            "The response described the receiver dividing by the agreed generator, "
            "but omitted the sender's construction of CRC bits that makes the frame "
            "divisible by G. Its phrase 'non-zero remainder or any remainder' was "
            "also less precise than the required nonzero-remainder condition."
        ),
        "strictness": (
            "Qwen appears one point more lenient on both faithfulness and "
            "correctness; both reviewers agreed fully on relevance."
        ),
        "conclusion_impact": (
            "The disagreement is minor and concerns completeness and precision, "
            "not the core receiver-side CRC method, so it does not change the "
            "overall system conclusion."
        ),
    },
    "CV2-F-LLM-03": {
        "classification": "one-point disagreement",
        "focus": (
            "The response accurately described refining prompts without changing "
            "model weights, but did not explicitly state the lecture's distinction "
            "that optimization concerns how the request is communicated rather "
            "than only what is said."
        ),
        "strictness": (
            "Qwen was stricter on relevance (4 versus 5); both reviewers gave the "
            "same faithfulness and correctness scores."
        ),
        "conclusion_impact": (
            "This is a small difference about directness. Both reviewers still "
            "treated the answer as strong, so it does not change the overall "
            "conclusion."
        ),
    },
}


class AgreementValidationError(RuntimeError):
    """Raised when a frozen input or strict join invariant fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AgreementValidationError(
                f"Malformed Qwen JSONL row at line {line_number}"
            ) from exc
        if not isinstance(value, dict):
            raise AgreementValidationError(
                f"Qwen JSONL row {line_number} is not an object"
            )
        rows.append(value)
    return rows


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def unique_index(
    rows: list[dict[str, Any]], key: str, source_name: str
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise AgreementValidationError(f"{source_name} contains a missing case ID")
        if value in index:
            raise AgreementValidationError(
                f"{source_name} contains duplicate case ID: {value}"
            )
        index[value] = row
    return index


def validate_score(raw_value: str, case_id: str, dimension: str) -> int:
    value = raw_value.strip()
    if not value:
        raise AgreementValidationError(
            f"Missing Reviewer 2 {dimension} rating for {case_id}"
        )
    try:
        score = int(value)
    except ValueError as exc:
        raise AgreementValidationError(
            f"Reviewer 2 {dimension} rating is not an integer for {case_id}"
        ) from exc
    if str(score) != value or not 1 <= score <= 5:
        raise AgreementValidationError(
            f"Reviewer 2 {dimension} rating must be an integer from 1 to 5 for {case_id}"
        )
    return score


def load_and_validate() -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, str],
]:
    for path in (MANIFEST_PATH, BLIND_CASES_PATH, LABELS_PATH, QWEN_PATH):
        if not path.is_file():
            raise AgreementValidationError(f"Required input is missing: {path.name}")

    source_hashes_before = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
        for path in (MANIFEST_PATH, BLIND_CASES_PATH, LABELS_PATH, QWEN_PATH)
    }
    manifest = read_json(MANIFEST_PATH)
    selected_ids = manifest.get("selected_case_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != 30:
        raise AgreementValidationError(
            "Frozen sample manifest must contain exactly 30 case IDs"
        )
    if len(set(selected_ids)) != 30 or not all(
        isinstance(value, str) and value for value in selected_ids
    ):
        raise AgreementValidationError(
            "Frozen sample case IDs must be non-empty and unique"
        )

    for metadata in manifest.get("source_artifacts", {}).values():
        artifact_path = ROOT / metadata["path"]
        if not artifact_path.is_file():
            raise AgreementValidationError(
                f"Frozen source artifact is missing: {metadata['path']}"
            )
        if sha256_file(artifact_path) != metadata["sha256"]:
            raise AgreementValidationError(
                f"Frozen source artifact hash mismatch: {metadata['path']}"
            )

    blind_payload = read_json(BLIND_CASES_PATH)
    blind_rows = blind_payload.get("cases")
    if not isinstance(blind_rows, list) or len(blind_rows) != 30:
        raise AgreementValidationError("Blind sample must contain exactly 30 cases")
    blind_by_id = unique_index(blind_rows, "case_id", "Blind sample")
    if set(blind_by_id) != set(selected_ids):
        raise AgreementValidationError(
            "Blind sample IDs do not exactly match the frozen manifest"
        )

    with LABELS_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != EXPECTED_LABEL_COLUMNS:
            raise AgreementValidationError(
                "human_labels.csv does not have the expected five columns"
            )
        label_rows = list(reader)
    if len(label_rows) != 30:
        raise AgreementValidationError(
            "human_labels.csv must contain exactly 30 rows"
        )
    labels_by_id = unique_index(label_rows, "case_id", "Reviewer 2 labels")
    unknown_labels = sorted(set(labels_by_id) - set(selected_ids))
    missing_labels = sorted(set(selected_ids) - set(labels_by_id))
    if unknown_labels or missing_labels:
        raise AgreementValidationError(
            "Reviewer 2 label IDs do not exactly match the frozen sample"
        )

    qwen_rows = read_jsonl(QWEN_PATH)
    qwen_by_id = unique_index(qwen_rows, "query_id", "Qwen V4 judgments")
    missing_qwen = sorted(set(selected_ids) - set(qwen_by_id))
    if missing_qwen:
        raise AgreementValidationError(
            "A frozen sample case is missing from the Qwen V4 judgments"
        )

    joined: list[dict[str, Any]] = []
    for case_id in selected_ids:
        label = labels_by_id[case_id]
        qwen = qwen_by_id[case_id]
        if qwen.get("status") != "valid":
            raise AgreementValidationError(
                f"Qwen V4 judgment is not valid for {case_id}"
            )
        judgment = qwen.get("judgment")
        if not isinstance(judgment, dict) or judgment.get("query_id") != case_id:
            raise AgreementValidationError(
                f"Qwen nested judgment ID mismatch for {case_id}"
            )

        scores: dict[str, dict[str, int]] = {}
        for dimension in DIMENSIONS:
            reviewer_score = validate_score(
                label[f"human_{dimension}"], case_id, dimension
            )
            qwen_dimension = judgment.get(dimension)
            if not isinstance(qwen_dimension, dict):
                raise AgreementValidationError(
                    f"Qwen {dimension} object is missing for {case_id}"
                )
            qwen_score = qwen_dimension.get("score")
            if not isinstance(qwen_score, int) or isinstance(qwen_score, bool):
                raise AgreementValidationError(
                    f"Qwen {dimension} score is not an integer for {case_id}"
                )
            if not 1 <= qwen_score <= 5:
                raise AgreementValidationError(
                    f"Qwen {dimension} score is outside 1 to 5 for {case_id}"
                )
            scores[dimension] = {
                "qwen": qwen_score,
                "reviewer_2": reviewer_score,
            }

        joined.append(
            {
                "case_id": case_id,
                "case": blind_by_id[case_id],
                "scores": scores,
                "reviewer_note": label["human_notes"].strip(),
            }
        )

    return manifest, joined, source_hashes_before


def agreement_metrics(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    if not pairs:
        raise AgreementValidationError("Cannot calculate agreement without ratings")
    differences = [abs(qwen - reviewer) for qwen, reviewer in pairs]
    exact = sum(value == 0 for value in differences)
    within_one = sum(value <= 1 for value in differences)
    major = sum(value >= 2 for value in differences)
    count = len(pairs)
    return {
        "rating_pair_count": count,
        "qwen_mean_score": round(mean(value[0] for value in pairs), 4),
        "reviewer_2_mean_score": round(mean(value[1] for value in pairs), 4),
        "exact_agreement": {
            "count": exact,
            "percentage": round(100 * exact / count, 4),
        },
        "within_one_point_agreement": {
            "count": within_one,
            "percentage": round(100 * within_one / count, 4),
        },
        "mean_absolute_score_difference": round(mean(differences), 4),
        "major_disagreement": {
            "count": major,
            "percentage": round(100 * major / count, 4),
            "definition": "absolute score difference >= 2",
        },
    }


def comparison_table(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    counts = Counter(pairs)
    rows = []
    for qwen_score in range(1, 6):
        rows.append(
            {
                "qwen_score": qwen_score,
                "reviewer_2_score_counts": {
                    str(reviewer_score): counts[(qwen_score, reviewer_score)]
                    for reviewer_score in range(1, 6)
                },
            }
        )
    return {
        "rows_are_qwen_scores": True,
        "columns_are_reviewer_2_scores": True,
        "columns": [1, 2, 3, 4, 5],
        "rows": rows,
    }


def choose_interpretation(
    overall: dict[str, Any], dimensions: dict[str, dict[str, Any]]
) -> str:
    for description, policy in INTERPRETATION_POLICY.items():
        if (
            overall["exact_agreement"]["percentage"]
            >= policy["overall_exact_agreement_min_percent"]
            and overall["within_one_point_agreement"]["percentage"]
            >= policy["overall_within_one_min_percent"]
            and overall["mean_absolute_score_difference"]
            <= policy["overall_mean_absolute_difference_max"]
            and overall["major_disagreement"]["percentage"]
            <= policy["overall_major_disagreement_max_percent"]
            and all(
                metrics["within_one_point_agreement"]["percentage"]
                >= policy["each_dimension_within_one_min_percent"]
                for metrics in dimensions.values()
            )
        ):
            return description
    return "weak agreement requiring judge scores to be treated cautiously"


def build_results(
    manifest: dict[str, Any],
    joined: list[dict[str, Any]],
    source_hashes_before: dict[str, str],
) -> dict[str, Any]:
    dimension_metrics: dict[str, dict[str, Any]] = {}
    tables: dict[str, dict[str, Any]] = {}
    all_pairs: list[tuple[int, int]] = []
    major_disagreements: list[dict[str, Any]] = []

    for dimension in DIMENSIONS:
        pairs = [
            (row["scores"][dimension]["qwen"], row["scores"][dimension]["reviewer_2"])
            for row in joined
        ]
        dimension_metrics[dimension] = agreement_metrics(pairs)
        tables[dimension] = comparison_table(pairs)
        all_pairs.extend(pairs)
        for row, (qwen_score, reviewer_score) in zip(joined, pairs):
            difference = abs(qwen_score - reviewer_score)
            if difference >= 2:
                case = row["case"]
                major_disagreements.append(
                    {
                        "case_id": row["case_id"],
                        "dimension": dimension,
                        "qwen_score": qwen_score,
                        "reviewer_2_score": reviewer_score,
                        "absolute_difference": difference,
                        "student_question": case["student_question"],
                        "reference_answer": case["reference_answer"],
                        "required_facts_checklist": case[
                            "required_facts_checklist"
                        ],
                        "coursepilot_response": case["coursepilot_response"],
                        "retrieved_evidence_source_ids": [
                            evidence["source_id"]
                            for evidence in case["retrieved_evidence"]
                        ],
                        "reviewer_note": row["reviewer_note"],
                    }
                )

    overall = agreement_metrics(all_pairs)
    interpretation = choose_interpretation(overall, dimension_metrics)

    joined_by_id = {row["case_id"]: row for row in joined}
    representatives = []
    for case_id in REPRESENTATIVE_CASES:
        row = joined_by_id[case_id]
        case = row["case"]
        analysis = REPRESENTATIVE_ANALYSES[case_id]
        representatives.append(
            {
                "case_id": case_id,
                "classification": analysis["classification"],
                "student_question": case["student_question"],
                "reference_answer": case["reference_answer"],
                "required_facts_checklist": case["required_facts_checklist"],
                "retrieved_evidence_source_ids": [
                    evidence["source_id"] for evidence in case["retrieved_evidence"]
                ],
                "coursepilot_response": case["coursepilot_response"],
                "scores": row["scores"],
                "reviewer_note": row["reviewer_note"],
                "analysis": {
                    "fact_or_evidence_focus": analysis["focus"],
                    "relative_strictness": analysis["strictness"],
                    "effect_on_system_conclusion": analysis["conclusion_impact"],
                },
            }
        )

    return {
        "schema_version": "1.0",
        "calibration_version": "reviewer-agreement-calibration-v1",
        "status": "complete",
        "inputs": {
            "sample_case_count": 30,
            "rating_dimensions": list(DIMENSIONS),
            "total_rating_pairs": 90,
            "source_hashes_before": source_hashes_before,
            "frozen_dataset_sha256": manifest["dataset"]["sha256"],
            "frozen_corpus_manifest_sha256": manifest["corpus"][
                "manifest_sha256"
            ],
        },
        "validation": {
            "status": "PASS",
            "label_rows": 30,
            "unique_case_ids": 30,
            "complete_rating_cells": 90,
            "ratings_are_integers_1_to_5": True,
            "unknown_case_ids": 0,
            "missing_sample_case_ids": 0,
            "duplicate_label_case_ids": 0,
            "missing_qwen_case_ids": 0,
            "strict_join_key": "case_id",
        },
        "interpretation_policy": {
            "status": "predeclared_before_score_inspection",
            "bands": INTERPRETATION_POLICY,
            "fallback": "weak agreement requiring judge scores to be treated cautiously",
        },
        "per_dimension": dimension_metrics,
        "overall_all_90_rating_pairs": overall,
        "score_comparison_tables": tables,
        "major_disagreements": major_disagreements,
        "major_disagreement_count": len(major_disagreements),
        "representative_disagreement_analyses": representatives,
        "representative_selection_note": (
            "Only one major disagreement exists. The report analyzes that case plus "
            "three deterministic one-point disagreements without describing the "
            "minor cases as major."
        ),
        "conclusion": {
            "description": interpretation,
            "justification": (
                f"Across all 90 rating pairs, exact agreement was "
                f"{overall['exact_agreement']['percentage']:.2f}%, within-one-point "
                f"agreement was {overall['within_one_point_agreement']['percentage']:.2f}%, "
                f"mean absolute difference was "
                f"{overall['mean_absolute_score_difference']:.4f}, and "
                f"{overall['major_disagreement']['count']} pair had a difference of "
                "at least two points."
            ),
        },
    }


def format_number(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def markdown_metrics(name: str, metrics: dict[str, Any]) -> str:
    return (
        f"| {name} | {format_number(metrics['qwen_mean_score'])} | "
        f"{format_number(metrics['reviewer_2_mean_score'])} | "
        f"{metrics['exact_agreement']['count']}/{metrics['rating_pair_count']} "
        f"({metrics['exact_agreement']['percentage']:.2f}%) | "
        f"{metrics['within_one_point_agreement']['count']}/{metrics['rating_pair_count']} "
        f"({metrics['within_one_point_agreement']['percentage']:.2f}%) | "
        f"{format_number(metrics['mean_absolute_score_difference'])} | "
        f"{metrics['major_disagreement']['count']} |"
    )


def markdown_table(table: dict[str, Any]) -> str:
    lines = [
        "| Qwen \\ Reviewer 2 | 1 | 2 | 3 | 4 | 5 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table["rows"]:
        counts = row["reviewer_2_score_counts"]
        lines.append(
            f"| {row['qwen_score']} | {counts['1']} | {counts['2']} | "
            f"{counts['3']} | {counts['4']} | {counts['5']} |"
        )
    return "\n".join(lines)


def build_markdown(results: dict[str, Any]) -> str:
    dimensions = results["per_dimension"]
    overall = results["overall_all_90_rating_pairs"]
    lines = [
        "# CoursePilot Reviewer Agreement Calibration V1",
        "",
        "## What was compared",
        "",
        "Reviewer 2 scored the frozen 30-case blind sample without seeing Qwen's "
        "row-level judgments. This report joins the two sets of ratings strictly by "
        "case ID and reports simple descriptive agreement only. It does not use "
        "kappa, correlation, significance tests, confidence intervals, or a new model.",
        "",
        "Validation: **PASS**. The label file contains 30 unique frozen case IDs and "
        "all 90 required ratings are integer values from 1 to 5. No IDs were missing, "
        "duplicated, or unknown.",
        "",
        "## Agreement results",
        "",
        "Exact agreement means both reviewers chose the same score. Within-one "
        "agreement means their scores differed by no more than one point. A major "
        "disagreement means a difference of at least two points.",
        "",
        "| Dimension | Qwen mean | Reviewer 2 mean | Exact agreement | Within one | Mean absolute difference | Major disagreements |",
        "|---|---:|---:|---:|---:|---:|---:|",
        markdown_metrics("Faithfulness", dimensions["faithfulness"]),
        markdown_metrics("Correctness", dimensions["correctness"]),
        markdown_metrics("Relevance", dimensions["relevance"]),
        markdown_metrics("All 90 pairs", overall),
        "",
        "## Score-comparison tables",
        "",
        "Rows are Qwen scores and columns are Reviewer 2 scores. Values are case counts.",
        "",
    ]
    for dimension in DIMENSIONS:
        lines.extend(
            [
                f"### {dimension.title()}",
                "",
                markdown_table(results["score_comparison_tables"][dimension]),
                "",
            ]
        )

    lines.extend(
        [
            "## Major disagreements",
            "",
            f"There was **{results['major_disagreement_count']}** major disagreement "
            "among the 90 rating pairs.",
            "",
        ]
    )
    for disagreement in results["major_disagreements"]:
        lines.extend(
            [
                f"- **{disagreement['case_id']} — {disagreement['dimension']}**: "
                f"Qwen {disagreement['qwen_score']}, Reviewer 2 "
                f"{disagreement['reviewer_2_score']}. Reviewer note: "
                f"{disagreement['reviewer_note']}",
            ]
        )

    lines.extend(
        [
            "",
            "## Representative disagreement review",
            "",
            "Because only one major disagreement exists, this section reviews that "
            "case and three clearly labeled one-point disagreements. This avoids "
            "misrepresenting minor differences as major ones.",
            "",
        ]
    )
    for item in results["representative_disagreement_analyses"]:
        score_text = ", ".join(
            f"{dimension.title()} Qwen {scores['qwen']} / Reviewer 2 {scores['reviewer_2']}"
            for dimension, scores in item["scores"].items()
        )
        lines.extend(
            [
                f"### {item['case_id']} ({item['classification']})",
                "",
                f"**Question:** {item['student_question']}",
                "",
                f"**Scores:** {score_text}.",
                "",
                f"**Reviewer note:** {item['reviewer_note']}",
                "",
                f"**Required fact/evidence issue:** {item['analysis']['fact_or_evidence_focus']}",
                "",
                f"**Relative strictness:** {item['analysis']['relative_strictness']}",
                "",
                f"**Effect on the system conclusion:** {item['analysis']['effect_on_system_conclusion']}",
                "",
            ]
        )

    conclusion = results["conclusion"]
    lines.extend(
        [
            "## Conservative interpretation",
            "",
            f"**{conclusion['description'].capitalize()}.**",
            "",
            conclusion["justification"],
            "",
            "This wording follows the interpretation bands recorded before score "
            "inspection. The high exact and within-one agreement and very small mean "
            "difference support the conclusion, while the one major correctness "
            "disagreement remains an identifiable caution about omissions in "
            "multi-part answers.",
            "",
            "## Scope and preservation",
            "",
            "This was an offline comparison of saved ratings. No retrieval, generation, "
            "judge, model, database, MCP, or external-provider call was made. Existing "
            "evaluation artifacts and production code were not modified.",
            "",
        ]
    )
    return "\n".join(lines)


def run() -> dict[str, Any]:
    manifest, joined, source_hashes_before = load_and_validate()
    results = build_results(manifest, joined, source_hashes_before)
    markdown = build_markdown(results)

    atomic_write_text(
        OUTPUT_JSON,
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
    )
    atomic_write_text(OUTPUT_MD, markdown)

    source_hashes_after = {
        relative_path: sha256_file(ROOT / relative_path)
        for relative_path in source_hashes_before
    }
    if source_hashes_after != source_hashes_before:
        raise AgreementValidationError("A source artifact changed during scoring")
    return {
        "status": "PASS",
        "validation": results["validation"],
        "per_dimension": results["per_dimension"],
        "overall": results["overall_all_90_rating_pairs"],
        "major_disagreement_count": results["major_disagreement_count"],
        "conclusion": results["conclusion"]["description"],
        "outputs": [
            str(OUTPUT_JSON.relative_to(ROOT)).replace("\\", "/"),
            str(OUTPUT_MD.relative_to(ROOT)).replace("\\", "/"),
        ],
        "source_hashes_unchanged": True,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
